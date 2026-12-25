#![warn(clippy::pedantic)]
#![allow(clippy::module_name_repetitions)]

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ptr::NonNull;
use std::sync::Arc;

use chunk_item::ChunkItem;
use numpy::npyffi::PyArrayObject;
use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::define_stub_info_gatherer;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use rayon_iter_concurrent_limit::iter_concurrent_limit;
use unsafe_cell_slice::UnsafeCellSlice;
use utils::is_whole_chunk;
use zarrs::array::codec::array_to_bytes::sharding::ShardingCodec;
use zarrs::array::{
    ArrayBytes, ArrayBytesDecodeIntoTarget, ArrayBytesFixedDisjointView, ArrayMetadata,
    ArraySubset, ArrayToBytesCodecTraits, CodecChain, CodecOptions, DataType, FillValue,
    StoragePartialDecoder, copy_fill_value_into, update_array_bytes,
};
use zarrs::config::global_config;
use zarrs::convert::array_metadata_v2_to_v3;
use zarrs::plugin::ZarrVersion;
use zarrs::storage::{ReadableStorage, ReadableWritableListableStorage, StorageHandle, StoreKey};

mod chunk_item;
mod coalesce;
mod concurrency;
mod runtime;
mod store;
#[cfg(test)]
mod tests;
mod utils;

use crate::concurrency::ChunkConcurrentLimitAndCodecOptions;
use crate::store::StoreConfig;
use crate::utils::{PyCodecErrExt, PyErrExt as _};

// TODO: Use a OnceLock for store with get_or_try_init when stabilised?
#[gen_stub_pyclass]
#[pyclass]
pub(crate) struct CodecPipelineImpl {
    /// Read handle, deliberately the READ-ONLY type: `set`/`erase` are not in its interface,
    /// so the only way to reach a write is `writable()`.
    pub(crate) readable_store: ReadableStorage,
    /// The writable handle -- `None` when zarr-python opened the store read-only. Same object
    /// as `readable_store`; the read-only case simply never keeps a writable view of it.
    pub(crate) writable_store: Option<ReadableWritableListableStorage>,
    pub(crate) codec_chain: Arc<CodecChain>,
    pub(crate) codec_options: CodecOptions,
    pub(crate) chunk_concurrent_minimum: usize,
    pub(crate) chunk_concurrent_maximum: usize,
    pub(crate) num_threads: usize,
    pub(crate) fill_value: FillValue,
    pub(crate) data_type: DataType,
}

impl CodecPipelineImpl {
    fn retrieve_chunk_bytes<'a>(
        &self,
        item: &ChunkItem,
        codec_chain: &CodecChain,
        codec_options: &CodecOptions,
    ) -> PyResult<ArrayBytes<'a>> {
        let value_encoded = self
            .readable_store
            .get(&item.key)
            .map_py_err::<PyRuntimeError>()?;
        let value_decoded = if let Some(value_encoded) = value_encoded {
            let value_encoded: Vec<u8> = value_encoded.into(); // zero-copy in this case
            codec_chain
                .decode(
                    value_encoded.into(),
                    &item.shape,
                    &self.data_type,
                    &self.fill_value,
                    codec_options,
                )
                .map_codec_err()?
        } else {
            ArrayBytes::new_fill_value(&self.data_type, item.num_elements, &self.fill_value)
                .map_py_err::<PyRuntimeError>()?
        };
        Ok(value_decoded)
    }

    /// The writable store, or zarr-python's own refusal, verbatim.
    fn writable(&self) -> PyResult<&ReadableWritableListableStorage> {
        self.writable_store.as_ref().ok_or_else(|| {
            PyValueError::new_err("store was opened in read-only mode and does not support writing")
        })
    }

    fn store_chunk_bytes(
        &self,
        item: &ChunkItem,
        codec_chain: &CodecChain,
        value_decoded: ArrayBytes,
        codec_options: &CodecOptions,
    ) -> PyResult<()> {
        value_decoded
            .validate(item.num_elements, &self.data_type)
            .map_codec_err()?;

        let store = self.writable()?;

        if value_decoded.is_fill_value(&self.fill_value) {
            store.erase(&item.key).map_py_err::<PyRuntimeError>()
        } else {
            let value_encoded = codec_chain
                .encode(
                    value_decoded,
                    &item.shape,
                    &self.data_type,
                    &self.fill_value,
                    codec_options,
                )
                .map(Cow::into_owned)
                .map_codec_err()?;

            // Store the encoded chunk
            store
                .set(&item.key, value_encoded.into())
                .map_py_err::<PyRuntimeError>()
        }
    }

    fn store_chunk_subset_bytes(
        &self,
        item: &ChunkItem,
        codec_chain: &CodecChain,
        chunk_subset_bytes: ArrayBytes,
        codec_options: &CodecOptions,
    ) -> PyResult<()> {
        let array_shape = &item.shape;
        let chunk_subset = &item.chunk_subset;
        if !chunk_subset.inbounds_shape(bytemuck::must_cast_slice(array_shape)) {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "chunk subset ({chunk_subset}) is out of bounds for array shape ({array_shape:?})"
            )));
        }
        let data_type_size = self.data_type.size();

        if is_whole_chunk(item) {
            // Fast path if the chunk subset spans the entire chunk, no read required
            self.store_chunk_bytes(item, codec_chain, chunk_subset_bytes, codec_options)
        } else {
            // Validate the chunk subset bytes
            chunk_subset_bytes
                .validate(chunk_subset.num_elements(), &self.data_type)
                .map_codec_err()?;

            // Retrieve the chunk
            let chunk_bytes_old = self.retrieve_chunk_bytes(item, codec_chain, codec_options)?;

            // Update the chunk
            let chunk_bytes_new = update_array_bytes(
                chunk_bytes_old,
                bytemuck::must_cast_slice(array_shape),
                chunk_subset,
                &chunk_subset_bytes,
                data_type_size,
            )
            .map_codec_err()?;

            // Store the updated chunk
            self.store_chunk_bytes(item, codec_chain, chunk_bytes_new, codec_options)
        }
    }

    fn py_untyped_array_to_array_object<'a>(
        value: &'a Bound<'_, PyUntypedArray>,
    ) -> &'a PyArrayObject {
        // TODO: Upstream a PyUntypedArray.as_array_ref()?
        //       https://github.com/zarrs/zarrs-python/pull/80/files/75be39184905d688ac04a5f8bca08c5241c458cd#r1918365296
        let array_object_ptr: NonNull<PyArrayObject> = NonNull::new(value.as_array_ptr())
            .expect("bug in numpy crate: Bound<'_, PyUntypedArray>::as_array_ptr unexpectedly returned a null pointer");
        let array_object: &'a PyArrayObject = unsafe {
            // SAFETY: the array object pointed to by array_object_ptr is valid for 'a
            array_object_ptr.as_ref()
        };
        array_object
    }

    fn nparray_to_slice<'a>(value: &'a Bound<'_, PyUntypedArray>) -> Result<&'a [u8], PyErr> {
        if !value.is_c_contiguous() {
            return Err(PyErr::new::<PyValueError, _>(
                "input array must be a C contiguous array".to_string(),
            ));
        }
        let array_object: &PyArrayObject = Self::py_untyped_array_to_array_object(value);
        let array_data = array_object.data.cast::<u8>();
        let array_len = value.len() * value.dtype().itemsize();
        let slice = unsafe {
            // SAFETY: array_data is a valid pointer to a u8 array of length array_len
            debug_assert!(!array_data.is_null());
            std::slice::from_raw_parts(array_data, array_len)
        };
        Ok(slice)
    }

    /// The view of `subset` of `output`, an array of the shape `item` writes into.
    ///
    /// # Safety
    /// The views of `output` must not overlap, which holds if the items write disjoint subsets.
    // TODO: can we guarantee that when this function is called from Python with arbitrary arguments?
    unsafe fn output_view<'a>(
        &self,
        output: UnsafeCellSlice<'a, u8>,
        item: &'a ChunkItem,
        subset: &ArraySubset,
    ) -> PyResult<ArrayBytesFixedDisjointView<'a>> {
        // TODO: why is data_type in `item`, it should be derived from `output`, no?
        let data_type_size = self
            .data_type
            .fixed_size()
            .ok_or("variable length data type not supported")
            .map_py_err::<PyTypeError>()?;
        // SAFETY: the caller guarantees that the views do not overlap
        unsafe {
            ArrayBytesFixedDisjointView::new(
                output,
                data_type_size,
                bytemuck::must_cast_slice(&item.array_shape),
                subset.clone(),
            )
        }
        .map_py_err::<PyRuntimeError>()
    }

    fn nparray_to_unsafe_cell_slice<'a>(
        value: &'a Bound<'_, PyUntypedArray>,
    ) -> Result<UnsafeCellSlice<'a, u8>, PyErr> {
        if !value.is_c_contiguous() {
            return Err(PyErr::new::<PyValueError, _>(
                "input array must be a C contiguous array".to_string(),
            ));
        }
        let array_object: &PyArrayObject = Self::py_untyped_array_to_array_object(value);
        let array_data = array_object.data.cast::<u8>();
        let array_len = value.len() * value.dtype().itemsize();
        let output = unsafe {
            // SAFETY: array_data is a valid pointer to a u8 array of length array_len
            debug_assert!(!array_data.is_null());
            std::slice::from_raw_parts_mut(array_data, array_len)
        };
        Ok(UnsafeCellSlice::new(output))
    }
}

/// The items of each chunk, in the order the chunks are first seen.
fn group_by_chunk(items: Vec<ChunkItem>) -> Vec<Vec<ChunkItem>> {
    let mut chunk_position: HashMap<StoreKey, usize> = HashMap::new();
    let mut chunks: Vec<Vec<ChunkItem>> = Vec::new();
    for item in items {
        match chunk_position.entry(item.key.clone()) {
            Entry::Occupied(position) => chunks[*position.get()].push(item),
            Entry::Vacant(position) => {
                position.insert(chunks.len());
                chunks.push(vec![item]);
            }
        }
    }
    chunks
}

#[gen_stub_pymethods]
#[pymethods]
impl CodecPipelineImpl {
    #[pyo3(signature = (
        array_metadata,
        store_config,
        *,
        validate_checksums=false,
        chunk_concurrent_minimum=None,
        chunk_concurrent_maximum=None,
        num_threads=None,
        direct_io=false,
        file_handle_cache_size=0,
    ))]
    #[new]
    fn new(
        array_metadata: &str,
        mut store_config: StoreConfig,
        validate_checksums: bool,
        chunk_concurrent_minimum: Option<usize>,
        chunk_concurrent_maximum: Option<usize>,
        num_threads: Option<usize>,
        direct_io: bool,
        file_handle_cache_size: usize,
    ) -> PyResult<Self> {
        store_config.direct_io(direct_io);
        store_config.file_handle_cache_size(file_handle_cache_size);
        let metadata = serde_json::from_str(array_metadata).map_py_err::<PyTypeError>()?;
        let metadata_v3 = match &metadata {
            ArrayMetadata::V2(v2) => {
                Cow::Owned(array_metadata_v2_to_v3(v2).map_py_err::<PyTypeError>()?)
            }
            ArrayMetadata::V3(v3) => Cow::Borrowed(v3),
        };
        let codec_chain =
            Arc::new(CodecChain::from_metadata(&metadata_v3.codecs).map_py_err::<PyTypeError>()?);
        let codec_options = CodecOptions::default().with_validate_checksums(validate_checksums);

        let chunk_concurrent_minimum =
            chunk_concurrent_minimum.unwrap_or(global_config().chunk_concurrent_minimum());
        let chunk_concurrent_maximum =
            chunk_concurrent_maximum.unwrap_or(rayon::current_num_threads());
        let num_threads = num_threads.unwrap_or(rayon::current_num_threads());

        let store: ReadableWritableListableStorage =
            (&store_config).try_into().map_py_err::<PyTypeError>()?;
        let writable_store = (!store_config.read_only).then(|| store.clone());
        let readable_store: ReadableStorage = store.readable();

        let data_type =
            DataType::from_metadata(&metadata_v3.data_type).map_py_err::<PyTypeError>()?;
        let fill_value = data_type
            .fill_value(&metadata_v3.fill_value, ZarrVersion::V3)
            .map_err(|_| match &metadata {
                ArrayMetadata::V2(metadata) => format!(
                    "incompatible fill value metadata: dtype={}, fill_value={}",
                    metadata.dtype, metadata.fill_value
                ),
                ArrayMetadata::V3(metadata) => format!(
                    "incompatible fill value metadata: data_type={}, fill_value={}",
                    metadata.data_type, metadata.fill_value
                ),
            })
            .map_py_err::<PyTypeError>()?;

        Ok(Self {
            readable_store,
            codec_chain,
            codec_options,
            chunk_concurrent_minimum,
            chunk_concurrent_maximum,
            num_threads,
            fill_value,
            data_type,
            writable_store,
        })
    }

    /// Read the chunk items into `value`.
    ///
    /// With `coalesce_max_gap_bytes` and `coalesce_max_bytes`, partial reads of a chunk read nearby
    /// byte ranges as one range, as zarr-python's `Store.get_ranges` does with these settings.
    #[pyo3(signature = (chunk_descriptions, value, *, coalesce_max_gap_bytes=None, coalesce_max_bytes=None))]
    fn retrieve_chunks_and_apply_index(
        &self,
        py: Python,
        chunk_descriptions: Vec<chunk_item::ChunkItem>, // FIXME: Ref / iterable?
        value: &Bound<'_, PyUntypedArray>,
        coalesce_max_gap_bytes: Option<u64>,
        coalesce_max_bytes: Option<u64>,
    ) -> PyResult<()> {
        // Get input array
        let output = Self::nparray_to_unsafe_cell_slice(value)?;

        // The items of each chunk, in the order the chunks are first seen
        let chunks = group_by_chunk(chunk_descriptions);

        // Adjust the concurrency based on the codec chain and the first chunk description
        let Some((chunk_concurrent_limit, codec_options)) =
            chunks.get_chunk_concurrent_limit_and_codec_options(self)?
        else {
            return Ok(());
        };

        let coalesce = coalesce_max_gap_bytes.zip(coalesce_max_bytes);
        // zarrs reads a box list from a shard element by element, so the runs of a shard are
        // read one by one.
        let box_lists = !self
            .codec_chain
            .array_to_bytes_codec()
            .as_any()
            .is::<ShardingCodec>();

        py.detach(move || {
            // FIXME: the `decode_into` methods only support fixed length data types.
            // For variable length data types, need a codepath with non `_into` methods.
            // Collect all the subsets and copy into value on the Python side?
            // A chunk's partial decoder is built when the chunk is read and dropped once its items
            // are written, so only the chunks being read hold one: a partial decoder of a chunk
            // that its codecs cannot decode in part (e.g. zstd) holds the whole decoded chunk.
            // Building one can read from the store, which may need the GIL to respond.
            let read_chunk = |items: Vec<ChunkItem>| -> PyResult<()> {
                let (whole, partial): (Vec<_>, Vec<_>) =
                    items.iter().partition(|item| is_whole_chunk(item));
                for item in whole {
                    // See zarrs::array::Array::retrieve_chunk_into
                    // SAFETY: chunks represent disjoint array subsets
                    let mut output_view = unsafe { self.output_view(output, item, &item.subset)? };
                    let target = ArrayBytesDecodeIntoTarget::Fixed(&mut output_view);
                    if let Some(chunk_encoded) = self
                        .readable_store
                        .get(&item.key)
                        .map_py_err::<PyRuntimeError>()?
                    {
                        // Decode the encoded data into the output buffer
                        let chunk_encoded: Vec<u8> = chunk_encoded.into();
                        self.codec_chain.decode_into(
                            Cow::Owned(chunk_encoded),
                            &item.shape,
                            &self.data_type,
                            &self.fill_value,
                            target,
                            &codec_options,
                        )
                    } else {
                        // The chunk is missing, write the fill value
                        copy_fill_value_into(&self.data_type, &self.fill_value, target)
                    }
                    .map_codec_err()?;
                }
                if let Some(first) = partial.first() {
                    // See zarrs::array::Array::retrieve_chunk_subset_into
                    let storage_handle = Arc::new(StorageHandle::new(coalesce::coalescing(
                        &self.readable_store,
                        coalesce,
                    )));
                    let input_handle =
                        StoragePartialDecoder::new(storage_handle, first.key.clone());
                    let partial_decoder = self
                        .codec_chain
                        .clone()
                        .partial_decoder(
                            Arc::new(input_handle),
                            &first.shape,
                            &self.data_type,
                            &self.fill_value,
                            &codec_options,
                        )
                        .map_codec_err()?;
                    for item in partial {
                        if item.runs.is_empty() || box_lists {
                            // SAFETY: chunks represent disjoint array subsets
                            let mut output_view =
                                unsafe { self.output_view(output, item, &item.subset)? };
                            let target = ArrayBytesDecodeIntoTarget::Fixed(&mut output_view);
                            if item.runs.is_empty() {
                                partial_decoder.partial_decode_into(
                                    &item.chunk_subset,
                                    target,
                                    &codec_options,
                                )
                            } else {
                                // The runs fill the item's output box in order (see `ChunkItem::runs`)
                                let boxes: Vec<ArraySubset> = item
                                    .runs
                                    .iter()
                                    .map(|(chunk_box, _)| chunk_box.clone())
                                    .collect();
                                partial_decoder.partial_decode_into(&boxes, target, &codec_options)
                            }
                            .map_codec_err()?;
                        } else {
                            for (chunk_box, out_box) in &item.runs {
                                // SAFETY: chunks represent disjoint array subsets, and the runs of
                                // an item disjoint subsets of its output box
                                let mut output_view =
                                    unsafe { self.output_view(output, item, out_box)? };
                                let target = ArrayBytesDecodeIntoTarget::Fixed(&mut output_view);
                                partial_decoder
                                    .partial_decode_into(chunk_box, target, &codec_options)
                                    .map_codec_err()?;
                            }
                        }
                    }
                }
                Ok(())
            };

            iter_concurrent_limit!(chunk_concurrent_limit, chunks, try_for_each, read_chunk)?;

            Ok(())
        })
    }

    fn store_chunks_with_indices(
        &self,
        py: Python,
        chunk_descriptions: Vec<chunk_item::ChunkItem>,
        value: &Bound<'_, PyUntypedArray>,
        write_empty_chunks: bool,
    ) -> PyResult<()> {
        // Fail before decoding anything; the write site checks again by construction.
        self.writable()?;

        enum InputValue<'a> {
            Array(ArrayBytes<'a>),
            Constant(FillValue),
        }

        // Get input array
        let input_slice = Self::nparray_to_slice(value)?;
        let input = if value.ndim() > 0 {
            // FIXME: Handle variable length data types, convert value to bytes and offsets
            InputValue::Array(ArrayBytes::new_flen(Cow::Borrowed(input_slice)))
        } else {
            InputValue::Constant(FillValue::new(input_slice.to_vec()))
        };

        // Adjust the concurrency based on the codec chain and the first chunk description
        let Some((chunk_concurrent_limit, mut codec_options)) =
            chunk_descriptions.get_chunk_concurrent_limit_and_codec_options(self)?
        else {
            return Ok(());
        };
        codec_options.set_store_empty_chunks(write_empty_chunks);

        py.detach(move || {
            let store_chunk = |item: ChunkItem| match &input {
                InputValue::Array(input) => {
                    let chunk_subset_bytes = input
                        .extract_array_subset(
                            &item.subset,
                            bytemuck::must_cast_slice(&item.array_shape),
                            &self.data_type,
                        )
                        .map_codec_err()?;
                    self.store_chunk_subset_bytes(
                        &item,
                        &self.codec_chain,
                        chunk_subset_bytes,
                        &codec_options,
                    )
                }
                InputValue::Constant(constant_value) => {
                    let chunk_subset_bytes = ArrayBytes::new_fill_value(
                        &self.data_type,
                        item.chunk_subset.num_elements(),
                        constant_value,
                    )
                    .map_py_err::<PyRuntimeError>()?;

                    self.store_chunk_subset_bytes(
                        &item,
                        &self.codec_chain,
                        chunk_subset_bytes,
                        &codec_options,
                    )
                }
            };

            iter_concurrent_limit!(
                chunk_concurrent_limit,
                chunk_descriptions,
                try_for_each,
                store_chunk
            )?;

            Ok(())
        })
    }
}

/// A Python module implemented in Rust.
#[pymodule]
pub mod _internal {
    #[pymodule_export]
    #[allow(non_upper_case_globals)]
    const __version__: &str = env!("CARGO_PKG_VERSION");
    #[pymodule_export]
    use super::CodecPipelineImpl;
    #[pymodule_export]
    use super::chunk_item::ChunkItem;
}

define_stub_info_gatherer!(stub_info);
