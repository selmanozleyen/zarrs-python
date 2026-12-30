#![warn(clippy::pedantic)]
#![allow(clippy::module_name_repetitions)]

use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::Arc;

use chunk_item::ChunkItem;
use numpy::npyffi::PyArrayObject;
use numpy::{
    PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::define_stub_info_gatherer;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use rayon_iter_concurrent_limit::iter_concurrent_limit;
use zarrs::array::ArraySubsetTraits;
use zarrs::array::{
    ArrayBytes, ArrayMetadata, ArrayToBytesCodecTraits, CodecChain, CodecChainBound, CodecOptions,
    CodecSpecificOptions, ComputeResources, CowBytes, DataType, FillValue, ValidateChecksums,
    update_array_bytes,
};
use zarrs::config::global_config;
use zarrs::convert::array_metadata_v2_to_v3;
use zarrs::storage::{SyncReadableStorage, SyncReadableWritableListableStorage};

mod chunk_item;
mod concurrency;
mod fork;
mod read_driver;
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
    read_driver: read_driver::ReadDriver,
    local_max_coalesced_bytes: Option<u64>,
    read_backend: store::ReadBackend,
    /// Read handle, deliberately the READ-ONLY type: `set`/`erase` are not in its interface,
    /// so the only way to reach a write is `writable()`.
    pub(crate) readable_store: SyncReadableStorage,
    /// The writable handle -- `None` when zarr-python opened the store read-only. Same object
    /// as `readable_store`; the read-only case simply never keeps a writable view of it.
    pub(crate) writable_store: Option<SyncReadableWritableListableStorage>,
    pub(crate) codec_chain: Arc<CodecChainBound>,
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
        codec_chain: &CodecChainBound,
        codec_options: CodecOptions,
        resources: &ComputeResources,
    ) -> PyResult<ArrayBytes<'a>> {
        let value_encoded = self
            .readable_store
            .get(&item.key)
            .map_py_err::<PyRuntimeError>()?;
        let value_decoded = if let Some(value_encoded) = value_encoded {
            codec_chain
                .decode(
                    CowBytes::Shared(value_encoded),
                    &item.shape,
                    &codec_options,
                    resources,
                )
                .map_codec_err()?
                .into_owned()
        } else {
            ArrayBytes::new_fill_value(&self.data_type, item.num_elements, &self.fill_value)
                .map_py_err::<PyRuntimeError>()?
        };
        Ok(value_decoded)
    }

    /// The writable store, or zarr-python's own refusal, verbatim.
    fn writable(&self) -> PyResult<&SyncReadableWritableListableStorage> {
        self.writable_store.as_ref().ok_or_else(|| {
            PyValueError::new_err("store was opened in read-only mode and does not support writing")
        })
    }

    fn store_chunk_bytes(
        &self,
        item: &ChunkItem,
        codec_chain: &CodecChainBound,
        value_decoded: ArrayBytes,
        codec_options: CodecOptions,
        resources: &ComputeResources,
    ) -> PyResult<()> {
        value_decoded
            .validate(item.num_elements, &self.data_type)
            .map_codec_err()?;

        let store = self.writable()?;

        if value_decoded.is_fill_value(&self.fill_value) {
            store.erase(&item.key).map_py_err::<PyRuntimeError>()
        } else {
            let value_encoded = codec_chain
                .encode(value_decoded, &item.shape, &codec_options, resources)
                .map_codec_err()?;

            // Store the encoded chunk
            store
                .set(&item.key, value_encoded)
                .map_py_err::<PyRuntimeError>()
        }
    }

    fn store_chunk_subset_bytes(
        &self,
        item: &ChunkItem,
        codec_chain: &CodecChainBound,
        chunk_subset_bytes: ArrayBytes,
        codec_options: CodecOptions,
        resources: &ComputeResources,
    ) -> PyResult<()> {
        let array_shape = &item.shape;
        let chunk_subset = &item.source;
        if !chunk_subset.inbounds_shape(bytemuck::must_cast_slice(array_shape)) {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "chunk subset ({chunk_subset}) is out of bounds for array shape ({array_shape:?})"
            )));
        }
        if chunk_subset.is_whole(bytemuck::must_cast_slice(array_shape)) {
            // Fast path if the chunk subset spans the entire chunk, no read required
            self.store_chunk_bytes(
                item,
                codec_chain,
                chunk_subset_bytes,
                codec_options,
                resources,
            )
        } else {
            // Validate the chunk subset bytes
            chunk_subset_bytes
                .validate(chunk_subset.num_elements(), &self.data_type)
                .map_codec_err()?;

            // Retrieve the chunk
            let chunk_bytes_old =
                self.retrieve_chunk_bytes(item, codec_chain, codec_options, resources)?;

            // Update the chunk
            let chunk_bytes_new = update_array_bytes(
                chunk_bytes_old,
                bytemuck::must_cast_slice(array_shape),
                chunk_subset,
                &chunk_subset_bytes,
                &self.data_type,
            )
            .map_codec_err()?;

            // Store the updated chunk
            self.store_chunk_bytes(item, codec_chain, chunk_bytes_new, codec_options, resources)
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

    fn output_bytes<'a>(
        value: &'a mut numpy::PyReadwriteArrayDyn<'_, u8>,
    ) -> PyResult<&'a mut [MaybeUninit<u8>]> {
        if !value.is_c_contiguous() {
            return Err(PyErr::new::<PyValueError, _>(
                "input array must be C contiguous",
            ));
        }
        // SAFETY: the exclusive NumPy byte borrow covers this contiguous buffer
        // until all scoped workers drain. Its contents can be uninitialized.
        Ok(unsafe {
            std::slice::from_raw_parts_mut(value.data().cast::<MaybeUninit<u8>>(), value.len())
        })
    }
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
        read_workers=None, decode_workers=None,
        read_ahead_bytes=512 << 20, kept_decode_buffer_bytes=512 << 20,
        shard_index_cache_size=0, local_uncompressed_partial_max_gap_bytes=None,
        uncompressed_split_min_avg_gap_bytes=65536, local_max_coalesced_bytes=None,
    ))]
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        array_metadata: &str,
        mut store_config: StoreConfig,
        validate_checksums: bool,
        chunk_concurrent_minimum: Option<usize>,
        chunk_concurrent_maximum: Option<usize>,
        num_threads: Option<usize>,
        direct_io: bool,
        file_handle_cache_size: usize,
        read_workers: Option<usize>,
        decode_workers: Option<usize>,
        read_ahead_bytes: usize,
        kept_decode_buffer_bytes: usize,
        shard_index_cache_size: usize,
        local_uncompressed_partial_max_gap_bytes: Option<u64>,
        uncompressed_split_min_avg_gap_bytes: u64,
        local_max_coalesced_bytes: Option<u64>,
    ) -> PyResult<Self> {
        fork::check_process_id()?;
        for (name, value) in [
            ("read_workers", read_workers),
            ("decode_workers", decode_workers),
            ("read_ahead_bytes", Some(read_ahead_bytes)),
        ] {
            if value == Some(0) {
                return Err(PyValueError::new_err(format!(
                    "codec_pipeline.{name} must be positive"
                )));
            }
        }
        store_config.direct_io(direct_io);
        store_config.file_handle_cache_size(file_handle_cache_size);
        let metadata = serde_json::from_str(array_metadata).map_py_err::<PyTypeError>()?;
        let metadata_v3 = match &metadata {
            ArrayMetadata::V2(v2) => {
                Cow::Owned(array_metadata_v2_to_v3(v2).map_py_err::<PyTypeError>()?)
            }
            ArrayMetadata::V3(v3) => Cow::Borrowed(v3),
        };
        let codec_options =
            CodecOptions::default().with_validate_checksums(if validate_checksums {
                ValidateChecksums::Always
            } else {
                ValidateChecksums::Never
            });

        let chunk_concurrent_minimum =
            chunk_concurrent_minimum.unwrap_or(global_config().chunk_concurrent_minimum());
        let chunk_concurrent_maximum =
            chunk_concurrent_maximum.unwrap_or(rayon::current_num_threads());
        let num_threads = num_threads.unwrap_or(rayon::current_num_threads());

        let (store, read_backend) = store_config.open().map_py_err::<PyTypeError>()?;
        let writable_store = (!store_config.read_only).then(|| store.clone());
        let readable_store: SyncReadableStorage = store.readable();

        let data_type =
            DataType::from_metadata(&metadata_v3.data_type).map_py_err::<PyTypeError>()?;
        let fill_value = data_type
            .fill_value_v3(&metadata_v3.fill_value)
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
        let codec_chain = CodecChain::from_metadata(&metadata_v3.codecs)
            .map_py_err::<PyTypeError>()?
            .with_context(
                data_type.clone(),
                Some(fill_value.clone()),
                &CodecSpecificOptions::default(),
            )
            .map_py_err::<PyTypeError>()?;

        let reader = read_driver::ChunkReader::new(
            Arc::clone(&codec_chain),
            codec_options,
            kept_decode_buffer_bytes,
            match read_backend {
                store::ReadBackend::Local(_) => local_uncompressed_partial_max_gap_bytes,
                store::ReadBackend::Async(_) => None,
            },
            uncompressed_split_min_avg_gap_bytes,
            if store_config.read_only {
                shard_index_cache_size
            } else {
                0
            },
        );
        Ok(Self {
            readable_store,
            read_backend,
            local_max_coalesced_bytes,
            read_driver: read_driver::ReadDriver::new(
                read_workers,
                decode_workers,
                read_ahead_bytes,
                reader,
                num_threads,
                chunk_concurrent_maximum,
            ),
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

    #[pyo3(signature=(chunk_descriptions,value,coalescing=None))]
    fn retrieve_chunks_and_apply_index(
        &self,
        py: Python,
        chunk_descriptions: Vec<ChunkItem>,
        value: &Bound<'_, PyUntypedArray>,
        coalescing: Option<(u64, u64)>,
    ) -> PyResult<()> {
        fork::check_process_id()?;
        let size = self
            .data_type
            .as_fixed()
            .ok_or_else(|| PyTypeError::new_err("fixed-size output required"))?
            .size();
        if value.dtype().itemsize() != size
            || value.dtype().has_object()
            || Self::py_untyped_array_to_array_object(value).flags
                & numpy::npyffi::NPY_ARRAY_WRITEABLE
                == 0
        {
            return Err(PyValueError::new_err(
                "incompatible or read-only output buffer",
            ));
        }
        // Register the output with rust-numpy for the full detached operation.
        // A byte view preserves the backing allocation for every fixed-size dtype.
        let base = if value.ndim() == 0 {
            value.call_method1("reshape", (1,))?
        } else {
            value.clone().into_any()
        };
        let bytes = base
            .call_method1("view", ("u1",))?
            .cast_into::<PyArrayDyn<u8>>()?;
        // An ndarray subclass can override view or reshape and return a copy.
        if bytes.data()
            != Self::py_untyped_array_to_array_object(value)
                .data
                .cast::<u8>()
            || !value.is_c_contiguous()
        {
            return Err(PyValueError::new_err(
                "output byte view must share the contiguous output buffer",
            ));
        }
        let mut borrow = bytes
            .try_readwrite()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        // Basic indexing can drop axes. The descriptors restore them as length-one
        // dimensions, which do not change the layout of a C-contiguous buffer.
        let Some(first) = chunk_descriptions.first() else {
            return if value.len() == 0 {
                Ok(())
            } else {
                Err(PyValueError::new_err("missing slice descriptors"))
            };
        };
        let shape = bytemuck::must_cast_slice::<_, u64>(&first.array_shape).to_vec();
        let actual = value.shape().iter().map(|&n| n as u64);
        if shape
            .iter()
            .copied()
            .filter(|&n| n != 1)
            .ne(actual.filter(|&n| n != 1))
        {
            return Err(PyRuntimeError::new_err("invalid slice projection"));
        }
        let data = Self::output_bytes(&mut borrow)?;
        py.detach(move || {
            self.read_projections(chunk_descriptions, &shape, data, coalescing)
                .map_codec_err()
        })
    }

    fn store_chunks_with_indices(
        &self,
        py: Python,
        chunk_descriptions: Vec<chunk_item::ChunkItem>,
        value: &Bound<'_, PyUntypedArray>,
        write_empty_chunks: bool,
    ) -> PyResult<()> {
        enum InputValue<'a> {
            Array(ArrayBytes<'a>),
            Constant(FillValue),
        }

        fork::check_process_id()?;
        if chunk_descriptions.iter().any(|item| item.indexed.is_some()) {
            return Err(PyValueError::new_err("indexed descriptors are read only"));
        }
        // Fail before decoding anything; the write site checks again by construction.
        self.writable()?;

        // Get input array
        let input_slice = Self::nparray_to_slice(value)?;
        let input = if value.ndim() > 0 {
            // FIXME: Handle variable length data types, convert value to bytes and offsets
            InputValue::Array(ArrayBytes::new_flen(CowBytes::Borrowed(input_slice)))
        } else {
            InputValue::Constant(FillValue::new(input_slice.to_vec()))
        };

        // Adjust the concurrency based on the codec chain and the first chunk description
        let Some((chunk_concurrent_limit, mut codec_options, resources)) =
            chunk_descriptions.get_chunk_concurrent_limit_and_codec_options(self)?
        else {
            return Ok(());
        };
        codec_options.set_store_empty_chunks(write_empty_chunks);

        py.detach(move || {
            let store_chunk = |item: ChunkItem| {
                let bytes = match &input {
                    InputValue::Array(input) => input
                        .extract_array_subset(
                            &item.output,
                            bytemuck::must_cast_slice(&item.array_shape),
                            &self.data_type,
                        )
                        .map_codec_err()?,
                    InputValue::Constant(value) => ArrayBytes::new_fill_value(
                        &self.data_type,
                        item.source.num_elements(),
                        value,
                    )
                    .map_py_err::<PyRuntimeError>()?,
                };
                self.store_chunk_subset_bytes(
                    &item,
                    &self.codec_chain,
                    bytes,
                    codec_options,
                    resources.compute(),
                )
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
