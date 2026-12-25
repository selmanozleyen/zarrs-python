//! Reading a batch through zarrs' sans-I/O driver: one `retrieve_chunks_into` call per batch.
//!
//! zarrs schedules the batch: with more chunks (shards) than decoders, a chunk whose bytes the store
//! serves without waiting (e.g. from the page cache) is read and decoded on Rayon, and any other is
//! read on a reader thread, its decodes running on Rayon; otherwise the chunks are read and decoded
//! on Rayon. Inside a shard, the sharding planner reads the index, coalesces the subchunk byte
//! ranges and plans one decode per subchunk for all of the boxes it holds.
//!
//! What is left here is what zarrs cannot know: where in the output each shard's boxes go.
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use itertools::izip;
use pyo3::PyResult;
use pyo3::exceptions::PyRuntimeError;
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use unsafe_cell_slice::UnsafeCellSlice;
use zarrs::array::codec::driver::{ChunkRead, PreparedSlot, retrieve_chunks_into};
use zarrs::array::codec::plan::PlanIndexer;
use zarrs::array::{
    ArrayBytesFixedDisjointView, ArrayBytesTarget, ArraySubset, Indexer, Resources, ravel_indices,
};
use zarrs::storage::{ReadCoalescing, ReadHints, StoreKey};

use crate::CodecPipelineImpl;
use crate::chunk_item::ReadItem;
use crate::store::MAX_COALESCED_BYTES;
use crate::utils::PyErrExt as _;

/// The fewest readers by default: a networked or parallel file system or an object store serves
/// many requests at once, each with real latency. zarrs caps its readers at 128.
const READ_WORKERS_FLOOR: usize = 64;

/// The largest decoded chunk whose decode buffer a thread keeps for its next read of part of a
/// chunk of that size, by default: each thread keeps at most one.
const KEPT_DECODE_BUFFER_BYTES: usize = 8 << 20;

/// The read knobs, each one of zarrs' `Resources`; unset keeps zarrs' default, except as noted.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReadConfig {
    /// `io_target`: reader threads for the chunks whose reads would wait (default the number of
    /// cores, at least [`READ_WORKERS_FLOOR`]).
    pub io_target: Option<usize>,
    /// `compute_target`: Rayon threads for decodes.
    pub compute_target: Option<usize>,
    /// `fetched_bytes_limit`: fetched but not yet decoded bytes.
    pub fetched_bytes_limit: Option<usize>,
    /// `read_coalescing`'s gap: byte ranges of a value this close are read as one request by a
    /// reader (default: the store's hint, wider for a chunk the store found would block). zarrs
    /// reads without waiting as the store hints.
    pub gap_bytes: Option<u64>,
    /// `kept_decode_buffer_limit`: the largest decoded chunk whose decode buffer a thread keeps for
    /// its next read of part of a chunk (default [`KEPT_DECODE_BUFFER_BYTES`]; `0` keeps none).
    pub kept_decode_buffer_bytes: Option<usize>,
}

impl ReadConfig {
    /// The `Resources` of a read of a store with `hints`.
    ///
    /// A thread or byte count knob of `0` is unset; a gap of `0` merges only touching ranges.
    fn resources(self, hints: ReadHints) -> Resources {
        static CORES: OnceLock<usize> = OnceLock::new();
        let set = |knob: Option<usize>| knob.filter(|&n| n > 0);
        let io_target = set(self.io_target).unwrap_or_else(|| {
            let cores = *CORES.get_or_init(|| {
                std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
            });
            cores.max(READ_WORKERS_FLOOR)
        });
        let mut resources = Resources::default()
            .with_io_target(io_target)
            .with_kept_decode_buffer_limit(
                self.kept_decode_buffer_bytes
                    .unwrap_or(KEPT_DECODE_BUFFER_BYTES),
            );
        if let Some(compute_target) = set(self.compute_target) {
            resources = resources.with_compute_target(compute_target);
        }
        if let Some(limit) = set(self.fetched_bytes_limit) {
            resources = resources.with_fetched_bytes_limit(Some(limit));
        }
        // Only the gap differs from the store's hint for reads that wait.
        if let Some(gap) = self.gap_bytes {
            let max_bytes = hints
                .coalescing
                .map_or(MAX_COALESCED_BYTES, |c| c.max_coalesced_bytes);
            resources = resources.with_read_coalescing(Some(ReadCoalescing::new(gap, max_bytes)));
        }
        resources
    }
}

/// The prepared decoder slot (the index) of each shard read so far, never evicted.
pub(crate) type PreparedCache = Mutex<HashMap<StoreKey, Arc<PreparedSlot>>>;

/// The indexer of a shard's `placement` and the view of `output`, of `output_shape`, or of its
/// scratch buffer, that it is decoded into.
///
/// # Safety
/// `prove_boxes` holds for the boxes of `placement` and `output`: every output box is in the
/// output and disjoint from every other. A scratch buffer has this one view.
unsafe fn placement_view<'p, 'o>(
    placement: &'p mut Placement<'_>,
    output: UnsafeCellSlice<'o, u8>,
    output_shape: &[u64],
    element_size: usize,
) -> PyResult<(&'p dyn Indexer, ArrayBytesFixedDisjointView<'p>)>
where
    'o: 'p,
{
    let (indexer, view): (&dyn Indexer, _) = match placement {
        // SAFETY (each view): as the caller ensures
        Placement::Box(in_box, out_box) => (*in_box, unsafe {
            ArrayBytesFixedDisjointView::new(output, element_size, output_shape, (*out_box).clone())
        }),
        Placement::Run(in_boxes, run) => (&*in_boxes, unsafe {
            ArrayBytesFixedDisjointView::new(
                output,
                element_size,
                &[output_shape.iter().product()],
                ArraySubset::new_with_ranges(std::slice::from_ref(run)),
            )
        }),
        Placement::Scatter {
            in_boxes, scratch, ..
        } => {
            let len = (scratch.len() / element_size) as u64;
            (&*in_boxes, unsafe {
                ArrayBytesFixedDisjointView::new(
                    UnsafeCellSlice::new(scratch),
                    element_size,
                    &[len],
                    ArraySubset::new_with_shape(vec![len]),
                )
            })
        }
    };
    Ok((indexer, view.map_err(view_err)?))
}

/// A box of a shard and the box of the output its elements land in, of the same shape.
type BoxPair = (ArraySubset, ArraySubset);

/// Where the elements of a shard's box list go.
#[derive(Debug)]
enum Placement<'a> {
    /// One box, decoded straight into its (possibly strided) output box.
    Box(&'a ArraySubset, &'a ArraySubset),
    /// Boxes that, in this order, land on the output elements `run` in order.
    Run(Vec<&'a ArraySubset>, Range<u64>),
    /// Boxes decoded, in this order, into `scratch`, then copied to their output boxes.
    Scatter {
        in_boxes: Vec<&'a ArraySubset>,
        out_boxes: Vec<&'a ArraySubset>,
        scratch: Vec<u8>,
    },
}

fn view_err(e: impl std::fmt::Display) -> pyo3::PyErr {
    PyRuntimeError::new_err(e.to_string())
}

impl CodecPipelineImpl {
    /// Read and decode `items` into `output`, of `output_shape`, with one zarrs call: each
    /// shard's boxes as one box list.
    pub(crate) fn retrieve_chunk_units(
        &self,
        items: &[ReadItem],
        output_shape: &[u64],
        output: UnsafeCellSlice<'_, u8>,
        config: ReadConfig,
    ) -> PyResult<()> {
        let element_size = self.element_size()?;
        prove_boxes(items, output_shape, output.len(), element_size)?;
        let mut placements = items
            .iter()
            .map(|item| place(&item.boxes, output_shape, element_size))
            .collect::<PyResult<Vec<_>>>()?;

        let slots: Vec<Option<Arc<PreparedSlot>>> = match &self.prepared {
            Some(cache) => {
                let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
                items
                    .iter()
                    .map(|item| Some(Arc::clone(cache.entry(item.key.clone()).or_default())))
                    .collect()
            }
            None => vec![None; items.len()],
        };

        let mut reads = Vec::with_capacity(items.len());
        for ((item, placement), slot) in items.iter().zip(&mut placements).zip(&slots) {
            // SAFETY: `prove_boxes` holds for `items` and `output`.
            let (indexer, view) =
                unsafe { placement_view(placement, output, output_shape, element_size) }?;
            reads.push(ChunkRead {
                key: item.key.clone(),
                shape: item.shard_shape.clone(),
                indexer: PlanIndexer::Borrowed(indexer),
                target: ArrayBytesTarget::from(view),
                prepared: slot.as_deref(),
            });
        }

        let resources = config.resources(self.readable_store.read_hints());
        let result = retrieve_chunks_into(
            &self.codec_chain,
            &self.readable_store,
            reads,
            &self.codec_options,
            &resources,
        )
        .map_py_err::<PyRuntimeError>();
        // Forget the slots this read left empty: whole reads, missing shards, failures.
        if let Some(cache) = &self.prepared {
            let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
            for item in items {
                if cache.get(&item.key).is_some_and(|slot| !slot.is_filled()) {
                    cache.remove(&item.key);
                }
            }
        }
        result?;

        // Copy each scratch buffer, box by box, to its output boxes: on Rayon only if there are
        // bytes enough for tasks of at least zarrs' offload threshold each, as zarrs offloads a
        // decode step, else on this thread. A parallel loop wakes every Rayon thread, which spin a
        // while before sleeping, and most reads (e.g. of sorted rows) have no scratch to copy.
        let threshold = resources
            .compute_offload_threshold()
            .map_or(usize::MAX, |bytes| {
                usize::try_from(bytes).unwrap_or(usize::MAX)
            });
        let scatters: Vec<(Vec<&ArraySubset>, Vec<u8>)> = placements
            .into_iter()
            .filter_map(|placement| match placement {
                Placement::Scatter {
                    out_boxes, scratch, ..
                } => Some((out_boxes, scratch)),
                Placement::Box(..) | Placement::Run(..) => None,
            })
            .collect();
        let bytes: usize = scatters.iter().map(|(_, scratch)| scratch.len()).sum();
        let scatter = |(out_boxes, scratch): (Vec<&ArraySubset>, Vec<u8>)| -> PyResult<()> {
            let mut at = 0;
            for out_box in out_boxes {
                let n = usize::try_from(out_box.num_elements()).map_err(view_err)? * element_size;
                // SAFETY: as above; the read that wrote the output has ended.
                let mut view = unsafe {
                    ArrayBytesFixedDisjointView::new(
                        output,
                        element_size,
                        output_shape,
                        out_box.clone(),
                    )
                }
                .map_err(view_err)?;
                view.copy_from_slice(&scratch[at..at + n])
                    .map_err(view_err)?;
                at += n;
            }
            Ok(())
        };
        if scatters.len() < 2 || bytes / 2 < threshold {
            scatters.into_iter().try_for_each(scatter)
        } else {
            // Scatters enough for a task of about the threshold each
            let per_task = threshold
                .saturating_mul(scatters.len())
                .div_ceil(bytes)
                .max(1);
            scatters
                .into_par_iter()
                .with_min_len(per_task)
                .try_for_each(scatter)
        }
    }
}

/// The elements `start..start + len` of an output with `shape` that `out_box` covers, if they
/// are contiguous in C order.
fn contiguous_run(out_box: &ArraySubset, shape: &[u64]) -> Option<(u64, u64)> {
    let box_shape = out_box.shape();
    // Axes after the last partial one must be whole, and axes before it of extent one.
    if let Some(partial) = (0..shape.len()).rev().find(|&k| box_shape[k] != shape[k])
        && box_shape[..partial].iter().any(|&d| d != 1)
    {
        return None;
    }
    Some((
        ravel_indices(out_box.start(), shape)?,
        out_box.num_elements(),
    ))
}

/// Decide where a shard's boxes go: straight into the output when one box, or boxes that land
/// on consecutive output elements in order; through scratch otherwise.
fn place<'a>(
    boxes: &'a [BoxPair],
    output_shape: &[u64],
    element_size: usize,
) -> PyResult<Placement<'a>> {
    if let [(in_box, out_box)] = boxes {
        return Ok(Placement::Box(in_box, out_box));
    }
    let mut sorted: Vec<&BoxPair> = boxes.iter().collect();
    sorted.sort_by_key(|(_, o)| ravel_indices(o.start(), output_shape).unwrap_or(u64::MAX));
    let mut run: Option<(u64, u64)> = None;
    for (_, o) in &sorted {
        match (contiguous_run(o, output_shape), run) {
            (Some(next), None) => run = Some(next),
            (Some((start, len)), Some((run_start, run_len))) if start == run_start + run_len => {
                run = Some((run_start, run_len + len));
            }
            _ => {
                let len: u64 = boxes.iter().map(|(b, _)| b.num_elements()).sum();
                let bytes = usize::try_from(len).map_err(view_err)? * element_size;
                return Ok(Placement::Scatter {
                    in_boxes: boxes.iter().map(|(b, _)| b).collect(),
                    out_boxes: boxes.iter().map(|(_, o)| o).collect(),
                    scratch: vec![0u8; bytes],
                });
            }
        }
    }
    let (start, len) = run.unwrap_or((0, 0));
    Ok(Placement::Run(
        sorted.into_iter().map(|(b, _)| b).collect(),
        start..start + len,
    ))
}

/// Check that the items' output boxes are in an output of `output_shape`, disjoint, and cover
/// it, so the output is never written out of bounds, raced on, or returned partly uninitialised.
fn prove_boxes(
    items: &[ReadItem],
    output_shape: &[u64],
    output_len: usize,
    element_size: usize,
) -> PyResult<()> {
    let bad = |message: String| PyRuntimeError::new_err(message);
    let mut boxes: Vec<(&StoreKey, &[u64], &[u64])> = Vec::new();
    let mut total = 0u64;
    for item in items {
        for (_, out_box) in &item.boxes {
            let (start, shape) = (out_box.start(), out_box.shape());
            if start.len() != output_shape.len()
                || izip!(start, shape, output_shape).any(|(s, n, e)| s + n > *e)
            {
                return Err(bad(format!(
                    "{}: an output box is past the output",
                    item.key
                )));
            }
            total += out_box.num_elements();
            boxes.push((&item.key, start, shape));
        }
    }
    if usize::try_from(total)
        .ok()
        .and_then(|t| t.checked_mul(element_size))
        != Some(output_len)
    {
        return Err(bad(format!(
            "the boxes hold {total} elements, the output {output_len} bytes; the rest would be \
             returned uninitialised"
        )));
    }
    // Disjoint, by a sweep along axis 0: only boxes still open there can overlap the next.
    let end = |(_, start, shape): &(&StoreKey, &[u64], &[u64]), k: usize| start[k] + shape[k];
    boxes.sort_unstable_by_key(|b| b.1.first().copied());
    let mut open: Vec<usize> = Vec::new();
    for i in 0..boxes.len() {
        let (key, start, _) = boxes[i];
        if start.is_empty() {
            continue;
        }
        open.retain(|&j| end(&boxes[j], 0) > start[0]);
        if let Some(&j) = open.iter().find(|&&j| {
            (0..start.len())
                .all(|k| start[k] < end(&boxes[j], k) && boxes[j].1[k] < end(&boxes[i], k))
        }) {
            return Err(bad(format!(
                "{key} and {} write overlapping output boxes",
                boxes[j].0
            )));
        }
        open.push(i);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(b: [Range<u64>; 2], o: [Range<u64>; 2]) -> BoxPair {
        (
            ArraySubset::new_with_ranges(&b),
            ArraySubset::new_with_ranges(&o),
        )
    }

    #[test]
    fn rows_landing_in_order_are_one_run() {
        // Rows 9 and 3 of a shard, landing on output rows 1 and 0.
        let boxes = vec![
            pair([9..10, 0..8], [1..2, 0..8]),
            pair([3..4, 0..8], [0..1, 0..8]),
        ];
        let Ok(Placement::Run(in_boxes, run)) = place(&boxes, &[2, 8], 4) else {
            panic!("rows landing in order are one run");
        };
        assert_eq!(in_boxes, vec![&boxes[1].0, &boxes[0].0]);
        assert_eq!(run, 0..16);
    }

    #[test]
    fn column_slices_scatter() {
        // Columns 2..6 of rows 3 and 9: not contiguous in the output.
        let boxes = vec![
            pair([3..4, 2..6], [0..1, 0..4]),
            pair([9..10, 2..6], [1..2, 0..4]),
        ];
        assert!(matches!(
            place(&boxes, &[2, 8], 4),
            Ok(Placement::Scatter { .. })
        ));
        // But they are if the output is just those columns.
        assert!(matches!(place(&boxes, &[2, 4], 4), Ok(Placement::Run(..))));
    }
}
