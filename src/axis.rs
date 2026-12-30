use itertools::{Either, EitherOrBoth, Itertools};
use numpy::{PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PySlice;

use crate::chunk_item::slice_to_range;

fn indices<'a>(array: &'a PyReadonlyArray1<'_, i64>) -> Option<impl Iterator<Item = u64> + 'a> {
    array.data().is_aligned().then_some(())?;
    Some(array.as_slice().ok()?.iter().map(|&i| i.cast_unsigned()))
}

// Every pair describes a source slice and an equally long output slice.
// The caller checks output disjointness across the whole batch before dispatch.
pub(crate) fn paired_runs(
    source: &PyReadonlyArray1<'_, i64>,
    destination: &Bound<'_, PyAny>,
    source_len: u64,
    output_len: isize,
) -> Option<Vec<(u64, u64, u64)>> {
    let bound = u64::try_from(output_len).ok()?;
    let positions;
    let output = if let Ok(slice) = destination.cast::<PySlice>() {
        Either::Left(slice_to_range(slice, output_len).ok()?)
    } else {
        positions = destination.extract().ok()?;
        Either::Right(indices(&positions)?)
    };

    let mut runs: Vec<(u64, u64, u64)> = Vec::new();
    for pair in indices(source)?.zip_longest(output) {
        let EitherOrBoth::Both(src, dst) = pair else {
            return None;
        };
        if src >= source_len || dst >= bound {
            return None;
        }
        if let Some((start, position, len)) = runs.last_mut()
            && *start + *len == src
            && *position + *len == dst
        {
            *len += 1;
        } else {
            runs.push((src, dst, 1));
        }
    }

    // Sort whole runs rather than individual coordinates. Keep repeated
    // sources and carry their destinations through the permutation.
    runs.sort_unstable_by_key(|&(src, dst, _)| (src, dst));
    (!runs.is_empty()).then_some(runs)
}
