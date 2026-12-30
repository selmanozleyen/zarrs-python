use std::ops::Range;

use itertools::{Either, Itertools};
use numpy::{PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PySlice;

use crate::chunk_item::slice_to_range;

// Borrow integer coordinates only during translation. The reader still receives
// ordinary source and output rectangles, with no vectors to retain or clone.
enum Axis<'a> {
    Range(Range<u64>),
    Indexed(&'a [i64]),
}

impl Axis<'_> {
    fn coordinates(&self) -> impl Iterator<Item = u64> + '_ {
        match self {
            Self::Range(range) => Either::Left(range.clone()),
            Self::Indexed(indices) => Either::Right(indices.iter().map(|&i| i.cast_unsigned())),
        }
    }
}

fn indices<'a>(array: &'a PyReadonlyArray1<'_, i64>) -> Option<Axis<'a>> {
    array.data().is_aligned().then_some(())?;
    Some(Axis::Indexed(array.as_slice().ok()?))
}

pub(crate) fn paired_runs(
    source: &PyReadonlyArray1<'_, i64>,
    destination: &Bound<'_, PyAny>,
    source_len: u64,
    output_len: isize,
) -> Option<Vec<(u64, u64, u64)>> {
    let count = source.len();
    let bound = u64::try_from(output_len).ok()?;
    let source = indices(source)?;
    let positions;
    let output = if let Ok(slice) = destination.cast::<PySlice>() {
        Axis::Range(slice_to_range(slice, output_len).ok()?)
    } else {
        positions = destination.extract().ok()?;
        indices(&positions)?
    };
    let words = if matches!(output, Axis::Indexed(_)) {
        count * 2
    } else {
        count
    };
    let mut runs: Vec<(u64, u64, u64)> = Vec::new();
    let mut end = 0;
    for pair in source.coordinates().zip_longest(output.coordinates()) {
        let itertools::EitherOrBoth::Both(src, dst) = pair else {
            return None;
        };
        // Increasing destinations also prove disjointness within this chunk.
        if src >= source_len || dst >= bound || dst < end {
            return None;
        }
        if let Some((start, _, len)) = runs.last_mut()
            && dst == end
            && *start + *len == src
        {
            *len += 1;
        } else {
            // One run is already supported. Otherwise require a smaller
            // description than the original vectors (start, output, length).
            if !runs.is_empty() && (runs.len() + 1) * 3 >= words {
                return None;
            }
            runs.push((src, dst, 1));
        }
        end = dst + 1;
    }
    (!runs.is_empty()).then_some(runs)
}
