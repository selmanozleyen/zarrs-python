use std::sync::OnceLock;

use pyo3::PyResult;
use pyo3::exceptions::PyRuntimeError;

/// Raise in a process forked after its parent used zarrs: the pools' threads do not survive
/// a fork, so a read there would wait on them forever.
pub(crate) fn check() -> PyResult<()> {
    // ponytail: a pid check; a grandchild that gets its dead grandparent's pid back passes it.
    static ARMED: OnceLock<u32> = OnceLock::new();
    if *ARMED.get_or_init(std::process::id) == std::process::id() {
        return Ok(());
    }
    Err(PyRuntimeError::new_err(
        "zarrs was used in the parent of this forked process, and its worker threads do not \
         survive a fork. Start worker processes with the 'spawn' or 'forkserver' method \
         instead.",
    ))
}
