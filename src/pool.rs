//! Worker pools that serve one queue each: reads on one, decodes on another.
use std::sync::{Arc, Mutex, OnceLock};

use pyo3::PyResult;
use pyo3::exceptions::PyRuntimeError;

/// The cores this process may use, looked up once: on Linux each lookup reads the cgroup
/// quota files, which every read call would otherwise pay.
pub(crate) fn default_pool_size() -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES
        .get_or_init(|| std::thread::available_parallelism().map_or(8, std::num::NonZeroUsize::get))
}

/// Reads kept in flight however few the cores; an idle reader is a parked thread.
pub(crate) const READ_FLOOR: usize = 64;

/// Default `(read, decode)` widths: decoders get every core up to 16 and half of them past that.
pub(crate) fn default_widths(cores: usize) -> (usize, usize) {
    (
        cores.max(READ_FLOOR),
        if cores <= 16 { cores } else { cores / 2 },
    )
}

type QueueTask = Box<dyn FnOnce() + Send + 'static>;
type Panic = Box<dyn std::any::Any + Send>;

/// Worker threads serving one queue, built once and never resized.
///
/// An idle worker waits on a stack, and a new task wakes the one that went idle last. A light
/// load (one chunk per call) then stays on the few threads whose stacks, caches and malloc
/// arenas are warm, rather than rotating through every thread of a 64-wide read pool; a
/// backlog still wakes as many as there are tasks.
pub(crate) struct QueuePool {
    shared: Arc<PoolShared>,
    width: usize,
}

struct PoolShared {
    state: Mutex<PoolState>,
    threads: OnceLock<Vec<std::thread::Thread>>,
}

#[derive(Default)]
struct PoolState {
    tasks: std::collections::VecDeque<QueueTask>,
    /// Idle workers, most recently idle last.
    idle: Vec<usize>,
    /// Whether each worker is on `idle`, so a spurious wakeup neither pushes it twice nor
    /// leaves a busy worker there to be woken in place of an idle one.
    parked: Vec<bool>,
    /// Workers woken and not yet back at the queue, and which they are: a task already has a
    /// worker on its way while there are no more queued tasks than these.
    waking: usize,
    woken: Vec<bool>,
}

impl QueuePool {
    pub(crate) fn new(width: usize, name: &'static str) -> PyResult<Self> {
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                parked: vec![false; width],
                woken: vec![false; width],
                ..PoolState::default()
            }),
            threads: OnceLock::new(),
        });
        let mut threads = Vec::with_capacity(width);
        for i in 0..width {
            let shared = shared.clone();
            let handle = std::thread::Builder::new()
                .name(format!("zarrs-{name}-{i}"))
                .spawn(move || shared.work(i))
                .map_err(|e| {
                    PyRuntimeError::new_err(format!("could not create the {name} pool: {e}"))
                })?;
            threads.push(handle.thread().clone());
        }
        // Workers park until a task names them, which needs every handle first.
        let _ = shared.threads.set(threads);
        Ok(Self { shared, width })
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// Workers parked with no task on its way to them: free to start a task now. A snapshot,
    /// stale as soon as the lock is released, so use it only to choose between correct paths.
    pub(crate) fn free(&self) -> usize {
        self.shared
            .state
            .lock()
            .expect("pool queue poisoned")
            .idle
            .len()
    }

    pub(crate) fn send(&self, task: QueueTask) {
        let wake = {
            let mut state = self.shared.state.lock().expect("pool queue poisoned");
            state.tasks.push_back(task);
            let wake = if state.tasks.len() > state.waking {
                state.idle.pop()
            } else {
                None
            };
            if let Some(i) = wake {
                state.parked[i] = false;
                state.woken[i] = true;
                state.waking += 1;
            }
            wake
        };
        if let (Some(i), Some(threads)) = (wake, self.shared.threads.get()) {
            threads[i].unpark();
        }
    }
}

impl PoolShared {
    pub(crate) fn work(&self, me: usize) {
        loop {
            let task = {
                let mut state = self.state.lock().expect("pool queue poisoned");
                if state.woken[me] {
                    state.woken[me] = false;
                    state.waking -= 1;
                }
                match state.tasks.pop_front() {
                    Some(task) => {
                        if state.parked[me] {
                            state.parked[me] = false;
                            state.idle.retain(|&i| i != me);
                        }
                        Some(task)
                    }
                    None => {
                        if !state.parked[me] {
                            state.parked[me] = true;
                            state.idle.push(me);
                        }
                        None
                    }
                }
            };
            match task {
                Some(task) => task(),
                // Woken by `send` (which took this worker off the stack) or spuriously; either
                // way the loop looks at the queue again.
                None => std::thread::park(),
            }
        }
    }
}

/// The handle every task of one `batch` carries; the batch returns once all are dropped.
#[derive(Clone)]
pub(crate) struct Batch {
    /// Held, not read: `batch` waits until every clone is dropped.
    _wg: crossbeam_utils::sync::WaitGroup,
    panic: Arc<Mutex<Option<Panic>>>,
}

impl Batch {
    /// # Safety
    /// Whatever `task` borrows must outlive the `batch` call this handle came from.
    pub(crate) unsafe fn spawn<'a>(&self, pool: &QueuePool, task: impl FnOnce() + Send + 'a) {
        let b = self.clone();
        let task: Box<dyn FnOnce() + Send + 'a> = Box::new(move || {
            // The whole handle: a 2021 closure naming only `b.panic` captures just that field,
            // and the `WaitGroup` would be dropped before the task had run.
            let b = b;
            if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task)) {
                keep_first(&b.panic, p);
            }
        });
        // SAFETY: `b` goes when the task finishes, and `batch` waits for every clone of it.
        let task: QueueTask = unsafe { std::mem::transmute(task) };
        pool.send(task);
    }
}

/// Run `submit`, which queues tasks through the handle it is given, and return once every one
/// has finished, including tasks queued by other tasks. Re-raises the first task panic.
pub(crate) fn batch<R>(submit: impl FnOnce(Batch) -> R) -> R {
    struct WaitOnDrop(crossbeam_utils::sync::WaitGroup);
    impl Drop for WaitOnDrop {
        fn drop(&mut self) {
            std::mem::take(&mut self.0).wait();
        }
    }
    let root = crossbeam_utils::sync::WaitGroup::new();
    let panic = Arc::new(Mutex::new(None));
    let b = Batch {
        _wg: root.clone(),
        panic: panic.clone(),
    };
    // Waits on drop as well, so an unwind out of `submit` still cannot outlive a task.
    let wait = WaitOnDrop(root);
    let r = submit(b);
    drop(wait);
    if let Some(p) = panic.lock().expect("panic slot poisoned").take() {
        std::panic::resume_unwind(p);
    }
    r
}

/// Keep the first failure; later ones are usually consequences of it.
pub(crate) fn keep_first<T>(slot: &Mutex<Option<T>>, value: T) {
    slot.lock()
        .expect("failure slot poisoned")
        .get_or_insert(value);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A batch returns only after every task, including ones queued by other tasks on the
    /// other pool, and a panic comes back to the caller without costing a pool a thread.
    #[test]
    fn batch_waits_for_nested_tasks_and_survives_a_panic() {
        let (reads, decodes) = (
            QueuePool::new(4, "t-read").unwrap(),
            QueuePool::new(2, "t-dec").unwrap(),
        );
        let mut out = vec![0u64; 1000];
        batch(|b| {
            for (i, c) in out.chunks_mut(10).enumerate() {
                let (inner, decodes) = (b.clone(), &decodes);
                // SAFETY: `out` and `decodes` outlive the batch.
                unsafe {
                    b.spawn(&reads, move || {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                        inner.spawn(decodes, move || {
                            // Slow enough that a batch returning early is always caught.
                            std::thread::sleep(std::time::Duration::from_millis(2));
                            c.iter_mut().for_each(|x| *x = i as u64 + 1);
                        });
                    });
                }
            }
        });
        assert!(
            out.chunks(10)
                .enumerate()
                .all(|(i, c)| c.iter().all(|&x| x == i as u64 + 1))
        );

        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            batch(|b| unsafe { b.spawn(&decodes, || panic!("decode failed")) });
        }));
        assert!(caught.is_err(), "the task's panic reaches the caller");
        let mut ran = [false; 8];
        batch(|b| {
            for r in ran.iter_mut() {
                // SAFETY: `ran` outlives the batch.
                unsafe { b.spawn(&decodes, move || *r = true) };
            }
        });
        assert!(
            ran.iter().all(|&r| r),
            "both decode workers are still there"
        );
    }

    #[test]
    fn a_light_load_stays_on_one_worker_and_a_burst_wakes_them_all() {
        let pool = QueuePool::new(32, "test").expect("a pool");
        // 32 tasks that each wait for all 32: only done if every worker runs.
        let barrier = std::sync::Barrier::new(32);
        batch(|b| {
            for _ in 0..32 {
                unsafe {
                    b.spawn(&pool, || {
                        barrier.wait();
                    })
                };
            }
        });
        // Every worker has started; let the last of them go back to the idle stack.
        std::thread::sleep(std::time::Duration::from_millis(50));
        // One task at a time: a worker that just went idle takes the next. The one that ran the
        // last task may not be back on the stack yet, so two or three alternate -- not 32.
        let names = Mutex::new(std::collections::HashSet::new());
        for _ in 0..100 {
            batch(|b| unsafe {
                b.spawn(&pool, || {
                    names
                        .lock()
                        .unwrap()
                        .insert(std::thread::current().name().map(str::to_owned));
                });
            });
        }
        assert!(
            names.lock().unwrap().len() <= 4,
            "{:?}",
            names.lock().unwrap()
        );
    }

    /// The defaults at the sizes they were measured on.
    #[test]
    fn default_widths_follow_the_measured_rule() {
        for (cores, want) in [
            (1, (64, 1)),
            (4, (64, 4)),
            (8, (64, 8)),
            (16, (64, 16)),
            (32, (64, 16)),
            (90, (90, 45)),
            (200, (200, 100)),
        ] {
            assert_eq!(default_widths(cores), want, "{cores} cpus");
        }
    }
}
