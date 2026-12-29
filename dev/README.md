# Indexed read review build

This temporary setup pins the Rust integration with orthogonal indexing, indexed gather, checked shard ranges and positioned reads into the output. The local zarrs repository must have the unpublished `experiment/safe-positions` branch, which includes safe, shared filesystem handles. The storage adapters need compatibility patches until their releases support the new storage interface.

From a fresh checkout of this branch, run `ZARRS_SOURCE=/path/to/local/zarrs sh dev/prepare-indexed-reads.sh` before the normal maturin build. The script creates sibling directories named `zarrs-all` and `zstores`. It checks both archive digests before extracting them. The read driver lives in this binding. It uses blocking direct reads for eligible local requests. The separate page residency experiment is outside this build. Drop the temporary setup and replace the path dependencies with crate versions once the dependencies ship.
