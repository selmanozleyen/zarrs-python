# Indexed read review build

This temporary setup pins the Rust integration with the pipeline, orthogonal indexing and indexed gather. The storage adapters need compatibility patches until their releases support the new storage interface.

From a fresh checkout of this branch, run `sh dev/prepare-indexed-reads.sh` before the normal maturin build. The script creates sibling directories named `zarrs-all` and `zstores`. It checks both archive digests before extracting them. The final feature commit contains the E2 changes. Drop the temporary setup and replace the path dependencies with crate versions once the dependencies ship.
