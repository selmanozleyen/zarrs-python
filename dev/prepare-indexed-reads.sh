#!/bin/sh
# Temporary review build for the unreleased storage API. Run in a fresh checkout.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
if test -e zarrs-all || test -e zstores; then
    echo "Expected a fresh parent directory without zarrs-all or zstores" >&2
    exit 1
fi
git clone --single-branch --branch integration/consolidate-index "${ZARRS_SOURCE:?set ZARRS_SOURCE to the local zarrs repository}" zarrs-all
git -C zarrs-all checkout --detach 90aee26a3c207cfa58b46ac6112f6c5f568f5618
mkdir zstores
cd zstores
fetch_crate() {
    name=$1
    version=$2
    hash=$3
    curl -fsSL "https://static.crates.io/crates/$name/$name-$version.crate" -o "$name.crate"
    echo "$hash  $name.crate" | shasum -a 256 -c -
    mkdir "$name"
    tar -xzf "$name.crate" --strip-components=1 -C "$name"
}
fetch_crate zarrs_opendal 0.10.0 df51b4454663f14f3d020b819c3d458e659f50e84910d7cba0f79a2f4658fc3d
fetch_crate zarrs_object_store 0.5.0 a5d9d0d3db426dd50dfb0b5d7cc1660bda368caeb5cd8645c60c46bc4f261a19
git apply "$here/storage-compat.patch"
