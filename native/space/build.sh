#!/bin/sh
set -eu
cd "$(dirname "$0")"
rustc --edition=2024 --target wasm32-unknown-unknown --crate-type cdylib -C opt-level=z -C panic=abort -C strip=symbols "$@" lib.rs -o ../../app/static/space.wasm
node check.cjs
