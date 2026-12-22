#!/bin/bash
# One-command setup of a rented Ubuntu + CUDA machine for repostal training.
#
#   bash bootstrap.sh                      (copy this file to the machine first)
#
# Safe to rerun: every step skips what is done, and the downloads resume.
#
# It: installs system packages and Rust; clones the repository over https into
# ~/repostal; starts the published-file downloads in tmux (fetch_sz, fetch_ia;
# rerun resumes them) and, when the Senzing files are complete, shuffles them into
# shards (tmux shard_sz; they are grouped by source and country, the loader needs a
# random stream); creates the Python environment training/.venv (requirements.txt, and
# repostal_training installed editable); builds the crates and the Python binding and runs
# the Rust tests; checks the GPU. The generated shards and the test sets come from the
# machine that built them (scripts/push_data.sh). Everything below runs in training/.
#
#   bash training/scripts/bootstrap.sh --no-clone   (in a checkout copied here)
set -euo pipefail
REPO=https://github.com/brightertiger/repostal.git
NOCLONE=
if [ "${1:-}" = "--no-clone" ]; then
  NOCLONE=1
  DIR=$(cd "$(dirname "$0")/../.." && pwd)
else
  DIR=$HOME/repostal
fi
SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
say() { echo "== $(date -u +%T) $*"; }

say "system packages"
if ! command -v tmux >/dev/null || ! command -v rsync >/dev/null || ! command -v cc >/dev/null \
   || ! dpkg -s python3-venv >/dev/null 2>&1 || ! dpkg -s python3-dev >/dev/null 2>&1; then
  $SUDO apt-get update -qq
  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git build-essential pkg-config curl rsync tmux \
    python3-venv python3-dev >/dev/null
fi
if ! command -v cargo >/dev/null && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
  say "rust"
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
fi
source "$HOME/.cargo/env"

if [ -z "$NOCLONE" ]; then
  say "clone"
  if [ ! -d "$DIR/.git" ]; then
    git clone -q "$REPO" "$DIR"
  else
    git -C "$DIR" pull -q --ff-only || say "pull failed (local changes?); continuing with the checkout as it is"
  fi
fi
DIR=$DIR/training
cd "$DIR"
mkdir -p data/raw data/gen data/sets data/splits runs

say "downloads (background)"
ulimit -n 65536 2>/dev/null || true
FETCH="$DIR/scripts/fetch_files.sh"
# Senzing v1.2.0 from S3, then shuffle it into 512 shards (about 1 GB of memory per thread)
if ! tmux has-session -t fetch_sz 2>/dev/null && [ ! -e data/raw/sz_shuf/.complete ]; then
  tmux new-session -d -c "$DIR" -s fetch_sz "PAR=12 bash $FETCH $DIR/data/raw/sz120 sz120 > data/raw/fetch_sz.log 2>&1; \
    while [ ! -x native/target/release/repostal-shard ]; do sleep 10; done; \
    grep -q FETCH_DONE data/raw/sz120/fetch.log && [ \$(ls data/raw/sz120/*.ok | wc -l) = 6 ] && \
    nice native/target/release/repostal-shard data/raw/sz_shuf 512 20261203 \$(( \$(nproc) / 2 )) data/raw/sz120/*.tsv.tgz \
      > data/raw/shard_sz.log 2>&1 && touch data/raw/sz_shuf/.complete && rm -f data/raw/sz120/*.tsv.tgz"
fi
if ! tmux has-session -t fetch_ia 2>/dev/null \
   && [ "$(ls data/raw/ia2017/*.ok 2>/dev/null | wc -l)" -ne 6 ]; then  # one .ok per verified file
  tmux new-session -d -c "$DIR" -s fetch_ia "PAR=8 bash $FETCH $DIR/data/raw/ia2017 ia2017 > data/raw/fetch_ia.log 2>&1"
fi

say "python environment"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt maturin==1.16.0  # the binding's build
.venv/bin/pip install -q --no-deps -e .

say "build"
cargo build -q --release --manifest-path native/Cargo.toml -p repostal-data
(cd native/repostal-py && VIRTUAL_ENV=$DIR/.venv ../../.venv/bin/maturin develop -q --release)
cargo test -q --release --manifest-path native/Cargo.toml -p repostal 2>&1 | grep -E "test result|FAILED"
.venv/bin/python tests/test_scorer.py

say "gpu"
.venv/bin/python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
nproc; free -g | head -2; df -h "$DIR" | tail -1
say "done. Downloads: tmux attach -t fetch_sz / fetch_ia; logs in data/raw/. Next steps: training/README.md"
