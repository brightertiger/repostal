#!/bin/bash
# Pass 1 over every published training file, streamed (never written to disk whole): each
# source once, with the sampler and byte cap that made the 2026-12-03 pool.
# Output: $POOL/<source>.{bern,bottom,counts}.tsv and $POOL/<source>.log; caps in
# $POOL/caps.tsv (source, bytes read, file size).
# Samplers: repostal_training/data/sample_pool.py, and its Rust port repostal-sample-pool (same rule) for the
# two 80+ GB Senzing files, which the Python one cannot keep up with. The 2017 archive.org
# files are shuffled (`.random`), so a byte prefix is a uniform sample of the file;
# archive.org streams at about 0.5 MB/s per connection.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
POOL=$REPO/data/pool
mkdir -p $POOL
S3=https://public-read-libpostal-data.s3.amazonaws.com/v1.2.0/training_data
IA=https://archive.org/download/libpostal-parser-training-data-20170304

one() {
  local src=$1 url=$2 sampler=$3 cap=$4
  [ -f $POOL/$src.counts.tsv ] && { echo "skip $src"; return; }
  local s=$(date +%s) range="" unpack="gzip -dc" run="$REPO/.venv/bin/python -m repostal_training.data.sample_pool"
  [ "$cap" != all ] && range="-r 0-$((cap-1))"
  case $url in *.tgz) unpack="tar -xzO";; esac
  [ $sampler = rust ] && run=$REPO/native/target/release/repostal-sample-pool
  echo -e "$src\t$cap\t$(curl -sIL "$url" | grep -i '^content-length' | tail -1 | tr -dc 0-9)" >> $POOL/caps.tsv
  curl -sSL --retry 5 $range "$url" | $unpack 2>/dev/null | $run $POOL/$src $src 0.01 1000 2> $POOL/$src.log
  echo "$src rc=${PIPESTATUS[*]} wall_s=$(( $(date +%s)-s ))" >> $POOL/timings.log
}
export -f one
export POOL REPO

cat <<EOF | xargs -P 6 -L 1 bash -c 'one "$@"' _
sz_addresses $S3/formatted_addresses_tagged.tsv.tgz rust all
sz_openaddresses $S3/openaddresses_formatted_addresses_tagged.tsv.tgz rust all
sz_ways $S3/formatted_ways_tagged.tsv.tgz py all
sz_geoplanet $S3/geoplanet_formatted_addresses_tagged.tsv.tgz py all
sz_places $S3/formatted_places_tagged.tsv.tgz py all
sz_senzing $S3/senzing_formatted_random.tsv.tgz py all
ia_addresses $IA/formatted_addresses_tagged.random.tsv.gz py 1000000000
ia_openaddresses $IA/openaddresses_formatted_addresses_tagged.random.tsv.gz py 1000000000
ia_ways $IA/formatted_ways_tagged.random.tsv.gz py 400000000
ia_geoplanet $IA/geoplanet_formatted_addresses_tagged.random.tsv.gz py 400000000
ia_places $IA/formatted_places_tagged.random.tsv.gz py 400000000
ia_uk_openaddresses $IA/uk_openaddresses_formatted_addresses_tagged.random.tsv.gz py all
EOF
echo ALL_DONE >> $POOL/timings.log
