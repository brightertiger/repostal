#!/bin/bash
# Pass 1 over every published training file, streamed (never written to disk whole): each
# source once, with the sampler and byte cap that made the 2026-12-03 pool.
# Output: $POOL/<source>.{bern,bottom,counts}.tsv and $POOL/<source>.log; caps in
# $POOL/caps.tsv (source, bytes read, file size). A source is sampled into $POOL/partial/ and
# moved to its name only when its whole pipeline succeeded, so a rerun repeats the failed
# ones. timings.log gets ALL_DONE, and the exit code is 0, only when every source succeeded.
# Samplers: repostal_training/data/sample_pool.py, and its Rust port repostal-sample-pool (same rule) for the
# two 80+ GB Senzing files, which the Python one cannot keep up with. The 2017 archive.org
# files are shuffled (`.random`), so a byte prefix is a uniform sample of the file;
# archive.org streams at about 0.5 MB/s per connection.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
POOL=$REPO/data/pool
mkdir -p $POOL/partial
S3=https://public-read-libpostal-data.s3.amazonaws.com/v1.2.0/training_data
IA=https://archive.org/download/libpostal-parser-training-data-20170304

# Set a source's line in caps.tsv: a retry replaces the line of the failed attempt. The sources
# run in parallel, so the rewrite is under a lock (a directory: macOS has no flock).
record_cap() {
  local src=$1 cap=$2 size=$3 caps=$POOL/caps.tsv new=$POOL/partial/caps.tsv.new lock=$POOL/partial/caps.lock
  until mkdir $lock 2>/dev/null; do sleep 0.1; done
  touch $caps
  awk -F'\t' -v src="$src" '$1 != src' $caps > $new && printf '%s\t%s\t%s\n' "$src" "$cap" "$size" >> $new && mv $new $caps
  rmdir $lock
}

one() {
  local src=$1 url=$2 sampler=$3 cap=$4
  [ -f $POOL/$src.counts.tsv ] && { echo "skip $src"; return; }
  local s=$(date +%s) range="" unpack="gzip -dc" run="$REPO/.venv/bin/python -m repostal_training.data.sample_pool"
  [ "$cap" != all ] && range="-r 0-$((cap-1))"
  case $url in *.tgz) unpack="tar -xzO";; esac
  [ $sampler = rust ] && run=$REPO/native/target/release/repostal-sample-pool
  record_cap $src $cap "$(curl -sIL "$url" | grep -i '^content-length' | tail -1 | tr -dc 0-9)"
  curl -sSL --fail --retry 5 $range "$url" | $unpack 2>/dev/null | $run $POOL/partial/$src $src 0.01 1000 2> $POOL/$src.log
  local rc="${PIPESTATUS[*]}" state=FAILED k
  # a byte cap cuts the gzip stream short: gzip then ends with 1 (unexpected end of file)
  [ "$rc" = "0 0 0" ] && state=ok
  [ "$cap" != all ] && [ "$rc" = "0 1 0" ] && state=ok
  [ -s $POOL/partial/$src.counts.tsv ] || state=FAILED  # no lines: not a training file
  if [ $state = ok ]; then  # counts last: it marks the source as done
    for k in bern bottom counts; do
      mv $POOL/partial/$src.$k.tsv $POOL/$src.$k.tsv || { state=FAILED; break; }
    done
  fi
  echo "$src rc=$rc $state wall_s=$(( $(date +%s)-s ))" >> $POOL/timings.log
  [ $state = ok ]
}
export -f one record_cap
export POOL REPO
rmdir $POOL/partial/caps.lock 2>/dev/null  # left by a killed run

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
[ $? = 0 ] || { echo "some sources failed (see $POOL/timings.log); rerun to repeat them" >&2; exit 1; }
echo ALL_DONE >> $POOL/timings.log
