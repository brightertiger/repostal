#!/bin/bash
# Fetch whole published training files with parallel, resumable HTTP range requests.
# archive.org gives one connection 0.5 to 2 MB/s on long streams but 6 to 7 MB/s per
# connection on 200 MB ranges, so files are fetched as 200 MB segments, 8 at a time,
# then joined (deleting segments as they are appended) and checked with gzip -t / tar -tz.
# Rerun to resume: finished segments are skipped, partial ones continue (curl -C -).
# A file gets its name (and FILE.ok) only once verified. When every file is verified,
# fetch.log gets FETCH_DONE and the exit code is 0; otherwise FETCH_INCOMPLETE and 1.
#
# usage: fetch_files.sh DEST_DIR SET...   SET = ia2017 | sz120
set -u
DEST=$1; shift
SEG=$((200*1024*1024)); PAR=${PAR:-8}
IA=https://archive.org/download/libpostal-parser-training-data-20170304
S3=https://public-read-libpostal-data.s3.amazonaws.com/v1.2.0/training_data
mkdir -p "$DEST"; cd "$DEST"
urls=()
for set in "$@"; do
  case $set in
    ia2017) for f in formatted_addresses_tagged formatted_places_tagged formatted_ways_tagged \
              geoplanet_formatted_addresses_tagged openaddresses_formatted_addresses_tagged \
              uk_openaddresses_formatted_addresses_tagged; do urls+=("$IA/$f.random.tsv.gz"); done ;;
    sz120) for f in formatted_addresses_tagged formatted_places_tagged formatted_ways_tagged \
              geoplanet_formatted_addresses_tagged openaddresses_formatted_addresses_tagged \
              senzing_formatted_random; do urls+=("$S3/$f.tsv.tgz"); done ;;
    *) echo "unknown set $set" >&2; exit 2 ;;
  esac
done
jobs=()
for u in "${urls[@]}"; do
  f=$(basename "$u")
  [ -f "$f.ok" ] && continue
  rm -f "$f"  # no .ok: an unverified leftover, which the training glob would read
  size=$(curl -sIL --fail "$u" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
  echo "$f $size" > "$f.size"
  [ -z "$size" ] && continue  # reported below
  n=$(( (size + SEG - 1) / SEG ))
  for ((i=0; i<n; i++)); do
    a=$((i*SEG)); b=$(( a+SEG-1 < size-1 ? a+SEG-1 : size-1 ))
    jobs+=("$u $f.p$(printf %04d $i) $a $b")
  done
done
seg() {
  local u=$1 part=$2 a=$3 b=$4 want=$(( $4-$3+1 ))
  for try in 1 2 3 4 5 6; do
    have=$(stat -c %s "$part" 2>/dev/null || echo 0)
    [ "$have" -eq "$want" ] && return 0
    [ "$have" -gt "$want" ] && rm -f "$part" && have=0
    curl -sSL --fail --max-time 900 -r $((a+have))-$b "$u" >> "$part" || sleep 5
  done
  echo "FAILED $part" >&2
}
export -f seg
s=$(date +%s)
[ ${#jobs[@]} -gt 0 ] && printf '%s\n' "${jobs[@]}" | xargs -P $PAR -L 1 bash -c 'seg $0 $1 $2 $3'
echo "segments done in $(( $(date +%s)-s ))s" >> fetch.log
failed=0
for u in "${urls[@]}"; do
  f=$(basename "$u"); [ -f "$f.ok" ] && continue
  read _ size < "$f.size"
  [ -z "$size" ] && { echo "$f no size from the server" >> fetch.log; failed=1; continue; }
  parts=$(ls $f.p* 2>/dev/null | sort)
  tot=0; for p in $parts; do tot=$((tot + $(stat -c %s $p))); done
  [ "$tot" -ne "$size" ] && { echo "$f incomplete $tot/$size" >> fetch.log; failed=1; continue; }
  tmp=joining.$f.tmp; rm -f "$tmp"; for p in $parts; do cat $p >> "$tmp" && rm $p; done
  if [[ $f == *.tgz ]]; then nice tar -tzf "$tmp" > /dev/null; else nice gzip -t < "$tmp"; fi \
    && mv "$tmp" "$f" && touch "$f.ok" && echo "$f ok $size" >> fetch.log \
    || { echo "$f CORRUPT (removed)" >> fetch.log; rm -f "$tmp"; failed=1; }
done
[ $failed = 0 ] || { echo FETCH_INCOMPLETE >> fetch.log; exit 1; }
echo FETCH_DONE >> fetch.log
