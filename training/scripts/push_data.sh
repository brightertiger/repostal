#!/bin/bash
# Push what the training machine cannot build itself: the filtered, shuffled generated
# shards (data/gen_f/*_shuf) and the test sets (data/sets). Runs on the machine that holds
# them (and the ssh key; the training machine needs no credentials for it). Rerun to sync;
# rsync skips what is already there.
#
#   scripts/push_data.sh USER@HOST [SSH_PORT] [SSH_KEY] [REMOTE_DIR=repostal/training]
# Env: SKIP_GEN=1 pushes the test sets only.
set -euo pipefail
REMOTE=$1; PORT=${2:-}; KEY=${3:-}; RDIR=${4:-repostal/training}
SSH="ssh ${PORT:+-p $PORT} -o BatchMode=yes -o ConnectTimeout=20"
[ -n "$KEY" ] && SSH="$SSH -i $KEY"
HERE=$(cd "$(dirname "$0")/.." && pwd)
R="rsync -a --info=stats1 -e"
$SSH "$REMOTE" "mkdir -p $RDIR/data/gen_f $RDIR/data/sets"
if [ -z "${SKIP_GEN:-}" ]; then
  $R "$SSH" --include='*_shuf/' --include='*_shuf/shard-*.tsv.gz' --exclude='*' "$HERE/data/gen_f/" "$REMOTE:$RDIR/data/gen_f/"
fi
# build.json holds the sets' versions, which the prediction sidecars record
$R "$SSH" -z "$HERE"/data/sets/*.jsonl "$HERE"/data/sets/build.json "$REMOTE:$RDIR/data/sets/"
echo "pushed to $REMOTE:$RDIR"
