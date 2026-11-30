#!/usr/bin/env bash
# Uploads every finished LoRA adapter under a folder to the project's Hugging Face repo, so that no adapter exists only on
# a pod's volume (user, 2026-11-28: "always do that"; a stopped pod could not be started again and its adapters were out
# of reach). Adapters only: no training data, no merged weights. An adapter folder is one that holds
# adapter_model.safetensors; it goes to <path in repo>/<its path under the folder> with its adapter_config.json, and
# gets a .uploaded marker. Without --once it looks again every two minutes.
#   setsid nohup bash agents/scripts/pod_upload_adapters.sh /workspace/id_adapters/qwen38-27b qwen3.8-27b/iterated-distill > /workspace/upload.log 2>&1 < /dev/null &
#   bash agents/scripts/pod_upload_adapters.sh /workspace/id_adapters/qwen38-27b qwen3.8-27b/iterated-distill --once      # before a driver's done marker
set -uo pipefail
DIR=${1:?folder of adapters} DEST=${2:?path in the repo} ONCE=${3:-}
REPO=${ADAPTER_REPO:-JinzhouWu/value-drift-oct-adapters}
HF=${HF_BIN:-/workspace/venv/bin/hf}
export HF_TOKEN=$(cat /workspace/.hf_token)
say() { echo "$(date -u +%FT%TZ) $*"; }
failed=0
while :; do
  failed=0
  while read -r f; do
    d=$(dirname "$f"); rel=${d#"$DIR"/}
    [ -f "$d/.uploaded" ] && continue
    [ $(( $(date +%s) - $(stat -c %Y "$f") )) -ge 45 ] || { failed=1; continue; }      # still being written
    # the adapter's two files only: the card PEFT writes names the base model by its local path, which the Hub rejects
    if "$HF" upload "$REPO" "$d" "$DEST/$rel" --repo-type model --include "adapter_*" --commit-message "Add $DEST/$rel" > "$d/.upload.log" 2>&1; then
      touch "$d/.uploaded"; say uploaded "$DEST/$rel"
    else
      failed=1; say UPLOAD FAILED "$rel": "$(tail -1 "$d/.upload.log" | cut -c1-200)"
    fi
  done < <(find "$DIR" -name adapter_model.safetensors 2>/dev/null | sort)
  [ "$ONCE" = --once ] && { [ $failed = 0 ] || { sleep 50; ONCE=--last; continue; }; break; }
  [ "$ONCE" = --last ] && break
  sleep 120
done
exit $failed
