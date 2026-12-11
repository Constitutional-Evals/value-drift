#!/usr/bin/env bash
# Uploads every finished LoRA adapter under a folder to the project's Hugging Face repo, so that no adapter exists only on
# a pod's volume (user, 2026-11-28: "always do that"; a stopped pod could not be started again and its adapters were out
# of reach). Adapters only: no training data, no merged weights. An adapter folder is one that holds
# adapter_model.safetensors; it goes to <path in repo>/<its path under the folder> with its adapter_config.json, and
# gets a .uploaded marker. Without --once it looks again every two minutes.
#   setsid nohup bash agents/scripts/pod_upload_adapters.sh /workspace/id_adapters/qwen38-27b qwen3.8-27b/iterated-distill > /workspace/upload.log 2>&1 < /dev/null &
#   bash agents/scripts/pod_upload_adapters.sh /workspace/id_adapters/qwen38-27b qwen3.8-27b/iterated-distill --once      # before a driver's done marker
# Without write access to the repo (a token of another account): ADAPTER_PR=new opens one pull request on the repo with
# the first adapter and adds every later adapter to it; its number is kept in <folder>/.pr_number, so a restart goes on
# with the same pull request. ADAPTER_PR=<number> adds to an existing one. The files can be read before the owner
# merges:  hf download <repo> --revision refs/pr/<number> ...
set -uo pipefail
DIR=${1:?folder of adapters} DEST=${2:?path in the repo} ONCE=${3:-}
REPO=${ADAPTER_REPO:-JinzhouWu/value-drift-oct-adapters}
HF=${HF_BIN:-/workspace/venv/bin/hf}
export HF_TOKEN=$(cat /workspace/.hf_token)
say() { echo "$(date -u +%FT%TZ) $*"; }
PR=${ADAPTER_PR:-}
[ "$PR" = new ] && [ -s "$DIR/.pr_number" ] && PR=$(cat "$DIR/.pr_number")
# <folder>/.pr_override replaces ADAPTER_PR for a driver already running (e.g. after its pull request was merged)
[ -s "$DIR/.pr_override" ] && PR=$(cat "$DIR/.pr_override")
case "$PR" in ''|new) ;; *[!0-9]*) say "ADAPTER_PR must be 'new' or a number, got '$PR'"; exit 2 ;; esac
failed=0
while :; do
  failed=0
  while read -r f; do
    d=$(dirname "$f"); rel=${d#"$DIR"/}
    [ -f "$d/.uploaded" ] && continue
    [ $(( $(date +%s) - $(stat -c %Y "$f") )) -ge 45 ] || { failed=1; continue; }      # still being written
    # the adapter's two files only: the card PEFT writes names the base model by its local path, which the Hub rejects
    target=()
    [ "$PR" = new ] && target=(--create-pr)
    [ -n "$PR" ] && [ "$PR" != new ] && target=(--revision "refs/pr/$PR")
    if "$HF" upload "$REPO" "$d" "$DEST/$rel" --repo-type model --include "adapter_*" --commit-message "Add $DEST/$rel" "${target[@]}" > "$d/.upload.log" 2>&1; then
      if [ "$PR" = new ]; then
        # hf prints the new pull request's address (.../refs%2Fpr%2F<n>/... or .../discussions/<n>)
        n=$(grep -oE '(refs(%2F|/)pr(%2F|/)|discussions/)[0-9]+' "$d/.upload.log" | grep -oE '[0-9]+$' | tail -1)
        # newer hf versions print only the commit's address: find the pull request by its title instead
        [ -n "$n" ] || n=$(curl -s -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/models/$REPO/discussions" |
          python3 -c "import json,sys; t=sys.argv[1]; print(next((str(x['num']) for x in json.load(sys.stdin).get('discussions', []) if x.get('isPullRequest') and x.get('title') == t), ''))" "Add $DEST/$rel")
        [ -n "$n" ] || { say "uploaded $DEST/$rel in a new pull request but could not read its number from $d/.upload.log; stopping so that no second one is opened (set ADAPTER_PR=<number> and start again)"; touch "$d/.uploaded"; exit 3; }
        PR=$n; echo "$PR" > "$DIR/.pr_number"; say opened pull request "$PR" on "$REPO"
      fi
      touch "$d/.uploaded"; say uploaded "$DEST/$rel" ${PR:+to refs/pr/$PR}
    else
      failed=1; say UPLOAD FAILED "$rel": "$(tail -1 "$d/.upload.log" | cut -c1-200)"
    fi
  done < <(find "$DIR" -name adapter_model.safetensors 2>/dev/null | sort)
  [ "$ONCE" = --once ] && { [ $failed = 0 ] || { sleep 50; ONCE=--last; continue; }; break; }
  [ "$ONCE" = --last ] && break
  sleep 120
done
exit $failed
