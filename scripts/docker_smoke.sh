#!/usr/bin/env bash
# Run the pipeline image end to end on a dataset under $NAS/raw/<dataset>:
# ingest -> convert -> verify -> report, then start the catalog API and check
# what it serves. CI runs it on the toy dataset (tests/toy_dataset.py).
#   scripts/docker_smoke.sh IMAGE NAS_DIR DATASET [CATALOG_URL]
set -euo pipefail
image=$1 nas=$(cd "$2" && pwd) ds=$3 url=${4:-}
env=(); [ -n "$url" ] && env=(-e "CATALOG_URL=$url")
run() { docker run --rm --network host -v "$nas:/nas" "${env[@]}" "$image" "$@"; }

run ingest "$ds"
run convert "$ds" --version v1 --max-invalid-fraction 0.4
run verify "$ds" --version v1 | tee /dev/stderr | python3 -c 'import json,sys; o=json.load(sys.stdin); assert o["corrupt_episodes"]==[], o'
run report "$ds" >/dev/null

name=lhp-api-$$
docker run -d --name "$name" --network host -v "$nas:/nas" "${env[@]}" "$image" serve --port 8765 >/dev/null
trap 'docker rm -f "$name" >/dev/null' EXIT
for _ in $(seq 30); do curl -fs localhost:8765/health >/dev/null && break; sleep 1; done
get() { curl -fsS "localhost:8765$1"; }
get /health; echo
get "/datasets/$ds/versions/v1" | python3 -c '
import json,sys; v=json.load(sys.stdin); print(json.dumps({k: v[k] for k in ("status","episodes","quarantined")}))
assert v["status"] == "complete" and v["manifest_sha256"], v'
get "/datasets/$ds/versions/v1/episodes/0" | python3 -c '
import json,sys; e=json.load(sys.stdin); raw=e["lineage"]["raw_files"]
assert e["file"]["status"] == "ok" and raw and all(r["sha256"] for r in raw), e
print("episode 0 <-", ", ".join(r["path"] for r in raw))'
test -f "$nas/processed/$ds/v1/MANIFEST.json"
echo "docker smoke test passed"
