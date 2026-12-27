#!/usr/bin/env bash
# End-to-end check of the two images: export in `full`, serve in `serve`, open Studio.
# Downloads the RF-DETR nano weights. Run from anywhere:
#
#   docker build --target serve -t odii:serve . && docker build -t odii:full .
#   docker/smoke_test.sh
#
# SERVE and FULL choose the images. WAIT is how long to wait for a server, in seconds;
# raise it for emulated images.
set -euo pipefail
cd "$(dirname "$0")/.."

SERVE=${SERVE:-odii:serve}
FULL=${FULL:-odii:full}
WAIT=${WAIT:-120}
# inside the repository, which Docker on macOS can mount
work=$(mktemp -d "$PWD/.smoke.XXXXXX")
chmod 755 "$work"  # the server runs as another user than the one running this
serve_name=odii-smoke-serve-$$
ui_name=odii-smoke-ui-$$
cleanup() {
  docker rm -f "$serve_name" "$ui_name" >/dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT

fail() {
  echo "FAIL: $*" >&2
  docker logs "$serve_name" 2>&1 | tail -20 >&2 || true
  docker logs "$ui_name" 2>&1 | tail -20 >&2 || true
  exit 1
}
pass() { echo "ok: $*"; }

wait_for() { # URL
  for _ in $(seq 1 "$WAIT"); do
    curl -fsS "$1" >/dev/null 2>&1 && return 0
    sleep 1
  done
  fail "no answer from $1"
}

port() { docker port "$1" "$2" | head -1 | sed 's/.*://'; }

stop_cleanly() { # NAME
  local start=$SECONDS
  docker stop -t 30 "$1" >/dev/null
  [ $((SECONDS - start)) -lt 10 ] || fail "$1 took $((SECONDS - start)) s to stop"
  [ "$(docker inspect -f '{{.State.ExitCode}}' "$1")" = 0 ] || fail "$1 did not exit cleanly"
  pass "$1 stopped cleanly"
}

# -- export, as the current user so the bundle is yours ------------------------
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$work:/models" -v "$PWD/tests/images:/images:ro" \
  "$FULL" export rfdetr-n --weights Roboflow/rf-detr-nano --out /models/bundle \
  --verify-image /images/test_image.jpg >/dev/null || fail "export"
[ -f "$work/bundle/model.onnx" ] || fail "no bundle written"
pass "exported a bundle"

# -- serve ---------------------------------------------------------------------
docker run --rm --entrypoint python "$SERVE" -c \
  "import importlib.util as u, sys; sys.exit(u.find_spec('torch') is not None)" \
  || fail "torch is installed in $SERVE"
pass "no PyTorch in $SERVE"

docker run -d --name "$serve_name" -p 127.0.0.1::8080 -v "$work:/models:ro" \
  "$SERVE" serve /models/bundle --log /work/requests.jsonl >/dev/null
url=http://127.0.0.1:$(port "$serve_name" 8080)
wait_for "$url/health"
[ "$(docker exec "$serve_name" id -u)" != 0 ] || fail "the server runs as root"
pass "serving, not as root"

client() { python3 -I examples/docker/inspect_client.py tests/images/test_image.jpg --url "$url" --timeout "$WAIT" "$@"; }
rc=0; client --reject dog --part part-0042 || rc=$?
[ "$rc" = 1 ] || fail "a part with a dog gave exit code $rc, not 1 (reject)"
rc=0; client --reject giraffe --part part-0043 || rc=$?
[ "$rc" = 0 ] || fail "a part without a giraffe gave exit code $rc, not 0 (pass)"
rc=0; client --reject scratch 2>/dev/null || rc=$?
[ "$rc" = 2 ] || fail "an unknown class gave exit code $rc, not 2 (no answer)"
# a photo that was still being written
head -c 20000 tests/images/test_image.jpg > "$work/partial.jpg"
rc=0; python3 -I examples/docker/inspect_client.py "$work/partial.jpg" --url "$url" \
  --timeout "$WAIT" --reject dog --part part-0044 2>/dev/null || rc=$?
[ "$rc" = 2 ] || fail "a truncated photo gave exit code $rc, not 2 (no answer)"
pass "the example client rejects, passes and refuses"

docker exec "$serve_name" cat /work/requests.jsonl > "$work/requests.jsonl"
python3 -I - "$work" <<'PY' || fail "the log doesn't match what was served"
import hashlib, json, pathlib, sys
work = pathlib.Path(sys.argv[1])
rows = [json.loads(line) for line in (work / "requests.jsonl").read_text().splitlines()]
sha = hashlib.sha256((work / "bundle" / "model.onnx").read_bytes()).hexdigest()
assert [r["request_id"] for r in rows] == ["part-0042", "part-0043", "part-0044"], rows
assert [r["status"] for r in rows] == [200, 200, 400], rows
assert all(r["model_sha256"] == sha and r["manifest_sha256"] for r in rows), rows
assert "dog" in rows[0]["detections"]["class_names"], rows[0]
PY
pass "the log names the parts and the model file's hash"

for _ in $(seq 1 "$WAIT"); do
  health=$(docker inspect -f '{{.State.Health.Status}}' "$serve_name")
  [ "$health" = healthy ] && break
  sleep 1
done
[ "$health" = healthy ] || fail "health check is $health"
pass "health check is healthy"
stop_cleanly "$serve_name"

# -- Studio ----------------------------------------------------------------------
docker run -d --name "$ui_name" -p 127.0.0.1::7860 "$FULL" >/dev/null
url=http://127.0.0.1:$(port "$ui_name" 7860)
wait_for "$url/api/health"
[ "$(docker exec "$ui_name" id -u)" != 0 ] || fail "Studio runs as root"
curl -fsS "$url/" | grep -qi "<div id=\"root\"" || fail "Studio's page is missing"
code=$(curl -s -o /dev/null -w '%{http_code}' -H 'Host: evil.example' "$url/api/health")
[ "$code" = 403 ] || fail "Studio answered as evil.example ($code)"
pass "Studio serves its page and refuses other host names"
stop_cleanly "$ui_name"
