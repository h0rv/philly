#!/usr/bin/env bash
# Local publication gate. Uses only installed packages, archived records and a loopback server.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
site="$here/../../website"
work=$(mktemp -d)
server=''
cleanup() {
  if [[ -n $server ]]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi
  rm -rf "$work"
}
trap cleanup EXIT
cd "$here"
uv run --locked --offline python -m who_owns_philly.umbrella_snapshot
uv run --locked --offline python -m who_owns_philly.review_snapshot
export ASTRO_TELEMETRY_DISABLED=1 GITHUB_ACTIONS=true GITHUB_REPOSITORY=example/philly
unset SITE_URL
(cd "$site" && bun run build)
mkdir "$work/site" "$work/site/philly"
cp -R "$site/dist/." "$work/site/philly/"
export SITE_URL=https://philly.horv.co
(cd "$site" && bun run build)
cp -R "$site/dist/." "$work/site/"
for prefix in '' '/philly'; do
  uv run --no-project --offline python tests/check_reader_facts.py --site "$work/site$prefix/explorations/who-owns-philly"
done
# Have the kernel choose the port. Never attach a test to someone else's preview.
.venv/bin/python -u - "$work/site" >"$work/port" 2>"$work/server.log" <<'PY' &
import os, sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
os.chdir(sys.argv[1])
with ThreadingHTTPServer(('127.0.0.1', 0), SimpleHTTPRequestHandler) as server:
    print(server.server_port, flush=True)
    server.serve_forever()
PY
server=$!
for _ in {1..50}; do [[ -s "$work/port" ]] && break; sleep .1; done
read -r port < "$work/port"
node tests/check_reader_site.cjs "http://127.0.0.1:$port/" "http://127.0.0.1:$port/philly/"
printf '%s\n' 'Verified both site bases. website/dist contains the custom-domain build.'
