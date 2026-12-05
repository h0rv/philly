#!/usr/bin/env bash
# Check the public site on loopback. Set PHILLY_RESEARCH_ROOT to the separate
# who-owns-philly study directory to also check facts against all ten sealed archives.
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
if [[ -n ${PHILLY_RESEARCH_ROOT:-} ]]; then
  (cd "$PHILLY_RESEARCH_ROOT" && uv run --locked --offline python -m who_owns_philly.umbrella_snapshot && uv run --locked --offline python -m who_owns_philly.review_snapshot)
fi
export ASTRO_TELEMETRY_DISABLED=1 GITHUB_ACTIONS=true GITHUB_REPOSITORY=example/philly
unset SITE_URL
(cd "$site" && bun run build)
mkdir "$work/site" "$work/site/philly"
cp -R "$site/dist/." "$work/site/philly/"
export SITE_URL=https://philly.horv.co
(cd "$site" && bun run build)
cp -R "$site/dist/." "$work/site/"
if [[ -n ${PHILLY_RESEARCH_ROOT:-} ]]; then
  for prefix in '' '/philly'; do
    uv run --no-project --offline python tests/check_reader_facts.py --study "$PHILLY_RESEARCH_ROOT" --site "$work/site$prefix/explorations/who-owns-philly"
  done
fi
# Have the kernel choose the port. Never attach a test to someone else's preview.
python3 -u - "$work/site" >"$work/port" 2>"$work/server.log" <<'PY' &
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
