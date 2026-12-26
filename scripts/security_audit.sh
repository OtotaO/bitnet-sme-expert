#!/usr/bin/env bash
# Static scan plus a vulnerability audit of uv.lock, i.e. the versions the image
# and CI install rather than whatever a fresh resolve would pick today.
# Run by the `security` job in ci.yml and weekly by security.yml. Locally: make audit
set -euo pipefail
cd "$(dirname "$0")/.."

# Advisories without a fixed release, reviewed 2026-12-26. Drop each when one ships:
# - diskcache CVE-2025-69872: DSPy's local response cache, not reachable by requests.
# - orjson PYSEC-2026-4403, -4405: orjson.loads(), which nothing here calls on
#   request data. PYSEC-2026-4406: orjson.dumps() of nested arrays; DSPy uses it for
#   cache keys, whose shape requests cannot choose. The lock stays on 3.11.9 because
#   3.12 and 3.13 add a further overflow (PYSEC-2026-4404).
# - pillow CVE-2026-137940: ImageMath, which nothing installed here uses.
IGNORED=(CVE-2025-69872 PYSEC-2026-4403 PYSEC-2026-4405 PYSEC-2026-4406 CVE-2026-137940)

uvx bandit -r app/ -lll -iii

requirements="$(mktemp)"
trap 'rm -f "$requirements"' EXIT
uv export --frozen --all-extras --no-emit-project --format requirements-txt \
  --output-file "$requirements" > /dev/null
uvx pip-audit --requirement "$requirements" --disable-pip "${IGNORED[@]/#/--ignore-vuln=}"
