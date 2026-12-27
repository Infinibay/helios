#!/usr/bin/env bash
# Build helios-gpu-suite.exe (x86_64-pc-windows-gnu release), stage it into the
# Windows guest bundle served by infinibay-backend, and verify HTTP 200.
#
# Usage:
#   ./helios/scripts/run-gpu-suite.sh [--base-url http://127.0.0.1:4000] [--skip-http-check]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELIOS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MANIFEST="${HELIOS_ROOT}/Cargo.toml"
TARGET="x86_64-pc-windows-gnu"
STAGE_DIR="${HELIOS_ROOT}/target/windows-guest-bundle/bin"
STAGE_BIN="${STAGE_DIR}/helios-gpu-suite.exe"
BASE_URL="${BACKEND_URL:-http://127.0.0.1:4000}"
SKIP_HTTP_CHECK=0

usage() {
  cat <<'EOF'
Usage: run-gpu-suite.sh [OPTIONS]

Build and stage helios-gpu-suite.exe for Windows guests.

Options:
  --base-url <url>     Backend base URL for HTTP verification (default: http://127.0.0.1:4000)
  --skip-http-check    Skip verifying HTTP 200 on /helios/guest-win/bin/helios-gpu-suite.exe
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --base-url requires a value" >&2
        exit 2
      fi
      BASE_URL="$2"
      shift 2
      ;;
    --skip-http-check)
      SKIP_HTTP_CHECK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

echo "[gpu-suite] Building helios-gpu-suite (${TARGET}, release)..."
cargo build --release \
  --manifest-path "${MANIFEST}" \
  --target "${TARGET}" \
  -p helios-gpu-suite

BUILT_BIN="${HELIOS_ROOT}/target/${TARGET}/release/helios-gpu-suite.exe"
if [[ ! -f "${BUILT_BIN}" ]]; then
  echo "ERROR: expected binary not found at ${BUILT_BIN}" >&2
  exit 1
fi

mkdir -p "${STAGE_DIR}"
TMP_BIN="${STAGE_BIN}.tmp.$$"
cp "${BUILT_BIN}" "${TMP_BIN}"
chmod 0755 "${TMP_BIN}"
mv -f "${TMP_BIN}" "${STAGE_BIN}"

SIZE_BYTES="$(stat -c '%s' "${STAGE_BIN}")"
SHA256="$(sha256sum "${STAGE_BIN}" | awk '{print $1}')"
echo "[gpu-suite] Staged: ${STAGE_BIN} (${SIZE_BYTES} bytes, sha256=${SHA256})"

if [[ "${SKIP_HTTP_CHECK}" -eq 0 ]]; then
  URL="${BASE_URL%/}/helios/guest-win/bin/helios-gpu-suite.exe"
  HTTP_CODE="$(curl -sS -o /dev/null -w '%{http_code}' "${URL}")"
  if [[ "${HTTP_CODE}" != "200" ]]; then
    echo "ERROR: expected HTTP 200 from ${URL}, got ${HTTP_CODE}" >&2
    exit 1
  fi
  echo "[gpu-suite] Verified HTTP ${HTTP_CODE} at ${URL}"
fi

cat <<'EOF'

Guest download & run example (Windows PowerShell):
  $dir = "C:\ProgramData\Infinibay\Helios\suite"
  New-Item -ItemType Directory -Force $dir | Out-Null
  Invoke-WebRequest -UseBasicParsing http://10.10.1.1:4000/helios/guest-win/bin/helios-gpu-suite.exe -OutFile "$dir\helios-gpu-suite.exe"
  & "$dir\helios-gpu-suite.exe" --api all --res 1920x1080 --frames 180 --json "$dir\report.json"
EOF
