#!/usr/bin/env bash
# Build and stage a self-contained Helios Linux guest bundle (Demantoid-first) containing:
#   - bin/helios-guest-agent      (Demantoid verified -O3 ELF64)
#   - bin/helios-ctl              (Demantoid verified -O3 ELF64)
#   - bin/libhelios_vk_icd.so     (Demantoid --shared cdylib when available, else Cargo fallback)
#   - bin/libhelios_cuda_icd.so   (optional --with-cuda; Demantoid --shared or Cargo fallback)
#   - install-helios-guest.sh, helios_icd.json, helios-shm-kmod/, README.md, SHA256SUMS.txt
#
# Usage:
#   ./helios/packaging/guest/build-linux-bundle.sh \
#     [--out /tmp/helios-linux-bundle] \
#     [--dm /path/to/dm] \
#     [--with-cuda] [--tar /tmp/helios-linux-bundle.tar.gz]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELIOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${HELIOS_ROOT}/.." && pwd)"
OUT_DIR="${HELIOS_ROOT}/target/linux-guest-bundle"
TAR_OUT=""
WITH_CUDA=0
DM_BIN="${DM_BIN:-}"

usage() {
  cat <<'EOF'
Usage: build-linux-bundle.sh [OPTIONS]

Options:
  --out <dir>     Output staging directory (default: helios/target/linux-guest-bundle)
  --dm <path>     Path to Demantoid compiler binary (default: auto-detected)
  --with-cuda     Also build and stage libhelios_cuda_icd.so
  --tar <path>    Optionally package the staged directory into a .tar.gz archive
  -h, --help      Show this help message
EOF
}

require_arg() {
  if [[ "$1" -lt 2 ]]; then
    echo "ERROR: option '$2' requires a value" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      require_arg $# "$1"
      OUT_DIR="$2"
      shift 2
      ;;
    --dm)
      require_arg $# "$1"
      DM_BIN="$2"
      shift 2
      ;;
    --tar)
      require_arg $# "$1"
      TAR_OUT="$2"
      shift 2
      ;;
    --with-cuda)
      WITH_CUDA=1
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

resolve_dm_bin() {
  if [[ -n "${DM_BIN}" && -x "${DM_BIN}" ]]; then
    return 0
  fi
  for candidate in \
    "$(command -v dm 2>/dev/null || true)" \
    "${REPO_ROOT}/../Demantoid/target/release/dm" \
    "${REPO_ROOT}/.build-tools/demantoid/target/release/dm" \
    "/usr/local/bin/dm"; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then
      DM_BIN="${candidate}"
      return 0
    fi
  done
  echo "ERROR: Demantoid compiler 'dm' not found. Pass --dm <path> or set DM_BIN." >&2
  exit 1
}

resolve_dm_bin
echo "[helios-linux-bundle] Using Demantoid compiler: ${DM_BIN}"

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/bin"

echo "[helios-linux-bundle] Verifying & building Demantoid helios-guest-agent (-O3)..."
(
  cd "${HELIOS_ROOT}/dm/helios-guest-agent"
  "${DM_BIN}" verify --check-lock specs.lock src/main.dm
  "${DM_BIN}" build --verified -O3 -o "${OUT_DIR}/bin/helios-guest-agent" src/main.dm
)

echo "[helios-linux-bundle] Verifying & building Demantoid helios-ctl (-O3)..."
(
  cd "${HELIOS_ROOT}/dm/helios-ctl"
  "${DM_BIN}" verify --check-lock specs.lock src/main.dm
  "${DM_BIN}" build --verified -O3 -o "${OUT_DIR}/bin/helios-ctl" src/main.dm
)

DM_SUPPORTS_SHARED=0
if ! "${DM_BIN}" build --shared 2>&1 | grep -q 'unknown option'; then
  DM_SUPPORTS_SHARED=1
fi

if [[ "${DM_SUPPORTS_SHARED}" -eq 1 && -f "${HELIOS_ROOT}/dm/helios-vk-icd/src/cdylib_vk.dm" ]]; then
  echo "[helios-linux-bundle] Building Demantoid libhelios_vk_icd.so (--shared --verified -O3)..."
  (
    cd "${HELIOS_ROOT}/dm/helios-vk-icd"
    "${DM_BIN}" verify --check-lock specs.lock src/main.dm
    "${DM_BIN}" build --shared --verified -O3 -o "${OUT_DIR}/bin/libhelios_vk_icd.so" src/cdylib_vk.dm
  )
elif [[ -f "${HELIOS_ROOT}/crates/helios-vk-icd/Cargo.toml" ]]; then
  echo "[helios-linux-bundle] Building libhelios_vk_icd.so via Cargo fallback..."
  cargo build --release --manifest-path "${HELIOS_ROOT}/Cargo.toml" -p helios-vk-icd
  cp -f "${HELIOS_ROOT}/target/release/libhelios_vk_icd.so" "${OUT_DIR}/bin/libhelios_vk_icd.so"
else
  echo "ERROR: neither Demantoid cdylib_vk.dm (--shared) nor Rust helios-vk-icd crate available." >&2
  exit 1
fi

if [[ "${WITH_CUDA}" -eq 1 ]]; then
  if [[ "${DM_SUPPORTS_SHARED}" -eq 1 && -f "${HELIOS_ROOT}/dm/helios-cuda-icd/src/cdylib_cuda.dm" ]]; then
    echo "[helios-linux-bundle] Building Demantoid libhelios_cuda_icd.so (--shared --verified -O3)..."
    (
      cd "${HELIOS_ROOT}/dm/helios-cuda-icd"
      "${DM_BIN}" verify --check-lock specs.lock src/main.dm
      "${DM_BIN}" build --shared --verified -O3 -o "${OUT_DIR}/bin/libhelios_cuda_icd.so" src/cdylib_cuda.dm
    )
  elif [[ -f "${HELIOS_ROOT}/crates/helios-cuda-icd/Cargo.toml" ]]; then
    echo "[helios-linux-bundle] Building libhelios_cuda_icd.so via Cargo fallback..."
    cargo build --release --manifest-path "${HELIOS_ROOT}/Cargo.toml" -p helios-cuda-icd
    cp -f "${HELIOS_ROOT}/target/release/libhelios_cuda_icd.so" "${OUT_DIR}/bin/libhelios_cuda_icd.so"
  fi
fi

cp -f "${SCRIPT_DIR}/install-helios-guest.sh" "${OUT_DIR}/install-helios-guest.sh"
chmod +x "${OUT_DIR}/install-helios-guest.sh"
cp -f "${SCRIPT_DIR}/helios_icd.json" "${OUT_DIR}/helios_icd.json"
cp -f "${SCRIPT_DIR}/README.md" "${OUT_DIR}/README.md"
if [[ -d "${SCRIPT_DIR}/helios-shm-kmod" ]]; then
  cp -r "${SCRIPT_DIR}/helios-shm-kmod" "${OUT_DIR}/helios-shm-kmod"
fi

(
  cd "${OUT_DIR}"
  find . -type f ! -name 'SHA256SUMS.txt' | sort | sed 's|^\./||' | xargs sha256sum > SHA256SUMS.txt
)

if [[ -n "${TAR_OUT}" ]]; then
  mkdir -p "$(dirname "${TAR_OUT}")"
  tar -C "${OUT_DIR}" -czf "${TAR_OUT}" .
  echo "[helios-linux-bundle] Created archive: ${TAR_OUT}"
fi

echo "[helios-linux-bundle] Staged Linux guest bundle at: ${OUT_DIR}"
cat "${OUT_DIR}/SHA256SUMS.txt"
