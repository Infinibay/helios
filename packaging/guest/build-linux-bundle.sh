#!/usr/bin/env bash
# Build and stage a 100% pure-Demantoid Helios Linux guest bundle (ZERO Cargo) containing:
#   - bin/helios-guest-agent      (Demantoid verified -O3 ELF64)
#   - bin/helios-ctl              (Demantoid verified -O3 ELF64)
#   - bin/libhelios_vk_icd.so     (Demantoid --shared --verified -O3 ELF64, 7 Khronos vk* exports)
#   - bin/libhelios_cuda_icd.so   (optional --with-cuda; Demantoid --shared --verified -O3, 85 cu* exports)
#   - install-helios-guest.sh, helios_icd.json, helios-shm-kmod/, README.md, SHA256SUMS.txt
#
# Usage:
#   ./helios/packaging/guest/build-linux-bundle.sh \
#     [--out /tmp/helios-linux-bundle] \
#     [--dm /path/to/dm] \
#     [--with-cuda] [--tar /tmp/helios-guest-linux.tar.gz]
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

echo "[helios-linux-bundle] Verifying & building Demantoid helios-guest-agent (--verified --no-runtime-contracts -O3 --lto full)..."
(
  cd "${HELIOS_ROOT}/dm/helios-guest-agent"
  "${DM_BIN}" verify --check-lock specs.lock src/main.dm
  "${DM_BIN}" build --verified --no-runtime-contracts -O3 --lto full -o "${OUT_DIR}/bin/helios-guest-agent" src/main.dm
)

echo "[helios-linux-bundle] Verifying & building Demantoid helios-ctl (--verified --no-runtime-contracts -O3 --lto full)..."
(
  cd "${HELIOS_ROOT}/dm/helios-ctl"
  "${DM_BIN}" verify --check-lock specs.lock src/main.dm
  "${DM_BIN}" build --verified --no-runtime-contracts -O3 --lto full -o "${OUT_DIR}/bin/helios-ctl" src/main.dm
)

echo "[helios-linux-bundle] Verifying & building Demantoid libhelios_vk_icd.so (--shared --verified --no-runtime-contracts -O3 --lto full)..."
(
  cd "${HELIOS_ROOT}/dm/helios-vk-icd"
  "${DM_BIN}" verify --check-lock specs.lock src/main.dm
  "${DM_BIN}" build --shared --verified --no-runtime-contracts -O3 --lto full -o "${OUT_DIR}/bin/libhelios_vk_icd.so" src/cdylib_vk.dm
)

if [[ "${WITH_CUDA}" -eq 1 ]]; then
  echo "[helios-linux-bundle] Verifying & building Demantoid libhelios_cuda_icd.so (--shared --verified --no-runtime-contracts -O3 --lto full)..."
  (
    cd "${HELIOS_ROOT}/dm/helios-cuda-icd"
    "${DM_BIN}" verify --check-lock specs.lock src/main.dm
    "${DM_BIN}" build --shared --verified --no-runtime-contracts -O3 --lto full -o "${OUT_DIR}/bin/libhelios_cuda_icd.so" src/cdylib_cuda.dm
  )
fi

cp -f "${SCRIPT_DIR}/install-helios-guest.sh" "${OUT_DIR}/install-helios-guest.sh"
chmod +x "${OUT_DIR}/install-helios-guest.sh"
bash -n "${OUT_DIR}/install-helios-guest.sh"
cp -f "${SCRIPT_DIR}/helios_icd.json" "${OUT_DIR}/helios_icd.json"
cp -f "${SCRIPT_DIR}/README.md" "${OUT_DIR}/README.md"
if [[ -d "${SCRIPT_DIR}/helios-shm-kmod" ]]; then
  cp -r "${SCRIPT_DIR}/helios-shm-kmod" "${OUT_DIR}/helios-shm-kmod"
fi

# Smoke-test the staged Linux installer into an isolated DESTDIR so packaging regressions
# (missing env files, broken systemd ordering, missing udev rules, or broken uninstall) fail at build time.
SMOKE_DIR="$(mktemp -d)"
trap 'rm -rf "${SMOKE_DIR}"' EXIT
echo "[helios-linux-bundle] Smoke-testing staged install-helios-guest.sh (DESTDIR)..."
"${OUT_DIR}/install-helios-guest.sh" --no-deps --destdir "${SMOKE_DIR}" >/dev/null
for req_rel in \
  "etc/environment" \
  "etc/environment.d/60-helios-gpu.conf" \
  "etc/profile.d/helios-gpu.sh" \
  "etc/X11/Xsession.d/60helios-gpu" \
  "etc/udev/rules.d/90-helios-ivshmem.rules" \
  "etc/systemd/system/helios-guest-agent.service" \
  "usr/local/bin/helios-guest-agent" \
  "usr/local/bin/helios-ctl" \
  "usr/local/bin/helios-gl" \
  "etc/chromium.d/60-helios-gpu" \
  "etc/firefox/policies/policies.json"; do
  if [[ ! -f "${SMOKE_DIR}/${req_rel}" ]]; then
    echo "ERROR: staged install smoke test missing ${req_rel}" >&2
    exit 1
  fi
done
if ! grep -q "Before=display-manager.service graphical.target" "${SMOKE_DIR}/etc/systemd/system/helios-guest-agent.service"; then
  echo "ERROR: helios-guest-agent.service missing display-manager ordering" >&2
  exit 1
fi
if ! grep -q "VK_ICD_FILENAMES=" "${SMOKE_DIR}/etc/environment.d/60-helios-gpu.conf"; then
  echo "ERROR: 60-helios-gpu.conf missing VK_ICD_FILENAMES" >&2
  exit 1
fi
if ! grep -q "GALLIUM_DRIVER=zink" "${SMOKE_DIR}/etc/environment" || ! grep -q "LIBGL_KOPPER_DRI2=1" "${SMOKE_DIR}/etc/environment"; then
  echo "ERROR: /etc/environment missing GALLIUM_DRIVER=zink or LIBGL_KOPPER_DRI2=1" >&2
  exit 1
fi
if grep -q "MESA_LOADER_DRIVER_OVERRIDE=zink" "${SMOKE_DIR}/etc/environment" "${SMOKE_DIR}/etc/environment.d/60-helios-gpu.conf"; then
  echo "ERROR: MESA_LOADER_DRIVER_OVERRIDE=zink must not be set (breaks Mesa 26.2 EGL Kopper)" >&2
  exit 1
fi
"${OUT_DIR}/install-helios-guest.sh" --uninstall --destdir "${SMOKE_DIR}" >/dev/null
rm -rf "${SMOKE_DIR}"
trap - EXIT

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
