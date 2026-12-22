#!/usr/bin/env bash
# Cross-compile helios_shm.sys (Windows x64 WDM kernel driver) on Linux using MinGW-w64
# and patch its PE Optional Header CheckSum (mandatory for ntoskrnl MmLoadSystemImage).
#
# Usage:
#   ./helios/packaging/guest/helios-shm-win/build.sh [--out <dir>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/out"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      OUT_DIR="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--out <dir>]"
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

CC="${MINGW64_CC:-x86_64-w64-mingw32-gcc}"
OBJDUMP="${MINGW64_OBJDUMP:-x86_64-w64-mingw32-objdump}"

if ! command -v "${CC}" >/dev/null 2>&1; then
  echo "ERROR: ${CC} not found (install mingw-w64-gcc)" >&2
  exit 1
fi

DDK_INC=""
for cand in \
  "/usr/x86_64-w64-mingw32/include/ddk" \
  "/usr/x86_64-w64-mingw32/sys-root/mingw/include/ddk"; do
  if [[ -f "${cand}/wdm.h" ]]; then
    DDK_INC="${cand}"
    break
  fi
done

if [[ -z "${DDK_INC}" ]]; then
  echo "ERROR: MinGW-w64 DDK headers (ddk/wdm.h) not found" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
SYS_OUT="${OUT_DIR}/helios_shm.sys"

echo "[helios-shm-win] Compiling helios_shm.sys with ${CC} (DDK=${DDK_INC})..."
"${CC}" \
  -O2 -Wall -Wextra -Werror \
  -D_KERNEL_MODE=1 -D_AMD64_=1 -DAMD64=1 -D_WIN64=1 -DWINVER=0x0A00 -D_WIN32_WINNT=0x0A00 \
  -I"${DDK_INC}" -I"${SCRIPT_DIR}" \
  -ffreestanding -fno-stack-protector -mno-red-zone -fno-asynchronous-unwind-tables \
  -shared -nostdlib \
  -Wl,--subsystem,native:10.0 \
  -Wl,--entry,DriverEntry \
  -Wl,--image-base,0x140000000 \
  -Wl,--dynamicbase \
  -Wl,--nxcompat \
  -Wl,--high-entropy-va \
  -Wl,--file-alignment,0x200 \
  -Wl,--section-alignment,0x1000 \
  -Wl,--exclude-all-symbols \
  -o "${SYS_OUT}" \
  "${SCRIPT_DIR}/helios_shm.c" \
  -lntoskrnl -lhal

# Finalize native WDM driver PE headers (clear IMAGE_FILE_DLL, set WDM_DRIVER, patch CheckSum).
python3 - "${SYS_OUT}" <<'PY'
import struct, sys

path = sys.argv[1]
data = bytearray(open(path, "rb").read())
if len(data) < 0x100 or data[:2] != b"MZ":
    raise SystemExit("Invalid PE header")
pe_off = struct.unpack_from("<I", data, 0x3C)[0]
if data[pe_off:pe_off + 4] != b"PE\x00\x00":
    raise SystemExit("Missing PE signature")

# Clear IMAGE_FILE_DLL (0x2000) in COFF Characteristics so Windows loads as a pure .sys driver.
coff_chars_off = pe_off + 22
coff_chars = struct.unpack_from("<H", data, coff_chars_off)[0]
coff_chars &= ~0x2000
struct.pack_into("<H", data, coff_chars_off, coff_chars)

opt_off = pe_off + 24
# Set IMAGE_DLLCHARACTERISTICS_WDM_DRIVER (0x2000) in Optional Header DllCharacteristics.
dll_chars_off = opt_off + 70
dll_chars = struct.unpack_from("<H", data, dll_chars_off)[0]
dll_chars |= 0x2000
struct.pack_into("<H", data, dll_chars_off, dll_chars)

csum_off = opt_off + 64
struct.pack_into("<I", data, csum_off, 0)

# Standard 16-bit end-around-carry checksum + file length (matches imagehlp!CheckSumMappedFile)
padded = bytes(data) + (b"\x00" if len(data) % 2 else b"")
csum = 0
for i in range(0, len(padded), 2):
    word = padded[i] | (padded[i + 1] << 8)
    csum += word
    csum = (csum & 0xFFFF) + (csum >> 16)
csum = (csum & 0xFFFF) + (csum >> 16)
final_csum = (csum + len(data)) & 0xFFFFFFFF
if final_csum == 0:
    raise SystemExit("Computed zero PE checksum")
struct.pack_into("<I", data, csum_off, final_csum)
open(path, "wb").write(data)
print(f"[helios-shm-win] Finalized WDM PE: Characteristics=0x{coff_chars:04X} DllCharacteristics=0x{dll_chars:04X} CheckSum=0x{final_csum:08X} ({len(data)} bytes)")
PY

cp -f "${SCRIPT_DIR}/helios_shm.inf" "${OUT_DIR}/helios_shm.inf"

# Verify pure kernel imports (ONLY ntoskrnl.exe / HAL.dll, zero user-mode DLLs)
if command -v "${OBJDUMP}" >/dev/null 2>&1; then
  IMPORTS="$("${OBJDUMP}" -p "${SYS_OUT}" | awk '/DLL Name:/ { print tolower($3) }' | sort -u)"
  echo "[helios-shm-win] Verified kernel imports: ${IMPORTS//$'\n'/, }"
  while IFS= read -r dll; do
    [[ -z "${dll}" ]] && continue
    if [[ "${dll}" != "ntoskrnl.exe" && "${dll}" != "hal.dll" ]]; then
      echo "ERROR: unexpected non-kernel DLL import in helios_shm.sys: ${dll}" >&2
      exit 1
    fi
  done <<< "${IMPORTS}"
fi

echo "[helios-shm-win] Built: ${SYS_OUT}"
