#!/usr/bin/env bash
# Cross-compile helios_vga.sys (Windows x64 WDDM 1.2 KMDOD kernel driver) on Linux using MinGW-w64.
#
# Usage:
#   ./helios/packaging/guest/helios-vga-win/build.sh [--out /path/to/out_dir]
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
  echo "ERROR: ${CC} not found. Install mingw-w64 (e.g. pacman -S mingw-w64-gcc / apt install gcc-mingw-w64-x86-64)." >&2
  exit 1
fi

DDK_INC=""
for cand in \
  /usr/x86_64-w64-mingw32/include/ddk \
  /usr/x86_64-w64-mingw32/sys-root/mingw/include/ddk \
  /usr/share/mingw-w64/include/ddk; do
  if [[ -f "${cand}/wdm.h" ]]; then
    DDK_INC="${cand}"
    break
  fi
done

if [[ -z "${DDK_INC}" ]]; then
  echo "ERROR: MinGW-w64 DDK headers (ddk/wdm.h) not found." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
OUT_SYS="${OUT_DIR}/helios_vga.sys"

echo "[helios-vga-win] Compiling helios_vga.sys with ${CC} (DDK=${DDK_INC})..."
"${CC}" \
  -O2 -Wall -Wextra -Werror \
  -fno-stack-protector -mno-red-zone -fno-asynchronous-unwind-tables \
  -ffreestanding -fno-builtin \
  -D_KERNEL_MODE=1 -DWINNT=1 -DNTDDI_VERSION=0x0A000000 -D_WIN32_WINNT=0x0A00 \
  -I"${DDK_INC}" -I"${SCRIPT_DIR}" \
  -shared -nostdlib \
  -Wl,--subsystem,native:10.0 \
  -Wl,--entry,DriverEntry \
  -Wl,--image-base,0x140000000 \
  -Wl,--file-alignment,0x200 \
  -Wl,--section-alignment,0x1000 \
  -Wl,--dynamicbase,--nxcompat,--high-entropy-va \
  -Wl,--exclude-all-symbols \
  -o "${OUT_SYS}" \
  "${SCRIPT_DIR}/virtio_pci.c" \
  "${SCRIPT_DIR}/virtio_gpu.c" \
  "${SCRIPT_DIR}/helios_vidpn.c" \
  "${SCRIPT_DIR}/helios_vga.c" \
  -lntoskrnl -lhal

# Finalize Windows x64 WDM driver PE header:
# 1. Clear IMAGE_FILE_DLL (0x2000) added by MinGW `-shared` so Windows treats it as a kernel driver.
# 2. Set IMAGE_DLLCHARACTERISTICS_WDM_DRIVER (0x2000) alongside DYNAMIC_BASE | NX_COMPAT | HIGH_ENTROPY_VA.
# 3. Compute and store the standard 32-bit PE CheckSum (required by Windows kernel loader).
python3 - "${OUT_SYS}" <<'PY'
import struct, sys

path = sys.argv[1]
data = bytearray(open(path, "rb").read())
pe_off = struct.unpack_from("<I", data, 0x3C)[0]
assert data[pe_off:pe_off+4] == b"PE\0\0", "invalid PE signature"

# COFF FileHeader.Characteristics: clear IMAGE_FILE_DLL (0x2000)
chars_off = pe_off + 4 + 18
chars = struct.unpack_from("<H", data, chars_off)[0]
chars &= ~0x2000
struct.pack_into("<H", data, chars_off, chars)

# OptionalHeader (PE32+): DllCharacteristics |= IMAGE_DLLCHARACTERISTICS_WDM_DRIVER (0x2000)
opt_off = pe_off + 24
assert struct.unpack_from("<H", data, opt_off)[0] == 0x20B, "expected PE32+"
dll_chars_off = opt_off + 70
dll_chars = struct.unpack_from("<H", data, dll_chars_off)[0]
dll_chars |= 0x2000 | 0x0100 | 0x0040 | 0x0020
struct.pack_into("<H", data, dll_chars_off, dll_chars)

# Zero CheckSum field before computing standard PE checksum
csum_off = opt_off + 64
struct.pack_into("<I", data, csum_off, 0)

# Standard Windows MapFileAndCheckSum algorithm (16-bit fold with end-around carry + file length)
padded = bytes(data) + (b"\0" if len(data) % 2 else b"")
acc = 0
for i in range(0, len(padded), 2):
    acc += padded[i] | (padded[i + 1] << 8)
    acc = (acc & 0xFFFF) + (acc >> 16)
acc = (acc & 0xFFFF) + (acc >> 16)
checksum = (acc + len(data)) & 0xFFFFFFFF
struct.pack_into("<I", data, csum_off, checksum)

open(path, "wb").write(data)
print(f"[helios-vga-win] Finalized WDM PE: Characteristics=0x{chars:04X} DllCharacteristics=0x{dll_chars:04X} CheckSum=0x{checksum:08X} ({len(data)} bytes)")
PY

# Verify kernel-only imports (strictly ntoskrnl.exe and HAL.dll)
if command -v "${OBJDUMP}" >/dev/null 2>&1; then
  IMPORTS="$("${OBJDUMP}" -p "${OUT_SYS}" | awk '/DLL Name:/ {print $3}' | sort -u)"
  echo "[helios-vga-win] Verified kernel imports: ${IMPORTS//$'\n'/, }"
  BAD="$(printf '%s\n' "${IMPORTS}" | grep -viE '^(ntoskrnl\.exe|hal\.dll)$' || true)"
  if [[ -n "${BAD}" ]]; then
    echo "ERROR: unexpected non-kernel DLL imports in helios_vga.sys: ${BAD}" >&2
    exit 1
  fi
fi

cp -f "${SCRIPT_DIR}/helios_vga.inf" "${OUT_DIR}/helios_vga.inf"
echo "[helios-vga-win] Built: ${OUT_SYS}"
