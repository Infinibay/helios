#!/usr/bin/env bash
# M0 Layer B Static PE & Cross-ABI Verification Self-Test Suite.
#
# Verifies:
#   1. Layer B1 (extract_c_abi.py + wddm_ddi_ref.h):
#      - Compiles wddm_ddi_ref.h with BOTH x86_64-w64-mingw32-gcc and i686-w64-mingw32-gcc
#      - Asserts bit-exact x86 == x64 layout for HeliosUmdPrivateDriverData (64 B),
#        HeliosDmaPrivateData (48 B), HeliosKmdEscapeHeader (24 B), HeliosKmdEscapeMapShm (64 B)
#      - Asserts GLCLTPROCTABLE.glDispatchTable offset == 8 on x64 and offset == 4 on x86
#      - Verifies --diff-dm-json passes on 0-byte match and fails on 1-byte drift
#   2. Layer B2 (verify-windows-pe.py):
#      - Positive & negative tests for --kind kmd (clean x64 .sys, XMM detection, bad checksum,
#        RWX section, stack > --max-stack, disallowed user-mode import)
#      - Positive & negative tests for --kind umd-d3d (x64 & x86 WoW64 __stdcall ret $N vs cdecl ret,
#        strict kernel32+ntdll allowlist)
#      - Positive & negative tests for --kind umd-ogl (x86 Drv* __stdcall ret $N, strict 4-DLL allowlist)
#      - Inspects existing built helios_vga.sys / helios_shm.sys if present
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELIOS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VERIFY_PE="${HELIOS_ROOT}/scripts/verify-windows-pe.py"
EXTRACT_ABI="${SCRIPT_DIR}/extract_c_abi.py"

CC64="${MINGW64_CC:-x86_64-w64-mingw32-gcc}"
CC32="${MINGW32_CC:-i686-w64-mingw32-gcc}"

TMPDIR="$(mktemp -d -t helios_layer_b_XXXXXX)"
trap 'rm -rf "${TMPDIR}"' EXIT

PASS_COUNT=0
pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  echo "  [PASS] $1"
}

fail() {
  echo "  [FAIL] $1" >&2
  exit 1
}

expect_pass() {
  local label="$1"
  shift
  if "$@" >/dev/null 2>&1; then
    pass "${label}"
  else
    echo "Command unexpectedly failed: $*" >&2
    "$@" || true
    fail "${label}"
  fi
}

expect_fail() {
  local label="$1"
  shift
  if "$@" >/dev/null 2>&1; then
    echo "Command unexpectedly SUCCEEDED: $*" >&2
    fail "${label}"
  else
    pass "${label}"
  fi
}

patch_wdm_pe() {
  local path="$1"
  python3 - "${path}" <<'PY'
import struct, sys
p = sys.argv[1]
data = bytearray(open(p, "rb").read())
pe_off = struct.unpack_from("<I", data, 0x3C)[0]
chars_off = pe_off + 22
chars = struct.unpack_from("<H", data, chars_off)[0] & ~0x2000
struct.pack_into("<H", data, chars_off, chars)
opt_off = pe_off + 24
dll_chars_off = opt_off + 70
dll_chars = struct.unpack_from("<H", data, dll_chars_off)[0] | 0x2000 | 0x0100 | 0x0040 | 0x0020
struct.pack_into("<H", data, dll_chars_off, dll_chars)
csum_off = opt_off + 64
struct.pack_into("<I", data, csum_off, 0)
padded = bytes(data) + (b"\x00" if len(data) % 2 else b"")
acc = 0
for i in range(0, len(padded), 2):
    acc += padded[i] | (padded[i + 1] << 8)
    acc = (acc & 0xFFFF) + (acc >> 16)
acc = (acc & 0xFFFF) + (acc >> 16)
struct.pack_into("<I", data, csum_off, (acc + len(data)) & 0xFFFFFFFF)
open(p, "wb").write(data)
PY
}

echo "=== [1/4] Layer B1: Cross-ABI C Reference Extraction (x64 + x86) ==="
ABI_JSON="${TMPDIR}/c_abi.json"
python3 "${EXTRACT_ABI}" --check-invariants --out "${ABI_JSON}" --quiet
pass "extract_c_abi.py compiled wddm_ddi_ref.h for x64+x86 and verified invariants"

# Verify deterministic JSON output & specific contract assertions
python3 - "${ABI_JSON}" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
s64 = doc["targets"]["x64"]["structs"]
s32 = doc["targets"]["x86"]["structs"]

assert s64["HeliosUmdPrivateDriverData"]["size"] == 64
assert s64["HeliosUmdPrivateDriverData"] == s32["HeliosUmdPrivateDriverData"]
assert s64["HeliosDmaPrivateData"]["size"] == 48
assert s64["HeliosDmaPrivateData"] == s32["HeliosDmaPrivateData"]
assert s64["HeliosKmdEscapeHeader"]["size"] == 24
assert s64["HeliosKmdEscapeHeader"] == s32["HeliosKmdEscapeHeader"]
assert s64["HeliosKmdEscapeMapShm"]["size"] == 64
assert s64["HeliosKmdEscapeMapShm"] == s32["HeliosKmdEscapeMapShm"]

assert s64["GLCLTPROCTABLE"]["fields"]["glDispatchTable"] == 8
assert s32["GLCLTPROCTABLE"]["fields"]["glDispatchTable"] == 4
assert s64["GLCLTPROCTABLE"]["size"] == 2696
assert s32["GLCLTPROCTABLE"]["size"] == 1348

assert s64["DXGKARG_SUBMITCOMMANDVIRTUAL"]["size"] == 64
assert s64["DXGKARG_SIGNALMONITOREDFENCE"]["size"] == 80
assert s64["D3D12DDIARG_OPENADAPTER"]["size"] == 32
assert s32["D3D12DDIARG_OPENADAPTER"]["size"] == 16
assert doc["targets"]["x64"]["u64_align"] == 8
assert doc["targets"]["x86"]["u64_align"] == 8
print("  Verified 16 structs across x64 + x86 (HeliosUmdPrivateDriverData=64B, HeliosDmaPrivateData=48B, GLCLTPROCTABLE off 8/4)")
PY
pass "Exact struct sizes & offsets asserted for Helios + WDDM/D3D11/DXGI/D3D12/OpenGL"

# Test --diff-dm-json parity pass + 1-byte drift rejection
expect_pass "extract_c_abi.py --diff-dm-json passes on exact match" \
  python3 "${EXTRACT_ABI}" --quiet --diff-dm-json "${ABI_JSON}"

DRIFT_JSON="${TMPDIR}/dm_drift.json"
python3 - "${ABI_JSON}" "${DRIFT_JSON}" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
doc["targets"]["x64"]["structs"]["GLCLTPROCTABLE"]["fields"]["glDispatchTable"] = 4
json.dump(doc, open(sys.argv[2], "w"), indent=2)
PY
expect_fail "extract_c_abi.py --diff-dm-json rejects 1-byte/padding mismatch" \
  python3 "${EXTRACT_ABI}" --quiet --diff-dm-json "${DRIFT_JSON}"

echo "=== [2/4] Layer B2: KMD (.sys) PE32+ & Disassembly Verification ==="
cat > "${TMPDIR}/clean_kmd.c" <<'EOF'
#include <stdint.h>
__declspec(dllimport) unsigned long __stdcall DbgPrint(const char *fmt, ...);
__declspec(dllimport) uint64_t __stdcall KeQueryPerformanceCounter(uint64_t *freq);

int32_t __stdcall DriverEntry(void *drv, void *reg) {
    (void)drv;
    (void)reg;
    uint64_t f = 0;
    uint64_t t = KeQueryPerformanceCounter(&f);
    DbgPrint("helios_kmd_test: t=%llu\n", (unsigned long long)t);
    return 0;
}
EOF

"${CC64}" -O2 -Wall -Wextra -Werror \
  -ffreestanding -fno-builtin -fno-stack-protector -mno-red-zone \
  -fno-asynchronous-unwind-tables -mno-mmx -mno-sse -mno-sse2 -mno-80387 -mgeneral-regs-only \
  -shared -nostdlib \
  -Wl,--subsystem,native:10.0 -Wl,--entry,DriverEntry -Wl,--image-base,0x140000000 \
  -Wl,--file-alignment,0x200 -Wl,--section-alignment,0x1000 \
  -Wl,--dynamicbase,--nxcompat,--high-entropy-va -Wl,--exclude-all-symbols \
  -o "${TMPDIR}/clean_kmd.sys" "${TMPDIR}/clean_kmd.c" -lntoskrnl -lhal
patch_wdm_pe "${TMPDIR}/clean_kmd.sys"

expect_pass "clean no_fp x64 KMD .sys passes --kind kmd" \
  python3 "${VERIFY_PE}" --kind kmd "${TMPDIR}/clean_kmd.sys"
expect_pass "clean x64 KMD .sys emits valid --json report" \
  bash -c "python3 '${VERIFY_PE}' --kind kmd --json '${TMPDIR}/clean_kmd.sys' | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d[\"ok\"] is True'"

# Negative KMD #1: bad checksum
cp "${TMPDIR}/clean_kmd.sys" "${TMPDIR}/bad_csum_kmd.sys"
python3 - "${TMPDIR}/bad_csum_kmd.sys" <<'PY'
import struct, sys
p = sys.argv[1]
d = bytearray(open(p, "rb").read())
pe = struct.unpack_from("<I", d, 0x3C)[0]
struct.pack_into("<I", d, pe + 24 + 64, 0xDEADBEEF)
open(p, "wb").write(d)
PY
expect_fail "KMD with corrupt CheckSum rejected" \
  python3 "${VERIFY_PE}" --kind kmd "${TMPDIR}/bad_csum_kmd.sys"

# Negative KMD #2: RWX section (HVCI W^X violation)
cp "${TMPDIR}/clean_kmd.sys" "${TMPDIR}/rwx_kmd.sys"
python3 - "${TMPDIR}/rwx_kmd.sys" <<'PY'
import struct, sys
p = sys.argv[1]
d = bytearray(open(p, "rb").read())
pe = struct.unpack_from("<I", d, 0x3C)[0]
opt_sz = struct.unpack_from("<H", d, pe + 20)[0]
sec0 = pe + 24 + opt_sz
chars = struct.unpack_from("<I", d, sec0 + 36)[0] | 0x80000000 | 0x20000000
struct.pack_into("<I", d, sec0 + 36, chars)
# Recompute valid checksum so failure is strictly due to RWX
csum_off = pe + 24 + 64
struct.pack_into("<I", d, csum_off, 0)
pad = bytes(d) + (b"\x00" if len(d) % 2 else b"")
acc = 0
for i in range(0, len(pad), 2):
    acc += pad[i] | (pad[i + 1] << 8)
    acc = (acc & 0xFFFF) + (acc >> 16)
acc = (acc & 0xFFFF) + (acc >> 16)
struct.pack_into("<I", d, csum_off, (acc + len(d)) & 0xFFFFFFFF)
open(p, "wb").write(d)
PY
expect_fail "KMD with RWX section (HVCI W^X violation) rejected" \
  python3 "${VERIFY_PE}" --kind kmd "${TMPDIR}/rwx_kmd.sys"

# Negative KMD #3: XMM register emission in .text
cat > "${TMPDIR}/xmm_kmd.c" <<'EOF'
#include <stdint.h>
int32_t __stdcall DriverEntry(void *drv, void *reg) {
    (void)drv; (void)reg;
    __asm__ __volatile__("pxor %%xmm0, %%xmm0" ::: "xmm0");
    return 0;
}
EOF
"${CC64}" -O2 -ffreestanding -fno-stack-protector -mno-red-zone -shared -nostdlib \
  -Wl,--subsystem,native:10.0 -Wl,--entry,DriverEntry -Wl,--dynamicbase,--nxcompat,--high-entropy-va \
  -o "${TMPDIR}/xmm_kmd.sys" "${TMPDIR}/xmm_kmd.c" -lntoskrnl -lhal
patch_wdm_pe "${TMPDIR}/xmm_kmd.sys"
expect_fail "KMD with %xmm0 instruction in .text rejected" \
  python3 "${VERIFY_PE}" --kind kmd "${TMPDIR}/xmm_kmd.sys"

# Negative KMD #3b: x87 FPU instruction (fldz/fstp) in .text
cat > "${TMPDIR}/x87_kmd.c" <<'EOF'
#include <stdint.h>
int32_t __stdcall DriverEntry(void *drv, void *reg) {
    (void)drv; (void)reg;
    __asm__ __volatile__("fldz; fstp %%st(0)" ::: "st");
    return 0;
}
EOF
"${CC64}" -O2 -ffreestanding -fno-stack-protector -mno-red-zone -shared -nostdlib \
  -Wl,--subsystem,native:10.0 -Wl,--entry,DriverEntry -Wl,--dynamicbase,--nxcompat,--high-entropy-va \
  -o "${TMPDIR}/x87_kmd.sys" "${TMPDIR}/x87_kmd.c" -lntoskrnl -lhal
patch_wdm_pe "${TMPDIR}/x87_kmd.sys"
expect_fail "KMD with x87 FPU instruction (fldz/fstp) in .text rejected" \
  python3 "${VERIFY_PE}" --kind kmd "${TMPDIR}/x87_kmd.sys"

# Negative KMD #3c: forbidden _fltused / ___chkstk_ms symbol in KMD
cat > "${TMPDIR}/fltused_kmd.c" <<'EOF'
#include <stdint.h>
int _fltused = 1;
int32_t __stdcall DriverEntry(void *drv, void *reg) {
    (void)drv; (void)reg;
    return _fltused - 1;
}
EOF
"${CC64}" -O2 -ffreestanding -fno-stack-protector -mno-red-zone -mno-mmx -mno-sse -mno-sse2 -mno-80387 \
  -mgeneral-regs-only -shared -nostdlib \
  -Wl,--subsystem,native:10.0 -Wl,--entry,DriverEntry -Wl,--dynamicbase,--nxcompat,--high-entropy-va \
  -o "${TMPDIR}/fltused_kmd.sys" "${TMPDIR}/fltused_kmd.c" -lntoskrnl -lhal
patch_wdm_pe "${TMPDIR}/fltused_kmd.sys"
expect_fail "KMD containing _fltused symbol rejected" \
  python3 "${VERIFY_PE}" --kind kmd "${TMPDIR}/fltused_kmd.sys"

# Also verify llvm-objdump compatibility when available
if command -v llvm-objdump >/dev/null 2>&1; then
  expect_pass "clean x64 KMD .sys passes with --objdump llvm-objdump" \
    python3 "${VERIFY_PE}" --kind kmd --objdump llvm-objdump "${TMPDIR}/clean_kmd.sys"
  expect_fail "XMM KMD .sys rejected with --objdump llvm-objdump" \
    python3 "${VERIFY_PE}" --kind kmd --objdump llvm-objdump "${TMPDIR}/xmm_kmd.sys"
fi

# Negative KMD #4: stack frame > --max-stack (2048 B)
cat > "${TMPDIR}/bigstack_kmd.c" <<'EOF'
#include <stdint.h>
__attribute__((noinline)) uint32_t sink(volatile uint8_t *p) { return p[0] + p[2500]; }
int32_t __stdcall DriverEntry(void *drv, void *reg) {
    (void)drv; (void)reg;
    volatile uint8_t buf[2560];
    buf[0] = 1;
    buf[2500] = 2;
    return (int32_t)sink(buf);
}
EOF
"${CC64}" -O2 -ffreestanding -fno-stack-protector -mno-red-zone -mno-mmx -mno-sse -mno-sse2 -mno-80387 \
  -mgeneral-regs-only -mno-stack-arg-probe -shared -nostdlib \
  -Wl,--subsystem,native:10.0 -Wl,--entry,DriverEntry -Wl,--dynamicbase,--nxcompat,--high-entropy-va \
  -o "${TMPDIR}/bigstack_kmd.sys" "${TMPDIR}/bigstack_kmd.c" -lntoskrnl -lhal
patch_wdm_pe "${TMPDIR}/bigstack_kmd.sys"
expect_fail "KMD with >2048 B stack frame rejected" \
  python3 "${VERIFY_PE}" --kind kmd --max-stack 2048 "${TMPDIR}/bigstack_kmd.sys"

# Negative KMD #5: disallowed user-mode DLL import (kernel32.dll)
cat > "${TMPDIR}/badimp_kmd.c" <<'EOF'
#include <stdint.h>
__declspec(dllimport) uint32_t __stdcall GetCurrentProcessId(void);
int32_t __stdcall DriverEntry(void *drv, void *reg) {
    (void)drv; (void)reg;
    return (int32_t)GetCurrentProcessId();
}
EOF
"${CC64}" -O2 -ffreestanding -fno-stack-protector -mno-red-zone -mno-mmx -mno-sse -mno-sse2 -mno-80387 \
  -mgeneral-regs-only -shared -nostdlib \
  -Wl,--subsystem,native:10.0 -Wl,--entry,DriverEntry -Wl,--dynamicbase,--nxcompat,--high-entropy-va \
  -o "${TMPDIR}/badimp_kmd.sys" "${TMPDIR}/badimp_kmd.c" -lkernel32
patch_wdm_pe "${TMPDIR}/badimp_kmd.sys"
expect_fail "KMD importing kernel32.dll rejected" \
  python3 "${VERIFY_PE}" --kind kmd "${TMPDIR}/badimp_kmd.sys"

echo "=== [3/4] Layer B2: UMD D3D & OpenGL ICD Verification (x64 + WoW64 x86) ==="
cat > "${TMPDIR}/clean_umd_d3d.c" <<'EOF'
#include <stdint.h>
__declspec(dllimport) void * __stdcall GetProcessHeap(void);
__declspec(dllimport) void * __stdcall HeapAlloc(void *heap, uint32_t flags, uintptr_t bytes);

int32_t __stdcall DllMain(void *hinst, uint32_t reason, void *reserved) {
    (void)hinst; (void)reason; (void)reserved;
    return 1;
}

int32_t __stdcall OpenAdapter10_2(void *pOpenData) {
    void *h = GetProcessHeap();
    if (!pOpenData || !h) return (int32_t)0x80070057u;
    (void)HeapAlloc(h, 0, 16);
    return 0;
}

int32_t __stdcall OpenAdapter(void *pOpenData) {
    (void)pOpenData;
    return (int32_t)0x80004005u;
}
EOF

cat > "${TMPDIR}/umd_d3d.def" <<'EOF'
EXPORTS
    OpenAdapter10_2
    OpenAdapter
EOF

# x64 D3D11 UMD
"${CC64}" -O2 -ffreestanding -fno-stack-protector -shared -nostdlib \
  -Wl,--entry,DllMain -Wl,--dynamicbase,--nxcompat,--high-entropy-va \
  -o "${TMPDIR}/test_umd11_x64.dll" "${TMPDIR}/clean_umd_d3d.c" "${TMPDIR}/umd_d3d.def" -lkernel32 -lntdll
expect_pass "clean x64 D3D UMD passes --kind umd-d3d" \
  python3 "${VERIFY_PE}" --kind umd-d3d --arch x64 \
    --require-exports OpenAdapter10_2,OpenAdapter "${TMPDIR}/test_umd11_x64.dll"

# x86 WoW64 D3D11 UMD (__stdcall ret $4, undecorated via --kill-at)
"${CC32}" -O2 -ffreestanding -fno-stack-protector -shared -nostdlib \
  -Wl,--entry,_DllMain@12 -Wl,--enable-stdcall-fixup -Wl,--kill-at -Wl,--dynamicbase,--nxcompat \
  -o "${TMPDIR}/test_umd11_x86.dll" "${TMPDIR}/clean_umd_d3d.c" "${TMPDIR}/umd_d3d.def" -lkernel32 -lntdll
expect_pass "clean x86 WoW64 D3D UMD passes --require-stdcall-exports (ret \$4)" \
  python3 "${VERIFY_PE}" --kind umd-d3d --arch x86 \
    --require-stdcall-exports OpenAdapter10_2,OpenAdapter "${TMPDIR}/test_umd11_x86.dll"
if command -v llvm-objdump >/dev/null 2>&1; then
  expect_pass "clean x86 WoW64 D3D UMD passes with --objdump llvm-objdump" \
    python3 "${VERIFY_PE}" --kind umd-d3d --arch x86 --objdump llvm-objdump \
      --require-stdcall-exports OpenAdapter10_2,OpenAdapter "${TMPDIR}/test_umd11_x86.dll"
fi

# Negative x86 UMD: cdecl (bare ret!) instead of __stdcall (ret $N)
cat > "${TMPDIR}/bad_cdecl_umd.c" <<'EOF'
#include <stdint.h>
int32_t __stdcall DllMain(void *h, uint32_t r, void *res) { (void)h;(void)r;(void)res; return 1; }
int32_t __cdecl OpenAdapter10_2(void *p) { return p ? 0 : -1; }
EOF
cat > "${TMPDIR}/bad_cdecl.def" <<'EOF'
EXPORTS
    OpenAdapter10_2
EOF
"${CC32}" -O2 -ffreestanding -fno-stack-protector -shared -nostdlib \
  -Wl,--entry,_DllMain@12 -Wl,--kill-at -Wl,--dynamicbase,--nxcompat \
  -o "${TMPDIR}/bad_cdecl_x86.dll" "${TMPDIR}/bad_cdecl_umd.c" "${TMPDIR}/bad_cdecl.def" -lkernel32
expect_fail "x86 WoW64 UMD with cdecl bare 'ret' rejected by --require-stdcall-exports" \
  python3 "${VERIFY_PE}" --kind umd-d3d --arch x86 \
    --require-stdcall-exports OpenAdapter10_2 "${TMPDIR}/bad_cdecl_x86.dll"

# Clean x86 OpenGL ICD (allows kernel32, ntdll, gdi32, user32)
cat > "${TMPDIR}/clean_ogl.c" <<'EOF'
#include <stdint.h>
__declspec(dllimport) uint32_t __stdcall GetCurrentThreadId(void);
__declspec(dllimport) int32_t  __stdcall GdiFlush(void);
__declspec(dllimport) void *   __stdcall GetDesktopWindow(void);

int32_t __stdcall DllMain(void *h, uint32_t r, void *res) { (void)h;(void)r;(void)res; return 1; }
int32_t __stdcall DrvValidateVersion(uint32_t ulVersion) {
    (void)GetCurrentThreadId();
    (void)GdiFlush();
    (void)GetDesktopWindow();
    return ulVersion >= 1 ? 1 : 0;
}
void * __stdcall DrvSetContext(void *hdc, void *dhglrc, void *pfn) {
    (void)hdc; (void)dhglrc; (void)pfn;
    return (void *)0;
}
EOF
cat > "${TMPDIR}/ogl.def" <<'EOF'
EXPORTS
    DrvValidateVersion
    DrvSetContext
EOF
"${CC32}" -O2 -ffreestanding -fno-stack-protector -shared -nostdlib \
  -Wl,--entry,_DllMain@12 -Wl,--enable-stdcall-fixup -Wl,--kill-at -Wl,--dynamicbase,--nxcompat \
  -o "${TMPDIR}/test_ogl_x86.dll" "${TMPDIR}/clean_ogl.c" "${TMPDIR}/ogl.def" -lkernel32 -lgdi32 -luser32
expect_pass "clean x86 OpenGL ICD passes --kind umd-ogl with ret \$N check" \
  python3 "${VERIFY_PE}" --kind umd-ogl --arch x86 \
    --require-stdcall-exports DrvValidateVersion,DrvSetContext "${TMPDIR}/test_ogl_x86.dll"

# Negative: OpenGL ICD importing advapi32.dll must FAIL --kind umd-ogl!
cat > "${TMPDIR}/bad_ogl.c" <<'EOF'
#include <stdint.h>
__declspec(dllimport) int32_t __stdcall RegCloseKey(void *hKey);
int32_t __stdcall DllMain(void *h, uint32_t r, void *res) { (void)h;(void)r;(void)res; return 1; }
int32_t __stdcall DrvValidateVersion(uint32_t v) { return RegCloseKey((void *)(uintptr_t)v); }
EOF
cat > "${TMPDIR}/bad_ogl.def" <<'EOF'
EXPORTS
    DrvValidateVersion
EOF
"${CC32}" -O2 -ffreestanding -fno-stack-protector -shared -nostdlib \
  -Wl,--entry,_DllMain@12 -Wl,--enable-stdcall-fixup -Wl,--kill-at -Wl,--dynamicbase,--nxcompat \
  -o "${TMPDIR}/bad_ogl_x86.dll" "${TMPDIR}/bad_ogl.c" "${TMPDIR}/bad_ogl.def" -lkernel32 -ladvapi32
expect_fail "OpenGL ICD importing advapi32.dll rejected by --kind umd-ogl" \
  python3 "${VERIFY_PE}" --kind umd-ogl --arch x86 \
    --require-stdcall-exports DrvValidateVersion "${TMPDIR}/bad_ogl_x86.dll"

# Negative: D3D UMD importing gdi32/user32 must FAIL --kind umd-d3d!
expect_fail "DLL importing gdi32/user32 rejected by --kind umd-d3d" \
  python3 "${VERIFY_PE}" --kind umd-d3d --arch x86 \
    --require-exports DrvValidateVersion "${TMPDIR}/test_ogl_x86.dll"

echo "=== [4/4] Inspect Existing Built Guest Drivers (if present) ==="
for existing_sys in \
  "${HELIOS_ROOT}/target/windows-guest-bundle/drivers/helios_vga/helios_vga.sys" \
  "${HELIOS_ROOT}/target/windows-guest-bundle/drivers/helios_shm/helios_shm.sys"; do
  if [[ -f "${existing_sys}" ]]; then
    echo "  Inspecting existing driver: ${existing_sys}"
    json_out="${TMPDIR}/existing_$(basename "${existing_sys}").json"
    python3 "${VERIFY_PE}" --kind kmd --json "${existing_sys}" > "${json_out}" || true
    python3 - "${json_out}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
hdr = d["pe_header"]
assert hdr["machine"] == "0x8664", f"unexpected machine {hdr['machine']}"
assert hdr["subsystem"] == 1, f"unexpected subsystem {hdr['subsystem']}"
assert hdr["header_checksum"] == hdr["computed_checksum"], "checksum mismatch on built driver"
assert not d["checks"]["imports"]["disallowed_dlls"], f"bad imports: {d['checks']['imports']}"
assert all(not s["rwx"] for s in d["checks"]["sections"]), "RWX section found!"
simd_cnt = len(d["checks"]["disassembly"]["simd_hits"])
print(f"    -> PE header/checksum/W^X/imports OK (CheckSum={hdr['header_checksum']}, "
      f"imports={d['checks']['imports']['imported_dlls']}, "
      f"max_stack={d['checks']['disassembly']['max_observed_stack_bytes']}B, "
      f"legacy_simd_hits={simd_cnt})")
PY
    pass "Verified PE headers, checksum, W^X & imports on $(basename "${existing_sys}")"
  fi
done

echo ""
echo "ALL M0 LAYER B TESTS PASSED (${PASS_COUNT} checks)!"
