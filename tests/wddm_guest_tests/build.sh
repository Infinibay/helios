#!/usr/bin/env bash
# Build & Verify Pure-Demantoid Windows WDDM 2.x Layer-D Guest Validation Binaries (TST-06..TST-09).
# Produces:
#   build/test_d3d11.exe      (x64 PE32+)  + build/test_d3d11_32.exe (x86 PE32)
#   build/test_ogl.exe        (x64 PE32+)  + build/test_ogl_32.exe   (x86 PE32)
#   build/test_d3d12.exe      (x64 PE32+)  + build/test_d3d12_32.exe (x86 PE32)
#   build/test_wddm_chaos.exe (x64 PE32+)
# Zero .c / .h files; zero CRT / msvcrt / ucrtbase / libgcc imports.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DM="${DM_BIN:-${DM:-/home/andres/Proyects/Demantoid/target/release/dm}}"
CC64="${MINGW64_CC:-x86_64-w64-mingw32-gcc}"
CC32="${MINGW32_CC:-i686-w64-mingw32-gcc}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/build}"
mkdir -p "${OUT_DIR}"

cd "${SCRIPT_DIR}"

echo "=== [1/5] Static Type/MVS/no_alloc Check (Host + Win64 x64 + Win32 x86) ==="
"${DM}" check src/main.dm
for src in src/test_d3d11.dm src/test_d3d11_d2d_dwrite.dm src/test_ogl.dm src/test_d3d12.dm src/test_wddm_chaos.dm; do
  "${DM}" check --target x86_64-pc-windows-gnu "${src}"
done
for src in src/test_d3d11.dm src/test_d3d11_d2d_dwrite.dm src/test_ogl.dm src/test_d3d12.dm; do
  "${DM}" check --target i686-pc-windows-gnu "${src}"
done

echo "=== [2/5] Formal Verification & Purity Audit (specs.lock + --strict-ffi --check-caps) ==="
if [[ -f "${SCRIPT_DIR}/specs.lock" ]]; then
  "${DM}" verify --all-modules --audit-specs --check-lock "${SCRIPT_DIR}/specs.lock" src/main.dm
else
  "${DM}" verify --all-modules --audit-specs --lock-specs "${SCRIPT_DIR}/specs.lock" src/main.dm
fi
"${DM}" audit --strict-ffi --check-caps src/main.dm
for src in src/test_d3d11.dm src/test_d3d11_d2d_dwrite.dm src/test_ogl.dm src/test_d3d12.dm src/test_wddm_chaos.dm; do
  "${DM}" audit --strict-ffi --target x86_64-pc-windows-gnu "${src}" > /dev/null
done
echo "  [PASS] dm audit --strict-ffi clean (0 violations) across src/main.dm + all 5 Windows EXEs"

echo "=== [3/5] Host Unit Tests (DM_ALLOC_DEBUG=1) & Cross-Arch ABI Folding Gate ==="
DM_ALLOC_DEBUG=1 "${DM}" test
"${DM}" run src/main.dm

# Verify `verify_win_abi_layouts` folds to `ret i1 true` on BOTH x64 & x86 Windows LLVM IR
"${DM}" build --target x86_64-pc-windows-gnu -O2 --lto none \
  --emit-llvm "${OUT_DIR}/abi_x64.ll" -o "${OUT_DIR}/abi_x64.o" src/win_dxgi_d3d_abi.dm
"${DM}" build --target i686-pc-windows-gnu -O2 --lto none \
  --emit-llvm "${OUT_DIR}/abi_x86.ll" -o "${OUT_DIR}/abi_x86.o" src/win_dxgi_d3d_abi.dm

python3 - "${OUT_DIR}/abi_x64.ll" "${OUT_DIR}/abi_x86.ll" <<'PY'
import re, sys
from pathlib import Path
for label, p in [("x64", sys.argv[1]), ("x86", sys.argv[2])]:
    txt = Path(p).read_text(encoding="utf-8")
    m = re.search(r"define[^\n]*@[^\n]*verify_win_abi_layouts[^\n]*\{(.*?)\n\}", txt, re.S)
    if not m or "ret i1 true" not in m.group(1):
        raise SystemExit(f"ERROR: [{label}] verify_win_abi_layouts did NOT constant-fold to `ret i1 true`!")
    print(f"  [PASS] [{label}] verify_win_abi_layouts constant-folded to `ret i1 true` (0-byte ABI parity)")
PY

echo "=== [4/5] Cross-Compile & Link All 7 Windows Guest Validation EXEs ==="
build_exe_x64() {
  local name="$1"
  local src="$2"
  shift 2
  "${DM}" build --freestanding --no-runtime-contracts -O2 --lto none \
    --target x86_64-pc-windows-gnu --features +sse,+sse2 \
    -o "${OUT_DIR}/${name}_x64.o" "${src}"
  "${CC64}" -nostdlib -Wl,--subsystem,console -Wl,--entry,mainCRTStartup \
    -Wl,--dynamicbase,--nxcompat,--high-entropy-va \
    -o "${OUT_DIR}/${name}.exe" "${OUT_DIR}/${name}_x64.o" "$@"
}

build_exe_x86() {
  local name="$1"
  local src="$2"
  shift 2
  "${DM}" build --freestanding --no-runtime-contracts -O2 --lto none \
    --target i686-pc-windows-gnu \
    -o "${OUT_DIR}/${name}_x86.o" "${src}"
  "${CC32}" -nostdlib -Wl,--subsystem,console -Wl,--entry,_mainCRTStartup \
    -Wl,--enable-stdcall-fixup -Wl,--dynamicbase,--nxcompat \
    -o "${OUT_DIR}/${name}_32.exe" "${OUT_DIR}/${name}_x86.o" "$@"
}

build_exe_x64 test_d3d11            src/test_d3d11.dm            -ld3d11 -ld3dcompiler_47 -luser32 -lkernel32
build_exe_x86 test_d3d11            src/test_d3d11.dm            -ld3d11 -ld3dcompiler_47 -luser32 -lkernel32
build_exe_x64 test_d3d11_d2d_dwrite src/test_d3d11_d2d_dwrite.dm -ld3d11 -ld3dcompiler_47 -luser32 -lkernel32
build_exe_x86 test_d3d11_d2d_dwrite src/test_d3d11_d2d_dwrite.dm -ld3d11 -ld3dcompiler_47 -luser32 -lkernel32
build_exe_x64 test_ogl        src/test_ogl.dm        -lopengl32 -lgdi32 -luser32 -lkernel32
build_exe_x86 test_ogl        src/test_ogl.dm        -lopengl32 -lgdi32 -luser32 -lkernel32
build_exe_x64 test_d3d12      src/test_d3d12.dm      -ld3d12 -ld3dcompiler_47 -ldxgi -luser32 -lkernel32
build_exe_x86 test_d3d12      src/test_d3d12.dm      -ld3d12 -ld3dcompiler_47 -ldxgi -luser32 -lkernel32
build_exe_x64 test_wddm_chaos src/test_wddm_chaos.dm -ld3d11 -luser32 -lkernel32

echo "=== [5/5] PE32+ / PE32 Header, Security & Import Allowlist Gate ==="
python3 - "${OUT_DIR}" <<'PY'
import struct, sys
from pathlib import Path

out_dir = Path(sys.argv[1])

FORBIDDEN_DLLS = {"msvcrt.dll", "ucrtbase.dll", "libgcc_s_seh-1.dll", "libgcc_s_dw2-1.dll", "libwinpthread-1.dll", "vcruntime140.dll"}

TARGETS = [
    ("test_d3d11.exe",            "x64", {"kernel32.dll", "user32.dll", "d3d11.dll", "d3dcompiler_47.dll"}),
    ("test_d3d11_32.exe",         "x86", {"kernel32.dll", "user32.dll", "d3d11.dll", "d3dcompiler_47.dll"}),
    ("test_d3d11_d2d_dwrite.exe",    "x64", {"kernel32.dll", "user32.dll", "d3d11.dll", "d3dcompiler_47.dll"}),
    ("test_d3d11_d2d_dwrite_32.exe", "x86", {"kernel32.dll", "user32.dll", "d3d11.dll", "d3dcompiler_47.dll"}),
    ("test_ogl.exe",        "x64", {"kernel32.dll", "user32.dll", "gdi32.dll", "opengl32.dll"}),
    ("test_ogl_32.exe",     "x86", {"kernel32.dll", "user32.dll", "gdi32.dll", "opengl32.dll"}),
    ("test_d3d12.exe",      "x64", {"kernel32.dll", "user32.dll", "dxgi.dll", "d3d12.dll", "d3dcompiler_47.dll"}),
    ("test_d3d12_32.exe",   "x86", {"kernel32.dll", "user32.dll", "dxgi.dll", "d3d12.dll", "d3dcompiler_47.dll"}),
    ("test_wddm_chaos.exe", "x64", {"kernel32.dll", "user32.dll", "d3d11.dll"}),
]

def rva_to_off(secs, rva):
    for vsize, vaddr, rsize, roff, _ in secs:
        span = max(vsize, rsize)
        if vaddr <= rva < vaddr + span:
            d = rva - vaddr
            if d < rsize:
                return roff + d
    return None

def read_cstr(data, off):
    end = data.find(b"\x00", off)
    return data[off:end].decode("ascii", errors="replace")

for fname, arch, allowed in TARGETS:
    p = out_dir / fname
    data = p.read_bytes()
    assert data[:2] == b"MZ", f"{fname}: missing MZ"
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[pe_off:pe_off+4] == b"PE\x00\x00", f"{fname}: missing PE"
    machine, nsec, _, _, _, opt_sz, chars = struct.unpack_from("<HHIIIHH", data, pe_off + 4)
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    entry_rva = struct.unpack_from("<I", data, opt_off + 16)[0]
    subsys, dll_chars = struct.unpack_from("<HH", data, opt_off + 68)
    dd_off = opt_off + (112 if magic == 0x20B else 96)

    exp_machine = 0x8664 if arch == "x64" else 0x014C
    exp_magic = 0x020B if arch == "x64" else 0x010B
    assert machine == exp_machine, f"{fname}: bad machine 0x{machine:04X}"
    assert magic == exp_magic, f"{fname}: bad opt magic 0x{magic:04X}"
    assert (chars & 0x2000) == 0, f"{fname}: should be EXE, not DLL"
    assert (chars & 0x0002) != 0, f"{fname}: missing IMAGE_FILE_EXECUTABLE_IMAGE"
    assert entry_rva != 0, f"{fname}: entry_rva == 0"
    assert subsys == 3, f"{fname}: expected CONSOLE subsystem 3, got {subsys}"
    req_dc = 0x0160 if arch == "x64" else 0x0140
    assert (dll_chars & req_dc) == req_dc, f"{fname}: missing ASLR/NX flags (0x{dll_chars:04X})"

    secs = []
    sec_off = opt_off + opt_sz
    for i in range(nsec):
        so = sec_off + i * 40
        vsize, vaddr, rsize, roff, _, _, _, _, schars = struct.unpack_from("<IIIIIIHHI", data, so + 8)
        assert not ((schars & 0x20000000) and (schars & 0x80000000)), f"{fname}: RWX section found!"
        secs.append((vsize, vaddr, rsize, roff, schars))

    imp_rva, _ = struct.unpack_from("<II", data, dd_off + 8)
    imported = set()
    if imp_rva:
        off = rva_to_off(secs, imp_rva)
        while off is not None and off + 20 <= len(data):
            oft, _, _, name_rva, ft = struct.unpack_from("<IIIII", data, off)
            if oft == 0 and name_rva == 0 and ft == 0:
                break
            noff = rva_to_off(secs, name_rva)
            if noff is not None:
                imported.add(read_cstr(data, noff).lower())
            off += 20

    bad = (imported & FORBIDDEN_DLLS) | (imported - allowed)
    assert not bad, f"{fname}: disallowed/CRT DLL imports: {sorted(bad)} (imported={sorted(imported)})"
    assert "kernel32.dll" in imported, f"{fname}: missing kernel32.dll import"
    print(f"  [PASS] {fname:22s} ({arch}, {len(data):6d} B, subsys=CONSOLE, DllChars=0x{dll_chars:04X}, 0 RWX, imports={sorted(imported)})")
PY

echo ""
echo "ALL 7 WDDM GUEST VALIDATION BINARIES BUILT & VERIFIED!"
ls -lh "${OUT_DIR}"/*.exe
