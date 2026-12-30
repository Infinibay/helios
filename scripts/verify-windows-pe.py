#!/usr/bin/env python3
"""Static PE32+ / PE32 Security & Cross-ABI Verification Gate (M0 Layer B2).

Zero external dependencies (Python 3 stdlib + host MinGW/LLVM objdump).

Modes:
  --kind kmd      Windows x64 WDDM Kernel-Mode Driver (.sys)
  --kind umd-d3d  Windows x64/x86 D3D11/D3D12 User-Mode Driver (.dll)
  --kind umd-ogl  Windows x64/x86 OpenGL ICD (.dll)

Examples:
  verify-windows-pe.py --kind kmd helios_kmd.sys
  verify-windows-pe.py --kind umd-d3d --arch x86 \
      --require-stdcall-exports OpenAdapter10_2 helios_umd11_32.dll
  verify-windows-pe.py --kind umd-ogl --arch x86 \
      --require-stdcall-exports DrvValidateVersion,DrvSetContext helios_ogl_32.dll
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

# PE constants
IMAGE_FILE_MACHINE_I386 = 0x014C
IMAGE_FILE_MACHINE_AMD64 = 0x8664
IMAGE_NT_OPTIONAL_HDR32_MAGIC = 0x010B
IMAGE_NT_OPTIONAL_HDR64_MAGIC = 0x020B

IMAGE_FILE_EXECUTABLE_IMAGE = 0x0002
IMAGE_FILE_DLL = 0x2000

IMAGE_SUBSYSTEM_NATIVE = 1

IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA = 0x0020
IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE = 0x0040
IMAGE_DLLCHARACTERISTICS_NX_COMPAT = 0x0100
IMAGE_DLLCHARACTERISTICS_WDM_DRIVER = 0x2000

KMD_REQUIRED_DLL_CHARS = (
    IMAGE_DLLCHARACTERISTICS_WDM_DRIVER
    | IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE
    | IMAGE_DLLCHARACTERISTICS_NX_COMPAT
    | IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA
)

IMAGE_SCN_MEM_EXECUTE = 0x20000000
IMAGE_SCN_MEM_READ = 0x40000000
IMAGE_SCN_MEM_WRITE = 0x80000000

KMD_ALLOWED_IMPORTS = {"ntoskrnl.exe", "hal.dll"}
UMD_D3D_ALLOWED_IMPORTS = {"kernel32.dll", "ntdll.dll"}
UMD_OGL_ALLOWED_IMPORTS = {"kernel32.dll", "ntdll.dll", "gdi32.dll", "user32.dll"}

KMD_FORBIDDEN_SYMBOLS = (
    "___chkstk_ms",
    "__chkstk_ms",
    "__security_cookie",
    "_fltused",
    "malloc",
    "free",
    "abort",
)

# Vector / SIMD registers forbidden in KMD executable code
KMD_SIMD_REG_RE = re.compile(r"(?:%[xyz]mm\d+|%mm[0-7])\b", re.IGNORECASE)

# x87 FPU mnemonics forbidden in KMD executable code
KMD_X87_MNEMONIC_RE = re.compile(
    r"^(?:"
    r"fld|fld1|fldl2t|fldl2e|fldpi|fldlg2|fldln2|fldz|fldcw|fldenv|fild|fbld|"
    r"fst|fstp|fstcw|fnstcw|fstenv|fnstenv|fstsw|fnstsw|fist|fistp|fisttp|fbstp|"
    r"fadd|faddp|fiadd|fsub|fsubp|fsubr|fsubrp|fisub|fisubr|"
    r"fmul|fmulp|fimul|fdiv|fdivp|fdivr|fdivrp|fidiv|fidivr|"
    r"fcom|fcomp|fcompp|fcomi|fcomip|fucom|fucomp|fucompp|fucomi|fucomip|ficom|ficomp|"
    r"fxch|fchs|fabs|ftst|fxam|fsqrt|fsin|fcos|fsincos|fptan|fpatan|"
    r"f2xm1|fyl2x|fyl2xp1|fscale|fprem|fprem1|frndint|fxtract|"
    r"fcmovb|fcmove|fcmovbe|fcmovu|fcmovnb|fcmovne|fcmovnbe|fcmovnu|"
    r"finit|fninit|fclex|fnclex|ffree|fdecstp|fincstp|fnop|fwait|fsave|fnsave|frstor"
    r")[lswqt]?$",
    re.IGNORECASE,
)

# Stack frame subtraction patterns in x86-64 AT&T disassembly
SUB_RSP_RE = re.compile(
    r"^sub[ql]?\s+\$(0x[0-9a-fA-F]+|\d+)\s*,\s*%rsp\b",
    re.IGNORECASE,
)
ADD_NEG_RSP_RE = re.compile(
    r"^add[ql]?\s+\$-(0x[0-9a-fA-F]+|\d+)\s*,\s*%rsp\b",
    re.IGNORECASE,
)
LEA_NEG_RSP_RE = re.compile(
    r"^lea[ql]?\s+-(0x[0-9a-fA-F]+|\d+)\(%rsp\)\s*,\s*%rsp\b",
    re.IGNORECASE,
)

# Objdump line parsers (GNU binutils objdump and llvm-objdump)
OBJDUMP_FUNC_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
OBJDUMP_INSN_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2}\s+)+)\s*(.*)$"
)
X86_RET_IMM_RE = re.compile(
    r"^ret[lwq]?\s+\$(0x[0-9a-fA-F]+|\d+)\b",
    re.IGNORECASE,
)
X86_RET_BARE_RE = re.compile(r"^ret[lwq]?\s*$", re.IGNORECASE)
X86_JMP_RE = re.compile(r"^jmp[lwq]?\b", re.IGNORECASE)
X86_BRANCH_TARGET_RE = re.compile(r"\b([0-9a-fA-F]{4,16})\s+<")


@dataclass
class SectionInfo:
    name: str
    virtual_size: int
    virtual_address: int
    raw_size: int
    raw_offset: int
    characteristics: int

    @property
    def is_executable(self) -> bool:
        return bool(self.characteristics & IMAGE_SCN_MEM_EXECUTE)

    @property
    def is_writable(self) -> bool:
        return bool(self.characteristics & IMAGE_SCN_MEM_WRITE)

    @property
    def is_rwx(self) -> bool:
        return self.is_executable and self.is_writable


@dataclass
class ParsedPE:
    path: Path
    raw: bytes
    pe_offset: int
    opt_offset: int
    machine: int
    magic: int
    is_pe64: bool
    arch: str
    characteristics: int
    entry_point_rva: int
    image_base: int
    header_checksum: int
    computed_checksum: int
    subsystem: int
    dll_characteristics: int
    data_dirs: List[Tuple[int, int]]
    sections: List[SectionInfo]
    imports: Dict[str, List[str]] = field(default_factory=dict)
    delay_imports: Dict[str, List[str]] = field(default_factory=dict)
    exports: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    authenticode_present: bool = False


def compute_pe_checksum(data: bytes, checksum_offset: int) -> int:
    """Compute exact 32-bit Windows MapFileAndCheckSum (imagehlp!CheckSumMappedFile)."""
    buf = bytearray(data)
    struct.pack_into("<I", buf, checksum_offset, 0)
    if len(buf) % 2 == 1:
        buf.append(0)
    acc = 0
    mv = memoryview(buf)
    for i in range(0, len(buf), 2):
        acc += mv[i] | (mv[i + 1] << 8)
        acc = (acc & 0xFFFF) + (acc >> 16)
    acc = (acc & 0xFFFF) + (acc >> 16)
    return (acc + len(data)) & 0xFFFFFFFF


def rva_to_offset(sections: Sequence[SectionInfo], rva: int) -> Optional[int]:
    if rva == 0:
        return None
    for sec in sections:
        span = max(sec.virtual_size, sec.raw_size)
        if sec.virtual_address <= rva < sec.virtual_address + span:
            delta = rva - sec.virtual_address
            if delta < sec.raw_size:
                return sec.raw_offset + delta
            return None
    return None


def read_cstr(data: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(data):
        return ""
    end = data.find(b"\x00", offset)
    if end == -1:
        end = len(data)
    return data[offset:end].decode("ascii", errors="replace")


def parse_pe(path: Path) -> ParsedPE:
    data = path.read_bytes()
    if len(data) < 0x80 or data[:2] != b"MZ":
        raise ValueError(f"Not a valid PE file (missing MZ header): {path}")

    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_off + 24 > len(data) or data[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"Not a valid PE file (missing PE\\0\\0 signature): {path}")

    (
        machine,
        num_sections,
        _timestamp,
        _sym_ptr,
        _num_syms,
        opt_hdr_size,
        characteristics,
    ) = struct.unpack_from("<HHIIIHH", data, pe_off + 4)

    opt_off = pe_off + 24
    if opt_off + opt_hdr_size > len(data) or opt_hdr_size < 96:
        raise ValueError(f"Truncated PE OptionalHeader: {path}")

    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == IMAGE_NT_OPTIONAL_HDR64_MAGIC:
        is_pe64 = True
        image_base = struct.unpack_from("<Q", data, opt_off + 24)[0]
        num_rva_sizes = struct.unpack_from("<I", data, opt_off + 108)[0]
        dd_off = opt_off + 112
    elif magic == IMAGE_NT_OPTIONAL_HDR32_MAGIC:
        is_pe64 = False
        image_base = struct.unpack_from("<I", data, opt_off + 28)[0]
        num_rva_sizes = struct.unpack_from("<I", data, opt_off + 92)[0]
        dd_off = opt_off + 96
    else:
        raise ValueError(f"Unsupported PE OptionalHeader magic 0x{magic:04X}: {path}")

    if machine == IMAGE_FILE_MACHINE_AMD64:
        arch = "x64"
    elif machine == IMAGE_FILE_MACHINE_I386:
        arch = "x86"
    else:
        arch = f"unknown(0x{machine:04X})"

    entry_point_rva = struct.unpack_from("<I", data, opt_off + 16)[0]
    csum_off = opt_off + 64
    header_checksum = struct.unpack_from("<I", data, csum_off)[0]
    subsystem = struct.unpack_from("<H", data, opt_off + 68)[0]
    dll_characteristics = struct.unpack_from("<H", data, opt_off + 70)[0]
    computed_checksum = compute_pe_checksum(data, csum_off)

    data_dirs: List[Tuple[int, int]] = []
    max_dirs = min(num_rva_sizes, 16)
    for i in range(max_dirs):
        off = dd_off + i * 8
        if off + 8 <= opt_off + opt_hdr_size:
            data_dirs.append(struct.unpack_from("<II", data, off))
        else:
            data_dirs.append((0, 0))
    while len(data_dirs) < 16:
        data_dirs.append((0, 0))

    sec_off = opt_off + opt_hdr_size
    sections: List[SectionInfo] = []
    for i in range(num_sections):
        so = sec_off + i * 40
        if so + 40 > len(data):
            raise ValueError(f"Truncated section header #{i}: {path}")
        raw_name = data[so : so + 8]
        name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="replace")
        vsize, vaddr, rsize, roff, _reloc, _lno, _nrel, _nlno, schars = (
            struct.unpack_from("<IIIIIIHHI", data, so + 8)
        )
        sections.append(
            SectionInfo(
                name=name,
                virtual_size=vsize,
                virtual_address=vaddr,
                raw_size=rsize,
                raw_offset=roff,
                characteristics=schars,
            )
        )

    pe = ParsedPE(
        path=path,
        raw=data,
        pe_offset=pe_off,
        opt_offset=opt_off,
        machine=machine,
        magic=magic,
        is_pe64=is_pe64,
        arch=arch,
        characteristics=characteristics,
        entry_point_rva=entry_point_rva,
        image_base=image_base,
        header_checksum=header_checksum,
        computed_checksum=computed_checksum,
        subsystem=subsystem,
        dll_characteristics=dll_characteristics,
        data_dirs=data_dirs,
        sections=sections,
        authenticode_present=(data_dirs[4][0] != 0 and data_dirs[4][1] > 0),
    )

    _parse_imports(pe)
    _parse_delay_imports(pe)
    _parse_exports(pe)
    return pe


def _parse_thunk_list(pe: ParsedPE, thunk_rva: int) -> List[str]:
    syms: List[str] = []
    off = rva_to_offset(pe.sections, thunk_rva)
    if off is None:
        return syms
    step = 8 if pe.is_pe64 else 4
    fmt = "<Q" if pe.is_pe64 else "<I"
    ord_flag = (1 << 63) if pe.is_pe64 else (1 << 31)
    while off + step <= len(pe.raw):
        val = struct.unpack_from(fmt, pe.raw, off)[0]
        if val == 0:
            break
        if val & ord_flag:
            syms.append(f"#{val & 0xFFFF}")
        else:
            name_off = rva_to_offset(pe.sections, int(val & 0x7FFFFFFF))
            if name_off is not None and name_off + 2 < len(pe.raw):
                syms.append(read_cstr(pe.raw, name_off + 2))
        off += step
    return syms


def _parse_imports(pe: ParsedPE) -> None:
    imp_rva, _imp_size = pe.data_dirs[1]
    if imp_rva == 0:
        return
    off = rva_to_offset(pe.sections, imp_rva)
    if off is None:
        return
    while off + 20 <= len(pe.raw):
        oft, _ts, _fwd, name_rva, ft = struct.unpack_from("<IIIII", pe.raw, off)
        if oft == 0 and name_rva == 0 and ft == 0:
            break
        name_off = rva_to_offset(pe.sections, name_rva)
        dll_name = read_cstr(pe.raw, name_off) if name_off is not None else "<unknown>"
        dll_key = dll_name.lower()
        thunk_rva = oft if oft != 0 else ft
        syms = _parse_thunk_list(pe, thunk_rva)
        pe.imports.setdefault(dll_key, []).extend(syms)
        off += 20


def _parse_delay_imports(pe: ParsedPE) -> None:
    dimp_rva, _dimp_size = pe.data_dirs[13]
    if dimp_rva == 0:
        return
    off = rva_to_offset(pe.sections, dimp_rva)
    if off is None:
        return
    while off + 32 <= len(pe.raw):
        attrs, name_rva, _hmod, _iat, int_rva, _biat, _uiat, _ts = (
            struct.unpack_from("<IIIIIIII", pe.raw, off)
        )
        if name_rva == 0 and int_rva == 0:
            break
        # attrs bit 0 == 1 means RVA-based (standard PE32+/modern PE32)
        if attrs & 1:
            name_off = rva_to_offset(pe.sections, name_rva)
            dll_name = read_cstr(pe.raw, name_off) if name_off is not None else "<unknown>"
            syms = _parse_thunk_list(pe, int_rva)
        else:
            rva_adj = name_rva - pe.image_base
            name_off = rva_to_offset(pe.sections, int(rva_adj)) if rva_adj > 0 else None
            dll_name = read_cstr(pe.raw, name_off) if name_off is not None else "<unknown>"
            syms = []
        pe.delay_imports.setdefault(dll_name.lower(), []).extend(syms)
        off += 32


def _parse_exports(pe: ParsedPE) -> None:
    exp_rva, _exp_size = pe.data_dirs[0]
    if exp_rva == 0:
        return
    off = rva_to_offset(pe.sections, exp_rva)
    if off is None or off + 40 > len(pe.raw):
        return
    (
        _chars,
        _ts,
        _maj,
        _min,
        _name_rva,
        ord_base,
        num_funcs,
        num_names,
        addr_funcs_rva,
        addr_names_rva,
        addr_ords_rva,
    ) = struct.unpack_from("<IIHHIIIIIII", pe.raw, off)

    funcs_off = rva_to_offset(pe.sections, addr_funcs_rva)
    names_off = rva_to_offset(pe.sections, addr_names_rva)
    ords_off = rva_to_offset(pe.sections, addr_ords_rva)
    if funcs_off is None or names_off is None or ords_off is None:
        return

    for i in range(num_names):
        if names_off + (i + 1) * 4 > len(pe.raw) or ords_off + (i + 1) * 2 > len(pe.raw):
            break
        sym_rva = struct.unpack_from("<I", pe.raw, names_off + i * 4)[0]
        ord_idx = struct.unpack_from("<H", pe.raw, ords_off + i * 2)[0]
        sym_off = rva_to_offset(pe.sections, sym_rva)
        if sym_off is None:
            continue
        sym_name = read_cstr(pe.raw, sym_off)
        func_rva = 0
        if ord_idx < num_funcs and funcs_off + (ord_idx + 1) * 4 <= len(pe.raw):
            func_rva = struct.unpack_from("<I", pe.raw, funcs_off + ord_idx * 4)[0]
        pe.exports[sym_name] = (ord_base + ord_idx, func_rva)


def find_objdump(arch: str) -> str:
    candidates = (
        ["x86_64-w64-mingw32-objdump", "llvm-objdump"]
        if arch == "x64"
        else ["i686-w64-mingw32-objdump", "llvm-objdump"]
    )
    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError(
        f"No suitable objdump found for {arch}; tried: {', '.join(candidates)}"
    )


def run_objdump(tool: str, args: Sequence[str]) -> str:
    proc = subprocess.run(
        [tool, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{tool} {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout


def parse_imm(tok: str) -> int:
    return int(tok, 16) if tok.lower().startswith("0x") else int(tok, 10)


def check_kmd_disassembly(
    pe: ParsedPE, objdump: str, max_stack: int
) -> Tuple[List[str], Dict[str, object]]:
    errors: List[str] = []
    exec_secs = [s.name for s in pe.sections if s.is_executable]
    if not exec_secs:
        errors.append("KMD has no executable sections")
        return errors, {}

    # Check symbol table (if not stripped) for forbidden runtime helpers
    sym_out = ""
    try:
        sym_out = run_objdump(objdump, ["-t", str(pe.path)])
    except RuntimeError:
        sym_out = ""

    found_forbidden_syms: Set[str] = set()
    for sym in KMD_FORBIDDEN_SYMBOLS:
        pat = re.compile(rf"(?:^|[^A-Za-z0-9_]){re.escape(sym)}(?:$|[^A-Za-z0-9_])")
        for line in sym_out.splitlines():
            if pat.search(line):
                found_forbidden_syms.add(sym)

    # Also inspect imported symbols
    for dll, syms in {**pe.imports, **pe.delay_imports}.items():
        for s in syms:
            if s in KMD_FORBIDDEN_SYMBOLS:
                found_forbidden_syms.add(f"{dll}!{s}")

    # Disassemble all executable sections
    disasm_args = ["-d"]
    for sec in exec_secs:
        disasm_args.extend(["-j", sec])
    disasm_args.append(str(pe.path))
    disasm = run_objdump(objdump, disasm_args)

    simd_hits: List[str] = []
    x87_hits: List[str] = []
    stack_violations: List[str] = []
    max_observed_stack = 0
    current_func = "<unknown>"

    for raw_line in disasm.splitlines():
        m_fn = OBJDUMP_FUNC_RE.match(raw_line)
        if m_fn:
            current_func = m_fn.group(2)
            for sym in KMD_FORBIDDEN_SYMBOLS:
                if current_func == sym or current_func.lstrip("_") == sym.lstrip("_"):
                    if sym in current_func:
                        found_forbidden_syms.add(sym)
            continue

        m_in = OBJDUMP_INSN_RE.match(raw_line)
        if not m_in:
            continue
        addr = m_in.group(1)
        insn_full = m_in.group(3).strip()
        if not insn_full:
            continue

        # Check call/ref targets in full instruction line (including <sym> annotations)
        for sym in KMD_FORBIDDEN_SYMBOLS:
            if f"<{sym}>" in insn_full or f"<{sym}+" in insn_full or f"<__imp_{sym}>" in insn_full:
                found_forbidden_syms.add(sym)

        # Strip trailing comment (# ...) before inspecting mnemonic & operands
        insn_code = insn_full.split("#", 1)[0].strip()
        # Strip <symbol> target annotations
        insn_code_no_sym = re.sub(r"<[^>]+>", "", insn_code).strip()
        parts = insn_code_no_sym.split(None, 1)
        if not parts:
            continue
        mnemonic = parts[0]
        # Skip prefixes like rep/lock/data16/rex
        if mnemonic.lower() in {"lock", "rep", "repe", "repz", "repne", "repnz", "data16", "rex", "rex.w", "cs", "ds", "es", "fs", "gs", "ss"} and len(parts) > 1:
            subparts = parts[1].split(None, 1)
            if subparts:
                mnemonic = subparts[0]

        # 1. SIMD / MMX register check
        if KMD_SIMD_REG_RE.search(insn_code_no_sym):
            if len(simd_hits) < 20:
                simd_hits.append(f"0x{addr} ({current_func}): {insn_code}")

        # 2. x87 FPU instruction check
        if KMD_X87_MNEMONIC_RE.match(mnemonic):
            if len(x87_hits) < 20:
                x87_hits.append(f"0x{addr} ({current_func}): {insn_code}")

        # 3. Stack allocation check (sub $IMM, %rsp)
        for regex in (SUB_RSP_RE, ADD_NEG_RSP_RE, LEA_NEG_RSP_RE):
            m_stk = regex.match(insn_code_no_sym)
            if m_stk:
                amt = parse_imm(m_stk.group(1))
                if amt > max_observed_stack:
                    max_observed_stack = amt
                if amt > max_stack:
                    stack_violations.append(
                        f"0x{addr} ({current_func}): {insn_code} ({amt} B > max {max_stack} B)"
                    )

    if found_forbidden_syms:
        errors.append(
            "Forbidden KMD runtime symbols present: "
            + ", ".join(sorted(found_forbidden_syms))
        )
    if simd_hits:
        errors.append(
            f"Forbidden SIMD/MMX register usage in KMD executable code ({len(simd_hits)}+ hits): "
            + "; ".join(simd_hits[:5])
        )
    if x87_hits:
        errors.append(
            f"Forbidden x87 FPU instruction(s) in KMD executable code ({len(x87_hits)}+ hits): "
            + "; ".join(x87_hits[:5])
        )
    if stack_violations:
        errors.append(
            f"KMD stack allocation exceeds --max-stack={max_stack}: "
            + "; ".join(stack_violations[:5])
        )

    stats = {
        "executable_sections": exec_secs,
        "forbidden_symbols": sorted(found_forbidden_syms),
        "simd_hits": simd_hits,
        "x87_hits": x87_hits,
        "max_observed_stack_bytes": max_observed_stack,
        "stack_violations": stack_violations,
    }
    return errors, stats


def check_x86_stdcall_exports(
    pe: ParsedPE, objdump: str, stdcall_exports: Sequence[str]
) -> Tuple[List[str], Dict[str, object]]:
    errors: List[str] = []
    details: Dict[str, object] = {}
    if not stdcall_exports:
        return errors, details

    # Disassemble all executable sections once and index instructions by VA
    exec_secs = [s.name for s in pe.sections if s.is_executable]
    disasm_args = ["-d"]
    for sec in exec_secs:
        disasm_args.extend(["-j", sec])
    disasm_args.append(str(pe.path))
    disasm = run_objdump(objdump, disasm_args)

    # Collect sorted instruction list: (va, hex_bytes, insn_code, raw_insn)
    insns: List[Tuple[int, str, str, str]] = []
    func_starts: Set[int] = set()
    for _name, (_ord, rva) in pe.exports.items():
        if rva:
            func_starts.add(pe.image_base + rva)

    for raw_line in disasm.splitlines():
        m_fn = OBJDUMP_FUNC_RE.match(raw_line)
        if m_fn:
            func_starts.add(int(m_fn.group(1), 16))
            continue
        m_in = OBJDUMP_INSN_RE.match(raw_line)
        if not m_in:
            continue
        va = int(m_in.group(1), 16)
        hex_bytes = m_in.group(2).strip().lower()
        insn_full = m_in.group(3).strip()
        insn_code = re.sub(r"<[^>]+>", "", insn_full.split("#", 1)[0]).strip()
        insns.append((va, hex_bytes, insn_code, insn_full))

    va_to_idx = {va: idx for idx, (va, _, _, _) in enumerate(insns)}
    sorted_starts = sorted(func_starts)

    for sym in stdcall_exports:
        if sym not in pe.exports:
            # Already reported by export presence check
            continue
        _ord, rva = pe.exports[sym]
        start_va = pe.image_base + rva
        idx = va_to_idx.get(start_va)
        if idx is None:
            errors.append(
                f"WoW64 x86 stdcall export '{sym}' at VA 0x{start_va:08X} not found in disassembly"
            )
            details[sym] = {"va": f"0x{start_va:08X}", "status": "missing_disasm"}
            continue

        # Upper bound: next known function/export start VA (or +4096 insns max)
        stop_va: Optional[int] = None
        for s_va in sorted_starts:
            if s_va > start_va:
                stop_va = s_va
                break

        ret_imms: List[Tuple[str, int]] = []
        bare_rets: List[str] = []
        max_branch_target = start_va
        scanned = 0

        for j in range(idx, min(len(insns), idx + 4096)):
            va, hex_bytes, insn_code, insn_full = insns[j]
            if stop_va is not None and va >= stop_va:
                break
            scanned += 1

            # Track forward local branch targets inside this function
            for m_tgt in X86_BRANCH_TARGET_RE.finditer(insn_full):
                tgt_va = int(m_tgt.group(1), 16)
                if start_va < tgt_va < (stop_va if stop_va is not None else start_va + 0x10000):
                    if tgt_va > max_branch_target:
                        max_branch_target = tgt_va

            m_ri = X86_RET_IMM_RE.match(insn_code)
            if m_ri:
                imm = parse_imm(m_ri.group(1))
                ret_imms.append((f"0x{va:08X}", imm))
                if imm == 0:
                    bare_rets.append(f"0x{va:08X} ({insn_code})")
                if va >= max_branch_target:
                    # Peek ahead: if next insn is int3/nop padding, stop
                    if j + 1 < len(insns):
                        next_code = insns[j + 1][2].lower()
                        if next_code.startswith(("int3", "nop", "xchg   %ax,%ax", "lea    0x0(%esi")):
                            break
                continue

            if X86_RET_BARE_RE.match(insn_code) or hex_bytes == "c3":
                bare_rets.append(f"0x{va:08X} ({insn_code})")
                if va >= max_branch_target:
                    if j + 1 < len(insns):
                        next_code = insns[j + 1][2].lower()
                        if next_code.startswith(("int3", "nop")):
                            break
                continue

        sym_info = {
            "va": f"0x{start_va:08X}",
            "scanned_insns": scanned,
            "ret_imm": [{"va": v, "bytes": b} for v, b in ret_imms],
            "bare_ret": bare_rets,
        }
        details[sym] = sym_info

        if bare_rets:
            errors.append(
                f"WoW64 x86 stdcall export '{sym}' has bare ret (cdecl!) instead of 'ret $N' (N>0): "
                + ", ".join(bare_rets)
            )
        elif not any(b > 0 for _, b in ret_imms):
            errors.append(
                f"WoW64 x86 stdcall export '{sym}' at 0x{start_va:08X} has no 'ret $N' (N>0) callee stack cleanup"
            )

    return errors, details


def check_exports(
    pe: ParsedPE, required_exports: Sequence[str]
) -> Tuple[List[str], Dict[str, object]]:
    errors: List[str] = []
    missing: List[str] = []
    decorated_matches: Dict[str, List[str]] = {}
    export_names = set(pe.exports.keys())

    for sym in required_exports:
        if sym in export_names:
            continue
        missing.append(sym)
        # Detect common MinGW __stdcall decoration mistakes (e.g. sym@4, _sym@4)
        cands = [
            e
            for e in sorted(export_names)
            if e.startswith(f"{sym}@") or e.startswith(f"_{sym}@") or e == f"_{sym}"
        ]
        if cands:
            decorated_matches[sym] = cands

    if missing:
        msg = "Missing required undecorated exports: " + ", ".join(missing)
        if decorated_matches:
            hints = [f"{k} -> {v}" for k, v in decorated_matches.items()]
            msg += " (found decorated variants: " + "; ".join(hints) + "; use .def / -Wl,--kill-at)"
        errors.append(msg)

    return errors, {
        "total_exports": len(export_names),
        "required": list(required_exports),
        "missing": missing,
        "decorated_variants": decorated_matches,
    }


def check_imports(
    pe: ParsedPE, allowed_dlls: Set[str], kind: str
) -> Tuple[List[str], Dict[str, object]]:
    errors: List[str] = []
    all_dlls = sorted(set(pe.imports.keys()) | set(pe.delay_imports.keys()))
    disallowed = [d for d in all_dlls if d not in allowed_dlls]
    if disallowed:
        errors.append(
            f"Disallowed DLL imports for {kind}: {', '.join(disallowed)} "
            f"(allowed strictly: {', '.join(sorted(allowed_dlls))})"
        )
    if pe.delay_imports:
        errors.append(
            f"Delay-load imports are forbidden for {kind}: {', '.join(sorted(pe.delay_imports.keys()))}"
        )
    return errors, {
        "imported_dlls": sorted(pe.imports.keys()),
        "delay_imported_dlls": sorted(pe.delay_imports.keys()),
        "allowed_dlls": sorted(allowed_dlls),
        "disallowed_dlls": disallowed,
    }


def split_csv_args(values: Optional[List[str]]) -> List[str]:
    out: List[str] = []
    if not values:
        return out
    for item in values:
        for tok in item.split(","):
            tok = tok.strip()
            if tok and tok not in out:
                out.append(tok)
    return out


def verify_pe(
    pe_path: Path,
    kind: str,
    expected_arch: Optional[str],
    require_exports: Sequence[str],
    require_stdcall_exports: Sequence[str],
    max_stack: int,
    require_authenticode: bool,
    objdump_override: Optional[str] = None,
) -> Dict[str, object]:
    pe = parse_pe(pe_path)
    errors: List[str] = []
    checks: Dict[str, object] = {}

    if kind == "kmd":
        target_arch = expected_arch or "x64"
        if target_arch != "x64":
            errors.append(f"KMD must target x64, got --arch {target_arch}")
    else:
        target_arch = expected_arch or pe.arch

    # 1. Architecture & PE magic
    if target_arch == "x64":
        if pe.machine != IMAGE_FILE_MACHINE_AMD64 or not pe.is_pe64:
            errors.append(
                f"Expected PE32+ x64 (Machine=0x8664, Magic=0x020B), "
                f"got Machine=0x{pe.machine:04X}, Magic=0x{pe.magic:04X}"
            )
    elif target_arch == "x86":
        if pe.machine != IMAGE_FILE_MACHINE_I386 or pe.is_pe64:
            errors.append(
                f"Expected PE32 x86 (Machine=0x014C, Magic=0x010B), "
                f"got Machine=0x{pe.machine:04X}, Magic=0x{pe.magic:04X}"
            )
    else:
        errors.append(f"Unsupported architecture: {target_arch}")

    # 2. W^X section hygiene (strictly zero RWX sections for HVCI / CIG)
    rwx_sections = [s.name for s in pe.sections if s.is_rwx]
    if rwx_sections:
        errors.append(
            f"RWX sections forbidden (HVCI W^X violation): {', '.join(rwx_sections)}"
        )
    checks["sections"] = [
        {
            "name": s.name,
            "virtual_address": f"0x{s.virtual_address:08X}",
            "virtual_size": s.virtual_size,
            "characteristics": f"0x{s.characteristics:08X}",
            "rwx": s.is_rwx,
        }
        for s in pe.sections
    ]

    # 3. Optional Authenticode check
    if require_authenticode and not pe.authenticode_present:
        errors.append("Authenticode Security Directory is empty (unsigned binary)")

    objdump = objdump_override or find_objdump(
        pe.arch if pe.arch in ("x64", "x86") else target_arch
    )

    # 4. Kind-specific checks
    if kind == "kmd":
        if pe.characteristics & IMAGE_FILE_DLL:
            errors.append(
                f"KMD Characteristics has IMAGE_FILE_DLL (0x2000) set: 0x{pe.characteristics:04X}"
            )
        if pe.subsystem != IMAGE_SUBSYSTEM_NATIVE:
            errors.append(
                f"KMD Subsystem must be IMAGE_SUBSYSTEM_NATIVE (1), got {pe.subsystem}"
            )
        missing_dll_chars = KMD_REQUIRED_DLL_CHARS & ~pe.dll_characteristics
        if missing_dll_chars:
            flag_names = []
            for bit, name in (
                (IMAGE_DLLCHARACTERISTICS_WDM_DRIVER, "WDM_DRIVER(0x2000)"),
                (IMAGE_DLLCHARACTERISTICS_NX_COMPAT, "NX_COMPAT(0x0100)"),
                (IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE, "DYNAMIC_BASE(0x0040)"),
                (IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA, "HIGH_ENTROPY_VA(0x0020)"),
            ):
                if missing_dll_chars & bit:
                    flag_names.append(name)
            errors.append(
                f"KMD DllCharacteristics (0x{pe.dll_characteristics:04X}) missing required flags: "
                + ", ".join(flag_names)
            )
        if pe.header_checksum == 0 or pe.header_checksum != pe.computed_checksum:
            errors.append(
                f"KMD PE CheckSum mismatch: header=0x{pe.header_checksum:08X}, "
                f"expected=0x{pe.computed_checksum:08X}"
            )

        imp_errs, imp_info = check_imports(pe, KMD_ALLOWED_IMPORTS, kind)
        errors.extend(imp_errs)
        checks["imports"] = imp_info

        dis_errs, dis_info = check_kmd_disassembly(pe, objdump, max_stack)
        errors.extend(dis_errs)
        checks["disassembly"] = dis_info

        if require_exports:
            exp_errs, exp_info = check_exports(pe, require_exports)
            errors.extend(exp_errs)
            checks["exports"] = exp_info

    elif kind in ("umd-d3d", "umd-ogl"):
        if not (pe.characteristics & IMAGE_FILE_DLL):
            errors.append(
                f"UMD DLL must have IMAGE_FILE_DLL (0x2000) set in Characteristics: 0x{pe.characteristics:04X}"
            )
        if pe.header_checksum != 0 and pe.header_checksum != pe.computed_checksum:
            errors.append(
                f"UMD PE CheckSum non-zero and invalid: header=0x{pe.header_checksum:08X}, "
                f"expected=0x{pe.computed_checksum:08X}"
            )

        allowed = UMD_D3D_ALLOWED_IMPORTS if kind == "umd-d3d" else UMD_OGL_ALLOWED_IMPORTS
        imp_errs, imp_info = check_imports(pe, allowed, kind)
        errors.extend(imp_errs)
        checks["imports"] = imp_info

        all_req_exports = list(require_exports)
        for s in require_stdcall_exports:
            if s not in all_req_exports:
                all_req_exports.append(s)

        exp_errs, exp_info = check_exports(pe, all_req_exports)
        errors.extend(exp_errs)
        checks["exports"] = exp_info

        if target_arch == "x86" and require_stdcall_exports:
            sc_errs, sc_info = check_x86_stdcall_exports(
                pe, objdump, require_stdcall_exports
            )
            errors.extend(sc_errs)
            checks["x86_stdcall"] = sc_info
    else:
        errors.append(f"Unknown --kind: {kind}")

    return {
        "ok": len(errors) == 0,
        "path": str(pe.path),
        "kind": kind,
        "arch": pe.arch,
        "expected_arch": target_arch,
        "objdump": objdump,
        "pe_header": {
            "machine": f"0x{pe.machine:04X}",
            "magic": f"0x{pe.magic:04X}",
            "characteristics": f"0x{pe.characteristics:04X}",
            "subsystem": pe.subsystem,
            "dll_characteristics": f"0x{pe.dll_characteristics:04X}",
            "header_checksum": f"0x{pe.header_checksum:08X}",
            "computed_checksum": f"0x{pe.computed_checksum:08X}",
            "authenticode_present": pe.authenticode_present,
        },
        "checks": checks,
        "errors": errors,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Helios M0 Layer B Static PE32+/PE32 Security & Cross-ABI Verification Gate"
    )
    parser.add_argument("pe_path", type=Path, help="Path to Windows .sys or .dll PE image")
    parser.add_argument(
        "--kind",
        required=True,
        choices=("kmd", "umd-d3d", "umd-ogl"),
        help="Binary classification and security profile",
    )
    parser.add_argument(
        "--arch",
        choices=("x64", "x86"),
        default=None,
        help="Expected PE architecture (defaults to x64 for kmd, PE header arch for umd-*)",
    )
    parser.add_argument(
        "--require-exports",
        action="append",
        default=[],
        help="Comma-separated list of required undecorated export names",
    )
    parser.add_argument(
        "--require-stdcall-exports",
        action="append",
        default=[],
        help="Comma-separated list of required exports verified as __stdcall (ret $N, N>0) on x86",
    )
    parser.add_argument(
        "--max-stack",
        type=int,
        default=2048,
        help="Maximum allowed single-instruction stack allocation in KMD .text (bytes, default: 2048)",
    )
    parser.add_argument(
        "--require-authenticode",
        action="store_true",
        help="Require non-empty Authenticode Security Directory",
    )
    parser.add_argument(
        "--objdump",
        default=None,
        help="Explicit objdump binary override (default: auto-select mingw/llvm-objdump)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout",
    )

    args = parser.parse_args(argv)
    if not args.pe_path.is_file():
        msg = f"ERROR: PE file not found: {args.pe_path}"
        if args.json:
            print(json.dumps({"ok": False, "path": str(args.pe_path), "errors": [msg]}, indent=2))
        else:
            print(msg, file=sys.stderr)
        return 2

    req_exports = split_csv_args(args.require_exports)
    req_stdcall = split_csv_args(args.require_stdcall_exports)

    try:
        report = verify_pe(
            pe_path=args.pe_path,
            kind=args.kind,
            expected_arch=args.arch,
            require_exports=req_exports,
            require_stdcall_exports=req_stdcall,
            max_stack=args.max_stack,
            require_authenticode=args.require_authenticode,
            objdump_override=args.objdump,
        )
    except Exception as exc:
        if args.json:
            print(
                json.dumps(
                    {"ok": False, "path": str(args.pe_path), "errors": [str(exc)]},
                    indent=2,
                )
            )
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        hdr = report["pe_header"]
        print(
            f"[verify-windows-pe] {status}: {report['path']} "
            f"(kind={report['kind']}, arch={report['arch']}, "
            f"Machine={hdr['machine']}, Chars={hdr['characteristics']}, "
            f"DllChars={hdr['dll_characteristics']}, CheckSum={hdr['header_checksum']})"
        )
        imp = report["checks"].get("imports", {})
        if isinstance(imp, dict):
            dlls = imp.get("imported_dlls", [])
            print(f"  imports: {', '.join(dlls) if dlls else '(none)'}")
        dis = report["checks"].get("disassembly", {})
        if isinstance(dis, dict) and "max_observed_stack_bytes" in dis:
            print(
                f"  kmd-disasm: max_stack={dis['max_observed_stack_bytes']}B, "
                f"simd_hits={len(dis['simd_hits'])}, x87_hits={len(dis['x87_hits'])}"
            )
        if report["errors"]:
            for err in report["errors"]:
                print(f"  FAIL: {err}", file=sys.stderr)

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
