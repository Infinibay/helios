#!/usr/bin/env python3
"""Layer B1 Cross-ABI C Reference Extractor & Demantoid Parity Differ.

Compiles wddm_ddi_ref.h via BOTH x86_64-w64-mingw32-gcc and i686-w64-mingw32-gcc
to assembly (-S -O2), parses emitted .quad / .long / .space / .zero tables into
deterministic JSON, verifies Helios cross-ABI fixed-width invariants, and diffs
against Demantoid ABI JSON dumps (--diff-dm-json) with 0-byte tolerance.

Zero external pip dependencies (Python 3 stdlib + MinGW-w64 GCC).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Ordered struct -> field list probed in wddm_ddi_ref.h
STRUCT_SPECS: Dict[str, List[str]] = {
    "HeliosUmdPrivateDriverData": [
        "magic",
        "version",
        "global_surf_id",
        "width",
        "height",
        "depth_or_layers",
        "mip_levels",
        "dxgi_format",
        "vk_format",
        "pitch",
        "sample_count",
        "flags",
        "usage_flags",
        "allocation_size",
    ],
    "HeliosDmaPrivateData": [
        "magic",
        "version",
        "opcode",
        "flags",
        "host_sem_id",
        "target_val",
        "global_surf_id",
        "sync_slot",
        "context_id",
    ],
    "HeliosKmdEscapeHeader": [
        "magic",
        "version",
        "opcode",
        "payload_size",
        "status",
        "flags",
    ],
    "HeliosKmdEscapeMapShm": [
        "header",
        "offset_bytes",
        "length_bytes",
        "mapped_user_va",
        "total_shm_size",
        "map_flags",
        "reserved",
    ],
    "DXGK_CPUHOSTAPERTURE": [
        "PhysicalAddress",
        "SizeInPages",
    ],
    "DXGK_SEGMENTDESCRIPTOR4": [
        "Flags",
        "BaseAddress",
        "Size",
        "CommitLimit",
        "SystemMemoryEndAddress",
        "CpuTranslatedAddress",
        "CpuHostAperture",
        "NumInvalidMemoryRanges",
        "VprRangeStartOffset",
        "VprRangeSize",
        "VprAlignment",
        "NumVprSupported",
        "VprReserveSize",
        "NumUEFIFrameBufferRanges",
    ],
    "DXGK_GPUMMUCAPS": [
        "Value",
        "PageTableUpdateMode",
        "VirtualAddressBitCount",
        "LeafPageTableSizeFor64KPagesInBytes",
        "PageTableLevelCount",
        "LegacyBehaviors",
    ],
    "DXGKARG_SUBMITCOMMANDVIRTUAL": [
        "hContext",
        "DmaBufferVirtualAddress",
        "DmaBufferSize",
        "pDmaBufferPrivateData",
        "DmaBufferPrivateDataSize",
        "DmaBufferUmdPrivateDataSize",
        "SubmissionFenceId",
        "VidPnSourceId",
        "FlipInterval",
        "Flags",
        "EngineOrdinal",
        "NodeOrdinal",
    ],
    "DXGKARG_SIGNALMONITOREDFENCE": [
        "KernelSubmissionType",
        "pDmaBuffer",
        "DmaBufferGpuVirtualAddress",
        "DmaSize",
        "pDmaBufferPrivateData",
        "DmaBufferPrivateDataSize",
        "MultipassOffset",
        "MonitoredFenceGpuVa",
        "MonitoredFenceValue",
        "MonitoredFenceCpuVa",
        "hHwQueue",
    ],
    "D3D10DDIARG_OPENADAPTER": [
        "hRTAdapter",
        "hAdapter",
        "Interface",
        "Version",
        "pAdapterCallbacks",
        "pAdapterFuncs",
        "pAdapterFuncs_2",
    ],
    "DXGI_DDI_BASE_ARGS": [
        "pDXGIBaseCallbacks",
        "pDXGIDDIBaseFunctions",
        "pDXGIDDIBaseFunctions6",
        "pDXGIDDIBaseFunctions6_1",
    ],
    "D3D10DDIARG_CREATEDEVICE": [
        "hRTDevice",
        "Interface",
        "Version",
        "pKTCallbacks",
        "pDeviceFuncs",
        "p11_1DeviceFuncs",
        "hDrvDevice",
        "DXGIBaseDDI",
        "hRTCoreLayer",
        "pUMCallbacks",
        "Flags",
        "ppfnRetrieveSubObject",
    ],
    "D3D11DDIARG_CREATERESOURCE": [
        "pMipInfoList",
        "pInitialDataUP",
        "ResourceDimension",
        "Usage",
        "BindFlags",
        "MapFlags",
        "MiscFlags",
        "Format",
        "SampleDesc",
        "MipLevels",
        "ArraySize",
        "pPrimaryDesc",
        "ByteStride",
        "DecoderBufferType",
        "TextureLayout",
    ],
    "DXGI_DDI_ARG_PRESENT1": [
        "hDevice",
        "phSurfacesToPresent",
        "SurfacesToPresent",
        "hDstResource",
        "DstSubResourceIndex",
        "pDXGIContext",
        "Flags",
        "FlipInterval",
        "Reserved",
        "pDirtyRects",
        "DirtyRects",
        "BackBufferMultiplicity",
    ],
    "D3D12DDIARG_OPENADAPTER": [
        "hRTAdapter",
        "hAdapter",
        "pAdapterCallbacks",
        "pAdapterFuncs",
    ],
    "GLCLTPROCTABLE": [
        "cEntries",
        "glDispatchTable",
    ],
}

LABEL_RE = re.compile(r"^([A-Za-z0-9_$.]+):\s*$")
VALUE_DIRECTIVE_RE = re.compile(
    r"^\s*\.(quad|long|int|word|byte|space|zero)\s+(.+?)\s*$"
)


def generate_probe_c(header_path: Path) -> Tuple[str, List[str]]:
    lines = [
        f'#include "{header_path.resolve()}"',
        "",
        "/* Emitted ABI measurement constants parsed from GCC -S -O2 assembly. */",
        "__attribute__((used)) const size_t abi_meta__pointer_size = sizeof(void *);",
        "__attribute__((used)) const size_t abi_meta__u64_align = _Alignof(uint64_t);",
        "",
    ]
    expected_syms = ["abi_meta__pointer_size", "abi_meta__u64_align"]

    for struct_name, fields in STRUCT_SPECS.items():
        sz_sym = f"abi_sizeof__{struct_name}"
        al_sym = f"abi_alignof__{struct_name}"
        lines.append(
            f"__attribute__((used)) const size_t {sz_sym} = sizeof({struct_name});"
        )
        lines.append(
            f"__attribute__((used)) const size_t {al_sym} = _Alignof({struct_name});"
        )
        expected_syms.extend([sz_sym, al_sym])
        for fld in fields:
            off_sym = f"abi_offsetof__{struct_name}__{fld}"
            lines.append(
                f"__attribute__((used)) const size_t {off_sym} = offsetof({struct_name}, {fld});"
            )
            expected_syms.append(off_sym)
        lines.append("")

    return "\n".join(lines), expected_syms


def parse_assembly_constants(asm_text: str, arch: str) -> Dict[str, int]:
    """Parse .quad / .long / .space / .zero constants emitted under abi_* labels."""
    values: Dict[str, int] = {}
    current_label: Optional[str] = None

    for raw_line in asm_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue

        m_lbl = LABEL_RE.match(line)
        if m_lbl:
            lbl = m_lbl.group(1)
            # i686-w64-mingw32 prepends '_' to C identifiers in assembly
            norm = lbl[1:] if (arch == "x86" and lbl.startswith("_abi_")) else lbl
            if norm.startswith("abi_"):
                current_label = norm
            else:
                current_label = None
            continue

        if current_label is None:
            continue

        m_dir = VALUE_DIRECTIVE_RE.match(line)
        if m_dir:
            directive = m_dir.group(1)
            arg = m_dir.group(2).split(",", 1)[0].strip()
            if directive in ("space", "zero"):
                values[current_label] = 0
            else:
                val = int(arg, 0)
                values[current_label] = val
            current_label = None
        elif line.startswith((".section", ".globl", ".global", ".def", ".text", ".data")):
            current_label = None

    return values


def extract_target(header_path: Path, arch: str, compiler: str) -> Dict[str, object]:
    cc_path = shutil.which(compiler)
    if not cc_path:
        raise RuntimeError(f"Compiler not found on PATH: {compiler}")

    probe_src, expected_syms = generate_probe_c(header_path)

    with tempfile.TemporaryDirectory(prefix=f"helios_abi_{arch}_") as tmpdir:
        c_file = Path(tmpdir) / "abi_probe.c"
        s_file = Path(tmpdir) / "abi_probe.s"
        c_file.write_text(probe_src, encoding="utf-8")

        cmd = [
            cc_path,
            "-std=c11",
            "-S",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fno-zero-initialized-in-bss",
            "-o",
            str(s_file),
            str(c_file),
        ]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile ABI probe with {compiler}:\n{proc.stderr}"
            )
        asm_text = s_file.read_text(encoding="utf-8")

    raw_vals = parse_assembly_constants(asm_text, arch)
    missing = [s for s in expected_syms if s not in raw_vals]
    if missing:
        raise RuntimeError(
            f"Failed to parse {len(missing)} ABI symbols from {compiler} assembly: "
            + ", ".join(missing[:10])
        )

    structs_out: Dict[str, Dict[str, object]] = {}
    for struct_name, fields in STRUCT_SPECS.items():
        field_offsets: Dict[str, int] = {}
        for fld in fields:
            field_offsets[fld] = raw_vals[f"abi_offsetof__{struct_name}__{fld}"]
        structs_out[struct_name] = {
            "size": raw_vals[f"abi_sizeof__{struct_name}"],
            "align": raw_vals[f"abi_alignof__{struct_name}"],
            "fields": field_offsets,
        }

    return {
        "compiler": compiler,
        "pointer_size": raw_vals["abi_meta__pointer_size"],
        "u64_align": raw_vals["abi_meta__u64_align"],
        "structs": structs_out,
    }


def check_invariants(abi_doc: Dict[str, object]) -> List[str]:
    errors: List[str] = []
    targets = abi_doc.get("targets", {})
    if not isinstance(targets, dict):
        return ["Missing targets map in ABI document"]

    for arch, expected_ptr in (("x64", 8), ("x86", 4)):
        if arch not in targets:
            continue
        t = targets[arch]
        if t["pointer_size"] != expected_ptr:
            errors.append(f"{arch}: pointer_size={t['pointer_size']} != {expected_ptr}")
        if t["u64_align"] != 8:
            errors.append(
                f"{arch}: Windows ABI requires alignof(uint64_t)==8, got {t['u64_align']}"
            )

    if "x64" in targets and "x86" in targets:
        s64 = targets["x64"]["structs"]
        s32 = targets["x86"]["structs"]

        # 1. Fixed-width Helios cross-ABI structs MUST be bit-exact across x86 and x64
        for name, expected_size in (
            ("HeliosUmdPrivateDriverData", 64),
            ("HeliosDmaPrivateData", 48),
            ("HeliosKmdEscapeHeader", 24),
            ("HeliosKmdEscapeMapShm", 64),
        ):
            if s64[name]["size"] != expected_size:
                errors.append(
                    f"x64 {name}.size={s64[name]['size']} != {expected_size}"
                )
            if s32[name]["size"] != expected_size:
                errors.append(
                    f"x86 {name}.size={s32[name]['size']} != {expected_size}"
                )
            if s64[name] != s32[name]:
                errors.append(
                    f"{name} layout differs between x64 ({s64[name]}) and x86 ({s32[name]})!"
                )

        # 2. GLCLTPROCTABLE explicit padding verification
        gl64_off = s64["GLCLTPROCTABLE"]["fields"]["glDispatchTable"]
        gl32_off = s32["GLCLTPROCTABLE"]["fields"]["glDispatchTable"]
        if gl64_off != 8:
            errors.append(
                f"x64 GLCLTPROCTABLE.glDispatchTable offset={gl64_off}, expected 8 (4 B pad)"
            )
        if gl32_off != 4:
            errors.append(
                f"x86 GLCLTPROCTABLE.glDispatchTable offset={gl32_off}, expected 4 (0 B pad)"
            )
        if s64["GLCLTPROCTABLE"]["size"] != 2696:
            errors.append(
                f"x64 GLCLTPROCTABLE.size={s64['GLCLTPROCTABLE']['size']}, expected 2696"
            )
        if s32["GLCLTPROCTABLE"]["size"] != 1348:
            errors.append(
                f"x86 GLCLTPROCTABLE.size={s32['GLCLTPROCTABLE']['size']}, expected 1348"
            )

    return errors


def _diff_target_structs(
    arch: str,
    c_structs: Dict[str, Dict[str, object]],
    dm_structs: Dict[str, Dict[str, object]],
    allow_extra_dm_structs: bool,
) -> List[str]:
    mismatches: List[str] = []
    for sname, dm_layout in sorted(dm_structs.items()):
        if sname not in c_structs:
            if not allow_extra_dm_structs:
                mismatches.append(f"[{arch}] {sname}: present in Demantoid JSON but absent from C oracle")
            continue
        c_layout = c_structs[sname]
        for attr in ("size", "align"):
            if attr in dm_layout and dm_layout[attr] != c_layout[attr]:
                mismatches.append(
                    f"[{arch}] {sname}.{attr}: Demantoid={dm_layout[attr]} != C_oracle={c_layout[attr]}"
                )
        dm_fields = dm_layout.get("fields", {})
        c_fields = c_layout.get("fields", {})
        if isinstance(dm_fields, dict) and isinstance(c_fields, dict):
            for fname, dm_off in sorted(dm_fields.items()):
                if fname not in c_fields:
                    mismatches.append(
                        f"[{arch}] {sname}.{fname}: field present in Demantoid JSON but absent from C oracle"
                    )
                elif dm_off != c_fields[fname]:
                    mismatches.append(
                        f"[{arch}] {sname}.{fname} offset: Demantoid={dm_off} != C_oracle={c_fields[fname]}"
                    )
    return mismatches


def diff_against_dm_json(
    c_abi: Dict[str, object],
    dm_json_path: Path,
    diff_arch: Optional[str],
    allow_extra_dm_structs: bool,
) -> List[str]:
    dm_doc = json.loads(dm_json_path.read_text(encoding="utf-8"))
    c_targets = c_abi["targets"]
    mismatches: List[str] = []

    if isinstance(dm_doc, dict) and "targets" in dm_doc:
        dm_targets = dm_doc["targets"]
        if not isinstance(dm_targets, dict) or not dm_targets:
            return ["Demantoid ABI JSON has empty or invalid 'targets' map"]
        for arch, dm_t in sorted(dm_targets.items()):
            if diff_arch and arch != diff_arch:
                continue
            if arch not in c_targets:
                mismatches.append(f"[{arch}] target missing from C ABI extraction")
                continue
            mismatches.extend(
                _diff_target_structs(
                    arch,
                    c_targets[arch]["structs"],
                    dm_t.get("structs", {}),
                    allow_extra_dm_structs,
                )
            )
    elif isinstance(dm_doc, dict) and "structs" in dm_doc:
        arch = diff_arch or dm_doc.get("arch")
        if arch not in ("x64", "x86"):
            return [
                "Single-target Demantoid ABI JSON requires 'arch': 'x64'|'x86' or --diff-arch"
            ]
        if arch not in c_targets:
            return [f"[{arch}] target missing from C ABI extraction"]
        mismatches.extend(
            _diff_target_structs(
                arch,
                c_targets[arch]["structs"],
                dm_doc["structs"],
                allow_extra_dm_structs,
            )
        )
    else:
        return ["Unrecognized Demantoid ABI JSON schema (expected 'targets' or 'structs')"]

    return mismatches


def main(argv: Optional[Sequence[str]] = None) -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Extract exact Windows x64/x86 C ABI layouts from wddm_ddi_ref.h via MinGW assembly"
    )
    parser.add_argument(
        "--header",
        type=Path,
        default=script_dir / "wddm_ddi_ref.h",
        help="Path to WDDM/DDI C reference header (default: wddm_ddi_ref.h)",
    )
    parser.add_argument(
        "--arch",
        choices=("both", "x64", "x86"),
        default="both",
        help="Which MinGW target(s) to extract (default: both)",
    )
    parser.add_argument(
        "--cc-x64",
        default=os.environ.get("MINGW64_CC", "x86_64-w64-mingw32-gcc"),
        help="MinGW x64 GCC executable",
    )
    parser.add_argument(
        "--cc-x86",
        default=os.environ.get("MINGW32_CC", "i686-w64-mingw32-gcc"),
        help="MinGW x86 GCC executable",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write deterministic JSON output to this file",
    )
    parser.add_argument(
        "--check-invariants",
        action="store_true",
        help="Verify built-in cross-ABI fixed-width & GLCLTPROCTABLE padding invariants",
    )
    parser.add_argument(
        "--diff-dm-json",
        type=Path,
        default=None,
        help="Compare Demantoid ABI JSON dump against C reference oracle (0-byte tolerance)",
    )
    parser.add_argument(
        "--diff-arch",
        choices=("x64", "x86"),
        default=None,
        help="Restrict or specify target arch when using --diff-dm-json",
    )
    parser.add_argument(
        "--allow-extra-dm-structs",
        action="store_true",
        help="Ignore structs present in Demantoid JSON that are not in wddm_ddi_ref.h",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress JSON dump to stdout when running --check-invariants or --diff-dm-json",
    )

    args = parser.parse_args(argv)
    if not args.header.is_file():
        print(f"ERROR: header not found: {args.header}", file=sys.stderr)
        return 2

    targets_to_run = ["x64", "x86"] if args.arch == "both" else [args.arch]
    targets_data: Dict[str, object] = {}

    try:
        for arch in targets_to_run:
            cc = args.cc_x64 if arch == "x64" else args.cc_x86
            targets_data[arch] = extract_target(args.header, arch, cc)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    abi_doc: Dict[str, object] = {
        "schema_version": 1,
        "header": args.header.name,
        "targets": targets_data,
    }
    json_text = json.dumps(abi_doc, indent=2, sort_keys=True) + "\n"

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json_text, encoding="utf-8")

    if not args.quiet and not args.out:
        sys.stdout.write(json_text)

    failed = False

    if args.check_invariants:
        inv_errors = check_invariants(abi_doc)
        if inv_errors:
            failed = True
            for e in inv_errors:
                print(f"ABI INVARIANT FAIL: {e}", file=sys.stderr)
        else:
            print(
                "[extract_c_abi] PASS: all cross-ABI invariants verified "
                f"({len(STRUCT_SPECS)} structs across {', '.join(targets_to_run)})",
                file=sys.stderr,
            )

    if args.diff_dm_json:
        if not args.diff_dm_json.is_file():
            print(
                f"ERROR: Demantoid ABI JSON not found: {args.diff_dm_json}",
                file=sys.stderr,
            )
            return 2
        mismatches = diff_against_dm_json(
            abi_doc,
            args.diff_dm_json,
            args.diff_arch,
            args.allow_extra_dm_structs,
        )
        if mismatches:
            failed = True
            print(
                f"[extract_c_abi] FAIL: {len(mismatches)} ABI mismatch(es) against {args.diff_dm_json}:",
                file=sys.stderr,
            )
            for m in mismatches:
                print(f"  - {m}", file=sys.stderr)
        else:
            print(
                f"[extract_c_abi] PASS: 0-byte ABI parity with {args.diff_dm_json}",
                file=sys.stderr,
            )

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
