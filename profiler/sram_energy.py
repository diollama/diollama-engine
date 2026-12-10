"""NPU SRAM energy coefficients from CACTI for one run's scratchpad geometry.

Models the scratchpad (SPAD) and accumulator (ACC) banks as CACTI scratch RAMs
(22 nm, itrs-lstp cells and peripherals) and returns per-row access energy and
per-bank leakage power. The binary is the engine image's /opt/diollama/bin/cacti.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

CACHE_NAME = "sram-energy.json"
TIMEOUT_S = 60
# CACTI finds no valid array organisation below this (64 B fails, 256 B works).
MIN_BYTES = 256
GEOMETRY_KEYS = ("dim", "input_bits", "accumulator_bits", "spad_banks",
                 "spad_bank_rows", "acc_banks", "acc_rows")

# Keys and order follow gem5/ext/mcpat/cacti/cache.cfg.
CFG_TEMPLATE = """-size (bytes) {size}
-block size (bytes) {block}
-associativity 1
-read-write port 1
-exclusive read port 0
-exclusive write port 0
-single ended read ports 0
-UCA bank count 1
-technology (u) 0.022
-page size (bits) 8192
-burst length 8
-internal prefetch width 8
-Data array cell type - "itrs-lstp"
-Data array peripheral type - "itrs-lstp"
-Tag array cell type - "itrs-lstp"
-Tag array peripheral type - "itrs-lstp"
-output/input bus width {bus}
-operating temperature (K) 360
-cache type "ram"
-tag size (b) "default"
-access mode (normal, sequential, fast) - "normal"
-design objective (weight delay, dynamic power, leakage power, cycle time, area) 0:0:0:100:0
-deviate (delay, dynamic power, leakage power, cycle time, area) 20:100000:100000:100000:100000
-NUCAdesign objective (weight delay, dynamic power, leakage power, cycle time, area) 100:100:0:0:100
-NUCAdeviate (delay, dynamic power, leakage power, cycle time, area) 10:10000:10000:10000:10000
-Optimize ED or ED^2 (ED, ED^2, NONE): "ED^2"
-Cache model (NUCA, UCA)  - "UCA"
-NUCA bank count 0
-Wire signalling (fullswing, lowswing, default) - "default"
-Wire inside mat - "semi-global"
-Wire outside mat - "semi-global"
-Interconnect projection - "aggressive"
-Core count 8
-Cache level (L2/L3) - "L3"
-Add ECC - "false"
-Print level (DETAILED, CONCISE) - "DETAILED"
-Print input parameters - "T"
-Force cache config - "false"
"""

_FIELDS = {
    "read_pj": (r"Total dynamic read energy per access \(nJ\):\s*(\S+)", 1000.0),
    "write_pj": (r"Total dynamic write energy per access \(nJ\):\s*(\S+)", 1000.0),
    "leak_mw_per_bank": (r"Total leakage power of a bank \(mW\):\s*(\S+)", 1.0),
}


def _structures(geometry: dict) -> dict[str, tuple[int, int, int]] | None:
    """(size bytes, block bytes, bank count) per structure, None if unusable."""
    try:
        v = {k: int(geometry[k]) for k in GEOMETRY_KEYS}
    except (KeyError, TypeError, ValueError):
        return None
    if min(v.values()) <= 0:
        return None
    spad_row = -(-v["dim"] * v["input_bits"] // 8)
    acc_row = -(-v["dim"] * v["accumulator_bits"] // 8)
    return {
        "spad": (v["spad_bank_rows"] * spad_row, spad_row, v["spad_banks"]),
        "acc": (v["acc_rows"] // v["acc_banks"] * acc_row, acc_row, v["acc_banks"]),
    }


def make_cfg(size: int, block: int) -> str:
    return CFG_TEMPLATE.format(size=size, block=block, bus=block * 8)


def parse_output(text: str) -> dict | None:
    """Energy fields of one CACTI run, None when any is missing or not a number."""
    out = {}
    for name, (pattern, scale) in _FIELDS.items():
        m = re.search(pattern, text)
        if not m:
            return None
        try:
            out[name] = float(m.group(1)) * scale
        except ValueError:
            return None
    return out


def _run(cacti: Path, cfg: str, runner) -> tuple[dict | None, str | None]:
    with tempfile.TemporaryDirectory(prefix="sram-energy-") as scratch:
        cfg_path = Path(scratch) / "cacti.cfg"
        cfg_path.write_text(cfg)
        try:
            proc = runner([str(cacti), "-infile", str(cfg_path)], scratch)
        except subprocess.TimeoutExpired:
            return None, "cacti-timeout"
        except OSError:
            return None, "cacti-failed"
    text = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        return None, "cacti-range" if "no valid" in text else "cacti-failed"
    fields = parse_output(text)
    return (fields, None) if fields else (None, "cacti-output")


def _default_runner(argv: list[str], cwd: str):
    return subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                          timeout=TIMEOUT_S, check=False)


def coefficients(geometry: dict, cacti: Path | None, run_dir: Path,
                 runner=None) -> tuple[dict | None, str | None]:
    """SRAM energy coefficients for `geometry` (request.json hardware.npu.geometry).

    Returns (value, None) or (None, reason) with reason one of cacti-missing,
    cacti-failed, cacti-timeout, cacti-output, cacti-range. The result is cached
    in run_dir/sram-energy.json under the sha256 of the per-bank CACTI cfg
    texts. Bank counts always come from the current geometry.
    """
    structs = _structures(geometry)
    if structs is None or any(size < MIN_BYTES for size, _, _ in structs.values()):
        return None, "cacti-range"
    cfgs = {name: make_cfg(size, block) for name, (size, block, _) in structs.items()}
    key = hashlib.sha256("\n--\n".join(cfgs[n] for n in ("spad", "acc")).encode()).hexdigest()

    cache = run_dir / CACHE_NAME
    try:
        cached = json.loads(cache.read_text())
        if cached.get("key") == key and isinstance(cached.get("value"), dict):
            value = cached["value"]
            for name, (_, _, banks) in structs.items():
                value[name] = {**value[name], "banks": banks}
            return value, None
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        pass

    if cacti is None or not Path(cacti).is_file():
        return None, "cacti-missing"
    value = {"source": "CACTI 6.5", "node_nm": 22, "cell": "itrs-lstp"}
    for name, cfg in cfgs.items():
        fields, reason = _run(Path(cacti), cfg, runner or _default_runner)
        if fields is None:
            return None, reason
        value[name] = {"read_pj": fields["read_pj"], "write_pj": fields["write_pj"],
                       "leak_mw_per_bank": fields["leak_mw_per_bank"],
                       "banks": structs[name][2]}
    cache.write_text(json.dumps({"key": key, "value": value}, indent=1))
    return value, None
