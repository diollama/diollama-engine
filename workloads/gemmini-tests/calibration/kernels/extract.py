# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# ─── How to run ───
# python3 extract.py --src "$W/llama.cpp" --out "$OUT/kernels"
"""Produce a scalar C include from the pinned, unmodified ggml sources."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from typing import Final

PIN: Final = "27b8024545d36ddd212442f074b8f87872caa053"
HERE: Final = Path(__file__).resolve().parent
HEADER: Final = ["id", "split", "symbol", "source_sha256", "length",
                 "inputs_sha256", "expected_sha256", "flags"]
TRAIN: Final = ("quantize_row_q8_0_ref", "ggml_vec_dot_q8_0_q8_0_generic",
                "ggml_vec_soft_max_f32", "memcpy")
HELD: Final = ("dequantize_row_q8_0", "ggml_compute_forward_rms_norm_f32",
               "ggml_compute_forward_rope_flt", "ggml_vec_silu_f32",
               "ggml_fp16_to_fp32_row", "ggml_fp32_to_fp16_row")
FLAGS: Final = "-O2 -DNDEBUG -ffp-contract=off -fno-fast-math -fno-builtin-memcpy"
FROZEN: Final = "dc2afeb5f70d19b852e985ff4e32bf965a47520a9e3ddcf603a474f3b7171fbe"
SOURCES: Final = (
    "ggml-common.h", "ggml-impl.h", "ggml-quants.c", "ggml.c",
    "ggml-cpu/ggml-cpu.c", "ggml-cpu/simd-mappings.h", "ggml-cpu/quants.c",
    "ggml-cpu/vec.h", "ggml-cpu/vec.cpp", "ggml-cpu/ops.cpp", "ggml-cpu/common.h",
)


class ContractError(ValueError):
    """Source, manifest or byte-level contract mismatch."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(src: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", src, *args], timeout=30)


def pinned(src: Path) -> tuple[str, ...]:
    """Compare bytes, not merely status: assume-unchanged can hide changes."""
    if git(src, "rev-parse", "HEAD").decode().strip() != PIN:
        raise ContractError("wrong llama.cpp HEAD")
    blobs: list[str] = []
    for name in ("LICENSE", *("ggml/src/" + f for f in SOURCES)):
        data = (src / name).read_bytes()
        if digest(data) != digest(git(src, "show", f"{PIN}:{name}")):
            raise ContractError(f"source drift: {name}")
        blobs.append(data.decode())
    if git(src, "status", "--porcelain", "--untracked-files=all", "--", "ggml", "LICENSE"):
        raise ContractError("dirty ggml source tree")
    return tuple(blobs)


def scalar(blobs: tuple[str, ...]) -> str:
    license_text, common, impl, quant, core, cpu, simd, dot, vec, ops, tensor, _ = blobs

    def part(text: str, start: int, end: int) -> str:
        return "".join(text.splitlines(keepends=True)[start - 1:end])

    # Specialize rotate_pairs<float>: both conversions are identities.
    pairs = part(tensor, 6426, 6442).replace(" = 2)", ")")
    pairs = pairs.replace("type_conversion_table<T>::to_f32", "")
    pairs = pairs.replace("type_conversion_table<T>::from_f32", "").replace("T *", "float *")
    return f"""/*
{license_text}*/
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#define GGML_RESTRICT restrict
#define UNUSED(x) ((void)(x))
#define MAX(a,b) ((a) > (b) ? (a) : (b))
#define MIN(a,b) ((a) < (b) ? (a) : (b))
typedef uint16_t ggml_half, ggml_fp16_t;
{part(common, 251, 256)}
{part(impl, 418, 492)}
_Alignas(64) {part(cpu, 84, 84)}
{part(simd, 168, 174)}
{part(quant, 273, 296)}
{part(quant, 565, 579)}
{part(core, 483, 493)}
{part(dot, 522, 550)}
{part(vec, 15, 15)}
{part(vec, 1090, 1092)}
{part(ops, 459, 460)}{part(ops, 495, 498)}
{part(ops, 704, 706)}{part(ops, 773, 779)}
{part(vec, 738, 738)}{part(vec, 797, 800)}}}
static void rms(int64_t ne00, const float *x, float *y, float eps) {{
{part(tensor, 4264, 4274)}{part(tensor, 4288, 4289)}}}
{part(core, 4618, 4634)}
{part(tensor, 6314, 6352)}
{pairs}
static void rope(int n, const float *x, float *out, float *cache, float freq_base) {{
    const int n_dims = 64, n_ctx_orig = 2048;
    const float beta_fast = 32, beta_slow = 1;
    const bool truncate = true;
{part(tensor, 6506, 6509)}
    ggml_rope_cache_init(7, 1, NULL, corr_dims, n_dims, 0, 1, cache, 1, theta_scale);
    for (int i = 0; i < n; i += n_dims)
        rotate_pairs(n_dims, 1, cache, x + i, out + i, 1);
}}
"""


def source_hash(blobs: tuple[str, ...]) -> str:
    return digest("".join(blobs).encode())


def validate(data: bytes, source: str) -> None:
    """A canonical order binds the C dispatch index as well as split membership."""
    rows = data.decode().splitlines()
    if len(rows) != 21 or rows[0] != "\t".join(HEADER):
        raise ContractError("manifest header or row count")
    for index, row in enumerate(rows[1:]):
        symbol = (TRAIN + HELD)[index // 2]
        length = ("896", "2048")[index % 2]
        split = "train" if symbol in TRAIN else "held"
        key = f"{symbol}_{length}"
        fields = row.split("\t")
        if len(fields) != 8 or fields[:5] != [key, split, symbol, source, length]:
            raise ContractError(f"manifest identity: {key}")
        if fields[7] != FLAGS:
            raise ContractError(f"manifest flags: {key}")
        for value in fields[5:7]:
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ContractError(f"manifest digest: {key}")
    if digest(data) != FROZEN:
        raise ContractError("manifest differs from frozen bytes")


def check_output(data: bytes, expected: str) -> None:
    if digest(data) != expected:
        raise ContractError("output digest mismatch")


def extract(src: Path, out: Path) -> None:
    blobs = pinned(src)
    manifest = (HERE / "manifest.tsv").read_bytes()
    validate(manifest, source_hash(blobs))
    out.mkdir(parents=True, exist_ok=True)
    _ = (out / "scalar.inc").write_text(scalar(blobs))
    _ = (out / "manifest.tsv").write_bytes(manifest)


class Options(argparse.Namespace):
    src: Path = Path()
    out: Path = Path()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--src", required=True, type=Path)
    _ = parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(namespace=Options())
    extract(args.src, args.out)
