"""Compare independent original ggml translation units with the extracted ROI."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Final

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = Path(__file__).resolve().parent.name

from . import extract as e

SRC: Final = e.HERE.parents[3] / "llama.cpp"
FLAGS: Final = [*e.FLAGS.split(), "-U__ARM_NEON", "-U__ARM_NEON__", "-U__SSE2__",
                "-fno-vectorize", "-fno-slp-vectorize", "-ffunction-sections", "-fdata-sections"]

# No driver code, extracted headers or ggml reimplementations in the oracle.
ORACLE: Final = r"""
#include "ggml-quants.h"
#include "quants.h"
#include "vec.h"
#include "ops.h"
#include <stdio.h>
#include <fenv.h>
#ifdef GGML_SIMD
#error scalar reference required
#endif
float ggml_table_f32_f16[65536];
static _Alignas(64) float a[2048], b[2048], work[2048], result[2048];
static _Alignas(64) block_q8_0 qa[64], qb[64];
static _Alignas(64) ggml_fp16_t half_row[2048];

static void tensor_op(int n, bool rope) {
    struct ggml_compute_params p = {.nth=1, .wsize=sizeof(work), .wdata=work};
    int width = rope ? 64 : n;
    struct ggml_tensor src = {.type=GGML_TYPE_F32, .ne={width,n/width,1,1},
        .nb={4,4*width,4*n,4*n}, .data=a};
    struct ggml_tensor dst = src;
    dst.data = result;
    dst.src[0] = &src;
    if (rope) {
        int position = 7;
        struct ggml_tensor pos = {.type=GGML_TYPE_I32, .ne={1,1,1,1}, .data=&position};
        dst.src[1] = &pos;
        dst.op = GGML_OP_ROPE;
        dst.op_params[1] = width;
        dst.op_params[2] = GGML_ROPE_TYPE_NORMAL;
        dst.op_params[4] = 2048;
        float params[] = {10000,1,0,1,32,1};
        memcpy(dst.op_params+5, params, sizeof(params));
        ggml_compute_forward_rope(&p, &dst);
    } else {
        dst.op = GGML_OP_RMS_NORM;
        float eps = 0.00001f;
        memcpy(dst.op_params, &eps, sizeof(eps));
        ggml_compute_forward_rms_norm(&p, &dst);
    }
}

int main(int argc, char **argv) {
    if (argc != 3 || fesetround(FE_TONEAREST)) return 2;
    int op = atoi(argv[1]), n = atoi(argv[2]);
    for (int j=0; j<n; ++j) a[j] = ((3+j*17)%127-63)*0.03125f;
    for (int j=0; j<n; ++j) b[j] = a[(j+1)%n];
    int bytes = n*4, blocks = n/32;
    if (op==1 || op==4) quantize_row_q8_0_ref(a,qa,n);
    if (op==1) quantize_row_q8_0_ref(b,qb,n);
    if (op==8) ggml_fp32_to_fp16_row(a,half_row,n);
    if (op==1 || op==4) fwrite(qa,sizeof(*qa),blocks,stdout);
    else if (op==8) fwrite(half_row,2,n,stdout);
    else fwrite(a,1,bytes,stdout);
    if (op==1) fwrite(qb,sizeof(*qb),blocks,stdout);
    else fwrite(b,1,bytes,stdout);
    double sum = 0;
    float max = a[0];
    switch (op) {
    case 0: quantize_row_q8_0_ref(a,qa,n); fwrite(qa,sizeof(*qa),blocks,stdout); break;
    case 1:
        for (int j=0;j<65536;++j) ggml_table_f32_f16[j]=ggml_fp16_to_fp32(j);
        ggml_vec_dot_q8_0_q8_0_generic(n,result,0,qa,0,qb,0,1);
        fwrite(result,4,1,stdout); break;
    case 2:
        for (int j=1;j<n;++j) if (a[j]>max) max=a[j];
        sum=ggml_vec_soft_max_f32(n,result,a,max);
        fwrite(result,1,bytes,stdout); fwrite(&sum,sizeof(sum),1,stdout); break;
    case 3: memcpy(result,a,bytes); fwrite(result,1,bytes,stdout); break;
    case 4: dequantize_row_q8_0(qa,result,n); fwrite(result,1,bytes,stdout); break;
    case 5: case 6: tensor_op(n,op==6); fwrite(result,1,bytes,stdout); break;
    case 7: ggml_vec_silu_f32(n,result,a); fwrite(result,1,bytes,stdout); break;
    case 8: ggml_fp16_to_fp32_row(half_row,result,n); fwrite(result,1,bytes,stdout); break;
    case 9: ggml_fp32_to_fp16_row(a,half_row,n); fwrite(half_row,2,n,stdout); break;
    default: return 2;
    }
    return fflush(stdout) || ferror(stdout);
}
"""


def oracle(out: Path) -> Path:
    root = SRC / "ggml/src"
    version = (root / "ggml-version.h.in").read_text()
    for key in ("MAJOR", "MINOR", "PATCH"):
        version = version.replace(f"@GGML_VERSION_{key}@", "1")
    _ = (out / "ggml-version.h").write_text(
        version.replace("@GGML_VERSION@", "1.1.1").replace("@GGML_BUILD_COMMIT@", e.PIN)
    )
    _ = (out / "oracle.c").write_text(ORACLE)
    objects: list[Path] = []
    for name in ("ggml.c", "ggml-quants.c", "ggml-cpu/quants.c", "ggml-cpu/vec.cpp",
                 "ggml-cpu/ops.cpp", "oracle.c"):
        src = (out if name == "oracle.c" else root) / name
        cc = ["clang++", "-std=c++17"] if name.endswith(".cpp") else ["clang", "-std=gnu11"]
        obj = out / (src.name + ".o")
        _ = subprocess.run([*cc, *FLAGS, f"-I{out}", f"-I{root}", f"-I{root.parent}/include",
                        f"-I{root}/ggml-cpu", "-c", src, "-o", obj], check=True, timeout=90)
        objects.append(obj)
    exe = out / "oracle"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    _ = subprocess.run(["clang++", strip, *objects, "-lm", "-o", exe], check=True, timeout=30)
    return exe


def reference(exe: Path, op: int, n: int) -> tuple[bytes, bytes]:
    raw = subprocess.check_output([exe, str(op), str(n)], timeout=10)
    q = 34 * (n // 32)
    size = {1: 2*q, 4: q+4*n, 8: 6*n}.get(op, 8*n)
    output = {0: q, 1: 4, 2: 4*n+8, 9: 2*n}.get(op, 4*n)
    if len(raw) != size + output:
        raise e.ContractError("truncated reference")
    return raw[:size], raw[size:]


RUNNER: Final = r"""
#include <stdio.h>
#include <stdlib.h>
#include "driver.c"
int main(int argc, char **argv) {
    if (argc != 2 || kernel_prepare(897) || fesetround(FE_DOWNWARD)) return 2;
    int n = atoi(argv[1]), bytes = 4*n, q = 34*(n/32);
    struct kernel_ctx *c = kernel_prepare(n);
    if (!c || c->length != (uint64_t)n || fegetround()!=FE_TONEAREST) return 3;
    if (((uintptr_t)c->x|(uintptr_t)c->y|(uintptr_t)c->out|(uintptr_t)c->scratch)%64) return 4;
    for (int i=0; i<bytes; ++i)
        if (((unsigned char *)c->out)[i] || ((unsigned char *)c->scratch)[i]) return 5;
    fwrite(c->x,1,CAL_KERNEL==DOT || CAL_KERNEL==DEQUANT ? q :
           CAL_KERNEL==TO_FLOAT ? n*2 : bytes,stdout);
    fwrite(c->y,1,CAL_KERNEL==DOT ? q : bytes,stdout);
    kernel(c);
    fwrite(c->out,1,CAL_KERNEL==QUANT ? q : CAL_KERNEL==DOT ? 4 :
           CAL_KERNEL==TO_HALF ? n*2 : bytes,stdout);
    if (CAL_KERNEL==SOFTMAX) fwrite(c->scratch,1,8,stdout);
    return fflush(stdout) || ferror(stdout);
}
"""


class Kernels(unittest.TestCase):
    def test_kernel_split_and_all_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            e.extract(SRC, out)
            rows = (out / "manifest.tsv").read_text().splitlines()
            contract = (e.HERE.parent / "fixtures/contract-v1.json").read_bytes()
            tracked = e.digest(contract)
            self.assertEqual(tracked, "8da783f311db9153abefde3d449c0b6564603b308d6523472c30b2f7ff143901")
            if evidence := os.environ.get("E"):
                fixture = Path(evidence) / "inputs/contract-v1.json"
                if fixture.is_file():
                    with self.subTest(check="evidence SHA-256"):
                        self.assertEqual(tracked, e.digest(fixture.read_bytes()))
                prior = fixture.with_suffix(".orig.json")
                if prior.is_file():
                    original = prior.read_bytes()
                    self.assertEqual(e.digest(original), "80b01d4d34638a92d2c59913f1f5319a3ec5646000f0c9de826830b9639c72eb")
                    self.assertTrue(contract.startswith(original.rstrip()[:-1].rstrip() + b","))
            self.assertEqual(rows[0].split("\t"), json.loads(contract)["kernels"])
            self.assertEqual(json.loads(contract)["abi"], {
                "signature": "void kernel(void *ctx)", "buffers": ["x", "y", "out", "scratch"],
                "length": "uint64_t", "pointer_alignment_bytes": 64, "fp": "RNE",
            })
            train, held = ({r.split("\t")[0] for r in rows[1:] if r.split("\t")[1] == split}
                           for split in ("train", "held"))
            self.assertEqual((len(train), len(held), train & held), (8, 12, set()))
            original = oracle(out)
            runner = out / "runner.c"
            _ = runner.write_text(RUNNER)
            for i, row in enumerate(rows[1:]):
                key, _, _, _, length, input_hash, expected, _ = row.split("\t")
                op = i // 2
                exe = out / f"driver-{op}"
                if i % 2 == 0:
                    _ = subprocess.run(["clang", "-std=gnu11", *FLAGS, "-Wall", "-Wextra", "-Werror",
                                    f"-DCAL_KERNEL={op}", f"-I{out}", f"-I{e.HERE}", runner,
                                    "-lm", "-o", exe], check=True, timeout=30)
                with self.subTest(key=key):
                    inputs, result = reference(original, op, int(length))
                    self.assertEqual(e.digest(inputs), input_hash)
                    e.check_output(result, expected)
                    actual = subprocess.check_output([exe, length], timeout=10)
                    self.assertEqual(actual, inputs + result)
                    print(key, input_hash, expected, "MATCH")
                    damaged = bytes([result[0] ^ 1]) + result[1:]
                    with self.assertRaisesRegex(e.ContractError, "output digest"):
                        e.check_output(damaged, expected)

    def test_manifest_rejects_holdout_overlap_and_malformed_rows(self) -> None:
        rows = (e.HERE / "manifest.tsv").read_bytes().splitlines(keepends=True)
        source = e.source_hash(e.pinned(SRC))
        for bad, reason in ((rows[1], "identity"), (rows[9].replace(b"896\t", b"0\t"), "identity"),
                            (rows[9].replace(b"\t-O2", b"!\t-O2"), "digest")):
            with self.subTest(reason=reason), self.assertRaisesRegex(e.ContractError, reason):
                e.validate(b"".join([*rows[:9], bad, *rows[10:]]), source)

    def test_source_drift_and_dirty_worktree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "copy"
            _ = subprocess.run(["git", "clone", "-q", "--no-checkout", SRC, src], check=True, timeout=60)
            _ = e.git(src, "checkout", "--quiet", "--detach", e.PIN)
            extra = src / "ggml/src/extra.h"
            _ = extra.write_text("/* untracked */\n")
            with self.assertRaisesRegex(e.ContractError, "dirty ggml"):
                e.extract(src, Path(tmp) / "bad")
            extra.unlink()
            path = src / "ggml/src/ggml-quants.c"
            _ = path.write_text(path.read_text().replace("roundf(x0)", "floorf(x0)", 1))
            with self.assertRaisesRegex(e.ContractError, "source drift: ggml/src/ggml-quants.c"):
                e.extract(src, Path(tmp) / "bad")
            self.assertFalse((Path(tmp) / "bad").exists())
