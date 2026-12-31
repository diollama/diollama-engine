"""Render the Rocket structure table and the section 3.1 numbers from the task-19 seal.

    render.py --evidence E          recompute every published number and write the files
    render.py --evidence E --check  recompute and fail on any difference from the files
    render.py --self-test           refuse known faults on synthetic copies
    render.py --evidence E --dry [--profile P]
                                    compute and render in memory, write nothing, print
                                    "ok" or the first problem

E is the rocket-cpu-calibration evidence root. Each number is recomputed from
the raw records that the sealed rows name, with the judge's own `ratio` and
`stats`; no number is copied from a receipt. The residual parts come from
the residual report whose digest ../README.md prints. Without
E/sealed/summary.json nothing is computed or printed.

Generated: the `measured error` column of rocket_shape.tsv, rocket_shape.tex
(from the TSV), section-3.1.tex and the marked block of ../README.md.
"""

import argparse
import importlib
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True  # leave no __pycache__ beside the judge
PAPER = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER.parent.parent))
gate = importlib.import_module(f"{PAPER.parent.name}.rocket_gate")

type Row = dict[str, object]
type Key = tuple[str, str, int]

TOKEN = "PENDING-19"
CLOCK_HZ = 10**9
CLOCK_PS = [1000]  # gem5 clk_domain period of a 1 GHz run
# The two step-28 first-touch probes: the model side is a run.json whose sealed config.json
# carries the clock, the RTL side is the frozen reference in the source tree (README, step 28).
FIRST_TOUCH = "@/reference-dram-first-v1.json"
STAGES = ("probes", "train", "gemmini-dev", "parity-train", "gemmini", "parity-held", "held")
FIELDS = ("structure", "gem5 default", "Rocket RTL", "DioLlama mapping", "approximation",
          "probe", "measured error", "source:line", "table structure", "table RTL", "table mapping")
SHORT = ("table RTL", "table mapping")  # table cells; their numbers must occur in the row's long cells
GROUPS = {"C1", "C8", "C12", "C17"}  # a \midrule precedes each in the table
# The authored text as reviewed: sha256 of authored(rows), that is every authored TSV cell and
# the two templates below. Any edit changes it; update it only with a reviewed change.
AUTHORED = "a1ed9394ae953abc4706325a4ecebeda70e56518b95bd24a80e5f404d8d55841"
KEYS = tuple(f"C{i}" for i in range(1, 19))
KERNELS = {"train": 8, "held": 12}
CLASSES = {"same": "Same", "approximate": "Approximate", "out of scope": "Out of scope"}
PREFIXES = {"U", "F", "D", "R", "S", "T", "H", "L", "Y", "A", "I", "DS", "E500"}
LOCATOR = re.compile(r"([A-Z0-9]+)/([^:;]+):([1-9]\d*(?:-[1-9]\d*)?(?:,[1-9]\d*(?:-[1-9]\d*)?)*)")
# D sources, relative to the repository root, at commit 9912e67b (paper/README.md). The profile's
# SHA-256 must be the sealed records' P_sha256. Each cited D range must lie in its file and hold
# one of the row's anchors, and each anchor must lie in a cited range.
D_FILES = {"profile": Path("configs/soc/riscv_gemmini_se.py"),
           "rocc_frontend.cc": Path("simulator/bridge/gem5/rocc_frontend.cc"),
           "NpuBridge.py": Path("simulator/bridge/gem5/NpuBridge.py")}
ANCHORS: dict[tuple[str, str], tuple[str, ...]] = {
    ("C1", "profile"): ('"executeIssueLimit"', "fetch1LineWidth = 4"),
    ("C2", "profile"): ("alu = MinorDefaultIntFU(opLat=3, issueLat=1", "alu, md,"),
    ("C3", "profile"): ('description="JALR"',),
    ("C4", "profile"): ('load("LB/LBU/LH/LHU"',),
    ("C5", "profile"): ('iterative("MULW"',),
    ("C6", "profile"): ('"DIVU"',),
    ("C7", "profile"): ("floating(0, 3, 24), floating(1, 4, 53)",),
    ("C8", "profile"): ("fetch2InputBufferSize = 5",),
    ("C9", "profile"): ("RocketBTB(numEntries=28, associativity=28)", "indirectBranchPred=NULL"),
    ("C10", "profile"): ("RocketBHT()",),
    ("C11", "profile"): ("ReturnAddrStack(numEntries=6",),
    ("C12", "profile"): ("RocketDCache if args.rocket", "cpu.dcache.mshrs = 1"),
    ("C13", "profile"): ('cpu.icache = Cache(size="16KiB", assoc=4', "cpu.icache.mshrs = 1"),
    ("C14", "profile"): ('size="512KiB", assoc=8', "mshrs=10 if args.rocket"),
    ("C15", "profile"): ("RocketProbeDomain(width=16", "system.membus.width = 8"),
    ("C16", "profile"): ("wait_for_last_grant = True", 'page_policy="close_adaptive"'),
    ("C17", "profile"): ("dma_min_response_cycles=12", "fence_release_cycles=3"),
    ("C17", "rocc_frontend.cc"): ("fenceBlocked", "fenceReady = clockEdge(fenceRelease)"),
    ("C17", "NpuBridge.py"): ("ex_latency_cycles",),
    ("C18", "profile"): ("pmp_entries = 8",),
}
LABEL = "tab:rocket_shape"
BEGIN, END = "<!-- render.py: begin -->", "<!-- render.py: end -->"
# Studio's calibration tooltip quotes the profile's first limitation and points here for the rest
# (app/studio/service/calibration.py LIMITS_DOC, LIMITS_HEADING). One list item per limitation.
DOCS = Path("docs/studio/index.md")  # relative to the repository root, source.parents[2]
LIMITS = "### Calibration limits"
NEAR = (4, 5)  # percent: rows this close to the 5% gate are listed

# Values gem5 itself ships, never a project setting: (TSV cell, table cell).
# The source locator of each is the first one in the row's source:line field;
# paper/README.md lists how every value was read from the pinned trees.
DEFAULTS: dict[str, tuple[str, str]] = {
    "C1": ("Decode, issue and retire up to 2 instructions/cycle; memory issue and commit up to 1 each.",
           "2 issue, 2 retire; 1 memory"),
    "C2": ("Two integer ALUs; operation latency 3, issue interval 1 per unit.", "2 ALUs; depth 3, II 1"),
    "C3": ("Integer source-relative latency 2; no excluded producer ports by default.",
           "Integer source offset 2"),
    "C4": ("Memory unit latency 1, extra assumed latency 2, source-relative latency 1.",
           "Memory depth 1; assumed delay 2"),
    "C5": ("Separate multiplier; fixed latency 3, issue interval 1.", "Fixed latency 3, II 1"),
    "C6": ("Separate divider; fixed latency 9, issue interval 9.", "Fixed latency 9, II 9"),
    "C7": ("One FP/SIMD unit; fixed latency 6.", "Shared FP/SIMD unit, depth 6"),
    "C8": ("Execute-to-Fetch1 redirect delay 1 cycle; Fetch2 input buffer holds 2 cycles of input.",
           "1 cycle back to fetch"),
    "C9": ("SimpleBTB: 4096 entries, direct mapped; separate indirect predictor.",
           "4,096 direct-mapped entries"),
    "C10": ("TournamentBP with local and global predictors and a chooser.", "Tournament predictor"),
    "C11": ("16 entries.", "16 entries"),
    "C12": ("64 KiB, 2-way, 2/2/2 cycles, 4 MSHRs.", r"64\,KiB, 2-way; 2/2/2, 4 MSHRs"),
    "C13": ("32 KiB, 2-way, 2/2/2 cycles, 4 MSHRs.", r"32\,KiB, 2-way; 2/2/2, 4 MSHRs"),
    "C14": ("2 MiB, 8-way, 20/20/20 cycles, 20 MSHRs.", r"2\,MiB, 8-way; 20/20/20, 20 MSHRs"),
    "C15": ("L2XBar 32 B and SystemXBar 16 B per transfer.", r"Inner/outer: 32/16\,B"),
    "C16": ("64 B lines; critical offset can return without the remaining payload delay.",
            "Critical offset first"),
    "C17": ("RoCC busy interlock not modeled.", "Not modeled"),
    "C18": ("RISC-V I/D TLBs: 64 entries each; 16 PMP entries. Hardware page walks not modeled in SE.",
            "SE: software lookup"),
}
DEFAULT_SOURCES = {"U", "F"}  # a gem5 default must cite a gem5 tree first

# Digits in the paragraph template outside its slots, each with its source. Nothing else may
# appear there; spelled-out counts ("seven") are not checked.
CONSTANTS = {
    "1": "1 GHz core clock: task-16/model.json hardware cpu.clock",
    "5": "5% gate: rocket_gate.ratio tolerance for probes and Gemmini rows",
    "500": "37- and 12-cycle accelerator constants measured at 500 MHz: TSV C17, E500",
}
# Residual reports under E: the accounting of the largest held-out error, whose section-4 table
# of that kernel gives the paragraph's parts, and the settled mechanism of its data-cache part.
# ../README.md prints "`$E/<path>`, SHA-256 `<digest>`" for each; both files must match.
REPORT = "retries/21/is6/report.md"
MECHANISM = "retries/21/is6-2/report.md"
PARTS = {"cache": "D$", "return": "복귀", "unknown": "나머지"}  # first-cell prefixes in the report
TOTAL = "**합계**"

TEMPLATE = r"""The 1\,GHz profile targets a single Rocket core in syscall emulation
(SE) only. We use bare-metal runs as controls.
Table~\ref{tab:rocket_shape} distinguishes hardware properties
from modeling choices. For example, the integer ALU has three stages,
but independent operations can issue one cycle apart. Of
<probe_count> gated structure probes, <probe_passed> met the 5\%
timing criterion; <report_only> further probe rows are reported
without a gate.
The geometric mean of the model-to-RTL cycle ratios differed from unity
by <train_geomean> on <train_count> training kernels and
<held_geomean> on <held_count> held-out kernels. The respective
maximum absolute errors were <train_max> (<train_worst>) and
<held_max> (<held_worst>). Of the latter's <residual> extra cycles, our
accounting attributes <cache_part> to the L1 data cache: a permission upgrade advances
the pseudo-random replacement state of the RTL data cache but not that of
the model, so the two caches enter the measured region with different
contents. Compressed returns predicted late or with a wrong target account for
<return_part> cycles. A further <unknown_part> cycles remain unexplained,
and several smaller parts are only partly confirmed.
SE and bare-metal runs enter a kernel with different cache and predictor
contents. We therefore compared them from an aligned start: empty L1 caches,
a reset predictor, and the measured region present in the L2.
From this state, <parity_passed> of <parity_count> kernels took the
same number of cycles in both modes. Without the alignment, the counts
differed by at most <unaligned_max> of the bare-metal count over all
<parity_count> kernels.
At 1\,GHz, the \texttt{-{}-rocket} profile as it was before this
calibration met the Gemmini timing criterion on <gemmini_before> of
<gemmini_count> cases, and the calibrated model on <gemmini_after>
of the same cases.
SE omits hardware page walks, and the memory model approximates queue
contention and the timing of row closure. The accelerator model also
reuses a DMA response floor and a compute completion delay measured at
500\,MHz. These instruction and kernel measurements do not establish the
accuracy of time to first token (TTFT) or time per output token (TPOT).
"""
SLOTS = tuple(dict.fromkeys(re.findall(r"<(\w+)>", TEMPLATE)))

TABLE = r"""% Generated by render.py from rocket_shape.tsv. Do not edit by hand.
% Requires array, booktabs and tabularx. The enclosing document sets the font.
\begin{table*}[t]
\caption{Rocket structure and its representation in DioLlama. Defaults:
gem5 v26.0.0.0 MinorCPU and the common \texttt{se.py} cache settings with L1 and L2 enabled;
the Cache SimObject itself has no default size, ways or latencies.}
\label{tab:rocket_shape}
\centering
\begingroup
\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.17}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{.149\textwidth}
 >{\raggedright\arraybackslash}p{.196\textwidth}
 >{\raggedright\arraybackslash}p{.216\textwidth}
 >{\raggedright\arraybackslash}X
 >{\raggedright\arraybackslash}p{.113\textwidth}@{}}
\toprule
\textbf{Structure} & \textbf{gem5 default} & \textbf{Rocket RTL} &
\textbf{DioLlama mapping} & \textbf{Class} \\
<rows>\bottomrule
\end{tabularx}
\par\smallskip
\begin{minipage}{\textwidth}
\footnotesize\raggedright
Times are in cycles. II is the minimum interval between independent issues.
Gaps refer to dependent issues. S/D denotes single/double precision.
Cache triples are gem5 tag, data and miss-response settings, not RTL stages.
Parallel L1 tag and data lookups take the longer delay: 2 cycles for data,
1 for instructions. The instruction path also registers the fetch response.
The final 1 is for misses only.
Bus widths are bytes per transfer. SE denotes syscall emulation.
\emph{Same} means the listed properties agree, not that elapsed times match.
\emph{Approximate} indicates a simplified mechanism; \emph{out of scope}
indicates an omitted effect.
\end{minipage}
\endgroup
\end{table*}
"""

require = gate.require


class Unsealed(Exception):
    pass


def paragraph(values: dict[str, str]) -> str:
    require(set(values) == set(SLOTS), "paragraph slots")
    return re.sub(r"<(\w+)>", lambda m: values[m[1]], TEMPLATE)


def latex_pct(value: float, signed: bool = False) -> str:
    text = f"{value:+.2f}" if signed else f"{value:.2f}"
    return text.replace("-", "$-$") + r"\%"


def tex_name(name: str) -> str:
    escaped = re.sub(r"([\\{}$&#%^~_])", lambda m: "\\" + m[1] if m[1] != "\\" else r"\textbackslash{}", name)
    return r"\texttt{" + escaped.replace(r"\_", r"\_\allowbreak{}") + "}"


def pct(value: float) -> str:
    return f"{value:+.2f}%"


def probe_names(cell: str) -> list[str]:
    """`a; b (note)` names the probes a and b. `N/A: reason` names none."""
    if cell.startswith("N/A"):
        return []
    return [n.strip() for n in re.sub(r"\([^)]*\)", "", cell).split(";") if n.strip()]


class Evidence:
    """The sealed summary, verified against its checksums and the raw records."""

    def __init__(self, root: Path, source: Path, profile: Path | None = None) -> None:
        self.root, self.source = root, source
        self.built: set[str] = set()  # P_sha256 of every candidate record read
        path = root / "sealed/summary.json"
        if not path.is_file():
            raise Unsealed(f"no seal: {path} does not exist. Task 19 has not sealed; "
                           "nothing was computed or rendered.")
        data = path.read_bytes()
        self.summary = gate.decode(data)
        self.evidence = {ref: gate.string(h) for ref, h in gate.obj(self.summary["evidence"]).items()}
        self.checksums(data)
        self.profile = gate.obj(self.summary["profile"])
        public = profile or source / "rocket-v2.json"
        require(public.is_file(), f"missing public profile {public}")
        require(gate.encode(gate.decode(public.read_bytes())) == gate.encode(self.profile),
                "rocket-v2.json differs from the sealed profile")
        identity = gate.obj(gate.array(self.profile["qualified"])[0])
        require(identity["evidence_sha256"] == gate.digest(gate.encode(self.summary["evidence"]).encode()),
                "sealed evidence digest")
        hardware = gate.obj(self.profile["hardware"])
        require(hardware.get("cpu.clock") == "1GHz" and hardware.get("cpu.cores") == 1 and
                hardware.get("mode") == "se", "profile is not the single-core 1GHz SE profile")
        self.judgments = {k: gate.obj(v) for k, v in gate.obj(self.summary["judgments"]).items()}
        require(set(self.judgments) == set(STAGES), "sealed judgments")
        gates = gate.obj(self.profile["gates"])
        for stage, result in self.judgments.items():
            require(result["stage"] == stage and result["exit"] == 0, f"judgment {stage}")
            require(gates[stage] == {f: result[f] for f in ("count", "passed", "exit")},
                    f"profile gate {stage}")

    def checksums(self, summary: bytes) -> None:
        lines = (self.root / "sealed/checksums.sha256").read_text().splitlines()
        pairs = [line.split("  ", 1) for line in lines]
        head = [path for _, path in pairs if path.endswith("/sealed/summary.json")]
        require(len(head) == 1, "checksums: summary line")
        prefix = head[0].removesuffix("sealed/summary.json")
        listed = gate.unique((path.removeprefix(prefix), h) for h, path in pairs)
        require(listed == {"sealed/summary.json": gate.digest(summary), **self.evidence},
                "checksums disagree with the sealed summary")

    def read(self, ref: str, expected: str) -> Row:
        path = self.source / ref[2:] if ref.startswith("@/") else self.root / ref
        require(path.is_file(), f"missing record {ref}")
        data = path.read_bytes()
        require(gate.digest(data) == expected, f"changed record {ref}")
        return gate.decode(data)

    def cycles(self, value: object, inputs: dict[str, object], test: str = "", old: bool = False) -> int:
        """A 1 GHz cycle count. `old`: a pre-calibration record that `inputs` seals."""
        ref = gate.string(value)
        if ref == FIRST_TOUCH:
            frozen = self.read(ref, gate.string(inputs.get(ref)))
            return gate.integer(gate.obj(frozen[test])["cycles"], 1)
        if ref.startswith("measure/candidate/") and not old:
            expected = self.evidence.get(ref)
        elif old and ref.startswith("measure/old/"):
            expected = inputs.get(ref)
        else:
            require(ref.startswith("measure/rtl/all/rtl/"), f"not a 1 GHz RTL reference: {ref}")
            expected = inputs.get(ref)
        require(isinstance(expected, str), f"unsealed record {ref}")
        record = self.read(ref, gate.string(expected))
        if ref.startswith("measure/candidate/"):
            self.built.add(gate.string(record["P_sha256"]))
        if ref.endswith("/run.json"):
            config = ref.removesuffix("run.json") + "config.json"
            system = gate.obj(self.read(config, gate.string(self.evidence.get(config)))["system"])
            clock = gate.obj(system["clk_domain"])["clock"]
            require(clock == CLOCK_PS, f"{config}: clock period {clock} ps, not 1 GHz")
        else:
            require(record.get("clock_hz") == CLOCK_HZ, f"{ref}: clock {record.get('clock_hz')} Hz, not 1 GHz")
        return gate.integer(record["cycles"], 1)

    def rows(self, stage: str) -> list[Row]:
        """Rows whose ratio fields are recomputed from both raw records."""
        result = self.judgments[stage]
        inputs = gate.obj(result["inputs"])
        rows = [gate.obj(r) for r in gate.array(result["rows"])]
        for r in rows:
            k = gate.key(r)
            gem5, rtl = self.cycles(r["record_ref"], inputs), self.cycles(r["rtl_ref"], inputs, k[0])
            tolerance = 10 if stage == "train" else 5
            expected = gate.ratio(k, rtl, gem5, r["gate"] is True, tolerance)
            require(all(r.get(f) == v for f, v in expected.items()), f"{stage}: row {k} differs from its records")
        return rows

    def stats(self, stage: str, rows: list[Row], fields: Iterable[str]) -> Row:
        summary = gate.stats(rows)
        result = self.judgments[stage]
        for f in fields:
            require(summary[f] == result[f], f"{stage}: {f} {result[f]} is not {summary[f]} from the rows")
        return summary

    def parity(self, split: str) -> tuple[Row, list[Row], list[Row]]:
        stage = f"parity-{split}"
        result = self.judgments[stage]
        inputs = gate.obj(result["inputs"])
        aligned = [gate.obj(p) for p in gate.array(result["rows"])]
        for p in aligned + (natural := self.unaligned(split)):
            bm, se = gate.obj(p["bm"]), gate.obj(p["se"])
            require(bm["cycles"] == self.cycles(bm["record_ref"], inputs) and
                    se["cycles"] == self.cycles(se["record_ref"], inputs) and
                    p["delta_cycles"] == gate.integer(se["cycles"]) - gate.integer(bm["cycles"]),
                    f"{stage}: pair {gate.key(p)} differs from its records")
        passed = sum(p["delta_cycles"] == 0 for p in aligned)
        require(result["count"] == len(aligned) and result["passed"] == passed, f"{stage}: aligned count")
        listed = [{f: p[f] for f in (*gate.KEY, "delta_cycles")} for p in natural]
        require(gate.encode(listed) == gate.encode(result["unaligned_delta_cycles"]),
                f"{stage}: unaligned deltas")
        return {"count": len(aligned), "passed": passed}, aligned, natural

    def artifact(self, stage: str, name: str) -> list[Row]:
        """The JSON lines of an artifact a sealed judgment names with its digest."""
        ref = f"judged/{stage}/{name}"
        expected = gate.string(gate.obj(self.judgments[stage]["artifacts"])[name])
        path = self.root / ref
        require(path.is_file(), f"missing record {ref}")
        data = path.read_bytes()
        require(gate.digest(data) == expected, f"changed record {ref}")
        return [gate.decode(line) for line in data.decode().splitlines()]

    def unaligned(self, split: str) -> list[Row]:
        return self.artifact(f"parity-{split}", f"unaligned-{split}.jsonl")

    def baseline(self, gated: set[Key]) -> int:
        """The pre-calibration pass count, recomputed from the records of the baseline result
        that the Gemmini stage sealed, over the same gated Gemmini rows."""
        ref = "judged/baseline/result.json"
        result = self.read(ref, gate.string(gate.obj(self.judgments["gemmini"]["inputs"]).get(ref)))
        inputs = gate.obj(result["inputs"])
        rows = [r for r in map(gate.obj, gate.array(result["rows"])) if gate.key(r) in gated]
        require(len(rows) == len(gated), "baseline: not every gated Gemmini row")
        for r in rows:
            k = gate.key(r)
            expected = gate.ratio(k, self.cycles(r["rtl_ref"], inputs), self.cycles(r["record_ref"], inputs, old=True),
                                  True)
            require(all(r.get(f) == v for f, v in expected.items()), f"baseline: row {k} differs from its records")
        passed = sorted(gate.key(r) for r in rows if r["passed"] is True)
        listed = sorted(gate.key(dict(zip(gate.KEY, gate.array(p)))) for p in gate.array(result["passes"]))
        require(passed == listed and len(passed) == result["B0"] == self.judgments["gemmini"]["B0"],
                "Gemmini B0 differs from the baseline rows")
        return len(passed)

    def ws(self, gated: set[Key]) -> list[Row]:
        """SE minus bare-metal cycles of the gated weight-stationary rows, from their records."""
        timed = gate.unique(((gate.string(s["test"]), gate.string(s["mode"]), gate.string(t["metric"]),
                              gate.integer(t["ordinal"])), t)
                            for s in self.artifact("gemmini", "ws.jsonl") for t in map(gate.obj, gate.array(s["timed_rows"])))
        out: list[Row] = []
        for test, metric, ordinal in sorted(k for k in gated if any(t[0] == k[0] for t in timed)):
            sides: dict[str, int] = {}
            for mode in ("bm", "se"):
                ref = f"measure/candidate/ws/{mode}/{test}/rows/{test}/{metric}/{ordinal}/record.json"
                sides[mode] = self.cycles(ref, {})
                row = timed.get((test, mode, metric, ordinal), {})
                require(row.get("ws_cycles") == row.get("both_cycles") == sides[mode],
                        f"WS row {test}/{metric} {mode} differs from ws.jsonl")
            out.append({"test": test, "metric": metric, "ordinal": ordinal,
                        "delta_cycles": sides["se"] - sides["bm"]})
        require(len(timed) == 2 * len(out), "ws.jsonl times rows outside the gated set")
        for name, listed in (("sealed", self.judgments["gemmini"]["ws_delta_cycles"]),
                             ("profile", self.profile["ws_delta_cycles"])):
            require(gate.unique((gate.key(r), r["delta_cycles"]) for r in map(gate.obj, gate.array(listed))) ==
                    {gate.key(r): r["delta_cycles"] for r in out}, f"{name} WS deltas differ from their records")
        return out

    def residual(self, worst: Row) -> dict[str, int]:
        """The parts of the worst held-out kernel's residual, from the accounting report. Both
        reports must match the digests that ../README.md prints."""
        readme = (self.source / "README.md").read_text()
        reports: dict[str, bytes] = {}
        for ref in (REPORT, MECHANISM):
            path = self.root / ref
            require(path.is_file(), f"missing residual report {ref}")
            reports[ref] = path.read_bytes()
            printed = cited(ref).search(readme)
            require(printed and gate.digest(reports[ref]) == printed[1],
                    f"residual report {ref} differs from the digest in ../README.md")
        data = reports[REPORT]
        gem5, rtl = gate.integer(worst["gem5"]), gate.integer(worst["rtl"])
        head = f": {gem5 - rtl:+d} (gem5 {gem5}, RTL {rtl})"
        sections = [s for s in data.decode().split("\n### ")[1:] if s.split("\n", 1)[0].endswith(head)]
        require(len(sections) == 1, f"residual report: no single section{head}")
        cells = [[c.strip() for c in line.strip("|").split("|")] for line in sections[0].split("\n\n")[1].splitlines()[2:]]
        parts = [(c[0], int(m[1].replace("−", "-"))) for c in cells
                 if (m := re.fullmatch(r"\**([+−-]?\d+)\**", c[1]))]
        total = [v for name, v in parts if name == TOTAL]
        parts = [(name, v) for name, v in parts if name != TOTAL]
        require(total == [gem5 - rtl] == [sum(v for _, v in parts)], "residual report: parts do not add up")
        found = {slot: [v for name, v in parts if name.startswith(prefix)] for slot, prefix in PARTS.items()}
        require(len(found["cache"]) == len(found["unknown"]) == 1 and found["return"],
                "residual report: missing cache, return or unknown part")
        return {"residual": gem5 - rtl, **{f"{slot}_part": sum(v) for slot, v in found.items()}}


def cited(ref: str) -> re.Pattern[str]:
    return re.compile(rf"`\$E/{re.escape(ref)}`,\s+SHA-256\s+`([0-9a-f]{{64}})`")


def real(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"expected a number, found {value!r}")
    return float(value)


def kernels(split: str, rows: list[Row], aligned: list[Row], natural: list[Row]) -> list[Row]:
    """One row per kernel in name order: the RTL comparison joined with both SE pairs."""
    require(len(rows) == KERNELS[split], f"{split}: {len(rows)} kernels, expected {KERNELS[split]}")
    compared = gate.unique((gate.key(r), r) for r in rows)
    pa = gate.unique((gate.key(p), p) for p in aligned)
    pn = gate.unique((gate.key(p), p) for p in natural)
    require(compared.keys() == pa.keys() == pn.keys(),
            f"{split}: kernels differ between the RTL comparison and the SE pairs")
    out: list[Row] = []
    for k in sorted(compared):
        r, delta = compared[k], gate.integer(pn[k]["delta_cycles"], -2**63)
        out.append({"test": k[0], "rtl": r["rtl"], "gem5": r["gem5"], "error_pct": r["error_pct"],
                    "abs_pct": r["abs_pct"], "aligned": gate.integer(pa[k]["delta_cycles"], -2**63),
                    "unaligned": delta,
                    "unaligned_pct": 100 * delta / gate.integer(gate.obj(pn[k]["bm"])["cycles"], 1)})
    return out


def widest(rows: list[Row]) -> Row:
    """The kernel with the largest unaligned SE-BM difference relative to bare metal."""
    return max(rows, key=lambda k: abs(real(k["unaligned_pct"])))


@dataclass
class Numbers:
    probe: Row
    report: list[Row]
    train: Row
    held: Row
    gemmini: Row
    before: int
    parity: dict[str, Row]
    kernels: dict[str, list[Row]]
    unaligned_max: float
    unaligned_worst: dict[str, Row]  # relative: per split and over all kernels ("all")
    unaligned_cycles: Row  # largest absolute difference in cycles over all kernels
    ws_max: int
    ws_count: int
    near: list[tuple[str, Row]]
    outside: list[tuple[str, Row]]
    probe_rows: list[Row]
    gemmini_rows: list[Row]
    identity: Row
    residual: dict[str, int]  # parts of the worst held-out kernel's residual, from the report


def compute(e: Evidence) -> Numbers:
    probes = e.rows("probes")
    gated = [r for r in probes if r["gate"] is True]
    report = [r for r in probes if r["gate"] is not True]
    probe = e.stats("probes", gated, ("count", "passed", "max_abs_pct", "geomean_pct"))
    train_rows = e.rows("train")
    train = e.stats("train", train_rows, ("count", "passed", "max_abs_pct", "geomean_pct", "geomean_pass"))
    gem_dev = [r for r in e.rows("gemmini-dev") if r["gate"] is True]
    _ = e.stats("gemmini-dev", gem_dev, ("count", "passed", "max_abs_pct", "geomean_pct"))
    gemmini = e.rows("gemmini")
    gem = e.stats("gemmini", [r for r in gemmini if r["gate"] is True],
                  ("count", "passed", "max_abs_pct", "geomean_pct"))
    require(gem["count"] == 28 and e.judgments["gemmini"]["lost"] == [], "Gemmini coverage or lost pass")
    held_rows = [r for r in e.rows("held") if r["split"] == "held"]
    held = e.stats("held", held_rows, ("count", "max_abs_pct", "geomean_pct"))
    require(e.profile["held_max_abs_pct"] == held["max_abs_pct"], "profile held_max_abs_pct")
    parity: dict[str, Row] = {}
    joined: dict[str, list[Row]] = {}
    for split, rows in (("train", train_rows), ("held", held_rows)):
        parity[split], aligned, natural = e.parity(split)
        joined[split] = kernels(split, rows, aligned, natural)
    gem_keys = {gate.key(r) for r in gemmini if r["gate"] is True}
    ws = e.ws(gem_keys)
    require(len(ws) == 21, f"WS rows: {len(ws)}, expected 21")
    limit = [("probes", r) for r in probes] + [("gemmini", r) for r in gemmini]
    all_kernels = [k for rows in joined.values() for k in rows]
    require(len(all_kernels) == sum(KERNELS.values()), "unaligned maximum must span every kernel")
    return Numbers(
        probe=probe, report=report, train=train, held=held, gemmini=gem, before=e.baseline(gem_keys),
        parity=parity, kernels=joined,
        unaligned_max=abs(real(widest(all_kernels)["unaligned_pct"])),
        unaligned_worst={"all": widest(all_kernels), **{s: widest(rows) for s, rows in joined.items()}},
        unaligned_cycles=max(all_kernels, key=lambda k: abs(gate.integer(k["unaligned"], -2**63))),
        ws_max=max(abs(gate.integer(r["delta_cycles"], -2**63)) for r in ws), ws_count=len(ws),
        near=[(s, r) for s, r in limit if NEAR[0] <= real(r["abs_pct"]) <= NEAR[1]],
        outside=[(s, r) for s, r in limit if r["gate"] is not True and r["passed"] is not True],
        probe_rows=probes, gemmini_rows=gemmini, identity=gate.obj(gate.array(e.profile["qualified"])[0]),
        residual=e.residual(largest(joined["held"])))


def largest(rows: list[Row]) -> Row:
    return max(rows, key=lambda k: real(k["abs_pct"]))


def worst(rows: list[Row]) -> str:
    return tex_name(gate.string(largest(rows)["test"]))


def values(n: Numbers) -> dict[str, str]:
    return {
        "train_worst": worst(n.kernels["train"]), "held_worst": worst(n.kernels["held"]),
        "probe_count": str(n.probe["count"]), "probe_passed": str(n.probe["passed"]),
        "report_only": str(len(n.report)),
        "train_geomean": latex_pct(real(n.train["geomean_pct"]), True), "train_count": str(n.train["count"]),
        "held_geomean": latex_pct(real(n.held["geomean_pct"]), True), "held_count": str(n.held["count"]),
        "train_max": latex_pct(real(n.train["max_abs_pct"])), "held_max": latex_pct(real(n.held["max_abs_pct"])),
        "parity_passed": str(sum(gate.integer(p["passed"]) for p in n.parity.values())),
        "parity_count": str(sum(gate.integer(p["count"]) for p in n.parity.values())),
        "unaligned_max": latex_pct(n.unaligned_max),
        "gemmini_before": str(n.before), "gemmini_after": str(n.gemmini["passed"]),
        "gemmini_count": str(n.gemmini["count"]),
        **{slot: str(v) for slot, v in n.residual.items()},
    }


def measured(cell: str, n: Numbers) -> str:
    names = probe_names(cell)
    if not names:
        return "N/A: no direct measurement"
    parts: list[str] = []
    for name in names:
        test, _, metric = name.partition("/")
        pool = n.gemmini_rows if metric else n.probe_rows
        rows = [r for r in pool if r["test"] == test and (not metric or r["metric"] == metric)]
        require(rows, f"probe {name} has no sealed row")
        for r in rows:
            label = name if len(rows) == 1 else f"{name}/{r['metric']}"
            parts.append(f"{label} {pct(real(r['error_pct']))}" + ("" if r["gate"] is True else " report-only"))
    return "; ".join(parts)


def block(n: Numbers) -> str:
    def num(r: Row, f: str) -> str:
        return pct(real(r[f]))

    def size(value: object) -> str:
        return f"{real(value):.2f}%"

    def rows(pairs: list[tuple[str, Row]]) -> list[str]:
        out = ["| Stage | Test | Metric | RTL | gem5 | Error | Gated |", "|---|---|---|---:|---:|---:|---|"]
        for stage, r in pairs:
            out.append(f"| {stage} | `{r['test']}` | `{r['metric']}` | {r['rtl']} | {r['gem5']} | "
                       f"{num(r, 'error_pct')} | {'yes' if r['gate'] is True else 'no'} |")
        return out if len(out) > 2 else ["None."]

    def cycles(value: object) -> str:
        delta = gate.integer(value, -2**63)
        return f"{delta:+d}" if delta else "0"

    def kernel_rows(split: str) -> list[str]:
        out = [("| Kernel | RTL cycles | Model cycles | Error | Aligned SE-BM cycles | Unaligned SE-BM cycles "
                "| Unaligned |"), "|---|---:|---:|---:|---:|---:|---:|"]
        for k in n.kernels[split]:
            out.append(f"| `{k['test']}` | {k['rtl']} | {k['gem5']} | {num(k, 'error_pct')} | "
                       f"{cycles(k['aligned'])} | {cycles(k['unaligned'])} | "
                       f"{num(k, 'unaligned_pct')} |")
        return out

    def relative(group: str) -> str:
        k = n.unaligned_worst[group]
        return f"{num(k, 'unaligned_pct')} (`{k['test']}`, {cycles(k['unaligned'])} cycles)"

    probe, train, held, gem, identity = n.probe, n.train, n.held, n.gemmini, n.identity
    lines = [
        BEGIN,
        "Generated by `paper/render.py` from `E/sealed/summary.json`. Do not edit by hand.",
        "",
        f"Qualified build: gem5 gitlink `{identity['gitlink']}`, model `{identity['model_content_id']}`,",
        f"`gem5.fast` SHA-256 `{identity['fast_sha256']}`, evidence digest `{identity['evidence_sha256']}`.",
        "",
        ("Every kernel is listed, in kernel-name order. Error is (model - RTL) / RTL. The SE-BM columns "
         "are SE minus bare-metal cycles of the model; the unaligned percentage is relative to the "
         "bare-metal count."),
        "",
        f"Training kernels ({len(n.kernels['train'])}, each gated at 10%):",
        "",
        *kernel_rows("train"),
        "",
        f"Held-out kernels ({len(n.kernels['held'])}, reported, no gate, not used to change the model):",
        "",
        *kernel_rows("held"),
        "",
        "Aggregates:",
        "",
        "| Group | Rows | Within gate | Signed geomean | Max abs error |",
        "|---|---:|---:|---:|---:|",
        (f"| Structure probes, gated (5%) | {probe['count']} | {probe['passed']} | "
         f"{num(probe, 'geomean_pct')} | {size(probe['max_abs_pct'])} |"),
        (f"| Structure probes, report-only | {len(n.report)} | not gated | | "
         f"{size(max(real(r['abs_pct']) for r in n.report)) if n.report else '-'} |"),
        (f"| Training kernels (10% each, 5% geomean) | {train['count']} | {train['passed']} | "
         f"{num(train, 'geomean_pct')} | {size(train['max_abs_pct'])} |"),
        (f"| Held-out kernels (reported, no gate) | {held['count']} | not gated | "
         f"{num(held, 'geomean_pct')} | {size(held['max_abs_pct'])} |"),
        f"| Gemmini rows, `--rocket` before calibration (pass count only) | {gem['count']} | {n.before} | | |",
        (f"| Gemmini rows, calibrated model | {gem['count']} | {gem['passed']} | "
         f"{num(gem, 'geomean_pct')} | {size(gem['max_abs_pct'])} |"),
        "",
        (f"SE against bare metal from the aligned start: {n.parity['train']['passed']} of "
         f"{n.parity['train']['count']} training and {n.parity['held']['passed']} of "
         f"{n.parity['held']['count']} held-out kernels took the same number of cycles. Without the "
         f"alignment, over all {len(n.kernels['train']) + len(n.kernels['held'])} kernels, the largest "
         f"difference relative to the bare-metal count was {relative('all')}, and the largest in cycles "
         f"was {cycles(n.unaligned_cycles['unaligned'])} (`{n.unaligned_cycles['test']}`, "
         f"{num(n.unaligned_cycles, 'unaligned_pct')}). Over the {len(n.kernels['train'])} training "
         f"kernels alone the largest relative difference was {relative('train')}. Reported, not gated."),
        (f"The {n.ws_count} gated weight-stationary rows differ between SE and bare metal by at most "
         f"{n.ws_max} cycle{'' if n.ws_max == 1 else 's'}."),
        "",
        f"Rows with an error between {NEAR[0]}% and {NEAR[1]}% (held-out kernels are not listed):",
        "",
        *rows(n.near),
        "",
        "Ungated rows outside their tolerance:",
        "",
        *rows(n.outside),
        END,
    ]
    return "\n".join(lines)


def splice(readme: str, text: str) -> str:
    require(readme.count(BEGIN) == 1 and readme.count(END) == 1, "README render markers")
    head, rest = readme.split(BEGIN)
    _, tail = rest.split(END)
    return head + text + tail


WORDS = {w: str(i) for i, w in enumerate(("zero", "one", "two", "three", "four", "five", "six",
                                          "seven", "eight", "nine", "ten", "eleven", "twelve"))}


def figures(text: str, words: bool = True) -> list[str]:
    """Numeric tokens in order; `L2`, `Sv39` and `C12` are names, `95.75` and `.75` are one token."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.replace(r"\,", " ").replace(r"\times", " x "))
    if words:
        text = re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda m: WORDS[m[1].lower()], text, flags=re.IGNORECASE)
    return re.findall(r"(?<![A-Za-z\d.])(?:\d+(?:\.\d+)?|\.\d+)", text)


def authored(rows: list[dict[str, str]]) -> str:
    """Digest of all authored text: every TSV cell but `measured error`, and the two templates."""
    cells = [[r[f] for f in FIELDS if f != "measured error"] for r in rows]
    return gate.digest(gate.encode([cells, TABLE, TEMPLATE]).encode())


def unsourced(template: str) -> list[str]:
    """Digits of the paragraph template outside its slots that are not listed constants."""
    return sorted(set(figures(re.sub(r"<\w+>", " ", template), False)) - set(CONSTANTS))


def located(repo: Path, key: str, locators: list[str]) -> list[str]:
    """Each D range lies in its file and holds one of the row's anchors; each anchor is cited."""
    problems: list[str] = []
    cited: dict[str, list[str]] = {}
    for m in filter(None, map(LOCATOR.fullmatch, locators)):
        if m[1] != "D":
            continue
        anchors = ANCHORS.get((key, m[2]))
        if anchors is None or m[2] not in D_FILES:
            problems.append(f"{key}: {m[0]} names no D file with anchors")
            continue
        lines = (repo / D_FILES[m[2]]).read_text().splitlines()
        for part in m[3].split(","):
            first, _, last = part.partition("-")
            if not int(first) <= int(last or first) <= len(lines):
                problems.append(f"{key}: {m[0]} range {part} lies beyond the end of {D_FILES[m[2]]} "
                                f"({len(lines)} lines)")
                continue
            text = "\n".join(lines[int(first) - 1:int(last or first)])
            if not any(a in text for a in anchors):
                problems.append(f"{key}: {m[0]} range {part} contains none of {list(anchors)}")
            cited.setdefault(m[2], []).append(text)
    for (row, name), anchors in ANCHORS.items():
        missing = [a for a in anchors if row == key and not any(a in t for t in cited.get(name, []))]
        if missing:
            problems.append(f"{key}: no cited D/{name} range contains {missing}")
    return problems


def static(paper: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Table structure, gem5 defaults, sources and reviewed numbers. Independent of the seal."""
    problems: list[str] = []
    rows = gate.table((paper / "rocket_shape.tsv").read_text(), FIELDS)
    keys = [r["structure"].split(" ", 1)[0] for r in rows]
    if keys != list(KEYS):
        problems.append(f"rocket_shape.tsv must hold exactly C1-C18 in order, found {keys}")
        return rows, problems
    for key, row in zip(KEYS, rows, strict=True):
        for field in FIELDS:
            if not row[field].strip():
                problems.append(f"{key}: empty {field}")
        locators = [s.strip() for s in row["source:line"].split(";") if s.strip()]
        bad = [s for s in locators if not (m := LOCATOR.fullmatch(s)) or m[1] not in PREFIXES]
        if not locators or bad:
            problems.append(f"{key}: source:line missing or malformed {bad}")
        elif locators[0].split("/", 1)[0] not in DEFAULT_SOURCES:
            problems.append(f"{key}: the gem5 default has no gem5 source first")
        problems.extend(located(paper.parents[3], key, locators))
        if row["gem5 default"] != DEFAULTS[key][0]:
            problems.append(f"gem5 default {key}: expected {DEFAULTS[key][0]!r}, found {row['gem5 default']!r}")
        if row["approximation"].split(":", 1)[0] not in CLASSES:
            problems.append(f"{key}: approximation class not one of {list(CLASSES)}")
        loose = sorted(set(figures(" ".join(row[f] for f in SHORT))) -
                       set(figures(" ".join(row[f] for f in FIELDS[1:5]))))
        if loose:
            problems.append(f"{key}: table numbers absent from the row's long cells {loose}")
    if authored(rows) != AUTHORED:
        problems.append("rocket_shape.tsv or a template differs from the reviewed table (AUTHORED in render.py)")
    labels = re.findall(r"\\label\{([^}]*)\}", "".join(p.read_text() for p in sorted(paper.glob("*.tex"))))
    if labels.count(LABEL) != 1 or len(labels) != len(set(labels)):
        problems.append(f"labels must be unique with exactly one {LABEL}: {labels}")
    return rows, problems


def table_tex(rows: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for key, row in zip(KEYS, rows, strict=True):
        if key in GROUPS:
            lines.append(r"\midrule")
        cells = (row["table structure"], DEFAULTS[key][1], row["table RTL"], row["table mapping"],
                 CLASSES[row["approximation"].split(":", 1)[0]])
        lines.append(" & ".join(cells) + r" \\")
    return TABLE.replace("<rows>", "".join(line + "\n" for line in lines))


def outputs(paper: Path, n: Numbers, rows: list[dict[str, str]]) -> dict[Path, str]:
    for row in rows:
        row["measured error"] = measured(row["probe"], n)
    readme = paper.parent / "README.md"
    return {paper / "rocket_shape.tsv": gate.tsv(rows, FIELDS),
            paper / "rocket_shape.tex": table_tex(rows),
            paper / "section-3.1.tex": paragraph(values(n)),
            readme: splice(readme.read_text(), block(n))}


def documented(source: Path, e: Evidence) -> list[str]:
    """The Studio limits section lists one top-level item per limitation of the sealed profile,
    and the D profile is the file the sealed records were built from."""
    problems: list[str] = []
    profile = source.parents[2] / D_FILES["profile"]
    built = gate.digest(profile.read_bytes())
    if e.built != {built}:
        problems.append(f"{D_FILES['profile']} SHA-256 {built} is not the sealed P_sha256 {sorted(e.built)}")
    lines = (source.parents[2] / DOCS).read_text().splitlines()
    if lines.count(LIMITS) != 1:
        return [*problems, f"{DOCS}: expected one {LIMITS!r} heading"]
    start = lines.index(LIMITS) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("#")), len(lines))
    items = sum(line.startswith("- ") for line in lines[start:end])
    limits = len(gate.array(e.profile["limitations"]))
    if items != limits:
        problems.append(f"{DOCS} {LIMITS.lstrip('# ')} lists {items} items, the sealed profile has {limits} limitations")
    return problems


def check(source: Path, root: Path) -> list[str]:
    paper = source / "paper"
    e = Evidence(root, source)
    n = compute(e)
    rows, problems = static(paper)
    if problems:
        return problems
    problems.extend(documented(source, e))
    if loose := unsourced(TEMPLATE):
        problems.append(f"paragraph template numbers without a source {loose}")
    for path, text in outputs(paper, n, rows).items():
        if path.read_text() != text:
            problems.append(f"{path.name} differs from the sealed evidence; rerun render.py")
    for path in [*sorted(paper.iterdir()), source / "README.md"]:
        name = path.relative_to(source)
        if path.is_file() and path.suffix in (".tex", ".tsv", ".md") and TOKEN in path.read_text():
            problems.append(f"unresolved {TOKEN} in {name}")
        if path.is_file() and path.suffix in (".tex", ".tsv") and re.search(r"\bTBD\b", path.read_text()):
            problems.append(f"unresolved TBD in {name}")
    return problems


def dry(source: Path, root: Path, profile: Path | None) -> list[str]:
    """Recompute everything from the seal and render it in memory. Writes nothing.

    Refuses the first structural problem: keys, the 8 and 12 kernel rows, aligned and
    unaligned pairs, Gemmini and probe counts, the baseline count, and every probe the
    table names. Placeholders in the files are not a problem here.
    """
    paper = source / "paper"
    e = Evidence(root, source, profile)
    n = compute(e)
    rows, problems = static(paper)
    if not problems:
        _ = outputs(paper, n, rows)
        problems = documented(source, e)
    return problems[:1]


def render(source: Path, root: Path) -> list[str]:
    paper = source / "paper"
    n = compute(Evidence(root, source))
    rows, problems = static(paper)
    if problems:
        return problems
    for path, text in outputs(paper, n, rows).items():
        _ = path.write_text(text)
    return check(source, root)


# Self-test: synthetic seals on copies. Nothing here touches the repository or E.

def synthetic(source: Path, root: Path, tweak: Callable[[dict[str, Row], dict[str, Row], Row], None]) -> None:
    """Write a consistent seal for the probes the table names, then let `tweak` corrupt it."""
    records: dict[str, Row] = {}
    built = gate.digest((source.parents[2] / D_FILES["profile"]).read_bytes())
    training = [f"{base}_{size}" for base in ("ggml_vec_dot_q8_0_q8_0_generic", "ggml_vec_soft_max_f32",
                                                "memcpy", "quantize_row_q8_0_ref") for size in (896, 2048)]
    rows = gate.table((source / "paper/rocket_shape.tsv").read_text(), FIELDS)
    named = sorted({p for r in rows for p in probe_names(r["probe"]) if "/" not in p})
    report = {"cold_ld", "cold_sd", "l2_hit", "l2_miss", "mul0", "div_pos", "div_neg"}
    tests = named + [f"probe_{i:02}" for i in range(12)] + [f"early_{i:02}" for i in range(10)]
    ungated = report | {t for t in tests if t.startswith("early_")}

    def record(ref: str, cycles: int) -> str:
        records[ref] = {"cycles": cycles, "clock_hz": CLOCK_HZ}
        if ref.startswith("measure/candidate/"):
            records[ref]["P_sha256"] = built
        return ref

    def ratio_row(stage: str, base: str, t: str, metric: str, rtl: int, gem5: int, gated: bool,
                  tolerance: int = 5) -> Row:
        return dict(gate.ratio((t, metric, 0), rtl, gem5, gated, tolerance), split=stage,
                    record_ref=record(f"measure/{base}/{t}/{metric}/record.json", gem5),
                    rtl_ref=record(f"measure/rtl/all/rtl/{t}/{metric}/record.json", rtl), output_sha256=None)

    def spread(i: int, rtl: int) -> int:
        return rtl + rtl * ((i * 7) % 9 - 4) // 100

    probes = [ratio_row("probes", "candidate/dev/bm", t, "aggregate", 1000 + 10 * i,
                        1045 if i == 0 else spread(i, 1000 + 10 * i), t not in ungated)
              for i, t in enumerate(tests)]
    frozen: Row = {}  # the two step-28 first-touch probes, in their real record format
    for i, t in enumerate(("dram_first_ld", "dram_first_sd")):
        run = f"measure/candidate/dev/dram-first-v1/{t}/run.json"
        records[run] = {"cycles": 9900 + i, "P_sha256": built}
        records[run.removesuffix("run.json") + "config.json"] = {"system": {"clk_domain": {"clock": CLOCK_PS}}}
        frozen[t] = {"cycles": 9600 + i}
        probes.append(dict(gate.ratio((t, "aggregate", 0), 9600 + i, 9900 + i, True, 5), split="probes",
                           record_ref=run, rtl_ref=FIRST_TOUCH, output_sha256=None))
    train = [ratio_row("train", "candidate/dev/bm", training[i], "cycles", 20000 + i, spread(i, 20000 + i), True, 10)
             for i in range(8)]
    # 28 gated Gemmini rows; the first 21 are the weight-stationary rows of calib_micro.
    metrics = ["mvin_4", "ws_compute_4", *(f"m{i}" for i in range(2, 39))]
    gem = [ratio_row("gemmini", "candidate/gem-train/bm", "calib_micro" if i < 21 or i >= 28 else "matmul_os",
                     metric, 500 + i, 49 * (500 + i) // 67 if i == 30 else spread(i, 500 + i), i < 28)
           for i, metric in enumerate(metrics)]
    dev = [dict(r, split="gemmini-dev", record_ref=gate.string(r["record_ref"]).replace("gem-train", "dev"))
           for r in gem]
    for r in dev:
        records[gate.string(r["record_ref"])] = records[gate.string(r["record_ref"]).replace("/dev/", "/gem-train/")]
    held = [ratio_row("held", "candidate/held/bm", f"blind_{i}", "cycles", 30000 + i, spread(i + 3, 30000 + i), False)
            for i in range(12)]
    # The pre-calibration build passes 23 of the 28 gated Gemmini rows.
    old = [ratio_row("baseline", "old/dev/bm", gate.string(r["test"]), gate.string(r["metric"]), gate.integer(r["rtl"]),
                     gate.integer(r["rtl"]) * (1 if i < 23 else 2), True) for i, r in enumerate(gem[:28])]
    ws: list[Row] = []
    timed: dict[str, list[Row]] = {"bm": [], "se": []}
    for i, r in enumerate(gem[:21]):
        for mode, cycles in (("bm", 500 + i), ("se", 500 + i + (i % 3) - 1)):
            _ = record(f"measure/candidate/ws/{mode}/calib_micro/rows/calib_micro/{r['metric']}/0/record.json", cycles)
            timed[mode].append({"metric": r["metric"], "ordinal": 0, "ws_cycles": cycles, "both_cycles": cycles})
        ws.append({"test": "calib_micro", "metric": r["metric"], "ordinal": 0, "delta_cycles": (i % 3) - 1})

    def pairs(split: str, names: list[str], aligned: bool) -> list[Row]:
        out: list[Row] = []
        for i, t in enumerate(names):
            bm, se = 20000 + i, 20000 + i + (0 if aligned else (i * 37) % 300 - 150)
            group = f"align-{split}" if aligned else split
            sides = {side: {"cycles": c, "record_ref": record(f"measure/candidate/{group}/{side}/{t}/record.json", c)}
                     for side, c in (("bm", bm), ("se", se))}
            out.append({"test": t, "metric": "cycles", "ordinal": 0, **sides, "delta_cycles": se - bm})
        return out

    judgments: dict[str, Row] = {}
    for stage, rs in (("probes", probes), ("train", train), ("gemmini-dev", dev), ("gemmini", gem), ("held", held)):
        stats = gate.stats([r for r in rs if r["gate"] is True] if stage != "held" else rs)
        judgments[stage] = dict(stats, stage=stage, exit=0, rows=rs, inputs={}, artifacts={})
    for stage in ("gemmini-dev", "gemmini"):
        judgments[stage].update(B0=23, lost=[])
    judgments["gemmini"]["ws_delta_cycles"] = ws
    artifacts = {"judged/gemmini/ws.jsonl": "".join(gate.encode({"test": "calib_micro", "mode": mode,
                                                                 "timed_rows": rs}) + "\n" for mode, rs in timed.items())}
    judgments["gemmini"]["artifacts"] = {"ws.jsonl": gate.digest(artifacts["judged/gemmini/ws.jsonl"].encode())}
    for split, names in (("train", [training[i] for i in range(8)]), ("held", [f"blind_{i}" for i in range(12)])):
        aligned, natural = pairs(split, names, True), pairs(split, names, False)
        name = f"unaligned-{split}.jsonl"
        text = "".join(gate.encode(p) + "\n" for p in natural)
        artifacts[f"judged/parity-{split}/{name}"] = text
        judgments[f"parity-{split}"] = {
            "stage": f"parity-{split}", "exit": 0, "count": len(aligned),
            "passed": sum(p["delta_cycles"] == 0 for p in aligned), "ok": True, "rows": aligned, "inputs": {},
            "artifacts": {name: gate.digest(text.encode())},
            "unaligned_delta_cycles": [{f: p[f] for f in (*gate.KEY, "delta_cycles")} for p in natural]}
    profile: Row = {"schema": 1, "profile": "calibrated-rocket-v2", "upstream": "synthetic",
                    "hardware": {"cpu.clock": "1GHz", "cpu.cores": 1, "mode": "se"},
                    "limitations": gate.decode((PAPER.parent / "rocket-v2.json").read_bytes())["limitations"],
                    "ws_delta_cycles": ws,
                    "held_max_abs_pct": judgments["held"]["max_abs_pct"]}
    records["judged/baseline/result.json"] = {"B0": 23, "stage": "baseline", "exit": 0, "rows": old,
                                              "passes": [[r["test"], r["metric"], 0] for r in old[:23]]}
    tweak(records, judgments, profile)
    baseline = records["judged/baseline/result.json"]
    baseline["inputs"] = {gate.string(r[f]): gate.digest((gate.encode(records[gate.string(r[f])]) + "\n").encode())
                          for r in old for f in ("record_ref", "rtl_ref")}
    worst = largest([gate.obj(r) for r in gate.array(judgments["held"]["rows"])])
    residual = gate.integer(worst["gem5"]) - gate.integer(worst["rtl"])
    parts = [("D$: state", residual - 8), ("\ubcf5\uadc0: one", 4), ("\ubcf5\uadc0: two", 3), ("\uadf8 \ubc16", -2),
             ("\ub098\uba38\uc9c0", 3), (TOTAL, residual)]
    artifacts[REPORT] = (f"# synthetic\n\n### blind: {residual:+d} (gem5 {worst['gem5']}, RTL {worst['rtl']})\n\n"
                         "| part | cycles | label |\n|---|---:|---|\n" +
                         "".join(f"| {p} | **{v:+d}** |  |\n".replace("-", "\u2212") for p, v in parts) + "\n")
    artifacts[MECHANISM] = "# synthetic mechanism\n"
    readme = source / "README.md"
    for ref in (REPORT, MECHANISM):
        new = gate.digest(artifacts[ref].encode())
        _ = readme.write_text(cited(ref).sub(lambda m, new=new: m[0].replace(m[1], new), readme.read_text()))
    for ref, row in records.items():
        (root / ref).parent.mkdir(parents=True, exist_ok=True)
        _ = (root / ref).write_text(gate.encode(row) + "\n")
    reference = gate.encode(frozen) + "\n"
    _ = (source / FIRST_TOUCH[2:]).write_text(reference)
    digest = {ref: gate.digest((root / ref).read_bytes()) for ref in records}
    digest[FIRST_TOUCH] = gate.digest(reference.encode())
    for stage, result in judgments.items():
        refs = [gate.string(gate.obj(r)[f]) for r in gate.array(result["rows"]) for f in ("rtl_ref",) if f in gate.obj(r)]
        result["inputs"] = {ref: digest[ref] for ref in refs}
    judgments["gemmini"]["inputs"] = dict(gate.obj(judgments["gemmini"]["inputs"]), **{
        "judged/baseline/result.json": digest["judged/baseline/result.json"]})
    for ref, text in artifacts.items():
        (root / ref).parent.mkdir(parents=True, exist_ok=True)
        _ = (root / ref).write_text(text)
    evidence = {ref: h for ref, h in digest.items() if ref.startswith("measure/candidate/")}
    profile["gates"] = {v: {f: r[f] for f in ("count", "passed", "exit")} for v, r in judgments.items()}
    profile["qualified"] = [{"gitlink": "0" * 40, "model_content_id": "m", "fast_sha256": "f" * 64,
                             "evidence_sha256": gate.digest(gate.encode(evidence).encode())}]
    text = gate.encode({"profile": profile, "evidence": evidence, "judgments": judgments}) + "\n"
    (root / "sealed").mkdir(parents=True, exist_ok=True)
    _ = (root / "sealed/summary.json").write_text(text)
    checks = {"sealed/summary.json": gate.digest(text.encode()), **evidence}
    _ = (root / "sealed/checksums.sha256").write_text("".join(f"{h}  {root / ref}\n" for ref, h in sorted(checks.items())))
    _ = (source / "rocket-v2.json").write_text(gate.encode(profile) + "\n")


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    require(old in text, f"self-test edit target missing in {path.name}: {old!r}")
    _ = path.write_text(text.replace(old, new, 1))


def append(path: Path, text: str) -> None:
    _ = path.write_text(path.read_text() + text)


def self_test() -> int:
    def nothing(records: dict[str, Row], judgments: dict[str, Row], profile: Row) -> None:
        pass

    def slow_row(records: dict[str, Row], judgments: dict[str, Row], profile: Row) -> None:
        ref = gate.string(gate.obj(gate.array(judgments["probes"]["rows"])[3])["rtl_ref"])
        records[ref]["clock_hz"] = 500_000_000

    def slow_first_touch(records: dict[str, Row], judgments: dict[str, Row], profile: Row) -> None:
        config = records["measure/candidate/dev/dram-first-v1/dram_first_ld/config.json"]
        gate.obj(gate.obj(config["system"])["clk_domain"])["clock"] = [2000]

    def slow_profile(records: dict[str, Row], judgments: dict[str, Row], profile: Row) -> None:
        gate.obj(profile["hardware"])["cpu.clock"] = "500MHz"

    def drop_row(records: dict[str, Row], judgments: dict[str, Row], profile: Row) -> None:
        rows = gate.array(judgments["probes"]["rows"])
        _ = rows.pop(next(i for i, r in enumerate(rows) if gate.obj(r)["gate"] is True))

    def drop_held(records: dict[str, Row], judgments: dict[str, Row], profile: Row) -> None:
        held = judgments["held"]
        rows = [gate.obj(r) for r in gate.array(held["rows"])][1:]
        held.update(gate.stats(rows), rows=rows)
        profile["held_max_abs_pct"] = held["max_abs_pct"]

    def alter_held(records: dict[str, Row], judgments: dict[str, Row], profile: Row) -> None:
        row = gate.obj(gate.array(judgments["held"]["rows"])[3])
        row["gem5"] = gate.integer(row["gem5"]) + 1

    def drop_pair(records: dict[str, Row], judgments: dict[str, Row], profile: Row) -> None:
        parity = judgments["parity-held"]
        rows = gate.array(parity["rows"])[1:]
        parity.update(rows=rows, count=len(rows), passed=len(rows))

    def baseline_pass(records: dict[str, Row], judgments: dict[str, Row], profile: Row) -> None:
        """The sealed pass list names a failing row: its length says 24, the rows 23."""
        baseline = records["judged/baseline/result.json"]
        gate.array(baseline["passes"]).append(["matmul_os", "m25", 0])
        baseline["B0"] = 24
        for stage in ("gemmini-dev", "gemmini"):
            judgments[stage]["B0"] = 24

    def ws_delta(records: dict[str, Row], judgments: dict[str, Row], profile: Row) -> None:
        """The seal and the profile agree on a WS delta that the records do not give."""
        gate.obj(gate.array(judgments["gemmini"]["ws_delta_cycles"])[0])["delta_cycles"] = 5

    def tsv(c: Path) -> Path:
        return c / "paper/rocket_shape.tsv"

    def tex(c: Path) -> Path:
        return c / "paper/rocket_shape.tex"

    def section(c: Path) -> Path:
        return c / "paper/section-3.1.tex"

    def drop_line(path: Path, prefix: str) -> None:
        lines = path.read_text().splitlines(keepends=True)
        _ = path.write_text("".join(line for line in lines if not line.startswith(prefix)))

    def drop_source(path: Path, key: str) -> None:
        rows = gate.table(path.read_text(), FIELDS)
        for row in rows:
            if row["structure"].startswith(key + " "):
                row["source:line"] = ""
        _ = path.write_text(gate.tsv(rows, FIELDS))

    def first_record(e: Path) -> None:
        summary = gate.decode((e / "sealed/summary.json").read_bytes())
        ref = gate.obj(gate.array(gate.obj(gate.obj(summary["judgments"])["train"])["rows"])[0])["record_ref"]
        (e / gate.string(ref)).unlink()

    faults: list[tuple[str, Callable[[dict[str, Row], dict[str, Row], Row], None],
                       Callable[[Path, Path], None], str]] = [
        ("L1D default 16 KiB in the TSV", nothing,
         lambda c, e: edit(tsv(c), "C12 L1 data cache\t64 KiB", "C12 L1 data cache\t16 KiB"), "gem5 default C12"),
        ("L1D default 16 KiB in the table", nothing,
         lambda c, e: edit(tex(c), r"64\,KiB, 2-way", r"16\,KiB, 2-way"), "rocket_shape.tex differs"),
        ("6 instead of 28 BTB ways in the table", nothing,
         lambda c, e: edit(tex(c), "& 28 ways; 6 page slots &", "& 6 ways; 6 page slots &"), "rocket_shape.tex differs"),
        ("74 instead of 2 cycles in the table note", nothing,
         lambda c, e: edit(tex(c), "2 cycles for data", "74 cycles for data"), "rocket_shape.tex differs"),
        ("287 BTB entries in a long TSV cell", nothing,
         lambda c, e: edit(tsv(c), "Search 28 entries", "Search 287 entries"), "differs from the reviewed table"),
        ("6 BTB ways in a short TSV cell", nothing,
         lambda c, e: edit(tsv(c), "\t28 ways; 6 page slots\t", "\t6 ways; 6 page slots\t"),
         "differs from the reviewed table"),
        ("number without a leading digit in a short TSV cell", nothing,
         lambda c, e: edit(tsv(c), "\t28 ways; 6 page slots\t", "\t28 ways; 6 page slots; .75 cycles\t"),
         "differs from the reviewed table"),
        ("sign added in a short TSV cell", nothing,
         lambda c, e: edit(tsv(c), "\t28 ways; 6 page slots\t", "\t28 ways; -6 page slots\t"),
         "differs from the reviewed table"),
        ("profile locator beyond the end of the file", nothing,
         lambda c, e: edit(tsv(c), "D/profile:527-538", "D/profile:99999"), "beyond the end"),
        ("profile locator without the row's constants", nothing,
         lambda c, e: edit(tsv(c), "D/profile:435-436", "D/profile:425-426"), "contains none of"),
        ("profile source other than the sealed one", nothing,
         lambda c, e: append(c.parents[2] / D_FILES["profile"], "# edited\n"), "is not the sealed P_sha256"),
        ("500 MHz RTL row mixed in", slow_row, lambda c, e: None, "not 1 GHz"),
        ("500 MHz profile", slow_profile, lambda c, e: None, "1GHz SE profile"),
        ("500 MHz first-touch run", slow_first_touch, lambda c, e: None, "not 1 GHz"),
        ("changed first-touch reference", nothing,
         lambda c, e: edit(c / FIRST_TOUCH[2:], '"cycles":9600', '"cycles":9601'),
         f"changed record {FIRST_TOUCH}"),
        ("deleted table row", nothing, lambda c, e: drop_line(tsv(c), "C7 "), "exactly C1-C18"),
        ("deleted evidence row", drop_row, lambda c, e: None, "probes: count"),
        ("deleted source locator", nothing, lambda c, e: drop_source(tsv(c), "C9"), "C9: empty source:line"),
        ("deleted source record", nothing, lambda c, e: first_record(e), "missing record"),
        ("tampered summary", nothing, lambda c, e: edit(e / "sealed/summary.json", '"upstream":"synthetic"',
                                                         '"upstream":"edited"'), "checksums"),
        ("duplicate label", nothing,
         lambda c, e: edit(section(c), "The 1", r"\label{tab:rocket_shape}The 1"), "labels must be unique"),
        ("unresolved token", nothing,
         lambda c, e: edit(c / "README.md", "# ", f"{TOKEN}\n# "), f"unresolved {TOKEN} in README.md"),
        ("unresolved token in the TSV", nothing,
         lambda c, e: edit(tsv(c), "\tU/BaseMinorCPU.py:324", f" {TOKEN}\tU/BaseMinorCPU.py:324"),
         f"unresolved {TOKEN} in paper/rocket_shape.tsv"),
        ("number added to the paragraph", nothing,
         lambda c, e: edit(section(c), "(TPOT).", "(TPOT) within 7\\%."), "section-3.1.tex differs"),
        ("changed number", nothing,
         lambda c, e: edit(section(c), "training kernels", "training kernels, 3 of them,"),
         "section-3.1.tex differs"),
        ("missing residual report", nothing, lambda c, e: (e / REPORT).unlink(), "missing residual report"),
        ("altered residual report", nothing, lambda c, e: edit(e / REPORT, "# synthetic", "# edited"),
         f"{REPORT} differs from the digest"),
        ("missing mechanism report", nothing, lambda c, e: (e / MECHANISM).unlink(),
         f"missing residual report {MECHANISM}"),
        ("altered mechanism report", nothing, lambda c, e: append(e / MECHANISM, "edited\n"),
         f"{MECHANISM} differs from the digest"),
        ("baseline pass list longer than its passing rows", baseline_pass, lambda c, e: None,
         "B0 differs from the baseline rows"),
        ("WS delta not given by its records", ws_delta, lambda c, e: None, "WS deltas differ from their records"),
        ("deleted held-out row", drop_held, lambda c, e: None, "held: 11 kernels, expected 12"),
        ("altered held-out row", alter_held, lambda c, e: None, "held: row ('blind_3'"),
        ("deleted held-out SE pair", drop_pair, lambda c, e: None, "held: kernels differ"),
        ("altered held-out row in the README", nothing,
         lambda c, e: edit(c / "README.md", "| `blind_3` | 30003 |", "| `blind_3` | 30004 |"),
         "README.md differs"),
        ("deleted limitation in the Studio docs", nothing,
         lambda c, e: edit(c.parents[2] / DOCS, "- Power and energy are not validated against RTL.\n", ""),
         "lists 9 items, the sealed profile has 10 limitations"),
        ("no seal", nothing, lambda c, e: (e / "sealed/summary.json").unlink(), "no seal"),
    ]
    # Literal digits in the paragraph template are refused before any interpolation.
    literals = [("decimal in the paragraph template", "95.75"), ("integer prefix in the paragraph template", "95"),
                ("decimal without a leading digit in the paragraph template", ".75")]
    failures = 0
    for name, digits in literals:
        found = unsourced(TEMPLATE.replace("<cache_part>", digits))
        ok = found == [digits]
        failures += not ok
        print(f"{'ok' if ok else 'FAIL'}: {name}: {found or 'accepted'}")
    with tempfile.TemporaryDirectory() as tmp:
        for name, tweak, damage in [("valid seal", nothing, lambda c, e: None)] + [f[:3] for f in faults]:
            case = Path(tmp) / re.sub(r"\W+", "-", name)
            source, root = case / "workloads/gemmini-tests/calibration", case / "evidence"
            (source / "paper").mkdir(parents=True)
            for file in (DOCS, *D_FILES.values()):
                (case / file).parent.mkdir(parents=True, exist_ok=True)
                _ = shutil.copy(PAPER.parents[3] / file, case / file)
            for file in ("rocket_shape.tsv", "rocket_shape.tex", "section-3.1.tex", "README.md"):
                _ = shutil.copy(PAPER / file, source / "paper" / file)
            _ = shutil.copy(PAPER.parent / "README.md", source / "README.md")
            synthetic(source, root, tweak)
            try:
                problems = dry(source, root, None) or render(source, root)
                damage(source, root)
                problems = check(source, root)
            except (ValueError, KeyError, TypeError, OSError, Unsealed) as e:
                problems = [str(e)]
            expected = next((f[3] for f in faults if f[0] == name), None)
            if expected is None:
                ok = not problems
            else:
                ok = any(expected in p for p in problems)
            failures += not ok
            print(f"{'ok' if ok else 'FAIL'}: {name}: {'; '.join(problems) or 'accepted'}")
    total = len(faults) + 1 + len(literals)
    print(f"self-test: {total - failures} of {total} cases behaved as required")
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Render the Rocket table and numbers from the seal.")
    _ = parser.add_argument("--evidence", type=Path, help="rocket-cpu-calibration evidence root")
    _ = parser.add_argument("--check", action="store_true", help="compare instead of writing")
    _ = parser.add_argument("--self-test", action="store_true", help="refuse faults on synthetic copies")
    _ = parser.add_argument("--dry", action="store_true",
                            help="compute and render in memory only; print ok or the first problem")
    _ = parser.add_argument("--profile", type=Path,
                            help="with --dry: public profile to compare (default ../rocket-v2.json)")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.evidence is None:
        parser.error("--evidence is required")
    if args.profile and not args.dry:
        parser.error("--profile requires --dry")
    try:
        if args.dry:
            problems = dry(PAPER.parent, args.evidence.resolve(), args.profile)
        else:
            problems = (check if args.check else render)(PAPER.parent, args.evidence.resolve())
    except Unsealed as e:
        print(e, file=sys.stdout if args.dry else sys.stderr)
        return 2
    except (ValueError, KeyError, TypeError, OSError) as e:
        print(f"refused: {e}", file=sys.stdout if args.dry else sys.stderr)
        return 1
    if args.dry:
        print(problems[0] if problems else "ok")
        return 1 if problems else 0
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
