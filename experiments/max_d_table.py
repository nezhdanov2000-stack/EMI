"""
How many columns the certified family needs: certified coverage on all rows
when the family is limited to cells of at most D columns, for D = 1, 2, ...

For every configuration of the paper set with `selection="certified"`
(`compare_baselines.CONFIGS`; each with its own tau and size floor m), and
for D = 1, 2, ... in turn:

  T_D    the number of distinct row sets among the occupied cells of every
         UNCOARSENED partition of at most D columns (the candidates of the
         free rules, `vsf.free_rules.rule_candidates`), computed from the
         feature columns only;
  cov_D  the share of the positives in the union of every such cell with
         n >= m and k >= the heterogeneous certificate's count at alpha / T_D
         (`vsf.free_rules.certification_threshold`). No budget, no held-out
         fold: an upper bound for any selection from this family.

Distinct row sets are identified by two independent 64-bit random sums over
their rows (a collision changes T by one with probability below 1e-20 per
pair; the count is checked against the exact enumeration of
`vsf.free_rules.rule_candidates` with `--check`).

Stopping, fixed before the run and not read from the target:

  proven   the largest cell of exactly D columns has fewer rows than
           n_pure(T_D), the smallest pure cell the certificate accepts at
           alpha / T_D. Every cell of D' >= D columns lies inside a cell of
           D columns and T_{D'} >= T_D, so no cell of D or more columns is
           certified at any D' >= D: coverage cannot grow past cov_{D-1}.
  cost     C(M, D) * N exceeds COST_CAP row-operations for the next D.
  all      D = M.
  full     cov_D = 100 %: more columns cannot raise it.
  cells    T_D exceeds CELL_CAP distinct row sets (memory), checked after D.

The cutoff is computed for every D that is run, so a configuration stopped
by cost says how far it is from the proof.

    python experiments/max_d_table.py                     # every certified configuration
    python experiments/max_d_table.py --only titanic,hmda
    python experiments/max_d_table.py --check titanic     # T_D against the exact enumeration, D <= 3

Writes experiments/results/max_d_table.csv (one row per configuration and D)
and, with --tex, paper/tables/max_d_table.tex.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_baselines import CONFIGS, Config  # noqa: E402
from datasets import load_dataset  # noqa: E402
from n_min_table import _pure_n_min  # noqa: E402
from vsf.avr import _prepare_search  # noqa: E402
from vsf.centers import CenterSpec  # noqa: E402
from vsf.free_rules import certification_threshold, rule_candidates  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
OUT_CSV = RESULTS / "max_d_table.csv"
OUT_TEX = Path(__file__).resolve().parents[1] / "paper" / "tables" / "max_d_table.tex"
ALPHA = 0.05
#: Largest C(M, D) * N computed for one D (row-operations of the enumeration).
COST_CAP = 1.0e10
#: Largest T kept in memory (two uint64 per distinct row set).
CELL_CAP = 100_000_000
SEED = 20261130

FIELDS = (
    "dataset", "positive", "tau", "m", "n_rows", "n_features", "n_positive", "D",
    "T", "n_pure", "max_cell_D", "proven_stop", "coverage", "certified_cells", "seconds",
)


@dataclass
class DimensionCells:
    """Per-combination summaries of the cells of exactly D columns."""

    combos: List[Tuple[int, ...]]
    max_n: np.ndarray          # largest cell of each combination
    hashes: np.ndarray         # (n_cells, 2) uint64, distinct within this D
    max_cell: int


def prepared(cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    frame, entry = load_dataset(cfg.dataset)
    X = frame[[c for c in frame.columns if c != entry.target]].values
    Z = frame[entry.target].values
    prep = _prepare_search(X, Z, None, cfg.positive, CenterSpec(tau=cfg.tau, min_samples=cfg.min_samples),
                           "presence")
    if prep is None:
        raise ValueError(f"{cfg.dataset}: no feature columns")
    factory, z, _names = prep
    return factory._raw.astype(np.int64, copy=False), z.astype(np.int64)


def _radix(X: np.ndarray) -> np.ndarray:
    return (X.max(axis=0) + 1).astype(np.int64)


def _cells(X: np.ndarray, radix: np.ndarray, combo: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(order, starts, ends) of the occupied cells of `combo`, rows sorted by cell."""
    flat = np.zeros(X.shape[0], dtype=np.int64)
    for j in combo:
        flat = flat * radix[j] + X[:, j]
    order = np.argsort(flat, kind="stable")
    fs = flat[order]
    starts = np.flatnonzero(np.concatenate(([True], fs[1:] != fs[:-1])))
    ends = np.concatenate((starts[1:], [fs.size]))
    return order, starts, ends


def enumerate_dimension(X: np.ndarray, radix: np.ndarray, d: int, R: np.ndarray) -> DimensionCells:
    combos = list(combinations(range(X.shape[1]), d))
    max_n = np.zeros(len(combos), dtype=np.int64)
    chunks: List[np.ndarray] = []
    for i, combo in enumerate(combos):
        order, starts, ends = _cells(X, radix, combo)
        sizes = ends - starts
        max_n[i] = int(sizes.max())
        h = np.stack([np.add.reduceat(R[order, 0], starts), np.add.reduceat(R[order, 1], starts)], axis=1)
        chunks.append(h)
        if len(chunks) >= 4096:
            chunks = [np.unique(np.concatenate(chunks), axis=0)]
    hashes = np.unique(np.concatenate(chunks), axis=0) if chunks else np.zeros((0, 2), dtype=np.uint64)
    return DimensionCells(combos, max_n, hashes, int(max_n.max()) if combos else 0)


def certified_coverage(
    X: np.ndarray, radix: np.ndarray, z: np.ndarray, dims: Sequence[DimensionCells],
    tau: float, m: int, T: int,
) -> Tuple[float, int, int]:
    """(coverage of the positives, certified distinct row sets, n_pure) at alpha / T over `dims`."""
    level = ALPHA / T
    n_pure = _pure_n_min(tau, level)
    thr = certification_threshold(X.shape[0], tau, level)
    covered = np.zeros(X.shape[0], dtype=bool)
    seen: set = set()
    floor = max(n_pure, max(1, m))
    for cells in dims:
        for combo, mx in zip(cells.combos, cells.max_n.tolist()):
            if mx < floor:
                continue
            order, starts, ends = _cells(X, radix, combo)
            sizes = ends - starts
            k = np.add.reduceat(z[order], starts)
            ok = np.flatnonzero((sizes >= floor) & (k >= thr[sizes]))
            for c in ok.tolist():
                rows = order[starts[c]:ends[c]]
                covered[rows] = True
                seen.add(rows.tobytes())
    n_pos = int(z.sum())
    cov = float(z[covered].sum()) / n_pos if n_pos else float("nan")
    return cov, len(seen), n_pure


def run_config(cfg: Config, max_dim: Optional[int], log: bool = True) -> List[Dict[str, object]]:
    X, z = prepared(cfg)
    n, M = X.shape
    radix = _radix(X)
    R = np.random.default_rng(SEED).integers(0, np.iinfo(np.uint64).max, size=(n, 2), dtype=np.uint64,
                                             endpoint=True)
    dims: List[DimensionCells] = []
    union = np.zeros((0, 2), dtype=np.uint64)
    rows: List[Dict[str, object]] = []
    top = M if max_dim is None else min(M, max_dim)
    for d in range(1, top + 1):
        if math.comb(M, d) * n > COST_CAP:
            if log:
                print(f"  stop at D={d}: cost C({M},{d})*{n} = {math.comb(M, d) * n:.2e} > {COST_CAP:.0e}",
                      flush=True)
            if rows:
                rows[-1]["proven_stop"] = rows[-1]["proven_stop"] or "cost"
            break
        t0 = time.perf_counter()
        cells = enumerate_dimension(X, radix, d, R)
        dims.append(cells)
        union = np.unique(np.concatenate([union, cells.hashes]), axis=0)
        T = int(union.shape[0])
        cov, n_cert, n_pure = certified_coverage(X, radix, z, dims, cfg.tau, cfg.min_samples, T)
        proven = cells.max_cell < max(n_pure, cfg.min_samples)
        row = {
            "dataset": cfg.dataset, "positive": cfg.positive, "tau": cfg.tau, "m": cfg.min_samples,
            "n_rows": n, "n_features": M, "n_positive": int(z.sum()), "D": d, "T": T, "n_pure": n_pure,
            "max_cell_D": cells.max_cell, "proven_stop": "proven" if proven else "",
            "coverage": round(cov, 6), "certified_cells": n_cert, "seconds": round(time.perf_counter() - t0, 2),
        }
        rows.append(row)
        if log:
            print(f"  D={d}: T={T} n_pure={n_pure} largest cell={cells.max_cell} "
                  f"coverage={100 * cov:.1f}% certified={n_cert} ({row['seconds']} s)"
                  + ("  -> no cell of >= D columns can be certified" if proven else ""), flush=True)
        if proven:
            break
        if d == M:
            row["proven_stop"] = "all"
        elif cov >= 1.0:
            row["proven_stop"] = "full"
            break
        elif T > CELL_CAP:
            row["proven_stop"] = "cells"
            break
    return rows


def check(dataset: str, max_dim: int = 3) -> int:
    """T_D of the hashing against `rule_candidates(qualify=False)`, which keys row sets exactly."""
    cfg = next(c for c in CONFIGS if c.dataset == dataset)
    X, z = prepared(cfg)
    rows = run_config(cfg, max_dim, log=False)
    bad = 0
    for r in rows:
        exact = len(rule_candidates(X, z, cfg.tau, 1, int(r["D"]), None, qualify=False))
        status = "ok" if exact == r["T"] else "MISMATCH"
        bad += status != "ok"
        print(f"{dataset} D={r['D']}: hashed T={r['T']} exact T={exact} {status}")
    return 1 if bad else 0


def write_tex(rows: List[Dict[str, object]], path: Path) -> None:
    by_cfg: Dict[Tuple[str, str, float], List[Dict[str, object]]] = {}
    for r in rows:
        by_cfg.setdefault((str(r["dataset"]), str(r["positive"]), float(r["tau"])), []).append(r)
    max_cols = max(int(r["D"]) for r in rows)
    shown = min(max_cols, 6)
    lines = ["\\begin{tabular}{l" + "r" * shown + "l}", "\\toprule",
             "configuration & " + " & ".join(f"$D\\le{d}$" for d in range(1, shown + 1)) + " & stop\\\\",
             "\\midrule"]
    for (ds, pos, tau), rs in by_cfg.items():
        if max(float(r["coverage"]) for r in rs) <= 0:
            continue
        cov = {int(r["D"]): 100 * float(r["coverage"]) for r in rs}
        cells = [f"{cov[d]:.1f}" if d in cov else "" for d in range(1, shown + 1)]
        last = rs[-1]
        stop = {"proven": f"proven at $D={last['D']}$", "cost": f"cost after $D={last['D']}$",
                "all": "all columns", "full": "100\\,\\%", "cells": f"memory after $D={last['D']}$"}.get(str(last["proven_stop"]), "")
        name = f"{ds} ({pos}, $\\tau={tau:g}$)".replace("_", "\\_")
        lines.append(f"{name} & " + " & ".join(cells) + f" & {stop}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=None, help="comma-separated dataset names")
    ap.add_argument("--max-d", type=int, default=None, help="largest D (default: until a stop rule)")
    ap.add_argument("--check", default=None, metavar="DATASET")
    ap.add_argument("--tex", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT_CSV)
    args = ap.parse_args()
    if args.check:
        return check(args.check)
    cfgs = [c for c in CONFIGS if c.selection == "certified"]
    if args.only:
        wanted = set(args.only.split(","))
        cfgs = [c for c in cfgs if c.dataset in wanted]
    done: Dict[Tuple[str, str, float], List[Dict[str, object]]] = {}
    if args.out.exists():
        with args.out.open(newline="") as fh:
            for r in csv.DictReader(fh):
                done.setdefault((r["dataset"], r["positive"], float(r["tau"])), []).append(r)
    for cfg in cfgs:
        key = (cfg.dataset, cfg.positive, cfg.tau)
        if key in done and args.max_d is None:
            print(f"{cfg.dataset} {cfg.positive} tau={cfg.tau}: in {args.out.name}, skipped", flush=True)
            continue
        print(f"{cfg.dataset} {cfg.positive} tau={cfg.tau} m={cfg.min_samples}", flush=True)
        done[key] = run_config(cfg, args.max_d)
        all_rows = [r for rs in done.values() for r in rs]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(all_rows)
    if args.tex:
        write_tex([r for rs in done.values() for r in rs], OUT_TEX)
        print(f"wrote {OUT_TEX}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
