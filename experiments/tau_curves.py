"""
Certified coverage as a function of the purity floor, and the share of it
that the aggregate cells of one partition hold.

The guarantee of the family certificate is simultaneous in tau (Theorem 1):
T, the family of the search over d <= max_d, is computed from the feature
columns alone, so one alpha / T serves every floor. This script reads the
certificate as a curve. For every (dataset, target value) of the paper set
that has a certified configuration (its size floor m and max_d), on ALL rows
(a certified cell is a statement about the rows it was certified on; there is
no held-out fold), and for every tau of TAUS:

  union         share of the positives in the union of every certified free
                cell of <= max_d conditions (no budget): what any selection
                from the family can reach;
  union_tarone  the same at alpha / K, K Tarone's number of testable row sets
                at the lowest floor TAU0 (`n_min_table.tarone_family`). K is
                valid for every tau >= TAU0 and TAU0 is fixed here, before
                the run, without the target; the gap union_tarone - union is
                what the right to choose the floor after the data costs;
  rules_disjoint  free disjoint rules under the budget B (`baselines.select_rules`);
  full_grid     the best single schema, every axis fixed (`baselines.select_vsf`);
  partial_d     the best single schema of at most d columns with partial
                centres (`baselines.select_vsf_partial`, max_d = d), for
                d = 1 .. max_d, all at the SAME alpha / T (the family of
                max_d), so only the partition varies.

Shares of interest (computed in the summary, not stored): partial_d / union
and partial_d / rules_disjoint as functions of tau and d.

    python experiments/tau_curves.py                       # every target, default floors
    python experiments/tau_curves.py --only titanic,hmda
    python experiments/tau_curves.py --summary             # print shares from the csv

Restartable: a (dataset, positive, tau) already in the csv is skipped.
Writes experiments/results/tau_curves.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines import select_rules, select_vsf, select_vsf_partial  # noqa: E402
from compare_baselines import CONFIGS, Config  # noqa: E402
from datasets import load_dataset  # noqa: E402
from n_min_table import tarone_family  # noqa: E402
from vsf.avr import _CandidateFactory, _prepare_search, family_cell_count  # noqa: E402
from vsf.centers import CenterSpec  # noqa: E402
from vsf.free_rules import certification_threshold, rule_candidates  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
OUT_CSV = RESULTS / "tau_curves.csv"
ALPHA = 0.05
#: Floors of the curve and Tarone's lowest floor, fixed before the run.
TAUS: Tuple[float, ...] = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
TAU0 = 0.5
BUDGET = 32

FIELDS = (
    "dataset", "positive", "m", "max_d", "n_rows", "n_positive", "base_rate", "T", "K_tarone", "tau0",
    "tau", "method", "d", "coverage", "groups", "conditions", "seconds",
)


def targets() -> List[Config]:
    """One certified configuration per (dataset, target value) of the paper set."""
    seen: Dict[Tuple[str, str], Config] = {}
    for c in CONFIGS:
        if c.selection == "certified":
            seen.setdefault((c.dataset, c.positive), c)
    return list(seen.values())


def load(cfg: Config) -> Tuple[_CandidateFactory, np.ndarray, List[str]]:
    frame, entry = load_dataset(cfg.dataset)
    X = frame[[c for c in frame.columns if c != entry.target]].values
    Z = frame[entry.target].values
    # tau of the spec only gates the base-rate check; the curve checks each tau itself
    prep = _prepare_search(X, Z, None, cfg.positive, CenterSpec(tau=0.999, min_samples=cfg.min_samples),
                           "presence")
    if prep is None:
        raise ValueError(f"{cfg.dataset}: no feature columns")
    return prep


def union_coverage(X_all: np.ndarray, z: np.ndarray, tau: float, m: int, max_d: int,
                   thr: np.ndarray) -> Tuple[float, int]:
    cands = rule_candidates(X_all, z, tau, m, max_d, thr)
    covered = np.zeros(z.shape[0], dtype=bool)
    for c in cands:
        covered[c.positives] = True
    return float(covered.sum()) / max(1, int(z.sum())), len(cands)


def run_target(cfg: Config, writer: "csv.DictWriter[str]", done: set, fh) -> None:
    factory, z, names = load(cfg)
    z = z.astype(np.int64)
    X_all = factory._raw.astype(np.int64, copy=False)
    n = int(z.shape[0])
    n_pos = int(z.sum())
    max_d = min(cfg.max_d, factory.n_features)
    t0 = time.perf_counter()
    T = family_cell_count(factory, max_d)
    sizes = _CandidateFactory(factory._raw, factory.bin_counts, factory.n_samples,
                              ordered=factory.ordered).family_cell_sizes(max_d)
    K, _ = tarone_family(np.asarray(sizes), TAU0, ALPHA)
    print(f"{cfg.dataset} {cfg.positive}: N={n} P={n_pos} T={T} K(tau0={TAU0})={K} "
          f"({time.perf_counter() - t0:.1f} s)", flush=True)
    train = np.arange(n)
    base = {"dataset": cfg.dataset, "positive": cfg.positive, "m": cfg.min_samples, "max_d": max_d,
            "n_rows": n, "n_positive": n_pos, "base_rate": round(n_pos / n, 6), "T": T, "K_tarone": K,
            "tau0": TAU0}
    for tau in TAUS:
        if (cfg.dataset, cfg.positive, tau) in done:
            continue
        rows: List[Dict[str, object]] = []
        if tau <= n_pos / n:
            rows.append({**base, "tau": tau, "method": "below_base_rate", "d": "", "coverage": "",
                         "groups": "", "conditions": "", "seconds": 0})
        else:
            thr = certification_threshold(n, tau, ALPHA / T)
            thr_k = certification_threshold(n, tau, ALPHA / K)
            for method, th in (("union", thr), ("union_tarone", thr_k)):
                s = time.perf_counter()
                cov, ng = union_coverage(X_all, z, tau, cfg.min_samples, max_d, th)
                rows.append({**base, "tau": tau, "method": method, "d": max_d, "coverage": round(cov, 6),
                             "groups": ng, "conditions": "", "seconds": round(time.perf_counter() - s, 2)})
            runs = [("rules_disjoint", max_d,
                     lambda: select_rules(X_all, train, z, tau, cfg.min_samples, [BUDGET], names, max_d,
                                          threshold=thr, disjoint=True)),
                    ("full_grid", max_d,
                     lambda: select_vsf(factory, X_all, train, z, tau, cfg.min_samples, [BUDGET], names,
                                        max_d=max_d, threshold=thr))]
            for d in range(1, max_d + 1):
                runs.append((f"partial", d,
                             (lambda d=d: select_vsf_partial(factory, X_all, train, z, tau, cfg.min_samples,
                                                             [BUDGET], names, max_d=d, threshold=thr))))
            for method, d, fn in runs:
                s = time.perf_counter()
                res = fn()
                groups = res.groups[BUDGET]
                rows.append({**base, "tau": tau, "method": method, "d": d,
                             "coverage": round(float(res.train_coverage[BUDGET]), 6), "groups": len(groups),
                             "conditions": int(sum(g.cost for g in groups)),
                             "seconds": round(time.perf_counter() - s, 2)})
        writer.writerows(rows)
        fh.flush()
        u = next((r["coverage"] for r in rows if r["method"] == "union"), "")
        p = [r["coverage"] for r in rows if r["method"] == "partial"]
        print(f"  tau={tau}: union={u} partial(d=1..)={p} "
              f"rules_disjoint={next((r['coverage'] for r in rows if r['method'] == 'rules_disjoint'), '')}",
              flush=True)


def summary(path: Path) -> int:
    import pandas as pd
    d = pd.read_csv(path)
    d = d[d.method != "below_base_rate"]
    piv = d.pivot_table(index=["dataset", "positive", "tau"], columns=["method", "d"], values="coverage")
    pd.set_option("display.width", 250)
    print((100 * piv).round(1).to_string())
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=None, help="comma-separated dataset names")
    ap.add_argument("--out", type=Path, default=OUT_CSV)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        return summary(args.out)
    cfgs = targets()
    if args.only:
        wanted = set(args.only.split(","))
        cfgs = [c for c in cfgs if c.dataset in wanted]
    done: set = set()
    if args.out.exists():
        with args.out.open(newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((r["dataset"], r["positive"], float(r["tau"])))
    new = not args.out.exists()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        for cfg in cfgs:
            run_target(cfg, writer, done, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
