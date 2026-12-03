"""
Tests at the level of TABLES for the compactness of the description.

`compactness_splits.py` reports, per (configuration, method, budget), the means
over the splits of the conditions spent, the groups, the distinct columns the
description names and the grids it needs. This script asks whether partial
centres are more compact than free rules ACROSS tables, the same way
`table_level_tests.py` asks it for coverage (Demsar, 2006):

* the unit is the table: for every table, the mean over its INFORMATIVE
  configurations at one budget (those in the matching `pairwise_*.csv`, the
  same cells as the coverage tests) of each method's compactness measure;
* for partial centres against free disjoint rules and against free
  (overlapping) rules, the exact two-sided Wilcoxon signed-rank test on the
  per-table differences (Pratt's zeros, mid-ranks), from `table_level_tests`;
* Holm over the measures and pairs of one selection rule, over the testable
  pairs only (n >= 6 tables, Tarone's argument, as in `table_level_tests`).

Fewer is more compact, so "first better" counts tables where partial centres
spend FEWER conditions / name FEWER columns / need FEWER grids. Coverage is
reported beside them (held-out, from the same rows) so that compactness is
never read without what it costs.

    python experiments/compactness_tests.py                                   # the paper's configurations
    python experiments/compactness_tests.py --config-set grid large_real
    python experiments/compactness_tests.py --config-set grid_certified large_real_certified

Writes experiments/results/compactness_tests_<sets>.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_level_tests import holm, testable, wilcoxon_exact  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
COMPACT_FILE = {
    "paper": "compactness_splits_paper.csv",
    "grid": "compactness_splits_grid.csv",
    "grid_certified": "compactness_splits_grid_certified.csv",
    "large_real": "compactness_splits_large_real.csv",
    "large_real_certified": "compactness_splits_large_real_certified.csv",
}
PAIRWISE_FILE = {
    "paper": "pairwise_partial.csv",
    "grid": "pairwise_grid.csv",
    "grid_certified": "pairwise_grid_certified.csv",
    "large_real": "pairwise_large_real.csv",
    "large_real_certified": "pairwise_large_real_certified.csv",
}
MEASURES = ("conditions", "columns", "grids", "groups", "coverage")
PAIRS = (("vsf_partial", "rules_disjoint"), ("vsf_partial", "rules"))
Key = Tuple[str, str, str, str, str]


def _key(r: Dict[str, str]) -> Key:
    return (r["dataset"], r["positive"], f"{float(r['tau']):g}", str(int(float(r["m"]))), r["selection"])


def load(sets: Sequence[str], budget: int) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for name in sets:
        informative: Set[Key] = set()
        with (RESULTS / PAIRWISE_FILE[name]).open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if int(r["budget"]) == budget:
                    informative.add(_key(r))
        with (RESULTS / COMPACT_FILE[name]).open(newline="", encoding="utf-8") as fh:
            rows.extend(r for r in csv.DictReader(fh) if int(r["budget"]) == budget and _key(r) in informative)
    return rows


def per_table(rows: Sequence[Dict[str, str]], selection: str, measure: str) -> Dict[str, Dict[str, float]]:
    """table -> method -> mean over the table's informative configurations (methods missing on any are dropped)."""
    values: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    configs: Dict[str, Set[Key]] = defaultdict(set)
    for r in rows:
        if r["selection"] != selection:
            continue
        configs[r["dataset"]].add(_key(r))
        cell = r.get(measure, "")
        if cell not in ("", "nan", "NaN"):
            values[r["dataset"]][r["method"]].append(float(cell))
    return {t: {m: sum(v) / len(v) for m, v in per.items() if len(v) == len(configs[t])} for t, per in values.items()}


def analyse(rows: Sequence[Dict[str, str]], budget: int) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for selection in sorted({r["selection"] for r in rows}):
        family: List[Dict[str, object]] = []
        for measure in MEASURES:
            means = per_table(rows, selection, measure)
            for first, second in PAIRS:
                tables = sorted(t for t, m in means.items() if first in m and second in m)
                if len(tables) < 2:
                    continue
                a = [means[t][first] for t in tables]
                b = [means[t][second] for t in tables]
                diffs = [x - y for x, y in zip(a, b)]
                _, p, pos, zero, neg = wilcoxon_exact(diffs)
                lower_better = measure != "coverage"
                family.append({
                    "selection": selection, "budget": budget, "measure": measure, "first": first, "second": second,
                    "tables": len(tables),
                    "first_better": neg if lower_better else pos, "equal": zero,
                    "second_better": pos if lower_better else neg,
                    "mean_first": sum(a) / len(a), "mean_second": sum(b) / len(b),
                    "mean_difference": sum(diffs) / len(diffs), "p": p,
                    "p_holm_testable": float("nan"),
                })
        kept = [r for r in family if r["measure"] != "coverage" and testable(int(r["tables"]))]  # type: ignore[arg-type]
        for row, adj in zip(kept, holm([float(r["p"]) for r in kept])):  # type: ignore[arg-type]
            row["p_holm_testable"] = adj
        out.extend(family)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-set", nargs="+", choices=sorted(COMPACT_FILE), default=["paper"])
    ap.add_argument("--budget", type=int, default=32)
    args = ap.parse_args(argv)
    for name in args.config_set:
        for f in (COMPACT_FILE[name], PAIRWISE_FILE[name]):
            if not (RESULTS / f).is_file():
                print(f"{RESULTS / f} is missing", file=sys.stderr)
                return 1
    result = analyse(load(args.config_set, args.budget), args.budget)
    if not result:
        print("no informative configuration at this budget")
        return 1
    out = RESULTS / f"compactness_tests_{'+'.join(args.config_set)}.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(result[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in result:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"budget {args.budget}; unit = table; exact two-sided Wilcoxon (Pratt); Holm over the compactness measures "
          f"and pairs of one selection rule, testable pairs only (n >= 6); 'better' = fewer, except coverage")
    for selection in sorted({str(r["selection"]) for r in result}):
        print(f"\n== {selection}")
        print(f"{'measure':11s} {'first':12s} {'second':15s} {'tables':>6s} {'+':>3s} {'=':>3s} {'-':>3s} "
              f"{'first':>7s} {'second':>7s} {'p':>8s} {'Holm-T':>8s}")
        for r in result:
            if r["selection"] == selection:
                print(f"{r['measure']:11s} {r['first']:12s} {r['second']:15s} {r['tables']:6d} {r['first_better']:3d} "
                      f"{r['equal']:3d} {r['second_better']:3d} {r['mean_first']:7.2f} {r['mean_second']:7.2f} "
                      f"{r['p']:8.4f} {r['p_holm_testable']:8.4f}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
