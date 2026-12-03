"""
Figure: certified coverage against the purity floor (Section "Certified
coverage as a function of the floor").

One panel per (table, target value) whose certificate is non-empty at some
floor of `tau_curves.TAUS`, from experiments/results/tau_curves.csv (all rows,
alpha = 0.05):

  union            every certified free cell of <= max_d conditions, no budget;
  union, Tarone    the same at alpha / K, K Tarone's count at tau0 = 0.5;
  free disjoint    free disjoint rules, budget 32;
  partial centres  one schema of <= max_d columns with partial centres, budget 32;
  partial, d = 2   the same with at most two columns;
  full grid        one schema, every axis fixed, budget 32.

    python experiments/fig_tau_curves.py            # paper/fig_tau_curves.pdf
    python experiments/fig_tau_curves.py --lang ru  # paper/fig_tau_curves_ru.pdf
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "experiments" / "results" / "tau_curves.csv"

LABELS: Dict[str, Dict[str, str]] = {
    "en": {"union": "union of certified cells", "union_tarone": "union, Tarone at $\\tau_0=0.5$",
           "rules_disjoint": "free disjoint rules", "partial": "partial centres",
           "partial2": "partial centres, $d\\leq2$", "full_grid": "full grid",
           "x": "purity floor $\\tau$", "y": "certified coverage"},
    "ru": {"union": "объединение сертиф. ячеек", "union_tarone": "объединение, Тароне при $\\tau_0=0{,}5$",
           "rules_disjoint": "свободные непересек. правила", "partial": "частичные центры",
           "partial2": "частичные центры, $d\\leq2$", "full_grid": "полная сетка",
           "x": "порог чистоты $\\tau$", "y": "сертиф. покрытие"},
}
#: (method, d selector, colour, line style, width); Okabe-Ito colours
SERIES: List[Tuple[str, str, str, str, float]] = [
    ("union", "", "#000000", "-", 1.6),
    ("union_tarone", "", "#777777", "--", 1.1),
    ("rules_disjoint", "", "#0072B2", "-", 1.3),
    ("partial", "max", "#009E73", "-", 1.6),
    ("partial2", "2", "#009E73", ":", 1.2),
    ("full_grid", "", "#E69F00", "-", 1.1),
]


def series(d: pd.DataFrame, key: str, method: str, sel: str) -> pd.Series:
    x = d[d.key == key]
    if method == "partial":
        x = x[x.method == "partial"].sort_values("d").groupby("tau").last()
    elif method == "partial2":
        x = x[(x.method == "partial") & (x.d.astype(float) == 2)].set_index("tau")
    else:
        x = x[x.method == method].set_index("tau")
    return x.coverage.astype(float).sort_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=("en", "ru"), default="en")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    lab = LABELS[args.lang]
    d = pd.read_csv(CSV)
    d = d[d.method != "below_base_rate"].copy()
    d["key"] = d.dataset + " / " + d.positive.astype(str)
    keys = sorted(k for k, g in d.groupby("key") if (g[g.method == "union"].coverage > 0).any())
    ncol = 5
    nrow = math.ceil(len(keys) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(11.5, 2.15 * nrow + 0.7), sharex=True, sharey=True)
    for ax, key in zip(axes.flat, keys):
        for method, sel, colour, ls, lw in SERIES:
            s = series(d, key, method, sel)
            if len(s):
                ax.plot(s.index, 100 * s.values, color=colour, linestyle=ls, linewidth=lw, label=lab[method])
        ax.set_title(key.replace("_", "\\_") if False else key, fontsize=8)
        ax.set_xlim(0.5, 0.95)
        ax.set_ylim(-3, 103)
        ax.grid(color="#eeeeee", linewidth=0.6)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel(lab["x"], fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel(lab["y"] + ", %", fontsize=8)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = args.out or ROOT / "paper" / ("fig_tau_curves.pdf" if args.lang == "en" else "fig_tau_curves_ru.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    print(f"wrote {out}: {len(keys)} panels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
