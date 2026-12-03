"""
Figure 1 of the paper: the winning 3-D schema, printed as three flat slices, on nursery (class = priority,
tau = 0.7, m = 1, all rows) as the full grid and with partial-axis centres.

Panel (a): the cells of purity >= tau (full-grid centres), ringed. Panel (b):
the disjoint partial centres `vsf.partial.partial_centres_for_schema`
selects for the same schema: a bar (a cell of a two-column sub-grid) is a
green line (the software's "skewer") through its three member cells along the free axis; a full cell is
ringed. Spheres are the occupied cells, coloured as the software colours them
(`getColorIndexForCell` in vsf/webapp/static/js/app.js, print palette
`PRINT_COLORS`, Okabe-Ito): three discrete classes, purity >= tau, between the
base rate and tau, and below the base rate (the software's lower boundary is
anchored at the base rate). No continuous scale: the method reads a cell only
against tau. nursery is a full factorial design, so every cell has the same
number of rows and size encodes nothing. Writes paper/fig_example.pdf.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from datasets import load_dataset  # noqa: E402
from vsf.avr import _prepare_search  # noqa: E402
from vsf.centers import CenterSpec  # noqa: E402
from vsf.partial import partial_centres_for_schema  # noqa: E402

DATASET, POSITIVE, TAU, M = "nursery", "priority", 0.7, 1
SCHEMA = ("parents", "has_nurs", "health")
HIGHLIGHT = "#000000"   # rings and bars; the three cell colours are the software's
#: PRINT_COLORS of vsf/webapp/static/js/app.js: below the lower boundary, between, at or above tau
CELL_COLOURS = ("#D55E00", "#E69F00", "#009E73")
#: a partial centre is a green "skewer" through its member cells, which keep their own colours
SKEWER = "#00664A"
#: view: low elevation and a wide box so that spheres of one row of cells do not hide each other
ELEV, AZIM, BOX, SPHERE = 16.0, -52.0, (5.0, 6.5, 3.6), 70


def main() -> int:
    frame, entry = load_dataset(DATASET)
    feats = [c for c in frame.columns if c != entry.target]
    X, Z = frame[feats].values, frame[entry.target].values
    spec = CenterSpec(tau=TAU, min_samples=M)
    schema = tuple(feats.index(c) for c in SCHEMA)
    sel = partial_centres_for_schema(X, Z, schema, spec, POSITIVE)
    prepared = _prepare_search(X, Z, feats, POSITIVE, spec, "presence")
    assert prepared is not None
    factory, zb, _ = prepared
    raw = factory._raw
    codes3, n3 = factory.codes(schema)
    cells: Dict[int, Tuple[List[int], int, int]] = {}
    for c in range(n3):
        rows = np.flatnonzero(codes3 == c)
        if rows.size:
            cells[c] = ([int(raw[rows[0], j]) for j in schema], int(rows.size), int(zb[rows].sum()))
    labels: Dict[str, List[str]] = {}
    for j in schema:
        m: Dict[int, str] = {}
        for code, s in zip(raw[:, j], X[:, j]):
            m.setdefault(int(code), str(s))
        labels[feats[j]] = [m[k] for k in sorted(m)]
    bars: List[List[int]] = []
    singles: List[int] = []
    for cn in sel.centres:
        codes_s, _ = factory.codes(tuple(cn.sub_schema))
        member = sorted({int(v) for v in codes3[np.flatnonzero(codes_s == cn.cell)]})
        (bars if len(member) > 1 else singles).append(member if len(member) > 1 else member[0])  # type: ignore[arg-type]
    full = [c for c, (_, n, k) in cells.items() if k / n >= TAU]
    full_cov = sum(cells[c][2] for c in full) / sel.n_positive
    cond = sum(cn.cost for cn in sel.centres)

    base_rate = float(zb.mean())

    def colour(k: int, n: int) -> str:
        purity = k / n
        return CELL_COLOURS[2] if purity >= TAU else CELL_COLOURS[1] if purity >= base_rate else CELL_COLOURS[0]

    # Flat slices: the cube parents x has_nurs x health is printed as one 2-D grid
    # (has_nurs across, parents up) per value of health, side by side, as the
    # software steps through a further axis. Lines are cell boundaries; every
    # sphere sits inside its cell. A bar runs along the free axis parents, so it
    # is a vertical green line through three cells of one slice.
    ix = {name: SCHEMA.index(name) for name in SCHEMA}
    xa, ya, sa = ix["has_nurs"], ix["parents"], ix["health"]
    nx, ny, ns = len(labels["has_nurs"]), len(labels["parents"]), len(labels["health"])
    fig, axes = plt.subplots(2, ns, figsize=(7.4, 4.5), sharex=True, sharey=True)
    titles = (f"(a) full-grid centres: {len(full)} cells, {3 * len(full)} conditions, coverage {100 * full_cov:.1f}%",
              f"(b) partial-axis centres: {len(bars)} bars + {len(singles)} cells, {cond} conditions, "
              f"coverage {100 * sel.k_sel / sel.n_positive:.1f}%")
    for row in range(2):
        for k in range(ns):
            ax = axes[row, k]
            for x in np.arange(-0.5, nx, 1.0):
                ax.plot([x, x], [-0.5, ny - 0.5], color="#cccccc", linewidth=0.6, zorder=0)
            for y in np.arange(-0.5, ny, 1.0):
                ax.plot([-0.5, nx - 0.5], [y, y], color="#cccccc", linewidth=0.6, zorder=0)
            if row == 1:
                for cellset in bars:
                    vs = [cells[c][0] for c in cellset]
                    if vs[0][sa] != k:
                        continue
                    xs = [v[xa] for v in vs]
                    ys = sorted(v[ya] for v in vs)
                    ax.plot([xs[0], xs[0]], [ys[0] - 0.3, ys[-1] + 0.3], color=SKEWER, linewidth=3.0,
                            solid_capstyle="round", zorder=1)
            for c, (v, n, kk) in cells.items():
                if v[sa] != k:
                    continue
                ax.scatter([v[xa]], [v[ya]], s=SPHERE * 1.15, color=colour(kk, n), edgecolor="#555555",
                           linewidth=0.6, zorder=2)
                if row == 1 and c in singles:
                    ax.scatter([v[xa]], [v[ya]], s=SPHERE * 3.2, facecolors="none", edgecolors=HIGHLIGHT,
                               linewidths=1.3, zorder=3)
            ax.set_xlim(-0.5, nx - 0.5)
            ax.set_ylim(-0.5, ny - 0.5)
            ax.set_aspect("equal")
            ax.set_xticks(range(nx))
            ax.set_xticklabels(labels["has_nurs"], fontsize=7, rotation=35, ha="right")
            ax.set_yticks(range(ny))
            ax.set_yticklabels(labels["parents"], fontsize=7)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"health = {labels['health'][k]}", fontsize=8)
            if k == 0:
                ax.set_ylabel("parents", fontsize=8)
            if row == 1:
                ax.set_xlabel("has_nurs", fontsize=8)
        fig.text(0.5, 0.965 if row == 0 else 0.53, titles[row], ha="center", fontsize=8.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=c, markeredgecolor="#555555")
               for c in reversed(CELL_COLOURS)]
    fig.legend(handles, [rf"purity $\geq\tau={TAU}$", rf"base rate {base_rate:.2f} to $\tau$",
                         f"below base rate {base_rate:.2f}"],
               loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8, frameon=False,
               title=f"cell purity (class = {POSITIVE})", title_fontsize=8)
    fig.subplots_adjust(top=0.9, hspace=0.85, wspace=0.1, bottom=0.22, left=0.1, right=0.99)
    out = ROOT / "paper" / "fig_example.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    print(f"wrote {out}: full grid {len(full)} cells {100 * full_cov:.1f} %, partial {len(sel.centres)} centres "
          f"{cond} conditions {100 * sel.k_sel / sel.n_positive:.1f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
