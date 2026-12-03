"""
Every number the paper quotes from the comparison, recomputed from the csv
files and looked up in paper/main_readable.tex.

Standard library only, so it runs wherever the paper is compiled. Each
check recomputes one quantity from `experiments/results/pairwise_partial.csv`
(written by pairwise_partial.py), `comparison_summary.csv`
(summarize_comparison.py) or the generated tables under `paper/tables/`,
renders it the way the text states it, and searches the paper for that
statement (a regular expression with the number substituted). A check
fails when the statement is absent: either the text is stale or the
statement was reworded - in both cases the pattern below is the place to
look. Exit status 1 on any failure, so `run_all.sh` stops on a stale paper.

The patterns follow the wording of paper/main_readable.tex. The checks for the
earlier long version (paper/main.tex) are kept in check_numbers_long.py.

Add a check whenever a new number enters the text; remove it when the
sentence goes. Keep patterns short: the number and a few surrounding words.
"""
from __future__ import annotations

import argparse
import math
import csv
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
PAPER = ROOT / "paper"

Row = Dict[str, str]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def read_csv(path: Path) -> List[Row]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def counts(rows: Iterable[Row], column: str) -> Counter:
    return Counter(r[column] for r in rows if r.get(column, "") != "")


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return statistics.fmean(vals) if vals else float("nan")


def floats(rows: Iterable[Row], column: str) -> List[float]:
    return [float(r[column]) for r in rows if r.get(column, "") not in ("", "nan")]


def n_configs(rows: Iterable[Row]) -> int:
    return len({(r["dataset"], r["positive"], r["tau"], r["m"]) for r in rows})


def parse_compactness(path: Path) -> Dict[Tuple[str, str], Dict[str, float]]:
    """{(selection, method label): {coverage, conditions, groups, columns}} from the generated table."""
    out: Dict[Tuple[str, str], Dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "&" not in line or line.startswith("\\") or line.startswith("selection"):
            continue
        cells = [c.strip() for c in line.rstrip("\\").split("&")]
        if len(cells) not in (7, 8):
            continue
        sel, method, _, cov, cond, groups, cols = cells[:7]
        out[(sel, method)] = {
            "coverage": float(cov), "conditions": float(cond), "groups": float(groups),
            "columns": float("nan") if cols == "--" else float(cols),
            "grids": float(cells[7]) if len(cells) == 8 else float("nan"),
        }
    return out


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------
class Checker:
    def __init__(self, tex: str) -> None:
        self.tex = tex
        self.failures: List[str] = []
        self.passed = 0

    def expect(self, label: str, pattern: str) -> None:
        """`pattern` is a regular expression; whitespace in it matches any run of whitespace."""
        rx = re.compile(r"\s+".join(pattern.split()), re.S)
        if rx.search(self.tex):
            self.passed += 1
        else:
            self.failures.append(f"{label}: expected the text to contain /{pattern}/")

    def report(self) -> int:
        for f in self.failures:
            print("FAIL", f)
        print(f"{self.passed} statements found, {len(self.failures)} missing")
        return 1 if self.failures else 0


def pct(x: float) -> str:
    return f"{round(100 * x):d}"


WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
         8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}


def word(n: int) -> str:
    return WORDS.get(n, str(n))


def thin(n: int) -> str:
    """The number as the text typesets it: a thin space every three digits (regex-escaped)."""
    return f"{n:,}".replace(",", r"\\,")


def tex_name(ds: str) -> str:
    """\\ds{name} as a regular expression."""
    return r"\\ds\{" + ds.replace("_", r"\\_") + r"\}"


def table_rows(path: Path) -> List[List[str]]:
    """Body rows of a generated booktabs table, as stripped cells."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "&" in line and not line.lstrip().startswith("\\") and "\\\\" in line:
            cells = [c.strip() for c in line.split("\\\\")[0].split("&")]
            if len(cells) > 1 and re.match(r"^[\d\\,.]+", cells[1]):
                out.append(cells)
    return out


def num(cell: str) -> int:
    return int(cell.replace("\\,", "").replace(" ", ""))


def run(tex_path: Path) -> int:
    tex = tex_path.read_text(encoding="utf-8")
    ck = Checker(tex)
    pw = read_csv(RESULTS / "pairwise_partial.csv")
    obs = [r for r in pw if r["selection"] == "purity"]
    cert = [r for r in pw if r["selection"] == "certified"]
    spl = [r for r in pw if r["selection"] == "split"]
    obs32 = [r for r in obs if r["budget"] == "32"]
    cert32 = [r for r in cert if r["budget"] == "32"]
    n_obs, n_cert = len(obs), len(cert)

    # =====================================================================
    # Section 5: protocol
    # =====================================================================
    ck.expect("informative comparisons", rf"This leaves {n_obs} comparisons under observed-purity selection and {n_cert} under certified selection")
    ok_g, ok_p, ok_rd, ok_r = (mean(floats(obs, k)) for k in ("purity_ok_vsf", "purity_ok_partial", "purity_ok_rules_disjoint", "purity_ok_rules"))
    lo, hi = min(pct(ok_g), pct(ok_p), pct(ok_rd)), max(pct(ok_g), pct(ok_p), pct(ok_rd))
    ck.expect("why a disjoint baseline", rf"reaches \$\\tau\$ in {pct(ok_r)}\\,\\% of the splits, against {lo}--{hi}\\,\\% for the disjoint methods")

    # =====================================================================
    # Section 4.4 / Tables certificate_price, certificate_n80
    # =====================================================================
    price = table_rows(PAPER / "tables" / "certificate_price.tex")
    synth = [r for r in price if r[0].startswith("synthetic")]
    t_first, t_last = num(synth[0][1]), num(synth[-1][1])
    pure_first, pure_last = (int(synth[i][2].split("/")[0]) for i in (0, -1))
    ck.expect("price: family growth", rf"the family grows by a factor of \${thin(int(round(t_last / t_first, -2)))}\$ and \$n_{{\\min}}\$ by a factor of \${pure_last / pure_first:.1f}\$")
    m07 = [int(r[2].split("/")[1]) for r in price]
    m09 = [int(r[3].split("/")[1]) for r in price]
    def hundreds(x: int) -> str:
        return thin(int(round(x, -2)))
    ck.expect("price: five-point margin",
              rf"A five-point margin needs {hundreds(min(m07))}--{hundreds(max(m07))} rows at \$\\tau=0.7\$ and {hundreds(min(m09))}--{hundreds(max(m09))} at \$\\tau=0.9\$")
    ck.expect("contributions: price", rf"needs between {hundreds(min(m07 + m09))} and {hundreds(max(m07 + m09))} rows")
    titanic = next(r for r in price if r[0].startswith("titanic"))
    ck.expect("price: Tarone on titanic", rf"\$T={thin(num(titanic[1]))}\$ row sets are testable, and the smallest certifiable pure cell falls from {titanic[3].split('/')[0].strip()} rows to {titanic[5].split('/')[0].strip()}")
    n80 = table_rows(PAPER / "tables" / "certificate_n80.tex")
    t07 = next(r for r in n80 if "titanic" in r[0] and r[1] == "0.7")
    t09 = next(r for r in n80 if "titanic" in r[0] and r[1] == "0.9")
    ck.expect("power: n80 titanic", rf"{thin(int(t07[2]))} rows at \$\\tau=0.7\$ and {thin(int(t09[2]))} at \$\\tau=0.9\$ for the \\ds\{{titanic\}} family")

    # =====================================================================
    # Section 6.1: validity
    # =====================================================================
    nc = read_csv(RESULTS / "null_certificate.csv")
    any_rows = {r["method"]: r for r in nc if r["d"] == "any"}
    ps, fb = any_rows["per_schema"], any_rows["family_bonferroni"]
    ps_rate = round(100 * float(ps["rate"]))
    ck.expect("noise: per-schema", rf"certifies a false cell in {ps_rate}\\,\\% of {thin(int(ps['runs']))} runs \(95\\,\\% interval {round(100 * float(ps['ci95_low']))}--{round(100 * float(ps['ci95_high']))}\\,\\%\)")
    if int(fb["false_certificates"]) == 0:
        bound = math.ceil(1000 * float(fb["ci95_high"])) / 10
        ck.expect("noise: family", rf"The family certificate certifies none in {thin(int(fb['runs']))} runs, so its rate is below {bound:.1f}\\,\\% at 95\\,\\% confidence")
        ck.expect("abstract: noise", rf"certified no false subgroup in {thin(int(fb['runs']))} runs, where a correction made within one set of columns certified one in {ps_rate}\\,\\% of the runs")
        ck.expect("contributions: noise", rf"certifies no false cell in {thin(int(fb['runs']))} runs, where a per-schema correction certifies one in {ps_rate}\\,\\% of the runs")
        ck.expect("conclusion: noise", rf"where a per-schema correction makes one in {ps_rate}\\,\\% of the runs")
    pc_rows = read_csv(RESULTS / "certificate_power_curve.csv")
    pcv = {int(r["n"]): r for r in pc_rows if r["method"] == "family_bonferroni"}
    def fmt_power(x: float) -> str:
        v = 100 * x
        return f"{v:.1f}" if 99 <= v < 100 else f"{int(v + 0.5 + 1e-9)}"
    ck.expect("power curve",
              rf"{fmt_power(float(pcv[500]['power']))}\\,\\% of the runs at \$N=500\$, {fmt_power(float(pcv[1000]['power']))}\\,\\% at \$N=1\\,000\$, "
              rf"{fmt_power(float(pcv[2000]['power']))}\\,\\% at \$N=2\\,000\$ and 100\\,\\% from \$N=5\\,000\$ \({int(pcv[500]['runs'])} runs per size\)")
    if not all(float(r["power"]) == 1.0 for n, r in pcv.items() if n >= 5000):
        ck.failures.append("power curve: power is no longer 100% from N=5000")
    false_total = sum(round(float(r["fwer"]) * int(r["runs"])) for r in pcv.values())
    total = sum(int(r["runs"]) for r in pcv.values())
    ck.expect("power curve: false certificates", rf"It makes {word(false_total)} false certificates? in the {thin(total)} runs")
    pn = read_csv(RESULTS / "permutation_null.csv")
    if all(float(r["wy_flagged_share"]) == 1.0 and float(r["certified_share"]) == 0.0 and float(r["wy_adjusted_p_median"]) < 0.01 for r in pn):
        ck.expect("permutation null", r"adjusted \$p\$-value of that cell is below \$0.01\$ in every run\. At \$\\tau=0.9\$ the certificate never certifies it")
        purity = {round(float(r["planted_purity"]), 2) for r in pn}
        ck.expect("permutation null: design", rf"cell of purity \${purity.pop():.2f}\$ over a background of \$0.10\$")
    else:
        ck.failures.append("permutation null: the Westfall-Young result changed; rewrite Section 6.1")
    ok_c = mean(floats(cert, "purity_ok_partial"))
    ck.expect("held-out shares",
              rf"reaches \$\\tau\$ in {pct(ok_c)}\\,\\% of the splits for every grid and rule method; under observed-purity selection the shares are "
              rf"{pct(ok_g)}\\,\\% \(full grid\), {pct(ok_p)}\\,\\% \(partial centres\), {pct(ok_rd)}\\,\\% \(disjoint rules\) and {pct(ok_r)}\\,\\% \(overlapping rules\)")
    if {pct(mean(floats(cert, k))) for k in ("purity_ok_vsf", "purity_ok_partial", "purity_ok_rules_disjoint", "purity_ok_rules")} != {pct(ok_c)}:
        ck.failures.append("held-out shares: the certified grid and rule methods no longer share one rounded share")
    full = sum(1 for r in cert32 if float(r["purity_ok_partial"]) == 1.0)
    rest = [r for r in cert32 if float(r["purity_ok_partial"]) < 1.0]
    if len(rest) == 1:
        ck.expect("held-out share per configuration",
                  rf"in every split on {word(full)} of the {word(len(cert32))} certified configurations and in {pct(float(rest[0]['purity_ok_partial']))}\\,\\% of the splits on {tex_name(rest[0]['dataset'])}")
    else:
        ck.failures.append("held-out share per configuration: more than one certified configuration now misses tau; rewrite Section 6.1")

    # =====================================================================
    # Section 6.2: reach
    # =====================================================================
    cs = read_csv(RESULTS / "comparison_summary.csv")
    best: Dict[Tuple[str, str, str, str], float] = defaultdict(float)
    main_methods = {"vsf", "vsf_partial", "vsf_greedy", "rules", "rules_pure", "rules_disjoint", "tree", "ssdpp"}
    for r in cs:
        if r["selection"] == "certified" and not r["dataset"].startswith("synthetic"):
            key = (r["dataset"], r["positive"], r["tau"], r["min_samples"])
            if r["method"] in main_methods:
                best[key] = max(best[key], float(r["coverage"]))
            else:
                best.setdefault(key, 0.0)
    n_real = len(best)
    n_empty = sum(1 for v in best.values() if v <= 0.01)
    ck.expect("reach: empty", rf"the certificate is empty on {n_empty} of {n_real} configurations")
    ck.expect("abstract: empty", rf"it certifies nothing on {n_empty} of {n_real} real configurations")
    ck.expect("limitations: empty", rf"empty on {n_empty} of {n_real} configurations\.")
    ck.expect("reach: ten that certify", rf"Of the {word(n_real - n_empty)} configurations that certify anything")
    syn_big = [r for r in cs if r["dataset"].startswith("synthetic") and r["dataset"].endswith("n20000") and r["selection"] == "certified" and r["method"] == "rules" and r["budget"] == "32"]
    if syn_big:
        lo_s, hi_s = min(float(r["coverage"]) for r in syn_big), max(float(r["coverage"]) for r in syn_big)
        ck.expect("reach: planted designs", rf"the three at \$N=20\\,000\$ certify {pct(lo_s)}--{pct(hi_s)}\\,\\% of the positives")

    # =====================================================================
    # tau curves (Sections 6.2 and 6.3, abstract, discussion)
    # =====================================================================
    cur: Dict[Tuple[str, str, float], Dict[str, float]] = {}
    for r in read_csv(RESULTS / "tau_curves.csv"):
        if r["method"] == "below_base_rate":
            continue
        k = (r["dataset"], r["positive"], float(r["tau"]))
        name = r["method"] if r["method"] != "partial" else f"partial{int(float(r['d']))}"
        cur.setdefault(k, {})[name] = float(r["coverage"])
        if r["method"] == "partial":
            cur[k]["pmax_d"] = max(cur[k].get("pmax_d", 0), float(r["d"]))
    pts_: List[Dict[str, float]] = []
    pts_tau: List[float] = []
    pairs_all = {(k[0], k[1]) for k in cur}
    pairs_nonempty = set()
    for k, v in cur.items():
        if v.get("union", 0) > 0:
            v["partial"] = v[f"partial{int(v['pmax_d'])}"]
            pts_.append(v)
            pts_tau.append(k[2])
            pairs_nonempty.add((k[0], k[1]))
    med = statistics.median
    share = [v["partial"] / v["union"] for v in pts_]
    share_rd = [v["rules_disjoint"] / v["union"] for v in pts_]
    share_fg = [v["full_grid"] / v["union"] for v in pts_]
    ck.expect("tau: pairs non-empty", rf"the certificate is non-empty at some floor on {len(pairs_nonempty)} of the {len(pairs_all)} pairs")
    ck.expect("tau: figure caption", rf"for the {len(pairs_nonempty)} \(table, target value\) pairs whose certificate is non-empty at some floor")
    ck.expect("tau: points", rf"Over the {len(pts_)} \(pair, floor\) points with a non-empty union")
    ck.expect("tau: median share",
              rf"holds a median of {100 * med(share):.0f}\\,\\% of the union's coverage \(mean {100 * sum(share) / len(share):.0f}\\,\\%; at least 90\\,\\% at {sum(x >= 0.9 for x in share)} points\)")
    ck.expect("tau: disjoint rules and grid",
              rf"hold the same median, {100 * med(share_rd):.0f}\\,\\% \(mean {100 * sum(share_rd) / len(share_rd):.0f}\\,\\%\); the full grid holds {100 * med(share_fg):.0f}\\,\\%")
    if round(100 * med(share)) != round(100 * med(share_rd)):
        ck.failures.append("tau: partial centres and disjoint rules no longer share the median; rewrite 'the same median'")
    m89 = f"{100 * med(share):.0f}"
    ck.expect("abstract: median share", rf"a median of {m89}\\,\\% of their coverage over floors from 0.5 to 0.95")
    ck.expect("contributions: median share", rf"holds a median of {m89}\\,\\% of the coverage of all certified free rules")
    ck.expect("discussion: median share", rf"It holds a median of {m89}\\,\\% of everything certifiable")
    ck.expect("conclusion: median share", rf"a median of {m89}\\,\\% of the certifiable coverage")
    gt = sum(v["partial"] > v["rules_disjoint"] + 1e-9 for v in pts_)
    eq = sum(abs(v["partial"] - v["rules_disjoint"]) <= 1e-9 for v in pts_)
    lt = sum(v["partial"] < v["rules_disjoint"] - 1e-9 for v in pts_)
    ck.expect("tau: vs disjoint", rf"above free disjoint rules at {gt} points, equal at {eq} and below at {lt}")
    if any(v["partial"] < v["full_grid"] - 1e-9 for v in pts_):
        ck.failures.append("tau: partial centres below the full grid somewhere; rewrite 'never below the full grid'")
    low = [s for s, t in zip(share, pts_tau) if t <= 0.7 + 1e-9]
    high = [s for s, t in zip(share, pts_tau) if t > 0.7 + 1e-9]
    ck.expect("tau: by floor", rf"its median is {100 * med(low):.0f}\\,\\% for \$\\tau\\le0.7\$ and {100 * med(high):.0f}\\,\\% above")
    d1 = med([v.get("partial1", 0) / v["union"] for v in pts_])
    d2 = med([v.get("partial2", 0) / v["union"] for v in pts_])
    d3 = med([v.get("partial3", v["partial"]) / v["union"] for v in pts_])
    add = 100 * (med(share) - d3)
    ck.expect("tau: by d", rf"the median is {100 * d1:.0f} with one column, {100 * d2:.0f}\\,\\% with two, {100 * d3:.0f}\\,\\% with three, and the full schema adds {add:.1f} points more")
    up = [(k, v) for k, v in cur.items() if v.get("union_tarone", 0) > v.get("union", 0) + 1e-9 and v.get("union", 0) > 0]
    ck.expect("tau: Tarone", rf"raises the union at {len(up)} of the {len(pts_)} non-empty \(pair, floor\) points")
    gains = sorted(((100 * (v["union_tarone"] - v["union"]), k) for k, v in up if v.get("union", 0) > 0), reverse=True)
    if gains:
        bcw = [g for g, k in gains if k[0] == "breast_cancer_wisconsin"]
        rest_g = [g for g, k in gains if k[0] not in ("breast_cancer_wisconsin", "thyroid_recurrence")]
        ck.expect("tau: Tarone largest", rf"by at most {max(rest_g):.1f} points except")
        if bcw:
            ck.expect("tau: Tarone bcw", rf"\\ds\{{breast\\_cancer\\_wisconsin\}}, \$\+{max(bcw):.1f}\$ points")
    thy_only = [k for k, v in cur.items() if k[0] == "thyroid_recurrence" and v.get("union", 0) == 0 and v.get("union_tarone", 0) > 0]
    if not thy_only:
        ck.failures.append("tau: thyroid_recurrence is no longer non-empty only under Tarone; rewrite Section 6.2")

    # =====================================================================
    # holdout split (Section 6.2, contributions, conclusion)
    # =====================================================================
    if spl:
        fam32 = {(r["dataset"], r["positive"], r["tau"]): r for r in cert32}
        spl32 = {(r["dataset"], r["positive"], r["tau"]): r for r in spl if r["budget"] == "32"}
        common = sorted(set(fam32) & set(spl32))
        lower = sum(1 for k in common if float(spl32[k]["cov_partial"]) < float(fam32[k]["cov_partial"]))
        ck.expect("split: lower",
                  rf"On the {word(len(common))} configurations where the family bound certifies anything, partial centres certified by the split cover less on {word(lower)} "
                  rf"\(mean {round(100 * mean(float(spl32[k]['cov_partial']) for k in common))} against {round(100 * mean(float(fam32[k]['cov_partial']) for k in common))} points at \$B=32\$\)")
        ok_split = mean(floats(spl, "purity_ok_partial"))
        ck.expect("split: held-out purity", rf"reaches \$\\tau\$ in {pct(ok_split)}\\,\\% of the splits, against {pct(ok_c)}\\,\\% under the family bound")
        ck.expect("contributions: split", rf"held-out rows in {pct(ok_c)}\\,\\% of the splits against {pct(ok_split)}\\,\\%")

    # =====================================================================
    # max-D (Section 6.2)
    # =====================================================================
    mrows = read_csv(RESULTS / "max_d_table.csv")
    by: Dict[Tuple[str, str], List[Row]] = {}
    for r in mrows:
        by.setdefault((r["dataset"], r["positive"]), []).append(r)
    nonempty = {k: v for k, v in by.items() if max(float(r["coverage"]) for r in v) > 0}
    def best_d(v: List[Row]) -> int:
        return int(float(max(v, key=lambda r: (float(r["coverage"]), -int(float(r["D"]))))["D"]))
    le4 = sum(1 for v in nonempty.values() if best_d(v) <= 4)
    le3 = sum(1 for v in nonempty.values() if best_d(v) <= 3)
    ck.expect("max D: best at <= 4", rf"On {word(le4)} of the {word(len(nonempty))} configurations the best coverage is reached at \$D\\le4\$, and on {word(le3)} of them at \$D\\le3\$")
    ck.expect("max D: empty", rf"The {word(len(by) - len(nonempty))} configurations whose certificate is empty at \$D=4\$")
    if len(by) - len(nonempty) != n_empty:
        ck.failures.append("max D: the empty configurations of the D-table no longer match the empty certified configurations")
    def cov_at(key: Tuple[str, str]) -> Dict[int, float]:
        return {int(float(r["D"])): float(r["coverage"]) for r in by[key]}
    ad = cov_at(("adult", ">50K"))
    ck.expect("max D: adult", rf"coverage peaks at \$D=4\$ \({100 * ad[4]:.1f}\\,\\%\) and falls to {100 * ad[max(ad)]:.1f}\\,\\%")
    if max(ad, key=lambda d: (ad[d], -d)) != 4:
        ck.failures.append("max D: adult no longer peaks at D=4")
    npr = cov_at(("nursery", "priority"))
    ck.expect("max D: nursery", rf"gains {100 * (npr[5] - npr[4]):.1f} points \({100 * npr[4]:.1f} to {100 * npr[5]:.1f}\\,\\%\)")
    cl, cw = cov_at(("connect_4", "loss")), cov_at(("connect_4", "win"))
    ck.expect("max D: connect_4", rf"the fourth column still adds {100 * (cl[4] - cl[3]):.1f} and {100 * (cw[4] - cw[3]):.1f} points")

    # =====================================================================
    # large recorded tables (Section 6.2 and Appendix E)
    # =====================================================================
    lc, lo_ = read_csv(RESULTS / "pairwise_large_real_certified.csv"), read_csv(RESULTS / "pairwise_large_real.csv")
    ck.expect("large: informative", rf"{n_configs(lc)} of the 14 configurations are informative")
    if not all(float(r[c]) == 1.0 for r in lc for c in ("purity_ok_vsf", "purity_ok_partial", "purity_ok_rules_disjoint", "purity_ok_rules")):
        ck.failures.append("large: some certified union no longer holds tau in every split; rewrite Section 6.2")
    pv, pr = counts(lc, "partial_vs_vsf_holm"), counts(lc, "partial_vs_rules_disjoint_holm")
    if pv["-"] == 0:
        ck.expect("large: certified counts",
                  rf"\({len(lc)} informative comparisons, after Holm\): partial centres are better than the full grid in {pv['+']} and never worse; "
                  rf"against free disjoint rules they tie in {pr['=']}, win {pr['+']} and lose {pr['-']}")
    else:
        ck.failures.append("large: partial centres now worse than the full grid under the certificate")
    ov, orr = counts(lo_, "partial_vs_vsf_holm"), counts(lo_, "partial_vs_rules_disjoint_holm")
    if ov["-"] == 0:
        ck.expect("large: observed counts",
                  rf"\({n_configs(lo_)} informative configurations, {len(lo_)} comparisons\): partial centres beat the full grid in {ov['+']} and never lose; "
                  rf"against free disjoint rules they tie in {orr['=']}, win {orr['+']} and lose {orr['-']}")
    else:
        ck.failures.append("large: partial centres now worse than the full grid under the observed-purity rule")
    def marks(rows: List[Row], m: str) -> Tuple[int, int]:
        return sum(r[f"partial_vs_{m}"] == "+" for r in rows), sum(r[f"partial_vs_{m}"] == "-" for r in rows)
    (tc_w, tc_l), (sc_w, sc_l), (wc_w, wc_l) = marks(lc, "tree_opt"), marks(lc, "ssdpp"), marks(lc, "wracc")
    (to_w, to_l), (so_w, so_l), (wo_w, wo_l) = marks(lo_, "tree_opt"), marks(lo_, "ssdpp"), marks(lo_, "wracc")
    if sc_w == len(lc) and sc_l == 0 and wc_l == 0:
        ck.expect("large: coverage marks",
                  rf"beat the optimal tree in {tc_w} comparisons and lose {tc_l}, beat SSD\+\+ in all {sc_w} and the filtered WRAcc list in {wc_w} without a loss; "
                  rf"under observed-purity selection the counts are {to_w} and {to_l}, {so_w} and {so_l}, {wo_w} and {wo_l}")
    else:
        ck.failures.append("large: the coverage marks against SSD++ or WRAcc changed shape; rewrite Appendix E")
    def b32(rows: List[Row]) -> List[Row]:
        return [r for r in rows if r["budget"] == "32"]
    lc32, lo32 = b32(lc), b32(lo_)
    dtc = [float(r["net_tree_opt"]) - float(r["net_partial"]) for r in lc32]
    dto = [float(r["net_tree_opt"]) - float(r["net_partial"]) for r in lo32]
    ck.expect("large: net tree",
              rf"ahead of partial centres on {sum(x > 1e-9 for x in dtc)} of the {len(lc32)} certified configurations \(\${100 * mean(dtc):.1f}\$ points on average\) "
              rf"and on {sum(x > 1e-9 for x in dto)} of the {len(lo32)} observed-purity ones \(\${100 * mean(dto):.1f}\$ points\)")
    dso = [float(r["net_ssdpp"]) - float(r["net_partial"]) for r in lo32]
    behind = sum(float(r["net_partial"]) > float(r["net_ssdpp"]) + 1e-9 for r in lc32)
    ck.expect("large: net SSD++",
              rf"SSD\+\+ is ahead on {sum(x > 1e-9 for x in dso)} of the {len(lo32)} observed-purity configurations \(\${100 * mean(dso):.1f}\$ points\) and behind on {behind} of the {len(lc32)} certified ones")
    fo = [float(r["tree_opt_timeouts"]) for r in lo_ if r["dataset"] == "fars"]
    fc = [float(r["tree_opt_timeouts"]) for r in lc if r["dataset"] == "fars"]
    ck.expect("large: timeouts", rf"in {100 * mean(fo):.0f}\\,\\% of the observed-purity fits on average \({100 * mean(fc):.0f}\\,\\% under certified selection\)")
    fars_cert = [r for r in lc32 if r["dataset"] == "fars" and float(r["tau"]) == 0.9]
    if fars_cert:
        vals = [100 * float(r[c]) for r in fars_cert for c in ("cov_vsf", "cov_partial")]
        ck.expect("large: fars at 0.9", rf"the certificate holds only {min(vals):.1f}--{max(vals):.1f}\\,\\% of the fatal class")

    # =====================================================================
    # Section 6.3: held-out comparison under a budget
    # =====================================================================
    cp_rd, cp_g = counts(cert, "partial_vs_rules_disjoint"), counts(cert, "partial_vs_vsf")
    cp_rd_h = counts(cert, "partial_vs_rules_disjoint_holm")
    ck.expect("certified: ties",
              rf"partial centres tie free disjoint rules in {cp_rd['=']} of the {n_cert} comparisons, win {cp_rd['+']} and lose {cp_rd['-']}; after Holm they lose {cp_rd_h['-']}")
    if cp_g["-"] == 0:
        ck.expect("certified: vs grid", rf"They are never worse than the full grid and better in {cp_g['+']} comparisons")
    else:
        ck.failures.append("certified: partial centres now worse than the full grid somewhere")
    c32 = counts(cert32, "partial_vs_rules_disjoint")
    ck.expect("certified: B=32", rf"At \$B=32\$ they tie disjoint rules on {c32['=']} of the {len(cert32)} configurations and lose {c32['-']}")
    ck.expect("conclusion: ties", rf"a tie with free disjoint rules in {cp_rd['=']} of {n_cert} comparisons")
    p_rd, g_rd = counts(obs, "partial_vs_rules_disjoint"), counts(obs, "vsf_vs_rules_disjoint")
    p_rd_h = counts(obs, "partial_vs_rules_disjoint_holm")
    ck.expect("observed: losses",
              rf"partial centres lose {p_rd['-']} of the {n_obs} comparisons to free disjoint rules and win {p_rd['+']} \({p_rd_h['-']} and {p_rd_h['+']} after Holm\)\. The full grid loses {g_rd['-']}")
    gap_o = statistics.median(floats(obs, "gap_closed"))
    ck.expect("observed: gap closed", rf"close a median of {pct(gap_o)}\\,\\% of the gap")
    lost_o = [r for r in obs if r["partial_vs_rules_disjoint"] == "-"]
    ck.expect("observed: losses at large budgets", rf"almost all at \$B\\ge16\$ \({sum(int(r['budget']) >= 16 for r in lost_o)} of {len(lost_o)}\)")

    lost_c = [r for r in cert if r["partial_vs_rules_disjoint"] == "-"]
    on_c4 = sum(1 for r in lost_c if r["dataset"] == "connect_4")
    ck.expect("connect_4: losses", rf"{word(on_c4).capitalize()} of the {word(len(lost_c))} certified losses are on \\ds\{{connect\\_4\}}")
    def c32row(ds: str, pos: str) -> Row:
        return next(r for r in cert32 if r["dataset"] == ds and r["positive"] == pos)
    cw32, cl32 = c32row("connect_4", "win"), c32row("connect_4", "loss")
    ck.expect("connect_4: win", rf"partial centres cover {pct(float(cw32['cov_partial']))}\\,\\% against {pct(float(cw32['cov_rules_disjoint']))}\\,\\% for disjoint rules")
    ck.expect("connect_4: loss", rf"{pct(float(cl32['cov_partial']))}\\,\\% against {pct(float(cl32['cov_rules_disjoint']))}\\,\\%\. Forty-two columns")
    others = [r for r in lost_c if r["dataset"] != "connect_4"]
    if len(others) == 1 and others[0]["dataset"] == "nursery":
        o = others[0]
        ck.expect("nursery loss", rf"The sixth loss is \\ds\{{nursery\}} \(priority\) at \$B={o['budget']}\$: {pct(float(o['cov_partial']))} against {pct(float(o['cov_rules_disjoint']))} points")
    else:
        ck.failures.append("the certified losses outside connect_4 changed; rewrite Section 6.3")
    ch = c32row("chess_krkp", "won")
    if pct(float(ch["cov_partial"])) == pct(float(ch["cov_rules_disjoint"])):
        ck.expect("chess tie", rf"partial centres and disjoint rules tie at {pct(float(ch['cov_partial']))}\\,\\% where the full grid has {pct(float(ch['cov_vsf']))}\\,\\%")

    # planted designs (Sections 5.1, 6.3 and 6.4); partial centres were not run on them
    def syn(ds: str, method: str, budget: str, sel: str = "purity") -> Row:
        return next(r for r in cs if r["dataset"] == ds and r["selection"] == sel and r["method"] == method and r["budget"] == budget)
    budgets = ("1", "2", "4", "8", "16", "32")
    syn_methods = {r["method"] for r in cs if r["dataset"].startswith("synthetic")}
    if syn_methods & {"vsf_partial", "rules_disjoint"}:
        ck.failures.append("planted: partial centres or disjoint rules now run on the planted designs; rewrite 'were not run'")
    tr_g = {pct(float(syn("synthetic_two_rules_n20000", "vsf", b)["coverage"])) for b in budgets[1:]}
    tr_r = syn("synthetic_two_rules_n20000", "rules", "32")
    if len(tr_g) == 1:
        ck.expect("planted: two rules, grid", rf"the full grid holds {tr_g.pop()}\\,\\% of the positives at every budget")
    else:
        ck.failures.append("planted: the full grid on the two-rules design now varies with the budget")
    ck.expect("planted: two rules, free rules", rf"Free rules hold {pct(float(tr_r['coverage']))}\\,\\% with {word(int(round(float(tr_r['conditions_spent']))))} conditions")
    grid_ds = ("synthetic_grid", "synthetic_grid_n20000")
    cart_max = max(float(syn(d, "tree", b)["coverage"]) for d in grid_ds for b in budgets)
    grid_cov = {pct(float(syn(d, "vsf", "32")["coverage"])) for d in grid_ds}
    if len(grid_cov) == 1:
        ck.expect("planted: CART on grid", rf"it covers at most {pct(cart_max)}\\,\\% where the full grid covers {grid_cov.pop()}\\,\\%")
    else:
        ck.failures.append("planted: the full grid on the grid design differs between the two sizes")

    # =====================================================================
    # Table tab:tests (hard-coded in the text) and the three readings
    # =====================================================================
    def tl_rows(name: str) -> Dict[Tuple[str, str, str, str], Row]:
        return {(r["selection"], r["metric"], r["first"], r["second"]): r
                for r in read_csv(RESULTS / f"table_level_tests_{name}.csv") if r["test"] == "wilcoxon" and r["budget"] == "32"}

    def p_txt(v: float) -> str:
        return "0.0001" if v < 0.0005 else (f"{v:.2f}" if v >= 0.1 else f"{v:.3f}")

    def counts3(r: Row) -> str:
        return f"{r['first_better']}/{r['equal']}/{r['second_better']}"

    labels = {"vsf": "full grid", "tree": "CART", "tree_opt": "optimal tree", "rules_disjoint": "disjoint rules",
              "ssdpp": "SSD\\+\\+", "rules": "overlapping rules"}
    measure = {"cov": "coverage", "net": "net coverage"}
    tp, tg, tc = tl_rows("paper"), tl_rows("grid+large_real"), tl_rows("grid_certified+large_real_certified")
    study = [("cov", "vsf"), ("cov", "tree"), ("cov", "tree_opt"), ("cov", "rules_disjoint"),
             ("net", "rules_disjoint"), ("net", "tree_opt"), ("net", "ssdpp"), ("net", "rules")]
    for metric, second in study:
        r = tp[("purity", metric, "vsf_partial", second)]
        diff = rf"\$[-+]{abs(100 * float(r['mean_difference'])):.1f}\$" if second in ("rules_disjoint", "tree_opt", "ssdpp") and metric == "net" or (metric, second) == ("cov", "rules_disjoint") else ""
        ck.expect(f"tab:tests study {metric} {second}",
                  rf"purity, study \({r['tables']}\) & {measure[metric]} & {labels[second]} & {counts3(r)} & {diff} & {p_txt(float(r['p_holm']))}\\\\")
    for metric, second in (("cov", "rules_disjoint"), ("net", "rules_disjoint"), ("net", "vsf")):
        r = tg[("purity", metric, "vsf_partial", second)]
        diff = rf"\$[-+]{abs(100 * float(r['mean_difference'])):.1f}\$" if second == "rules_disjoint" else ""
        ck.expect(f"tab:tests pooled {metric} {second}",
                  rf"purity, pooled \({r['tables']}\) & {measure[metric]} & {labels[second]} & {counts3(r)} & {diff} & {p_txt(float(r['p_holm_testable']))}\\\\")
    rs = tp[("certified", "cov", "vsf_partial", "rules_disjoint")]
    ck.expect("tab:tests certified study", rf"certified, study \({rs['tables']}\) & coverage & disjoint rules & {counts3(rs)} & & n\.s\.")
    rp = tc[("certified", "cov", "vsf_partial", "rules_disjoint")]
    ck.expect("tab:tests certified pooled", rf"certified, pooled \({rp['tables']}\) & coverage & disjoint rules & {counts3(rp)} & & n\.s\.")
    for second in ("vsf", "rules"):
        r = tc[("certified", "cov", "vsf_partial", second)]
        ck.expect(f"tab:tests certified pooled {second}",
                  rf"certified, pooled \({r['tables']}\) & coverage & {labels[second]} & {counts3(r)} & & {p_txt(float(r['p_holm_testable']))}\\\\")
    if any(float(x["p_holm"]) < 0.05 for k, x in tp.items() if k[0] == "certified"):
        ck.failures.append("tests: a certified pair of the study now differs after Holm; rewrite 'no pair differs'")
    if float(rp["p_holm_testable"]) < 0.05:
        ck.failures.append("tests: certified pooled partial vs disjoint is now significant")
    rc_, rn_ = tg[("purity", "cov", "vsf_partial", "rules_disjoint")], tg[("purity", "net", "vsf_partial", "rules_disjoint")]
    ck.expect("readings: observed",
              rf"one schema gives up a little coverage to free disjoint rules \(\${abs(100 * float(rc_['mean_difference'])):.1f}\$ points on the pooled set\) and gains more net coverage \(\${100 * float(rn_['mean_difference']):.1f}\$ points\)")
    ck.expect("readings: all pairs",
              rf"the coverage difference is no longer significant \(\${float(rc_['p_holm']):.2f}\$\) and the net-coverage difference stays significant \(\${float(rn_['p_holm']):.3f}\$\)")
    ck.expect("readings: certified raw p", rf"\(raw \$p={float(rs['p']):.2f}\$ and \${float(rp['p']):.2f}\$\)")
    if any(x["p_holm_testable"] not in ("", "nan") and float(x["p_holm_testable"]) < 0.05 for k, x in tc.items() if k[1] == "net"):
        ck.failures.append("tests: a certified pooled net-coverage pair now differs; rewrite 'On net coverage no pair differs'")

    # =====================================================================
    # compactness (Section 6.3)
    # =====================================================================
    comp = parse_compactness(PAPER / "tables" / "compactness_splits_B32.tex")
    po, ro = comp[("purity", "partial centres")], comp[("purity", r"rules$_{\mathrm{disj}}$")]
    pc, rc = comp[("certified", "partial centres")], comp[("certified", r"rules$_{\mathrm{disj}}$")]
    if not po["columns"] / ro["columns"] < 0.5:
        ck.failures.append("compactness: 'fewer than half of the columns' no longer matches the table")
    ck.expect("compactness: observed",
              rf"reach {pct(po['coverage'] / ro['coverage'])}\\,\\% of the coverage of free disjoint rules \(\${po['coverage']:.2f}\$ against \${ro['coverage']:.2f}\$\) "
              rf"with {pct(po['conditions'] / ro['conditions'])}\\,\\% of the conditions \(\${po['conditions']:.1f}\$ against \${ro['conditions']:.1f}\$\) "
              rf"and fewer than half of the columns \(\${po['columns']:.1f}\$ against \${ro['columns']:.1f}\$\)")
    cs_paper = read_csv(RESULTS / "compactness_splits_paper.csv")
    def one_grid_share(selection: str) -> str:
        return pct(mean(float(r["share_one_grid"]) for r in cs_paper
                        if r["selection"] == selection and r["budget"] == "32" and r["method"] == "rules_disjoint"))
    ck.expect("compactness: observed grids", rf"would need \${ro['grids']:.1f}\$ grids to be shown and fit one grid on {one_grid_share('purity')}\\,\\% of the splits")
    ck.expect("compactness: certified",
              rf"\${pc['coverage']:.2f}\$ against \${rc['coverage']:.2f}\$ coverage, \${pc['conditions']:.1f}\$ against \${rc['conditions']:.1f}\$ conditions, \${pc['columns']:.1f}\$ against \${rc['columns']:.1f}\$ columns")
    ck.expect("compactness: certified grids", rf"need \${rc['grids']:.1f}\$ grids and fit one grid on {one_grid_share('certified')}\\,\\% of the splits")

    def ct_rows(name: str) -> Dict[Tuple[str, str, str], Row]:
        return {(r["selection"], r["measure"], r["second"]): r for r in read_csv(RESULTS / f"compactness_tests_{name}.csv")}

    def hp(r: Row) -> str:
        v = float(r["p_holm_testable"])
        return "0.0001" if v < 0.00005 else (f"{v:.4f}" if v < 0.001 else f"{v:.3f}")
    cpt = ct_rows("paper")
    c_, k_, g_, gr_ = (cpt[("purity", m, "rules_disjoint")] for m in ("conditions", "columns", "grids", "groups"))
    ck.expect("compactness: tables",
              rf"conditions \(\${float(c_['mean_first']):.1f}\$ against \${float(c_['mean_second']):.1f}\$; Holm \$p={hp(c_)}\$\), "
              rf"columns \(\${float(k_['mean_first']):.1f}\$ against \${float(k_['mean_second']):.1f}\$; \${hp(k_)}\$\), "
              rf"grids \(\${float(g_['mean_first']):.2f}\$ against \${float(g_['mean_second']):.2f}\$; \${hp(g_)}\$\) and groups \(\${hp(gr_)}\$\)")
    if max(float(x["p_holm_testable"]) for x in (c_, k_, g_, gr_)) >= 0.05:
        ck.failures.append("compactness: an observed-purity measure is no longer significant")
    cct = ct_rows("grid_certified+large_real_certified")
    g2, k2 = cct[("certified", "grids", "rules_disjoint")], cct[("certified", "columns", "rules_disjoint")]
    if g2["second_better"] == "0":
        ck.expect("compactness: certified tables",
                  rf"on the {g2['tables']} pooled tables they need fewer grids on {g2['first_better']} tables and more on none \(\${float(g2['mean_first']):.2f}\$ against \${float(g2['mean_second']):.2f}\$; Holm \$p={float(g2['p_holm_testable']):.3f}\$\) "
                  rf"and name fewer columns on {k2['first_better']} and more on {k2['second_better']} \(\${float(k2['mean_first']):.2f}\$ against \${float(k2['mean_second']):.2f}\$; \$p={float(k2['p_holm_testable']):.2f}\$\)")
    else:
        ck.failures.append("compactness: certified grids now worse on some table; rewrite 'more on none'")
    if any(float(r["p_holm_testable"]) < 0.05 for key, r in cct.items() if key[2] == "rules_disjoint" and key[1] != "coverage"):
        ck.failures.append("compactness: a certified difference is now significant; rewrite the abstract and Section 6.3")

    # =====================================================================
    # fixed grid of floors (Section 6.3)
    # =====================================================================
    gr = read_csv(RESULTS / "pairwise_grid.csv")
    cg = read_csv(RESULTS / "pairwise_grid_certified.csv")
    gr32 = [r for r in gr if r["budget"] == "32"]
    g_targets = len({(r["dataset"], r["positive"]) for r in gr})
    ck.expect("grid: pairs", rf"each of the {g_targets} \(table, target value\) pairs")
    cgp, cgph = counts(cg, "partial_vs_rules_disjoint"), counts(cg, "partial_vs_rules_disjoint_holm")
    cg_conf = len({(r["dataset"], r["positive"], r["tau"]) for r in cg})
    ck.expect("grid: certified",
              rf"\({cg_conf} informative configurations, {len(cg)} comparisons\)\. Partial centres tie free disjoint rules in {cgp['=']} comparisons, win {cgp['+']} and lose {cgp['-']} "
              rf"\({cgph['=']}, {cgph['+']} and {cgph['-']} after Holm\)")
    cg32 = [r for r in cg if r["budget"] == "32"]
    ck.expect("grid: certified union", rf"The held-out union reaches \$\\tau\$ in {pct(mean(floats(cg32, 'purity_ok_partial')))}\\,\\% of the splits")
    at07 = {(r["dataset"], r["positive"]) for r in cg if r["tau"] == "0.7"}
    ck.expect("grid: reach at 0.7", rf"At \$\\tau=0.7\$ the certificate is non-empty on {len(at07)} of the {g_targets} pairs")
    gp, gph, gpv = counts(gr, "partial_vs_rules_disjoint"), counts(gr, "partial_vs_rules_disjoint_holm"), counts(gr, "partial_vs_vsf")
    if gpv["-"] == 0:
        ck.expect("grid: observed",
                  rf"\({n_configs(gr)} informative configurations, {len(gr)} comparisons\)\. Partial centres lose to free disjoint rules in {gp['-']} comparisons and win {gp['+']} "
                  rf"\({gph['-']} and {gph['+']} after Holm\); they are better than the full grid in {gpv['+']} and never worse")
    else:
        ck.failures.append("grid: partial centres now worse than the full grid")

    def floor_mean(tau: str, m: str, column: str) -> int:
        return round(100 * mean(floats([r for r in gr32 if float(r["tau"]) == float(tau) and r["m"] == m], column)))
    net = {m: [floor_mean("0.9", m, c) for c in ("net_vsf", "net_partial", "net_rules_disjoint")] for m in ("1", "20")}
    def signed(x: int) -> str:
        return f"\\${x}\\$" if x < 0 else str(x)
    ck.expect("grid: net at 0.9",
              rf"goes from {net['1'][0]}, {net['1'][1]} and {signed(net['1'][2])} points .*?at \$m=1\$ to {net['20'][0]}, {net['20'][1]} and {net['20'][2]} at \$m=20\$")
    okf = [floor_mean("0.9", "1", c) for c in ("purity_ok_vsf", "purity_ok_partial", "purity_ok_rules_disjoint")]
    ck.expect("grid: purity at 0.9, m=1", rf"reaches \$\\tau\$ in {okf[0]}, {okf[1]} and {okf[2]}\\,\\% of the splits")

    # =====================================================================
    # Section 6.4: trees and rule lists (Table tab:baselines and text)
    # =====================================================================
    def wl(rows: List[Row], col: str) -> str:
        c = counts(rows, col)
        return f"{c['+']} / {c['-']}"
    def cov2(rows32: List[Row], other: str, key: str = "cov") -> str:
        return f"{mean(floats(rows32, f'{key}_partial')):.2f} / {mean(floats(rows32, f'{key}_{other}')):.2f}"
    ck.expect("baselines: CART obs", rf"purity & CART & {wl(obs, 'partial_vs_tree')} &")
    ck.expect("baselines: CART cert", rf"certified & CART & {wl(cert, 'partial_vs_tree')} &")
    to_o = [r for r in obs if r.get("cov_tree_opt", "") not in ("", "nan")]
    to_c = [r for r in cert if r.get("cov_tree_opt", "") not in ("", "nan")]
    for sel, rows in (("purity", to_o), ("certified", to_c)):
        r32 = [r for r in rows if r["budget"] == "32"]
        ck.expect(f"baselines: tree_opt {sel}", rf"{sel} & optimal tree & {wl(rows, 'partial_vs_tree_opt')} & {cov2(r32, 'tree_opt')} & {cov2(r32, 'tree_opt', 'net')}")
    for sel, rows, rows32 in (("purity", obs, obs32), ("certified", cert, cert32)):
        ck.expect(f"baselines: SSD++ {sel}", rf"{sel} & SSD\+\+ & {wl(rows, 'partial_vs_ssdpp')} & {cov2(rows32, 'ssdpp')} & {cov2(rows32, 'ssdpp', 'net')}")
    w_o = [r for r in obs if r.get("cov_wracc", "") not in ("", "nan")]
    w_c = [r for r in cert if r.get("cov_wracc", "") not in ("", "nan")]
    wo32 = [r for r in w_o if r["budget"] == "32"]
    ck.expect("baselines: WRAcc obs", rf"purity & WRAcc list \(with floor\) & {wl(w_o, 'partial_vs_wracc')} & {cov2(wo32, 'wracc')}")
    raw = counts(w_o, "partial_vs_wracc_raw")
    ck.expect("baselines: WRAcc raw", rf"purity & WRAcc list \(no floor\) & -- / {raw['-']} & {cov2(wo32, 'wracc_raw')}")
    ck.expect("baselines: WRAcc cert", rf"certified & WRAcc list \(with floor\) & {wl(w_c, 'partial_vs_wracc')} &")
    ck.expect("WRAcc: purity", rf"the union reaches \$\\tau\$ in {pct(mean(floats(w_o, 'purity_ok_wracc')))}\\,\\% against {pct(ok_p)}\\,\\% of the splits")
    zero = sum(1 for r in wo32 if float(r["purity_ok_wracc_raw"]) == 0.0)
    ck.expect("WRAcc: raw", rf"covers far more \(\${mean(floats(wo32, 'cov_wracc_raw')):.2f}\$ at \$B=32\$\) with a union that reaches \$\\tau\$ in {pct(mean(floats(w_o, 'purity_ok_wracc_raw')))}\\,\\% of the splits, and in none on {zero} of the {len(wo32)} configurations")
    if to_o:
        tmo = [float(r["tree_opt_timeouts"]) for r in to_o if r["dataset"] == "connect_4" and r["budget"] == "32"]
        if tmo:
            ck.expect("tree_opt: connect_4 timeouts", rf"reached the ten-minute limit on {pct(min(tmo))}--{pct(max(tmo))}\\,\\% of the splits")

    # CART on titanic and the greedy chain
    tt = next(r for r in cert32 if r["dataset"] == "titanic")
    ck.expect("CART titanic", rf"it scores {100 * float(tt['cov_tree']):.1f} against {100 * float(tt['cov_partial']):.1f} points of coverage")
    gr_o, gr_c = counts(obs, "vsf_vs_greedy"), counts(cert, "vsf_vs_greedy")
    if gr_o["-"] == 0 and gr_c["-"] == 0:
        ck.expect("greedy chain", rf"worse than the exhaustive search in {gr_o['+']} of {n_obs} comparisons under observed-purity selection and in {gr_c['+']} of {n_cert} under certified selection, and never better")
    else:
        ck.failures.append("greedy chain: now better than the exhaustive search somewhere")
    cho = next(r for r in obs32 if r["dataset"] == "chess_krkp")
    if pct(float(cho["cov_greedy"])) == pct(float(ch["cov_greedy"])):
        ck.expect("greedy chain: chess", rf"never leaves the one-column winner \({pct(float(ch['cov_greedy']))}\\,\\% against {pct(float(cho['cov_vsf']))}\\,\\% and {pct(float(ch['cov_vsf']))}\\,\\%\)")
    else:
        ck.failures.append("greedy chain: chess greedy coverage now differs between the selection rules")

    # SSD++ held-out purity (comparison_summary, real tables, B = 32)
    def purity_mean(sel: str, method: str) -> float:
        return mean(float(r["purity"]) for r in cs if r["selection"] == sel and r["method"] == method and r["budget"] == "32"
                    and not r["dataset"].startswith("synthetic") and r["purity"] not in ("", "nan"))
    ck.expect("SSD++ purity",
              rf"\(\${purity_mean('certified', 'ssdpp'):.2f}\$ under certified and \${purity_mean('purity', 'ssdpp'):.2f}\$ under observed-purity selection, "
              rf"against \${purity_mean('certified', 'vsf_partial'):.2f}\$ and \${purity_mean('purity', 'vsf_partial'):.2f}\$\)")

    # net coverage means over all comparisons
    no = {k: mean(floats(obs, k)) for k in ("net_vsf", "net_partial", "net_rules_disjoint", "net_tree", "net_rules")}
    ck.expect("net means, observed",
              rf"mean net coverage is \${no['net_vsf']:.2f}\$ for the full grid and for partial centres, \${no['net_rules_disjoint']:.2f}\$ for disjoint rules and CART, and \${no['net_rules']:.2f}\$ for overlapping rules")
    if f"{no['net_vsf']:.2f}" != f"{no['net_partial']:.2f}" or f"{no['net_rules_disjoint']:.2f}" != f"{no['net_tree']:.2f}":
        ck.failures.append("net means: the pairs that share a value no longer do")
    ncv = [mean(floats(cert, k)) for k in ("net_vsf", "net_partial", "net_rules_disjoint", "net_rules")]
    ck.expect("net means, certified", rf"the grid and rule methods are level \(\${min(ncv):.2f}\$--\${max(ncv):.2f}\$\)")

    # =====================================================================
    # Appendix C: exact packing
    # =====================================================================
    pk = read_csv(RESULTS / "packing_exact.csv")
    pko = [r for r in pk if r["selection"] == "purity"]
    pkc = [r for r in pk if r["selection"] == "certified"]
    def gapm(rows: List[Row], kind: str) -> float:
        return 100 * mean(float(r[f"{kind}_exact"]) - float(r[f"{kind}_greedy"]) for r in rows)
    def gapx(rows: List[Row], kind: str) -> float:
        return max(100 * (float(r[f"{kind}_exact"]) - float(r[f"{kind}_greedy"])) for r in rows)
    unsolved = sum(1 for r in pk if r["partial_exact_status"] != "optimal" or r["rules_disj_exact_status"] != "optimal")
    if unsolved == 0:
        ck.expect("packing: instances", rf"{len(pk)} \(configuration, split, budget\) instances, all solved to proven optimality")
    else:
        ck.failures.append("packing: some integer programs are no longer solved to optimality")
    ck.expect("packing: certified",
              rf"within \${gapm(pkc, 'partial'):.2f}\$ points of the optimum on average for partial centres \(largest gap \${gapx(pkc, 'partial'):.1f}\$\) "
              rf"and within \${gapm(pkc, 'rules_disj'):.2f}\$ for disjoint rules \(largest \${gapx(pkc, 'rules_disj'):.1f}\$\)")
    ck.expect("packing: observed", rf"the mean gap is \${gapm(pko, 'partial'):.1f}\$ points for partial centres and \${gapm(pko, 'rules_disj'):.1f}\$ for disjoint rules")
    def between(rows: List[Row], which: str) -> float:
        return 100 * mean(float(r[f"rules_disj_{which}"]) - float(r[f"partial_{which}"]) for r in rows)
    ck.expect("packing: exact vs greedy", rf"\(\${between(pko, 'exact'):.1f}\$ against \${between(pko, 'greedy'):.1f}\$ points on average over these instances\)")

    return ck.report()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tex", type=Path, default=PAPER / "main_readable.tex")
    args = ap.parse_args()
    return run(args.tex)


if __name__ == "__main__":
    raise SystemExit(main())
