"""Paper figures (plan: paper/03_sekiller/SEKIL_PLANI.md). Every number is read from paper/01_bulgular/*.csv.

    .venv\\Scripts\\python.exe scripts/figures/paper_figures.py            # all
    .venv\\Scripts\\python.exe scripts/figures/paper_figures.py fig1 s1   # selected

Static PNG (300 dpi) + PDF for the journal; text in English. Palette: reference categorical slots 1-3
(blue / orange / aqua; at most three hues per panel, validated all-pairs) plus neutral gray; identity is also carried
by marker shape or a direct label, never by colour alone.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
B = ROOT.parent / "paper" / "01_bulgular"
OUT = ROOT.parent / "paper" / "03_sekiller"
BLUE, ORANGE, AQUA, GRAY, LIGHT = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#d9d9d9"
INK, INK2 = "#191919", "#666666"
CLS = {"phenotype explains": (BLUE, "o"), "indeterminate": (GRAY, "s"), "beyond phenotype": (ORANGE, "^")}
SRC = {"Arslan 2024": (BLUE, "o"), "Kather 2020": (ORANGE, "s"), "CHIEF 2024": (AQUA, "^")}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "savefig.dpi": 300,
    "axes.titleweight": "bold", "axes.titlelocation": "left"})
MM = 1 / 25.4
SOURCES: dict[str, list[str]] = {}


def read(name):
    SOURCES.setdefault(CURRENT[0], []).append(name)
    p = B / name
    if not p.exists():
        p = next((ROOT.parent / "paper").rglob(name), p)
    return pd.read_csv(p)


CURRENT = [""]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("saved", name, "<-", ", ".join(dict.fromkeys(SOURCES.get(CURRENT[0], []))))


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#ececec", lw=0.5, zorder=0)


def ceiling_band(ax, lo=0.4, hi=1.0):
    x = np.linspace(lo, hi, 2)
    ax.plot(x, x, color=INK2, lw=0.6, zorder=1)
    ax.fill_between(x, x, x + 0.02, color="#efefef", zorder=0, lw=0)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")


def letter(ax, s):
    ax.set_title(s, loc="left", fontsize=9, fontweight="bold", pad=4)


# ---------------------------------------------------------------- Figure 1
def fig1():
    oof = read("breast_ceiling_oof.csv").set_index("phenotype")
    lk = read("sizinti_kontrolu.csv")
    dw = read("dawood_bagimsiz_test.csv")
    ti = read("titan_pankanser_guncel.csv")
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 70 * MM), gridspec_kw={"width_ratios": [1.0, 1.0, 0.85], "wspace": 0.75})

    ax = axs[0]
    rows = [("PAM50", oof.loc["PAM50"]), ("PAM50 × histology", oof.loc["PAM50 x histology"]),
            ("PAM50 × histology × ER", oof.loc["PAM50 x histology x ER"])]
    for i, (lab, r) in enumerate(rows):
        ax.errorbar(r.oof_site10, i, xerr=[[r.oof_site10 - r.oof_site10_lo], [r.oof_site10_hi - r.oof_site10]],
                    fmt="s", color=GRAY, ms=4.5, lw=1, capsize=0, zorder=3)
    seeds = lk[lk.comparison.str.startswith("seed")]
    main = lk[lk.comparison.str.contains("main")].iloc[0]
    y = len(rows)
    ax.scatter(seeds.auc_model, [y] * len(seeds), s=10, facecolor="white", edgecolor=BLUE, lw=0.8, zorder=3)
    ax.scatter([main.auc_model], [y], s=30, color=BLUE, zorder=4)
    ax.axvline(main.auc_ceiling, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks(range(y + 1), [r[0] for r in rows] + ["MIL, H-optimus\n(single-seed mean)"])
    ax.set_xlim(0.58, 0.72); ax.set_xlabel("AUC, PIK3CA (out-of-fold, hospital-grouped)")
    ax.invert_yaxis(); grid(ax, "x")
    ax.text(0.5, -0.36, f"MIL − ceiling (PAM50 × histology) = {main.delta:+.3f}\n95% CI {main.lo:+.3f} to {main.hi:+.3f}, p = {main.p:.2f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.2, color=INK)
    ax.text(0.5, -0.55, "grey: image-free ceiling (95% CI); open: single seeds",
            transform=ax.transAxes, ha="center", va="top", fontsize=5.8, color=INK2)
    letter(ax, "a  MIL vs ceiling (n = 943)")

    ax = axs[1]
    dw = dw.sort_values("auc")
    names = dw.model.str.replace("_", "-").tolist()
    yy = np.arange(len(dw))
    ax.errorbar(dw.auc, yy - 0.15, xerr=[dw.auc - dw.auc_lo, dw.auc_hi - dw.auc], fmt="o", color=BLUE, ms=4, lw=1,
                capsize=0, label="PIK3CA AUC", zorder=3)
    ax.errorbar(dw.auc_within_pam50xhist, yy + 0.15, xerr=[dw.auc_within_pam50xhist - dw.within_lo, dw.within_hi - dw.auc_within_pam50xhist],
                fmt="s", color=ORANGE, ms=4, lw=1, capsize=0, label="within PAM50 × histology strata", zorder=3)
    ax.axvline(dw.ceiling_site10.iloc[0], color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.text(dw.ceiling_site10.iloc[0] + 0.003, -0.55, "ceiling", fontsize=6, color=INK2)
    ax.axvline(0.5, color=LIGHT, lw=0.6)
    ax.set_yticks(yy, names); ax.set_xlim(0.48, 0.72); ax.set_ylim(-0.7, len(dw) - 0.4)
    ax.set_xlabel("AUC (918 shared patients)"); grid(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.25), ncol=1, handletextpad=0.3)
    letter(ax, "b  Dawood et al. models")

    ax = axs[2]
    r = ti[(ti.cancer == "BRCA") & (ti.gene == "PIK3CA")].iloc[0]
    vals = [("image", r.auc, BLUE), ("LumA\nscore", r.proxy_best_auc, AQUA),
            ("ceiling", r.ceil_ext_plus, GRAY)]
    for i, (lab, v, c) in enumerate(vals):
        ax.bar(i, v - 0.5, bottom=0.5, color=c, width=0.62, zorder=3)
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=6.2)
    ax.errorbar(0, r.auc, yerr=[[r.auc - r.auc_lo], [r.auc_hi - r.auc]], color=INK, lw=0.8, capsize=0, zorder=4)
    ax.set_xticks(range(3), [v[0] for v in vals]); ax.set_ylim(0.5, 0.76); ax.set_ylabel("AUC for PIK3CA")
    ax.text(0.5, -0.3, f"image added to phenotype:\n{r.inc:+.3f} ({r.inc_lo:+.3f} to {r.inc_hi:+.3f})",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.2)
    grid(ax)
    letter(ax, "c  TITAN (n = 1023)")
    save(fig, "Sekil1_meme_PIK3CA")


# ---------------------------------------------------------------- Figure 2
def fig2():
    p = read("v5_yayimlanmis_ciftler.csv")
    s = read("v5_yayimlanmis_ozet.csv")
    fig = plt.figure(figsize=(180 * MM, 105 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1, 1], wspace=1.05, hspace=0.75)
    ax = fig.add_subplot(gs[:, 0])
    q = p[p.sig & p.ceilsite_ext_plus_v5.notna()]
    ceiling_band(ax, 0.4, 1.0)
    for src, (c, m) in SRC.items():
        d = q[q.source == src]
        ax.scatter(d.ceilsite_ext_plus_v5, d.auc, s=9, marker=m, facecolor=c, edgecolor="white", lw=0.3, alpha=0.9,
                   label=f"{src.split()[0]} et al. ({len(d)})", zorder=3)
    for src, c, g, off in [("Arslan 2024", "BRCA", "PIK3CA", (0.80, 0.45)), ("CHIEF 2024", "LUAD", "EGFR", (0.50, 0.45))]:
        d = q[(q.source == src) & (q.cancer_ == c) & (q.gene == g)]
        x0, y0 = d.ceilsite_ext_plus_v5.iloc[0], d.auc.iloc[0]
        ax.scatter([x0], [y0], s=40, facecolor="none", edgecolor=INK, lw=0.8, zorder=4)
        ax.annotate(f"{c} {g}\n({src.split()[0]})", (x0, y0), off, textcoords="data", fontsize=5.8,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
    ax.set_xlabel("Image-free phenotype ceiling\n(AUC, no TMB)"); ax.set_ylabel("Published image AUC")
    ax.legend(loc="upper left", handletextpad=0.2, markerscale=1.4, ncol=1, borderaxespad=0.1)
    letter(ax, "a  Significant pairs")

    ax = fig.add_subplot(gs[0, 1])
    rows = []
    for src in SRC:
        for layer, short in [("significant", "all significant"), ("significant, non-hypermutator", "non-hypermutator")]:
            r = s[(s.source == src) & (s.layer == layer)].iloc[0]
            rows.append((f"{src.split()[0]}: {short} ({int(r.pairs)})", r.not_pass_no_tmb_v5 * 100, r.not_pass_tmb_v5 * 100, SRC[src][0]))
    yy = np.arange(len(rows))
    for i, (lab, a, b, c) in enumerate(rows):
        ax.plot([a, b], [i, i], color=LIGHT, lw=1.2, zorder=2)
        ax.scatter([a], [i], s=22, color=c, marker="o", zorder=3)
        ax.scatter([b], [i], s=22, facecolor="white", edgecolor=c, lw=1, marker="s", zorder=3)
    ax.set_yticks(yy, [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("% of pairs with image AUC\nnot above ceiling + 0.02"); grid(ax, "x")
    h = [plt.Line2D([], [], marker="o", ls="", color=INK2, label="ceiling without TMB"),
         plt.Line2D([], [], marker="s", ls="", mfc="white", mec=INK2, label="ceiling with TMB")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.0, 1.0), ncol=1, handletextpad=0.2)
    letter(ax, "b  Share not above ceiling")

    ax = fig.add_subplot(gs[1, 1])
    genes = ["EGFR", "STK11", "KEAP1", "KRAS"]
    for i, g in enumerate(genes):
        d = p[(p.cancer_ == "LUAD") & (p.gene == g)]
        v4, v5 = d.ceilsite_ext_plus_v4.iloc[0], d.ceilsite_ext_plus_v5.iloc[0]
        ax.annotate("", (i - 0.18, v5), (i - 0.18, v4), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.1, mutation_scale=7))
        ax.scatter([i - 0.18], [v4], s=14, facecolor="white", edgecolor=GRAY, lw=1, zorder=3)
        for src, (c, m) in SRC.items():
            e = d[d.source == src]
            if len(e):
                ax.scatter([i + 0.15], e.auc, s=16, marker=m, color=c, edgecolor="white", lw=0.3, zorder=4)
    ax.set_xticks(range(4), genes); ax.set_ylim(0.45, 0.75); ax.set_xlim(-0.6, 3.5)
    ax.set_ylabel("AUC (LUAD)"); grid(ax)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=GRAY, label="ceiling v4 → v5 (arrow)")]
    h += [plt.Line2D([], [], marker=m, ls="", color=c, label=k.split()[0] + " image AUC") for k, (c, m) in SRC.items()]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.0, 1.0), ncol=1, handletextpad=0.2)
    letter(ax, "c  Lung: ceiling v4 → v5")
    save(fig, "Sekil2_yayimlanmis_AUC_tavan")


# ---------------------------------------------------------------- Figure 3
def fig3():
    t = read("titan_pankanser_guncel.csv")
    s = read("titan_guncel_ozet.csv")
    lu = read("titan_luad_duyarlilik.csv")
    fig = plt.figure(figsize=(180 * MM, 66 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.9, 0.95], wspace=0.75)
    ax = fig.add_subplot(gs[0])
    q = t[t.significant & t.ceil_ext_plus.notna()]
    ceiling_band(ax, 0.4, 1.0)
    for c, (col, m) in CLS.items():
        d = q[q["class"] == c]
        ax.scatter(d.ceil_ext_plus, d.auc, s=np.clip(d.pos, 20, 400) / 8, marker=m, facecolor=col, edgecolor="white",
                   lw=0.3, alpha=0.85, label=f"{c} ({len(d)})", zorder=3 if c != "indeterminate" else 2)
    ax.set_xlabel("Image-free phenotype ceiling (AUC, no TMB)"); ax.set_ylabel("TITAN image AUC")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), handletextpad=0.2, title="class (pre-stated rule)", title_fontsize=6)
    ax.text(0.42, 0.97, f"{len(q)} pairs with image AUC lower CI > 0.5,\n23 cancers; marker size ∝ mutants", fontsize=5.8, color=INK2, va="top")
    letter(ax, "a  TITAN, image vs ceiling")

    ax = fig.add_subplot(gs[1])
    u = s[(s.version == "updated: v5 where variables were added") & (s.min_mutants == 20)]
    labs = {"all pairs": "all pairs", "image significant (AUC lower CI > 0.5)": "image significant",
            "significant, non-hypermutator": "significant,\nnon-hypermut."}
    for i, (layer, lab) in enumerate(labs.items()):
        r = u[u.layer == layer].iloc[0]
        left = 0
        for col, c in [("phenotype_explains", BLUE), ("indeterminate", GRAY), ("beyond_phenotype", ORANGE)]:
            v = r[col] * 100
            ax.barh(i, v, left=left, color=c, height=0.6, edgecolor="white", lw=1, zorder=3)
            if v >= 9:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=6, color="white" if c != GRAY else INK)
            left += v
        ax.text(103, i, f"n = {int(r.pairs)}", va="center", fontsize=6, color=INK2, clip_on=False)
    ax.set_yticks(range(3), list(labs.values())); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("% of pairs")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GRAY, ORANGE)]
    ax.legend(h, ["phenotype explains", "indeterminate", "beyond phenotype"], loc="upper left", bbox_to_anchor=(0, -0.22), ncol=1,
              handlelength=1)
    letter(ax, "b  Class shares")

    ax = fig.add_subplot(gs[2])
    genes = ["EGFR", "STK11", "KEAP1", "KRAS"]
    for k, (sub, c, m, dy) in enumerate([("all patients (v5)", GRAY, "o", -0.15), ("known expression subtype", BLUE, "s", 0.15)]):
        d = lu[lu.subset == sub].set_index("gene").loc[genes]
        ax.errorbar(d.inc, np.arange(4) + dy, xerr=[d.inc - d.inc_lo, d.inc_hi - d.inc], fmt=m, color=c, ms=4, lw=1,
                    capsize=0, label=f"{sub} (n = {int(d.n.iloc[0])})", zorder=3)
    ax.axvline(0, color=INK2, lw=0.6); ax.axvline(0.02, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(range(4), genes); ax.invert_yaxis()
    ax.set_xlabel("AUC added by image to phenotype (95% CI)"); grid(ax, "x")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), handletextpad=0.2)
    letter(ax, "c  LUAD, subtype known")
    save(fig, "Sekil3_TITAN_pankanser")


# ---------------------------------------------------------------- Figure 4
def fig4():
    g = read("grup_duzeyi_test.csv")
    msi = read("msi_pozitif_kontrol.csv")
    fu = read("chief_fuzyon_titan.csv")
    t = read("titan_pankanser_guncel.csv")
    pick = lambda c, l: g[(g["class"] == c) & (g.layer == l)].iloc[0]
    blocks = [
        ("Pooled across pairs (class not used)", [
            ("Non-hypermutator cancers, all significant pairs", pick("all significant (unconditional)", "non-hypermutator cancers")),
            ("  … known-appearance genes removed", pick("all significant (unconditional)", "non-hypermutator, known-appearance removed")),
            ("Hypermutator cancers, all significant pairs", pick("all significant (unconditional)", "hypermutator cancers"))]),
        ("Within class (conditional on the class definition)", [
            ("Indeterminate", pick("indeterminate", "all")),
            ("Phenotype explains", pick("phenotype explains", "all")),
            ("Beyond phenotype", pick("beyond phenotype", "all"))]),
    ]
    rows = []
    for title, items in blocks:
        rows.append(("H", title, None))
        for lab, r in items:
            rows.append(("P", f"{lab} ({int(r.pairs)} pairs)", (r.pooled_increment, r.ci_lo, r.ci_hi, None)))
    rows.append(("H", "Positive controls (single pairs, TITAN)", None))
    for _, r in msi[msi.auc.notna()].iterrows():
        rows.append(("C", f"MSI-H vs MSS, {r.cancer} ({int(r.pos)}/{int(r.n)})", (r.inc, r.inc_lo, r.inc_hi, r["class"])))
    r = fu[fu.auc.notna()].iloc[0]
    rows.append(("C", f"RET fusion, THCA ({int(r.pos)}/{int(r.n)})", (r.inc, r.inc_lo, r.inc_hi, r["class"])))
    for c, gn in [("THCA", "BRAF"), ("LIHC", "CTNNB1"), ("UVM", "GNA11")]:
        r = t[(t.cancer == c) & (t.gene == gn)].iloc[0]
        rows.append(("C", f"{gn} mutation, {c} ({int(r.pos)}/{int(r.n)})", (r.inc, r.inc_lo, r.inc_hi, r["class"])))

    fig, ax = plt.subplots(figsize=(150 * MM, 95 * MM))
    y = 0
    yt, yl = [], []
    for kind, lab, v in rows:
        if kind == "H":
            y += 0.4
            ax.text(-0.075, y, lab, fontsize=6.8, fontweight="bold", va="center", transform=ax.get_yaxis_transform(), ha="right")
            y += 1; continue
        est, lo, hi, cls = v
        col = BLUE if kind == "P" else ORANGE
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="D" if kind == "P" else "o", color=col, ms=3.8, lw=1.1, capsize=0, zorder=3)
        ax.text(1.01, y, f"{est:+.3f} ({lo:+.3f} to {hi:+.3f})" + (f"   {cls}" if cls else ""),
                transform=ax.get_yaxis_transform(), fontsize=5.8, va="center", color=INK)
        yt.append(y); yl.append(lab); y += 1
    ax.set_yticks(yt, yl); ax.set_ylim(y, -0.2)
    ax.axvline(0, color=INK2, lw=0.6); ax.axvline(0.02, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xscale("symlog", linthresh=0.05, linscale=1.6)
    ax.set_xticks([-0.02, 0, 0.02, 0.05, 0.1, 0.2, 0.3]); ax.set_xticklabels(["−0.02", "0", "0.02", "0.05", "0.1", "0.2", "0.3"])
    ax.set_xlim(-0.03, 0.42)
    ax.set_xlabel("AUC added by the image to the phenotype (95% CI; axis linear to 0.05, log above)")
    grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    save(fig, "Sekil4_grup_duzeyi_pozitif_kontrol")


# ---------------------------------------------------------------- Figure 5
def fig5():
    A = read("kiyaslama_auc_tablosu.csv").set_index("Task").T.astype(float)
    R = read("kiyaslama_gecerliligi.csv")
    sd = read("kiyaslama_sd_tablosu.csv")
    fig = plt.figure(figsize=(180 * MM, 135 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], wspace=0.35, hspace=0.45)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    for ax, mut, phens, lab, corner in [(axs[0], "CPTAC CRC BRAF", ["CPTAC CRC MSI", "CPTAC CRC Sidedness"], "a  CRC BRAF (CPTAC)", (0.03, 0.97, "left", "top")),
                                (axs[1], "CPTAC BRCA PIK3CA", ["CPTAC BRCA PGR"], "b  Breast PIK3CA (CPTAC)", (0.97, 0.03, "right", "bottom"))]:
        x = A[phens].mean(axis=1); yv = A[mut]
        r = R[(R.mutation_task == mut) & (R.phenotype_task == (phens[0] if len(phens) == 1 else "composite: " + " + ".join(phens)))].iloc[0]
        ax.scatter(x, yv, s=16, color=BLUE, edgecolor="white", lw=0.3, zorder=3)
        for name in ["CONCH", "Virchow2-CLS", "CHIEF", "PLIP", "H-optimus-0"]:
            ax.annotate(name, (x[name], yv[name]), (3, 2), textcoords="offset points", fontsize=5.2, color=INK2)
        ax.set_xlabel("Mean AUC, " + " + ".join(p.split()[-1] for p in phens) + " (same cohort)")
        ax.set_ylabel(f"AUC, {mut.split()[-1]} mutation")
        ax.text(corner[0], corner[1], f"Spearman ρ = {r.rho:.2f}\n95% CI {r.rho_lo:.2f} to {r.rho_hi:.2f}\n21 models",
                transform=ax.transAxes, ha=corner[2], va=corner[3], fontsize=6.2)
        grid(ax, "both"); letter(ax, lab)
    ax = axs[2]
    sd = sd.sort_values(["kind", "between_over_within_se"])
    yy = np.arange(len(sd))
    ax.scatter(sd.between_sd, yy, color=BLUE, s=16, marker="o", label="between models (SD of the 21 mean AUCs)", zorder=3)
    ax.scatter(sd.within_se_of_mean, yy, color=ORANGE, s=16, marker="s",
               label="within a model: SD across 5 folds / √5 (uncertainty of its mean)", zorder=3)
    ax.scatter(sd.within_sd, yy, facecolor="none", edgecolor=GRAY, s=14, marker="s", lw=0.6,
               label="within a model: SD across 5 folds", zorder=2)
    for i, r in enumerate(sd.itertuples()):
        ax.plot([r.between_sd, r.within_se_of_mean], [i, i], color=LIGHT, lw=1, zorder=1)
        ax.text(0.079, i, f"{r.between_over_within_se:.1f}×", va="center", fontsize=5.6, color=INK2)
    ax.text(0.0785, -0.75, "ratio\n(blue ÷ orange)", fontsize=5.2, color=INK2, va="top")
    ax.set_yticks(yy, [f"{t}  ({k})" for t, k in zip(sd.task, sd.kind)])
    ax.set_xlim(0, 0.086); ax.set_xticks(np.arange(0, 0.075, 0.01))
    ax.set_xlabel("SD of AUC"); grid(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, handletextpad=0.2, fontsize=5.8)
    letter(ax, "c  Spread of AUC between models vs within a model (Neidlinger et al., 21 models)")
    save(fig, "Sekil5_kiyaslama_gecerliligi")


# ---------------------------------------------------------------- Supplementary
def s1():
    h = read("pik3ca_ciftdikis_r7a_hoptimus.csv")
    p = read("pik3ca_ciftdikis_r7a_phikon.csv")
    oof = read("breast_ceiling_oof.csv").set_index("phenotype")
    ceil = oof.loc["PAM50 x histology", "oof_site10"]
    fig, ax = plt.subplots(figsize=(110 * MM, 62 * MM))
    rng = np.random.default_rng(0)
    for i, (name, d) in enumerate([("H-optimus", h), ("Phikon", p)]):
        sh = d[d.kind == "shuffled"].auc
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(sh)), sh, s=10, facecolor="white", edgecolor=GRAY, lw=0.8, zorder=3,
                   label="trained on labels shuffled within PAM50 × histology" if i == 0 else None)
        ax.hlines(sh.mean(), i - 0.2, i + 0.2, color=GRAY, lw=1.4, zorder=3)
        ax.text(i - 0.24, sh.mean(), f"{sh.mean():.3f}\n({len(sh)} runs)", ha="right", va="center", fontsize=5.6, color=INK2)
        seeds = d[d.kind == "real_seed"].auc
        ax.scatter([i + 0.35] * len(seeds), seeds, s=10, color=BLUE, zorder=3, label="real labels, single seeds" if i == 0 else None)
        ax.hlines(seeds.mean(), i + 0.27, i + 0.43, color=BLUE, lw=1.4)
        ens = d[d.kind == "real"].auc.iloc[0]
        ax.scatter([i + 0.5], [ens], s=18, marker="D", facecolor="white", edgecolor=ORANGE, lw=1, zorder=3,
                   label="real labels, 3-seed ensemble (topluluk)" if i == 0 else None)
    ax.axhline(ceil, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.text(1.62, ceil, f"phenotype ceiling\n{ceil:.3f}", fontsize=5.8, color=INK2, va="center")
    ax.set_xticks([0.15, 1.15], ["H-optimus", "Phikon"]); ax.set_xlim(-0.6, 1.95)
    ax.set_ylabel("AUC on the real PIK3CA labels"); grid(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, -0.45), ncol=1, handletextpad=0.3)
    save(fig, "EkS1_karistirma_7a")


def s2():
    c = read("chief_gigapath_tavan.csv")
    c = c[(c.study == "CHIEF") & c.auc_external.notna() & c.ceilsite_ext_plus.notna()].copy()
    c["above"] = c.auc > c.ceilsite_ext_plus + 0.02
    fig, ax = plt.subplots(figsize=(90 * MM, 85 * MM))
    ceiling_band(ax, 0.3, 1.0)
    ax.fill_between([0.3, 1], [0.3, 1], [0.32, 1.02], color="none")
    for flag, col, m, lab in [(False, BLUE, "o", "internal AUC ≤ ceiling + 0.02"), (True, ORANGE, "^", "internal AUC > ceiling + 0.02")]:
        d = c[c.above == flag]
        ax.scatter(d.auc, d.auc_external, s=14, marker=m, color=col, edgecolor="white", lw=0.3, label=f"{lab} ({len(d)})", zorder=3)
    for _, r in c[c.above & ((c.auc - c.auc_external) > 0.2)].iterrows():
        ax.annotate(f"{r.cancer} {r.gene}", (r.auc, r.auc_external), (3, -6), textcoords="offset points", fontsize=5.4, color=INK2)
    ax.axhline(0.5, color=LIGHT, lw=0.6)
    ax.set_xlabel("CHIEF internal AUC (TCGA)"); ax.set_ylabel("CHIEF external AUC")
    ax.legend(loc="upper left", handletextpad=0.2)
    save(fig, "EkS2_CHIEF_ic_dis")


def s3():
    p = read("chief_fuzyon_pairs.csv")
    p = p.sort_values(["cancer", "gene"])
    fig, ax = plt.subplots(figsize=(180 * MM, 60 * MM))
    x = np.arange(len(p)); w = 0.4
    ax.bar(x - w / 2, p.chief_mutated, w, color=BLUE, label="CHIEF 'mutated' (Suppl. Table 18)", zorder=3)
    ax.bar(x + w / 2, p.fusion_pos.fillna(0), w, color=ORANGE, label="TCGA fusion-positive (PanCanAtlas)", zorder=3)
    for i, r in enumerate(p.itertuples()):
        if r.pos_tcga < 10:
            ax.text(i, max(r.chief_mutated, 1) + 2, "*", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, [f"{c} {g}" for c, g in zip(p.cancer, p.gene)], rotation=90)
    ax.set_ylabel("Patients / slides"); grid(ax); ax.legend(loc="upper right")
    ax.text(0.0, 1.02, "*: fewer than 10 mutated patients in TCGA (insufficient sample)", transform=ax.transAxes, fontsize=5.8, color=INK2)
    save(fig, "EkS3_CHIEF_fuzyon_etiket")


def s4():
    k = read("v5_yayimlanmis_ciftler.csv")
    k = k[(k.source == "Kather 2020") & k.sig & k.ceilsite_ext_plus_v5.notna()]
    fig, ax = plt.subplots(figsize=(90 * MM, 85 * MM))
    ceiling_band(ax, 0.4, 1.0)
    for hm, col, m, lab in [(False, BLUE, "o", "non-hypermutator cancer"), (True, ORANGE, "s", "hypermutator cancer")]:
        d = k[k.hypermutator_cancer == hm]
        ax.scatter(d.ceilsite_ext_plus_v5, d.auc, s=16, marker=m, color=col, edgecolor="white", lw=0.3, label=f"{lab} ({len(d)})", zorder=3)
    for _, r in k[k.auc > k.ceilsite_ext_plus_v5 + 0.05].iterrows():
        ax.annotate(f"{r.cancer_} {r.gene}", (r.ceilsite_ext_plus_v5, r.auc), (3, 2), textcoords="offset points", fontsize=5, color=INK2)
    ax.set_xlabel("Phenotype ceiling (AUC, no TMB, v5)"); ax.set_ylabel("Kather 2020 image AUC")
    ax.legend(loc="lower right", handletextpad=0.2)
    ax.text(0.42, 0.97, "detectable pairs; labelled: image AUC > ceiling + 0.05", fontsize=5.6, color=INK2, va="top")
    save(fig, "EkS4_Kather2020")


def s5():
    d = read("dawood_diger_kanserler.csv")
    d = d[~d.circular.astype(bool)]
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 64 * MM), sharey=True)
    for ax, c in zip(axs, ["CRC", "UCEC", "LUAD"]):
        e = d[d.cancer == c]
        ceiling_band(ax, 0.3, 0.95)
        beyond = e.inc_no_tmb_lo > 0.02
        ax.scatter(e[~beyond].ceiling_no_tmb_site, e[~beyond].auc, s=10, color=BLUE, edgecolor="white", lw=0.3, label="increment lower CI ≤ 0.02", zorder=3)
        ax.scatter(e[beyond].ceiling_no_tmb_site, e[beyond].auc, s=14, marker="^", color=ORANGE, edgecolor="white", lw=0.3, label="increment lower CI > 0.02", zorder=3)
        for _, r in e[beyond].drop_duplicates("gene").iterrows():
            ax.annotate(r.gene, (r.ceiling_no_tmb_site, r.auc), (2, 2), textcoords="offset points", fontsize=5.2, color=INK2)
        ax.set_title(f"{c} ({e.gene.nunique()} genes × {e.model.nunique()} models)", fontsize=7)
        ax.set_xlabel("Phenotype ceiling (no TMB)")
    axs[0].set_ylabel("Dawood model AUC"); axs[0].legend(loc="upper left", handletextpad=0.2)
    save(fig, "EkS5_Dawood_diger")


def s6():
    q = read("grup_duzeyi_pozitif_ciftler.csv").sort_values("inc")
    fig, ax = plt.subplots(figsize=(110 * MM, 85 * MM))
    yy = np.arange(len(q))
    col = [ORANGE if h else BLUE for h in q.hypermutator_cancer]
    ax.errorbar(q.inc, yy, xerr=[q.inc - q.inc_lo, q.inc_hi - q.inc], fmt="none", ecolor=GRAY, lw=1, zorder=2)
    ax.scatter(q.inc, yy, c=col, s=14, marker="o", zorder=3)
    ax.set_yticks(yy, [f"{c} {g} ({p}/{n})" for c, g, p, n in zip(q.cancer, q.gene, q.pos, q.n)])
    ax.axvline(0, color=INK2, lw=0.6); ax.axvline(0.02, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel("AUC added by image to phenotype (95% CI)"); grid(ax, "x")
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label="non-hypermutator cancer"),
         plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="hypermutator cancer")]
    ax.legend(handles=h, loc="lower right")
    save(fig, "EkS6_18_cift")


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5, "s6": s6}



# ---------------------------------------------------------------- Table 1 (CSV + Markdown, not an image)
def table1():
    s = read("v5_yayimlanmis_ozet.csv")
    p = read("v5_yayimlanmis_ciftler.csv")
    t = read("titan_guncel_ozet.csv")
    ti = read("titan_pankanser_guncel.csv")
    dw = read("dawood_bagimsiz_test.csv")
    do = read("dawood_diger_kanserler_ozet.csv")
    fu = read("chief_fuzyon_pairs.csv")
    pct = lambda v: f"{100 * v:.0f}%"
    rows = []
    for src in SRC:
        a = s[(s.source == src) & (s.layer == "all pairs")].iloc[0]
        g = s[(s.source == src) & (s.layer == "significant")].iloc[0]
        h = s[(s.source == src) & (s.layer == "significant, non-hypermutator")].iloc[0]
        b = p[(p.source == src) & (p.cancer_ == "BRCA") & (p.gene == "PIK3CA")].iloc[0]
        rows.append({"Source": {"Arslan 2024": "Arslan et al. 2024", "Kather 2020": "Kather et al. 2020", "CHIEF 2024": "CHIEF (Wang et al. 2024)"}[src] + " (published AUCs)", "Pairs": int(a.pairs),
                     "Significant pairs": int(g.pairs), "Significant, non-hypermutator": int(h.pairs),
                     "Not above ceiling + 0.02, no TMB (sig. / sig. non-hyp.)": f"{pct(g.not_pass_no_tmb_v5)} / {pct(h.not_pass_no_tmb_v5)}",
                     "Not above ceiling + 0.02, with TMB (sig. / sig. non-hyp.)": f"{pct(g.not_pass_tmb_v5)} / {pct(h.not_pass_tmb_v5)}",
                     "Breast PIK3CA: image AUC / ceiling (no TMB)": f"{b.auc:.3f} / {b.ceilsite_ext_plus_v5:.3f}"})
    u = t[(t.version == "updated: v5 where variables were added") & (t.min_mutants == 20)].set_index("layer")
    b = ti[(ti.cancer == "BRCA") & (ti.gene == "PIK3CA")].iloc[0]
    g, h = u.loc["image significant (AUC lower CI > 0.5)"], u.loc["significant, non-hypermutator"]
    rows.append({"Source": "TITAN + logistic regression (this study)", "Pairs": int(u.loc["all pairs"].pairs),
                 "Significant pairs": int(g.pairs), "Significant, non-hypermutator": int(h.pairs),
                 "Not above ceiling + 0.02, no TMB (sig. / sig. non-hyp.)": f"{pct(g.did_not_pass_no_tmb)} / {pct(h.did_not_pass_no_tmb)}",
                 "Not above ceiling + 0.02, with TMB (sig. / sig. non-hyp.)": f"{pct(g.did_not_pass_tmb)} / {pct(h.did_not_pass_tmb)}",
                 "Breast PIK3CA: image AUC / ceiling (no TMB)": f"{b.auc:.3f} / {b.ceil_ext_plus:.3f}"})
    o = do[do.layer == "all pairs"]
    rows.append({"Source": "Dawood et al. (4 models; pairs = CRC + UCEC + LUAD per model)",
                 "Pairs": int(o.pairs.sum() / o.model.nunique()) if len(o) else "",
                 "Significant pairs": "—", "Significant, non-hypermutator": "—",
                 "Not above ceiling + 0.02, no TMB (sig. / sig. non-hyp.)": f"all pairs, by cancer × model: {pct(o.not_pass_noTMB_site.min())}–{pct(o.not_pass_noTMB_site.max())}",
                 "Not above ceiling + 0.02, with TMB (sig. / sig. non-hyp.)": f"all pairs: {pct(o.not_pass_TMB_site.min())}–{pct(o.not_pass_TMB_site.max())}",
                 "Breast PIK3CA: image AUC / ceiling (no TMB)": f"{dw.auc.min():.3f}–{dw.auc.max():.3f} / {dw.ceiling_site10.iloc[0]:.3f}"})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "Tablo1_denetim.csv", index=False)
    F = fu[["cancer", "gene", "chief_mutated", "chief_slides", "pos_tcga", "n_tcga", "fusion_pos", "rna_patients"]].copy()
    F.columns = ["Cancer", "Gene", "CHIEF 'mutated' (Suppl. Table 18)", "CHIEF slides", "TCGA mutated patients",
                 "TCGA patients (sequenced)", "TCGA fusion-positive patients", "TCGA patients (RNA-seq)"]
    F.to_csv(OUT / "Tablo1b_CHIEF_etiket.csv", index=False)

    def md(df):
        h = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
        return h + "".join("| " + " | ".join("" if pd.isna(v) else (f"{int(v)}" if isinstance(v, float) and float(v).is_integer() else str(v)) for v in r) + " |\n" for r in df.itertuples(index=False))
    text = ("# Tablo 1 (taslak)\n\n*Üretildi: `code\\scripts\\figures\\paper_figures.py table1`. Kaynaklar: "
            + ", ".join(f"`{x}`" for x in dict.fromkeys(SOURCES["table1"])) + ".*\n\n"
            "## Blok A — Denetim tablosu\n\nOranlar: görüntü AUC'si fenotip tavanının 0,02 üstüne çıkmayan çiftlerin payı "
            "(hastane gruplu katlar; v5 fenotipler).\n\n" + md(T) +
            "\n## Blok B — CHIEF \"hedefe yönelik tedavi genleri\": etiket sayıları (ana metne girip girmeyeceği yazımda kararlaştırılacak)\n\n" + md(F))
    (OUT / "Tablo1_denetim.md").write_text(text, encoding="utf-8")
    print(T.to_string(index=False))


FIGS["table1"] = table1



if __name__ == "__main__":
    for k in (sys.argv[1:] or FIGS):
        CURRENT[0] = k
        FIGS[k]()
