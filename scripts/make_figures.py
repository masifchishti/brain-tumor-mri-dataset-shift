"""make_figures.py version 2 (version 1 plus a fix of the vertical position of the mask outlines in Figures 8, S1 and S2). Draws every paper figure from the saved result tables (no model is trained or scored, no number is changed).
Reads the CSV tables written by notebooks 26 to 33 (and fig8_arrays.npz from notebook 36 for Figures 8, S1 and S2) by searching a root folder.
Writes PNG files at 400 dpi to /kaggle/working/figures. Plain matplotlib (3.7 or newer)."""
import os, glob, sys, json, hashlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9.0, "axes.labelsize": 9.0, "axes.titlesize": 9.0, "axes.titlelocation": "left",
    "axes.linewidth": 0.6, "axes.spines.right": False, "axes.spines.top": False, "legend.fontsize": 8.0, "legend.frameon": False, "patch.linewidth": 0.6,
    "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.bbox": "tight", "savefig.dpi": 400.0, "pdf.fonttype": 42, "ps.fonttype": 42})

ROOT = "/kaggle/input"
OUT = "/kaggle/working/figures"
COH = {"BraTS": "#0072B2", "Gazi": "#E69F00", "UCL": "#009E73"}
COHN = {"BraTS": "BraTS-MEN meningioma", "Gazi": "Gazi glioma", "UCL": "UCL pituitary"}
CO = ["BraTS", "Gazi", "UCL"]
GREY, LIGHT, META = "#555555", "#BBBBBB", "#6B6B6B"
LB = {c: COHN[c].replace(" ", "\n", 1) for c in CO}
USED = {}


def R(pattern):
    hits = sorted(set(glob.glob(f"{ROOT}/**/{pattern}", recursive=True)))
    hits = [h for h in hits if "/rq7_runs/" not in h]
    assert hits, f"table not found: {pattern} under {ROOT}"
    USED[pattern] = hits[0]
    return pd.read_csv(hits[0])


def panel_letter(ax, letter, dx=-0.2, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{name}"
    fig.savefig(path)
    plt.close(fig)
    print("saved", path, flush=True)


def fig2():
    t1 = R("t1_primary*.csv").set_index("cohort").loc[CO]
    t2 = R("t2_*.csv"); t2 = t2[t2.setting == 1]
    t3 = R("t3_*.csv"); t3 = t3[(t3.setting == 1) & t3.run.str.startswith("convnext_tiny")]
    allm = pd.concat([R("t1_primary*.csv"), t2])
    fig = plt.figure(figsize=(6.6, 5.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
    axa, axb, axc, axd = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for i, c in enumerate(CO):
        r = t1.loc[c]
        axa.plot([i - 0.14, i + 0.14], [r.d_int, r.d_ext], color=LIGHT, lw=1, zorder=1)
        axa.errorbar(i - 0.14, r.d_int, yerr=[[r.d_int - r.d_int_lo], [r.d_int_hi - r.d_int]], fmt="o", mfc="white", mec=GREY, color=GREY, ms=5, capsize=2, lw=1, zorder=3)
        axa.errorbar(i + 0.14, r.d_ext, yerr=[[r.d_ext - r.d_ext_lo], [r.d_ext_hi - r.d_ext]], fmt="o", color=COH[c], ms=5, capsize=2, lw=1, zorder=3)
    axa.set_xticks(range(3)); axa.set_xticklabels([LB[c] for c in CO]); axa.set_xlim(-0.6, 2.6)
    axa.set_ylim(-0.03, 1.05); axa.set_yticks(np.arange(0, 1.01, 0.2)); axa.set_ylabel("Patient accuracy")
    axa.legend(handles=[Line2D([], [], marker="o", mfc="white", mec=GREY, color=GREY, ls="", ms=5, label="Held-out Figshare"),
                        Line2D([], [], marker="o", color=META, ls="", ms=5, label="External cohort")], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=1, frameon=False)
    for i, c in enumerate(CO):
        r = t1.loc[c]
        axb.errorbar(r.delta_d, i, xerr=[[r.delta_d - r.delta_lo], [r.delta_hi - r.delta_d]], fmt="o", color=COH[c], ms=5, capsize=2, lw=1.2)
    axb.axvline(0, color=META, lw=0.8)
    axb.set_yticks(range(3)); axb.set_yticklabels([LB[c] for c in CO]); axb.set_ylim(2.6, -0.6)
    axb.set_xlim(-0.05, 1.0); axb.set_xlabel("Drop in patient accuracy\n(Holm-adjusted p = 0.003 in each cohort)")
    rng = np.random.default_rng(1)
    for i, c in enumerate(CO):
        v = t3[t3.cohort == c].patient_acc.to_numpy()
        axc.scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=14, color=COH[c], alpha=0.6, lw=0, zorder=2)
        axc.plot([i - 0.28, i + 0.28], [np.mean(v)] * 2, color="black", lw=1.6, zorder=3)
    axc.set_xticks(range(3)); axc.set_xticklabels([LB[c] for c in CO]); axc.set_xlim(-0.6, 2.6)
    axc.set_ylim(-0.03, 1.05); axc.set_yticks(np.arange(0, 1.01, 0.2)); axc.set_ylabel("External accuracy\n(one dot per run)")
    axc.legend(handles=[Line2D([], [], color="black", lw=1.6, label="Mean of 15 runs")], loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    mods = ["ConvNeXt-Tiny primary (15 runs)", "ResNet-50 seed 42", "ResNet-50 seed 42 without fold 2", "ResNet-50 seed 123 (added after the fold 2 flag)", "Swin-Tiny", "EfficientNet-B0 full precision"]
    lab = ["ConvNeXt-Tiny (primary)", "ResNet-50, seed 42", "ResNet-50, seed 42, no fold 2", "ResNet-50, seed 123", "Swin-Tiny", "EfficientNet-B0 (suppl.)"]
    for k, m in enumerate(mods):
        for j, c in enumerate(CO):
            r = allm[(allm.model == m) & (allm.cohort == c)].iloc[0]
            axd.errorbar(r.delta_d, k + (j - 1) * 0.22, xerr=[[r.delta_d - r.delta_lo], [r.delta_hi - r.delta_d]], fmt="o", color=COH[c], ms=3.5, capsize=1.5, lw=0.9, mfc=("white" if m.startswith("Eff") else COH[c]))
    axd.set_yticks(range(len(mods))); axd.set_yticklabels(lab); axd.set_ylim(len(mods) - 0.5, -0.6)
    axd.set_xlim(0, 1.0); axd.set_xlabel("Drop in patient accuracy")
    fig.legend(handles=[Line2D([], [], marker="o", color=COH[c], ls="", ms=4.5, label=COHN[c]) for c in CO], loc="outside lower center", ncols=3, frameon=False)
    for ax, L in zip([axa, axb, axc, axd], "abcd"): panel_letter(ax, L)
    save(fig, "figure2_main_result.png")


def fig3():
    t5 = R("t5_*.csv"); t5 = t5[t5.setting == 1]
    t6 = R("t6_*.csv"); t6 = t6[(t6.setting == 1) & (t6.unit == "patient")]
    t10 = R("t10_*.csv")
    fig = plt.figure(figsize=(6.6, 5.6), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    axa, axb, axc, axd = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    rs = [0.70, 0.80, 0.90, 0.95]
    for c in CO:
        s = t5[t5.cohort == c].sort_values("calibration_accept_r")
        axa.plot(s.calibration_accept_r, s.accepted_share, "-o", color=COH[c], ms=4, lw=1.2)
        axa.fill_between(s.calibration_accept_r, s.accepted_lo, s.accepted_hi, color=COH[c], alpha=0.2, lw=0)
        axb.plot(s.calibration_accept_r, s.accuracy_accepted, "-o", color=COH[c], ms=4, lw=1.2)
        axb.fill_between(s.calibration_accept_r, s.acc_accepted_lo, s.acc_accepted_hi, color=COH[c], alpha=0.2, lw=0)
        axb.axhline(s.accuracy_all.iloc[0], color=COH[c], ls=":", lw=1)
    for ax, yl in [(axa, "Share accepted"), (axb, "Accuracy if accepted")]:
        ax.set_xticks(rs); ax.set_xticklabels(["0.70", "0.80", "0.90", "0.95"]); ax.set_xlim(0.67, 0.98); ax.set_ylim(-0.03, 1.05); ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlabel("Accept rate on calibration patients"); ax.set_ylabel(yl)
    rows = [(c, a) for c in CO for a in (0.10, 0.05)]
    for k, (c, a) in enumerate(rows):
        for lvl, dy, fill in [("patient", -0.12, True), ("slice", 0.12, False)]:
            r = t6[(t6.cohort == c) & (t6.alpha == a) & (t6.threshold_level == lvl)].iloc[0]
            axc.errorbar(r.observed_coverage, k + dy, xerr=[[r.observed_coverage - r.cov_lo], [r.cov_hi - r.observed_coverage]], fmt="o", ms=4.5, capsize=1.5, lw=1, color=COH[c], mfc=(COH[c] if fill else "white"))
        axc.plot([1 - a] * 2, [k - 0.35, k + 0.35], color="black", lw=1.2)
    axc.set_yticks(range(len(rows))); axc.set_yticklabels([f"{c}, {int(round((1-a)*100))}%" for c, a in rows]); axc.set_ylim(len(rows) - 0.5, -0.6)
    axc.set_xlim(-0.03, 1.05); axc.set_xticks(np.arange(0, 1.01, 0.2)); axc.set_xlabel("Observed patient coverage")
    axc.legend(handles=[Line2D([], [], marker="o", color=META, ls="", mfc=META, ms=4.5, label="Patient-level calibration"), Line2D([], [], marker="o", color=META, ls="", mfc="white", ms=4.5, label="Slice-level calibration"), Line2D([], [], color="black", lw=1.2, label="Target coverage")],
               loc="upper center", bbox_to_anchor=(0.2, -0.2), frameon=False)
    for i, c in enumerate(CO):
        for st, dx, fill in [(1, -0.12, True), (2, 0.12, False)]:
            r = t10[(t10.setting == st) & (t10.cohort == c)].iloc[0]
            axd.plot(i + dx, r.KS_statistic, "o", ms=5.5, color=COH[c], mfc=(COH[c] if fill else "white"))
    axd.set_xticks(range(3)); axd.set_xticklabels([LB[c] for c in CO]); axd.set_xlim(-0.6, 2.6)
    axd.set_ylim(0, 1.0); axd.set_yticks(np.arange(0, 1.01, 0.2)); axd.set_ylabel("KS distance")
    axd.legend(handles=[Line2D([], [], marker="o", color=META, ls="", mfc=META, ms=5, label="Setting 1"), Line2D([], [], marker="o", color=META, ls="", mfc="white", ms=5, label="Setting 2")],
               loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, frameon=False)
    fig.legend(handles=[Line2D([], [], color=COH[c], marker="o", ms=4, lw=1.2, label=COHN[c]) for c in CO] + [Line2D([], [], color=GREY, ls=":", lw=1, label="All accepted (a, b)")],
               loc="outside lower center", ncols=4, frameon=False)
    for ax, L in zip([axa, axb, axc, axd], "abcd"): panel_letter(ax, L)
    save(fig, "figure3_selective_conformal.png")


def fig4():
    t4 = R("t4_*.csv"); t15 = R("t15_*.csv"); t15 = t15[t15.setting == 1].set_index("cohort").loc[CO]
    fig = plt.figure(figsize=(6.6, 5.6), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    axa, axb, axc, axd = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    def pick(c, ts, col): return t4[(t4.cohort == c) & (t4.temperature_scaling == ts)][col].iloc[0]
    for ax, m, yl in [(axa, "ECE", "Expected calibration error"), (axb, "NLL", "Negative log-likelihood")]:
        for i, c in enumerate(CO):
            for side, dx in [("int", -0.2), ("ext", 0.2)]:
                for ts, off, fill in [("raw", -0.05, True), ("ts", 0.05, False)]:
                    v = pick(c, ts, f"{side}_{m}" + ("_same_class" if side == "int" else ""))
                    ax.plot(i + dx + off, v, "o" if side == "ext" else "s", ms=5, color=COH[c], mfc=(COH[c] if fill else "white"))
        ax.set_xticks(range(3)); ax.set_xticklabels([LB[c] for c in CO]); ax.set_xlim(-0.6, 2.6); ax.set_ylabel(yl)
    axa.set_ylim(0, 0.8); axb.set_ylim(0, 4.8)
    axb.legend(handles=[Line2D([], [], marker="s", color=META, ls="", ms=5, label="Held-out Figshare"), Line2D([], [], marker="o", color=META, ls="", ms=5, label="External"),
                        Line2D([], [], marker="o", color=META, ls="", mfc=META, ms=5, label="Raw (filled)"), Line2D([], [], marker="o", color=META, ls="", mfc="white", ms=5, label="Temperature scaled (open)")],
               loc="upper left", frameon=False, ncols=1, handletextpad=0.3)
    for i, c in enumerate(CO):
        for side, dx, mk in [("int", -0.2, "s"), ("ext", 0.2, "o")]:
            acc = pick(c, "raw", f"{side}_slice_acc" + ("_same_class" if side == "int" else ""))
            cf = pick(c, "raw", f"{side}_mean_conf" + ("_same_class" if side == "int" else ""))
            axc.plot([i + dx] * 2, [acc, cf], color=LIGHT, lw=1.2, zorder=1)
            axc.plot(i + dx, acc, mk, ms=5, color=COH[c], zorder=3)
            axc.plot(i + dx, cf, mk, ms=5, color=COH[c], mfc="white", zorder=3)
    axc.set_xticks(range(3)); axc.set_xticklabels([LB[c] for c in CO]); axc.set_xlim(-0.6, 2.6)
    axc.set_ylim(0, 1.05); axc.set_yticks(np.arange(0, 1.01, 0.2)); axc.set_ylabel("Accuracy or confidence")
    axc.legend(handles=[Line2D([], [], marker="o", color=META, ls="", ms=5, label="Accuracy (filled)"), Line2D([], [], marker="o", color=META, ls="", mfc="white", ms=5, label="Mean confidence (open)"),
                        Line2D([], [], marker="s", color=META, ls="", ms=5, label="Figshare"), Line2D([], [], marker="o", color=META, ls="", ms=5, label="External")],
               loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, frameon=False)
    cls = ["predicted_meningioma", "predicted_glioma", "predicted_pituitary"]
    cn = ["Meningioma", "Glioma", "Pituitary"]; cc = ["#222222", "#8C8C8C", "#E3E3E3"]; hh = ["", "//", ""]
    left = np.zeros(3)
    for k, cl in enumerate(cls):
        v = t15[cl].to_numpy()
        axd.barh(range(3), v, left=left, color=cc[k], hatch=hh[k], edgecolor="white", lw=0.6, height=0.6, label=cn[k])
        left += v
    axd.set_yticks(range(3)); axd.set_yticklabels([LB[c] for c in CO]); axd.set_ylim(2.5, -0.5); axd.set_xlim(0, 1); axd.set_xlabel("Share of patients predicted as")
    axd.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncols=3, frameon=False, handlelength=1.2, columnspacing=0.8)
    for ax, L in zip([axa, axb, axc, axd], "abcd"): panel_letter(ax, L)
    save(fig, "figure4_calibration.png")


def fig5():
    a1 = R("a1_*.csv"); a2 = R("a2_*.csv"); x5b = R("x5b_*.csv"); x6b = R("x6b_*.csv")
    a1, a2, x5b, x6b = [d[d.arch == "convnext_tiny"].set_index("source") for d in (a1, a2, x5b, x6b)]
    G = ["BraTS", "Gazi", "UCL", "Figshare meningioma", "Figshare glioma", "Figshare pituitary"]
    GL = ["BraTS-MEN meningioma", "Gazi glioma", "UCL pituitary", "Figshare meningioma", "Figshare glioma", "Figshare pituitary"]
    Y = [0, 1, 2, 3.6, 4.6, 5.6]
    colr = [COH["BraTS"], COH["Gazi"], COH["UCL"], GREY, GREY, GREY]
    mk = ["o", "o", "o", "s", "s", "s"]
    fig = plt.figure(figsize=(6.6, 5.4), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    axa, axb, axc, axd = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    def forest(ax, df, v, lo, hi, zero=True):
        for g, y, c, m in zip(G, Y, colr, mk):
            r = df.loc[g]
            ax.errorbar(r[v], y, xerr=[[r[v] - r[lo]], [r[hi] - r[v]]], fmt=m, color=c, ms=5, capsize=2, lw=1.1)
        if zero: ax.axvline(0, color=META, lw=0.8)
        ax.set_ylim(6.2, -0.6)
    for ax in (axa, axc):
        ax.set_yticks(Y); ax.set_yticklabels(GL)
    for ax in (axb, axd):
        ax.set_yticks(Y); ax.tick_params(labelleft=False)
    forest(axa, a1, "pointing_game", "lo", "hi", zero=False)
    for g, y in zip(G, Y): axa.plot([a1.loc[g, "chance_reference"]] * 2, [y - 0.3, y + 0.3], color="black", lw=1.3)
    axa.set_xlim(0, 0.7); axa.set_xlabel("Pointing game rate"); axa.set_title("Registered", loc="left")
    forest(axb, a2, "paired_difference_gradcam_minus_random", "lo_d", "hi_d")
    axb.set_xlim(-0.55, 0.4); axb.set_xlabel("Deletion AUC, Grad-CAM minus random"); axb.set_title("Registered", loc="left")
    forest(axc, x5b, "paired_difference_tumor_minus_control", "lo_d", "hi_d")
    axc.set_xlim(-0.05, 0.75); axc.set_xlabel("Drop in class probability,\ntumor minus control region"); axc.set_title("Exploratory", loc="left")
    for g, y, c, m in zip(G, Y, colr, mk):
        r = x6b.loc[g]
        axd.errorbar(r.patient_acc_full, y - 0.15, xerr=[[r.patient_acc_full - r.plo_full], [r.phi_full - r.patient_acc_full]], fmt=m, color=c, mfc="white", ms=5, capsize=2, lw=1.1)
        axd.errorbar(r.patient_acc_tumor_removed, y + 0.15, xerr=[[r.patient_acc_tumor_removed - r.plo_tumor_removed], [r.phi_tumor_removed - r.patient_acc_tumor_removed]], fmt=m, color=c, ms=5, capsize=2, lw=1.1)
    axd.set_ylim(6.2, -0.6); axd.set_xlim(-0.03, 1.05); axd.set_xticks(np.arange(0, 1.01, 0.2)); axd.set_xlabel("Patient accuracy"); axd.set_title("Exploratory", loc="left")
    fig.legend(handles=[Line2D([], [], marker="o", color=META, ls="", mfc="white", ms=5, label="Full slice (d)"), Line2D([], [], marker="o", color=META, ls="", ms=5, label="Tumor removed (d)"),
                        Line2D([], [], color="black", lw=1.3, label="Chance (a)")], loc="outside lower center", ncols=3, frameon=False)
    for ax, L in zip([axa, axb, axc, axd], "abcd"): panel_letter(ax, L, dx=-0.2 if L in "ac" else -0.08)
    save(fig, "figure5_explanations.png")


def fig6():
    t1b = R("t1b_*.csv"); t1b = t1b[(t1b.setting == 2)].set_index("cohort").loc[CO].reset_index()
    s1 = R("s1_spacing*.csv"); s2e = R("s2_brats*.csv"); s3 = R("s3_uncropped*.csv"); sz = R("s1_slice*.csv"); sa = R("s2_source*.csv").set_index("cohort")
    rows = [("6 mm spacing (reference)", lambda c: s1[(s1.variant.str.startswith("6 mm")) & (s1.cohort == c)]),
            ("12 mm spacing, offset 0", lambda c: s1[(s1.variant == "12 mm, offset 0") & (s1.cohort == c)]),
            ("12 mm spacing, offset 1", lambda c: s1[(s1.variant == "12 mm, offset 1") & (s1.cohort == c)]),
            ("No brain-box crop", lambda c: s3[s3.cohort == c]),
            ("Brain-range slices (Setting 2)", lambda c: t1b[t1b.cohort == c]),
            ("Setting 2 plus edema label", lambda c: s2e[(s2e.variant.str.contains("edema included")) & (s2e.cohort == c)])]
    fig = plt.figure(figsize=(6.6, 5.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
    axa = fig.add_subplot(gs[:, 0]); axb = fig.add_subplot(gs[0, 1]); axc = fig.add_subplot(gs[1, 1])
    for k, (lab, f) in enumerate(rows):
        for j, c in enumerate(CO):
            d = f(c)
            if len(d) == 0: continue
            r = d.iloc[0]
            axa.errorbar(r.delta_d, k + (j - 1) * 0.22, xerr=[[r.delta_d - r.delta_lo], [r.delta_hi - r.delta_d]], fmt="o", color=COH[c], ms=4, capsize=1.5, lw=1)
    axa.set_yticks(range(len(rows))); axa.set_yticklabels([r[0] for r in rows]); axa.set_ylim(len(rows) - 0.5, -0.6)
    axa.set_xlim(0, 1.05); axa.set_xlabel("Drop in patient accuracy"); axa.axvline(0, color=META, lw=0.8)
    for j, c in enumerate(CO):
        s = sz[(sz.cohort == c) & (sz.size_bin != "all")].set_index("size_bin").loc[["small", "medium", "large"]]
        axb.plot(range(3), s.external_slice_accuracy, "-o", color=COH[c], ms=4, lw=1.2)
        axb.plot(range(3), s.figshare_slice_accuracy, "--s", color=COH[c], ms=4, lw=1.0, mfc="white")
    axb.set_xticks(range(3)); axb.set_xticklabels(["Small", "Medium", "Large"]); axb.set_xlim(-0.3, 2.3)
    axb.set_ylim(0, 1.05); axb.set_yticks(np.arange(0, 1.01, 0.2)); axb.set_xlabel("Tumor size bin"); axb.set_ylabel("Slice accuracy")
    for j, c in enumerate(CO):
        r = sa.loc[c]
        axc.errorbar(r.adjusted_difference_external_minus_figshare, j, xerr=[[r.adjusted_difference_external_minus_figshare - r.adj_diff_lo], [r.adj_diff_hi - r.adjusted_difference_external_minus_figshare]], fmt="o", color=COH[c], ms=5, capsize=2, lw=1.1)
        axc.plot(r.unadjusted_difference, j, "x", color=COH[c], ms=6, mew=1.2)
    axc.axvline(0, color=META, lw=0.8)
    axc.set_yticks(range(3)); axc.set_yticklabels([LB[c] for c in CO]); axc.set_ylim(2.6, -0.6)
    axc.set_xlim(-0.95, 0.05); axc.set_xlabel("External minus Figshare accuracy")
    fig.legend(handles=[Line2D([], [], marker="o", color=COH[c], ls="", ms=4.5, label=COHN[c]) for c in CO] +
               [Line2D([], [], color=META, marker="o", ls="-", ms=4, label="External (b)"), Line2D([], [], color=META, marker="s", ls="--", mfc="white", ms=4, label="Figshare (b)"),
                Line2D([], [], color=META, marker="x", ls="", ms=6, label="Unadjusted (c)")], loc="outside lower center", ncols=3, frameon=False)
    for ax, L, dx in [(axa, "a", -0.5), (axb, "b", -0.22), (axc, "c", -0.22)]: panel_letter(ax, L, dx=dx)
    save(fig, "figure6_robustness.png")


def fig7():
    ra = R("rq7_a*.csv").set_index("group"); rb = R("rq7_b*.csv"); t1 = R("t1_primary*.csv").set_index("cohort").loc[CO]
    GR = ["all classes", "meningioma", "glioma", "pituitary"]
    GC = {"all classes": "#222222", "meningioma": "#CC79A7", "glioma": "#8C8C8C", "pituitary": "#56B4E9"}
    lab = {"all classes": "All classes", "meningioma": "Meningioma", "glioma": "Glioma", "pituitary": "Pituitary"}
    fig = plt.figure(figsize=(6.6, 5.4), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    axa, axb, axc, axd = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for i, g in enumerate(GR):
        r = ra.loc[g]
        axa.plot([i - 0.14, i + 0.14], [r.slice_pat, r.slice_img], color=LIGHT, lw=1, zorder=1)
        axa.plot(i - 0.14, r.slice_pat, "o", mfc="white", mec=GC[g], color=GC[g], ms=5.5, zorder=3)
        axa.plot(i + 0.14, r.slice_img, "o", color=GC[g], ms=5.5, zorder=3)
    axa.set_xticks(range(4)); axa.set_xticklabels([lab[g].replace(" ", "\n") for g in GR]); axa.set_xlim(-0.6, 3.6)
    axa.set_ylim(0.85, 1.0); axa.set_yticks([0.85, 0.90, 0.95, 1.00]); axa.set_ylabel("Slice accuracy")
    axa.legend(handles=[Line2D([], [], marker="o", mfc="white", mec=META, color=META, ls="", ms=5.5, label="Patient-level split"), Line2D([], [], marker="o", color=META, ls="", ms=5.5, label="Image-level split")], loc="lower left", frameon=False)
    for i, g in enumerate(GR):
        r = ra.loc[g]
        axb.errorbar(i - 0.14, r.slice_gap, yerr=[[r.slice_gap - r.slice_gap_lo], [r.slice_gap_hi - r.slice_gap]], fmt="o", color=GC[g], ms=5, capsize=2, lw=1.1)
        axb.errorbar(i + 0.14, r.patient_gap, yerr=[[r.patient_gap - r.patient_gap_lo], [r.patient_gap_hi - r.patient_gap]], fmt="s", color=GC[g], ms=5, capsize=2, lw=1.1, mfc="white")
    axb.axhline(0, color=META, lw=0.8)
    axb.set_xticks(range(4)); axb.set_xticklabels([lab[g].replace(" ", "\n") for g in GR]); axb.set_xlim(-0.6, 3.6)
    axb.set_ylim(-0.02, 0.14); axb.set_ylabel("Inflation")
    axb.legend(handles=[Line2D([], [], marker="o", color=META, ls="", ms=5, label="Slice accuracy"), Line2D([], [], marker="s", mfc="white", color=META, ls="", ms=5, label="Patient accuracy")], loc="upper right", frameon=False)
    x = np.arange(5)
    axc.bar(x - 0.2, rb.share_with_patient_in_fit, width=0.38, color="#222222")
    axc.plot(x + 0.2, rb.patient_level_share_with_patient_in_fit, "D", color="#222222", mfc="white", ms=5, clip_on=False)
    axc.set_xticks(x); axc.set_xticklabels([str(f) for f in rb.fold]); axc.set_xlabel("Test fold"); axc.set_ylim(0, 1.05); axc.set_yticks(np.arange(0, 1.01, 0.2)); axc.set_ylabel("Slices with patient\nin training")
    axc.legend(handles=[Line2D([], [], marker="s", color="#222222", ls="", ms=6, label="Image-level split"), Line2D([], [], marker="D", mfc="white", mec="#222222", ls="", ms=5, label="Patient-level split (0)")],
               loc="upper center", bbox_to_anchor=(0.5, -0.3), ncols=1, frameon=False)
    a = ra.loc["all classes"]
    axd.errorbar(a.patient_gap, 0, xerr=[[a.patient_gap - a.patient_gap_lo], [a.patient_gap_hi - a.patient_gap]], fmt="s", color="#222222", ms=5, capsize=2, lw=1.1, mfc="white")
    for i, c in enumerate(CO):
        r = t1.loc[c]
        axd.errorbar(r.delta_d, i + 1, xerr=[[r.delta_d - r.delta_lo], [r.delta_hi - r.delta_d]], fmt="o", color=COH[c], ms=5, capsize=2, lw=1.1)
    axd.axvline(0, color=META, lw=0.8)
    axd.set_yticks(range(4)); axd.set_yticklabels(["Leakage\n(Figshare)"] + [LB[c] for c in CO]); axd.set_ylim(3.6, -0.6)
    axd.set_xlim(-0.05, 1.0); axd.set_xlabel("Drop or inflation in patient accuracy")
    for ax, L in zip([axa, axb, axc, axd], "abcd"): panel_letter(ax, L)
    save(fig, "figure7_leakage.png")


# ------------------------------------------------------------------ figures from pixel arrays (notebook 36)
ORDER = ["Figshare meningioma", "BraTS meningioma", "Figshare glioma", "Gazi glioma", "Figshare pituitary", "UCL pituitary"]
ORDER_LAB = ["Figshare\nmeningioma", "BraTS-MEN\nmeningioma", "Figshare\nglioma", "Gazi\nglioma", "Figshare\npituitary", "UCL\npituitary"]
CLASSN = ["meningioma", "glioma", "pituitary"]
RED = "#FF2D2D"


def _show(ax, img, **kw):
    ax.imshow(img, cmap="gray", vmin=-3, vmax=6, interpolation="lanczos", **kw)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


def _contour(ax, m, color, lw=1.0, ls="solid"):
    if m.sum() > 0:
        ax.contour(np.arange(-1, m.shape[1] + 1), np.arange(-1, m.shape[0] + 1), np.pad(m.astype(float), 1), levels=[0.5], colors=color, linewidths=lw, linestyles=ls)


def fig8(npz):
    Z = np.load(npz)
    ncol = 4
    fig, axs = plt.subplots(6, ncol, figsize=(6.6, 6.6 * 6 / ncol * 0.97), gridspec_kw=dict(wspace=0.03, hspace=0.04))
    for gi in range(6):
        img, tum = Z[f"a{gi}_img"], Z[f"a{gi}_tumor"]
        for j in range(ncol):
            ax = axs[gi, j]
            if j < len(img):
                _show(ax, img[j]); _contour(ax, tum[j], RED, 1.1)
            else:
                ax.axis("off")
        axs[gi, 0].text(-0.05, 0.5, ORDER_LAB[gi], transform=axs[gi, 0].transAxes, rotation=90, ha="right", va="center", fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.995, bottom=0.035)
    fig.legend(handles=[Line2D([], [], color=RED, lw=1.4, label="Tumor mask outline")], loc="lower center", ncols=1, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save(fig, "figure8_example_slices.png")


def figS1(npz):
    Z = np.load(npz, allow_pickle=True)
    rec = json.load(open(os.path.join(os.path.dirname(npz), "fig8_record.json")))
    groups = rec["groups_b"]
    names = {"BraTS": "BraTS-MEN", "Gazi": "Gazi", "UCL": "UCL", "Figshare pituitary": "Figshare pituitary"}
    n = len(groups)
    fig, axs = plt.subplots(4, 3, figsize=(6.6, 8.9), gridspec_kw=dict(wspace=0.04, hspace=0.30))
    cm = None
    for i in range(n):
        ax = axs[i // 3, i % 3]
        _show(ax, Z["b_img"][i])
        cam = Z["b_cam"][i]; cmask = np.ma.masked_less(cam, 0.12)
        cm = ax.imshow(cmask, cmap="inferno", vmin=0, vmax=1, alpha=0.55, interpolation="bilinear")
        _contour(ax, Z["b_tumor"][i], "#00E5FF", 1.1)
        ax.set_title(f"{names[groups[i]]}\npredicted {CLASSN[int(Z['b_pred'][i])]} (p = {Z['b_prob'][i]:.2f})", fontsize=7, loc="left")
    cb = fig.colorbar(cm, ax=axs, orientation="horizontal", fraction=0.025, pad=0.02, shrink=0.6)
    cb.set_label("Grad-CAM (relative, 0 to 1; below 0.12 not shown)", fontsize=7); cb.ax.tick_params(labelsize=7)
    fig.legend(handles=[Line2D([], [], color="#00E5FF", lw=1.4, label="Tumor mask outline")], loc="upper right", frameon=False, bbox_to_anchor=(0.98, 0.99), fontsize=7)
    save(fig, "figureS1_gradcam_examples.png")


def figS2(npz):
    Z = np.load(npz)
    picks = [(1, "BraTS-MEN\nmeningioma"), (3, "Gazi\nglioma"), (5, "UCL\npituitary")]
    cols = ["Processed slice\n(224 x 224)", "Brain mask", "Tumor mask", "Oracle-ROI box\n(tumor box + 20%)"]
    fig, axs = plt.subplots(3, 4, figsize=(6.6, 5.4), gridspec_kw=dict(wspace=0.03, hspace=0.04))
    for r, (gi, lab) in enumerate(picks):
        img, br, tu = Z[f"a{gi}_img"][0], Z[f"a{gi}_brain"][0], Z[f"a{gi}_tumor"][0]
        for c in range(4):
            ax = axs[r, c]; _show(ax, img)
            if c == 1: _contour(ax, br, "#00E5FF", 1.0)
            if c >= 2: _contour(ax, tu, RED, 1.1)
            if c == 3 and tu.sum() > 0:
                ys, xs = np.nonzero(tu); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                my, mx = 0.20 * (y1 - y0), 0.20 * (x1 - x0)
                bx0, bx1, by0, by1 = max(x0 - mx, 0), min(x1 + mx, img.shape[1]), max(y0 - my, 0), min(y1 + my, img.shape[0])
                ax.add_patch(plt.Rectangle((bx0 - 0.5, by0 - 0.5), bx1 - bx0, by1 - by0, fill=False, ec="#FFD400", lw=1.2, ls="--"))
            if r == 0: ax.set_title(cols[c], fontsize=7, loc="center")
        axs[r, 0].text(-0.05, 0.5, lab, transform=axs[r, 0].transAxes, rotation=90, ha="right", va="center", fontsize=8)
    save(fig, "figureS2_preprocessing_layers.png")


def main(root=ROOT, out=OUT):
    global ROOT, OUT
    ROOT, OUT = root, out
    os.makedirs(OUT, exist_ok=True)
    for f in (fig2, fig3, fig4, fig5, fig6, fig7):
        f()
    npz = sorted(glob.glob(f"{ROOT}/**/fig8_arrays.npz", recursive=True))
    if npz:
        USED["fig8_arrays.npz"] = npz[0]
        for f in (fig8, figS1, figS2):
            f(npz[0])
    else:
        print("fig8_arrays.npz not found: Figures 8, S1 and S2 skipped")
    rec = {"tables_used": USED, "figures": {f: hashlib.sha256(open(f"{OUT}/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(OUT)) if f.endswith(".png")}}
    json.dump(rec, open(f"{OUT}/figures_record.json", "w"), indent=1)
    print(json.dumps(rec, indent=1))
    return rec


if __name__ == "__main__":
    main()
