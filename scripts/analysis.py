"""analysis.py version 1. Every registered analysis that needs only saved model outputs. It trains and scores nothing.
It reads: the lock files (notebook 22), the external logits (notebook 24) and the internal test logits (notebook 25).
It first checks that the lock manifest, the scoring records and every logits file are exactly the recorded ones.
Primary result (A16): drop in patient accuracy for each external cohort versus the same class on held-out Figshare patients,
2,000 patient bootstrap resamples, Holm correction over the three cohorts. Everything else is secondary and descriptive.
Writes /kaggle/working/analysis/*.csv and analysis_record.json."""
import os, re, glob, json, math, time
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
import shared, lock as LK

B, BS = 2000, 1000
SEEDS, ACCEPT, ALPHAS, WGRID = LK.SEEDS, LK.ACCEPT, LK.ALPHAS, LK.WGRID
LOG3 = math.log(3)
CLS = {0: "meningioma", 1: "glioma", 2: "pituitary"}
COHORT_CLASS = {"BraTS": 0, "Gazi": 1, "UCL": 2}
CN = [f"convnext_tiny_f{f}_s{s}" for f in range(5) for s in SEEDS]
CN42 = [f"convnext_tiny_f{f}_s42" for f in range(5)]
FAMILIES = {
    "ConvNeXt-Tiny primary (15 runs)": CN,
    "ResNet-50 seed 42": [f"resnet50_f{f}_s42" for f in range(5)],
    "ResNet-50 seed 42 without fold 2": [f"resnet50_f{f}_s42" for f in (0, 1, 3, 4)],
    "ResNet-50 seed 123 (added after the fold 2 flag)": [f"resnet50_f{f}_s123" for f in range(5)],
    "Swin-Tiny": [f"swin_tiny_f{f}_s42" for f in range(5)],
    "EfficientNet-B0 full precision": [f"efficientnet_b0_fp32_f{f}_s42" for f in range(5)],
}
ROI = [f"convnext_tiny_roi_f{f}_s42" for f in range(5)]
DEPLOY = "convnext_tiny_deploy_s42"

INTERPRETATIONS = [
    "Patient accuracy uses the unscaled softmax mean over the patient's slices (T = 1), the same rule as in training. Temperature-scaled probabilities are used for U, calibration and conformal sets.",
    "d_int(c): each held-out Figshare patient of class c is scored by the runs of its own fold; the correct share over those runs is its value; d_int is the mean over the class-c patients. d_ext(c): the same for the external cohort, over all runs of the family.",
    "Bootstrap p-value: two-sided, p = (1 + number of resamples with delta at or beyond 0 on the opposite side, doubled and capped at 1) / (B + 1); percentile 95% intervals; Holm over BraTS, Gazi and UCL.",
    "ECE: 15 equal-width confidence bins on slice level, correctness against the cohort's class; the internal reference uses Figshare test slices of the same class.",
    "Conformal sets are class-conditional: class k is in the set when 1 - p_k is at most the locked threshold of class k (full set when the class had too few calibration units).",
    "Slice-versus-patient test: in each resample the cohort's patients are split in half (calibration, test); the slice-level and the patient-level threshold are each made from the calibration half with the locked rule; coverage is judged per test patient on its mean probability; 'met' means coverage of at least 1 - alpha.",
    "Controls: tumor-free slices at least two grid steps from any tumor slice of the same patient (Setting 2 rows without tumor), plus all slices of the tumor-free Gazi subjects (patient level).",
    "For the deployment model, the patient prediction in the selective and conformal tables is the argmax of the temperature-scaled mean probability, the quantity that U and the sets are built on.",
    "Ensemble-entropy baseline is applied per fold (mean of that fold's three seeds), with that fold's locked thresholds; results are averaged over folds.",
]


# ------------------------------------------------------------------ small helpers
def softmax(l, T=1.0):
    z = np.asarray(l, np.float64) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ent(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


def agg(P, codes, n):
    cnt = np.bincount(codes, minlength=n).astype(float)
    S = np.stack([np.bincount(codes, weights=P[:, k], minlength=n) for k in range(P.shape[1])], 1)
    return S / np.maximum(cnt, 1)[:, None], cnt


def boot_idx(n, rng, B=B):
    return rng.integers(0, n, (B, n))


def ci_mean(v, rng):
    v = np.asarray(v, float)
    m = v[boot_idx(len(v), rng)].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_delta(a, b, rng):
    """a, b: per-patient values of two independent patient groups. delta = mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    da = a[boot_idx(len(a), rng)].mean(1) - b[boot_idx(len(b), rng)].mean(1)
    p = min(1.0, 2 * (1 + min((da <= 0).sum(), (da >= 0).sum())) / (B + 1))
    return float(a.mean() - b.mean()), float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5)), float(p)


def boot_paired(d, rng):
    d = np.asarray(d, float)
    m = d[boot_idx(len(d), rng)].mean(1)
    p = min(1.0, 2 * (1 + min((m <= 0).sum(), (m >= 0).sum())) / (B + 1))
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(p)


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= edges[0]) & (conf <= edges[1])
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def U_of(pbar, meanh, w):
    D = (ent(pbar) - meanh) / LOG3
    return (1 - w) * (1 - pbar.max(1)) + w * D


def sets_from(p, q):
    """p: (n,3) probabilities, q: {class: qhat or None}. Returns boolean (n,3) membership."""
    out = np.zeros(p.shape, bool)
    for k in range(3):
        qk = q[str(k)]["qhat"]
        out[:, k] = True if qk is None else (1 - p[:, k] <= qk + 1e-12)
    return out


def qhat_of(scores, alpha):
    s = np.sort(scores); n = len(s); k = math.ceil((n + 1) * (1 - alpha))
    return float(s[k - 1]) if (n > 0 and k <= n) else np.inf


def find_one(root, pattern):
    hits = sorted(glob.glob(f"{root}/**/{pattern}", recursive=True))
    assert hits, f"{pattern} not found under {root}. Add the matching notebook output as an input."
    return hits[0]


# ------------------------------------------------------------------ data access
class External:
    def __init__(self, root, strict=True):
        self.dir = os.path.dirname(find_one(root, "external_scoring_record.json"))
        self.rec = json.load(open(f"{self.dir}/external_scoring_record.json"))
        self.rows = pd.read_csv(f"{self.dir}/external_rows_scored.csv")
        self.rows["pkey"] = self.rows.cohort.astype(str) + "|" + self.rows.patient.astype(str)
        self.pos = {g: np.load(f"{self.dir}/{g}/valid_rows.npy") for g in ("main", "roi", "gaziroi")}
        self._sel, self._pm, self._lg = {}, {}, {}
        bad = []
        for key, v in self.rec["models"].items():
            f = f"{self.dir}/{key}.npy"
            if not os.path.exists(f) or LK.sha_file(f) != v["logits_sha256"]:
                bad.append(key)
        assert not bad, f"logits files that differ from the scoring record: {bad[:5]}"
        self.sha_record = LK.sha_file(f"{self.dir}/external_scoring_record.json")

    def logits(self, g, run):
        k = (g, run)
        if k not in self._lg:
            self._lg[k] = np.load(f"{self.dir}/{g}/{run}.npy").astype(np.float64)
        return self._lg[k]

    def has(self, g, run):
        return os.path.exists(f"{self.dir}/{g}/{run}.npy")

    def sub(self, g):
        return self.rows.loc[self.pos[g]].reset_index(drop=True)

    def sel(self, g, setting, cohort=None):
        """Selection of tumor-patient rows of a group and setting: row indices, patient codes, patient table."""
        k = (g, setting, cohort)
        if k not in self._sel:
            s = self.sub(g)
            m = (s.setting == setting) & (s["class"] >= 0)
            if cohort:
                m &= s.cohort == cohort
            idx = np.flatnonzero(m.to_numpy())
            codes, uniq = pd.factorize(s.pkey.iloc[idx])
            pat = s.iloc[idx].groupby(s.pkey.iloc[idx].to_numpy()).agg(cohort=("cohort", "first"), cls=("class", "first")).loc[uniq]
            self._sel[k] = (idx, codes, pat.reset_index(drop=True), s.iloc[idx].reset_index(drop=True))
        return self._sel[k]

    def patmean(self, g, setting, run, T=1.0, cohort=None):
        k = (g, setting, run, T, cohort)
        if k not in self._pm:
            idx, codes, pat, _ = self.sel(g, setting, cohort)
            P = softmax(self.logits(g, run)[idx], T)
            pb, cnt = agg(P, codes, len(pat))
            mh = agg(ent(P)[:, None], codes, len(pat))[0][:, 0]
            self._pm[k] = (pb, mh)
        return self._pm[k]


class Internal:
    def __init__(self, root):
        self.dir = os.path.dirname(find_one(root, "internal_scoring_record.json"))
        self.rec = json.load(open(f"{self.dir}/internal_scoring_record.json"))
        bad = [k for k, v in self.rec["models"].items() if (not os.path.exists(f"{self.dir}/{k}.npy")) or LK.sha_file(f"{self.dir}/{k}.npy") != v["logits_sha256"]]
        assert not bad, f"internal logits files that differ from the scoring record: {bad[:5]}"
        self.sha_record = LK.sha_file(f"{self.dir}/internal_scoring_record.json")
        pp, sm = shared.load_partitions(); self.sm = sm
        self.fold = {}
        for f in range(5):
            rows = np.load(f"{self.dir}/test_rows_f{f}.npy")
            pk = sm.patient.iloc[rows].to_numpy(); codes, uniq = pd.factorize(pk)
            lab = sm.label.iloc[rows].to_numpy() - 1
            cls = pd.Series(lab).groupby(codes).first().to_numpy()
            self.fold[f] = {"rows": rows, "codes": codes, "n": len(uniq), "cls": cls, "slice_cls": lab}
        self._pm = {}

    def has(self, run):
        return os.path.exists(f"{self.dir}/{run}.npy")

    def fold_of(self, run):
        return int(re.search(r"_f(\d)_s\d+$", run).group(1))

    def logits(self, run):
        return np.load(f"{self.dir}/{run}.npy").astype(np.float64)

    def patmean(self, run, T=1.0):
        k = (run, T)
        if k not in self._pm:
            f = self.fold[self.fold_of(run)]
            self._pm[k] = agg(softmax(self.logits(run), T), f["codes"], f["n"])[0]
        return self._pm[k]

    def values(self, runs, cls):
        """Per-patient correct share of class-cls held-out patients, over the family's runs of each patient's fold."""
        out = []
        for f in range(5):
            rr = [r for r in runs if self.fold_of(r) == f and self.has(r)]
            if not rr:
                continue
            F_ = self.fold[f]; m = F_["cls"] == cls
            c = np.mean([(self.patmean(r).argmax(1) == F_["cls"]) for r in rr], 0)
            out.append(c[m])
        return np.concatenate(out) if out else np.array([])


# ------------------------------------------------------------------ the analyses
def main_result(ext, itl, rng, runs, setting, g="main", label="ConvNeXt-Tiny primary (15 runs)"):
    rows = []
    for coh, c in COHORT_CLASS.items():
        idx, codes, pat, _ = ext.sel(g, setting, coh)
        if len(pat) == 0:
            continue
        ev = np.mean([(ext.patmean(g, setting, r, 1.0, coh)[0].argmax(1) == c) for r in runs if ext.has(g, r)], 0)
        iv = itl.values(runs, c)
        d, lo, hi, p = boot_delta(iv, ev, rng)
        em, elo, ehi = ci_mean(ev, rng); im, ilo, ihi = ci_mean(iv, rng)
        rows.append({"model": label, "setting": setting, "cohort": coh, "class": CLS[c], "n_ext_patients": len(ev), "n_int_patients": len(iv),
                     "d_int": im, "d_int_lo": ilo, "d_int_hi": ihi, "d_ext": em, "d_ext_lo": elo, "d_ext_hi": ehi,
                     "delta_d": d, "delta_lo": lo, "delta_hi": hi, "p": p})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df.p.to_numpy())
    return df


def per_run_table(ext, itl, runs_all):
    rows = []
    for r in runs_all:
        for s in (1, 2):
            for coh, c in COHORT_CLASS.items():
                if not ext.has("main", r):
                    continue
                idx, codes, pat, _ = ext.sel("main", s, coh)
                if len(pat) == 0:
                    continue
                pb = ext.patmean("main", s, r, 1.0, coh)[0]
                rows.append({"run": r, "setting": s, "cohort": coh, "patient_acc": float((pb.argmax(1) == c).mean()), "n_patients": len(pat)})
    return pd.DataFrame(rows)


def calibration(ext, itl, temps, runs):
    rows = []
    for coh, c in COHORT_CLASS.items():
        idx, codes, pat, sub = ext.sel("main", 1, coh)
        acc = {"raw": [], "ts": []}
        for r in runs:
            if not ext.has("main", r):
                continue
            L = ext.logits("main", r)[idx]
            for kind, T in (("raw", 1.0), ("ts", temps[r])):
                P = softmax(L, T)
                conf, cor = P.max(1), (P.argmax(1) == c).astype(float)
                nll = float(-np.log(np.clip(P[:, c], 1e-12, 1)).mean())
                acc[kind].append((ece(conf, cor), nll, float(cor.mean()), float(conf.mean())))
        # internal reference, same class, test slices of that class
        ref = {"raw": [], "ts": []}
        for r in runs:
            if not itl.has(r):
                continue
            F_ = itl.fold[itl.fold_of(r)]; m = F_["slice_cls"] == c
            L = itl.logits(r)[m]
            for kind, T in (("raw", 1.0), ("ts", temps[r])):
                P = softmax(L, T)
                conf, cor = P.max(1), (P.argmax(1) == c).astype(float)
                ref[kind].append((ece(conf, cor), float(-np.log(np.clip(P[:, c], 1e-12, 1)).mean()), float(cor.mean()), float(conf.mean())))
        for kind in ("raw", "ts"):
            a = np.array(acc[kind]); b = np.array(ref[kind])
            if len(a) == 0:
                continue
            rows.append({"cohort": coh, "class": CLS[c], "temperature_scaling": kind, "runs": len(a),
                         "ext_ECE": a[:, 0].mean(), "ext_NLL": a[:, 1].mean(), "ext_slice_acc": a[:, 2].mean(), "ext_mean_conf": a[:, 3].mean(),
                         "int_ECE_same_class": b[:, 0].mean() if len(b) else np.nan, "int_NLL_same_class": b[:, 1].mean() if len(b) else np.nan,
                         "int_slice_acc_same_class": b[:, 2].mean() if len(b) else np.nan, "int_mean_conf_same_class": b[:, 3].mean() if len(b) else np.nan})
    return pd.DataFrame(rows)


def deployment_tables(ext, man, rng):
    thr, w = man["deployment"], man["w_selection"]["chosen_w"]; T = thr["T_deploy"]
    sel_rows, conf_rows, aug_rows, shift_rows = [], [], [], []
    for s in (1, 2):
        for coh, c in COHORT_CLASS.items():
            idx, codes, pat, sub = ext.sel("main", s, coh)
            if len(pat) == 0:
                continue
            pb, mh = ext.patmean("main", s, DEPLOY, T, coh)
            U = U_of(pb, mh, w); wrong = (pb.argmax(1) != c).astype(int)
            n = len(U)
            # selective prediction at the locked thresholds
            for r in ACCEPT:
                tau = thr["accept_tau"][str(r)]; acc_m = U <= tau
                fr = boot_idx(n, rng)
                af = acc_m[fr].mean(1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    sa = 1 - (wrong[fr] * acc_m[fr]).sum(1) / acc_m[fr].sum(1)
                sel_rows.append({"setting": s, "cohort": coh, "calibration_accept_r": r, "tau": tau, "patients": n,
                                 "accuracy_all": 1 - wrong.mean(), "accepted_share": acc_m.mean(), "accepted_lo": np.nanpercentile(af, 2.5), "accepted_hi": np.nanpercentile(af, 97.5),
                                 "accuracy_accepted": (1 - wrong[acc_m].mean()) if acc_m.any() else np.nan,
                                 "acc_accepted_lo": np.nanpercentile(sa, 2.5), "acc_accepted_hi": np.nanpercentile(sa, 97.5),
                                 "accuracy_rejected": (1 - wrong[~acc_m].mean()) if (~acc_m).any() else np.nan})
            # conformal sets, patient level thresholds on patient mean probabilities
            for a in ALPHAS:
                for lvl in ("patient", "slice"):
                    q = thr[f"conformal_{lvl}"][str(a)]
                    S = sets_from(pb, q); cov = S[:, c].astype(float)
                    cm = cov[boot_idx(n, rng)].mean(1)
                    conf_rows.append({"setting": s, "cohort": coh, "alpha": a, "threshold_level": lvl, "unit": "patient", "units": n,
                                      "observed_coverage": cov.mean(), "cov_lo": np.percentile(cm, 2.5), "cov_hi": np.percentile(cm, 97.5), "target": 1 - a,
                                      "mean_set_size": S.sum(1).mean(), "singleton_share": (S.sum(1) == 1).mean(), "empty_share": (S.sum(1) == 0).mean()})
                q = thr["conformal_slice"][str(a)]
                P = softmax(ext.logits("main", DEPLOY)[idx], T); S = sets_from(P, q)
                conf_rows.append({"setting": s, "cohort": coh, "alpha": a, "threshold_level": "slice", "unit": "slice", "units": len(P),
                                  "observed_coverage": S[:, c].mean(), "cov_lo": np.nan, "cov_hi": np.nan, "target": 1 - a,
                                  "mean_set_size": S.sum(1).mean(), "singleton_share": (S.sum(1) == 1).mean(), "empty_share": (S.sum(1) == 0).mean()})
            # AUGRC by score weight (descriptive), max-softmax = w 0
            for ww in WGRID:
                aug_rows.append({"setting": s, "cohort": coh, "model": "deployment", "score": f"U with w = {ww}", "AUGRC": LK.augrc(U_of(pb, mh, ww), wrong), "chosen": ww == w})
    return pd.DataFrame(sel_rows), pd.DataFrame(conf_rows), pd.DataFrame(aug_rows)


def baselines(ext, man, temps, rng):
    """AUGRC and selective results: max-softmax / U (w locked) per ConvNeXt run, and the per-fold 3-seed ensemble entropy."""
    w = man["w_selection"]["chosen_w"]; ens = man["ensemble_entropy_thresholds"]; rows = []
    for s in (1, 2):
        for coh, c in COHORT_CLASS.items():
            idx, codes, pat, _ = ext.sel("main", s, coh)
            if len(pat) == 0:
                continue
            a_u, a_ms = [], []
            for r in CN:
                if not ext.has("main", r):
                    continue
                pb, mh = ext.patmean("main", s, r, temps[r], coh); wrong = (ext.patmean("main", s, r, 1.0, coh)[0].argmax(1) != c).astype(int)
                wrong_ts = (pb.argmax(1) != c).astype(int)
                a_u.append(LK.augrc(U_of(pb, mh, w), wrong_ts)); a_ms.append(LK.augrc(1 - pb.max(1), wrong_ts))
            a_e, acc_e, sa_e = [], {r: [] for r in ACCEPT}, {r: [] for r in ACCEPT}
            for f in range(5):
                rr = [f"convnext_tiny_f{f}_s{sd}" for sd in SEEDS]
                if not all(ext.has("main", r) for r in rr):
                    continue
                pm = np.mean([ext.patmean("main", s, r, temps[r], coh)[0] for r in rr], 0)
                h = ent(pm) / LOG3; wr = (pm.argmax(1) != c).astype(int)
                a_e.append(LK.augrc(h, wr))
                for r_ in ACCEPT:
                    t = ens[f"f{f}"][str(r_)]; m = h <= t
                    acc_e[r_].append(m.mean()); sa_e[r_].append((1 - wr[m].mean()) if m.any() else np.nan)
            rows.append({"setting": s, "cohort": coh, "AUGRC_U_w_locked_mean_over_15_runs": np.mean(a_u) if a_u else np.nan,
                         "AUGRC_max_softmax_mean_over_15_runs": np.mean(a_ms) if a_ms else np.nan,
                         "AUGRC_ensemble_entropy_mean_over_folds": np.mean(a_e) if a_e else np.nan,
                         **{f"ensemble_accepted_share_r{r_}": np.mean(acc_e[r_]) if acc_e[r_] else np.nan for r_ in ACCEPT},
                         **{f"ensemble_acc_accepted_r{r_}": np.nanmean(sa_e[r_]) if sa_e[r_] else np.nan for r_ in ACCEPT}})
    return pd.DataFrame(rows)


def slice_vs_patient(ext, man, rng_seed=7):
    thr = man["deployment"]; T = thr["T_deploy"]; rows = []
    for coh, c in COHORT_CLASS.items():
        idx, codes, pat, _ = ext.sel("main", 1, coh)
        n = len(pat)
        if n < 4:
            continue
        P = softmax(ext.logits("main", DEPLOY)[idx], T); pb, _ = agg(P, codes, n)
        s_slice = 1 - P[:, c]; s_pat = 1 - pb[:, c]
        for a in ALPHAS:
            rng = np.random.default_rng(rng_seed); met = {"patient": 0, "slice": 0}; cov = {"patient": [], "slice": []}
            for _ in range(BS):
                perm = rng.permutation(n); cal_p = np.zeros(n, bool); cal_p[perm[: n // 2]] = True
                q_p = qhat_of(s_pat[cal_p], a); q_s = qhat_of(s_slice[cal_p[codes]], a)
                for lvl, q in (("patient", q_p), ("slice", q_s)):
                    c_ = float((s_pat[~cal_p] <= q + 1e-12).mean()); cov[lvl].append(c_); met[lvl] += c_ >= 1 - a
            for lvl in ("patient", "slice"):
                rows.append({"cohort": coh, "alpha": a, "calibration_unit": lvl, "resamples": BS, "share_with_coverage_met": met[lvl] / BS,
                             "mean_coverage": float(np.mean(cov[lvl])), "target": 1 - a})
    return pd.DataFrame(rows)


def shift_alarm(ext, man, cal_path):
    T, w = man["deployment"]["T_deploy"], man["w_selection"]["chosen_w"]
    cal = pd.read_csv(cal_path)
    rows = []
    for s in (1, 2):
        for coh, c in COHORT_CLASS.items():
            idx, codes, pat, _ = ext.sel("main", s, coh)
            if len(pat) == 0:
                continue
            pb, mh = ext.patmean("main", s, DEPLOY, T, coh); U = U_of(pb, mh, w)
            ks = ks_2samp(U, cal["U"].to_numpy())
            rows.append({"setting": s, "cohort": coh, "patients": len(U), "median_U_cohort": float(np.median(U)), "median_U_calibration": float(cal["U"].median()),
                         "KS_statistic": float(ks.statistic), "KS_p_value_descriptive": float(ks.pvalue)})
    return pd.DataFrame(rows)


def controls(ext, man):
    thr, w = man["deployment"], man["w_selection"]["chosen_w"]; T = thr["T_deploy"]
    s = ext.sub("main"); L = ext.logits("main", DEPLOY)
    # grid step from tumor-patient rows of Setting 2
    t2 = s[(s.setting == 2) & (s["class"] >= 0)].sort_values(["pkey", "z"])
    dz = t2.groupby("pkey").z.diff().dropna(); step = float(dz[dz > 0].median())
    need = 2 * step
    tz = s[(s.setting == 2) & s.has_tumor].groupby("pkey").z.apply(np.array).to_dict()
    cand = s[(s.setting == 2) & (~s.has_tumor) & (s["class"] >= 0)]
    far = np.array([(len(tz.get(k, [])) == 0) or (np.abs(np.asarray(tz[k]) - z).min() >= need - 1e-9) for k, z in zip(cand.pkey, cand.z)], bool)
    ctrl_slices = cand.index[far].to_numpy()
    rows = []
    P = softmax(L, T)
    for a in ALPHAS:
        q = thr["conformal_slice"][str(a)]
        for name, ii in (("tumor-free slices of tumor patients (at least two grid steps from tumor)", ctrl_slices),
                         ("tumor slices of tumor patients (Setting 1, for comparison)", np.flatnonzero(((s.setting == 1) & (s["class"] >= 0)).to_numpy()))):
            S = sets_from(P[ii], q)
            rows.append({"group": name, "units": "slices", "n": len(ii), "alpha": a, "empty_set_share": float((S.sum(1) == 0).mean()),
                         "singleton_share": float((S.sum(1) == 1).mean()), "mean_max_softmax": float(P[ii].max(1).mean()), "accept_share_at_tau": np.nan, "rejected_share": np.nan})
    sub = (s.group == "tumor-free subject").to_numpy()
    if sub.any():
        ii = np.flatnonzero(sub); codes, uniq = pd.factorize(s.pkey.iloc[ii]); n = len(uniq)
        pb = agg(P[ii], codes, n)[0]; mh = agg(ent(P[ii])[:, None], codes, n)[0][:, 0]; U = U_of(pb, mh, w)
        for r in ACCEPT:
            tau = thr["accept_tau"][str(r)]
            rows.append({"group": "tumor-free subjects (Gazi), patient level", "units": "patients", "n": n, "alpha": np.nan, "empty_set_share": np.nan, "singleton_share": np.nan,
                         "mean_max_softmax": float(pb.max(1).mean()), "accept_share_at_tau": float((U <= tau).mean()), "rejected_share": float((U > tau).mean()), "calibration_accept_r": r})
        for a in ALPHAS:
            S = sets_from(pb, thr["conformal_patient"][str(a)])
            rows.append({"group": "tumor-free subjects (Gazi), patient level", "units": "patients", "n": n, "alpha": a, "empty_set_share": float((S.sum(1) == 0).mean()),
                         "singleton_share": float((S.sum(1) == 1).mean()), "mean_max_softmax": float(pb.max(1).mean()), "accept_share_at_tau": np.nan, "rejected_share": np.nan})
    df = pd.DataFrame(rows); df.attrs["grid_step"] = step; df.attrs["n_control_slices"] = int(len(ctrl_slices))
    return df


def skull_test(ext, rng):
    """Paired: the same Gazi slices scored with and without the skull (gaziroi = skull-stripped version)."""
    rows = []; runs = [r for r in CN + [DEPLOY] if ext.has("gaziroi", r) and ext.has("main", r)]
    if not runs:
        return pd.DataFrame()
    sm_, sg_ = ext.sub("main"), ext.sub("gaziroi")
    pm_, pg_ = ext.pos["main"], ext.pos["gaziroi"]
    common = np.intersect1d(pm_, pg_)
    for s in (1, 2):
        keep = common[(ext.rows.loc[common, "setting"].to_numpy() == s) & (ext.rows.loc[common, "class"].to_numpy() == 1)]
        if len(keep) == 0:
            continue
        im, ig = np.searchsorted(pm_, keep), np.searchsorted(pg_, keep)
        codes, uniq = pd.factorize(ext.rows.loc[keep, "pkey"]); n = len(uniq)
        a_full, a_strip = [], []
        for r in runs:
            pf = agg(softmax(ext.logits("main", r)[im]), codes, n)[0]; ps = agg(softmax(ext.logits("gaziroi", r)[ig]), codes, n)[0]
            a_full.append(pf.argmax(1) == 1); a_strip.append(ps.argmax(1) == 1)
        a_full, a_strip = np.mean(a_full, 0), np.mean(a_strip, 0)
        d, lo, hi, p = boot_paired(a_strip - a_full, rng)
        rows.append({"setting": s, "patients": n, "slices_common": len(keep), "models": len(runs), "acc_with_skull": a_full.mean(), "acc_skull_stripped": a_strip.mean(),
                     "difference_stripped_minus_with_skull": d, "lo": lo, "hi": hi, "p_descriptive": p})
    return pd.DataFrame(rows)


def roi_table(ext, itl, rng):
    rows = []
    if not all(ext.has("roi", r) for r in ROI):
        return pd.DataFrame()
    for coh, c in COHORT_CLASS.items():
        idx, codes, pat, _ = ext.sel("roi", 1, coh)
        if len(pat) == 0:
            continue
        er = np.mean([(ext.patmean("roi", 1, r, 1.0, coh)[0].argmax(1) == c) for r in ROI], 0)
        en = np.mean([(ext.patmean("main", 1, r, 1.0, coh)[0].argmax(1) == c) for r in CN42], 0)
        ir, inn = itl.values(ROI, c), itl.values(CN42, c)
        d_r = boot_delta(ir, er, rng); d_n = boot_delta(inn, en, rng)
        # same external patients in both: paired difference ROI minus whole-image (same seed 42, same folds)
        pr = boot_paired(er - en, rng) if len(er) == len(en) else (np.nan,) * 4
        rows.append({"cohort": coh, "class": CLS[c], "patients": len(er), "ext_acc_oracle_ROI": er.mean(), "ext_acc_whole_image_seed42": en.mean(),
                     "int_acc_oracle_ROI": ir.mean(), "int_acc_whole_image_seed42": inn.mean(),
                     "drop_oracle_ROI": d_r[0], "drop_oracle_ROI_lo": d_r[1], "drop_oracle_ROI_hi": d_r[2],
                     "drop_whole_image": d_n[0], "drop_whole_lo": d_n[1], "drop_whole_hi": d_n[2],
                     "ext_ROI_minus_whole": pr[0], "ROI_minus_whole_lo": pr[1], "ROI_minus_whole_hi": pr[2]})
    return pd.DataFrame(rows)


def setting_compare(ext, rng, runs=CN):
    rows = []
    for coh, c in COHORT_CLASS.items():
        i1, c1, p1, _ = ext.sel("main", 1, coh); i2, c2, p2, _ = ext.sel("main", 2, coh)
        if len(p1) == 0 or len(p2) == 0:
            continue
        n1 = p1.index.to_numpy(); k1 = ext.sel("main", 1, coh)[3].pkey.unique(); k2 = ext.sel("main", 2, coh)[3].pkey.unique()
        a1 = pd.Series(np.mean([(ext.patmean("main", 1, r, 1.0, coh)[0].argmax(1) == c) for r in runs], 0), index=k1)
        a2 = pd.Series(np.mean([(ext.patmean("main", 2, r, 1.0, coh)[0].argmax(1) == c) for r in runs], 0), index=k2)
        both = a1.index.intersection(a2.index)
        d, lo, hi, p = boot_paired((a2.loc[both] - a1.loc[both]).to_numpy(), rng)
        rows.append({"cohort": coh, "patients": len(both), "acc_setting1": a1.loc[both].mean(), "acc_setting2": a2.loc[both].mean(),
                     "setting2_minus_setting1": d, "lo": lo, "hi": hi, "p_descriptive": p})
    return pd.DataFrame(rows)


def predicted_class(ext, runs=CN):
    rows = []
    for s in (1, 2):
        for coh, c in COHORT_CLASS.items():
            idx, codes, pat, _ = ext.sel("main", s, coh)
            if len(pat) == 0:
                continue
            sh = np.mean([np.bincount(ext.patmean("main", s, r, 1.0, coh)[0].argmax(1), minlength=3) / len(pat) for r in runs if ext.has("main", r)], 0)
            rows.append({"setting": s, "cohort": coh, "true_class": CLS[c], **{f"predicted_{CLS[k]}": float(sh[k]) for k in range(3)}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ driver
def run_analysis(expected_lock_sha256, root="/kaggle/input", work="/kaggle/working", strict=True, seed=2026):
    t0 = time.time(); out = f"{work}/analysis"; os.makedirs(out, exist_ok=True); rng = np.random.default_rng(seed)
    mp = find_one(root, "lock_manifest.json"); got = LK.sha_file(mp)
    assert got == expected_lock_sha256, f"LOCK MISMATCH: {got} is not {expected_lock_sha256}"
    man = json.load(open(mp)); lockdir = os.path.dirname(mp)
    temps = pd.read_csv(f"{lockdir}/temperatures.csv").set_index("run").T.to_dict()
    temps = {k: float(v["T"]) for k, v in temps.items()}
    ext = External(root); itl = Internal(root)
    assert ext.rec["lock_manifest_sha256"] == expected_lock_sha256 and itl.rec["lock_manifest_sha256"] == expected_lock_sha256, "scoring records belong to another lock"
    print("lock manifest", got[:12], "| external record", ext.sha_record[:12], "| internal record", itl.sha_record[:12], flush=True)
    if strict:
        need = sorted({r for fam in FAMILIES.values() for r in fam} | set(ROI))
        assert all(ext.has("main", r) for r in need if "roi" not in r) and all(itl.has(r) for r in need), "some model outputs are missing"
    res, tables = {}, {}

    def keep(name, df, note="", show=True):
        df = df.copy(); df.to_csv(f"{out}/{name}.csv", index=False); tables[name] = df
        print(f"\n===== {name} {note}=====", flush=True)
        print(df.round(4).to_string(index=False) if show else f"{len(df)} rows saved to {name}.csv (head shown)\n" + df.head(6).round(4).to_string(index=False), flush=True)

    # 1. primary result (A16), Setting 1, and secondary Setting 2
    t1 = main_result(ext, itl, rng, CN, 1)
    if strict:
        cnt = itl.sm.groupby("label").patient.nunique().to_dict()
        assert sorted(t1.n_int_patients.tolist()) == sorted(cnt.values()), f"internal patient counts {t1.n_int_patients.tolist()} do not match Figshare {cnt}"
    keep("t1_primary_delta_d_setting1", t1, "(PRIMARY, A16, Holm over the three cohorts) ")
    keep("t1b_secondary_delta_d_setting2", main_result(ext, itl, rng, CN, 2), "(secondary, Setting 2) ")
    # 2. other architectures, supplementary
    parts = [main_result(ext, itl, rng, rr, s, label=nm) for nm, rr in FAMILIES.items() if nm != "ConvNeXt-Tiny primary (15 runs)" and all(ext.has("main", r) for r in rr) for s in (1, 2)]
    arch = pd.concat(parts) if parts else pd.DataFrame()
    keep("t2_other_architectures", arch, "(supplementary; labeled) ")
    keep("t3_per_run_patient_accuracy", per_run_table(ext, itl, sorted({r for fam in FAMILIES.values() for r in fam})), show=False)
    keep("t4_calibration_before_after_temperature_scaling", calibration(ext, itl, temps, CN), "(15 ConvNeXt-Tiny runs, Setting 1) ")
    sel, conf, aug = deployment_tables(ext, man, rng)
    keep("t5_selective_prediction_deployment", sel, "(locked thresholds) ")
    keep("t6_conformal_observed_coverage", conf, "(observed, not guaranteed) ")
    keep("t7_AUGRC_by_w_deployment", aug, "(descriptive; w was locked before any external score) ")
    keep("t8_baselines_AUGRC", baselines(ext, man, temps, rng), "(U with locked w, max-softmax, 3-seed ensemble entropy) ")
    keep("t9_slice_vs_patient_calibration", slice_vs_patient(ext, man), "(1,000 resamples per cohort) ")
    cal_path = f"{lockdir}/deployment_calibration_patients.csv"
    keep("t10_shift_alarm_KS", shift_alarm(ext, man, cal_path), "(descriptive) ")
    ctl = controls(ext, man); keep("t11_tumor_free_controls", ctl, f"(grid step {ctl.attrs['grid_step']}, control slices {ctl.attrs['n_control_slices']}) ")
    keep("t12_paired_skull_test_Gazi", skull_test(ext, rng))
    keep("t13_oracle_ROI_ablation", roi_table(ext, itl, rng), "(supplementary; oracle ROI is not deployable) ")
    keep("t14_setting2_vs_setting1", setting_compare(ext, rng))
    keep("t15_predicted_class_shares", predicted_class(ext))
    rec = {"lock_manifest_sha256": got, "external_scoring_record_sha256": ext.sha_record, "internal_scoring_record_sha256": itl.sha_record,
           "analysis_py_sha256": LK.sha_file(os.path.abspath(__file__)), "bootstrap_resamples": B, "slice_vs_patient_resamples": BS, "seed": seed,
           "interpretations": INTERPRETATIONS, "outputs": {f"{k}.csv": LK.sha_file(f"{out}/{k}.csv") for k in tables}, "minutes": round((time.time() - t0) / 60, 2)}
    json.dump(rec, open(f"{out}/analysis_record.json", "w"), indent=1, sort_keys=True)
    print("\nANALYSIS RECORD SHA-256:", LK.sha_file(f"{out}/analysis_record.json"))
    print(f"analysis minutes {(time.time() - t0) / 60:.1f}")
    return tables
