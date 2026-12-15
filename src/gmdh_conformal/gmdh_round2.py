"""
gmdh_round2.py - experiments for Reviewer 2, second round (NEXRES-D-26-03152R1).
Needs gmdh_revision.py in the same folder. Uses the SAME 25 splits, seeds and preprocessing.

R2.3  Degree-matched baselines with split conformal:
        Poly3-RidgeCV, Poly4-RidgeCV : all monomials up to degree 3 / 4, standardised, ridge penalty by CV
        Poly4-LassoCV                : sparse degree-4 polynomial (also gives a term count)
      GMDH-d2 is refitted on each split as the reference (identical to the published run).
R2.4  Compactness of the GMDH equation: exact symbolic expansion of every fitted depth-2 model,
      terms ranked by contribution (|coef| x sd of the monomial on the fitting data), truncated to the
      top k terms, recalibrated with split conformal, scored on the test fold.

Colab (about 30-90 min; resumable per dataset):
  !pip -q install openpyxl
  !python gmdh_round2.py run
  !python gmdh_round2.py analyse > round2_report.txt; cat round2_report.txt
Outputs: r2_out/r2_<dataset>.csv, round2_report.txt
"""
import argparse, glob, itertools, os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
warnings.filterwarnings("ignore")
from gmdh_revision import (SEED, ALPHA, N_SPLITS, CAL_FRAC, DATASETS, load_dataset, absres, conformal_q,
                           interval_metrics, fit_gmdh, gmdh_transform)

OUT = "r2_out"
KS = (1, 2, 3, 5, 10, 20)


# ------------------------------------------------------------------ exact polynomial algebra
def p_add(a, b, wb=1.0):
    out = dict(a)
    for m, c in b.items():
        out[m] = out.get(m, 0.0) + wb * c
    return out


def p_mul(a, b):
    out = {}
    for (m1, c1), (m2, c2) in itertools.product(a.items(), b.items()):
        m = tuple(x + y for x, y in zip(m1, m2)); out[m] = out.get(m, 0.0) + c1 * c2
    return out


def expand_gmdh(layers, final, d):
    one = (0,) * d
    inputs = [{tuple(1 if k == i else 0 for k in range(d)): 1.0} for i in range(d)]
    for nodes in layers:
        outs = []
        for _, i, j, c in nodes:
            u, v = inputs[i], inputs[j]
            p = {one: c[0]}
            for coef, term in ((c[1], u), (c[2], v), (c[3], p_mul(u, u)), (c[4], p_mul(u, v)), (c[5], p_mul(v, v))):
                p = p_add(p, term, coef)
            outs.append(p)
        inputs = outs
    poly = {one: float(final.intercept_)}
    for w, p in zip(final.coef_, inputs):
        poly = p_add(poly, p, float(w))
    return {m: c for m, c in poly.items() if abs(c) > 1e-12}


def eval_poly(poly, X, keep=None):
    mons = list(poly) if keep is None else keep
    out = np.zeros(len(X))
    for m in mons:
        out += poly[m] * np.prod(X ** np.array(m), axis=1)
    return out


# ------------------------------------------------------------------ one split
def run_fold(X, y, name, rep, fold_no, tr_idx, te_idx):
    seed_base = SEED + 1000 * rep
    rng = np.random.default_rng(seed_base + fold_no * 10000); perm = rng.permutation(len(tr_idx))
    n_cal = min(max(int(len(tr_idx) * CAL_FRAC), 1), len(tr_idx) - 1)
    cal_i, trn_i = tr_idx[perm[:n_cal]], tr_idx[perm[n_cal:]]
    sx = StandardScaler().fit(X[trn_i]); ym, ys = y[trn_i].mean(), y[trn_i].std()
    Xtr, Xca, Xte = sx.transform(X[trn_i]), sx.transform(X[cal_i]), sx.transform(X[te_idx])
    ytr, yca, yte = (y[trn_i] - ym) / ys, (y[cal_i] - ym) / ys, (y[te_idx] - ym) / ys
    ms = seed_base + fold_no * 100 + 1
    base = dict(dataset=name, rep=rep, fold=fold_no, n_train=len(trn_i), n_cal=n_cal, n_test=len(te_idx))
    rows = []

    layers, final, _ = fit_gmdh(Xtr, ytr, 2, ms)
    ptr, pca, pte = (final.predict(gmdh_transform(Z, layers)) for Z in (Xtr, Xca, Xte))
    rows.append({**base, "method": "GMDH-d2", **absres(pca, yca, pte, yte)})

    # degree-matched polynomial baselines
    for deg in (3, 4):
        m = make_pipeline(PolynomialFeatures(deg, include_bias=False), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-3, 4, 15))).fit(Xtr, ytr)
        rows.append({**base, "method": f"Poly{deg}-RidgeCV", **absres(m.predict(Xca), yca, m.predict(Xte), yte),
                     "n_terms": m[0].n_output_features_, "ridge_alpha": float(m[-1].alpha_)})
    m = make_pipeline(PolynomialFeatures(4, include_bias=False), StandardScaler(),
                      LassoCV(alphas=np.logspace(-4, 0, 30), cv=5, max_iter=5000, n_jobs=-1, random_state=ms)).fit(Xtr, ytr)
    rows.append({**base, "method": "Poly4-LassoCV", **absres(m.predict(Xca), yca, m.predict(Xte), yte),
                 "n_terms": int(np.sum(np.abs(m[-1].coef_) > 1e-10))})

    # compactness: exact expansion, truncation to top-k terms, conformal recalibration
    poly = expand_gmdh(layers, final, X.shape[1])
    full_tr = eval_poly(poly, Xtr)
    rows[0]["n_terms"] = len(poly)
    rows[0]["expansion_max_abs_err"] = float(np.max(np.abs(full_tr - ptr)))   # must be ~0
    one = (0,) * X.shape[1]
    contrib = {mo: abs(c) * (np.std(np.prod(Xtr ** np.array(mo), axis=1)) if mo != one else 0.0) for mo, c in poly.items()}
    ranked = [mo for mo in sorted(contrib, key=contrib.get, reverse=True) if mo != one]
    var_full = np.var(pte)
    for k in KS:
        keep = [one] + ranked[:k] if one in poly else ranked[:k]
        tca, tte = eval_poly(poly, Xca, keep), eval_poly(poly, Xte, keep)
        r = absres(tca, yca, tte, yte)
        r["fidelity_r2"] = float(1 - np.mean((tte - pte) ** 2) / var_full) if var_full > 0 else np.nan
        r["max_degree"] = int(max((sum(mo) for mo in ranked[:k]), default=0))
        rows.append({**base, "method": f"GMDH-d2-top{k}", "n_terms": k, **r})
    if rep == 0 and fold_no == 1:
        rows[0]["top_terms"] = "; ".join(f"{poly[mo]:+.3f}*" + "*".join(f"z{i + 1}^{e}" if e > 1 else f"z{i + 1}"
                                         for i, e in enumerate(mo) if e) for mo in ranked[:10])
    return rows


def run(args):
    os.makedirs(OUT, exist_ok=True)
    for name in args.datasets.split(","):
        f = f"{OUT}/r2_{name}.csv"
        if os.path.exists(f):
            print(f"{name}: done, skipping"); continue
        X, y = load_dataset(name, args.synthetic); t0 = time.time(); R = []
        for rep in range(args.repeats):
            kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + rep)
            for fold_no, (tr, te) in enumerate(kf.split(X), start=1):
                R += run_fold(X, y, name, rep, fold_no, tr, te)
            print(f"{name} repeat {rep}: {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(R).to_csv(f, index=False)


# ------------------------------------------------------------------ analysis
def corrected_t(d, ratio):
    J = len(d); se = np.sqrt((1 / J + ratio) * np.var(d, ddof=1))
    return 2 * tdist.sf(abs(d.mean() / se), J - 1) if se > 0 else np.nan


def analyse(args):
    D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/r2_*.csv"))])
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    order = [d for d in DATASETS if d in set(D.dataset)] if not args.synthetic else sorted(D.dataset.unique())
    print(f"Splits per dataset: {D[D.method == 'GMDH-d2'].groupby('dataset').size().to_dict()}")
    print(f"Exact-expansion check, max |expanded - fitted| on fitting data: {D[D.method == 'GMDH-d2'].expansion_max_abs_err.max():.2e}")

    meth = ["GMDH-d2", "Poly3-RidgeCV", "Poly4-RidgeCV", "Poly4-LassoCV"]
    for metric in ("cov", "width", "winkler", "mse"):
        t = D[D.method.isin(meth)].groupby(["dataset", "method"])[metric].agg(["mean", "std"]).unstack("method")
        fmt = t["mean"].reindex(columns=meth).round(3).astype(str) + " ± " + t["std"].reindex(columns=meth).round(3).astype(str)
        print(f"\n1. {metric.upper()} (mean ± sd over splits)"); print(fmt.reindex(order).to_string())
    print("\n   Median number of terms:")
    print(D[D.method.isin(meth)].groupby(["dataset", "method"]).n_terms.median().unstack().reindex(columns=meth).reindex(order).to_string())

    print("\n2. GMDH-d2 minus degree-matched baseline, Winkler score (corrected resampled t-test, outer training fold)")
    for ds in order:
        sub = D[D.dataset == ds]; g = sub.pivot_table(index=["rep", "fold"], columns="method", values="winkler")
        ratio = float((sub.n_test / (sub.n_train + sub.n_cal)).mean())
        for b in meth[1:]:
            d = (g["GMDH-d2"] - g[b]).dropna().values
            if len(d) < 3: continue
            p = corrected_t(d, ratio); ps = "<0.001" if p < 0.001 else f"{p:.3f}"
            print(f"   {ds:10s} vs {b:14s}: mean diff {d.mean():+.3f}; GMDH better in {(d < 0).mean():.0%} of {len(d)}; corrected p={ps}")

    print("\n3. COMPACTNESS: GMDH-d2 truncated to its top-k terms (recalibrated). Fidelity R2 = agreement with the full model")
    T = D[D.method.str.startswith("GMDH-d2")].copy()
    T["k"] = T.method.str.extract(r"top(\d+)").astype(float).fillna(-1)
    for metric in ("fidelity_r2", "winkler", "cov"):
        tt = T[T.k > 0].groupby(["dataset", "k"])[metric].mean().unstack("k")
        full = T[T.k < 0].groupby("dataset")[metric].mean() if metric != "fidelity_r2" else None
        if full is not None: tt["full"] = full
        print(f"\n   {metric} by k"); print(tt.reindex(order).round(3).to_string())
    print("\n   Smallest k reaching fidelity R2 >= 0.95 / 0.99 (mean over splits):")
    for ds in order:
        f = T[(T.dataset == ds) & (T.k > 0)].groupby("k").fidelity_r2.mean()
        k95 = next((int(k) for k, v in f.items() if v >= 0.95), None); k99 = next((int(k) for k, v in f.items() if v >= 0.99), None)
        print(f"   {ds:10s} k95={k95} k99={k99}  (full model median terms {int(T[(T.dataset == ds) & (T.k < 0)].n_terms.median())})")
    ex = D[(D.method == "GMDH-d2") & D.top_terms.notna()] if "top_terms" in D else pd.DataFrame()
    for _, r in ex.iterrows():
        print(f"\n   {r.dataset} (repetition 0, fold 1) top-10 terms: {r.top_terms}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "analyse"])
    ap.add_argument("--repeats", type=int, default=5); ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(); {"run": run, "analyse": analyse}[a.cmd](a)
