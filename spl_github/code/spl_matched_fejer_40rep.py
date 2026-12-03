"""Evaluate direct Fejer KDE on the exact 40 paired samples from fair_baselines_20261104
across all 6 scenarios, cross-verifying bimodal and narrow against v8_targeted."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from circular import moments, l2score, multiplier
from certified_experiment import NAMES, draw, truth, H, FEJER

ROOT = Path(__file__).resolve().parents[1]
FAIR = ROOT / "results" / "fair_baselines_20261104" / "trials.csv"
V8 = ROOT / "results" / "v8_targeted" / "summary.csv"
OUT = ROOT / "results" / "spl_matched_40rep"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261104
REPS = 40


def main():
    fair = pd.read_csv(FAIR)
    fejer_rows = []
    max_d = max(FEJER)
    for si, name in enumerate(NAMES):
        true_c = truth(name)
        for n in [100, 500]:
            for rep in range(REPS):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, si, n, rep]))
                x = draw(name, n, rng)
                folds = np.array_split(rng.permutation(n), 5)
                cv = [
                    (
                        moments(x[np.setdiff1d(np.arange(n), ids)], max_d),
                        moments(x[ids], max_d),
                        len(ids),
                    )
                    for ids in folds
                ]
                full = moments(x, max_d)
                scores = []
                for d in FEJER:
                    val = 0.0
                    mult = multiplier(d)
                    for ct, valid, nv in cv:
                        a = mult * ct[: d + 1]
                        val += (nv / n) * l2score(a, valid)
                    scores.append(float(val))
                j = int(np.argmin(scores))
                d_star = FEJER[j]
                a = multiplier(d_star) * full[: d_star + 1]
                ise = float(np.sum(np.abs(np.pad(a, (0, H + 1 - len(a)))[1:] - true_c[1:]) ** 2) / np.pi)
                fejer_rows.append(dict(
                    scenario=name, n=n, rep=rep, method="fejer_kde", r=d_star, ratio=0,
                    ise=ise, cv_score=scores[j], r_boundary=(d_star == max_d), ratio_boundary=False,
                ))

    fdf = pd.DataFrame(fejer_rows)
    combined = pd.concat([fair, fdf], ignore_index=True)
    combined.to_csv(OUT / "trials.csv", index=False)

    # Cross-check bimodal & narrow against v8_targeted old40
    v8 = pd.read_csv(V8)
    v8_old = v8[(v8["batch"] == "old40") & (v8["method"] == "fejer_kde")]
    max_check_diff = 0.0
    for row in v8_old.itertuples(index=False):
        m = fdf[(fdf["scenario"] == row.scenario) & (fdf["n"] == row.n)]["ise"].mean()
        max_check_diff = max(max_check_diff, abs(m - row.mise))
    assert max_check_diff < 1e-13, f"Cross-check failed: {max_check_diff}"

    # Build unified paired summary table
    summary_rows = []
    for name in NAMES:
        for n in [100, 500]:
            sub = combined[(combined["scenario"] == name) & (combined["n"] == n)]
            ref = sub[sub["method"] == "certified"].set_index("rep").sort_index()
            for method in ["certified", "grid_repair_cv", "sdp_cv", "fejer_kde"]:
                grp = sub[sub["method"] == method].set_index("rep").sort_index()
                assert grp.index.equals(ref.index)
                diff = ref["ise"] - grp["ise"]  # adaptive minus comparator
                summary_rows.append(dict(
                    scenario=name,
                    n=n,
                    method=method,
                    reps=len(grp),
                    mise=float(grp["ise"].mean()),
                    mcse=float(grp["ise"].std(ddof=1) / np.sqrt(len(grp))),
                    adaptive_minus_method=float(diff.mean()),
                    paired_mcse=float(diff.std(ddof=1) / np.sqrt(len(diff))),
                ))
    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(OUT / "summary.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        seed=SEED, reps=REPS, v8_old40_max_diff=max_check_diff,
        scenarios=NAMES, methods=["certified", "grid_repair_cv", "sdp_cv", "fejer_kde"],
    ), indent=2), encoding="utf-8")
    print(f"Verified against v8_targeted old40 (max diff = {max_check_diff:.3e})")
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
