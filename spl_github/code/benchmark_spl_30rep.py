"""30-replication fixed-r timing benchmark: adaptive Fejer vs cold-start and warm-start SDP.

Records single-threaded timings separating model construction/compilation from solver time,
along with solver status, primal/dual feasibility, optimality residuals, and objective gaps.
"""
import json
import os
import platform
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cvxpy as cp
import numpy as np
import pandas as pd
import scipy
import scs
from threadpoolctl import threadpool_limits

import certified_projection as cert
from circular import moments
from separated_degree import certificate_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "benchmark_spl_30rep"
OUT.mkdir(parents=True, exist_ok=True)

REPS = 30
SEEDS = [20261030 + rep for rep in range(REPS)]
N_OBS = 500
KAPPA = 20.0
R_LIST = [4, 8, 12, 24]
ETA = 0.1
SDP_EPS = 5e-8
SDP_MAX_ITERS = 30000

orig_minimize = cert.minimize
timing_box = {"solver": 0.0}


def timed_minimize(*args, **kwargs):
    t0 = time.perf_counter()
    try:
        return orig_minimize(*args, **kwargs)
    finally:
        timing_box["solver"] += time.perf_counter() - t0


cert.minimize = timed_minimize


def repair_psd(Q_val):
    q = (Q_val + Q_val.conj().T) / 2.0
    vals, vecs = np.linalg.eigh(q)
    min_eig = float(vals.min())
    repaired = (vecs * np.maximum(vals, 0.0)) @ vecs.conj().T
    repaired /= np.trace(repaired).real
    a = np.r_[1.0 + 0.0j, [np.sum(np.diag(repaired, k=k)) for k in range(1, q.shape[0])]]
    return a, min_eig


def build_warm_sdp(r):
    Q = cp.Variable((r + 1, r + 1), hermitian=True)
    c_re = cp.Parameter(r)
    c_im = cp.Parameter(r)
    ac = cp.hstack([cp.sum(cp.diag(Q, k=k)) for k in range(1, r + 1)])
    obj = cp.Minimize(0.5 * (cp.sum_squares(cp.real(ac) - c_re) + cp.sum_squares(cp.imag(ac) - c_im)))
    prob = cp.Problem(obj, [Q >> 0, cp.trace(Q) == 1])
    assert prob.is_dcp(dpp=True), f"Warm SDP problem for r={r} is not DPP!"
    return prob, Q, c_re, c_im


def main():
    samples = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        x = rng.vonmises(0.0, KAPPA, N_OBS) % (2.0 * np.pi)
        samples.append(x)

    rows = []
    warm_compile_times = {}

    with threadpool_limits(limits=1):
        for r in R_LIST:
            # Pre-compile warm-start SDP once per r on dummy uniform moments
            t_build0 = time.perf_counter()
            w_prob, w_Q, w_cre, w_cim = build_warm_sdp(r)
            w_cre.value = np.zeros(r)
            w_cim.value = np.zeros(r)
            w_prob.solve(solver="SCS", eps=SDP_EPS, max_iters=SDP_MAX_ITERS, warm_start=False)
            warm_compile_times[str(r)] = time.perf_counter() - t_build0

            # Clear cached matrices before timing each r
            cert.outer_matrix.cache_clear()
            certificate_matrix.cache_clear()

            for rep, x in enumerate(samples):
                c = moments(x, r)
                target = np.r_[c[1:].real, c[1:].imag]

                # 1. Adaptive Fejer projection
                timing_box["solver"] = 0.0
                t0 = time.perf_counter()
                a_ad, info_ad = cert.fit(c, r, N_OBS, eta=ETA, max_ratio=256)
                t_tot = time.perf_counter() - t0
                zi = np.r_[a_ad[1:].real, a_ad[1:].imag]
                obj_ad = 0.5 * float(np.sum((zi - target) ** 2))
                feas_ad = max(0.0, -float(np.min(1.0 + certificate_matrix(r, info_ad["D"]) @ zi)))
                rows.append(dict(
                    rep=rep, seed=SEEDS[rep], r=r, method="adaptive_fejer", status="ok",
                    total_seconds=t_tot,
                    solver_seconds=timing_box["solver"],
                    build_or_overhead_seconds=max(0.0, t_tot - timing_box["solver"]),
                    objective=obj_ad,
                    bound=info_ad["l2_squared_bound"],
                    D=info_ad["D"],
                    min_eigenvalue=np.nan,
                    feasibility_violation=feas_ad,
                    res_pri=np.nan,
                    res_dual=np.nan,
                    duality_gap=np.nan,
                    max_residual=info_ad["max_kkt"],
                    iterations=sum(h["iterations"] for h in info_ad["history"]),
                ))

                # 2. Cold-start numerical SDP (constructed fresh each run)
                t0 = time.perf_counter()
                Q = cp.Variable((r + 1, r + 1), hermitian=True)
                ac = cp.hstack([cp.sum(cp.diag(Q, k=k)) for k in range(1, r + 1)])
                prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(cp.abs(ac - c[1:]))), [Q >> 0, cp.trace(Q) == 1])
                prob.solve(solver="SCS", eps=SDP_EPS, max_iters=SDP_MAX_ITERS, warm_start=False)
                t_tot = time.perf_counter() - t0
                a_cold, min_eig_c = repair_psd(Q.value)
                st_c = prob.solver_stats.extra_stats["info"]
                t_sol_c = float(prob.solver_stats.solve_time)
                obj_cold = 0.5 * float(np.sum(np.abs(a_cold[1:] - c[1:]) ** 2))
                rows.append(dict(
                    rep=rep, seed=SEEDS[rep], r=r, method="sdp_cold", status=str(prob.status),
                    total_seconds=t_tot,
                    solver_seconds=t_sol_c,
                    build_or_overhead_seconds=max(0.0, t_tot - t_sol_c),
                    objective=obj_cold,
                    bound=np.nan,
                    D=np.nan,
                    min_eigenvalue=min_eig_c,
                    feasibility_violation=max(0.0, -min_eig_c),
                    res_pri=float(st_c["res_pri"]),
                    res_dual=float(st_c["res_dual"]),
                    duality_gap=float(st_c["gap"]),
                    max_residual=max(float(st_c["res_pri"]), float(st_c["res_dual"]), float(st_c["gap"])),
                    iterations=int(prob.solver_stats.num_iters),
                ))

                # 3. Warm-start pre-compiled numerical SDP
                t0 = time.perf_counter()
                w_cre.value = c[1:].real
                w_cim.value = c[1:].imag
                w_prob.solve(solver="SCS", eps=SDP_EPS, max_iters=SDP_MAX_ITERS, warm_start=True)
                t_tot = time.perf_counter() - t0
                a_warm, min_eig_w = repair_psd(w_Q.value)
                st_w = w_prob.solver_stats.extra_stats["info"]
                t_sol_w = float(w_prob.solver_stats.solve_time)
                obj_warm = 0.5 * float(np.sum(np.abs(a_warm[1:] - c[1:]) ** 2))
                rows.append(dict(
                    rep=rep, seed=SEEDS[rep], r=r, method="sdp_warm", status=str(w_prob.status),
                    total_seconds=t_tot,
                    solver_seconds=t_sol_w,
                    build_or_overhead_seconds=max(0.0, t_tot - t_sol_w),
                    objective=obj_warm,
                    bound=np.nan,
                    D=np.nan,
                    min_eigenvalue=min_eig_w,
                    feasibility_violation=max(0.0, -min_eig_w),
                    res_pri=float(st_w["res_pri"]),
                    res_dual=float(st_w["res_dual"]),
                    duality_gap=float(st_w["gap"]),
                    max_residual=max(float(st_w["res_pri"]), float(st_w["res_dual"]), float(st_w["gap"])),
                    iterations=int(w_prob.solver_stats.num_iters),
                ))
            print(f"Completed r={r} ({REPS} reps)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "runs.csv", index=False)

    summary_rows = []
    for r in R_LIST:
        sub_r = df[df["r"] == r]
        ad = sub_r[sub_r["method"] == "adaptive_fejer"].set_index("rep").sort_index()
        cold = sub_r[sub_r["method"] == "sdp_cold"].set_index("rep").sort_index()
        warm = sub_r[sub_r["method"] == "sdp_warm"].set_index("rep").sort_index()
        obj_gap = ad["objective"] - cold["objective"]

        for name, grp in [("adaptive_fejer", ad), ("sdp_cold", cold), ("sdp_warm", warm)]:
            q1_t, med_t, q3_t = np.quantile(grp["total_seconds"], [0.25, 0.5, 0.75])
            q1_s, med_s, q3_s = np.quantile(grp["solver_seconds"], [0.25, 0.5, 0.75])
            q1_b, med_b, q3_b = np.quantile(grp["build_or_overhead_seconds"], [0.25, 0.5, 0.75])
            summary_rows.append(dict(
                r=r,
                method=name,
                reps=len(grp),
                optimal_or_ok=int(grp["status"].isin(["ok", "optimal"]).sum()),
                total_median=med_t, total_q1=q1_t, total_q3=q3_t, total_iqr=q3_t - q1_t,
                solver_median=med_s, solver_q1=q1_s, solver_q3=q3_s, solver_iqr=q3_s - q1_s,
                build_median=med_b, build_q1=q1_b, build_q3=q3_b,
                D_median=float(np.median(grp["D"])) if name == "adaptive_fejer" else np.nan,
                D_q1=float(np.quantile(grp["D"], 0.25)) if name == "adaptive_fejer" else np.nan,
                D_q3=float(np.quantile(grp["D"], 0.75)) if name == "adaptive_fejer" else np.nan,
                bound_median=float(np.median(grp["bound"])) if name == "adaptive_fejer" else np.nan,
                obj_gap_median=float(np.median(obj_gap)) if name == "adaptive_fejer" else np.nan,
                max_feas_violation=float(grp["feasibility_violation"].max()),
                max_residual=float(grp["max_residual"].max()),
                median_iterations=float(np.median(grp["iterations"])),
            ))

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT / "summary.csv", index=False)

    manifest = dict(
        reps=REPS,
        seeds=SEEDS,
        n=N_OBS,
        kappa=KAPPA,
        r_list=R_LIST,
        eta=ETA,
        sdp_solver=f"SCS eps={SDP_EPS} max_iters={SDP_MAX_ITERS}",
        warm_compile_seconds_by_r=warm_compile_times,
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        cvxpy=cp.__version__,
        scs=scs.__version__,
        threads=1,
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
