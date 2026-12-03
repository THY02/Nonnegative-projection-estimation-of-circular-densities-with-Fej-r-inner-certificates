"""Verify all seven quantitative tables (Main Tables 1--2 and Supplementary Tables S1--S5)
in manuscript/spl_tables.tex against the saved CSV/JSON outputs in results/.

Uses only the Python 3 standard library.
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "manuscript" / "spl_tables.tex"

SCENARIO_MAP = {
    "Smooth": "smooth",
    "Bimodal": "bimodal",
    "Narrow": "narrow",
    "Boundary": "boundary",
    "Boundary-crossing": "boundary",
    "Uniform": "uniform",
    "Cardioid": "zero_cardioid",
    "Cardioid with zero": "zero_cardioid",
}

METHOD_MAP_S5 = {
    r"Adaptive Fej\'er": "adaptive_fejer",
    "SDP (cold)": "sdp_cold",
    "SDP (warm)": "sdp_warm",
}


def read_csv(rel_path):
    with (ROOT / rel_path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def index_by(rows, *keys):
    return {tuple(r[k] for k in keys): r for r in rows}


def extract_table_rows(label):
    text = TEX.read_text(encoding="utf-8")
    marker = rf"\label{{{label}}}"
    if marker not in text:
        raise AssertionError(f"Missing table label {label} in {TEX}")
    chunk = text.split(marker, 1)[1]
    body = chunk.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    rows = []
    for line in body.split(r"\\"):
        if "&" in line:
            rows.append([cell.strip() for cell in line.split("&")])
    return rows


def parse_decimals(cell):
    clean = cell.replace(r"\(", "").replace(r"\)", "").replace("$", "")
    return [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", clean)]


def parse_sci(cell):
    clean = cell.replace(r"\(", "").replace(r"\)", "").replace("$", "").strip()
    m = re.match(r"^([-+]?\d+(?:\.\d+)?)\s*\\times\s*10\^\{([-+]?\d+)\}$", clean)
    if m:
        return float(m.group(1)) * (10.0 ** int(m.group(2)))
    return float(clean)


def assert_close(observed, expected, tol, context):
    if abs(float(observed) - float(expected)) > tol:
        raise AssertionError(
            f"{context}: displayed={observed}, saved={expected}, diff={abs(float(observed)-float(expected)):.3e}, tol={tol}"
        )


def check_mise_table(label, expected_rows, summary_index):
    rows = extract_table_rows(label)
    assert len(rows) == expected_rows, f"{label}: expected {expected_rows} rows, got {len(rows)}"
    for scen_label, n_str, adapt_cell, grid_cell, sdp_cell, fejer_cell, dsdp_cell, dfejer_cell in rows:
        scen = SCENARIO_MAP[scen_label]
        adapt_mise, adapt_mcse = parse_decimals(adapt_cell)
        dsdp_val, dsdp_se = parse_decimals(dsdp_cell)
        dfejer_val, dfejer_se = parse_decimals(dfejer_cell)

        ref = summary_index[(scen, n_str, "certified")]
        grid = summary_index[(scen, n_str, "grid_repair_cv")]
        sdp = summary_index[(scen, n_str, "sdp_cv")]
        fejer = summary_index[(scen, n_str, "fejer_kde")]

        assert_close(adapt_mise, ref["mise"], 5.1e-7, f"{label} {scen} n={n_str} adapt MISE")
        assert_close(adapt_mcse, ref["mcse"], 5.1e-7, f"{label} {scen} n={n_str} adapt MCSE")
        assert_close(parse_decimals(grid_cell)[0], grid["mise"], 5.1e-7, f"{label} {scen} n={n_str} grid MISE")
        assert_close(parse_decimals(sdp_cell)[0], sdp["mise"], 5.1e-7, f"{label} {scen} n={n_str} sdp MISE")
        assert_close(parse_decimals(fejer_cell)[0], fejer["mise"], 5.1e-7, f"{label} {scen} n={n_str} fejer MISE")
        assert_close(dsdp_val, sdp["adaptive_minus_method"], 5.1e-7, f"{label} {scen} n={n_str} adapt-sdp")
        assert_close(dsdp_se, sdp["paired_mcse"], 5.1e-7, f"{label} {scen} n={n_str} adapt-sdp MCSE")
        assert_close(dfejer_val, fejer["adaptive_minus_method"], 5.1e-7, f"{label} {scen} n={n_str} adapt-fejer")
        assert_close(dfejer_se, fejer["paired_mcse"], 5.1e-7, f"{label} {scen} n={n_str} adapt-fejer MCSE")


def main():
    # 1. Main Table 1 (tab:mise) & Supplementary Table S2 (tab:s2)
    matched40 = index_by(read_csv("results/spl_matched_40rep/summary.csv"), "scenario", "n", "method")
    check_mise_table("tab:mise", 8, matched40)
    check_mise_table("tab:s2", 12, matched40)

    # 2. Main Table 2 (tab:time) & Supplementary Table S5 (tab:s5)
    bench = index_by(read_csv("results/benchmark_spl_30rep/summary.csv"), "r", "method")
    bench_runs = read_csv("results/benchmark_spl_30rep/runs.csv")
    assert len(bench_runs) == 360, f"Expected 360 timing runs, got {len(bench_runs)}"
    assert all(row["status"] in ("ok", "optimal") for row in bench_runs)

    t2_rows = extract_table_rows("tab:time")
    assert len(t2_rows) == 4
    for r_str, d_cell, ad_tot, ad_slsqp, sc_tot, sc_scs, sw_tot, sw_scs, ed_cell in t2_rows:
        ad = bench[(r_str, "adaptive_fejer")]
        sc = bench[(r_str, "sdp_cold")]
        sw = bench[(r_str, "sdp_warm")]

        d_med, d_q1, d_q3 = parse_decimals(d_cell)
        assert_close(d_med, ad["D_median"], 1e-9, f"tab:time r={r_str} D_median")
        assert_close(d_q1, ad["D_q1"], 1e-9, f"tab:time r={r_str} D_q1")
        assert_close(d_q3, ad["D_q3"], 1e-9, f"tab:time r={r_str} D_q3")

        for cell, rec, col, tag in [
            (ad_tot, ad, "total", "adapt total"),
            (ad_slsqp, ad, "solver", "adapt SLSQP"),
            (sc_tot, sc, "total", "SDP cold total"),
            (sc_scs, sc, "solver", "SDP cold SCS"),
            (sw_tot, sw, "total", "SDP warm total"),
            (sw_scs, sw, "solver", "SDP warm SCS"),
        ]:
            med_ms, iqr_ms = parse_decimals(cell)
            assert_close(med_ms, 1000.0 * float(rec[f"{col}_median"]), 0.0051, f"tab:time r={r_str} {tag} med")
            # Allow up to 0.006 ms (within 1 unit of last displayed digit) for quartile-difference rounding.
            assert_close(iqr_ms, 1000.0 * float(rec[f"{col}_iqr"]), 0.006, f"tab:time r={r_str} {tag} iqr")

        ed_val, gap_val = parse_decimals(ed_cell)
        assert_close(ed_val, ad["bound_median"], 5.1e-7, f"tab:time r={r_str} E_D")
        assert_close(gap_val, ad["obj_gap_median"], 5.1e-7, f"tab:time r={r_str} obj_gap")

    s5_rows = extract_table_rows("tab:s5")
    assert len(s5_rows) == 12
    for r_str, m_label, ok_str, build_cell, sol_cell, iters_str, feas_cell, res_cell in s5_rows:
        rec = bench[(r_str, METHOD_MAP_S5[m_label])]
        assert int(ok_str) == int(rec["optimal_or_ok"]) == 30
        b_med, b_q1, b_q3 = parse_decimals(build_cell)
        s_med, s_q1, s_q3 = parse_decimals(sol_cell)
        assert_close(b_med, 1000.0 * float(rec["build_median"]), 0.006, f"tab:s5 r={r_str} {m_label} build med")
        assert_close(b_q1, 1000.0 * float(rec["build_q1"]), 0.006, f"tab:s5 r={r_str} {m_label} build q1")
        assert_close(b_q3, 1000.0 * float(rec["build_q3"]), 0.006, f"tab:s5 r={r_str} {m_label} build q3")
        assert_close(s_med, 1000.0 * float(rec["solver_median"]), 0.006, f"tab:s5 r={r_str} {m_label} solver med")
        assert_close(s_q1, 1000.0 * float(rec["solver_q1"]), 0.006, f"tab:s5 r={r_str} {m_label} solver q1")
        assert_close(s_q3, 1000.0 * float(rec["solver_q3"]), 0.006, f"tab:s5 r={r_str} {m_label} solver q3")
        assert_close(float(iters_str), rec["median_iterations"], 0.051, f"tab:s5 r={r_str} {m_label} iters")
        feas_disp = parse_sci(feas_cell)
        feas_saved = float(rec["max_feas_violation"])
        if feas_saved == 0.0:
            assert feas_disp == 0.0
        else:
            assert abs(feas_disp - feas_saved) / feas_saved <= 0.01
        res_disp = parse_sci(res_cell)
        res_saved = float(rec["max_residual"])
        assert abs(res_disp - res_saved) / res_saved <= 0.01

    # 3. Supplementary Table S1 (tab:s1): 1,200-sample penalised CV
    pen = index_by(read_csv("results/v7_envelope_expansion/summary.csv"), "scenario", "n", "method")
    s1_rows = extract_table_rows("tab:s1")
    assert len(s1_rows) == 12
    for scen_label, n_str, unpen_s, fixed_s, local_s, diff_cell in s1_rows:
        scen = SCENARIO_MAP[scen_label]
        assert_close(unpen_s, pen[(scen, n_str, "ordinary")]["mise"], 5.1e-7, f"tab:s1 {scen} n={n_str} unpen")
        assert_close(fixed_s, pen[(scen, n_str, "fixed")]["mise"], 5.1e-7, f"tab:s1 {scen} n={n_str} fixed")
        assert_close(local_s, pen[(scen, n_str, "local")]["mise"], 5.1e-7, f"tab:s1 {scen} n={n_str} local")
        d_val, d_se = parse_decimals(diff_cell)
        loc_rec = pen[(scen, n_str, "local")]
        assert_close(d_val, loc_rec["fixed_delta"], 5.1e-7, f"tab:s1 {scen} n={n_str} delta")
        assert_close(d_se, loc_rec["fixed_paired_mcse"], 5.1e-7, f"tab:s1 {scen} n={n_str} delta MCSE")

    # 4. Supplementary Table S3 (tab:s3): 60-replication pooled comparison
    v8 = index_by(read_csv("results/v8_targeted/summary.csv"), "scenario", "n", "batch", "method")
    s3_rows = extract_table_rows("tab:s3")
    assert len(s3_rows) == 4
    for scen_label, n_str, adapt_cell, grid_s, sdp_s, fejer_s, dsdp_cell, dfejer_cell in s3_rows:
        scen = SCENARIO_MAP[scen_label]
        adapt_mise, adapt_mcse = parse_decimals(adapt_cell)
        dsdp_val, dsdp_se = parse_decimals(dsdp_cell)
        dfejer_val, dfejer_se = parse_decimals(dfejer_cell)

        ref = v8[(scen, n_str, "pooled60", "certified")]
        grid = v8[(scen, n_str, "pooled60", "grid_repair_cv")]
        sdp = v8[(scen, n_str, "pooled60", "sdp_cv")]
        fejer = v8[(scen, n_str, "pooled60", "fejer_kde")]

        assert_close(adapt_mise, ref["mise"], 5.1e-7, f"tab:s3 {scen} n={n_str} adapt MISE")
        assert_close(adapt_mcse, ref["mcse"], 5.1e-7, f"tab:s3 {scen} n={n_str} adapt MCSE")
        assert_close(grid_s, grid["mise"], 5.1e-7, f"tab:s3 {scen} n={n_str} grid MISE")
        assert_close(sdp_s, sdp["mise"], 5.1e-7, f"tab:s3 {scen} n={n_str} sdp MISE")
        assert_close(fejer_s, fejer["mise"], 5.1e-7, f"tab:s3 {scen} n={n_str} fejer MISE")
        # Note: v8_targeted stores method_minus_certified, whereas table reports Adapt - comparator.
        assert_close(dsdp_val, -float(sdp["method_minus_certified"]), 5.1e-7, f"tab:s3 {scen} n={n_str} adapt-sdp")
        assert_close(dsdp_se, sdp["paired_mcse"], 5.1e-7, f"tab:s3 {scen} n={n_str} adapt-sdp MCSE")
        assert_close(dfejer_val, -float(fejer["method_minus_certified"]), 5.1e-7, f"tab:s3 {scen} n={n_str} adapt-fejer")
        assert_close(dfejer_se, fejer["paired_mcse"], 5.1e-7, f"tab:s3 {scen} n={n_str} adapt-fejer MCSE")

    # 5. Supplementary Table S4 (tab:s4): D/r ratio and direct vs dual-ball diagnostics
    diag = index_by(read_csv("results/certificate_bound_diagnostics/summary.csv"), "scenario", "n")
    s4_rows = extract_table_rows("tab:s4")
    assert len(s4_rows) == 12
    for scen_label, n_str, count_s, ratio_cell, direct_s, ball_s, tie_s in s4_rows:
        scen = SCENARIO_MAP[scen_label]
        rec = diag[(scen, n_str)]
        assert int(count_s) == int(rec["active"])
        med_r, q1_r, q3_r = parse_decimals(ratio_cell)
        assert_close(med_r, rec["ratio_median"], 1e-9, f"tab:s4 {scen} n={n_str} ratio_median")
        assert_close(q1_r, rec["ratio_q1"], 1e-9, f"tab:s4 {scen} n={n_str} ratio_q1")
        assert_close(q3_r, rec["ratio_q3"], 1e-9, f"tab:s4 {scen} n={n_str} ratio_q3")
        assert_close(direct_s.replace(r"\%", ""), 100.0 * float(rec["direct_fraction"]), 0.051, f"tab:s4 {scen} n={n_str} direct%")
        assert_close(ball_s.replace(r"\%", ""), 100.0 * float(rec["ball_fraction"]), 0.051, f"tab:s4 {scen} n={n_str} ball%")
        assert_close(tie_s.replace(r"\%", ""), 100.0 * float(rec["tie_fraction"]), 0.051, f"tab:s4 {scen} n={n_str} tie%")

    # 6. Headline manifest & rational-verification checks cited in main text and Section S3
    fair_manifest = json.loads((ROOT / "results/fair_baselines_20261104/manifest.json").read_text(encoding="utf-8"))
    assert fair_manifest["sample_groups"] == 480
    assert fair_manifest["total_fits"] == 109440
    assert fair_manifest["failures"] == 0
    assert fair_manifest["sdp_status"] == {"optimal": 12790}

    rat = json.loads((ROOT / "results/rational_boundary_check.json").read_text(encoding="utf-8"))
    assert rat["passed"] is True and rat["comparisons"] == 12

    print("PASS: All 7 quantitative tables (Main Tables 1--2, Supplementary Tables S1--S5)")
    print("      and headline diagnostic manifests match saved records to displayed precision.")
    print("Note: This script verifies saved records, not independent reruns or interval arithmetic.")


if __name__ == "__main__":
    main()
