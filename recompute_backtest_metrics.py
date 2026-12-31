"""
Recompute full A-share cross-sectional backtest & ablation metrics under strict historical board-specific price limits (`limit_mode="hist"`):
  - Main Board: limit-up > 1.098, limit-down < 0.902
  - STAR Board (688/689): limit-up > 1.196, limit-down < 0.804
  - ChiNext (300/301/302): <= 2020-08-21 -> 1.098 / 0.902; >= 2020-08-24 -> 1.196 / 0.804
  - Open suspended or open limit-up excluded from buying; month-end close limit-down carried over.
"""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

from config import BASE_DIR, DATA_DIR, RESULTS_DIR
sys.path.insert(0, BASE_DIR)

from backtest_engine import calc_nav_metrics, run_backtest
from guotai_dow_report_evolved_scheme import (
    compute_report_evolved_subfactors,
    synthesize_equal_weight_composite,
    synthesize_str20_enhanced_composite,
    winsorize_3mad,
)
from guotai_dow_baseline_pure_scheme import (
    compute_guotai_dow_subfactors,
    synthesize_cross_sectional_composite,
)

OUT_JSON = os.path.join(RESULTS_DIR, "hist_limit_aligned_metrics.json")


def compute_stage1_extra_3(open_, high, low, close, volume):
    """Compute the 3 additional Stage 1 report-only factors for ablation `Stage1_ReportOnly_EW`."""
    eps = 1e-8
    A = (open_ + high + low + close) / 4.0

    # 1. L2_SURVIVAL_POWER_VOL_POS_60D (direction aligned pre-2024: positive)
    vol_med60 = volume.rolling(60, min_periods=30).median().shift(1)
    RV = (volume / (vol_med60 + eps)).replace([np.inf, -np.inf], np.nan)
    tau = ((0.04 * RV) / (1.0 + 0.04 * RV)).clip(0.0, 0.999999)
    Lambda = np.log(1.0 - tau).fillna(0.0).cumsum()
    H60 = high.rolling(60, min_periods=30).max()
    L60 = low.rolling(60, min_periods=30).min()
    PRP = ((A - L60) / (H60 - L60 + eps)).clip(0.0, 1.0)
    Impulse = ((RV - 1.0).clip(0.0, 7.0) ** 1.5) * (0.5 - PRP)
    fac_surv = pd.DataFrame(0.0, index=A.index, columns=A.columns)
    w_sum = pd.DataFrame(0.0, index=A.index, columns=A.columns)
    for k in range(60):
        rw = tau.shift(k) * np.exp(Lambda - Lambda.shift(k))
        fac_surv = fac_surv.add(rw * Impulse.shift(k), fill_value=0.0)
        w_sum = w_sum.add(rw, fill_value=0.0)
    fac_surv = (fac_surv / (w_sum + eps)).where(Impulse.notna().rolling(60, min_periods=30).sum() >= 30, np.nan)

    # 2. L1_TREND_VOL_NET_SUPPORT_RATIO_20D
    Q80 = volume.rolling(20, min_periods=20).quantile(0.80)
    A_v, V_v, C_v, Q_v = A.values, volume.values, close.values, Q80.values
    nr, nc = A_v.shape
    f_trend = np.full((nr, nc), np.nan, dtype=np.float64)
    for c0 in range(0, nc, 500):
        c1 = min(c0 + 500, nc)
        Aw = sliding_window_view(A_v[:, c0:c1], 20, axis=0)
        Vw = sliding_window_view(V_v[:, c0:c1], 20, axis=0)
        qb = Q_v[19:, c0:c1, None]
        ce = C_v[19:, c0:c1]
        valid = (~np.isnan(Aw)) & (~np.isnan(Vw)) & (~np.isnan(qb)) & (~np.isnan(ce[:, :, None]))
        bmask = (Vw >= qb) & valid
        Aw_f = np.where(np.isnan(Aw), 0.0, Aw)
        Vw_f = np.where(np.isnan(Vw), 0.0, Vw)
        bv = Vw_f * bmask
        bvs = np.sum(bv, axis=2)
        pa = np.where(bvs > 0, np.sum(bv * Aw_f, axis=2) / (bvs + eps), np.nan)
        ref = 0.5 * pa + 0.5 * ce
        sdist = np.tanh(10.0 * (ref[:, :, None] - Aw_f) / (ref[:, :, None] + eps))
        denom = np.sum(Vw_f, axis=2)
        fw = np.where((denom > 0) & (~np.isnan(ref)), np.sum(bv * sdist, axis=2) / (denom + eps), np.nan)
        f_trend[19:, c0:c1] = fw
    fac_trend = pd.DataFrame(f_trend, index=A.index, columns=A.columns)

    # 3. L0_UBL_ASYM_SHADOW_VOL_20D_m20
    pr = high - low
    vr = pr > eps
    wd = ((close - low) / (pr + eps)).where(vr, 0.5)
    us = ((high - np.maximum(open_, close)) / (pr + eps)).where(vr, 0.0)
    h20 = high.rolling(20, min_periods=20).max()
    l20 = low.rolling(20, min_periods=20).min()
    pos20 = ((close - l20) / (h20 - l20 + eps)).clip(0.0, 1.0)
    vmp = volume.rolling(20, min_periods=20).median().shift(1)
    gvol = np.tanh(np.maximum(0.0, volume / (vmp + eps) - 1.0))
    sup = (1.0 - pos20) * wd * gvol
    res = pos20 * us * gvol
    fac_ubl = (sup.rolling(20, min_periods=20).mean() - res.rolling(20, min_periods=20).mean() - 0.5 * res.rolling(20, min_periods=20).std()).rolling(20, min_periods=10).mean()

    return fac_surv, fac_trend, fac_ubl


def eval_full_and_oos(panel, col, ls_dir="G10-G1"):
    res = run_backtest(
        panel, factor_col=col, outlier_method="3mad_adj",
        ret_col="ret_next_oc", ic_ret_col="ret_next_oc",
        limit_mode="hist", drop_open_susp=True, ls_direction=ls_dir,
    )
    m_full = res["metrics"].copy()
    grets = res["group_rets"]

    # Long & short excess full
    le_stats = calc_nav_metrics(grets["long_excess"])
    se_stats = calc_nav_metrics(grets["short_excess"])
    m_full["long_excess"] = le_stats
    m_full["short_excess"] = se_stats

    # OOS 202401..202609
    oos_g = grets.loc[grets.index >= 202401]
    oos_stats = calc_nav_metrics(oos_g["LS"])
    oos_stats["long_excess"] = calc_nav_metrics(oos_g["long_excess"])
    oos_stats["short_excess"] = calc_nav_metrics(oos_g["short_excess"])
    m_full["oos_2024_2026"] = oos_stats

    # Yearly breakdown 2014..2026
    yr_dict = {}
    tmp = grets.copy()
    tmp["yr"] = [int(ym) // 100 for ym in tmp.index]
    for yr, grp in tmp.groupby("yr"):
        s_ls = calc_nav_metrics(grp["LS"])
        s_le = calc_nav_metrics(grp["long_excess"])
        yr_dict[str(yr)] = {
            "ls_ann_ret": s_ls["ann_ret"],
            "ls_ann_vol": s_ls["ann_vol"],
            "ls_ir": s_ls["ir"],
            "ls_win_rate": s_ls["win_rate"],
            "ls_max_dd": s_ls["max_dd"],
            "long_ex_ann_ret": s_le["ann_ret"],
        }
    m_full["yearly"] = yr_dict
    return m_full, grets


def compute_4style_purified_col(panel, src_col, out_col):
    """Orthogonalize src_col against ln(dq_mv) + ret20 + vol20 + turn20 cross-sectionally each month."""
    res_arr = np.full(len(panel), np.nan, dtype=np.float64)
    for _, idx_grp in panel.groupby("hold_ym").groups.items():
        idx_a = np.asarray(idx_grp)
        sub = panel.iloc[idx_a]
        u = sub["in_univ"].to_numpy(bool)
        y = sub[src_col].to_numpy(np.float64)
        mv = sub["dq_mv"].to_numpy(np.float64)
        r20 = sub["ret20"].to_numpy(np.float64)
        v20 = sub["vol20"].to_numpy(np.float64)
        t20 = sub["turn20"].to_numpy(np.float64)
        ok = u & (~np.isnan(y)) & (~np.isnan(mv)) & (mv > 0) & (~np.isnan(r20)) & (~np.isnan(v20)) & (~np.isnan(t20))
        if ok.sum() < 50:
            continue
        yv = winsorize_3mad(y[ok])
        X = np.column_stack([
            np.ones(ok.sum()),
            np.log(mv[ok]),
            winsorize_3mad(r20[ok]),
            winsorize_3mad(v20[ok]),
            winsorize_3mad(t20[ok]),
        ])
        beta, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
        tmp = np.full(len(sub), np.nan)
        tmp[ok] = yv - X @ beta
        res_arr[idx_a] = tmp
    panel[out_col] = res_arr


def main():
    t0 = time.time()
    panel = pd.read_parquet(os.path.join(DATA_DIR, "monthly_panel.parquet"))
    cal = pd.read_parquet(os.path.join(DATA_DIR, "trade_calendar.parquet"))["TRADE_DT"].sort_values().tolist()
    sub_cal = [d for d in cal if 20130801 <= d <= 20261031]
    sub_cal_idx = {d: i for i, d in enumerate(sub_cal)}
    valid_codes = sorted(panel["code"].unique().tolist())
    valid_code_set = set(valid_codes)
    code_to_col = {c: j for j, c in enumerate(valid_codes)}
    n_days, n_stocks = len(sub_cal), len(valid_codes)

    eod_tbl = pq.read_table(
        os.path.join(DATA_DIR, "ashareeodprices_2013plus.parquet"),
        columns=["S_INFO_WINDCODE", "TRADE_DT", "S_DQ_OPEN", "S_DQ_HIGH", "S_DQ_LOW", "S_DQ_CLOSE", "S_DQ_VOLUME", "S_DQ_ADJFACTOR", "S_DQ_TRADESTATUS"],
        filters=[("TRADE_DT", ">=", 20130801), ("TRADE_DT", "<=", 20261031)],
    )
    df_eod = eod_tbl.to_pandas()
    df_eod = df_eod[df_eod["S_INFO_WINDCODE"].isin(valid_code_set) & df_eod["TRADE_DT"].isin(sub_cal_idx)].copy()
    r_idx = df_eod["TRADE_DT"].map(sub_cal_idx).to_numpy(np.int32)
    c_idx = df_eod["S_INFO_WINDCODE"].map(code_to_col).to_numpy(np.int32)
    vol_raw = df_eod["S_DQ_VOLUME"].to_numpy(np.float64)
    cls_raw = df_eod["S_DQ_CLOSE"].to_numpy(np.float64)
    fac_raw = df_eod["S_DQ_ADJFACTOR"].to_numpy(np.float64)
    tradable = (vol_raw > 0) & (cls_raw > 0) & (fac_raw > 0)
    is_norm_1d = df_eod["S_DQ_TRADESTATUS"].isin({"交易", "XD", "XR", "DR", "N"}).to_numpy(bool)

    opn_m = np.full((n_days, n_stocks), np.nan)
    hgh_m = np.full((n_days, n_stocks), np.nan)
    low_m = np.full((n_days, n_stocks), np.nan)
    cls_m = np.full((n_days, n_stocks), np.nan)
    vol_m = np.full((n_days, n_stocks), np.nan)
    norm_m = np.zeros((n_days, n_stocks), dtype=bool)

    opn_m[r_idx, c_idx] = np.where(tradable, df_eod["S_DQ_OPEN"].to_numpy(np.float64) * fac_raw, np.nan)
    hgh_m[r_idx, c_idx] = np.where(tradable, df_eod["S_DQ_HIGH"].to_numpy(np.float64) * fac_raw, np.nan)
    low_m[r_idx, c_idx] = np.where(tradable, df_eod["S_DQ_LOW"].to_numpy(np.float64) * fac_raw, np.nan)
    cls_m[r_idx, c_idx] = np.where(tradable, cls_raw * fac_raw, np.nan)
    vol_m[r_idx, c_idx] = np.where(tradable, vol_raw / fac_raw, np.nan)
    norm_m[r_idx, c_idx] = is_norm_1d
    del df_eod, eod_tbl

    # Also load 20D mean turnover `turn20` for 4-style purification & baseline comparison
    der_tbl = pq.read_table(
        os.path.join(DATA_DIR, "asharederivative_2013plus.parquet"),
        columns=["S_INFO_WINDCODE", "TRADE_DT", "S_DQ_TURN"],
        filters=[("TRADE_DT", ">=", 20130801), ("TRADE_DT", "<=", 20261031)],
    ).to_pandas()
    der_tbl = der_tbl[der_tbl["S_INFO_WINDCODE"].isin(valid_code_set) & der_tbl["TRADE_DT"].isin(sub_cal_idx)]
    turn_m = np.full((n_days, n_stocks), np.nan)
    turn_m[der_tbl["TRADE_DT"].map(sub_cal_idx).to_numpy(np.int32), der_tbl["S_INFO_WINDCODE"].map(code_to_col).to_numpy(np.int32)] = der_tbl["S_DQ_TURN"].to_numpy(np.float64) / 100.0
    del der_tbl
    turn_m = np.where(norm_m, turn_m, np.nan)
    turn20_df = pd.DataFrame(turn_m).rolling(20, min_periods=11).mean()

    idx_dt = pd.Index(sub_cal)
    cols_c = pd.Index(valid_codes)
    O_df = pd.DataFrame(opn_m, index=idx_dt, columns=cols_c)
    H_df = pd.DataFrame(hgh_m, index=idx_dt, columns=cols_c)
    L_df = pd.DataFrame(low_m, index=idx_dt, columns=cols_c)
    C_df = pd.DataFrame(cls_m, index=idx_dt, columns=cols_c)
    V_df = pd.DataFrame(vol_m, index=idx_dt, columns=cols_c)

    subs = compute_report_evolved_subfactors(O_df, H_df, L_df, C_df, V_df)
    prev_subs = compute_guotai_dow_subfactors(C_df, H_df, L_df, V_df)
    s1_surv, s1_trend, s1_ubl = compute_stage1_extra_3(O_df, H_df, L_df, C_df, V_df)

    p_r = panel["factor_dt"].map(sub_cal_idx).to_numpy(np.int32)
    p_c = panel["code"].map(code_to_col).to_numpy(np.int32)

    panel["turn20"] = turn20_df.values[p_r, p_c]
    for gk, sk in [
        ("G1", "CUT_PRICE_STATE_VOLAMP_20D"),
        ("G2", "VWAP_POSITION_20D"),
        ("G3", "VOLUME_WEIGHTED_PRICE_POSITION_10D_M20"),
        ("G4", "VOL_SPIKE_REVERSAL_5D_M20"),
        ("G5", "VOL_WEIGHTED_PRICE_SKEW_40D"),
    ]:
        panel[gk] = subs[sk].values[p_r, p_c]

    for pk in prev_subs:
        panel[f"PREV_{pk}"] = prev_subs[pk].values[p_r, p_c]

    panel["S1_SURV"] = s1_surv.values[p_r, p_c]
    panel["S1_TREND"] = -s1_trend.values[p_r, p_c]  # sign_flipped_on_pre2024 = True
    panel["S1_UBL"] = s1_ubl.values[p_r, p_c]

    # Synthesize EW5, ENH, Stage1_ReportOnly_EW, Prev_Pure5
    ew5_a = np.full(len(panel), np.nan)
    enh_a = np.full(len(panel), np.nan)
    s1_a = np.full(len(panel), np.nan)
    prev_a = np.full(len(panel), np.nan)

    for _, grp_idx in panel.groupby("hold_ym").groups.items():
        ia = np.asarray(grp_idx)
        sub = panel.iloc[ia]
        u = sub["in_univ"].to_numpy(bool)
        if u.sum() < 50:
            continue
        uc = sub["code"].values[u]
        mv_s = pd.Series(sub["dq_mv"].values[u], index=uc)

        ew5_s = synthesize_equal_weight_composite({g: pd.Series(sub[g].values[u], index=uc) for g in ["G1", "G2", "G3", "G4", "G5"]}, mv_s)
        enh_s = synthesize_str20_enhanced_composite(ew5_s, pd.Series(sub["str20_turn"].values[u], index=uc), mv_s, 0.35, 0.65)
        s1_s = synthesize_equal_weight_composite({
            "G1": pd.Series(sub["G1"].values[u], index=uc),
            "G5": pd.Series(sub["G5"].values[u], index=uc),
            "SURV": pd.Series(sub["S1_SURV"].values[u], index=uc),
            "TREND": pd.Series(sub["S1_TREND"].values[u], index=uc),
            "UBL": pd.Series(sub["S1_UBL"].values[u], index=uc),
        }, mv_s)
        prev_s = synthesize_cross_sectional_composite({pk: pd.Series(sub[f"PREV_{pk}"].values[u], index=uc) for pk in prev_subs}, mv_s)

        for arr, ser in [(ew5_a, ew5_s), (enh_a, enh_s), (s1_a, s1_s), (prev_a, prev_s)]:
            tmp = np.full(len(sub), np.nan)
            tmp[u] = ser.values
            arr[ia] = tmp

    panel["EW5"] = ew5_a
    panel["ENH"] = enh_a
    panel["STAGE1_EW"] = s1_a
    panel["PREV_PURE5"] = prev_a
    panel["NEG_STR20"] = -panel["str20_turn"]
    panel["NEG_TURN20"] = -panel["turn20"]
    panel["NEG_RET20"] = -panel["ret20"]

    # 4-style purified versions
    for col in ["G1", "G2", "G3", "G4", "G5", "EW5", "ENH", "STAGE1_EW", "PREV_PURE5"]:
        compute_4style_purified_col(panel, col, f"PUR_{col}")

    out = {}
    for col in [
        "G1", "G2", "G3", "G4", "G5",
        "EW5", "ENH", "STAGE1_EW", "PREV_PURE5",
        "NEG_STR20", "NEG_TURN20", "NEG_RET20",
        "PUR_G1", "PUR_G2", "PUR_G3", "PUR_G4", "PUR_G5",
        "PUR_EW5", "PUR_ENH", "PUR_STAGE1_EW", "PUR_PREV_PURE5",
    ]:
        m, _ = eval_full_and_oos(panel, col, ls_dir="G10-G1")
        out[col] = m

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"DONE in {time.time()-t0:.1f}s! Summary:")
    for k in ["G1", "G2", "G3", "G4", "G5", "EW5", "ENH", "STAGE1_EW", "PREV_PURE5", "PUR_EW5", "PUR_G2"]:
        m = out[k]
        o = m["oos_2024_2026"]
        print(f"  {k:12s}: Ann={m['ann_ret']*100:6.2f}% Vol={m['ann_vol']*100:5.2f}% IR={m['ir']:5.2f} WR={m['win_rate']*100:5.2f}% MDD={m['max_dd']*100:5.2f}% NAV={m['final_nav']:5.2f}x | IC={m['ic_mean']:.4f}({m['icir']:.2f}) RankIC={m['rank_ic_mean']:.4f}({m['rank_icir']:.2f}) | OOS: {o['ann_ret']*100:5.2f}%(IR={o['ir']:.2f}, WR={o['win_rate']*100:.1f}%, MDD={o['max_dd']*100:.2f}%)")
    print("\nYearly EW5 vs ENH (2014-2026):")
    for yr in sorted(out["EW5"]["yearly"].keys()):
        ye = out["EW5"]["yearly"][yr]
        yn = out["ENH"]["yearly"][yr]
        print(f"  {yr}: EW5={ye['ls_ann_ret']*100:+6.2f}% | ENH={yn['ls_ann_ret']*100:+6.2f}% | EW5_LE={ye['long_ex_ann_ret']*100:+6.2f}% | Vol={ye['ls_ann_vol']*100:5.2f}% | IR={ye['ls_ir']:5.2f} | WR={ye['ls_win_rate']*100:6.2f}% | MDD={ye['ls_max_dd']*100:5.2f}%")


if __name__ == "__main__":
    main()
