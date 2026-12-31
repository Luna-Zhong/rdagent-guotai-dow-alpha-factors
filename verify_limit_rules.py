"""
Verify and align the GuoTai x Dow Report-Evolved 5-Factor backtest with the
exact A-share historical board-specific limit-up / limit-down rules:
  - Main Board: limit-up > 1.098, limit-down < 0.902
  - STAR Board (688/689): limit-up > 1.196, limit-down < 0.804
  - ChiNext (300/301/302):
      * <= 2020-08-21: limit-up > 1.098, limit-down < 0.902
      * >= 2020-08-24: limit-up > 1.196, limit-down < 0.804
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import BASE_DIR, DATA_DIR, RESULTS_DIR
sys.path.insert(0, BASE_DIR)

from backtest_engine import calc_nav_metrics, run_backtest
from guotai_dow_report_evolved_scheme import (
    compute_report_evolved_subfactors,
    cross_sec_neutralize_zscore,
    synthesize_equal_weight_composite,
    synthesize_str20_enhanced_composite,
)

JSON_PATH = os.path.join(RESULTS_DIR, "ashare_comparison_evaluation.json")


def main():
    t0 = time.time()
    print("[1/4] Loading monthly_panel.parquet & trade_calendar...")
    panel = pd.read_parquet(os.path.join(DATA_DIR, "monthly_panel.parquet"))
    cal = pd.read_parquet(os.path.join(DATA_DIR, "trade_calendar.parquet"))["TRADE_DT"].sort_values().tolist()
    sub_cal = [d for d in cal if 20130801 <= d <= 20261031]
    sub_cal_idx = {d: i for i, d in enumerate(sub_cal)}

    valid_codes = sorted(panel["code"].unique().tolist())
    valid_code_set = set(valid_codes)
    code_to_col = {c: j for j, c in enumerate(valid_codes)}
    n_days, n_stocks = len(sub_cal), len(valid_codes)
    print(f"  Calendar days={n_days}, unique stocks in panel={n_stocks}")

    print("[2/4] Loading daily OHLCV from ashareeodprices_2013plus.parquet...")
    eod_tbl = pq.read_table(
        os.path.join(DATA_DIR, "ashareeodprices_2013plus.parquet"),
        columns=[
            "S_INFO_WINDCODE", "TRADE_DT", "S_DQ_PRECLOSE",
            "S_DQ_OPEN", "S_DQ_HIGH", "S_DQ_LOW", "S_DQ_CLOSE",
            "S_DQ_VOLUME", "S_DQ_ADJOPEN", "S_DQ_ADJCLOSE", "S_DQ_ADJFACTOR",
            "S_DQ_TRADESTATUS",
        ],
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

    opn_m = np.full((n_days, n_stocks), np.nan, dtype=np.float64)
    hgh_m = np.full((n_days, n_stocks), np.nan, dtype=np.float64)
    low_m = np.full((n_days, n_stocks), np.nan, dtype=np.float64)
    cls_m = np.full((n_days, n_stocks), np.nan, dtype=np.float64)
    vol_m = np.full((n_days, n_stocks), np.nan, dtype=np.float64)

    opn_m[r_idx, c_idx] = np.where(tradable, df_eod["S_DQ_OPEN"].to_numpy(np.float64) * fac_raw, np.nan)
    hgh_m[r_idx, c_idx] = np.where(tradable, df_eod["S_DQ_HIGH"].to_numpy(np.float64) * fac_raw, np.nan)
    low_m[r_idx, c_idx] = np.where(tradable, df_eod["S_DQ_LOW"].to_numpy(np.float64) * fac_raw, np.nan)
    cls_m[r_idx, c_idx] = np.where(tradable, cls_raw * fac_raw, np.nan)
    vol_m[r_idx, c_idx] = np.where(tradable, vol_raw / fac_raw, np.nan)

    # Also build exact flat-10% limit flags to compare flat-10% vs historical board-specific limit regime (1.196/0.804 for STAR & ChiNext>=2020-08-24)!
    raw_open = np.full((n_days, n_stocks), np.nan, dtype=np.float64)
    raw_close = np.full((n_days, n_stocks), np.nan, dtype=np.float64)
    raw_pre = np.full((n_days, n_stocks), np.nan, dtype=np.float64)
    adj_open = np.full((n_days, n_stocks), np.nan, dtype=np.float64)
    adj_close = np.full((n_days, n_stocks), np.nan, dtype=np.float64)
    normal_statuses = {"交易", "XD", "XR", "DR", "N"}
    is_norm = np.zeros((n_days, n_stocks), dtype=bool)

    raw_open[r_idx, c_idx] = df_eod["S_DQ_OPEN"].to_numpy(np.float64)
    raw_close[r_idx, c_idx] = cls_raw
    raw_pre[r_idx, c_idx] = df_eod["S_DQ_PRECLOSE"].to_numpy(np.float64)
    adj_open[r_idx, c_idx] = df_eod["S_DQ_ADJOPEN"].to_numpy(np.float64)
    adj_close[r_idx, c_idx] = df_eod["S_DQ_ADJCLOSE"].to_numpy(np.float64)
    is_norm[r_idx, c_idx] = df_eod["S_DQ_TRADESTATUS"].isin(normal_statuses).to_numpy(bool)
    del df_eod, eod_tbl

    print(f"[3/4] Computing G1~G5 subfactors ({time.time()-t0:.1f}s)...")
    idx_dt = pd.Index(sub_cal, name="TRADE_DT")
    cols_c = pd.Index(valid_codes, name="code")
    subs = compute_report_evolved_subfactors(
        pd.DataFrame(opn_m, index=idx_dt, columns=cols_c),
        pd.DataFrame(hgh_m, index=idx_dt, columns=cols_c),
        pd.DataFrame(low_m, index=idx_dt, columns=cols_c),
        pd.DataFrame(cls_m, index=idx_dt, columns=cols_c),
        pd.DataFrame(vol_m, index=idx_dt, columns=cols_c),
    )

    # Map month-end factor values onto `panel`
    f_names = {
        "G1": "CUT_PRICE_STATE_VOLAMP_20D",
        "G2": "VWAP_POSITION_20D",
        "G3": "VOLUME_WEIGHTED_PRICE_POSITION_10D_M20",
        "G4": "VOL_SPIKE_REVERSAL_5D_M20",
        "G5": "VOL_WEIGHTED_PRICE_SKEW_40D",
    }
    p_r = panel["factor_dt"].map(sub_cal_idx).to_numpy(np.int32)
    p_c = panel["code"].map(code_to_col).to_numpy(np.int32)
    for g_key, s_key in f_names.items():
        mat = subs[s_key].values
        panel[g_key] = mat[p_r, p_c]

    # Also compute flat-10% limit columns on panel for side-by-side comparison
    p_next_r = panel["hold_start_dt"].map(sub_cal_idx).to_numpy(np.int32)
    ratio_next_open_adj = adj_open[p_next_r, p_c] / adj_close[p_r, p_c]
    ratio_end_close_pre = raw_close[p_r, p_c] / raw_pre[p_r, p_c]
    panel["open_limit_up_flat10"] = ratio_next_open_adj > 1.098
    panel["close_limit_dn_flat10"] = (ratio_end_close_pre < 0.902) & is_norm[p_r, p_c]

    # Build EW5 and EW5+STR20 per factor_dt cross-section (inside in_univ)
    ew5_arr = np.full(len(panel), np.nan, dtype=np.float64)
    enh_arr = np.full(len(panel), np.nan, dtype=np.float64)
    for hold_ym, grp_idx in panel.groupby("hold_ym").groups.items():
        idx_arr = np.asarray(grp_idx)
        sub_df = panel.iloc[idx_arr]
        u = sub_df["in_univ"].to_numpy(bool)
        if u.sum() < 50:
            continue
        u_codes = sub_df["code"].values[u]
        mv_s = pd.Series(sub_df["dq_mv"].values[u], index=u_codes)
        slice_dict = {gk: pd.Series(sub_df[gk].values[u], index=u_codes) for gk in ["G1", "G2", "G3", "G4", "G5"]}
        ew5_s = synthesize_equal_weight_composite(slice_dict, mv_s)
        str_s = pd.Series(sub_df["str20_turn"].values[u], index=u_codes)
        enh_s = synthesize_str20_enhanced_composite(ew5_s, str_s, mv_s, 0.35, 0.65)
        ew5_full = np.full(len(sub_df), np.nan)
        enh_full = np.full(len(sub_df), np.nan)
        ew5_full[u] = ew5_s.values
        enh_full[u] = enh_s.values
        ew5_arr[idx_arr] = ew5_full
        enh_arr[idx_arr] = enh_full

    panel["EW5"] = ew5_arr
    panel["ENH"] = enh_arr

    # Load JSON reference metrics
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        ref = json.load(f)

    print(f"[4/4] Comparing backtest under historical board limit `hist` (1.196/0.804 STAR + ChiNext>=2020-08-24) vs `flat10` vs JSON reference ({time.time()-t0:.1f}s):")
    # Monkey-patch flat10 support check by swapping columns temporarily
    for target, json_info in [
        ("G1", ("single", "L0_CUT_PRICE_STATE_VOLAMP_20D_eom")),
        ("G2", ("single", "L3_VWAP_POSITION_20D_eom")),
        ("G3", ("single", "L5_VOLUME_WEIGHTED_PRICE_POSITION_10D_m20")),
        ("G4", ("single", "L3_VOL_SPIKE_REVERSAL_5D_m20")),
        ("G5", ("single", "L1_VOL_WEIGHTED_PRICE_SKEW_40D_eom")),
        ("EW5", ("scheme", "ReportEvolved_EW5")),
        ("ENH", ("scheme", "ReportEvolved_EW5_plus_STR20")),
    ]:
        res_hist = run_backtest(
            panel, factor_col=target, outlier_method="3mad_adj",
            ret_col="ret_next_oc", ic_ret_col="ret_next_oc",
            limit_mode="hist", drop_open_susp=True, ls_direction="G10-G1",
        )["metrics"]
        res_hist_nosusp = run_backtest(
            panel, factor_col=target, outlier_method="3mad_adj",
            ret_col="ret_next_oc", ic_ret_col="ret_next_oc",
            limit_mode="hist", drop_open_susp=False, ls_direction="G10-G1",
        )["metrics"]
        res_always = run_backtest(
            panel, factor_col=target, outlier_method="3mad_adj",
            ret_col="ret_next_oc", ic_ret_col="ret_next_oc",
            limit_mode="always", drop_open_susp=True, ls_direction="G10-G1",
        )["metrics"]

        # Test flat 10%
        p_tmp = panel.copy()
        p_tmp["open_limit_up_hist"] = p_tmp["open_limit_up_flat10"]
        p_tmp["close_limit_dn_hist"] = p_tmp["close_limit_dn_flat10"]
        res_f10 = run_backtest(
            p_tmp, factor_col=target, outlier_method="3mad_adj",
            ret_col="ret_next_oc", ic_ret_col="ret_next_oc",
            limit_mode="hist", drop_open_susp=True, ls_direction="G10-G1",
        )["metrics"]

        # Lookup ref
        ref_m = None
        if json_info[0] == "scheme":
            for k_s, v_s in ref.get("scheme_comparison", {}).items():
                if json_info[1] in k_s or k_s in json_info[1]:
                    ref_m = v_s.get("full_2014_2026")
        else:
            for k_s, v_s in ref.items():
                if isinstance(v_s, dict) and json_info[1] in v_s:
                    ref_m = v_s[json_info[1]].get("full_2014_2026", v_s[json_info[1]])
                    break

        print(f"\n=== {target} ===")
        if ref_m:
            print(f"  JSON Ref (PPT) : Ann={ref_m['ann_ret']*100:6.2f}% | Vol={ref_m['ann_vol']*100:5.2f}% | IR={ref_m['ir']:5.2f} | WR={ref_m['win_rate']*100:5.2f}% | MDD={ref_m['max_dd']*100:5.2f}% | IC={ref_m['ic_mean']:.4f} | RankIC={ref_m['rank_ic_mean']:.4f} | RankICIR={ref_m['rank_icir']:.2f}")
        print(f"  HistLimit(20%+Susp): Ann={res_hist['ann_ret']*100:6.2f}% | Vol={res_hist['ann_vol']*100:5.2f}% | IR={res_hist['ir']:5.2f} | WR={res_hist['win_rate']*100:5.2f}% | MDD={res_hist['max_dd']*100:5.2f}% | IC={res_hist['ic_mean']:.4f} | RankIC={res_hist['rank_ic_mean']:.4f} | RankICIR={res_hist['rank_icir']:.2f}")
        print(f"  HistLimit(NoSusp)  : Ann={res_hist_nosusp['ann_ret']*100:6.2f}% | Vol={res_hist_nosusp['ann_vol']*100:5.2f}% | IR={res_hist_nosusp['ir']:5.2f} | WR={res_hist_nosusp['win_rate']*100:5.2f}% | MDD={res_hist_nosusp['max_dd']*100:5.2f}% | IC={res_hist_nosusp['ic_mean']:.4f} | RankIC={res_hist_nosusp['rank_ic_mean']:.4f} | RankICIR={res_hist_nosusp['rank_icir']:.2f}")
        print(f"  Always 20%(300/68): Ann={res_always['ann_ret']*100:6.2f}% | Vol={res_always['ann_vol']*100:5.2f}% | IR={res_always['ir']:5.2f} | WR={res_always['win_rate']*100:5.2f}% | MDD={res_always['max_dd']*100:5.2f}% | IC={res_always['ic_mean']:.4f} | RankIC={res_always['rank_ic_mean']:.4f} | RankICIR={res_always['rank_icir']:.2f}")
        print(f"  Flat 10%(1.098)   : Ann={res_f10['ann_ret']*100:6.2f}% | Vol={res_f10['ann_vol']*100:5.2f}% | IR={res_f10['ir']:5.2f} | WR={res_f10['win_rate']*100:5.2f}% | MDD={res_f10['max_dd']*100:5.2f}% | IC={res_f10['ic_mean']:.4f} | RankIC={res_f10['rank_ic_mean']:.4f} | RankICIR={res_f10['rank_icir']:.2f}")


if __name__ == "__main__":
    main()
