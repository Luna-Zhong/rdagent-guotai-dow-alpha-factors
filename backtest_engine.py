import os
import numpy as np
import pandas as pd

from config import DATA_DIR

PPT_TARGETS = {
    "Ret20": {
        "ann_ret": 0.2161,
        "ann_vol": 0.2296,
        "ir": 0.94,
        "win_rate": 0.6405,
        "max_dd": 0.3773,
        "ic_mean": -0.048,
        "icir": -1.16,
        "rank_ic_mean": -0.065,
        "rank_icir": -1.54,
    },
    "Vol20": {
        "ann_ret": 0.1286,
        "ann_vol": 0.2445,
        "ir": 0.53,
        "win_rate": 0.6144,
        "max_dd": 0.3487,
        "ic_mean": -0.038,
        "icir": -0.86,
        "rank_ic_mean": -0.090,
        "rank_icir": -1.84,
    },
    "STR": {
        "ann_ret": 0.3451,
        "ann_vol": 0.1847,
        "ir": 1.87,
        "win_rate": 0.7320,
        "max_dd": 0.2122,
        "ic_mean": -0.063,
        "icir": -1.71,
        "rank_ic_mean": -0.109,
        "rank_icir": -2.83,
    },
}


def winsorize_series(s: np.ndarray, method: str) -> np.ndarray:
    if method == "none":
        return s
    med = np.nanmedian(s)
    if method == "3mad_adj":
        mad = np.nanmedian(np.abs(s - med))
        bound = 3.0 * 1.4826 * mad
        return np.clip(s, med - bound, med + bound)
    elif method == "5mad":
        mad = np.nanmedian(np.abs(s - med))
        bound = 5.0 * mad
        return np.clip(s, med - bound, med + bound)
    elif method == "3mad_raw":
        mad = np.nanmedian(np.abs(s - med))
        bound = 3.0 * mad
        return np.clip(s, med - bound, med + bound)
    elif method == "winsor_1_99":
        lo, hi = np.nanpercentile(s, [1.0, 99.0])
        return np.clip(s, lo, hi)
    else:
        raise ValueError(f"Unknown winsorize method: {method}")


def neutralize_mcap(y: np.ndarray, mv: np.ndarray, outlier_method: str = "3mad_adj", winsor_x: bool = False) -> np.ndarray:
    out = np.full_like(y, np.nan, dtype=np.float64)
    valid = (~np.isnan(y)) & (~np.isnan(mv)) & (mv > 0)
    if valid.sum() < 20:
        return out
    yv = winsorize_series(y[valid], outlier_method)
    xv = np.log(mv[valid])
    if winsor_x:
        xv = winsorize_series(xv, outlier_method)
    # OLS with intercept: yv = alpha + beta * xv + eps
    xm = xv.mean()
    ym = yv.mean()
    dx = xv - xm
    dy = yv - ym
    denom = np.dot(dx, dx)
    beta = np.dot(dx, dy) / denom if denom > 0 else 0.0
    alpha = ym - beta * xm
    out[valid] = yv - (alpha + beta * xv)
    return out


def calc_nav_metrics(ret_series: pd.Series) -> dict:
    n = len(ret_series)
    nav = (1.0 + ret_series).cumprod()
    nav_with_init = pd.concat([pd.Series([1.0]), nav], ignore_index=True)
    final_x = float(nav.iloc[-1])
    ann_ret = final_x ** (12.0 / n) - 1.0
    ann_vol = float(ret_series.std(ddof=1) * np.sqrt(12.0))
    ir = ann_ret / ann_vol if ann_vol > 0 else np.nan
    win_rate = float((ret_series > 0).sum() / n)
    roll_max = nav_with_init.cummax()
    dd = nav_with_init / roll_max - 1.0
    max_dd = float(-dd.min())
    return {
        "final_nav": final_x,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "ir": ir,
        "win_rate": win_rate,
        "win_months": int((ret_series > 0).sum()),
        "total_months": n,
        "max_dd": max_dd,
    }


def run_backtest(
    panel: pd.DataFrame,
    factor_col: str,
    outlier_method: str = "3mad_adj",
    winsor_x: bool = False,
    mv_col: str = "dq_mv",
    ret_col: str = "ret_next_oc",
    ic_ret_col: str = "ret_next_oc",
    limit_mode: str = "hist",         # 'hist' (Historical board regime: STAR 20%, ChiNext 20% >= 2020-08-24), 'always', 'none'
    drop_open_susp: bool = False,
    ls_direction: str = "G1-G10",
    start_hold_ym: int = 201401,
    end_hold_ym: int = 202609,
):
    df = panel[(panel["hold_ym"] >= start_hold_ym) & (panel["hold_ym"] <= end_hold_ym)].copy()
    hold_yms = sorted(df["hold_ym"].unique().tolist())

    group_rets = []
    ic_list = []
    rank_ic_list = []
    hold_end_dts = []
    factor_records = []

    prev_groups = {g: set() for g in range(10)}

    for hold_ym in hold_yms:
        sub = df[df["hold_ym"] == hold_ym].reset_index(drop=True)
        hold_end_dt = int(sub["hold_end_dt"].iloc[0])
        hold_end_dts.append(hold_end_dt)

        # Universe filter at factor_dt
        u_mask = sub["in_univ"].to_numpy(dtype=bool)
        y_raw = np.where(u_mask, sub[factor_col].to_numpy(dtype=np.float64), np.nan)
        mv_vals = sub[mv_col].to_numpy(dtype=np.float64)

        f_neu = neutralize_mcap(y_raw, mv_vals, outlier_method=outlier_method, winsor_x=winsor_x)
        sub["factor_neu"] = f_neu

        # IC & RankIC between current month factor and next month stock return
        r_ic = sub[ic_ret_col].to_numpy(dtype=np.float64)
        valid_ic = (~np.isnan(f_neu)) & (~np.isnan(r_ic))
        if valid_ic.sum() > 20:
            s_f = pd.Series(f_neu[valid_ic])
            s_r = pd.Series(r_ic[valid_ic])
            ic_val = float(s_f.corr(s_r, method="pearson"))
            ric_val = float(s_f.corr(s_r, method="spearman"))
        else:
            ic_val, ric_val = np.nan, np.nan
        ic_list.append(ic_val)
        rank_ic_list.append(ric_val)

        # Save neutralized factor for correlation analysis if needed
        valid_f_idx = np.where(~np.isnan(f_neu))[0]
        factor_records.append(
            pd.DataFrame({
                "hold_ym": hold_ym,
                "factor_dt": int(sub["factor_dt"].iloc[0]),
                "code": sub["code"].values[valid_f_idx],
                "factor": f_neu[valid_f_idx],
            })
        )

        # Sort into 10 equal groups ascending (Group 0 = smallest, Group 9 = largest)
        order = valid_f_idx[np.argsort(f_neu[valid_f_idx], kind="mergesort")]
        splits = np.array_split(order, 10)

        code_to_row = {c: idx for idx, c in enumerate(sub["code"].values)}

        if limit_mode == "always":
            lim_up = sub["open_limit_up_always"].to_numpy(dtype=bool)
            lim_dn = sub["close_limit_dn_always"].to_numpy(dtype=bool)
        elif limit_mode == "hist":
            lim_up = sub["open_limit_up_hist"].to_numpy(dtype=bool)
            lim_dn = sub["close_limit_dn_hist"].to_numpy(dtype=bool)
        else:
            lim_up = np.zeros(len(sub), dtype=bool)
            lim_dn = np.zeros(len(sub), dtype=bool)

        if drop_open_susp:
            lim_up = lim_up | sub["next_first_susp"].to_numpy(dtype=bool)

        # Which stocks held LAST month hit month-end close limit-down at the end of last month (which IS factor_dt of this row!)
        curr_groups = {}
        r_hold = sub[ret_col].to_numpy(dtype=np.float64)
        month_g_ret = {}

        for g in range(10):
            # New buys in group g, excluding open limit-up
            new_rows = [idx for idx in splits[g] if not lim_up[idx]]
            new_codes = set(sub["code"].values[new_rows])

            # Carry-over from prev_groups[g] if they hit close limit-down on factor_dt
            retained_codes = set()
            if limit_mode != "none":
                for c in prev_groups[g]:
                    r_i = code_to_row.get(c, None)
                    if r_i is not None and lim_dn[r_i]:
                        retained_codes.add(c)

            all_codes = new_codes | retained_codes
            curr_groups[g] = all_codes

            row_indices = [code_to_row[c] for c in all_codes if c in code_to_row]
            rets_g = r_hold[row_indices]
            rets_g = rets_g[~np.isnan(rets_g)]
            month_g_ret[f"G{g+1}"] = float(np.mean(rets_g)) if len(rets_g) > 0 else 0.0

        prev_groups = curr_groups
        group_rets.append(month_g_ret)

    df_grets = pd.DataFrame(group_rets, index=hold_yms)
    df_grets["hold_end_dt"] = hold_end_dts

    if ls_direction == "G1-G10":
        ls_ret = df_grets["G1"] - df_grets["G10"]
        long_ret = df_grets["G1"]
        short_ret = df_grets["G10"]
    else:
        ls_ret = df_grets["G10"] - df_grets["G1"]
        long_ret = df_grets["G10"]
        short_ret = df_grets["G1"]

    df_grets["LS"] = ls_ret
    bench_mean = df_grets[[f"G{i}" for i in range(1, 11)]].mean(axis=1)
    df_grets["long_excess"] = long_ret - bench_mean
    df_grets["short_excess"] = bench_mean - short_ret

    nav_stats = calc_nav_metrics(df_grets["LS"])
    s_ic = pd.Series(ic_list, index=hold_yms)
    s_ric = pd.Series(rank_ic_list, index=hold_yms)

    ic_mean = float(s_ic.mean())
    icir = float(ic_mean / s_ic.std(ddof=1) * np.sqrt(12.0))
    ric_mean = float(s_ric.mean())
    ricir = float(ric_mean / s_ric.std(ddof=1) * np.sqrt(12.0))

    metrics = {
        **nav_stats,
        "ic_mean": ic_mean,
        "ic_std": float(s_ic.std(ddof=1)),
        "icir": icir,
        "rank_ic_mean": ric_mean,
        "rank_ic_std": float(s_ric.std(ddof=1)),
        "rank_icir": ricir,
    }

    return {
        "metrics": metrics,
        "group_rets": df_grets,
        "ic_series": s_ic,
        "rank_ic_series": s_ric,
        "factors": pd.concat(factor_records, ignore_index=True),
    }
