import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def calculate_SURGE_VOL_POS_CUT_20_60(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    close = df['$close'].unstack('instrument').astype('float64')
    high = df['$high'].unstack('instrument').astype('float64')
    low = df['$low'].unstack('instrument').astype('float64')
    volume = df['$volume'].unstack('instrument').astype('float64')

    eps = 1e-12
    shock_window = 20
    channel_window = 60

    # Log volume
    lv = np.log(volume + 1.0)

    # Ex-ante 20-day median log volume excluding day t: median over [t-20, t-1]
    lv_med_prev = lv.shift(1).rolling(window=shock_window, min_periods=shock_window).median()

    # Ex-ante log volume surge
    shock = lv - lv_med_prev

    # 60-day price channel
    H60 = high.rolling(window=channel_window, min_periods=channel_window).max()
    L60 = low.rolling(window=channel_window, min_periods=channel_window).min()

    # Position in channel with explicit guard for flat channel
    width = H60 - L60
    Pos60 = (close - L60) / (width + eps)
    Pos60 = Pos60.where(width >= 1e-8, np.nan)
    Pos60 = Pos60.replace([np.inf, -np.inf], np.nan)

    # Direction: +1 at low (support), -1 at high (resistance)
    Dir60 = 1.0 - 2.0 * Pos60

    # Rolling 75th percentile of shock over 20-day window ending at t
    Q75_shock = shock.rolling(window=shock_window, min_periods=shock_window).quantile(0.75)

    # Build sliding windows for shock and Dir60
    shock_vals = shock.values
    dir_vals = Dir60.values
    q75_vals = Q75_shock.values

    n_rows, n_cols = shock_vals.shape
    surge_pos = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    norm_pos = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    if n_rows >= shock_window:
        shock_win = sliding_window_view(shock_vals, shock_window, axis=0)  # (T-w+1, n_cols, w)
        dir_win = sliding_window_view(dir_vals, shock_window, axis=0)

        q75_end = q75_vals[shock_window - 1:, :]  # (T-w+1, n_cols)
        q75_b = q75_end[:, :, None]

        valid = ~np.isnan(shock_win) & ~np.isnan(dir_win) & ~np.isnan(q75_b)

        surge_mask = (shock_win >= q75_b) & valid
        norm_mask = (shock_win < q75_b) & valid

        shock_filled = np.where(np.isnan(shock_win), 0.0, shock_win)
        dir_filled = np.where(np.isnan(dir_win), 0.0, dir_win)

        surge_weight = 1.0 + np.maximum(shock_filled, 0.0)

        surge_num = np.sum(dir_filled * surge_weight * surge_mask, axis=2)
        surge_den = np.sum(surge_mask, axis=2).astype(np.float64)

        norm_num = np.sum(dir_filled * norm_mask, axis=2)
        norm_den = np.sum(norm_mask, axis=2).astype(np.float64)

        surge_pos[shock_window - 1:, :] = np.where(surge_den > 0, surge_num / (surge_den + eps), np.nan)
        norm_pos[shock_window - 1:, :] = np.where(norm_den > 0, norm_num / (norm_den + eps), np.nan)

    factor_vals = surge_pos - norm_pos

    factor_df = pd.DataFrame(factor_vals, index=close.index, columns=close.columns)
    factor_df = factor_df.replace([np.inf, -np.inf], np.nan)

    result = factor_df.stack().to_frame(name='SURGE_VOL_POS_CUT_20_60')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_SURGE_VOL_POS_CUT_20_60()
