import pandas as pd
import numpy as np


def calculate_CUT_PRICE_STATE_VOLAMP_20D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    open_ = df['$open'].unstack('instrument')
    high = df['$high'].unstack('instrument')
    low = df['$low'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8
    window = 20

    # Typical price centroid
    P = (open_ + high + low + close) / 4.0

    # 20-day relative volume ratio
    vol_mean = volume.rolling(window, min_periods=window).mean()
    rv = volume / (vol_mean + eps)

    # Intraday amplitude normalized by previous close
    prev_close = close.shift(1)
    amp = (high - low) / (prev_close + eps)

    # Log-compressed volume-amplitude shock energy
    va = np.log1p(rv * amp)

    # Rolling quantiles of P
    Q25 = P.rolling(window, min_periods=window).quantile(0.25)
    Q75 = P.rolling(window, min_periods=window).quantile(0.75)

    # Indicator matrices (aligned to each day t using rolling quantile at t)
    # For each day t, compare P_s over window [t-19, t] to Q25_t / Q75_t.
    # Vectorized via rolling sum of (va * indicator) and indicator counts.
    # We need, for each t: sum_{s in W_t} va_s * I(P_s <= Q25_t).
    # Since Q25_t varies with t, we cannot use a single rolling sum directly.
    # Approach: use rolling window of P and va, then compare each window element.
    # Efficient vectorized approach: build rolling windows via numpy stride tricks.

    P_vals = P.values
    va_vals = va.values
    Q25_vals = Q25.values
    Q75_vals = Q75.values

    n_rows, n_cols = P_vals.shape
    low_mean = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    high_mean = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    if n_rows >= window:
        # Build sliding window views: shape (n_rows - window + 1, window, n_cols)
        from numpy.lib.stride_tricks import sliding_window_view
        P_win = sliding_window_view(P_vals, window, axis=0)   # (T-w+1, n_cols, w)
        va_win = sliding_window_view(va_vals, window, axis=0) # (T-w+1, n_cols, w)

        # Q25_t and Q75_t at the end of each window: rows window-1 .. n_rows-1
        q25_end = Q25_vals[window - 1:, :]  # (T-w+1, n_cols)
        q75_end = Q75_vals[window - 1:, :]

        # Expand for broadcasting: (T-w+1, n_cols, 1)
        q25_b = q25_end[:, :, None]
        q75_b = q75_end[:, :, None]

        low_mask = (P_win <= q25_b)
        high_mask = (P_win >= q75_b)

        # Handle NaN in P_win or va_win
        valid = ~np.isnan(P_win) & ~np.isnan(va_win)
        low_mask = low_mask & valid
        high_mask = high_mask & valid

        va_win_filled = np.where(np.isnan(va_win), 0.0, va_win)

        low_sum = np.sum(va_win_filled * low_mask, axis=2)
        low_cnt = np.sum(low_mask, axis=2).astype(np.float64)
        high_sum = np.sum(va_win_filled * high_mask, axis=2)
        high_cnt = np.sum(high_mask, axis=2).astype(np.float64)

        low_mean[window - 1:, :] = low_sum / (low_cnt + eps)
        high_mean[window - 1:, :] = high_sum / (high_cnt + eps)

        # Where count is zero, set to NaN
        low_mean[window - 1:, :] = np.where(low_cnt > 0, low_mean[window - 1:, :], np.nan)
        high_mean[window - 1:, :] = np.where(high_cnt > 0, high_mean[window - 1:, :], np.nan)

    factor_vals = low_mean - high_mean

    factor_df = pd.DataFrame(factor_vals, index=P.index, columns=P.columns)
    factor_df = factor_df.replace([np.inf, -np.inf], np.nan)

    result = factor_df.stack().to_frame(name='CUT_PRICE_STATE_VOLAMP_20D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result


if __name__ == '__main__':
    calculate_CUT_PRICE_STATE_VOLAMP_20D()
