import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def calculate_TREND_VOL_NET_SUPPORT_RATIO_20D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    open_ = df['$open'].unstack('instrument')
    high = df['$high'].unstack('instrument')
    low = df['$low'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8
    window = 20

    # Four-price centroid
    A = (open_ + high + low + close) / 4.0

    # Rolling 80th percentile of volume
    Q80 = volume.rolling(window, min_periods=window).quantile(0.80)

    # Convert to numpy for sliding window operations
    A_vals = A.values
    vol_vals = volume.values
    close_vals = close.values
    Q80_vals = Q80.values

    n_rows, n_cols = A_vals.shape
    factor_vals = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    if n_rows >= window:
        # Sliding windows: shape (T-w+1, n_cols, w)
        A_win = sliding_window_view(A_vals, window, axis=0)
        vol_win = sliding_window_view(vol_vals, window, axis=0)

        # Q80 at the end of each window: rows window-1 .. n_rows-1
        q80_end = Q80_vals[window - 1:, :]  # (T-w+1, n_cols)
        close_end = close_vals[window - 1:, :]  # current close_t

        # Expand for broadcasting: (T-w+1, n_cols, 1)
        q80_b = q80_end[:, :, None]

        # Big volume indicator: volume_s >= Q80_t
        big_mask = (vol_win >= q80_b)

        # Valid mask: no NaN in A_win, vol_win, q80_end, close_end
        valid = ~np.isnan(A_win) & ~np.isnan(vol_win) & ~np.isnan(q80_b) & ~np.isnan(close_end[:, :, None])
        big_mask = big_mask & valid

        # Fill NaNs with 0 for summation
        A_win_filled = np.where(np.isnan(A_win), 0.0, A_win)
        vol_win_filled = np.where(np.isnan(vol_win), 0.0, vol_win)

        # P_anchor_t = sum(vol_s * A_s * IsBig_s) / (sum(vol_s * IsBig_s) + eps)
        big_vol = vol_win_filled * big_mask
        big_vol_sum = np.sum(big_vol, axis=2)  # (T-w+1, n_cols)
        big_vol_A_sum = np.sum(big_vol * A_win_filled, axis=2)
        P_anchor = big_vol_A_sum / (big_vol_sum + eps)
        # Where no big volume days, set P_anchor to NaN
        P_anchor = np.where(big_vol_sum > 0, P_anchor, np.nan)

        # Ref_t = 0.5 * P_anchor_t + 0.5 * close_t
        Ref = 0.5 * P_anchor + 0.5 * close_end  # (T-w+1, n_cols)

        # SignedDist_s = tanh(10 * (Ref_t - A_s) / (Ref_t + eps))
        # Broadcast Ref to (T-w+1, n_cols, 1)
        Ref_b = Ref[:, :, None]
        signed_dist = np.tanh(10.0 * (Ref_b - A_win_filled) / (Ref_b + eps))

        # Numerator: sum(vol_s * IsBig_s * SignedDist_s)
        num = np.sum(big_vol * signed_dist, axis=2)

        # Denominator: sum(vol_s) over window
        denom = np.sum(vol_win_filled, axis=2)

        factor_window = num / (denom + eps)
        # Where denom is 0 or Ref is NaN, set NaN
        factor_window = np.where((denom > 0) & ~np.isnan(Ref), factor_window, np.nan)

        factor_vals[window - 1:, :] = factor_window

    factor_df = pd.DataFrame(factor_vals, index=A.index, columns=A.columns)
    factor_df = factor_df.replace([np.inf, -np.inf], np.nan)

    result = factor_df.stack().to_frame(name='TREND_VOL_NET_SUPPORT_RATIO_20D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_TREND_VOL_NET_SUPPORT_RATIO_20D()
