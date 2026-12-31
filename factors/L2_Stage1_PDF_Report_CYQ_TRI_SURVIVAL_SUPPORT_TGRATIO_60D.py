import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def calculate_CYQ_TRI_SURVIVAL_SUPPORT_TGRATIO_60D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    open_ = df['$open'].unstack('instrument').astype('float64')
    high = df['$high'].unstack('instrument').astype('float64')
    low = df['$low'].unstack('instrument').astype('float64')
    close = df['$close'].unstack('instrument').astype('float64')
    volume = df['$volume'].unstack('instrument').astype('float64')

    eps = 1e-12
    W = 60
    K5 = 5

    # 1. Four-price centroid and synthetic turnover
    A = (open_ + high + low + close) / 4.0
    vol_ma = volume.rolling(window=W, min_periods=W).mean()
    RV = volume / (vol_ma + eps)
    RV = RV.replace([np.inf, -np.inf], np.nan)
    tau = (0.04 * RV) / (1.0 + 0.04 * RV)
    tau = tau.replace([np.inf, -np.inf], np.nan)

    # 2. Cumulative log survival
    log_surv = np.log(1.0 - tau)
    log_surv = log_surv.replace([np.inf, -np.inf], np.nan)
    # CumSum with NaN treated as 0 contribution (skipna=True default)
    Lambda = log_surv.cumsum(skipna=True)

    # 3. Survival weights over past W days
    # raw_w_{t,k} = tau_{t-k} * exp(Lambda_t - Lambda_{t-k}), k=0..W-1
    # Use sliding windows over tau and Lambda
    tau_vals = tau.values
    lam_vals = Lambda.values
    n_rows, n_cols = tau_vals.shape

    raw_w = np.full((n_rows, n_cols, W), np.nan, dtype=np.float64)
    if n_rows >= W:
        tau_win = sliding_window_view(tau_vals, W, axis=0)   # (T-W+1, n_cols, W), order oldest->newest
        lam_win = sliding_window_view(lam_vals, W, axis=0)
        lam_t = lam_win[:, :, -1:]  # Lambda_t
        # exp(Lambda_t - Lambda_{t-k}) where t-k corresponds to each window element
        diff = lam_t - lam_win
        diff = np.clip(diff, -50.0, 50.0)  # guard overflow
        raw_w[W - 1:, :, :] = tau_win * np.exp(diff)

    # Normalize weights
    raw_w = np.where(np.isfinite(raw_w), raw_w, np.nan)
    w_sum = np.nansum(raw_w, axis=2, keepdims=True)
    w = raw_w / (w_sum + eps)
    w = np.where(np.isfinite(w), w, np.nan)

    # 4. Triangular CDF F_s(x) evaluated for each lag s in window at current close_t
    # We need F_{t-k}(close_t), F_{t-k}(1.08*close_t), F_{t-k}(0.92*close_t)
    # Build windows of L, H, A aligned with the W-day window
    L_vals = low.values
    H_vals = high.values
    A_vals = A.values
    close_vals = close.values

    def tri_cdf(x, L, H, A):
        # Vectorized triangular CDF on [L,H] with apex A
        width = H - L
        flat = width <= 1e-8
        denom1 = (H - L) * (A - L) + eps
        denom2 = (H - L) * (H - A) + eps
        out = np.zeros_like(x, dtype=np.float64)
        # x <= L -> 0
        # x >= H -> 1
        # L < x <= A -> (x-L)^2 / ((H-L)(A-L))
        # A < x < H -> 1 - (H-x)^2 / ((H-L)(H-A))
        with np.errstate(divide='ignore', invalid='ignore'):
            left = (x - L) ** 2 / denom1
            right = 1.0 - (H - x) ** 2 / denom2
        out = np.where(x <= L, 0.0, out)
        out = np.where(x >= H, 1.0, out)
        out = np.where((x > L) & (x <= A), left, out)
        out = np.where((x > A) & (x < H), right, out)
        # flat case: indicator(x > L) + 0.5*I(x==L)
        flat_val = (x > L).astype(np.float64) + 0.5 * (x == L).astype(np.float64)
        out = np.where(flat, flat_val, out)
        out = np.where(np.isfinite(out), out, np.nan)
        return out

    winner = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    asr = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    tgr5 = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    if n_rows >= W:
        L_win = sliding_window_view(L_vals, W, axis=0)
        H_win = sliding_window_view(H_vals, W, axis=0)
        A_win = sliding_window_view(A_vals, W, axis=0)
        close_end = close_vals[W - 1:, :]  # (T-W+1, n_cols)
        c_b = close_end[:, :, None]

        F_close = tri_cdf(c_b, L_win, H_win, A_win)
        F_up = tri_cdf(1.08 * c_b, L_win, H_win, A_win)
        F_dn = tri_cdf(0.92 * c_b, L_win, H_win, A_win)

        w_end = w[W - 1:, :, :]

        winner[W - 1:, :] = np.nansum(w_end * F_close, axis=2)
        asr[W - 1:, :] = np.nansum(w_end * (F_up - F_dn), axis=2)

        # TGRatio5: sum over k=0..4 (most recent 5 days) of w * F_close / (Winner + 0.05)
        # In window order oldest->newest, k=0 is last element, k=4 is index W-5
        w_recent = w_end[:, :, W - K5:]
        F_recent = F_close[:, :, W - K5:]
        recent_sum = np.nansum(w_recent * F_recent, axis=2)
        tgr5[W - 1:, :] = recent_sum / (winner[W - 1:, :] + 0.05)

    # 6. 60-day channel position
    H60 = high.rolling(window=W, min_periods=W).max()
    L60 = low.rolling(window=W, min_periods=W).min()
    width60 = H60 - L60
    Pos60 = (close - L60) / (width60 + eps)
    Pos60 = Pos60.where(width60 >= 1e-8, np.nan)
    Pos60 = Pos60.replace([np.inf, -np.inf], np.nan)

    # 7. Final factor
    factor_vals = asr * (1.0 - 2.0 * Pos60.values) - tgr5
    factor_vals = np.where(np.isfinite(factor_vals), factor_vals, np.nan)

    factor_df = pd.DataFrame(factor_vals, index=close.index, columns=close.columns)
    factor_df = factor_df.replace([np.inf, -np.inf], np.nan)

    result = factor_df.stack().to_frame(name='CYQ_TRI_SURVIVAL_SUPPORT_TGRATIO_60D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_CYQ_TRI_SURVIVAL_SUPPORT_TGRATIO_60D()
