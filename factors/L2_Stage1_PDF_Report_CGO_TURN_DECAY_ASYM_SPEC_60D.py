import pandas as pd
import numpy as np

def calculate_CGO_TURN_DECAY_ASYM_SPEC_60D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    open_ = df['$open'].unstack('instrument')
    high = df['$high'].unstack('instrument')
    low = df['$low'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8

    # Clean inf
    open_ = open_.replace([np.inf, -np.inf], np.nan)
    high = high.replace([np.inf, -np.inf], np.nan)
    low = low.replace([np.inf, -np.inf], np.nan)
    close = close.replace([np.inf, -np.inf], np.nan)
    volume = volume.replace([np.inf, -np.inf], np.nan)

    # 1. Four-price centroid A_t
    A = (open_ + high + low + close) / 4.0
    A = A.replace([np.inf, -np.inf], np.nan)

    # 2. Relative volume ratio RV_t
    vol_mean60 = volume.rolling(60, min_periods=60).mean()
    RV = volume / (vol_mean60 + eps)
    RV = RV.replace([np.inf, -np.inf], np.nan)

    # 3. Synthetic turnover decay rate tau_t
    tau = (0.04 * RV) / (1.0 + 0.04 * RV)
    tau = tau.replace([np.inf, -np.inf], np.nan)
    tau = tau.clip(lower=0.0, upper=0.999999)

    # 4. Per-instrument recursive reference cost price RP_t
    #    RP_t = (1 - tau_t) * RP_{t-1} + tau_t * A_t, initialized at first valid A
    #    Vectorized via cumulative products, resetting at each instrument's first valid A.
    #    For each instrument i, let t0_i be the first row where A is valid.
    #    Define P_t = prod_{j=t0_i+1}^{t} (1 - tau_j) for t > t0_i, and P_{t0_i} = 1.
    #    Then RP_t = P_t * (A_{t0_i} + sum_{k=t0_i+1}^{t} tau_k * A_k / P_k).
    #    We implement this per-instrument using a mask of valid A and segmented cumprod/cumsum.

    A_valid = A.notna()
    # tau_filled: use 0 where tau is NaN (warmup) so that (1-tau)=1 and no decay occurs before tau is valid
    tau_filled = tau.fillna(0.0)
    one_minus_tau = (1.0 - tau_filled).clip(lower=eps, upper=1.0)

    # Build per-instrument segmented cumulative product P.
    # Strategy: compute a global cumprod of one_minus_tau, but reset at each instrument's first valid A.
    # We do this by computing, for each column, the cumprod and then dividing by the cumprod value
    # at the row just before the first valid A (which is 1 by construction if we start at t0_i).
    # Simpler and exact: use a mask-based approach with groupby on the first valid index.
    # Since we need full vectorization, we compute:
    #   - first_valid_row per column (index of first True in A_valid)
    #   - For rows >= first_valid_row, P_t = cumprod of one_minus_tau from first_valid_row+1 onward
    #   - For rows < first_valid_row, P_t = NaN
    # We can achieve this by setting one_minus_tau to 1.0 before first_valid_row (so cumprod is 1 there),
    # and then P_t = cumprod(one_minus_tau) / cumprod_at_first_valid_row.
    # But cumprod_at_first_valid_row is 1 (since all prior entries are 1), so P_t = cumprod(one_minus_tau)
    # for t >= first_valid_row, and we mask t < first_valid_row to NaN.
    # Wait: at t = first_valid_row, we want P = 1. cumprod(one_minus_tau) at t0_i includes one_minus_tau at t0_i.
    # To get P_{t0_i} = 1, we need to exclude the t0_i factor. So we shift one_minus_tau by 1 within the valid segment.
    # Approach: set one_minus_tau_eff = one_minus_tau where A_valid, else 1.0; then shift by 1 and fill first valid with 1.
    # Actually, the recurrence RP_t = (1-tau_t)*RP_{t-1} + tau_t*A_t for t > t0_i, with RP_{t0_i} = A_{t0_i}.
    # So the factor (1-tau_t) applies at t > t0_i, not at t0_i. Thus P_t = prod_{j=t0_i+1}^{t} (1-tau_j).
    # We can compute this as: cumprod of one_minus_tau_shifted where one_minus_tau_shifted_t = one_minus_tau_{t-1}
    # for t > t0_i, and 1 at t0_i. But per-instrument t0_i differs.
    # Vectorized solution: compute global cumprod of one_minus_tau, then for each column divide by the cumprod
    # value at t0_i (inclusive) to get P_t = 1 at t0_i. Specifically:
    #   C_t = prod_{j=0}^{t} one_minus_tau_j  (global cumprod)
    #   P_t = C_t / C_{t0_i}  for t >= t0_i, where C_{t0_i} includes one_minus_tau at t0_i.
    #   Then P_{t0_i} = 1, and P_t = prod_{j=t0_i+1}^{t} one_minus_tau_j. Correct!
    #   For t < t0_i, P_t = NaN (masked).
    # We need C_{t0_i} per column: the cumprod value at the first valid A row.
    # Compute C = one_minus_tau.cumprod() (with one_minus_tau = 1 where tau is NaN, so warmup doesn't decay).
    # Then for each column, find first valid A row index, extract C at that row, and divide.

    # Ensure one_minus_tau is 1 where tau is NaN (already done via tau_filled=0 -> one_minus_tau=1)
    C = one_minus_tau.cumprod()
    C = C.replace([np.inf, -np.inf], np.nan)
    C = C.clip(lower=eps)

    # Find first valid A row per column
    # Use idxmax on A_valid (returns first True index); if no True, returns first index (0) but we mask later
    first_valid_idx = A_valid.idxmax(axis=0)
    # Extract C at first_valid_idx for each column
    # Build a DataFrame of C values at first_valid_idx
    C_at_first = pd.DataFrame(index=[0], columns=A.columns, dtype=np.float64)
    for col in A.columns:
        idx = first_valid_idx[col]
        if A_valid[col].any():
            C_at_first.loc[0, col] = C.loc[idx, col]
        else:
            C_at_first.loc[0, col] = np.nan
    C_at_first = C_at_first.iloc[0]  # Series indexed by instrument

    # P_t = C_t / C_{t0_i} for t >= t0_i, else NaN
    P = C.div(C_at_first, axis=1)
    P = P.replace([np.inf, -np.inf], np.nan)
    P = P.clip(lower=eps)

    # Mask P to NaN before first valid A
    # Build a mask: for each column, True for rows >= first_valid_idx
    # Vectorized: compare row index (as integer position) with first_valid position
    row_pos = pd.Series(np.arange(len(A.index)), index=A.index)
    first_valid_pos = pd.Series([A.index.get_loc(first_valid_idx[col]) if A_valid[col].any() else len(A.index) for col in A.columns], index=A.columns)
    mask_valid = pd.DataFrame(row_pos.values[:, None] >= first_valid_pos.values[None, :], index=A.index, columns=A.columns)
    P = P.where(mask_valid, np.nan)

    # Build the sum term: A_{t0_i} + sum_{k=t0_i+1}^{t} tau_k * A_k / P_k
    # For k = t0_i, term = A_{t0_i} (not tau*A/P)
    # For k > t0_i, term = tau_k * A_k / P_k
    # For k < t0_i, term = 0 (masked)
    term = (tau_filled * A) / P
    term = term.replace([np.inf, -np.inf], np.nan)
    # At first valid A row, replace term with A (since P=1 there, tau*A/P = tau*A, but we want A)
    # So term_at_first = A - tau*A/P = A*(1 - tau) at first valid row; we add that correction.
    # Simpler: set term = A at first valid row, and tau*A/P elsewhere (for t > t0_i).
    # Build a mask for first valid row per column
    first_valid_mask = pd.DataFrame(False, index=A.index, columns=A.columns)
    for col in A.columns:
        if A_valid[col].any():
            first_valid_mask.loc[first_valid_idx[col], col] = True
    term = term.where(~first_valid_mask, A)
    # For rows before first valid A, term should be 0 (so cumsum doesn't accumulate garbage)
    term = term.where(mask_valid, 0.0)
    # For rows where A is NaN after first valid (gaps), term should be 0 to not break cumsum, but RP should be NaN there
    # We'll mask RP at the end where A is NaN.
    term_filled = term.fillna(0.0)
    cum_term = term_filled.cumsum()

    # RP_t = P_t * cum_term_t
    RP = P * cum_term
    RP = RP.replace([np.inf, -np.inf], np.nan)
    # Mask RP where A is NaN (including before first valid and gaps)
    RP = RP.where(A.notna(), np.nan)

    # 5. CGO_t = (close_t - RP_t) / RP_t
    CGO = (close - RP) / (RP + eps)
    CGO = CGO.replace([np.inf, -np.inf], np.nan)

    # 6. 60-day simple mean of A, NaiveDev
    MA60 = A.rolling(60, min_periods=60).mean()
    NaiveDev = (close - MA60) / (MA60 + eps)
    NaiveDev = NaiveDev.replace([np.inf, -np.inf], np.nan)

    # 7. PureVolCGO = CGO - NaiveDev
    PureVolCGO = CGO - NaiveDev
    PureVolCGO = PureVolCGO.replace([np.inf, -np.inf], np.nan)

    # 8. 20-day speculative amplitude
    prev_close = close.shift(1)
    daily_range = (high - low) / (prev_close + eps)
    daily_range = daily_range.replace([np.inf, -np.inf], np.nan)
    SpecAmp20 = (daily_range * RV).rolling(20, min_periods=20).mean()
    SpecAmp20 = SpecAmp20.replace([np.inf, -np.inf], np.nan)

    # 9. Standardized SpecZ over 60-day window
    SpecMean60 = SpecAmp20.rolling(60, min_periods=60).mean()
    SpecStd60 = SpecAmp20.rolling(60, min_periods=60).std()
    SpecZ = (SpecAmp20 - SpecMean60) / (SpecStd60 + eps)
    SpecZ = SpecZ.replace([np.inf, -np.inf], np.nan)

    # 10. Final factor: mask to NaN where SpecZ is unavailable (warmup)
    neg_CGO = np.maximum(0.0, -CGO)
    pos_SpecZ = np.maximum(0.0, SpecZ)
    penalty = 0.5 * neg_CGO * pos_SpecZ
    penalty = penalty.replace([np.inf, -np.inf], np.nan)
    factor = -PureVolCGO - penalty
    factor = factor.replace([np.inf, -np.inf], np.nan)
    # Mask final factor where SpecZ is NaN (insufficient history for speculative amplitude)
    factor = factor.where(SpecZ.notna(), np.nan)

    result = factor.stack().to_frame(name='CGO_TURN_DECAY_ASYM_SPEC_60D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_CGO_TURN_DECAY_ASYM_SPEC_60D()
