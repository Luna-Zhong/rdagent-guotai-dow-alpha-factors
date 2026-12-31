import pandas as pd
import numpy as np

def calculate_SURVIVAL_POWER_VOL_POS_60D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    open_ = df['$open'].unstack('instrument')
    high = df['$high'].unstack('instrument')
    low = df['$low'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8
    window = 60
    min_valid = 30

    # Clean inf
    open_ = open_.replace([np.inf, -np.inf], np.nan)
    high = high.replace([np.inf, -np.inf], np.nan)
    low = low.replace([np.inf, -np.inf], np.nan)
    close = close.replace([np.inf, -np.inf], np.nan)
    volume = volume.replace([np.inf, -np.inf], np.nan)

    # 1. Four-price centroid
    A = (open_ + high + low + close) / 4.0
    A = A.replace([np.inf, -np.inf], np.nan)

    # Relative volume ratio: volume / shifted rolling median of volume
    vol_med = volume.rolling(window, min_periods=min_valid).median().shift(1)
    RV = volume / (vol_med + eps)
    RV = RV.replace([np.inf, -np.inf], np.nan)

    # Synthetic turnover decay rate
    tau = (0.04 * RV) / (1.0 + 0.04 * RV)
    tau = tau.replace([np.inf, -np.inf], np.nan)
    tau = tau.clip(lower=0.0, upper=0.999999)

    # 2. Cumulative log survival
    log_surv = np.log(1.0 - tau)
    log_surv = log_surv.replace([np.inf, -np.inf], np.nan)
    # CumSum with NaN handling: forward fill? Use cumulative sum where NaN treated as 0 but keep NaN mask
    # To avoid NaN propagation, fill NaN with 0 for cumsum but track validity
    log_surv_filled = log_surv.fillna(0.0)
    Lambda = log_surv_filled.cumsum()

    # 3. 60-day high/low and position
    H60 = high.rolling(window, min_periods=min_valid).max()
    L60 = low.rolling(window, min_periods=min_valid).min()
    PRP = (A - L60) / (H60 - L60 + eps)
    PRP = PRP.replace([np.inf, -np.inf], np.nan)
    PRP = PRP.clip(lower=0.0, upper=1.0)

    # 4. Impulse
    excess = RV - 1.0
    excess = excess.clip(lower=0.0, upper=7.0)  # min(RV,8)-1 capped at 7
    Impulse = (excess ** 1.5) * (0.5 - PRP)
    Impulse = Impulse.replace([np.inf, -np.inf], np.nan)

    # 5. Survival weights: for each lag k=0..59, raw_w_{t,k} = tau_{t-k} * exp(Lambda_t - Lambda_{t-k})
    # Vectorized across lags
    factor = pd.DataFrame(0.0, index=A.index, columns=A.columns)
    weight_sum = pd.DataFrame(0.0, index=A.index, columns=A.columns)

    for k in range(window):
        tau_k = tau.shift(k)
        Lambda_k = Lambda.shift(k)
        Impulse_k = Impulse.shift(k)

        # raw weight
        raw_w = tau_k * np.exp(Lambda - Lambda_k)
        raw_w = raw_w.replace([np.inf, -np.inf], np.nan)

        # Accumulate
        factor = factor.add(raw_w * Impulse_k, fill_value=0.0)
        weight_sum = weight_sum.add(raw_w, fill_value=0.0)

    # Normalize
    factor = factor / (weight_sum + eps)
    factor = factor.replace([np.inf, -np.inf], np.nan)

    # Require minimum valid observations: count non-NaN Impulse in window
    valid_impulse = Impulse.notna().astype(np.float64)
    cnt = valid_impulse.rolling(window, min_periods=min_valid).sum()
    factor = factor.where(cnt >= min_valid, np.nan)

    # Also require tau and Lambda valid
    valid_tau = tau.notna().astype(np.float64)
    cnt_tau = valid_tau.rolling(window, min_periods=min_valid).sum()
    factor = factor.where(cnt_tau >= min_valid, np.nan)

    factor = factor.replace([np.inf, -np.inf], np.nan)

    result = factor.stack().to_frame(name='SURVIVAL_POWER_VOL_POS_60D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_SURVIVAL_POWER_VOL_POS_60D()
