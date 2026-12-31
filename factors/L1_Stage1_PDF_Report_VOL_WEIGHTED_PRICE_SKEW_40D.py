import pandas as pd
import numpy as np

def calculate_VOL_WEIGHTED_PRICE_SKEW_40D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    open_ = df['$open'].unstack('instrument')
    high = df['$high'].unstack('instrument')
    low = df['$low'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8
    window = 40
    min_valid = 20

    # Four-price centroid, cleaned of inf
    A = (open_ + high + low + close) / 4.0
    A = A.replace([np.inf, -np.inf], np.nan)
    volume = volume.replace([np.inf, -np.inf], np.nan)

    # Valid mask: both A and volume non-NaN
    valid = (~A.isna()) & (~volume.isna())
    A_valid = A.where(valid, np.nan)
    V_valid = volume.where(valid, np.nan)

    # Rolling sums via pandas (O(T*N) memory)
    Vsum = V_valid.rolling(window, min_periods=min_valid).sum()
    VA = (V_valid * A_valid).rolling(window, min_periods=min_valid).sum()
    VA2 = (V_valid * A_valid * A_valid).rolling(window, min_periods=min_valid).sum()
    VA3 = (V_valid * A_valid * A_valid * A_valid).rolling(window, min_periods=min_valid).sum()
    cnt = valid.astype(np.float64).rolling(window, min_periods=min_valid).sum()

    # Guard denominators
    Vsum_safe = Vsum.where(Vsum > 0, np.nan)

    # Volume-weighted mean
    mu = VA / Vsum_safe

    # Volume-weighted variance: E[A^2] - mu^2
    var = VA2 / Vsum_safe - mu * mu
    var = var.clip(lower=0.0)

    # Third central moment: E[A^3] - 3*mu*E[A^2] + 2*mu^3
    m3 = VA3 / Vsum_safe - 3.0 * mu * (VA2 / Vsum_safe) + 2.0 * (mu ** 3)

    # Standard deviation
    std = np.sqrt(var)

    # Skewness with numerical stability guard
    denom = std ** 3
    skew = m3 / denom.where(denom > eps, np.nan)

    # Require minimum valid observations and positive variance
    skew = skew.where((cnt >= min_valid) & (var > 0), np.nan)

    skew = skew.replace([np.inf, -np.inf], np.nan)

    result = skew.stack().to_frame(name='VOL_WEIGHTED_PRICE_SKEW_40D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_VOL_WEIGHTED_PRICE_SKEW_40D()
