import pandas as pd
import numpy as np

def calculate_LOW_VWAP_TWAP_DIFF_20D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    open_ = df['$open'].unstack('instrument')
    high = df['$high'].unstack('instrument')
    low = df['$low'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8
    window = 20

    # Daily four-price centroid
    A = (open_ + high + low + close) / 4.0

    # Rolling sums over 20 days
    vol_sum = volume.rolling(window, min_periods=window).sum()
    av_sum = (A * volume).rolling(window, min_periods=window).sum()

    # VWAP20 and TWAP20
    vwap20 = av_sum / (vol_sum + eps)
    twap20 = A.rolling(window, min_periods=window).mean()

    # Factor: 1 - VWAP / TWAP
    factor = 1.0 - vwap20 / (twap20 + eps)

    factor = factor.replace([np.inf, -np.inf], np.nan)

    result = factor.stack().to_frame(name='LOW_VWAP_TWAP_DIFF_20D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_LOW_VWAP_TWAP_DIFF_20D()
