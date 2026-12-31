import pandas as pd
import numpy as np

def calculate_VOL_SUPPORT_PERSISTENCE_20D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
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

    # 20-day volume-weighted average price of A
    vol_sum = volume.rolling(window, min_periods=window).sum()
    A_vol_sum = (A * volume).rolling(window, min_periods=window).sum()
    vwap20 = A_vol_sum / (vol_sum + eps)

    # 20-day rolling high and low
    H20 = high.rolling(window, min_periods=window).max()
    L20 = low.rolling(window, min_periods=window).min()

    # Volume-weighted price position: 1 - normalized VWAP position
    pos_vwap = 1.0 - (vwap20 - L20) / (H20 - L20 + eps)

    # 5-day return
    ret5 = close / (close.shift(5) + eps) - 1.0

    # Support signal
    support_signal = pos_vwap * (-ret5)

    # 20-day rolling mean of support signal
    factor = support_signal.rolling(window, min_periods=window).mean()

    factor = factor.replace([np.inf, -np.inf], np.nan)

    result = factor.stack().to_frame(name='VOL_SUPPORT_PERSISTENCE_20D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_VOL_SUPPORT_PERSISTENCE_20D()
