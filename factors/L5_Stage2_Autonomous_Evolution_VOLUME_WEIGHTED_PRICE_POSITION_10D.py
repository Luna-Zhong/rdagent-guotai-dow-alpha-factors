import pandas as pd
import numpy as np

def calculate_VOLUME_WEIGHTED_PRICE_POSITION_10D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    open_ = df['$open'].unstack('instrument')
    high = df['$high'].unstack('instrument')
    low = df['$low'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8
    window = 10

    # Daily four-price centroid
    A = (open_ + high + low + close) / 4.0

    # Rolling sums over 10 days
    vol_sum = volume.rolling(window, min_periods=window).sum()
    av_sum = (A * volume).rolling(window, min_periods=window).sum()

    # VWAP10
    vwap10 = av_sum / (vol_sum + eps)

    # 10-day rolling high / low
    h10 = high.rolling(window, min_periods=window).max()
    l10 = low.rolling(window, min_periods=window).min()

    # Normalized VWAP position, inverted so higher = stronger support
    pos_vwap = 1.0 - (vwap10 - l10) / (h10 - l10 + eps)

    # Volume trend ratio: 5-day mean / 10-day mean
    vol_mean5 = volume.rolling(5, min_periods=5).mean()
    vol_mean10 = volume.rolling(window, min_periods=window).mean()
    vol_trend = vol_mean5 / (vol_mean10 + eps)

    factor = pos_vwap * vol_trend
    factor = factor.replace([np.inf, -np.inf], np.nan)

    result = factor.stack().to_frame(name='VOLUME_WEIGHTED_PRICE_POSITION_10D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_VOLUME_WEIGHTED_PRICE_POSITION_10D()
