import pandas as pd
import numpy as np


def calculate_VOLUME_WEIGHTED_PRICE_TREND_20D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    open_ = df['$open'].unstack('instrument')
    high = df['$high'].unstack('instrument')
    low = df['$low'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8
    window = 20
    short_window = 5

    # Daily four-price centroid
    A = (open_ + high + low + close) / 4.0

    # 20-day VWAP
    vol_sum20 = volume.rolling(window, min_periods=window).sum()
    av_sum20 = (A * volume).rolling(window, min_periods=window).sum()
    vwap20 = av_sum20 / (vol_sum20 + eps)

    # 5-day VWAP
    vol_sum5 = volume.rolling(short_window, min_periods=short_window).sum()
    av_sum5 = (A * volume).rolling(short_window, min_periods=short_window).sum()
    vwap5 = av_sum5 / (vol_sum5 + eps)

    # 20-day moving average of VWAP20
    ma20 = vwap20.rolling(window, min_periods=window).mean()

    # Relative deviation of VWAP5 from MA20
    factor = (vwap5 - ma20) / (ma20 + eps)
    factor = factor.replace([np.inf, -np.inf], np.nan)

    result = factor.stack().to_frame(name='VOLUME_WEIGHTED_PRICE_TREND_20D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result


if __name__ == '__main__':
    calculate_VOLUME_WEIGHTED_PRICE_TREND_20D()
