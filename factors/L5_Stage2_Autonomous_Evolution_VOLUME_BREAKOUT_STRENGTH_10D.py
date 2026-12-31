import pandas as pd
import numpy as np

def calculate_VOLUME_BREAKOUT_STRENGTH_10D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    high = df['$high'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8
    window = 10

    # Resistance level: 10-day rolling maximum of high prices from prior days only
    H10 = high.shift(1).rolling(window, min_periods=window).max()

    # Volume baseline: 10-day rolling median of volume from prior days only
    Vmed10 = volume.shift(1).rolling(window, min_periods=window).median()

    # Breakout indicator: close > H10 AND volume > Vmed10
    breakout = ((close > H10) & (volume > Vmed10)).astype(np.float64)

    # Volume surge ratio
    vol_surge = volume / (Vmed10 + eps)

    # Breakout magnitude
    break_mag = (close - H10) / (H10 + eps)

    # Daily breakout strength
    daily_strength = breakout * vol_surge * break_mag

    # Sum over last 10 days, requiring full window
    factor = daily_strength.rolling(window, min_periods=window).sum()

    factor = factor.replace([np.inf, -np.inf], np.nan)

    result = factor.stack().to_frame(name='VOLUME_BREAKOUT_STRENGTH_10D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_VOLUME_BREAKOUT_STRENGTH_10D()
