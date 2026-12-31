import pandas as pd
import numpy as np

def calculate_VOLUME_BREAKOUT_CONFIRMATION_20D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    high = df['$high'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8
    window = 20

    # Resistance level: 20-day rolling maximum of high prices from prior days only
    H20 = high.shift(1).rolling(window, min_periods=window).max()

    # Volume baseline: 20-day rolling median of volume from prior days only
    Vmed20 = volume.shift(1).rolling(window, min_periods=window).median()

    # Breakout indicator: close > H20 AND volume > Vmed20
    breakout = ((close > H20) & (volume > Vmed20)).astype(np.float64)

    # Volume surge ratio
    vol_surge = volume / (Vmed20 + eps)

    # Breakout magnitude
    break_mag = (close - H20) / (H20 + eps)

    # Daily breakout confirmation strength
    daily_strength = breakout * vol_surge * break_mag

    # Sum over last 20 days, requiring full window
    factor = daily_strength.rolling(window, min_periods=window).sum()

    factor = factor.replace([np.inf, -np.inf], np.nan)

    result = factor.stack().to_frame(name='VOLUME_BREAKOUT_CONFIRMATION_20D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_VOLUME_BREAKOUT_CONFIRMATION_20D()
