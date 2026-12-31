import pandas as pd
import numpy as np

def calculate_VOLUME_CONFIRMED_REVERSAL_5D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    high = df['$high'].unstack('instrument')
    low = df['$low'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8
    vol_win = 60
    climax_win = 5

    # Rolling series anchored at the current day t
    Q90_V = volume.rolling(vol_win, min_periods=vol_win).quantile(0.90)
    H60 = high.rolling(vol_win, min_periods=vol_win).max()
    L60 = low.rolling(vol_win, min_periods=vol_win).min()

    factor = pd.DataFrame(0.0, index=close.index, columns=close.columns)

    for k in range(climax_win):
        volume_lag = volume.shift(k)
        close_lag = close.shift(k)

        # Climax indicator relative to the current anchor day's threshold Q90_V_t
        climax_lag = (volume_lag > Q90_V).astype(np.float64)
        climax_lag[np.isnan(volume_lag) | np.isnan(Q90_V)] = 0.0

        # Position of close_s within the current anchor day's 60-day high-low range
        pos_lag = (close_lag - L60) / (H60 - L60 + eps)
        pos_lag = np.clip(pos_lag, 0.0, 1.0)
        pos_lag[np.isnan(close_lag) | np.isnan(H60) | np.isnan(L60)] = np.nan

        # Return from day s = t-k to day t
        ret = close / (close_lag + eps) - 1.0
        ret[np.isnan(close) | np.isnan(close_lag)] = np.nan

        term = climax_lag * (-ret) * (1.0 - 2.0 * pos_lag)
        term = term.fillna(0.0)
        factor = factor + term

    # Anchor validity: need H60_t, L60_t, close_t, Q90_V_t valid at day t
    valid_anchor = (~np.isnan(H60)) & (~np.isnan(L60)) & (~np.isnan(close)) & (~np.isnan(Q90_V))
    factor = factor.where(valid_anchor, np.nan)
    factor = factor.replace([np.inf, -np.inf], np.nan)

    result = factor.stack().to_frame(name='VOLUME_CONFIRMED_REVERSAL_5D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_VOLUME_CONFIRMED_REVERSAL_5D()
