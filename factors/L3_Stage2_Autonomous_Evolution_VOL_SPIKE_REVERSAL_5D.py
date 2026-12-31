import pandas as pd
import numpy as np

def calculate_VOL_SPIKE_REVERSAL_5D(daily_pv_path='daily_pv.h5', output_path='result.h5'):
    df = pd.read_hdf(daily_pv_path, key='data')

    high = df['$high'].unstack('instrument')
    low = df['$low'].unstack('instrument')
    close = df['$close'].unstack('instrument')
    volume = df['$volume'].unstack('instrument')

    eps = 1e-8
    vol_win = 20
    spike_win = 5

    # Rolling series anchored at the current day t
    Q80_V = volume.rolling(vol_win, min_periods=vol_win).quantile(0.80)
    H20 = high.rolling(vol_win, min_periods=vol_win).max()
    L20 = low.rolling(vol_win, min_periods=vol_win).min()

    factor = pd.DataFrame(0.0, index=close.index, columns=close.columns)

    for k in range(spike_win):
        volume_lag = volume.shift(k)
        close_lag = close.shift(k)

        # Spike indicator relative to the current anchor day's threshold Q80_V_t
        spike_lag = (volume_lag > Q80_V).astype(np.float64)
        spike_lag[np.isnan(volume_lag) | np.isnan(Q80_V)] = 0.0

        # Position of close_s within the current anchor day's 20-day high-low range
        pos_lag = (close_lag - L20) / (H20 - L20 + eps)
        pos_lag = np.clip(pos_lag, 0.0, 1.0)
        pos_lag[np.isnan(close_lag) | np.isnan(H20) | np.isnan(L20)] = np.nan

        # Return from day s = t-k to day t
        ret = close / (close_lag + eps) - 1.0
        ret[np.isnan(close) | np.isnan(close_lag)] = np.nan

        term = spike_lag * (-ret) * (1.0 - 2.0 * pos_lag)
        term = term.fillna(0.0)
        factor = factor + term

    # Anchor validity: need H20_t, L20_t, close_t, Q80_V_t valid at day t
    valid_anchor = (~np.isnan(H20)) & (~np.isnan(L20)) & (~np.isnan(close)) & (~np.isnan(Q80_V))
    factor = factor.where(valid_anchor, np.nan)
    factor = factor.replace([np.inf, -np.inf], np.nan)

    result = factor.stack().to_frame(name='VOL_SPIKE_REVERSAL_5D')
    result.index.names = ['datetime', 'instrument']
    result = result.astype(np.float64)

    result.to_hdf(output_path, key='data')
    return result

if __name__ == '__main__':
    calculate_VOL_SPIKE_REVERSAL_5D()
