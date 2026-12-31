import numpy as np
import pandas as pd


def calculate_UBL_ASYM_SHADOW_VOL_20D():
    df = pd.read_hdf('daily_pv.h5', key='data')

    open_w = df['$open'].unstack('instrument')
    high_w = df['$high'].unstack('instrument')
    low_w = df['$low'].unstack('instrument')
    close_w = df['$close'].unstack('instrument')
    vol_w = df['$volume'].unstack('instrument')

    eps = 1e-8

    price_range = high_w - low_w
    valid_range = price_range > eps

    wd = (close_w - low_w) / (price_range + eps)
    wd = wd.where(valid_range, 0.5)

    us = (high_w - np.maximum(open_w, close_w)) / (price_range + eps)
    us = us.where(valid_range, 0.0)

    h20 = high_w.rolling(window=20, min_periods=20).max()
    l20 = low_w.rolling(window=20, min_periods=20).min()
    pos20 = (close_w - l20) / (h20 - l20 + eps)
    pos20 = pos20.clip(lower=0.0, upper=1.0)

    v_med_prev = vol_w.rolling(window=20, min_periods=20).median().shift(1)
    vol_ratio = vol_w / (v_med_prev + eps) - 1.0
    gate_vol = np.tanh(np.maximum(0.0, vol_ratio))

    sup = (1.0 - pos20) * wd * gate_vol
    res = pos20 * us * gate_vol

    sup_mean = sup.rolling(window=20, min_periods=20).mean()
    res_mean = res.rolling(window=20, min_periods=20).mean()
    res_std = res.rolling(window=20, min_periods=20).std()

    factor_w = sup_mean - res_mean - 0.5 * res_std
    factor_w = factor_w.replace([np.inf, -np.inf], np.nan)

    factor_s = factor_w.stack()
    factor_s.name = 'UBL_ASYM_SHADOW_VOL_20D'
    factor_s.index.names = ['datetime', 'instrument']

    result = factor_s.to_frame()
    result.to_hdf('result.h5', key='data')
    return result


if __name__ == '__main__':
    calculate_UBL_ASYM_SHADOW_VOL_20D()
