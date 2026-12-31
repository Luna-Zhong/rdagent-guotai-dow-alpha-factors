import os
import re
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.compute as pc

from config import DATA_DIR, QLIB_OUT_DIR as OUT_DIR, RAW_DIR
START_DT = 20080101

VALID_CODE_RE = re.compile(r"^(\d{6})\.(SH|SZ|BJ)$")
INDEX_CODES = {
    "000300.SH", "000905.SH", "000852.SH", "000985.SH",
    "000985.CSI", "000016.SH", "000001.SH", "399006.SZ",
}


def wind_to_qlib(code: str):
    if code == "000985.CSI":
        return "CSI000985"
    m = VALID_CODE_RE.match(str(code))
    if not m:
        return None
    num, exch = m.groups()
    return f"{exch}{num}"


def fmt_date(dt_int: int) -> str:
    s = str(int(dt_int))
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}"


def main():
    t0 = time.time()
    os.makedirs(os.path.join(OUT_DIR, "calendars"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "instruments"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "features"), exist_ok=True)

    print("[1/4] Streaming AINDEXEODPRICES.csv (>= 2008-01-01)...")
    idx_cols = [
        "S_INFO_WINDCODE", "TRADE_DT", "S_DQ_OPEN", "S_DQ_HIGH",
        "S_DQ_LOW", "S_DQ_CLOSE", "S_DQ_PCTCHANGE", "S_DQ_VOLUME", "S_DQ_AMOUNT"
    ]
    idx_table = pv.read_csv(
        os.path.join(RAW_DIR, "AINDEXEODPRICES.csv"),
        convert_options=pv.ConvertOptions(
            include_columns=idx_cols,
            column_types={"S_INFO_WINDCODE": pa.string(), "TRADE_DT": pa.int64()},
        ),
    )
    idx_df = idx_table.to_pandas()
    idx_df = idx_df[(idx_df["TRADE_DT"] >= START_DT) & (idx_df["S_INFO_WINDCODE"].isin(INDEX_CODES))].copy()
    print(f"  Loaded index rows: {len(idx_df):,}")

    # Build authoritative trading calendar from SH000300 / SH000001
    cal_ints = sorted(idx_df.loc[idx_df["S_INFO_WINDCODE"] == "000300.SH", "TRADE_DT"].unique().tolist())
    date_to_idx = {int(d): i for i, d in enumerate(cal_ints)}
    cal_strs = [fmt_date(d) for d in cal_ints]
    with open(os.path.join(OUT_DIR, "calendars", "day.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(cal_strs) + "\n")
    print(f"  Calendar days: {len(cal_strs)} ({cal_strs[0]} -> {cal_strs[-1]})")

    print("[2/4] Streaming ASHAREEODPRICES.csv (>= 2008-01-01)...")
    eod_cols = [
        "S_INFO_WINDCODE", "TRADE_DT", "S_DQ_OPEN", "S_DQ_HIGH",
        "S_DQ_LOW", "S_DQ_CLOSE", "S_DQ_PCTCHANGE", "S_DQ_VOLUME",
        "S_DQ_AMOUNT", "S_DQ_ADJFACTOR",
    ]
    reader = pv.open_csv(
        os.path.join(RAW_DIR, "ASHAREEODPRICES.csv"),
        convert_options=pv.ConvertOptions(
            include_columns=eod_cols,
            column_types={
                "S_INFO_WINDCODE": pa.string(),
                "TRADE_DT": pa.int64(),
                "S_DQ_OPEN": pa.float32(),
                "S_DQ_HIGH": pa.float32(),
                "S_DQ_LOW": pa.float32(),
                "S_DQ_CLOSE": pa.float32(),
                "S_DQ_PCTCHANGE": pa.float32(),
                "S_DQ_VOLUME": pa.float32(),
                "S_DQ_AMOUNT": pa.float32(),
                "S_DQ_ADJFACTOR": pa.float32(),
            },
        ),
    )
    chunks = []
    for batch in reader:
        mask = pc.greater_equal(batch["TRADE_DT"], START_DT)
        sub = batch.filter(mask)
        if len(sub) > 0:
            chunks.append(sub)
    eod_df = pa.Table.from_batches(chunks).to_pandas()
    print(f"  Loaded stock EOD rows (>=2008): {len(eod_df):,} in {time.time()-t0:.1f}s")

    # Filter to valid calendar dates and valid stock codes
    eod_df["qlib_id"] = eod_df["S_INFO_WINDCODE"].map(wind_to_qlib)
    eod_df = eod_df[eod_df["qlib_id"].notna() & eod_df["TRADE_DT"].isin(date_to_idx)].copy()
    eod_df["cal_idx"] = eod_df["TRADE_DT"].map(date_to_idx).astype(np.int32)
    eod_df.sort_values(["qlib_id", "cal_idx"], inplace=True)
    eod_df.drop_duplicates(["qlib_id", "cal_idx"], keep="last", inplace=True)

    print("[3/4] Writing Qlib .day.bin feature arrays...")
    all_instruments = []

    # Vectorized calculation of Qlib adjusted fields
    # Suspended days (volume <= 0 or missing close/factor) become NaN so Qlib skips trading them
    tradable = (
        (eod_df["S_DQ_VOLUME"] > 0)
        & (eod_df["S_DQ_CLOSE"] > 0)
        & (eod_df["S_DQ_ADJFACTOR"] > 0)
    )
    fac = np.where(tradable, eod_df["S_DQ_ADJFACTOR"].to_numpy(np.float32), np.nan)
    opn = np.where(tradable, eod_df["S_DQ_OPEN"].to_numpy(np.float32) * fac, np.nan)
    hgh = np.where(tradable, eod_df["S_DQ_HIGH"].to_numpy(np.float32) * fac, np.nan)
    low = np.where(tradable, eod_df["S_DQ_LOW"].to_numpy(np.float32) * fac, np.nan)
    cls = np.where(tradable, eod_df["S_DQ_CLOSE"].to_numpy(np.float32) * fac, np.nan)
    vol_raw = eod_df["S_DQ_VOLUME"].to_numpy(np.float32)
    amt_raw = eod_df["S_DQ_AMOUNT"].to_numpy(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap_unadj = np.where(vol_raw > 0, (amt_raw * 10.0) / vol_raw, eod_df["S_DQ_CLOSE"].to_numpy(np.float32))
        vwap = np.where(tradable, vwap_unadj * fac, np.nan)
        vol = np.where(tradable, vol_raw / fac, np.nan)
    chg = np.where(tradable, eod_df["S_DQ_PCTCHANGE"].to_numpy(np.float32) / 100.0, np.nan)

    eod_df["_open"] = opn.astype(np.float32)
    eod_df["_high"] = hgh.astype(np.float32)
    eod_df["_low"] = low.astype(np.float32)
    eod_df["_close"] = cls.astype(np.float32)
    eod_df["_volume"] = vol.astype(np.float32)
    eod_df["_factor"] = fac.astype(np.float32)
    eod_df["_vwap"] = vwap.astype(np.float32)
    eod_df["_change"] = chg.astype(np.float32)

    field_map = {
        "open": "_open",
        "high": "_high",
        "low": "_low",
        "close": "_close",
        "volume": "_volume",
        "factor": "_factor",
        "vwap": "_vwap",
        "change": "_change",
    }

    for qid, grp in eod_df.groupby("qlib_id", sort=False):
        cidx = grp["cal_idx"].to_numpy()
        s_idx = int(cidx[0])
        e_idx = int(cidx[-1])
        length = e_idx - s_idx + 1
        offset = cidx - s_idx + 1

        sym_dir = os.path.join(OUT_DIR, "features", qid.lower())
        os.makedirs(sym_dir, exist_ok=True)
        for fname, col in field_map.items():
            buf = np.full(length + 1, np.nan, dtype="<f4")
            buf[0] = np.float32(s_idx)
            buf[offset] = grp[col].to_numpy(np.float32)
            buf.tofile(os.path.join(sym_dir, f"{fname}.day.bin"))

        all_instruments.append((qid, cal_strs[s_idx], cal_strs[e_idx]))

    # Write index benchmarks (SH000300, SH000905, etc.)
    idx_df["qlib_id"] = idx_df["S_INFO_WINDCODE"].map(wind_to_qlib)
    idx_df = idx_df[idx_df["qlib_id"].notna() & idx_df["TRADE_DT"].isin(date_to_idx)].copy()
    idx_df["cal_idx"] = idx_df["TRADE_DT"].map(date_to_idx).astype(np.int32)
    idx_df.sort_values(["qlib_id", "cal_idx"], inplace=True)
    idx_df.drop_duplicates(["qlib_id", "cal_idx"], keep="last", inplace=True)

    for qid, grp in idx_df.groupby("qlib_id", sort=False):
        cidx = grp["cal_idx"].to_numpy()
        s_idx = int(cidx[0])
        e_idx = int(cidx[-1])
        length = e_idx - s_idx + 1
        offset = cidx - s_idx + 1
        sym_dir = os.path.join(OUT_DIR, "features", qid.lower())
        os.makedirs(sym_dir, exist_ok=True)

        idx_vals = {
            "open": grp["S_DQ_OPEN"].to_numpy(np.float32),
            "high": grp["S_DQ_HIGH"].to_numpy(np.float32),
            "low": grp["S_DQ_LOW"].to_numpy(np.float32),
            "close": grp["S_DQ_CLOSE"].to_numpy(np.float32),
            "vwap": grp["S_DQ_CLOSE"].to_numpy(np.float32),
            "volume": grp["S_DQ_VOLUME"].to_numpy(np.float32),
            "factor": np.ones(len(grp), dtype=np.float32),
            "change": grp["S_DQ_PCTCHANGE"].to_numpy(np.float32) / 100.0,
        }
        for fname, vals in idx_vals.items():
            buf = np.full(length + 1, np.nan, dtype="<f4")
            buf[0] = np.float32(s_idx)
            buf[offset] = vals
            buf.tofile(os.path.join(sym_dir, f"{fname}.day.bin"))

    all_instruments.sort(key=lambda x: x[0])
    with open(os.path.join(OUT_DIR, "instruments", "all.txt"), "w", encoding="utf-8", newline="\n") as f:
        for qid, sd, ed in all_instruments:
            f.write(f"{qid}\t{sd}\t{ed}\n")

    print("[4/4] Building dynamic constituent files (csi300.txt, csi500.txt, csi1000.txt)...")
    stock_span = {qid: (sd, ed) for qid, sd, ed in all_instruments}
    mem_df = pd.read_parquet(os.path.join(DATA_DIR, "aindexmembers.parquet"))
    min_cal_dt = cal_ints[0]
    max_cal_dt = cal_ints[-1]

    def snap_start(dt_int):
        idx = np.searchsorted(cal_ints, dt_int, side="left")
        if idx >= len(cal_ints):
            return None
        return cal_strs[idx]

    def snap_end(dt_int):
        idx = np.searchsorted(cal_ints, dt_int, side="right") - 1
        if idx < 0:
            return None
        return cal_strs[idx]

    for wind_idx, out_name in [("000300.SH", "csi300.txt"), ("000905.SH", "csi500.txt"), ("000852.SH", "csi1000.txt")]:
        sub = mem_df[mem_df["S_INFO_WINDCODE"] == wind_idx].copy()
        rows = []
        for _, r in sub.iterrows():
            qid = wind_to_qlib(r["S_CON_WINDCODE"])
            if not qid or qid not in stock_span:
                continue
            in_dt = max(int(r["S_CON_INDATE"]), min_cal_dt)
            out_raw = r["S_CON_OUTDATE"]
            out_dt = max_cal_dt if pd.isna(out_raw) else min(int(out_raw), max_cal_dt)
            if out_dt < min_cal_dt or in_dt > max_cal_dt or in_dt > out_dt:
                continue
            s_str = snap_start(in_dt)
            e_str = snap_end(out_dt)
            if not s_str or not e_str or s_str > e_str:
                continue
            rows.append((qid, s_str, e_str))
        rows.sort(key=lambda x: (x[0], x[1]))
        with open(os.path.join(OUT_DIR, "instruments", out_name), "w", encoding="utf-8", newline="\n") as f:
            for qid, sd, ed in rows:
                f.write(f"{qid}\t{sd}\t{ed}\n")
        print(f"  {out_name}: {len(rows)} membership intervals ({len(set(x[0] for x in rows))} unique stocks)")

    print(f"DONE! Total elapsed: {time.time()-t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
