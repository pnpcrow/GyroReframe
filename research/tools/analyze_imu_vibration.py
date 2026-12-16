"""Research-only raw INSV acceleration scale/vibration audit.

Usage: python research/tools/analyze_imu_vibration.py INPUT --report OUTPUT.json
Requires NumPy/SciPy; reads only bounded metadata and the raw IMU record. No scale is
inferred or changed. Block vector means are evidence about low-frequency force,
not proof of stationarity or a calibrated gravity reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import welch

from inspect_sample_metadata import fields, inspect


def quantiles(values):
    return dict(zip(["minimum", "p10", "median", "p90", "maximum"],
                    map(float, np.quantile(values, [0, .1, .5, .9, 1]))))


def blocks(times, accel, duration):
    indices = ((times - times[0]) / duration).astype(np.int64)
    groups = np.unique(indices)
    # Exclude partial end blocks so they cannot dominate a short-window statistic.
    groups = groups[(groups + 1) * duration <= times[-1] - times[0]]
    means = np.array([accel[indices == i].mean(axis=0) for i in groups])
    return means


def self_test():
    t = np.arange(2000) / 1000.
    a = np.column_stack([np.sin(2*np.pi*200*t)*3, np.sin(2*np.pi*150*t)*2, -np.ones(len(t))])
    means = blocks(t, a, .1)
    assert np.max(np.abs(np.linalg.norm(means, axis=1)-1)) < 1e-10
    assert np.median(np.linalg.norm(a, axis=1)) > 2
    return {"synthetic_vibration_raw_median_g": float(np.median(np.linalg.norm(a, axis=1))),
            "synthetic_block_mean_max_gravity_error_g": float(np.max(np.abs(np.linalg.norm(means, axis=1)-1)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    tested = self_test()
    if args.self_test:
        print(json.dumps(tested))
        return
    if args.source is None or args.report is None:
        parser.error("source and --report are required unless --self-test")
    metadata = inspect(args.source)
    records = {r["id"]: r for r in metadata["records"]}
    with args.source.open("rb") as src:
        def read_record(rid, limit):
            record = records[rid]
            if record["size"] > limit:
                raise ValueError("Record exceeds research safety bound")
            src.seek(record["offset"])
            data = src.read(record["size"])
            if len(data) != record["size"]:
                raise ValueError("Short record")
            return data
        info = {f["tag"]: f["value"] for f in fields(read_record(1, 4*1024*1024))}
        if info.get(62) != 1:
            raise ValueError("Requires declared raw 20-byte sensor layout")
        ranges = {f["tag"]: f["value"] for f in fields(info[65])}
        data = read_record(3, 128*1024*1024)
    if len(data) % 20:
        raise ValueError("Incomplete raw IMU record")
    raw = np.frombuffer(data, dtype=[("t", "<u8"), ("v", "<u2", (6,))])
    raw = raw[raw["t"] != 0]
    times = (raw["t"].astype(np.float64) - info[24]) / 1e6
    if not np.all(np.diff(times) > 0):
        raise ValueError("Nonmonotonic IMU samples")
    gyro_offset = struct.unpack("<d", info[28])[0]/1000 if info.get(29) == 1 else 0.
    times -= gyro_offset
    accel = (raw["v"][:, :3].astype(np.float64)-32768) * ranges[1]/32768
    norms = np.linalg.norm(accel, axis=1)
    block_rows = []
    for ms in [25, 50, 100, 250, 500, 1000]:
        means = blocks(times, accel, ms/1000)
        block_rows.append(dict(milliseconds=ms, full_blocks=len(means),
                               vector_mean_norm_g=quantiles(np.linalg.norm(means, axis=1))))
    # Welch assumes uniform samples. Report its approximate sample frequency and
    # measured timestamp variation explicitly rather than hiding that assumption.
    fs = (len(times)-1)/(times[-1]-times[0])
    frequencies, psd = welch(accel, fs=fs, nperseg=min(4096, len(times)), axis=0)
    total = psd.sum(axis=1)
    peaks = np.argsort(total)[-10:][::-1]
    opening = []
    for ms in [100, 250, 500, 1000]:
        mean = accel[times-times[0] <= ms/1000].mean(axis=0)
        opening.append(dict(milliseconds=ms, mean_vector_g=mean.tolist(), magnitude_g=float(np.linalg.norm(mean))))
    result = dict(tool=Path(__file__).name, command_argv=sys.argv,
                  tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                  source_name=args.source.name, source_size=args.source.stat().st_size,
                  info_sha256=metadata["info_sha256"], imu_record_sha256=hashlib.sha256(data).hexdigest(),
                  camera=info[2].decode(), firmware=info[3].decode(), raw_layout_declared=True,
                  declared_accel_range_g=ranges[1], declared_gyro_range_dps=ranges[2],
                  scale="(unsigned16 - 32768) * declared_range / 32768; acceleration g, gyro deg/s",
                  valid_samples=len(raw), first_seconds=float(times[0]), last_seconds=float(times[-1]),
                  dt_seconds=quantiles(np.diff(times)), raw_accel_norm_g=quantiles(norms),
                  opening_vector_means=opening, nonoverlapping_vector_means=block_rows,
                  welch_approximate_uniform_fs_hz=fs,
                  welch_fraction_demeaned_power_above10hz=float(total[frequencies > 10].sum()/total.sum()),
                  strongest_psd_bins=[dict(hz=float(frequencies[i]), g_squared_per_hz=float(total[i])) for i in peaks],
                  analytic_self_test=tested,
                  limitations=["Vector means do not establish stationarity or independently calibrate SI scale",
                               "High-frequency content may include vibration/aliasing/sensor noise; not identified physically",
                               "Welch uses average sampling frequency despite recorded timestamp variation",
                               "Results do not validate IMU axes, horizon leveling or temporal synchronization"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
