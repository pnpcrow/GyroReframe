"""Research-only visual/IMU rotation comparison; never changes app calibration or flags.

Dependencies: numpy, scipy, opencv-python-headless. Optional isolated --deps directory.
Read-only input; caches decoded raw-lens PNGs under the requested output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import struct
import subprocess
import sys
import time
from pathlib import Path

if "--deps" in sys.argv:
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--deps") + 1]).resolve()))
import numpy as np
from scipy.spatial.transform import Rotation

from inspect_sample_metadata import fields, inspect


def metadata_and_sensors(path):
    report = inspect(path)
    records = {r["id"]: r for r in report["records"]}
    with path.open("rb") as source:
        def read_record(rid, limit):
            record = records[rid]
            if record["size"] > limit:
                raise ValueError("Research record safety limit exceeded")
            source.seek(record["offset"])
            data = source.read(record["size"])
            if len(data) != record["size"]:
                raise ValueError("Short record")
            return data

        info = {v["tag"]: v["value"] for v in fields(read_record(1, 4 * 1024 * 1024))}
        if info.get(62) != 1:
            raise ValueError("This research tool currently requires declared raw IMU layout")
        ranges = {v["tag"]: v["value"] for v in fields(info[65])}
        raw = np.frombuffer(read_record(3, 128 * 1024 * 1024),
                            dtype=[("t", "<u8"), ("a", "<u2", (3,)), ("g", "<u2", (3,))])
        gyro_times = (raw["t"].astype(np.float64) - info[24]) / 1e6
        gyro_offset = struct.unpack("<d", info[28])[0] / 1000 if info.get(29) == 1 else 0.
        gyro_times -= gyro_offset
        rates = np.deg2rad((raw["g"].astype(np.float64) - 32768.) * ranges[2] / 32768.)
        exp = np.frombuffer(read_record(4, 32 * 1024 * 1024), dtype=[("t", "<u8"), ("s", "<f8")])
        exposure_times = (exp["t"].astype(np.float64) - info[24]) / 1e6
        exposures = exposure_times + exp["s"] * .5
    if not np.all(np.diff(gyro_times) > 0):
        raise ValueError("Research tool refuses damaged/nonmonotonic IMU")
    origin = int(np.argmin(np.abs(exposure_times)))
    if abs(exposure_times[origin]) > .01:
        raise ValueError("No exposure near capture origin")
    return info, gyro_times, rates, exposures, origin, report, exposure_times


def lens_models(info, crop_side=None):
    values = np.array([float(v) for v in info[54].decode().split("_")])
    if len(values) != 40 or values[0] != 2 or int(values[-1]) >> 16 != 3:
        raise ValueError("Requires exact two-lens V3 metadata")
    crop = {v["tag"]: v["value"] for v in fields(info[27])}
    if crop[3] != crop[4] or crop.get(5, 0) or crop.get(6, 0):
        raise ValueError("Research centered-square crop assumption unavailable")
    side = crop[3] if crop_side is None else crop_side
    offset = np.array([(crop[1] - side) * .5, (crop[2] - side) * .5])
    models = []
    for lens in range(2):
        b = values[1 + lens * 19:1 + (lens + 1) * 19]
        center = (b[3:5] - np.array([lens * b[16] / 2, 0]) - offset) / side
        yaw, pitch, roll = np.deg2rad(b[5:8])
        roll_deg = b[7]
        mirrored = np.deg2rad(2 * math.floor(roll_deg / 90 + .5) * 90 - roll_deg)
        pose = (Rotation.from_rotvec([0, 0, mirrored]) * Rotation.from_rotvec([lens * math.pi, 0, 0])
                * Rotation.from_rotvec([pitch, 0, 0]) * Rotation.from_rotvec([0, yaw, 0])).as_matrix()
        models.append(dict(xi=b[0], focal=b[1:3] / side, center=center,
                           distortion=np.array([b[11], b[12], b[14], b[15], b[13]]), pose=pose))
    return models


def rays(points, model, size, cv2):
    distorted = ((points + .5) / size - model["center"]) / model["focal"]
    flat = distorted.reshape(-1, 1, 2).astype(np.float64)
    uv = cv2.undistortPointsIter(flat, np.eye(3), model["distortion"], None, None,
                               (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-12)).reshape(-1, 2)
    r2 = np.sum(uv * uv, axis=1)
    discriminant = 1 + (1 - model["xi"] ** 2) * r2
    good = discriminant > 0
    factor = (model["xi"] + np.sqrt(np.maximum(discriminant, 0))) / (1 + r2)
    lifted = np.column_stack([uv * factor[:, None], factor - model["xi"]])
    lifted /= np.maximum(np.linalg.norm(lifted, axis=1)[:, None], 1e-12)
    good &= lifted[:, 2] > math.cos(math.radians(75))
    return lifted, good


def kabsch(a, b):
    u, _, vt = np.linalg.svd(a.T @ b)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(vt.T @ u.T)
    return vt.T @ correction @ u.T


def angular_errors(a, b, rotation):
    predicted = a @ rotation.T
    return np.arctan2(np.linalg.norm(np.cross(predicted, b), axis=1), np.sum(predicted * b, axis=1))


def estimate_visual(first, second, model, size, cv2, seed):
    mask = np.zeros(first.shape, np.uint8)
    center = tuple(np.rint(model["center"] * size - .5).astype(int))
    cv2.circle(mask, center, round(.38 * size), 255, -1)
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=.025)
    ka, da = sift.detectAndCompute(first, mask)
    kb, db = sift.detectAndCompute(second, mask)
    if da is None or db is None:
        return None, {"reason": "no_descriptors"}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(da, db, k=2)
    reverse = matcher.knnMatch(db, da, k=2)
    reversed_good = {m.queryIdx: m.trainIdx for m, n in reverse if m.distance < .7 * n.distance}
    matches = [m for m, n in forward if m.distance < .7 * n.distance
               and reversed_good.get(m.trainIdx) == m.queryIdx]
    if len(matches) < 30:
        return None, {"reason": "too_few_matches", "matches": len(matches)}
    pa = np.array([ka[m.queryIdx].pt for m in matches])
    pb = np.array([kb[m.trainIdx].pt for m in matches])
    a, ga = rays(pa, model, size, cv2)
    b, gb = rays(pb, model, size, cv2)
    good = ga & gb
    a, b, pa = a[good], b[good], pa[good]
    if len(a) < 30:
        return None, {"reason": "too_few_central_rays", "matches": len(a)}
    rng = np.random.default_rng(seed)
    best = np.zeros(len(a), bool)
    threshold = math.radians(.7)
    for _ in range(600):
        indices = rng.choice(len(a), 3, replace=False)
        r = kabsch(a[indices], b[indices])
        inliers = angular_errors(a, b, r) < threshold
        if inliers.sum() > best.sum():
            best = inliers
    for _ in range(3):
        r = kabsch(a[best], b[best])
        best = angular_errors(a, b, r) < threshold
    residual = np.rad2deg(angular_errors(a, b, r))
    cells = np.floor(pa[best] / (size / 6)).astype(int)
    coverage = len(np.unique(cells, axis=0))
    metrics = dict(matches=len(a), inliers=int(best.sum()), inlier_ratio=float(best.mean()),
                   median_ray_residual_deg=float(np.median(residual[best])), grid_cells=coverage,
                   camera_rotation_deg=float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(r).as_rotvec()))))
    if best.sum() < 35 or best.mean() < .3 or coverage < 5 or metrics["median_ray_residual_deg"] > .5:
        metrics["reason"] = "weak_fit_or_spatial_coverage"
        return None, metrics
    return r.T, metrics  # camera rotation, inverse of a static scene's ray movement.


def integrated_rotation(times, rates, start, end):
    if start < times[0] or end > times[-1] or end <= start:
        raise ValueError("Gyro integration interval outside data")
    begin = max(0, np.searchsorted(times, start, side="right") - 1)
    finish = np.searchsorted(times, end, side="left")
    q = Rotation.identity()
    for index in range(begin, finish):
        dt = min(end, times[index + 1]) - max(start, times[index])
        if dt > .05:
            raise ValueError("IMU gap")
        if dt > 0:
            q = q * Rotation.from_rotvec(rates[index] * dt)
    return q.as_matrix()


def proper_maps():
    names = ["x", "y", "z"]
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            matrix = np.zeros((3, 3))
            matrix[np.arange(3), perm] = signs
            if np.linalg.det(matrix) > .5:
                label = ",".join(("-" if sign < 0 else "") + names[axis] for axis, sign in zip(perm, signs))
                out.append((label, matrix))
    return out


def decode(path, ffmpeg, stream, frame, fps, size, cache, cv2):
    # Decode at the exact requested CFR frame, allowing 0.1 ms before its PTS so FFmpeg's
    # microsecond seek rounding cannot accidentally discard a frame at the boundary.
    cached = cache / f"exact-track{stream}-frame{frame}.png"
    if cached.exists():
        image = cv2.imread(str(cached), cv2.IMREAD_GRAYSCALE)
        if image is not None and image.shape == (size, size):
            return image
    command = [str(ffmpeg), "-v", "error", "-nostdin", "-threads", "2", "-ss", f"{max(0., frame / fps - .0001):.9f}",
               "-i", str(path), "-map", f"0:v:{stream}", "-frames:v", "1", "-vf", f"scale={size}:{size}",
               "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]
    output = subprocess.run(command, capture_output=True, timeout=45)
    if output.returncode or len(output.stdout) != size * size:
        raise RuntimeError(f"Decode failed at {frame}: {output.stderr[-1000:].decode(errors='replace')}")
    image = np.frombuffer(output.stdout, np.uint8).reshape(size, size).copy()
    cv2.imwrite(str(cached), image)
    return image


def analytic_self_test(cv2):
    model = dict(xi=1.94817, focal=np.array([.802125, .80183]), center=np.array([.49985, .4984]),
                 distortion=np.array([.36836189, 1.47434342, -.00120346, .00017914, -4.33134651]))
    rng = np.random.default_rng(194817)
    a = np.column_stack([rng.uniform(-.6, .6, (200, 2)), np.ones(200)])
    a /= np.linalg.norm(a, axis=1)[:, None]
    uv = a[:, :2] / (a[:, 2] + model["xi"])[:, None]
    r2 = np.sum(uv * uv, axis=1)
    k1, k2, p1, p2, k3 = model["distortion"]
    factor = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2
    x, y = uv.T
    distorted = np.column_stack([x*factor + 2*p1*x*y + p2*(r2+2*x*x),
                                  y*factor + p1*(r2+2*y*y) + 2*p2*x*y])
    pixels = (distorted * model["focal"] + model["center"]) * 720 - .5
    recovered, valid = rays(pixels, model, 720, cv2)
    ray_error = float(np.max(np.linalg.norm(np.cross(a, recovered), axis=1)))
    assert valid.all() and ray_error < 1e-9, "Mei/Brown forward/inverse self-test failed"
    known = Rotation.from_rotvec([.13, -.08, .19]).as_matrix()
    fitted = kabsch(a, a @ known.T)
    rotation_error = float(np.linalg.norm(Rotation.from_matrix(fitted.T @ known).as_rotvec()))
    assert rotation_error < 1e-10, "Wahba/Kabsch convention self-test failed"
    sample_times = np.arange(1001) / 1000.
    omega = np.array([.1, .2, -.15])
    integrated = integrated_rotation(sample_times, np.tile(omega, (1001, 1)), .1, .3)
    expected = Rotation.from_rotvec(omega * .2).as_matrix()
    integration_error = float(np.linalg.norm(Rotation.from_matrix(integrated.T @ expected).as_rotvec()))
    assert integration_error < 1e-10, "Interval-start integration self-test failed"
    assert len(proper_maps()) == 24 and all(abs(np.linalg.det(m)-1) < 1e-12 for _, m in proper_maps())
    return dict(passed=True, max_ray_roundtrip_error_rad=ray_error,
                rotation_fit_error_rad=rotation_error, gyro_integration_error_rad=integration_error,
                proper_axis_mappings=24)


def select_pairs(times, rates, exposures, origin, fps, count, step_frames):
    options = []
    duration = min(times[-1], (len(exposures) - origin - step_frames - 1) / fps)
    for pts in np.arange(1., duration - 1, .5):
        frame = round(pts * fps)
        start, end = exposures[origin + frame], exposures[origin + frame + step_frames]
        q = integrated_rotation(times, rates, start, end)
        vector = Rotation.from_matrix(q).as_rotvec()
        options.append((frame, np.linalg.norm(vector), vector))
    selected = []
    for segment in np.array_split(np.arange(len(options)), count):
        if len(segment):
            selected.append(max((options[i] for i in segment), key=lambda row: row[1]))
    return sorted([(frame, frame + step_frames, np.rad2deg(magnitude)) for frame, magnitude, _ in selected])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--ffmpeg", type=Path, default=Path("tools/ffmpeg/bin/ffmpeg.exe"))
    parser.add_argument("--deps", type=Path)
    parser.add_argument("--output", type=Path, default=Path("test-output/x4-visual-motion"))
    parser.add_argument("--report", type=Path, default=Path("research/samples/x4-visual-imu-analysis.json"))
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--size", type=int, default=720)
    parser.add_argument("--delta-frames", type=int, default=12)
    parser.add_argument("--crop-side", type=float, help="Disclosed sensitivity override, not app calibration")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.deps:
        sys.path.insert(0, str(args.deps.resolve()))
    import cv2
    self_test = analytic_self_test(cv2)
    if args.self_test:
        print(json.dumps(self_test))
        return
    if args.source is None:
        parser.error("source is required unless --self-test")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    info, times, rates, exposures, origin, meta, capture_times = metadata_and_sensors(args.source)
    probe = subprocess.run([str(args.ffmpeg.with_name("ffprobe.exe")), "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=avg_frame_rate", "-of", "json", str(args.source)],
                           capture_output=True, check=True, timeout=20)
    rate = json.loads(probe.stdout)["streams"][0]["avg_frame_rate"]
    numerator, denominator = map(float, rate.split("/"))
    fps = numerator / denominator
    models = lens_models(info, args.crop_side)
    pairs = select_pairs(times, rates, exposures, origin, fps, args.pairs, args.delta_frames)
    print(json.dumps({"selected_frames": pairs, "exposure_origin": origin, "fps": fps}), flush=True)
    measured = []
    began = time.time()
    for pair_index, (first, second, magnitude) in enumerate(pairs):
        row = dict(frame_a=first, frame_b=second, pts_a=first/fps, pts_b=second/fps,
                   capture_a=float(exposures[origin + first]), capture_b=float(exposures[origin + second]),
                   capture_start_a=float(capture_times[origin+first]), capture_start_b=float(capture_times[origin+second]),
                   gyro_rotation_deg=float(magnitude), tracks=[])
        for stream in range(2):
            a = decode(args.source, args.ffmpeg, stream, first, fps, args.size, args.output, cv2)
            b = decode(args.source, args.ffmpeg, stream, second, fps, args.size, args.output, cv2)
            # Actual tag80=1: stream1 is calibration lens0; stream0 is calibration lens1.
            lens = 1 - stream
            rotation, metrics = estimate_visual(a, b, models[lens], args.size, cv2, pair_index*2+stream)
            track = dict(stream=stream, assumed_calibration_lens=lens, **metrics)
            if rotation is not None:
                track["lens_camera_rotation"] = rotation.tolist()
                body = models[lens]["pose"].T @ rotation @ models[lens]["pose"]
                track["body_camera_rotation"] = body.tolist()
            row["tracks"].append(track)
        measured.append(row)
        print(json.dumps({"pair": pair_index, "seconds": row["pts_a"], "gyro_deg": magnitude,
                          "tracks": [{k:v for k,v in t.items() if "rotation" not in k} for t in row["tracks"]]}), flush=True)
    scores = []
    observations = [(row, track) for row in measured for track in row["tracks"] if "body_camera_rotation" in track]
    for label, axes in proper_maps():
        errors = []
        for row, track in observations:
            sensor = integrated_rotation(times, rates, row["capture_a"], row["capture_b"])
            expected = axes @ sensor @ axes.T
            observed = np.array(track["body_camera_rotation"])
            errors.append(np.rad2deg(np.linalg.norm(Rotation.from_matrix(observed.T @ expected).as_rotvec())))
        scores.append(dict(axes=label, median_error_deg=float(np.median(errors)) if errors else None,
                           mean_error_deg=float(np.mean(errors)) if errors else None, errors_deg=errors))
    scores.sort(key=lambda row: row["median_error_deg"] if row["median_error_deg"] is not None else 1e9)
    per_lens_rankings = {}
    for stream in range(2):
        indices = [i for i, (_, track) in enumerate(observations) if track["stream"] == stream]
        rows = [dict(axes=score["axes"], observations=len(indices),
                     median_error_deg=float(np.median([score["errors_deg"][i] for i in indices])),
                     mean_error_deg=float(np.mean([score["errors_deg"][i] for i in indices])))
                for score in scores] if indices else []
        per_lens_rankings[f"stream{stream}"] = sorted(rows, key=lambda row:row["median_error_deg"])
    leave_one_pair_out = []
    for excluded in range(len(measured)):
        indices = [i for i, (row, _) in enumerate(observations) if row is not measured[excluded]]
        best = min(scores, key=lambda row:np.median([row["errors_deg"][i] for i in indices]))
        leave_one_pair_out.append(dict(excluded_pair=excluded, best_axes=best["axes"]))
    vectors = [Rotation.from_matrix(np.array(t["body_camera_rotation"])).as_rotvec() for _, t in observations]
    excitation = np.linalg.svd(np.array(vectors), compute_uv=False).tolist() if vectors else []
    timing = []
    if observations:
        best_axes = dict(proper_maps())[scores[0]["axes"]]
        for offset in np.arange(-.04, .0401, .005):
            errors = []
            for row, track in observations:
                sensor = integrated_rotation(times, rates, row["capture_a"]+offset, row["capture_b"]+offset)
                expected = best_axes @ sensor @ best_axes.T
                errors.append(np.rad2deg(np.linalg.norm(Rotation.from_matrix(np.array(track["body_camera_rotation"]).T @ expected).as_rotvec())))
            timing.append(dict(offset_seconds=float(offset), median_error_deg=float(np.median(errors)), mean_error_deg=float(np.mean(errors)),
                               per_stream_median_deg={str(stream):float(np.median([error for error, (_, track) in zip(errors, observations)
                                                                                if track["stream"] == stream])) for stream in range(2)}))
    clocks = []
    if observations:
        for name in ["exposure_index_midpoint", "exposure_index_start", "video_pts_plus_half_shutter", "video_pts"]:
            errors = []
            for row, track in observations:
                if name == "exposure_index_midpoint":
                    start, end = row["capture_a"], row["capture_b"]
                elif name == "exposure_index_start":
                    start, end = row["capture_start_a"], row["capture_start_b"]
                elif name == "video_pts_plus_half_shutter":
                    start = row["pts_a"] + row["capture_a"] - row["capture_start_a"]
                    end = row["pts_b"] + row["capture_b"] - row["capture_start_b"]
                else:
                    start, end = row["pts_a"], row["pts_b"]
                sensor = integrated_rotation(times, rates, start, end)
                expected = best_axes @ sensor @ best_axes.T
                errors.append(np.rad2deg(np.linalg.norm(Rotation.from_matrix(np.array(track["body_camera_rotation"]).T @ expected).as_rotvec())))
            clocks.append(dict(clock=name, median_error_deg=float(np.median(errors)), mean_error_deg=float(np.mean(errors))))
    import scipy
    version = subprocess.run([str(args.ffmpeg), "-version"], capture_output=True, check=True).stdout.decode(errors="replace").splitlines()[0]
    result = dict(tool="validate_x4_visual_motion.py", source_name=args.source.name,
                  tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), command_argv=sys.argv,
                  python=sys.version, opencv=cv2.__version__, numpy=np.__version__, scipy=scipy.__version__, ffmpeg=version,
                  analytic_self_test=self_test, native_fps=fps, source_size=args.source.stat().st_size,
                  info_sha256=meta["info_sha256"], crop_side=args.crop_side or 5760,
                  calibration=f"exact V3 coefficients, centered{args.crop_side or 5760}crop hypothesis, source lens poses",
                  track_order="metadata80=1, actualstream1→lens0, actualstream0→lens1",
                  integration="raw gyro only, interval-start rate, measured1.6ms offset already subtracted; exposure-index midpoint",
                  accepted_observations=len(observations), rotation_excitation_singular_values_rad=excitation,
                  candidate_axes=scores, per_lens_rankings=per_lens_rankings, leave_one_pair_out=leave_one_pair_out,
                  clock_comparisons=clocks, timing_scan=timing, pairs=measured, elapsed_seconds=time.time()-began,
                  limitations=["Research result does not automatically verify app flags", "Pure-rotation fit is biased by translation/parallax/moving subjects",
                               "Crop and lens poses remain assumptions", "Track-order/body-frame changes can be absorbed by another signed-axis mapping",
                               "Only central75deg rays, source-specific observations, no independent reference footage"])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(args.report), "accepted": len(observations), "top_axes": scores[:4],
                      "timing_best": min(timing, key=lambda v:v["median_error_deg"]) if timing else None}), flush=True)


if __name__ == "__main__":
    main()
