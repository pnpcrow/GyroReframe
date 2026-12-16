"""Compare saved camera motion on a shared source-time grid; no app/GPU needed.

Example: python research/tools/validate_tracking_motion.py --before OLD.gyro
  --after NEW.gyro --output test-output/smooth-validation/analysis/compare.json
Native JSON defaults to the same basename. Metrics describe saved view-control
motion, not image optical flow or sensor motion. Native target errors are evaluated
only at actual evidence timestamps, never by extrapolating a frozen target.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path

from tracking_camera_path import CameraPath, interpolation_self_test

EPS = 1e-7
MIN_REVERSAL_SPEED = 1.0
Vector = tuple[float, float, float]


def canonical(path: Path) -> str:
    value = str(path.resolve())
    if os.name == "nt":
        if value.startswith("\\\\?\\UNC\\"):
            value = "\\\\" + value[8:]
        elif value.startswith("\\\\?\\"):
            value = value[4:]
    return os.path.normcase(value)


def read(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def cross(a: Vector, b: Vector) -> Vector:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a: Vector) -> float:
    return math.sqrt(dot(a, a))


def unit(a: Vector) -> Vector:
    length = norm(a)
    if not math.isfinite(length) or length <= 1e-15:
        raise ValueError("Invalid zero/nonfinite ray")
    return tuple(x / length for x in a)


def angle(a: Vector, b: Vector) -> float:
    return math.degrees(math.atan2(norm(cross(a, b)), max(-1.0, min(1.0, dot(a, b)))))


def rotate_view(view: dict, ray: Vector = (0.0, 0.0, 1.0)) -> Vector:
    # Independently reproduce Ry(yaw) Rx(-pitch) Rz(roll).
    yaw, pitch, roll = (math.radians(view[key]) for key in ("yaw", "pitch", "roll"))
    x, y, z = ray
    x, y = math.cos(roll) * x - math.sin(roll) * y, math.sin(roll) * x + math.cos(roll) * y
    y, z = math.cos(pitch) * y + math.sin(pitch) * z, -math.sin(pitch) * y + math.cos(pitch) * z
    return unit((math.cos(yaw) * x + math.sin(yaw) * z, y, -math.sin(yaw) * x + math.cos(yaw) * z))


def rotate_quaternion(values: list[float], ray: Vector) -> Vector:
    length = math.sqrt(sum(value * value for value in values))
    if len(values) != 4 or not math.isfinite(length) or length < 1e-12:
        raise ValueError("Invalid native compensation")
    x, y, z, w = [value / length for value in values]
    uv = cross((x, y, z), ray)
    uuv = cross((x, y, z), uv)
    return unit(tuple(ray[i] + 2 * (w * uv[i] + uuv[i]) for i in range(3)))


class SavedPath:
    def __init__(self, path: Path, native_path: Path | None):
        self.path = path.resolve()
        self.project = read(path)
        self.keys = sorted(self.project.get("keyframes", []), key=lambda key: key["time"])
        if not self.keys:
            raise ValueError(f"No camera keys: {path}")
        self.key_times = [key["time"] for key in self.keys]
        self.camera_path = CameraPath(self.keys)
        if any(not math.isfinite(time) for time in self.key_times):
            raise ValueError("Nonfinite camera time")
        if any(b <= a for a, b in zip(self.key_times, self.key_times[1:])):
            raise ValueError("Duplicate/nonmonotonic camera keys")
        if any(
            not math.isfinite(key["view"][name])
            for key in self.keys
            for name in ("yaw", "pitch", "roll", "fov")
        ):
            raise ValueError("Nonfinite camera controls")
        self.trim = (float(self.project["trim_start"]), float(self.project["trim_end"]))
        self.native_path = native_path.resolve() if native_path and native_path.is_file() else None
        self.native = read(self.native_path) if self.native_path else None
        if self.native:
            recorded_project = self.native.get("saved_project")
            if recorded_project and canonical(
                self.native_path.parent / recorded_project
            ) != canonical(self.path):
                raise ValueError(
                    f"Native report names a different saved project: {recorded_project}"
                )
            recorded_source = self.native.get("source")
            if (
                recorded_source
                and canonical(self.native_path.parent / recorded_source) != self.source()["path"]
            ):
                raise ValueError("Native report and project source disagree")
        native_times = [
            float(row["time"])
            for row in (self.native or {}).get("observations", [])
            if math.isfinite(float(row.get("time", math.nan)))
        ]
        if native_times:
            self.active = (
                max(self.trim[0], min(native_times)),
                min(self.trim[1], max(native_times)),
            )
            self.range_basis = "native accepted ObjectUpdate timestamps; conservative model-evidence extent, not every UI frame"
            loss = self.native.get("expected_terminal_loss") or {}
            if (
                loss.get("stopped_recording_and_playback")
                and loss.get("last_confirmed_picture_time") is not None
            ):
                self.active = (
                    self.active[0],
                    min(self.active[1], loss["last_confirmed_picture_time"]),
                )
                self.range_basis = "terminal loss rolled back to native last-confirmed displayed picture; uncommitted search excluded"
        else:
            self.active = (
                max(self.trim[0], self.key_times[0]),
                min(self.trim[1], self.key_times[-1]),
            )
            self.range_basis = "key extent only; unverified because native observations are absent (may include pre-existing future keys)"

    def view(self, time: float) -> dict:
        return self.camera_path.view(time)

    def mode(self, time: float) -> str:
        mode = self.project.get("stabilization", "Off")
        for key in sorted(
            self.project.get("stabilization_keyframes", []), key=lambda key: key["time"]
        ):
            if key["time"] <= time:
                mode = key["mode"]
        return mode

    def source(self) -> dict:
        source = self.project.get("source") or {}

        def resolve(name):
            return canonical(self.path.parent / source[name]) if source.get(name) else None

        return {
            "path": resolve("path"),
            "second_path": resolve("second_path"),
            "layout": source.get("layout"),
        }

    def evidence(self) -> list[dict]:
        return [
            row
            for row in (self.native or {}).get("composition_samples", [])
            if row.get("confirmed")
            and len(row.get("target", [])) == 3
            and len(row.get("compensation_xyzw", [])) == 4
        ]

    def describe(self) -> dict:
        last_key = self.key_times[-1]
        return {
            "project": str(self.path),
            "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "native": str(self.native_path) if self.native_path else None,
            "native_ok": (self.native or {}).get("ok"),
            "source": self.source(),
            "trim": list(self.trim),
            "key_extent": [self.key_times[0], last_key],
            "evidence_extent": list(self.active),
            "evidence_basis": self.range_basis,
            "unobserved_trim_tail_seconds": max(0.0, self.trim[1] - self.active[1]),
            "constant_after_last_key_seconds": max(0.0, self.trim[1] - max(self.trim[0], last_key)),
        }


def stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "max": None, "mean": None, "rms": None, "p95": None}
    ordered = sorted(values)
    return {
        "count": len(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "rms": math.sqrt(sum(value * value for value in values) / len(values)),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def grid(start: float, end: float, fps: float) -> list[float]:
    first, last = math.ceil((start - EPS) * fps), math.floor((end + EPS) * fps)
    if last - first > 200_000:
        raise ValueError("Too many sample frames; choose --start/--end or a lower --fps")
    return [index / fps for index in range(first, last + 1)]


def motion(track: SavedPath, window: tuple[float, float], fps: float) -> dict:
    start, end = window
    # trim_end is exclusive; observed last model/key timestamps are inclusive.
    times = [time for time in grid(start, end, fps) if time < track.trim[1] - EPS]
    rays = [rotate_view(track.view(time)) for time in times]
    distances, velocities, accelerations, turns = [], [], [], []
    for index in range(1, len(times)):
        delta = angle(rays[index - 1], rays[index])
        axis = cross(rays[index - 1], rays[index])
        length = norm(axis)
        if length <= 1e-12 and delta > 90:
            # Antipodal endpoints do not identify a unique rotation axis. Keep
            # the true 180-degree step/speed, using a deterministic perpendicular for
            # the otherwise ambiguous acceleration diagnostic.
            basis = min(
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                key=lambda basis: abs(dot(rays[index - 1], basis)),
            )
            axis = cross(rays[index - 1], basis)
            length = norm(axis)
        velocity = (
            tuple(value / length * delta * fps for value in axis)
            if length > 1e-12
            else (0.0, 0.0, 0.0)
        )
        distances.append(delta)
        velocities.append(velocity)
        if len(velocities) > 1:
            previous = velocities[-2]
            accelerations.append(norm(tuple((velocity[j] - previous[j]) * fps for j in range(3))))
            if min(norm(previous), norm(velocity)) >= MIN_REVERSAL_SPEED:
                turn = angle(unit(previous), unit(velocity))
                if turn >= 120:
                    turns.append({"time": times[index - 1], "turn_degrees": turn})
    speeds = [norm(velocity) for velocity in velocities]
    peak = max(range(len(distances)), key=distances.__getitem__) if distances else None
    # Skip holds for a second reversal measure, but don't join unrelated motion
    # separated by more than one second of video.
    moving = [
        (times[i + 1], velocity)
        for i, velocity in enumerate(velocities)
        if norm(velocity) >= MIN_REVERSAL_SPEED
    ]
    separated = [
        {"time": b[0], "turn_degrees": angle(unit(a[1]), unit(b[1]))}
        for a, b in itertools.pairwise(moving)
        if b[0] - a[0] <= 1.0 + EPS and angle(unit(a[1]), unit(b[1])) >= 120
    ]
    return {
        "requested_window": list(window),
        "sampled_window": [times[0], times[-1]] if times else None,
        "frames": len(times),
        "duration": (times[-1] - times[0]) if len(times) > 1 else 0.0,
        "travel_degrees": sum(distances),
        "frame_step_degrees": stats(distances),
        "speed_degrees_per_second": stats(speeds),
        "acceleration_degrees_per_second2": stats(accelerations),
        "peak_step_interval": [times[peak], times[peak + 1]] if peak is not None else None,
        "adjacent_frame_reversals": turns[:100],
        "adjacent_frame_reversal_count": len(turns),
        "successive_moving_reversals": separated[:100],
        "successive_moving_reversal_count": len(separated),
        "antipodal_steps": sum(value > 179.999999 for value in distances),
    }


def target_error(track: SavedPath, evidence: dict) -> dict:
    time = float(evidence["time"])
    view = track.view(time)
    goal = evidence.get("requested", [0.5, 0.5])
    aspect = float(
        evidence.get("aspect", track.project["export"]["width"] / track.project["export"]["height"])
    )
    tangent = math.tan(math.radians(view["fov"]) * 0.5)
    requested = unit(((2 * goal[0] - 1) * tangent, (1 - 2 * goal[1]) * tangent / aspect, 1.0))
    target = unit(tuple(evidence["target"]))
    world_requested = rotate_quaternion(evidence["compensation_xyzw"], rotate_view(view, requested))
    world_center = rotate_quaternion(evidence["compensation_xyzw"], rotate_view(view))
    return {
        "time": time,
        "requested": goal,
        "view": view,
        "requested_ray_error_degrees": angle(world_requested, target),
        "center_to_target_degrees": angle(world_center, target),
    }


def target_window(track: SavedPath, window: tuple[float, float]) -> dict:
    samples = sorted(
        [row for row in track.evidence() if window[0] - EPS <= row["time"] <= window[1] + EPS],
        key=lambda row: row["time"],
    )
    errors = [target_error(track, row) for row in samples]
    last = errors[-1] if errors else None
    return {
        "samples": errors,
        "requested_ray_error_degrees": stats(
            [row["requested_ray_error_degrees"] for row in errors]
        ),
        "window_end": window[1],
        "latest_observed_target_error": last,
        "latest_observation_age_seconds": window[1] - last["time"] if last else None,
        "exact_endpoint_observation": bool(last and abs(window[1] - last["time"]) < EPS),
        "limitation": "No target extrapolation; latest error was evaluated at its own evidence timestamp, not silently at window end",
    }


def clip(
    window: tuple[float, float], start: float | None, end: float | None
) -> tuple[float, float]:
    return max(window[0], start if start is not None else window[0]), min(
        window[1], end if end is not None else window[1]
    )


def analyze(track: SavedPath, fps: float, start: float | None, end: float | None) -> dict:
    active = clip(track.active, start, end)
    recoveries = sorted(
        {
            row["time"]
            for row in (track.native or {}).get("observations", [])
            if row.get("fresh") and row.get("state") == "Recovered"
        }
    )
    return {
        "metadata": track.describe(),
        "whole_trim": motion(track, clip(track.trim, start, end), fps),
        "observed_extent": motion(track, active, fps),
        "target_errors": target_window(track, active),
        "recovery_windows": [
            {
                "recovered_at": time,
                "motion": motion(
                    track, (max(active[0], time - 0.5), min(active[1], time + 1.0)), fps
                ),
                "target_errors": target_window(track, (time, min(active[1], time + 1.0))),
            }
            for time in recoveries
            if active[0] - EPS <= time <= active[1] + EPS
        ],
    }


def compare(
    before: SavedPath, after: SavedPath, fps: float, start: float | None, end: float | None
) -> dict:
    if before.source() != after.source():
        raise ValueError("Different source paths/layout: motion is not a same-input comparison")
    common = clip(
        (max(before.active[0], after.active[0]), min(before.active[1], after.active[1])), start, end
    )
    if common[1] - common[0] < 2 / fps:
        raise ValueError("No common observed interval of at least three frames")
    before_motion, after_motion = motion(before, common, fps), motion(after, common, fps)
    pairs = []
    for left in before.evidence():
        if not common[0] - EPS <= left["time"] <= common[1] + EPS:
            continue
        right = next(
            (row for row in after.evidence() if abs(row["time"] - left["time"]) < EPS), None
        )
        if right:
            pairs.append(
                {
                    "time": left["time"],
                    "target_reference_disagreement_degrees": angle(
                        unit(tuple(left["target"])), unit(tuple(right["target"]))
                    ),
                    "before_using_before_target": target_error(before, left),
                    "after_using_before_target": target_error(after, left),
                    "before_using_after_target": target_error(before, right),
                    "after_using_after_target": target_error(after, right),
                }
            )
    mode_mismatches = [time for time in grid(*common, fps) if before.mode(time) != after.mode(time)]
    controls = [(before.view(time), after.view(time)) for time in grid(*common, fps)]
    return {
        "common_observed_window": list(common),
        "fps": fps,
        "before": before_motion,
        "after": after_motion,
        "deltas_after_minus_before": {
            name: after_motion[name]["max"] - before_motion[name]["max"]
            for name in (
                "frame_step_degrees",
                "speed_degrees_per_second",
                "acceleration_degrees_per_second2",
            )
        },
        "before_target_errors": target_window(before, common),
        "after_target_errors": target_window(after, common),
        "shared_native_target_timestamps": pairs,
        "stabilization_mode_mismatch_times": mode_mismatches[:100],
        "control_differences": {
            "max_fov_degrees": max(abs(a["fov"] - b["fov"]) for a, b in controls),
            "max_roll_degrees": max(
                abs((a["roll"] - b["roll"] + 180) % 360 - 180) for a, b in controls
            ),
            "same_imu_offset": before.project.get("imu_offset_seconds")
            == after.project.get("imu_offset_seconds"),
            "same_calibration": before.project.get("calibration")
            == after.project.get("calibration"),
            "shared_samples_with_different_requested_position": sum(
                left.get("requested") != right.get("requested")
                for left in before.evidence()
                for right in after.evidence()
                if abs(left["time"] - right["time"]) < EPS
            ),
        },
        "warning": "Target references are model estimates, not ground truth. Cross-reference errors expose changed targets; different requested framing/FOV/modes can invalidate a quality comparison.",
    }


def self_test() -> None:
    interpolation_self_test()
    assert (
        abs(
            angle(
                rotate_view({"yaw": 179, "pitch": 0, "roll": 0}),
                rotate_view({"yaw": -179, "pitch": 0, "roll": 0}),
            )
            - 2
        )
        < 1e-10
    )
    assert (
        angle(
            rotate_view({"yaw": 0, "pitch": 90, "roll": 0}),
            rotate_view({"yaw": 180, "pitch": 90, "roll": 0}),
        )
        < 1e-10
    )
    expected = rotate_view({"yaw": 0, "pitch": 0, "roll": 0}, unit((-0.5, 0, 1)))
    assert abs(angle((0.0, 0.0, 1.0), expected) - math.degrees(math.atan(0.5))) < 1e-10
    assert angle(rotate_quaternion([0, 0, 0, 1], expected), expected) < 1e-10

    class Linear:
        trim = (0.0, 3.0)

        def view(self, time):
            return {"yaw": 10 * time, "pitch": 0.0, "roll": 0.0}

    result = motion(Linear(), (0.0, 2.0), 1.0)
    assert abs(result["speed_degrees_per_second"]["max"] - 10) < 1e-10
    assert result["acceleration_degrees_per_second2"]["max"] < 1e-10

    class Bounce(Linear):
        def view(self, time):
            return {"yaw": 10 * (1 - abs(time - 1)), "pitch": 0.0, "roll": 0.0}

    result = motion(Bounce(), (0.0, 2.0), 1.0)
    assert result["adjacent_frame_reversal_count"] == 1
    assert abs(result["acceleration_degrees_per_second2"]["max"] - 20) < 1e-10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--before-native", type=Path)
    parser.add_argument("--after-native", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    args = parser.parse_args()
    self_test()
    before = SavedPath(args.before, args.before_native or args.before.with_suffix(".json"))
    after = SavedPath(args.after, args.after_native or args.after.with_suffix(".json"))
    fps = args.fps or min(
        float(before.project["source"]["fps"]), float(after.project["source"]["fps"])
    )
    if not math.isfinite(fps) or not 1 <= fps <= 240:
        raise ValueError("--fps must be finite and in the range 1 to 240")
    if any(value is not None and not math.isfinite(value) for value in (args.start, args.end)):
        raise ValueError("Nonfinite --start/--end")
    if args.start is not None and args.end is not None and args.end <= args.start:
        raise ValueError("--end must follow --start")
    result = {
        "metric_basis": "Unit camera-center ray from saved Ry(yaw)Rx(-pitch)Rz(roll) in the compensated view-control frame; not image optical flow or raw sensor motion",
        "interpolation": "Monotone Hermite yaw/pitch only between two smooth_follow keys; harmonic slopes require follow neighbors. Other channels/pairs retain smoothstep; shortest yaw/roll; last-key hold preserved",
        "reversal_definition": {
            "minimum_speed_deg_s": MIN_REVERSAL_SPEED,
            "turn_degrees": 120,
            "maximum_hold_gap_seconds": 1,
        },
        "before": analyze(before, fps, args.start, args.end),
        "after": analyze(after, fps, args.start, args.end),
        "common": compare(before, after, fps, args.start, args.end),
        "limitations": [
            "No smoothness pass/fail threshold: lower motion is useful only if endpoint target error and tracking duration stay acceptable.",
            "Missing native evidence leaves target errors unavailable; fixed post-recording tails are included only in the separately named whole_trim metric.",
            "Original X4 INSV paths are accepted without decoding; target errors require native per-frame compensation. No compensation is guessed from stored mode names.",
            "Center-ray metrics exclude roll-only changes and FOV zoom; those controls remain visible in target-error evidence views.",
        ],
    }
    output = args.output.resolve()
    protected = {canonical(before.path), canonical(after.path)}
    for track in (before, after):
        if track.native_path:
            protected.add(canonical(track.native_path))
        protected.update(
            value for name, value in track.source().items() if name != "layout" and value
        )
    if canonical(output) in protected:
        raise ValueError("Diagnostic output must not overwrite an input")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "output": str(output),
                "common_window": result["common"]["common_observed_window"],
                "before_max_step": result["common"]["before"]["frame_step_degrees"]["max"],
                "after_max_step": result["common"]["after"]["frame_step_degrees"]["max"],
                "before_reversals": result["common"]["before"]["successive_moving_reversal_count"],
                "after_reversals": result["common"]["after"]["successive_moving_reversal_count"],
            }
        )
    )


if __name__ == "__main__":
    main()
