"""Controlled real-X4 ERP reentry cases; never alter input, never inject detections."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
FPS, WIDTH, HEIGHT = 12, 1440, 720
CASES = [
    {
        "name": "right30",
        "longitude": 30,
        "brightness": 1.0,
        "blur": 0.0,
        "partial": False,
        "loss": False,
    },
    {
        "name": "left25_dim",
        "longitude": -25,
        "brightness": 0.65,
        "blur": 0.0,
        "partial": False,
        "loss": False,
    },
    {
        "name": "right35_partial_blur",
        "longitude": 35,
        "brightness": 0.85,
        "blur": 0.8,
        "partial": True,
        "loss": False,
    },
    {
        "name": "outside100",
        "longitude": 100,
        "brightness": 1.0,
        "blur": 0.0,
        "partial": False,
        "loss": True,
    },
]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature(path: Path) -> dict:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "sha256": sha(path),
    }


def write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def analyze_report(detail: dict, case: dict) -> dict:
    """Check actual recovered rays and persisted angles without running the app.

    The angular check is a coarse diagnostic: the person also moves naturally
    between the last pre-mask frame and reentry. It is not identity ground truth.
    """
    observations = detail.get("observations", [])
    confirmed = [
        row
        for row in observations
        if row.get("fresh") and row.get("target") and row.get("state") in ("Following", "Recovered")
    ]
    before = [row for row in confirmed if row["time"] < 0.8]
    recovered = next(
        (row for row in confirmed if row["time"] >= 20 / FPS and row["state"] == "Recovered"), None
    )
    direction = None
    if before and recovered:
        reference = before[-1]
        expected = {
            "yaw": reference["target"]["yaw"] + case["longitude"],
            "pitch": reference["target"]["pitch"],
        }

        def ray(target: dict) -> tuple[float, float, float]:
            yaw, pitch = math.radians(target["yaw"]), math.radians(target["pitch"])
            return math.cos(pitch) * math.sin(yaw), math.sin(pitch), math.cos(pitch) * math.cos(yaw)

        expected_ray = ray(expected)
        samples = []
        for row in [item for item in confirmed if item["time"] >= recovered["time"]][:3]:
            dot = sum(a * b for a, b in zip(ray(row["target"]), expected_ray))
            samples.append(
                {
                    "time": row["time"],
                    "target": row["target"],
                    "signed_longitude_delta_deg": (
                        row["target"]["yaw"] - reference["target"]["yaw"] + 180
                    )
                    % 360
                    - 180,
                    "angular_error_from_rebased_reference_deg": math.degrees(
                        math.acos(max(-1.0, min(1.0, dot)))
                    ),
                }
            )
        errors = sorted(item["angular_error_from_rebased_reference_deg"] for item in samples)
        direction = {
            "reference_time": reference["time"],
            "reference": reference["target"],
            "known_longitude_shift_deg": case["longitude"],
            "expected_rebased_reference": expected,
            "samples": samples,
            "median_angular_error_deg": errors[len(errors) // 2],
            "consistent": len(samples) >= 3
            and errors[len(errors) // 2] <= 10
            and max(errors) <= 15,
            "criterion": "3fresh accepted after recovery; median angular error<=10deg and max<=15deg against last pre-mask model ray plus known ERP longitude shift; coarse direction only",
        }

    saved_name = detail.get("saved_project")
    saved = Path(saved_name) if saved_name else None
    checks = []
    if saved and saved.is_file():
        project = json.loads(saved.read_text(encoding="utf-8"))
        for sample in detail.get("composition_samples", []):
            if not sample.get("confirmed"):
                continue
            same_time = [
                key for key in project["keyframes"] if abs(key["time"] - sample["time"]) < 1e-7
            ]
            exact = any(
                all(
                    abs((key["view"][name] - sample["view"][name] + 180) % 360 - 180) < 1e-6
                    if name in ("yaw", "roll")
                    else abs(key["view"][name] - sample["view"][name]) < 1e-6
                    for name in ("yaw", "pitch", "roll", "fov")
                )
                for key in same_time
            )
            mode = project["stabilization"]
            for key in sorted(
                project.get("stabilization_keyframes", []), key=lambda item: item["time"]
            ):
                if key["time"] <= sample["time"] + 1e-9:
                    mode = key["mode"]
            checks.append(
                {
                    "time": sample["time"],
                    "angles_match": exact,
                    "stabilization_matches": mode == sample["stabilization"],
                }
            )
    persisted_ok = bool(checks) and all(
        row["angles_match"] and row["stabilization_matches"] for row in checks
    )
    replay_ok = (
        detail.get("project_roundtrip") is True
        and detail.get("replayed_original_frame_matches", 0) >= 3
        and detail.get("replayed_committed_hold") is True
        and detail.get("replayed_after_recovery") is True
    )
    loss = detail.get("expected_terminal_loss") or {}
    negative_ok = (
        case["loss"]
        and detail.get("ok") is True
        and not any(row.get("state") == "Recovered" for row in confirmed)
        and detail.get("project_roundtrip") is True
        and all(
            loss.get(name) is True
            for name in (
                "stopped_recording_and_playback",
                "future_camera_and_mode_keys_preserved",
                "provisional_tail_not_committed",
                "original_files_unchanged",
                "stable_after750ms",
            )
        )
    )
    return {
        "direction": direction,
        "recording_pause": detail.get("recording_pause_observed"),
        "recording_resumed": detail.get("recording_resumed"),
        "saved_project_exists": bool(saved and saved.is_file()),
        "saved_samples": checks,
        "saved_angles_and_mode_match": persisted_ok,
        "saved_replay_verified": replay_ok,
        "negative_workflow_verified": negative_ok,
        "recovered_workflow_verified": (
            not case["loss"]
            and detail.get("ok") is True
            and bool(direction and direction["consistent"])
            and persisted_ok
            and replay_ok
            and detail.get("recording_pause_observed") is True
            and detail.get("recording_resumed") is True
        ),
    }


def run(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        args, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True, **kwargs
    )


def generate(source: Path, project: Path, output: Path, ffmpeg: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists() or any(
        (output / (case["name"] + ".mkv")).exists() for case in CASES
    ):
        raise RuntimeError("Refusing to replace existing generated fixtures")
    before = signature(source)
    project_before = signature(project)
    decoded = run(
        [
            str(ffmpeg),
            "-v",
            "error",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
    ).stdout
    frames = np.frombuffer(decoded, np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    if len(frames) != 60:
        raise RuntimeError(f"Expected60frames, got{len(frames)}")
    assert all(np.all(frames[index] == 128) == (10 <= index < 20) for index in range(60))
    basis = json.loads(project.read_text(encoding="utf-8"))
    assert basis["source"]["layout"] == "Equirectangular" and basis["stabilization"] == "Off"
    manifest = {
        "created_date": "2026-12-16",
        "source": before,
        "project_source": project_before,
        "provenance": "User X4 79..84s -> baked Standard/Horizon1440x720 ERP; existing fixture. No synthesized detection/embedding.",
        "limitation": "Controlled whole-ERP longitude rebase after full gray occlusion, not independently moving/segmented person and not a natural-occlusion or IMU benchmark.",
        "fps": FPS,
        "size": [WIDTH, HEIGHT],
        "gray_frames": [10, 19],
        "first_reentry_frame": 20,
        "first_reentry_time": 20 / FPS,
        "cases": [],
    }
    tile = Image.new("RGB", (480 * len(CASES), 240 * 2))
    for case_index, case in enumerate(CASES):
        path = output / (case["name"] + ".mkv")
        count = 96 if case["loss"] else 60
        command = [
            str(ffmpeg),
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            "apad",
            "-t",
            str(count / FPS),
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-pix_fmt",
            "gbrp",
            "-c:a",
            "pcm_s16le",
            str(path),
        ]
        encoder = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert encoder.stdin is not None
        roll = round(WIDTH * case["longitude"] / 360)
        mask = None
        for index in range(count):
            pixels = frames[min(index, 59)]
            if index >= 20:
                pixels = np.roll(pixels, roll, axis=1).copy()
                if case["brightness"] != 1:
                    pixels = np.clip(
                        np.rint(pixels.astype(np.float32) * case["brightness"]), 0, 255
                    ).astype(np.uint8)
                if case["blur"]:
                    pixels = np.asarray(
                        Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(case["blur"]))
                    ).copy()
                if case["partial"]:
                    # A narrow foreground strip over the left side of the clicked
                    # person's approximate ROI; geometry is fixed, not detector-fed.
                    center = round((0.47 + case["longitude"] / 360) * WIDTH) % WIDTH
                    mask = [center - 48, round(0.65 * HEIGHT), center - 24, round(0.84 * HEIGHT)]
                    pixels[mask[1] : mask[3], mask[0] : mask[2]] = [92, 93, 94]
            encoder.stdin.write(pixels.tobytes())
            if index in (0, 20):
                preview = Image.fromarray(pixels).resize((480, 240))
                ImageDraw.Draw(preview).text((8, 8), f"{case['name']} frame{index}", fill="white")
                tile.paste(preview, (480 * case_index, 0 if index == 0 else 240))
        encoder.stdin.close()
        diagnostic = encoder.stderr.read() if encoder.stderr else b""
        if encoder.wait() != 0:
            raise RuntimeError(diagnostic.decode(errors="replace"))
        out_project = json.loads(json.dumps(basis))
        out_project["source"].update(path=path.name, duration=count / FPS)
        out_project["trim_end"] = count / FPS
        if case["loss"]:
            out_project["keyframes"].append(
                {"time": 7.0, "view": {"yaw": 133.0, "pitch": 14.0, "roll": 17.0, "fov": 107.0}}
            )
            out_project["stabilization_keyframes"] = [{"time": 7.0, "mode": "Lock"}]
        write_new(path.with_suffix(".gyro"), out_project)
        latitude = math.radians((0.5 - 0.72) * 180)
        approximate_displacement = math.degrees(
            math.acos(
                max(
                    -1.0,
                    min(
                        1.0,
                        math.sin(latitude) ** 2
                        + math.cos(latitude) ** 2 * math.cos(math.radians(case["longitude"])),
                    ),
                )
            )
        )
        row = dict(
            **case,
            path=str(path.resolve()),
            project=str(path.with_suffix(".gyro").resolve()),
            frames=count,
            duration=count / FPS,
            pixel_roll=roll,
            approximate_clicked_ray_displacement_deg=approximate_displacement,
            partial_strip_xyxy=mask,
            sha256=sha(path),
            padded_after_original_last_frame=case["loss"],
        )
        manifest["cases"].append(row)
    assert before == signature(source) and project_before == signature(project), (
        "Original input changed"
    )
    manifest["original_inputs_unchanged"] = True
    tile.save(output / "contact.png")
    write_new(output / "manifest.json", manifest)
    return manifest


def compare(
    exe: Path, output: Path, label: str, timeout: float, only: list[str] | None, trace: bool
) -> dict:
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    summary = {"label": label, "exe": signature(exe), "results": []}
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("GYROREFRAME_OBJECT_") or key in (
            "GYROREFRAME_INFERENCE_EP",
            "ORT_DYLIB_PATH",
        ):
            env.pop(key)
    env.update(
        GYROREFRAME_OBJECT_PICK_SURROUND="1",
        GYROREFRAME_OBJECT_CLICK="0.47,0.72",
        GYROREFRAME_OBJECT_POSITION="0.25,0.5",
    )
    for case in manifest["cases"]:
        if only and case["name"] not in only:
            continue
        report = output / (label + "-" + case["name"] + ".json")
        log = report.with_suffix(".log")
        if report.exists() or log.exists():
            raise RuntimeError(f"Refusing to replace comparison result{report}")
        case_env = env.copy()
        if trace:
            trace_directory = output / ("trace-" + case["name"])
            if trace_directory.exists():
                trace_directory = output / ("trace-" + label + "-" + case["name"])
            trace_directory.mkdir(exist_ok=False)
            case_env["GYROREFRAME_OBJECT_TRACE_DIR"] = str(trace_directory.resolve())
        if case["loss"]:
            case_env["GYROREFRAME_OBJECT_EXPECT_LOSS"] = "1"
        started = time.monotonic()
        with log.open("x", encoding="utf-8") as stream:
            child = subprocess.Popen(
                [str(exe.resolve()), "object-smoke", case["project"], str(report.resolve())],
                cwd=output,
                env=case_env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                code = child.wait(timeout=timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                code, timed_out = None, True
        detail = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
        states = detail.get("observations", [])
        result = {
            "case": case["name"],
            "exit_code": code,
            "timed_out": timed_out,
            "wall_seconds": time.monotonic() - started,
            "ok": detail.get("ok", False),
            "error": detail.get("error"),
            "recovered_at": detail.get("recovered_at"),
            "pause": detail.get("recording_pause_observed"),
            "resumed": detail.get("recording_resumed"),
            "roundtrip": detail.get("project_roundtrip"),
            "replay_matches": detail.get("replayed_original_frame_matches"),
            "fresh_observations": sum(bool(row.get("fresh")) for row in states),
            "fresh_recovered": [
                row["time"]
                for row in states
                if row.get("fresh") and row.get("state") == "Recovered"
            ],
            "maximum_similarity_after_reentry": max(
                (
                    float(row.get("similarity", 0))
                    for row in states
                    if row.get("time", 0) >= 20 / FPS
                ),
                default=None,
            ),
            "report": str(report.resolve()),
            "video_unchanged": sha(Path(case["path"])) == case["sha256"],
        }
        result["checks"] = analyze_report(detail, case)
        summary["results"].append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    write_new(output / (label + "-summary.json"), summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "test-output/object-recovery-x4.mkv")
    parser.add_argument(
        "--project", type=Path, default=ROOT / "test-output/surround-x4-recovery.gyro"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "test-output/reentry-fixtures")
    parser.add_argument("--ffmpeg", type=Path, default=ROOT / "tools/ffmpeg/bin/ffmpeg.exe")
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--timeout", type=float, default=65.0)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--case", action="append", choices=[case["name"] for case in CASES])
    parser.add_argument("--trace", action="store_true")
    parser.add_argument(
        "--audit-label",
        action="append",
        help="Read existing LABEL-case reports only; no app/GPU execution",
    )
    args = parser.parse_args()
    if args.audit_label:
        manifest = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
        for label in args.audit_label:
            rows = []
            for case in manifest["cases"]:
                report = args.output / (label + "-" + case["name"] + ".json")
                if report.is_file():
                    rows.append(
                        dict(
                            case=case["name"],
                            **analyze_report(json.loads(report.read_text(encoding="utf-8")), case),
                        )
                    )
            write_new(
                args.output / (label + "-report-audit.json"), {"label": label, "results": rows}
            )
            print(json.dumps({"label": label, "results": rows}, ensure_ascii=False))
        return
    if not args.reuse:
        generate(
            args.source.resolve(),
            args.project.resolve(),
            args.output.resolve(),
            args.ffmpeg.resolve(),
        )
    if args.exe:
        compare(
            args.exe.resolve(),
            args.output.resolve(),
            args.label,
            args.timeout,
            args.case,
            args.trace,
        )


if __name__ == "__main__":
    main()
