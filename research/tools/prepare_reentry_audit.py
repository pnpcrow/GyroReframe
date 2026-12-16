"""Decode generated reentry media independently; preserve evidence in ignored folder."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from prepare_reentry_fixtures import FPS, HEIGHT, ROOT, WIDTH, run, signature, write_new


def frame(ffmpeg: Path, video: Path, index: int) -> np.ndarray:
    data = run(
        [
            str(ffmpeg),
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            f"select=eq(n\\,{index})",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
    ).stdout
    return np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "test-output/reentry-fixtures")
    args = parser.parse_args()
    output = args.output.resolve()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    ffmpeg = ROOT / "tools/ffmpeg/bin/ffmpeg.exe"
    ffprobe = ffmpeg.with_name("ffprobe.exe")
    source = Path(manifest["source"]["path"])
    initial = frame(ffmpeg, source, 0)
    original_return = frame(ffmpeg, source, 20)
    rows = []
    contact = Image.new("RGB", (400 * len(manifest["cases"]), 560))
    for i, case in enumerate(manifest["cases"]):
        video = Path(case["path"])
        probe = json.loads(
            run(
                [
                    str(ffprobe),
                    "-v",
                    "error",
                    "-count_frames",
                    "-show_streams",
                    "-show_format",
                    "-of",
                    "json",
                    str(video),
                ],
                stdout=subprocess.PIPE,
            ).stdout
        )
        stream = next(stream for stream in probe["streams"] if stream["codec_type"] == "video")
        assert (
            stream["width"],
            stream["height"],
            stream["avg_frame_rate"],
            int(stream["nb_read_frames"]),
        ) == (WIDTH, HEIGHT, "12/1", case["frames"])
        assert (
            stream["codec_name"] == "ffv1"
            and abs(float(probe["format"]["duration"]) - case["duration"]) < 1e-7
        )
        assert np.array_equal(frame(ffmpeg, video, 0), initial)
        assert np.all(frame(ffmpeg, video, 10) == 128) and np.all(frame(ffmpeg, video, 19) == 128)
        restored = frame(ffmpeg, video, 20)
        expected = np.roll(original_return, case["pixel_roll"], axis=1).copy()
        if case["brightness"] != 1:
            expected = np.clip(
                np.rint(expected.astype(np.float32) * case["brightness"]), 0, 255
            ).astype(np.uint8)
        if case["blur"]:
            expected = np.asarray(
                Image.fromarray(expected).filter(ImageFilter.GaussianBlur(case["blur"]))
            ).copy()
        if case["partial_strip_xyxy"]:
            x0, y0, x1, y1 = case["partial_strip_xyxy"]
            expected[y0:y1, x0:x1] = [92, 93, 94]
        assert np.array_equal(restored, expected), case["name"]
        for row, pixels, cx in [
            (0, initial, round(0.47 * WIDTH)),
            (1, restored, round(0.47 * WIDTH) + case["pixel_roll"]),
        ]:
            picture = (
                Image.fromarray(pixels).crop((cx - 100, 420, cx + 100, 700)).resize((400, 280))
            )
            ImageDraw.Draw(picture).text(
                (8, 8), case["name"] + (" before" if row == 0 else " after"), fill="white"
            )
            contact.paste(picture, (400 * i, 280 * row))
        rows.append(
            {
                "case": case["name"],
                "codec": stream["codec_name"],
                "dimensions": [WIDTH, HEIGHT],
                "fps": FPS,
                "frames": case["frames"],
                "duration": case["duration"],
                "initial_pixels_identical": True,
                "gray_10_and_19_exact": True,
                "first_reentry_transform_rgb_exact": True,
            }
        )
    unchanged = (
        signature(source) == manifest["source"]
        and signature(Path(manifest["project_source"]["path"])) == manifest["project_source"]
    )
    assert unchanged
    contact.save(output / "target-patches.png")
    write_new(
        output / "validation.json",
        {
            "ok": True,
            "original_inputs_unchanged": unchanged,
            "checks": rows,
            "limitation": "Image transforms verified at initial/gray boundary/reentry frames; not detection identity ground truth or natural-motion benchmark.",
        },
    )
    print(json.dumps({"ok": True, "cases": len(rows), "original_inputs_unchanged": unchanged}))


if __name__ == "__main__":
    main()
