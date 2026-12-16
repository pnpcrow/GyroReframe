"""Create an invented person-region video for native recording regression.

Only Python's standard library and a supplied FFmpeg executable are required.
No footage, sensor measurements, person classifier, or lens calibration is used.
Creates OUTPUT.mkv, OUTPUT.gyro and OUTPUT.fixture.json without replacing files.

Example:
  python research/tools/generate_recording_fixture.py --ffmpeg tools/ffmpeg/bin/ffmpeg.exe --output test-output/recording-fixture.mkv
  # GYROREFRAME_UI_LIVE_SMOKE=1 gyro-reframe ui-smoke OUTPUT.gyro REPORT.json
"""
import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import subprocess
import tempfile
import threading


WIDTH, HEIGHT = 720, 360


def texture(dx, dy):
    x, y = (dx + 32) // 3, (dy + 40) // 3
    value = ((x * 0x9E3779B9) ^ (y * 0x85EBCA6B)) & 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 0x7FEB352D) & 0xFFFFFFFF
    return 70 + value % 165


def occluder_value(dx, dy, index):
    """Independent 2x2 black/white cells; a different pattern each source frame."""
    state = (((dx // 2) * 0x45D9F3B) ^ ((dy // 2) * 0x119DE1F3)
             ^ (index * 0x27D4EB2D)) & 0xFFFFFFFF
    state ^= state >> 13
    state = (state * 0x85EBCA6B) & 0xFFFFFFFF
    state ^= state >> 16
    return 255 if state & 1 else 0


def frame(index, count, stress=False, loss_frame=None, partial_frames=None):
    pixels = bytearray(bytes((28, 32, 38)) * (WIDTH * HEIGHT))
    # A subdued ground reference makes manual roll visible without providing a
    # competing high-contrast target inside the selected torso region.
    for y in range(220, HEIGHT):
        shade = 35 + (y - 220) // 18
        start = y * WIDTH * 3
        pixels[start:start + WIDTH * 3] = bytes((shade, shade + 4, shade + 8)) * WIDTH
    progress = index / count
    center_x = WIDTH // 2 + round(progress * 60)
    # Permanent loss, with enough remaining source/trim to detect accidental
    # continued recording. A matching-looking target never reappears.
    if loss_frame is not None and index >= loss_frame:
        return pixels
    # Deliberate one-frame observation failure, surrounded by valid frames.
    # A live tracker should hold briefly, rather than terminate immediately.
    if stress and index == round(count * 0.4):
        return pixels
    scale = 1.0 + 0.45 * progress if stress else 1.0
    angle = math.radians(12.0 * math.sin(progress * math.pi)) if stress else 0.0
    cosine, sine = math.cos(angle), math.sin(angle)
    for image_dy in range(-48, 49):
        for image_dx in range(-36, 37):
            dx = round((cosine * image_dx + sine * image_dy) / scale)
            dy = round((-sine * image_dx + cosine * image_dy) / scale)
            head = dx * dx + (dy + 20) ** 2 <= 36
            torso = abs(dx) <= 8 and -12 <= dy <= 11
            arms = abs(dx) <= 15 and -9 <= dy <= 2
            legs = 3 <= abs(dx) <= 9 and 12 <= dy <= 27
            if not (head or torso or arms or legs):
                continue
            x, y = (center_x + image_dx) % WIDTH, HEIGHT // 2 + image_dy
            start = (y * WIDTH + x) * 3
            value = texture(dx, dy)
            pixels[start:start + 3] = bytes((value, value - 20, 48))
    if partial_frames is not None and partial_frames[0] <= index < partial_frames[1]:
        # Opaque rectangular occluder on the left11/31 columns (35.48%) of the
        # silhouette bounding box. It covers the gaps as a real foreground object
        # would; the remaining target texture and known trajectory are unchanged.
        for dy in range(-26, 28):
            for dx in range(-15, -4):
                x, y = (center_x + dx) % WIDTH, HEIGHT // 2 + dy
                start = (y * WIDTH + x) * 3
                value = occluder_value(dx, dy, index)
                pixels[start:start + 3] = bytes((value, value, value))
    return pixels


def project(video, seconds, fps, loss=False):
    def lens(rotation):
        return dict(center=[0.5, 0.5], radius=0.5, fov=200.0, radial=[], rotation=rotation, mei=None)
    result = dict(
        version=1,
        source=dict(path=video.name, second_path=None, rear_first=False,
                    layout="Equirectangular", duration=seconds, fps=float(fps)),
        calibration=dict(name="Synthetic panorama - optical calibration unused", camera="Unknown",
                         guard="None", reference_guard="None", guard_correction=False, lens_type=None,
                         verified=False, lenses=[lens([0.0, 0.0, 0.0]), lens([180.0, 0.0, 0.0])],
                         seam_blend_deg=10.0, measurement=None),
        stabilization="Off", stabilization_keyframes=[], imu_offset_seconds=0.0,
        trim_start=0.0, trim_end=seconds,
        keyframes=[dict(time=0.0, view=dict(yaw=0.0, pitch=0.0, roll=0.0, fov=60.0))],
        export=dict(width=1280, height=720, fps=float(fps), codec="H264", crf=18),
    )
    if loss:
        # An existing future edit must survive loss rollback. It is not a newly
        # recorded tail and is deliberately far beyond the disappearance.
        result["keyframes"].append(dict(time=seconds - 0.25,
            view=dict(yaw=-70.0, pitch=4.0, roll=-6.0, fov=55.0)))
        result["stabilization_keyframes"].append(dict(time=seconds - 0.25, mode="Lock"))
    return result


def write_json(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--fps", type=int, default=24)
    scenario = parser.add_mutually_exclusive_group()
    scenario.add_argument("--stress", action="store_true",
                          help="vary scale/rotation and omit one observation")
    scenario.add_argument("--loss", action="store_true",
                          help="permanently remove the target from the first frame at/after1.2s")
    scenario.add_argument("--partial", action="store_true",
                          help="cover the moving target's left35% with changing high-contrast noise at0.6<=time<1.8s")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 2 <= args.seconds <= 30 or not 1 <= args.fps <= 60:
        parser.error("seconds must be2..30 and fps1..60")
    if args.loss and (args.seconds < 2.5 or args.fps < 12):
        parser.error("permanent-loss regression needs at least2.5seconds and12fps")
    count = round(args.seconds * args.fps)
    loss_frame = math.ceil(1.2 * args.fps) if args.loss else None
    partial_frames = (math.ceil(0.6 * args.fps), math.ceil(1.8 * args.fps)) if args.partial else None
    if abs(count / args.fps - args.seconds) > 1e-9:
        parser.error("duration must contain an integer number of video frames")
    video = args.output.absolute()
    if video.suffix.lower() != ".mkv":
        parser.error("output must have the .mkv extension")
    video.parent.mkdir(parents=True, exist_ok=True)
    saved_project, manifest = video.with_suffix(".gyro"), video.with_suffix(".fixture.json")
    for path in (video, saved_project, manifest):
        if path.exists():
            parser.error(f"output already exists: {path}")
    ffmpeg = args.ffmpeg.resolve(strict=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".recording-fixture-", suffix=".mkv", dir=video.parent)
    os.close(descriptor)
    temporary = pathlib.Path(temporary)
    tail = collections.deque(maxlen=16)
    try:
        # -y applies only to the private file just created by mkstemp. Publishing
        # the successful result uses a hard link, which cannot replace OUTPUT.
        command = [str(ffmpeg), "-v", "error", "-nostdin", "-y", "-f", "rawvideo",
                   "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
                   "-framerate", str(args.fps), "-i", "pipe:0", "-f", "lavfi", "-i",
                   "sine=frequency=660:sample_rate=48000", "-map", "0:v:0", "-map", "1:a:0",
                   "-t", str(args.seconds), "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0",
                   "-threads", "1", "-c:a", "pcm_s16le", str(temporary)]
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        def drain():
            while chunk := child.stderr.read(4096):
                tail.append(chunk)
        reader = threading.Thread(target=drain)
        reader.start()
        try:
            for index in range(count):
                child.stdin.write(frame(index, count, args.stress, loss_frame, partial_frames))
            child.stdin.close()
        except BaseException:
            child.kill()
            raise
        finally:
            status = child.wait()
            reader.join()
        if status:
            raise RuntimeError(b"".join(tail).decode("utf-8", errors="replace"))
        os.link(temporary, video)
    finally:
        temporary.unlink(missing_ok=True)
    write_json(saved_project, project(video, args.seconds, args.fps, args.loss))
    checksum = hashlib.sha256()
    with video.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    write_json(manifest, dict(
        synthetic=True, purpose="Native live selected-region tracking and recording regression",
        limitation="Invented textured silhouette. No physical camera/guard data or person classifier.",
        video=str(video), project=str(saved_project), sha256=checksum.hexdigest(),
        size=[WIDTH, HEIGHT], frames=count, fps=args.fps, seconds=args.seconds,
        target_yaw_degrees=dict(start=0.0, end_exclusive=30.0), audio="660Hz 48kHz mono PCM",
        stress=dict(enabled=args.stress, scale_end_exclusive=1.45 if args.stress else 1.0,
                    maximum_rotation_degrees=12 if args.stress else 0,
                    missing_frame=round(count * 0.4) if args.stress else None),
        loss=dict(enabled=args.loss, first_missing_frame=loss_frame,
                  first_missing_seconds=loss_frame / args.fps if args.loss else None,
                  last_visible_seconds=(loss_frame - 1) / args.fps if args.loss else None,
                  future_edit_sentinel_seconds=args.seconds - 0.25 if args.loss else None),
        partial=dict(enabled=args.partial, nominal_time_window_seconds=[0.6, 1.8] if args.partial else None,
                     first_covered_frame=partial_frames[0] if args.partial else None,
                     end_covered_frame_exclusive=partial_frames[1] if args.partial else None,
                     first_covered_seconds=partial_frames[0] / args.fps if args.partial else None,
                     last_covered_seconds=(partial_frames[1] - 1) / args.fps if args.partial else None,
                     first_clear_seconds=partial_frames[1] / args.fps if args.partial else None,
                     target_bbox_inclusive=dict(x=[-15, 15], y=[-26, 27]) if args.partial else None,
                     occluder_bbox_inclusive=dict(x=[-15, -5], y=[-26, 27]) if args.partial else None,
                     bbox_width_fraction=11 / 31 if args.partial else None,
                     pattern="opaque 2x2 black/white cells hashed independently per source frame" if args.partial else None,
                     trajectory_and_remaining_target_unchanged=True if args.partial else None),
        probe_environment=(dict(GYROREFRAME_UI_TRACKING_LOSS_SMOKE="1") if args.loss
                           else dict(GYROREFRAME_UI_LIVE_SMOKE="1")),
    ))
    print(json.dumps(dict(video=str(video), project=str(saved_project), manifest=str(manifest))))


if __name__ == "__main__":
    main()
