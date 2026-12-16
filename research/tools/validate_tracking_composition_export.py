"""Independent ERP-fixture composition/export checks using NumPy and FFmpeg.

Example after the native probe and latest CLI export have completed:
  python research/tools/validate_tracking_composition_export.py --project saved.gyro \
      --video exported.mp4 --native-report native.json --frames auto

Expected native report field:
  composition_samples: [{time, view:{yaw,pitch,roll,fov}, target:[x,y,z],
                         requested:[u,v], actual:[u,v]|null,
                         goal_view:{yaw,pitch,roll,fov}, smoothing:bool,
                         confirmed:bool, limited:bool}, ...]
Smoothing preserves exact goal geometry while the final camera may lag. Actual
target metadata and saved/exported camera angles are still checked independently.
No application Rust code, ONNX inference, or model download is invoked here.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from tracking_camera_path import CameraPath, interpolation_self_test


ROOT = Path(__file__).resolve().parents[2]


def default_tool(name: str):
    executable = name + '.exe'
    for directory in (ROOT / 'tools/ffmpeg/bin', ROOT / 'ffmpeg/bin'):
        candidate = directory / executable
        if candidate.is_file():
            return candidate
    located = shutil.which(name)
    return Path(located) if located else ROOT / 'tools/ffmpeg/bin' / executable


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def probe(ffprobe: Path, path: Path):
    return json.loads(subprocess.check_output([
        str(ffprobe), '-v', 'error', '-show_streams', '-of', 'json', str(path),
    ]))


def decode_selected(ffmpeg: Path, path: Path, indices, width: int, height: int):
    unique = sorted(set(indices))
    selection = '+'.join(f'eq(n\\,{index})' for index in unique)
    raw = subprocess.check_output([
        str(ffmpeg), '-v', 'error', '-nostdin', '-i', str(path), '-map', '0:v:0',
        '-vf', 'select=' + selection, '-fps_mode', 'passthrough',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
    ])
    pixels = np.frombuffer(raw, np.uint8)
    expected = len(unique) * width * height * 3
    if pixels.size != expected:
        raise AssertionError(f'{path}: decoded {pixels.size} bytes, expected {expected}')
    images = pixels.reshape(len(unique), height, width, 3)
    return dict(zip(unique, images))


def camera_at(project, time: float):
    return CameraPath(project['keyframes']).view(time)


def view_matrix(view):
    yaw, pitch, roll = map(math.radians, (view['yaw'], -view['pitch'], view['roll']))
    sy, cy = math.sin(yaw), math.cos(yaw)
    sx, cx = math.sin(pitch), math.cos(pitch)
    sz, cz = math.sin(roll), math.cos(roll)
    return (
        np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    )


def project_target(target, view, aspect: float):
    direction = np.asarray(target, dtype=np.float64)
    if direction.shape != (3,) or not np.isfinite(direction).all():
        raise AssertionError(f'Malformed raw target: {target}')
    length = np.linalg.norm(direction)
    if not np.isfinite(length) or length < 1e-12:
        raise AssertionError(f'Zero/overflowing raw target: {target}')
    parameters = [view[name] for name in ('yaw', 'pitch', 'roll', 'fov')]
    if (not all(math.isfinite(value) for value in parameters)
            or not 0 < view['fov'] < 180 or not math.isfinite(aspect) or aspect <= 0):
        raise AssertionError('Target projection requires finite camera geometry and a valid FOV/aspect')
    local = view_matrix(view).T @ (direction / length)
    if local[2] <= 1e-12:
        return None
    focal = 0.5 / math.tan(math.radians(view['fov']) / 2)
    return [
        float(0.5 + local[0] / local[2] * focal),
        float(0.5 - local[1] / local[2] * focal * aspect),
    ]


def perspective(panorama, view, width: int, height: int):
    x, y = np.meshgrid((np.arange(width) + 0.5) / width, (np.arange(height) + 0.5) / height)
    tangent = math.tan(math.radians(view['fov']) / 2)
    camera = np.stack(((2 * x - 1) * tangent,
                       (1 - 2 * y) * tangent / (width / height), np.ones_like(x)), axis=-1)
    rays = camera @ view_matrix(view).T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    source_height, source_width = panorama.shape[:2]
    longitude = np.arctan2(rays[..., 0], rays[..., 2])
    latitude = np.arcsin(np.clip(rays[..., 1], -1, 1))
    u = (longitude / (2 * np.pi) + 0.5) * source_width - 0.5
    v = (0.5 - latitude / np.pi) * source_height - 0.5
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    tx = (u - x0)[..., None]
    ty = (v - y0)[..., None]
    result = np.zeros((height, width, 3), np.float64)
    for dx, wx in ((0, 1 - tx), (1, tx)):
        for dy, wy in ((0, 1 - ty), (1, ty)):
            result += panorama[np.clip(y0 + dy, 0, source_height - 1),
                               (x0 + dx) % source_width] * wx * wy
    return np.floor(np.clip(result, 0, 255) + 0.5).astype(np.uint8)


def error_statistics(actual, expected):
    error = actual.astype(np.float64) - expected
    mean_square = float(np.mean(error ** 2))
    return {
        'mae_rgb_levels': float(np.abs(error).mean()),
        'p95_absolute_rgb_levels': float(np.percentile(np.abs(error), 95)),
        'psnr_db': 10 * math.log10(255 ** 2 / mean_square) if mean_square else None,
    }


def view_difference(a, b):
    result = {}
    for name in ('yaw', 'pitch', 'roll', 'fov'):
        delta = a[name] - b[name]
        if name in ('yaw', 'roll'):
            delta = (delta + 180) % 360 - 180
        result[name] = abs(float(delta))
    return result


def native_samples(report):
    # Last displayed result at a repeated source timestamp is authoritative.
    unique = {}
    for sample in report.get('composition_samples', []):
        time = float(sample['time'])
        if not math.isfinite(time):
            raise AssertionError('Native sample time is not finite')
        unique[round(time, 8)] = sample
    return sorted(unique.values(), key=lambda sample: sample['time'])


def choose_frames(specification, samples, start, fps, count, recovered_at=None):
    if specification != 'auto':
        indices = sorted(set(int(item) for item in specification.split(',')))
    else:
        candidates = sorted(set(
            int(round((sample['time'] - start) * fps)) for sample in samples
            if sample.get('confirmed')
            and abs((sample['time'] - start) * fps - round((sample['time'] - start) * fps)) < 1e-6
        ))
        candidates = [index for index in candidates if 0 <= index < count]
        if len(candidates) >= 3:
            indices = sorted(set(candidates[round(offset)] for offset in
                                 np.linspace(0, len(candidates) - 1, min(5, len(candidates)))))
            aligned = [sample for sample in samples
                       if sample.get('confirmed')
                       and int(round((sample['time'] - start) * fps)) in candidates
                       and abs((sample['time'] - start) * fps
                               - round((sample['time'] - start) * fps)) < 1e-6]
            priority = []
            if recovered_at is not None:
                recovered = next((sample for sample in aligned
                                  if sample['time'] >= recovered_at - 1e-7), None)
                if recovered is not None:
                    priority.append(recovered)
            # Do not verify only settled pictures: include the largest actual
            # composition lag (including a target behind the displayed camera).
            def lag(sample):
                point = sample.get('actual')
                return (math.inf if point is None else
                        float(np.max(np.abs(np.asarray(point) - sample['requested']))))

            priority.append(max(aligned, key=lag))
            # A change in angular speed is a useful deterministic transition
            # sample; it is diagnostic selection, not a smoothness acceptance gate.
            speeds = []
            for previous, current in zip(aligned, aligned[1:]):
                dt = current['time'] - previous['time']
                relative = view_matrix(previous['view']).T @ view_matrix(current['view'])
                angle = math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
                speeds.append((current, angle / dt, dt))
            if len(speeds) >= 2:
                changes = [(current[0], abs(current[1] - previous[1])
                            / (0.5 * (current[2] + previous[2])))
                           for previous, current in zip(speeds, speeds[1:])]
                priority.append(max(changes, key=lambda item: item[1])[0])
            indices = sorted(set(indices + [int(round((sample['time'] - start) * fps))
                                            for sample in priority]))
        elif samples:
            raise AssertionError('At least three confirmed native samples must align with export frames')
        else:
            indices = sorted(set(round(fraction * (count - 1)) for fraction in (0.1, 0.4, 0.5, 0.75)))
    if len(indices) < 3 or any(index < 0 or index >= count for index in indices):
        raise AssertionError(f'Need at least three valid output frame indices: {indices}, count {count}')
    return indices


def main():
    interpolation_self_test()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--native-report', type=Path)
    parser.add_argument('--frames', default='auto', help='auto or comma-separated zero-based output indices')
    parser.add_argument('--output-prefix', type=Path)
    parser.add_argument('--ffmpeg', type=Path, default=default_tool('ffmpeg'))
    parser.add_argument('--ffprobe', type=Path, default=default_tool('ffprobe'))
    parser.add_argument('--identity-orientation', action='store_true',
                        help='Explicit fixture assumption for Horizon/Lock with identity source orientation')
    args = parser.parse_args()
    project_path, video_path = args.project.resolve(), args.video.resolve()
    project = read_json(project_path)
    if project['source']['layout'] != 'Equirectangular':
        raise AssertionError('This independent checker requires an already stitched ERP fixture')
    if not args.identity_orientation and (project['stabilization'] != 'Off'
            or any(key['mode'] != 'Off' for key in project.get('stabilization_keyframes', []))):
        raise AssertionError('Non-Off fixture modes require explicit --identity-orientation assumption')
    source = Path(project['source']['path'])
    source = (source if source.is_absolute() else project_path.parent / source).resolve()
    native_path = args.native_report.resolve() if args.native_report else None
    native = read_json(native_path) if native_path else {}
    if native_path and not native.get('ok'):
        raise AssertionError('The associated native probe must have passed')
    samples = native_samples(native)
    if native_path and not samples:
        raise AssertionError('Native report has no composition_samples evidence')
    info = probe(args.ffprobe, video_path)
    encoded = next(stream for stream in info['streams'] if stream['codec_type'] == 'video')
    original = next(stream for stream in probe(args.ffprobe, source)['streams'] if stream['codec_type'] == 'video')
    width, height = encoded['width'], encoded['height']
    expected_codec = {'H264': 'h264', 'H265': 'hevc', 'ProRes': 'prores'}[project['export']['codec']]
    if encoded['codec_name'] != expected_codec:
        raise AssertionError('Encoded codec differs from saved export settings')
    source_width, source_height = original['width'], original['height']
    fps = float(project['export']['fps'])
    source_fps = float(Fraction(original['r_frame_rate']))
    if abs(float(Fraction(encoded['r_frame_rate'])) - fps) > 1e-6:
        raise AssertionError('Encoded frame rate differs from saved export settings')
    if (width, height) != (project['export']['width'], project['export']['height']):
        raise AssertionError('Encoded dimensions differ from saved export settings')
    count = int(encoded['nb_frames'])
    start = float(project['trim_start'])
    recovered_at = native.get('occlusion_contract', {}).get('recovered_after_required_window')
    if recovered_at is None:
        recovered_at = native.get('recovered_at')
    indices = choose_frames(args.frames, samples, start, fps, count, recovered_at)
    times = [start + index / fps for index in indices]
    # A CFR fixture beginning at zero repeats each source frame k times in
    # an integer upsample. The camera still moves at every output timestamp.
    multiple = round(fps / source_fps)
    if start == 0 and multiple > 1 and abs(multiple * source_fps - fps) < 1e-6:
        source_indices = [index // multiple for index in indices]
    else:
        source_indices = [int(round(time * source_fps)) for time in times]
        if any(abs(time * source_fps - index) > 1e-6 for time, index in zip(times, source_indices)):
            raise AssertionError('Selected export times must align exactly with fixture source frames')
    source_frames = decode_selected(args.ffmpeg, source, source_indices, source_width, source_height)
    output_frames = decode_selected(args.ffmpeg, video_path, indices, width, height)
    prefix = (args.output_prefix or video_path.with_suffix('')).resolve()
    json_output = prefix.with_name(prefix.name + '-composition-validation.json')
    png_output = prefix.with_name(prefix.name + '-composition-contact.png')
    protected = {source, project_path, video_path, native_path}
    if json_output in protected or png_output in protected:
        raise AssertionError('Diagnostic output must not overwrite an input')
    if json_output.exists() or png_output.exists():
        raise FileExistsError('Diagnostic outputs already exist; choose a new --output-prefix')
    rows = []
    contact = Image.new('RGB', (960, 205 * len(indices)), (15, 15, 15))
    paint = ImageDraw.Draw(contact)
    informative_frames = 0
    verified_native_frames = 0
    for row, (index, source_index, time) in enumerate(zip(indices, source_indices, times)):
        view = camera_at(project, time)
        original_frame, actual = source_frames[source_index], output_frames[index]
        expected = perspective(original_frame, view, width, height)
        wrong = perspective(original_frame, dict(view, yaw=view['yaw'] + 40), width, height)
        correct_error, wrong_error = error_statistics(actual, expected), error_statistics(actual, wrong)
        signal = float(np.abs(expected.astype(np.float64) - wrong).mean())
        informative = signal > 10
        if correct_error['mae_rgb_levels'] >= 5:
            raise AssertionError(f'Frame {index}: saved-path pixel error is too large: {correct_error}')
        if informative:
            informative_frames += 1
            if correct_error['mae_rgb_levels'] >= wrong_error['mae_rgb_levels'] * 0.2:
                raise AssertionError(f'Frame {index}: wrong-yaw counterfactual is insufficiently separated')
        sample = next((sample for sample in samples if abs(sample['time'] - time) < 1e-6), None)
        native_check = None
        if sample is not None:
            compensation = np.asarray(sample.get('compensation_xyzw', [0, 0, 0, 1]), dtype=np.float64)
            if (compensation.shape != (4,) or not np.isfinite(compensation).all()
                    or np.max(np.abs(compensation[:3])) > 1e-7
                    or abs(abs(compensation[3]) - 1) > 1e-7):
                raise AssertionError('Native compensation contradicts the identity-orientation ERP fixture assumption')
            angles = view_difference(view, sample['view'])
            if max(angles.values()) > 1e-6:
                raise AssertionError(f'Frame {index}: saved camera differs from actual native display: {angles}')
            point = project_target(sample['target'], view, width / height)
            claimed = sample.get('actual')
            requested = np.asarray(sample['requested'], dtype=np.float64)
            if requested.shape != (2,) or not np.isfinite(requested).all():
                raise AssertionError(f'Frame {index}: malformed requested position')
            if claimed is not None:
                coordinates = np.asarray(claimed, dtype=np.float64)
                if coordinates.shape != (2,) or not np.isfinite(coordinates).all():
                    raise AssertionError(f'Frame {index}: malformed actual position')
            if point is None or claimed is None:
                if point != claimed:
                    raise AssertionError(f'Frame {index}: native/independent target visibility disagrees')
            elif np.max(np.abs(np.asarray(point) - claimed)) > 3e-5:
                raise AssertionError(f'Frame {index}: native/independent actual target positions disagree')
            limited = bool(sample.get('limited'))
            smoothing = sample.get('smoothing', False)
            if not isinstance(smoothing, bool):
                raise AssertionError(f'Frame {index}: smoothing must be a Boolean')
            goal_view = sample.get('goal_view', None if smoothing else sample['view'])
            if not isinstance(goal_view, dict):
                raise AssertionError(f'Frame {index}: smoothed sample omitted its exact goal view')
            fixed_fields = view_difference(sample['view'], goal_view)
            if max(fixed_fields['roll'], fixed_fields['fov']) > 1e-6:
                raise AssertionError(f'Frame {index}: goal camera changed the displayed fixed FOV/roll')
            goal_point = project_target(sample['target'], goal_view, width / height)
            goal_error = (None if goal_point is None else
                          float(np.max(np.abs(np.asarray(goal_point) - sample['requested']))))
            actual_error = (None if point is None else
                            float(np.max(np.abs(np.asarray(point) - sample['requested']))))
            if sample['confirmed'] and not limited:
                if goal_error is None or goal_error > 3e-5:
                    raise AssertionError(f'Frame {index}: exact goal missed requested output position')
                if not smoothing and (actual_error is None or actual_error > 3e-5):
                    raise AssertionError(f'Frame {index}: unsmoothed target missed requested output position')
            patch_error = None
            if point is not None and all(0 <= coordinate <= 1 for coordinate in point):
                px, py = (int(round(point[0] * width - 0.5)), int(round(point[1] * height - 0.5)))
                left, right, top, bottom = max(0, px - 8), min(width, px + 9), max(0, py - 8), min(height, py + 9)
                patch_error = error_statistics(actual[top:bottom, left:right], expected[top:bottom, left:right])
                if patch_error['mae_rgb_levels'] > 7:
                    raise AssertionError(f'Frame {index}: encoded pixels around target disagree with source projection')
            native_check = dict(time=sample['time'], confirmed=sample['confirmed'], limited=limited,
                                target=sample['target'], native_view=sample['view'],
                                goal_view=goal_view, smoothing=smoothing,
                                stabilization=sample.get('stabilization'),
                                requested=sample['requested'], independent_actual=point,
                                independent_goal=goal_point, goal_requested_error=goal_error,
                                actual_requested_lag=actual_error,
                                displayed_actual=claimed, saved_vs_native_view_error=angles,
                                target_patch_error=patch_error)
            verified_native_frames += int(sample['confirmed'] and informative)
        rows.append(dict(output_frame=index, source_frame=source_index, source_time=time, view=view,
                         angle_discriminative=informative, reference_vs_wrong_yaw_signal=signal,
                         independent_reference=correct_error, yaw_plus_40_counterfactual=wrong_error,
                         native_composition=native_check))
        for column, (label, image) in enumerate((('NumPy saved path', expected), ('Actual encoded output', actual), ('Wrong yaw +40', wrong))):
            contact.paste(Image.fromarray(image).resize((320, 180)), (320 * column, 205 * row + 25))
            paint.text((320 * column + 4, 205 * row + 5), f'{time:.3f}s {label}', fill='white')
    if informative_frames < 3:
        raise AssertionError('Need at least three textured, angle-discriminating frame comparisons')
    if native_path and verified_native_frames < 3:
        raise AssertionError('Need at least three confirmed native samples at the checked informative output times')
    duration = float(encoded['duration'])
    expected_count = math.ceil((project['trim_end'] - start) * fps - 1e-9)
    if count != expected_count or abs(duration - count / fps) > 1 / fps + 1e-6:
        raise AssertionError('Output frame count/duration does not match the saved selected interval')
    result = dict(ok=True, method='Independent Python/NumPy scalar rotation matrices and ERP bilinear sampling; no application code or tracking inference invoked',
                  project=str(project_path), source=str(source), encoded_video=str(video_path),
                  native_report=str(native_path) if native_path else None,
                  native_report_probe=native.get('probe'), source_dimensions=[source_width, source_height],
                  output_dimensions=[width, height], codec=encoded['codec_name'], fps=fps,
                  frames_total=count, duration_seconds=duration,
                  mean_mae_rgb_levels=float(np.mean([row['independent_reference']['mae_rgb_levels'] for row in rows])),
                  informative_frames=informative_frames, confirmed_native_frames_checked=verified_native_frames,
                  frames=rows, audio=[dict(codec=stream['codec_name'], duration_seconds=float(stream['duration'])) for stream in info['streams'] if stream['codec_type'] == 'audio'],
                  notes=['Source orientation is identity in this already stitched fixture; no INSV optical or telemetry interpretation is imported.',
                         'Native person target rays are verified geometrically; this script does not independently classify people.',
                         'Smoothing permits target lag or temporary invisibility; goal geometry, actual-position metadata, saved angles and encoded pixels retain their exact checks.',
                         'Auto frames include recovery onset, maximum target lag and maximum adjacent angular-speed change when available; these are not a smoothness benchmark.',
                         'Gray/textureless frames cannot prove camera angle. H264/YUV420 compression allows bounded RGB error.'])
    json_output.parent.mkdir(parents=True, exist_ok=True)
    with json_output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2))
    with png_output.open('xb') as stream:
        contact.save(stream, format='PNG')
    print(json.dumps(result, indent=2))
    print(f'Diagnostic contact: {png_output}')


if __name__ == '__main__':
    main()
