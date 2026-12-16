"""Local two-lens seam diagnostic; no fitting, original writes, or external upload."""

import argparse
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "test-output/vision-deps"))
import cv2
import numpy as np


def resolve_tool(explicit, candidates, option):
    """An explicit CLI path always wins; discovery never replaces a bad override."""
    if explicit is not None:
        selected = explicit.expanduser()
        if not selected.is_file():
            raise FileNotFoundError(f"{option} does not name a file: {selected}")
        return selected.resolve()
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    locations = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"No {option} found; checked {locations}")


def rotation(degrees):
    yaw, pitch, roll = np.deg2rad(degrees)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    return (
        np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
        @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    )


def project(rays, lens, corrected, blend, embedded=None):
    local = rays @ rotation(lens["rotation"])
    scene = np.arccos(np.clip(local[..., 2], -1, 1))
    theta = scene.copy()
    valid = scene < np.deg2rad(90 + blend / 2)
    if corrected and embedded:
        valid &= scene <= np.deg2rad(embedded["cover"]["full_fov_degrees"] / 2)
    elif corrected:
        # OpenSpeleo 7dd9b3e, X4 bare71/Standard107 quartics. These are the
        # current application's generic angle conversion, NOT field145 data.
        bare = [0, 0.02249, -5.79e-5, 1.932e-6, -1.295e-8]
        cover = [0, 0.02264, -4.94e-5, 1.811e-6, -1.228e-8]
        grid = np.linspace(0, 100, 100001)
        height = np.polynomial.polynomial.polyval(grid, bare)
        requested = np.polynomial.polynomial.polyval(np.rad2deg(scene), cover)
        valid &= (scene <= np.deg2rad(95)) & (requested <= height[-1])
        theta = np.deg2rad(np.interp(requested, height, grid))
    valid &= theta <= np.deg2rad(lens["fov"] / 2)
    lateral = np.hypot(local[..., 0], local[..., 1])
    dx = np.divide(
        local[..., 0], lateral, out=np.zeros_like(lateral), where=lateral > 1e-12
    )
    dy = np.divide(
        -local[..., 1], lateral, out=np.zeros_like(lateral), where=lateral > 1e-12
    )
    mei = lens.get("mei")
    if mei:
        denominator = np.cos(theta) + mei["xi"]
        valid &= denominator > 1e-9
        radius = np.sin(theta) / np.maximum(denominator, 1e-9)
        x, y = dx * radius, dy * radius
        r2 = x * x + y * y
        k1, k2, k3 = mei["radial"]
        p1, p2 = mei["tangential"]
        distortion = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        nx = lens["center"][0] + mei["focal"][0] * (
            x * distortion + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        )
        ny = lens["center"][1] + mei["focal"][1] * (
            y * distortion + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        )
    else:
        coefficients = [0] + lens["radial"]
        edge = np.deg2rad(lens["fov"] / 2)
        radius = lens["radius"] * (
            np.polynomial.polynomial.polyval(theta, coefficients)
            / np.polynomial.polynomial.polyval(edge, coefficients)
            if lens["radial"]
            else theta / edge
        )
        nx = lens["center"][0] + dx * radius
        ny = lens["center"][1] + dy * radius
    if corrected and embedded:
        degrees = np.rad2deg(scene)
        bare = embedded["bare"]["polynomial"]
        cover = embedded["cover"]["polynomial"]
        # Cancel the common c0=0 before division, including the axis limit.
        scale = np.polynomial.polynomial.polyval(
            degrees, cover[1:]
        ) / np.polynomial.polynomial.polyval(degrees, bare[1:])
        nx = lens["center"][0] + (nx - lens["center"][0]) * scale
        ny = lens["center"][1] + (ny - lens["center"][1]) * scale
    valid &= (nx >= 0) & (nx <= 1) & (ny >= 0) & (ny <= 1)
    return nx, ny, valid


def metrics(a, b, valid):
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (a, b)]
    x, y = [v.astype(np.float32) for v in gray]
    mean = lambda v: cv2.boxFilter(v, -1, (9, 9), normalize=True)
    mx, my = mean(x), mean(y)
    vx = np.maximum(mean(x * x) - mx * mx, 0)
    vy = np.maximum(mean(y * y) - my * my, 0)
    texture = valid & (vx > 16) & (vy > 16)
    texture[:8] = texture[-8:] = False
    texture[:, :8] = texture[:, -8:] = False
    ncc = (mean(x * y) - mx * my) / np.sqrt(np.maximum(vx * vy, 1e-9))
    selected = ncc[texture]
    points = cv2.goodFeaturesToTrack(
        gray[0], 300, 0.01, 5, mask=(texture.astype(np.uint8) * 255), blockSize=5
    )
    result = {
        "support_fraction": float(valid.mean()),
        "textured_pixels": int(texture.sum()),
        "zncc_median": float(np.median(selected)) if selected.size else None,
        "zncc_p25": float(np.percentile(selected, 25)) if selected.size else None,
        "features": 0,
        "matches": 0,
    }
    if points is None:
        return result
    result["features"] = len(points)
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        gray[0], gray[1], points, None, winSize=(15, 15), maxLevel=2
    )
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(
        gray[1], gray[0], moved, None, winSize=(15, 15), maxLevel=2
    )
    flow = (moved - points).reshape(-1, 2)
    fb = np.linalg.norm((back - points).reshape(-1, 2), axis=1)
    q = moved.reshape(-1, 2)
    inside = (
        (q[:, 0] >= 0)
        & (q[:, 0] < valid.shape[1])
        & (q[:, 1] >= 0)
        & (q[:, 1] < valid.shape[0])
    )
    ix = np.clip(q[:, 0].astype(int), 0, valid.shape[1] - 1)
    iy = np.clip(q[:, 1].astype(int), 0, valid.shape[0] - 1)
    keep = (
        (status.ravel() != 0)
        & (reverse.ravel() != 0)
        & inside
        & valid[iy, ix]
        & (fb < 1.5)
        & (np.linalg.norm(flow, axis=1) < 32)
    )
    flow = flow[keep]
    result["matches"] = len(flow)
    result["match_fraction"] = float(keep.mean())
    if len(flow):
        center = np.median(flow, axis=0)
        origin = points.reshape(-1, 2)[keep]
        destination = moved.reshape(-1, 2)[keep]
        p0 = np.deg2rad(-40 + origin[:, 1] * 0.125)
        p1 = np.deg2rad(-40 + destination[:, 1] * 0.125)
        delta = np.deg2rad(flow[:, 0] * 0.125)
        magnitude = np.rad2deg(
            np.arccos(
                np.clip(
                    np.sin(p0) * np.sin(p1)
                    + np.cos(p0) * np.cos(p1) * np.cos(delta),
                    -1,
                    1,
                )
            )
        )
        result.update(
            {
                "flow_median_xy_gridpixels": center.tolist(),
                "flow_median_degrees": float(np.median(magnitude)),
                "flow_p90_degrees": float(np.percentile(magnitude, 90)),
                "flow_dispersion_erp_degrees": float(
                    np.median(np.linalg.norm(flow - center, axis=1)) * 0.125
                ),
            }
        )
    return result


def self_test():
    lens = {
        "center": [0.5, 0.5],
        "radius": 0.5,
        "fov": 200.0,
        "radial": [],
        "rotation": [0.0, 0.0, 0.0],
        "mei": None,
    }
    theta, azimuth = np.deg2rad([45.0, 30.0])
    ray = np.array(
        [
            np.sin(theta) * np.cos(azimuth),
            np.sin(theta) * np.sin(azimuth),
            np.cos(theta),
        ]
    )
    u, v, valid = project(ray, lens, False, 10.0)
    assert valid
    assert abs(u - (0.5 + 0.225 * np.cos(azimuth))) < 1e-12
    assert abs(v - (0.5 - 0.225 * np.sin(azimuth))) < 1e-12
    lens["rotation"] = [180.0, 0.0, 0.0]
    rear = rotation(lens["rotation"]) @ ray
    ru, rv, valid = project(rear, lens, False, 10.0)
    assert valid and abs(ru - u) < 1e-12 and abs(rv - v) < 1e-12


def add_common_texture_scores(rows, profiles, folder, embedded):
    for seconds, seam in sorted(set((r["time"], r["seam_yaw"]) for r in rows)):
        group = [r for r in rows if r["time"] == seconds and r["seam_yaw"] == seam]
        yaw, pitch = np.meshgrid(
            np.deg2rad(seam + np.arange(-4, 4.0001, 0.125)),
            np.deg2rad(np.arange(-40, 40.0001, 0.125)),
        )
        rays = np.stack(
            [
                np.cos(pitch) * np.sin(yaw),
                np.sin(pitch),
                np.cos(pitch) * np.cos(yaw),
            ],
            axis=-1,
        )
        shared = np.ones(yaw.shape, dtype=bool)
        values = []
        mean = lambda x: cv2.boxFilter(x, -1, (9, 9), normalize=True)
        for row in group:
            name, on = row["profile"], row["standard_generic_on"]
            profile = profiles[name]
            for lens in profile["lenses"]:
                shared &= project(
                    rays, lens, on, profile["seam_blend_deg"], embedded
                )[2]
            image = cv2.imread(
                str(folder / f"{seconds:g}-{name}-{'on' if on else 'off'}-{seam}.png")
            )
            a, b = np.split(
                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), 2, axis=1
            )
            ma, mb = mean(a), mean(b)
            va = np.maximum(mean(a * a) - ma * ma, 0)
            vb = np.maximum(mean(b * b) - mb * mb, 0)
            shared &= (va > 16) & (vb > 16)
            values.append((mean(a * b) - ma * mb) / np.sqrt(np.maximum(va * vb, 1e-9)))
        shared[:8] = shared[-8:] = False
        shared[:, :8] = shared[:, -8:] = False
        for row, ncc in zip(group, values):
            row["common_texture_pixels"] = int(shared.sum())
            row["common_texture_zncc_median"] = (
                float(np.median(ncc[shared])) if shared.any() else None
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("--times", default="20,40,79")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument(
        "--inspect", type=pathlib.Path, help="Explicit gyro-reframe executable"
    )
    parser.add_argument("--ffmpeg", type=pathlib.Path, help="Explicit FFmpeg executable")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=ROOT / "test-output/guard-overlap" / str(time.time_ns()),
    )
    args = parser.parse_args()
    args.inspect = resolve_tool(
        args.inspect,
        [
            ROOT / "dist/GyroReframe-lens/gyro-reframe.exe",
            ROOT / "gyro-reframe.exe",
            ROOT / "target/release/gyro-reframe.exe",
        ],
        "--inspect",
    )
    args.ffmpeg = resolve_tool(
        args.ffmpeg,
        [ROOT / "tools/ffmpeg/bin/ffmpeg.exe", ROOT / "ffmpeg/bin/ffmpeg.exe"],
        "--ffmpeg",
    )
    self_test()
    before = args.source.stat()
    metadata = json.loads(
        subprocess.check_output(
            [str(args.inspect), "inspect", str(args.source), "--json"]
        )
    )
    camera = metadata["camera"]
    assert camera in ("X4", "X5")
    profiles = {
        "v1": metadata["calibration"],
        "v3_mei": next(
            calibration
            for calibration in metadata["calibration_alternatives"]
            if calibration["lenses"][0].get("mei")
        ),
    }
    assert all(
        calibration["lens_type"] == {"X4": 71, "X5": 113}[camera]
        and calibration["reference_guard"] == "None"
        for calibration in profiles.values()
    )
    embedded = None
    if camera == "X5":
        file_profiles = metadata["provenance"]["embedded_optical_profiles"]
        bare = next(profile for profile in file_profiles if profile["name"] == "bare")
        cover = next(
            profile for profile in file_profiles if profile["name"] == "ProtectorA"
        )
        assert bare["polynomial"] and cover["polynomial"]
        assert bare["polynomial"][0] == cover["polynomial"][0] == 0
        assert bare["full_fov_degrees"] and cover["full_fov_degrees"]
        embedded = {"bare": bare, "cover": cover}
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seconds in map(float, args.times.split(",")):
        # Both maps come from one FFmpeg invocation and equal input time. Track80
        # declares stream0 rear; retain the exact frame pair, no inter-time flow.
        rear_first = metadata["provenance"]["video_track_rear_first"]
        assert rear_first is not None
        front, rear = (1, 0) if rear_first else (0, 1)
        filter_graph = (
            f"[0:v:{front}]scale={args.size}:{args.size}[a];"
            f"[0:v:{rear}]scale={args.size}:{args.size}[b];"
            "[a][b]hstack=shortest=1[out]"
        )
        command = [
            str(args.ffmpeg),
            "-v", "error",
            "-threads", "2",
            "-ss", str(seconds),
            "-i", str(args.source),
            "-filter_complex", filter_graph,
            "-map", "[out]",
            "-frames:v", "1",
            "-pix_fmt", "bgr24",
            "-f", "rawvideo",
            "pipe:1",
        ]
        pair = np.frombuffer(subprocess.check_output(command), np.uint8).reshape(
            args.size, 2 * args.size, 3
        )
        for name, profile in profiles.items():
            for corrected in [False, True]:
                for seam in [-90, 90]:
                    yaw, pitch = np.meshgrid(
                        np.deg2rad(seam + np.arange(-4, 4.0001, 0.125)),
                        np.deg2rad(np.arange(-40, 40.0001, 0.125)),
                    )
                    rays = np.stack(
                        [
                            np.cos(pitch) * np.sin(yaw),
                            np.sin(pitch),
                            np.cos(pitch) * np.cos(yaw),
                        ],
                        axis=-1,
                    )
                    strips, masks, canvases = [], [], []
                    for index, lens in enumerate(profile["lenses"]):
                        u, v, mask = project(
                            rays, lens, corrected, profile["seam_blend_deg"], embedded
                        )
                        strips.append(
                            cv2.remap(
                                pair[:, index * args.size : (index + 1) * args.size],
                                (u * args.size - 0.5).astype(np.float32),
                                (v * args.size - 0.5).astype(np.float32),
                                cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                            )
                        )
                        masks.append(mask)
                        canvases.append((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1))
                    valid = masks[0] & masks[1]
                    stat = metrics(*strips, valid)
                    canvas = canvases[0] & canvases[1]
                    stat.update(
                        {
                            "both_canvas_fraction": float(canvas.mean()),
                            "in_canvas_but_rejected_fraction": float(
                                (canvas & ~valid).mean()
                            ),
                            "time": seconds,
                            "profile": name,
                            "standard_generic_on": corrected,
                            "seam_yaw": seam,
                        }
                    )
                    rows.append(stat)
                    filename = (
                        f"{seconds:g}-{name}-{'on' if corrected else 'off'}-{seam}.png"
                    )
                    cv2.imwrite(str(args.output / filename), np.hstack(strips))
    after = args.source.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    add_common_texture_scores(rows, profiles, args.output, embedded)
    report = {
        "analytic_axis_projection_selftest_passed": True,
        "camera": camera,
        "correction_method": (
            "file145 post-distortion radius ratio (ProtectorA/bare); "
            "counterfactual on the supplied bare X5 recording"
            if embedded
            else "legacy generic X4 Standard angle composition"
        ),
        "embedded_pair": embedded,
        "source_name": args.source.name,
        "source_bytes": before.st_size,
        "source_size_mtime_unchanged": True,
        "times": args.times,
        "lens_decode_size": args.size,
        "grid_step_degrees": 0.125,
        "grid_yaw_seam_half_width_degrees": 4,
        "grid_pitch_degrees": [-40, 40],
        "dependencies": {
            "python": sys.version,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "inspect_executable": str(args.inspect),
            "ffmpeg_executable": str(args.ffmpeg),
        },
        "calibrations": profiles,
        "rows": rows,
        "limitations": [
            "One recording per camera; no fitted or physically validated optimum. "
            "X4 user-confirmed Standard, X5 supplied bare recording.",
            "Factory V1/V3 crop hypotheses, exposure differences and near-object "
            "parallax can dominate residuals.",
            "KLT rejects FB>=1.5px or motion>=32gridpixels(4degrees); accepted "
            "matches can be a favorable subset. Always compare counts/coverage.",
            "Common-texture ZNCC compares the exact same supported textured grid "
            "locations across all four variants; KLT feature subsets still vary.",
            "Same seek for both lens tracks; exact coded PTS is not exposed "
            "by this diagnostic.",
            "No depth/optical-flow correction or seam blending is used; "
            "each raw lens is sampled independently.",
        ],
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report_path)
    for name in profiles:
        for corrected in [False, True]:
            group = [
                row
                for row in rows
                if row["profile"] == name and row["standard_generic_on"] == corrected
            ]
            flows = [
                row["flow_median_degrees"]
                for row in group
                if "flow_median_degrees" in row
            ]
            correlations = [
                row["common_texture_zncc_median"]
                for row in group
                if row["common_texture_zncc_median"] is not None
            ]
            print(
                name,
                corrected,
                "median common ZNCC",
                np.median(correlations) if correlations else None,
                "median matched geodesic degrees",
                np.median(flows) if flows else None,
                "matches",
                sum(row["matches"] for row in group),
            )


if __name__ == "__main__":
    main()
