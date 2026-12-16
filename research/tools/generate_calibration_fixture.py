"""Generate numerical calibration input. This contains NO measured camera data.

Usage: python research/tools/generate_calibration_fixture.py output-session.json
Only the Python standard library is required. The output must not be distributed
or selected as an actual X3/X4/X5 lens calibration.
"""
import json
import math
import pathlib
import sys


def body_ray(theta, azimuth, pose):
    x = math.sin(theta) * math.cos(azimuth)
    y = math.sin(theta) * math.sin(azimuth)
    z = math.cos(theta)
    yaw, pitch, roll = [math.radians(value) for value in pose]
    x, y = math.cos(roll) * x - math.sin(roll) * y, math.sin(roll) * x + math.cos(roll) * y
    y, z = math.cos(pitch) * y + math.sin(pitch) * z, -math.sin(pitch) * y + math.cos(pitch) * z
    return [math.cos(yaw) * x + math.sin(yaw) * z, y, -math.sin(yaw) * x + math.cos(yaw) * z]


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    lenses = []
    for index, pose in enumerate(([0.4, -0.8, 0.2], [179.3, 0.5, -0.4])):
        center = ([0.492, 0.506], [0.507, 0.489])[index]
        observations = []
        for validation, rings in [(False, [.06, .2, .4, .6, .8, 1.]), (True, [.08, .3, .5, .7, .92, 1.])]:
            for t in rings:
                for direction in range(8):
                    azimuth = (direction + (0.3 if validation else 0.0)) * math.tau / 8
                    theta = math.radians(100) * t
                    rho = .39 * t + .03 * t ** 3 + .01 * t ** 5
                    pixel = [(center[0] + math.cos(azimuth) * rho) * 1024 - .5,
                             (center[1] - math.sin(azimuth) * rho) * 1024 - .5]
                    if validation:
                        # Independent synthetic residual; never used by the fit.
                        pixel[0] += .08 * math.sin(azimuth * 3 + t)
                        pixel[1] += .08 * math.cos(azimuth * 2 - t)
                    observations.append(dict(ray=body_ray(theta, azimuth, pose), pixel=pixel, validation=validation))
        lenses.append(dict(image_size=[1024, 1024], rotation=pose, fov=200., observations=observations))
    session = dict(version=1, name="Synthetic numerical fixture - NOT camera calibration", camera="X5", guard="Premium",
                   provenance="SYNTHETIC generated rays/pixels; no camera or guard has been measured. Fixed poses are synthetic.", lenses=lenses)
    path = pathlib.Path(sys.argv[1])
    with path.open("x", encoding="utf-8") as output:
        json.dump(session, output, indent=2, allow_nan=False)
        output.write("\n")
    print(path.resolve())


if __name__ == "__main__":
    main()
