"""Independent saved-camera interpolation shared by research validators.

No application code is imported. Missing smooth_follow means false. Only yaw and
pitch of a pair of follow keys use the specified monotone Hermite tangents;
roll/FOV and all other pairs retain the legacy smoothstep interpolation.
"""

from __future__ import annotations

import bisect
import math

COMPONENTS = ("yaw", "pitch", "roll", "fov")


def wrapped_delta(a: float, b: float) -> float:
    return (b - a + 180.0) % 360.0 - 180.0


def harmonic_slope(left: float, right: float) -> float:
    if left * right > 0 and math.isfinite(left) and math.isfinite(right):
        # Match Rust's reciprocal formulation and floating-point operation order.
        return 2.0 / (1.0 / left + 1.0 / right)
    return 0.0


class CameraPath:
    def __init__(self, keys: list[dict]):
        if not keys:
            raise ValueError("Camera path requires at least one key")
        self.keys = keys
        self.times = [float(key["time"]) for key in keys]
        if any(not math.isfinite(time) for time in self.times):
            raise ValueError("Nonfinite camera-key time")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("Camera-key times must be strictly increasing")
        for key in keys:
            if not isinstance(key.get("smooth_follow", False), bool):
                raise TypeError("smooth_follow must be a JSON boolean")
            if any(not math.isfinite(key["view"][name]) for name in COMPONENTS):
                raise ValueError("Nonfinite camera control")

    def secant(self, index: int, name: str) -> float:
        a, b = self.keys[index], self.keys[index + 1]
        delta = (
            wrapped_delta(a["view"][name], b["view"][name])
            if name == "yaw"
            else b["view"][name] - a["view"][name]
        )
        return delta / (self.times[index + 1] - self.times[index])

    def view(self, time: float) -> dict:
        index = bisect.bisect_left(self.times, time)
        if index == 0:
            return dict(self.keys[0]["view"])
        if index == len(self.keys):
            return dict(self.keys[-1]["view"])
        pair = index - 1
        a, b = self.keys[pair], self.keys[index]
        h = self.times[index] - self.times[pair]
        t = max(0.0, min(1.0, (time - self.times[pair]) / h))
        smoothstep = t * t * (3.0 - 2.0 * t)
        follow_pair = a.get("smooth_follow", False) and b.get("smooth_follow", False) and h > 1e-9
        result = {}
        for name in COMPONENTS:
            value = a["view"][name]
            delta = (
                wrapped_delta(value, b["view"][name])
                if name in ("yaw", "roll")
                else b["view"][name] - value
            )
            change = delta * smoothstep
            if follow_pair and name in ("yaw", "pitch"):
                secant = delta / h
                slope_a = (
                    harmonic_slope(self.secant(pair - 1, name), secant)
                    if pair > 0 and self.keys[pair - 1].get("smooth_follow", False)
                    else 0.0
                )
                slope_b = (
                    harmonic_slope(secant, self.secant(index, name))
                    if index + 1 < len(self.keys)
                    and self.keys[index + 1].get("smooth_follow", False)
                    else 0.0
                )
                change += h * t * (1.0 - t) * ((1.0 - t) * slope_a - t * slope_b)
            result[name] = value + change
        return result


def interpolation_self_test() -> None:
    def keys(values, follow=True, times=None):
        times = times or list(range(len(values)))
        return [
            {
                "time": time,
                "smooth_follow": follow,
                "view": {"yaw": value, "pitch": value, "roll": value, "fov": 70 + value},
            }
            for time, value in zip(times, values)
        ]

    # Equal positive secants make the interior follow segment exactly linear.
    linear = CameraPath(keys([0, 10, 20, 30]))
    assert abs(linear.view(1.25)["yaw"] - 12.5) < 1e-12
    assert abs(linear.view(1.25)["pitch"] - 12.5) < 1e-12
    assert abs(linear.view(1.25)["roll"] - 11.5625) < 1e-12
    assert abs(linear.view(1.25)["fov"] - 81.5625) < 1e-12
    assert abs(linear.view(0.25)["yaw"] - 1.09375) < 1e-12
    assert abs(linear.view(2.75)["yaw"] - 28.90625) < 1e-12
    # Unequal time spans still use the requested unweighted harmonic mean.
    uneven = CameraPath(keys([0, 10, 20, 40], times=[0, 2, 3, 5]))
    assert abs(uneven.view(2.5)["pitch"] - 175 / 12) < 1e-12
    # A sign change produces a zero tangent at the local extremum.
    turn = CameraPath(keys([0, 10, 0, -10]))
    assert abs(turn.view(1.5)["pitch"] - 6.25) < 1e-12
    assert harmonic_slope(0, 10) == harmonic_slope(-1, 1) == 0
    # A manual neighbor cuts only its adjacent endpoint tangent.
    cut = keys([0, 10, 20, 30])
    cut[0]["smooth_follow"] = False
    assert abs(CameraPath(cut).view(1.25)["pitch"] - 11.09375) < 1e-12
    cut[1]["smooth_follow"] = False
    assert abs(CameraPath(cut).view(1.25)["pitch"] - 11.5625) < 1e-12
    seam = CameraPath(keys([179, -179, -177, -175]))
    assert abs(seam.view(1.25)["yaw"] + 178.5) < 1e-12
    old = keys([0, 10, 20, 30], follow=False)
    missing = [
        {name: value for name, value in key.items() if name != "smooth_follow"} for key in old
    ]
    for time in [-1, 0, 0.25, 1.25, 3, 4]:
        assert CameraPath(old).view(time) == CameraPath(missing).view(time)
    tiny = CameraPath(keys([0, 10, 20, 30], times=[0, 1e-10, 2e-10, 3e-10]))
    assert abs(tiny.view(1.25e-10)["pitch"] - 11.5625) < 1e-12


if __name__ == "__main__":
    interpolation_self_test()
    print("saved-camera interpolation: all known-slope/boundary assertions passed")
