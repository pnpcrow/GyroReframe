//! Place a tracked raw-body ray within a perspective output, preserving roll/FOV.
use glam::{DQuat, DVec3};
use gyro_reframe::{model::View, render};
use std::f64::consts::{PI, TAU};

const PITCH_LIMIT: f64 = 89.;
const EPSILON: f64 = 1e-12;

#[derive(Clone, Copy, Debug)]
pub(super) struct Framing {
    pub view: View,
    /// Actual reverse-projected output coordinates, not the requested position.
    pub actual: [f32; 2],
    pub limited: bool,
}

struct Geometry {
    target: DVec3,
    previous: View,
    horizontal: f64,
    vertical: f64,
}

fn wrapped(value: f64) -> f64 {
    (value + PI).rem_euclid(TAU) - PI
}

fn near_yaw(yaw: f64, previous: f64) -> f64 {
    let delta = (yaw - previous.rem_euclid(360.) + 180.).rem_euclid(360.) - 180.;
    // Extremely large Euler values cannot retain a fractional-degree increment.
    // Use an equivalent finite canonical angle rather than losing the solution.
    if previous.abs() < 1e10 {
        previous + delta
    } else {
        yaw
    }
}

impl Geometry {
    fn project(&self, view: View) -> Option<[f64; 2]> {
        let local = render::view_rotation(view).inverse() * self.target;
        if !local.is_finite() || local.z <= EPSILON {
            return None;
        }
        let point = [
            0.5 + local.x / local.z / self.horizontal * 0.5,
            0.5 - local.y / local.z / self.vertical * 0.5,
        ];
        point.iter().all(|v| v.is_finite()).then_some(point)
    }

    fn solve(&self, position: [f64; 2]) -> Option<(View, [f64; 2])> {
        let ray = DVec3::new(
            (2. * position[0] - 1.) * self.horizontal,
            (1. - 2. * position[1]) * self.vertical,
            1.,
        )
        .normalize();
        let b = DQuat::from_rotation_z(self.previous.roll.to_radians()) * ray;
        let radius = b.y.hypot(b.z);
        if !radius.is_finite() || radius <= EPSILON || self.target.y.abs() > radius + EPSILON {
            return None;
        }
        let alpha = (self.target.y / radius).clamp(-1., 1.).asin();
        let phase = b.y.atan2(b.z);
        let limit = PITCH_LIMIT.to_radians();
        let previous_rotation = render::view_rotation(self.previous);
        let mut best: Option<(f64, View, [f64; 2])> = None;
        for pitch in [wrapped(alpha - phase), wrapped(PI - alpha - phase)] {
            if pitch.abs() > limit + EPSILON {
                continue;
            }
            let pitch = pitch.clamp(-limit, limit);
            let (sin, cos) = pitch.sin_cos();
            let z = -b.y * sin + b.z * cos;
            let yaw = if self.target.x.hypot(self.target.z) <= EPSILON && b.x.hypot(z) <= EPSILON {
                self.previous.yaw
            } else {
                near_yaw(
                    (self.target.x.atan2(self.target.z) - b.x.atan2(z)).to_degrees(),
                    self.previous.yaw,
                )
            };
            let view = View {
                yaw,
                pitch: pitch.to_degrees(),
                ..self.previous
            };
            let Some(actual) = self.project(view) else {
                continue;
            };
            // Verify the analytic branch independently through forward camera
            // projection; a tolerated asin/clamp roundoff must not fake a fit.
            if actual
                .iter()
                .zip(position)
                .any(|(a, b)| (a - b).abs() > 1e-7)
            {
                continue;
            }
            let distance = render::view_rotation(view).angle_between(previous_rotation);
            if distance.is_finite() && best.as_ref().is_none_or(|best| distance < best.0) {
                best = Some((distance, view, actual));
            }
        }
        best.map(|(_, view, actual)| (view, actual))
    }

    fn finish(&self, view: View, actual: [f64; 2], limited: bool) -> Option<Framing> {
        // A clamped polar aim can be unable to show the target at all for an
        // extreme aspect/FOV. Return failure instead of a false on-screen point.
        if actual
            .iter()
            .any(|v| !v.is_finite() || *v < -1e-7 || *v > 1. + 1e-7)
        {
            return None;
        }
        Some(Framing {
            view,
            actual: actual.map(|v| v as f32),
            limited,
        })
    }
}

/// Target and compensation use the exact same source frame. The requested
/// position is normalized XY with0,0 at the output's top-left edge. When a fixed
/// roll/pitch limit prevents placement, move toward center and report the actual
/// result. An exact pole may require a clamped center aim, since center itself
/// cannot be reached with pitch restricted to±89degrees.
pub(super) fn frame_target(
    target: DVec3,
    compensation: DQuat,
    view: View,
    aspect: f64,
    position: [f32; 2],
) -> Option<Framing> {
    let target_length = target.length_squared();
    let rotation_length = compensation.length_squared();
    if !target.is_finite()
        || !target_length.is_finite()
        || target_length <= 1e-24
        || !compensation.is_finite()
        || !rotation_length.is_finite()
        || rotation_length <= EPSILON
        || ![view.yaw, view.pitch, view.roll, view.fov, aspect]
            .iter()
            .all(|v| v.is_finite())
        || view.pitch.abs() > 90.
        || view.fov <= 0.
        || view.fov >= 180.
        || aspect <= 0.
        || !position
            .iter()
            .all(|v| v.is_finite() && (0. ..=1.).contains(v))
    {
        return None;
    }
    let horizontal = (view.fov.to_radians() * 0.5).tan();
    let vertical = horizontal / aspect;
    if !horizontal.is_finite() || horizontal <= 0. || !vertical.is_finite() || vertical <= 0. {
        return None;
    }
    let geometry = Geometry {
        target: compensation.normalize().inverse() * (target / target_length.sqrt()),
        previous: view,
        horizontal,
        vertical,
    };
    let desired = position.map(f64::from);
    if let Some((view, actual)) = geometry.solve(desired) {
        return geometry.finish(view, actual, false);
    }
    let center = [0.5, 0.5];
    let Some(mut best) = geometry.solve(center) else {
        let target = geometry.target;
        let yaw = if target.x.hypot(target.z) <= EPSILON {
            view.yaw
        } else {
            near_yaw(target.x.atan2(target.z).to_degrees(), view.yaw)
        };
        let view = View {
            yaw,
            pitch: target
                .y
                .clamp(-1., 1.)
                .asin()
                .to_degrees()
                .clamp(-PITCH_LIMIT, PITCH_LIMIT),
            ..view
        };
        return geometry.finish(view, geometry.project(view)?, true);
    };
    let (mut low, mut high) = (0., 1.);
    for _ in 0..52 {
        let fraction = (low + high) * 0.5;
        let point = [
            0.5 + (desired[0] - 0.5) * fraction,
            0.5 + (desired[1] - 0.5) * fraction,
        ];
        if let Some(solution) = geometry.solve(point) {
            low = fraction;
            best = solution;
        } else {
            high = fraction;
        }
    }
    geometry.finish(best.0, best.1, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body_at(yaw: f64, pitch: f64) -> DVec3 {
        render::view_rotation(View {
            yaw,
            pitch,
            ..View::default()
        }) * DVec3::Z
    }

    // Keep the inverse check in matrix/vector form, separate from the solver's
    // trigonometric pitch branches and its private reverse-projection helper.
    fn projected(target: DVec3, compensation: DQuat, view: View, aspect: f64) -> [f64; 2] {
        let matrix = glam::DMat3::from_quat(compensation.normalize() * render::view_rotation(view));
        let local = matrix.transpose() * target.normalize();
        assert!(local.z > 0.);
        let focal = 1. / (view.fov.to_radians() * 0.5).tan();
        [
            0.5 + 0.5 * local.x / local.z * focal,
            0.5 - 0.5 * local.y / local.z * focal * aspect,
        ]
    }

    fn assert_actual(target: DVec3, comp: DQuat, aspect: f64, result: Framing) {
        let actual = projected(target, comp, result.view, aspect);
        for (a, b) in actual.into_iter().zip(result.actual) {
            assert!((a - f64::from(b)).abs() < 2e-7);
        }
        assert!(result.view.pitch.abs() <= PITCH_LIMIT);
    }

    #[test]
    fn center_matches_legacy_aim_and_preserves_roll_fov_and_yaw_continuity() {
        let comp = DQuat::from_euler(glam::EulerRot::YXZ, 1.7, -0.6, 0.3);
        let mut view = View {
            yaw: 177.,
            pitch: 13.,
            roll: 47.,
            fov: 83.,
        };
        for yaw in [179., 181., 184., 179.] {
            for pitch in [-88., -30., 0., 45., 88.] {
                let target = comp * body_at(yaw, pitch);
                let result = frame_target(target, comp, view, 16. / 9., [0.5, 0.5]).unwrap();
                assert!(!result.limited);
                assert!((result.view.yaw - yaw).abs() < 1e-8);
                assert!((result.view.pitch - pitch).abs() < 1e-8);
                assert_eq!(result.view.roll, view.roll);
                assert_eq!(result.view.fov, view.fov);
                assert_actual(target, comp, 16. / 9., result);
                view = result.view;
            }
        }
    }

    #[test]
    fn exact_placement_covers_zoom_portrait_roll_and_nonidentity_compensation() {
        let comp = DQuat::from_euler(glam::EulerRot::YXZ, -2.5, 0.4, -0.9);
        for aspect in [9. / 16., 1., 16. / 9.] {
            for fov in [20., 65., 110., 150.] {
                for roll in [-170., -45., 0., 38., 170.] {
                    let known = View {
                        yaw: 179.,
                        pitch: 24.,
                        roll,
                        fov,
                    };
                    for position in [[0.1, 0.2], [0.33, 0.67], [0.5, 0.5], [0.85, 0.8], [0., 1.]] {
                        let tangent = (fov.to_radians() * 0.5).tan();
                        let ray = DVec3::new(
                            (2. * f64::from(position[0]) - 1.) * tangent,
                            (1. - 2. * f64::from(position[1])) * tangent / aspect,
                            1.,
                        )
                        .normalize();
                        let target = comp * render::view_rotation(known) * ray;
                        let result = frame_target(target, comp, known, aspect, position).unwrap();
                        assert!(!result.limited);
                        assert!(
                            render::view_rotation(result.view)
                                .angle_between(render::view_rotation(known))
                                < 1e-6
                        );
                        assert_eq!(result.view.roll, roll);
                        assert_eq!(result.view.fov, fov);
                        let actual = projected(target, comp, result.view, aspect);
                        assert!((actual[0] - f64::from(position[0])).abs() < 1e-7);
                        assert!((actual[1] - f64::from(position[1])).abs() < 1e-7);
                        assert_actual(target, comp, aspect, result);
                    }
                }
            }
        }
    }

    #[test]
    fn moving_target_updates_aim_and_retains_the_requested_screen_position() {
        let comp = DQuat::from_euler(glam::EulerRot::YXZ, -0.7, 0.4, 0.2);
        let position = [0.33, 0.6];
        let mut previous = View {
            yaw: 170.,
            pitch: -20.,
            roll: 20.,
            fov: 75.,
        };
        for (yaw, pitch) in [
            (170., -55.),
            (176., -30.),
            (-178., 0.),
            (-170., 45.),
            (178., 55.),
        ] {
            let target = comp * body_at(yaw, pitch);
            let framed = frame_target(target, comp, previous, 16. / 9., position).unwrap();
            assert!(!framed.limited);
            let actual = projected(target, comp, framed.view, 16. / 9.);
            assert!((actual[0] - f64::from(position[0])).abs() < 1e-7);
            assert!((actual[1] - f64::from(position[1])).abs() < 1e-7);
            assert!((framed.view.yaw - previous.yaw).abs() <= 180.);
            assert_eq!(framed.view.roll, previous.roll);
            assert_eq!(framed.view.fov, previous.fov);
            assert_actual(target, comp, 16. / 9., framed);
            previous = framed.view;
        }
    }

    #[test]
    fn infeasible_horizontal_offset_moves_toward_center_without_flipping() {
        let target = body_at(179., 85.);
        let view = View {
            yaw: 178.,
            pitch: 85.,
            roll: 0.,
            fov: 90.,
        };
        let result = frame_target(target, DQuat::IDENTITY, view, 16. / 9., [0.9, 0.5]).unwrap();
        assert!(result.limited);
        assert!(result.actual[0] > 0.5 && result.actual[0] < 0.9);
        assert!((result.actual[1] - 0.5).abs() < 1e-6);
        assert!((result.view.yaw - view.yaw).abs() < 100.);
        assert_eq!(result.view.roll, view.roll);
        assert_eq!(result.view.fov, view.fov);
        assert_actual(target, DQuat::IDENTITY, 16. / 9., result);
    }

    #[test]
    fn alternate_pitch_branches_choose_the_previous_camera_orientation() {
        let comp = DQuat::from_rotation_y(0.8);
        let known = View {
            yaw: 172.,
            pitch: 80.,
            roll: -35.,
            fov: 100.,
        };
        let position = [0.8, 0.1];
        let aspect = 9. / 16.;
        let t = (known.fov.to_radians() * 0.5).tan();
        let ray = DVec3::new(
            (2. * f64::from(position[0]) - 1.) * t,
            (1. - 2. * f64::from(position[1])) * t / aspect,
            1.,
        )
        .normalize();
        let target = comp * render::view_rotation(known) * ray;
        let result = frame_target(target, comp, known, aspect, position).unwrap();
        assert!(!result.limited);
        assert!(
            render::view_rotation(result.view).angle_between(render::view_rotation(known)) < 1e-6
        );
        assert_actual(target, comp, aspect, result);
    }

    #[test]
    fn exact_poles_use_an_honest_limited_center_fallback_and_stable_yaw() {
        for target in [DVec3::Y, -DVec3::Y] {
            for roll in [0., 45., 90., -135.] {
                let previous = View {
                    yaw: 123.,
                    pitch: target.y * 88.,
                    roll,
                    fov: 90.,
                };
                let result =
                    frame_target(target, DQuat::IDENTITY, previous, 16. / 9., [0.5, 0.5]).unwrap();
                assert!(result.limited);
                assert_eq!(result.view.yaw, previous.yaw);
                assert_eq!(result.view.pitch, target.y * 89.);
                assert!(result.actual.iter().all(|v| (0. ..=1.).contains(v)));
                assert_actual(target, DQuat::IDENTITY, 16. / 9., result);
            }
        }
        assert!(
            frame_target(
                DVec3::Y,
                DQuat::IDENTITY,
                View {
                    fov: 10.,
                    ..View::default()
                },
                10000.,
                [0.5, 0.5]
            )
            .is_none()
        );
    }

    #[test]
    fn malformed_geometry_or_positions_return_none() {
        for target in [DVec3::ZERO, DVec3::splat(f64::NAN), DVec3::splat(f64::MAX)] {
            assert!(
                frame_target(target, DQuat::IDENTITY, View::default(), 1., [0.5, 0.5]).is_none()
            );
        }
        for comp in [
            DQuat::from_xyzw(0., 0., 0., 0.),
            DQuat::from_xyzw(f64::NAN, 0., 0., 1.),
            DQuat::from_xyzw(f64::MAX, 0., 0., 1.),
        ] {
            assert!(frame_target(DVec3::Z, comp, View::default(), 1., [0.5, 0.5]).is_none());
        }
        for position in [[-0.01, 0.5], [1.01, 0.5], [0.5, f32::NAN]] {
            assert!(
                frame_target(DVec3::Z, DQuat::IDENTITY, View::default(), 1., position).is_none()
            );
        }
        for aspect in [0., -1., f64::NAN, f64::INFINITY, 1e-320] {
            assert!(
                frame_target(
                    DVec3::Z,
                    DQuat::IDENTITY,
                    View::default(),
                    aspect,
                    [0.5, 0.5]
                )
                .is_none()
            );
        }
        for view in [
            View {
                yaw: f64::NAN,
                ..View::default()
            },
            View {
                pitch: 91.,
                ..View::default()
            },
            View {
                fov: 180.,
                ..View::default()
            },
            View {
                fov: 0.,
                ..View::default()
            },
        ] {
            assert!(frame_target(DVec3::Z, DQuat::IDENTITY, view, 1., [0.5, 0.5]).is_none());
        }
    }
}
