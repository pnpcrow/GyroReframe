//! Output-only composition: retain the tracker's real target independently of
//! the displayed camera axis, including while identity is being checked again.
use super::composition;
use glam::{DQuat, DVec3};
use gyro_reframe::{model::View, render, tracking::LiveTrackingUpdate};
mod motion;
pub(super) use motion::Response;

#[derive(Clone, Copy, Debug)]
pub(super) struct FramingInput {
    pub id: u64,
    /// Actual raw-body target from the centered tracker, never the framed axis.
    pub target: DVec3,
    /// Current output controls and a continuity reference for the solver.
    pub reference: View,
    /// Centered tracking view, used only if confirmed placement cannot be solved.
    pub centered: View,
    pub compensation: DQuat,
    pub orientation: DQuat,
    pub aspect: f64,
    pub position: [f32; 2],
    pub response: Response,
    pub paused_edit: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct AppliedFraming {
    pub id: u64,
    pub target: DVec3,
    pub requested: [f32; 2],
    /// Reverse-projected location in the actual final view. Off-screen points
    /// remain outside 0..1. A target behind the camera has no projected location.
    pub actual: Option<[f32; 2]>,
    /// Exact camera solution before the motion filter, for reverse projection.
    pub goal_view: View,
    pub smoothing: bool,
    pub limited: bool,
    /// Composition and camera holds never turn a missing observation into a match.
    pub confirmed: bool,
}

#[derive(Clone, Copy)]
struct HeldOutput {
    id: u64,
    world_axis: DVec3,
}

#[derive(Default)]
pub(super) struct Framer {
    held: Option<HeldOutput>,
    motion: motion::Motion,
}

fn world_view(axis: DVec3, basis: DQuat, reference: View) -> View {
    let direction = (basis.inverse() * axis).normalize();
    let yaw = direction.x.atan2(direction.z).to_degrees();
    let yaw = if reference.yaw.abs() < 1e10 {
        reference.yaw + (yaw - reference.yaw + 180.).rem_euclid(360.) - 180.
    } else {
        yaw
    };
    View {
        yaw,
        pitch: direction.y.clamp(-1., 1.).asin().to_degrees(),
        ..reference
    }
}

fn safe_rotation(rotation: DQuat) -> DQuat {
    let length = rotation.length_squared();
    if rotation.is_finite() && length.is_finite() && length >= 1e-12 {
        rotation.normalize()
    } else {
        DQuat::IDENTITY
    }
}

fn actual_position(
    target: DVec3,
    compensation: DQuat,
    view: View,
    aspect: f64,
) -> Option<[f32; 2]> {
    let length = target.length_squared();
    if !target.is_finite()
        || !length.is_finite()
        || length <= 1e-24
        || ![view.yaw, view.pitch, view.roll, view.fov, aspect]
            .iter()
            .all(|value| value.is_finite())
        || view.fov <= 0.
        || view.fov >= 180.
        || aspect <= 0.
    {
        return None;
    }
    let local = (compensation * render::view_rotation(view)).inverse() * (target / length.sqrt());
    if !local.is_finite() || local.z <= 1e-12 {
        return None;
    }
    let tangent = (view.fov.to_radians() * 0.5).tan();
    let point = [
        (0.5 + local.x / local.z / tangent * 0.5) as f32,
        (0.5 - local.y / local.z / tangent * aspect * 0.5) as f32,
    ];
    point.iter().all(|value| value.is_finite()).then_some(point)
}

impl Framer {
    /// Restore the picture the user actually saw, rather than an unaccepted
    /// lookahead result. This changes camera hold state, never object evidence.
    pub fn restore_picture(
        &mut self,
        id: u64,
        time: f64,
        view: View,
        compensation: DQuat,
        orientation: DQuat,
        confirmed: bool,
    ) {
        if confirmed {
            self.motion.restore(time);
        } else {
            self.motion.hold(time);
        }
        self.held = Some(HeldOutput {
            id,
            world_axis: render::sensor_rotation(safe_rotation(orientation))
                * safe_rotation(compensation)
                * render::view_rotation(view)
                * DVec3::Z,
        });
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn apply(
        &mut self,
        input: FramingInput,
        update: &mut LiveTrackingUpdate,
    ) -> (View, AppliedFraming) {
        if self.held.is_some_and(|held| held.id != input.id) {
            self.reset();
        }
        let compensation = safe_rotation(input.compensation);
        // Match ObjectWorker's telemetry right/down to renderer right/up bridge.
        let sensor = render::sensor_rotation(safe_rotation(input.orientation));
        let basis = sensor * compensation;
        let confirmed = update.view.is_some();
        let mut limited = false;
        let mut smoothing = false;
        let mut solved_actual = None;
        let goal_view;
        let view = if confirmed {
            let framed = composition::frame_target(
                input.target,
                compensation,
                input.reference,
                input.aspect,
                input.position,
            );
            goal_view = if let Some(framed) = framed {
                limited = framed.limited;
                solved_actual = Some(framed.actual);
                framed.view
            } else {
                limited = true;
                View {
                    yaw: input.centered.yaw,
                    pitch: input.centered.pitch,
                    ..input.reference
                }
            };
            let goal = basis * render::view_rotation(goal_view) * DVec3::Z;
            let axis = self.motion.follow(
                update.time,
                self.held.map_or(goal, |held| held.world_axis),
                goal,
                input.response,
                input.paused_edit,
            );
            smoothing = axis.distance(goal) > 1e-9;
            let view = if smoothing {
                world_view(axis, basis, input.reference)
            } else {
                goal_view
            };
            self.held = Some(HeldOutput {
                id: input.id,
                world_axis: axis,
            });
            update.view = Some(view);
            view
        } else if let Some(held) = self.held {
            self.motion.hold(update.time);
            goal_view = world_view(held.world_axis, basis, input.reference);
            goal_view
        } else {
            // A new selection with no confirmed output cannot inherit another
            // target's held axis or invent a centered confirmation.
            self.motion.hold(update.time);
            goal_view = input.reference;
            self.held = Some(HeldOutput {
                id: input.id,
                world_axis: sensor
                    * compensation
                    * render::view_rotation(input.reference)
                    * DVec3::Z,
            });
            input.reference
        };
        let actual = if smoothing || solved_actual.is_none() {
            actual_position(input.target, compensation, view, input.aspect)
        } else {
            solved_actual
        };
        limited |= !smoothing
            && actual.is_none_or(|point| {
                point.iter().zip(input.position).any(|(actual, desired)| {
                    !desired.is_finite() || (*actual - desired).abs() > 1e-5
                })
            });
        (
            view,
            AppliedFraming {
                id: input.id,
                target: input.target,
                requested: input.position,
                actual,
                goal_view,
                smoothing,
                limited,
                confirmed,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(id: u64) -> FramingInput {
        let reference = View {
            yaw: 28.,
            pitch: -19.,
            roll: 17.,
            fov: 84.,
        };
        let compensation = DQuat::from_rotation_y(0.8) * DQuat::from_rotation_z(-0.3);
        FramingInput {
            id,
            target: compensation * render::view_rotation(reference) * DVec3::Z,
            reference,
            centered: reference,
            compensation,
            orientation: DQuat::from_rotation_x(0.2),
            aspect: 16. / 9.,
            position: [0.25, 0.5],
            response: Response::Normal,
            paused_edit: false,
        }
    }

    fn update(confirmed: bool) -> LiveTrackingUpdate {
        LiveTrackingUpdate {
            time: 1.,
            view: confirmed.then_some(View::default()),
            confidence: 0.87,
            lost_at: None,
        }
    }

    fn assert_same_axis(a: View, b: View) {
        assert!(
            (render::view_rotation(a) * DVec3::Z)
                .abs_diff_eq(render::view_rotation(b) * DVec3::Z, 1e-12)
        );
    }

    #[test]
    fn recovery_keeps_identity_separate_and_freezes_the_actual_axis_on_second_loss() {
        let mut framer = Framer::default();
        let input = input(44);
        let (original, _) = framer.apply(input, &mut update(true));
        let mut hidden = update(false);
        hidden.time = 1.2;
        framer.apply(input, &mut hidden);
        let changed = FramingInput {
            target: DQuat::from_rotation_y(0.6) * input.target,
            reference: original,
            ..input
        };
        let mut resumed = update(true);
        resumed.time = 3.;
        let (first, evidence) = framer.apply(changed, &mut resumed);
        assert_same_axis(first, original);
        assert!(evidence.smoothing && evidence.confirmed && !evidence.limited);
        assert_eq!(evidence.target, changed.target);
        assert_ne!(evidence.actual, Some(changed.position));
        assert_eq!(resumed.view, Some(first));
        assert_eq!(
            actual_position(
                changed.target,
                changed.compensation,
                evidence.goal_view,
                changed.aspect
            ),
            Some(changed.position)
        );
        resumed.time += 0.125;
        let (partial, mid) = framer.apply(changed, &mut resumed);
        assert_ne!(partial.yaw, first.yaw);
        assert!(mid.smoothing);
        assert_eq!(
            mid.actual,
            actual_position(
                changed.target,
                changed.compensation,
                partial,
                changed.aspect
            )
        );
        let mut lost = update(false);
        lost.time = 3.2;
        let (hold, status) = framer.apply(changed, &mut lost);
        assert_same_axis(hold, partial);
        assert!(!status.confirmed && lost.view.is_none());
        let (next, status) = framer.apply(FramingInput { id: 45, ..changed }, &mut update(true));
        assert!(!status.smoothing);
        assert_same_axis(next, status.goal_view);
    }

    #[test]
    fn camera_world_direction_survives_gyro_motion_without_filtering_user_controls() {
        let mut framer = Framer::default();
        let mut frame = input(9);
        frame.position = [0.5, 0.5];
        let (start, _) = framer.apply(frame, &mut update(true));
        let world = render::sensor_rotation(frame.orientation)
            * frame.compensation
            * render::view_rotation(start)
            * DVec3::Z;
        frame.orientation = DQuat::from_rotation_y(0.94) * DQuat::from_rotation_z(0.3);
        let sensor = render::sensor_rotation(frame.orientation);
        frame.target = sensor.inverse() * world;
        frame.compensation = DQuat::from_rotation_x(0.18);
        frame.reference.fov = 47.;
        frame.reference.roll = -25.;
        let mut observation = update(true);
        observation.time += 0.05;
        let (end, _) = framer.apply(frame, &mut observation);
        let axis = sensor * frame.compensation * render::view_rotation(end) * DVec3::Z;
        assert!(world.abs_diff_eq(axis, 1e-10));
        assert_eq!((end.fov, end.roll), (47., -25.));
    }

    #[test]
    fn confirmed_output_places_real_target_and_duplicate_time_can_change_composition() {
        let input = input(7);
        let mut framer = Framer::default();
        let mut observation = update(true);
        let (view, applied) = framer.apply(input, &mut observation);
        let matrix = glam::DMat3::from_quat(input.compensation * render::view_rotation(view));
        let ray = matrix.transpose() * input.target;
        let scale = 0.5 / (view.fov.to_radians() * 0.5).tan();
        assert!((0.5 + ray.x / ray.z * scale - 0.25).abs() < 1e-7);
        assert!((0.5 - ray.y / ray.z * scale * input.aspect - 0.5).abs() < 1e-7);
        assert_eq!(view.roll, input.reference.roll);
        assert_eq!(view.fov, input.reference.fov);
        assert_eq!(applied.target, input.target);
        assert_eq!(applied.requested, [0.25, 0.5]);
        assert!(applied.actual.unwrap()[0] < 0.251);
        assert!(applied.confirmed && !applied.limited);
        assert_eq!(observation.view.unwrap().yaw, view.yaw);
        let (_, reapplied) = framer.apply(
            FramingInput {
                position: [0.75, 0.5],
                reference: view,
                paused_edit: true,
                ..input
            },
            &mut observation,
        );
        assert!((reapplied.actual.unwrap()[0] - 0.75).abs() < 1e-6);
        assert_eq!(observation.time, 1.);
        assert_eq!(observation.confidence, 0.87);
        assert_eq!(observation.lost_at, None);
    }

    #[test]
    fn pending_position_change_holds_last_output_without_creating_confirmation() {
        let input = input(7);
        let mut framer = Framer::default();
        let (confirmed, _) = framer.apply(input, &mut update(true));
        let mut missing = update(false);
        missing.time = 1.2;
        let (held, applied) = framer.apply(
            FramingInput {
                position: [0.75, 0.2],
                // Stale queued centered yaw/pitch must not replace the newer
                // worker-owned framed axis.
                reference: input.centered,
                ..input
            },
            &mut missing,
        );
        assert_same_axis(held, confirmed);
        assert!((applied.actual.unwrap()[0] - 0.25).abs() < 1e-6);
        assert_eq!(applied.requested, [0.75, 0.2]);
        assert!(applied.limited && !applied.confirmed);
        assert!(missing.view.is_none());
        assert_eq!(missing.lost_at, None);
        assert_eq!(missing.time, 1.2);
    }

    #[test]
    fn pending_axis_is_transported_across_sensor_and_stabilization_changes() {
        let input = input(7);
        let mut framer = Framer::default();
        let (first, _) = framer.apply(input, &mut update(true));
        let old_sensor = render::sensor_rotation(input.orientation);
        let old_world_axis =
            old_sensor * input.compensation * render::view_rotation(first) * DVec3::Z;
        let orientation = DQuat::from_rotation_y(1.3)
            * DQuat::from_rotation_x(-0.5)
            * DQuat::from_rotation_z(0.4);
        let sensor = render::sensor_rotation(orientation);
        let compensation = DQuat::from_rotation_x(0.6) * DQuat::from_rotation_z(-0.8);
        let reference = View {
            roll: -28.,
            fov: 63.,
            ..first
        };
        let (held, applied) = framer.apply(
            FramingInput {
                orientation,
                compensation,
                target: sensor.inverse() * old_sensor * input.target,
                reference,
                position: [0.8, 0.8],
                ..input
            },
            &mut update(false),
        );
        let world_axis = sensor * compensation * render::view_rotation(held) * DVec3::Z;
        assert!(world_axis.abs_diff_eq(old_world_axis, 1e-12));
        assert_eq!(held.roll, -28.);
        assert_eq!(held.fov, 63.);
        assert!(!applied.confirmed);
    }

    #[test]
    fn restoring_last_visible_picture_discards_unaccepted_lookahead_camera_hold() {
        let input = input(7);
        let mut framer = Framer::default();
        let (visible, _) = framer.apply(input, &mut update(true));
        let visible_sensor = render::sensor_rotation(input.orientation);
        let visible_world_axis =
            visible_sensor * input.compensation * render::view_rotation(visible) * DVec3::Z;

        // The worker advanced, but generation/composition validation rejected
        // this later result before its picture was ever displayed or recorded.
        let lookahead_orientation = DQuat::from_rotation_y(-0.9);
        let lookahead_compensation = DQuat::from_rotation_z(0.5);
        let lookahead_view = View {
            yaw: -130.,
            pitch: 18.,
            roll: 11.,
            fov: 66.,
        };
        let lookahead = FramingInput {
            target: lookahead_compensation * render::view_rotation(lookahead_view) * DVec3::Z,
            reference: lookahead_view,
            centered: lookahead_view,
            compensation: lookahead_compensation,
            orientation: lookahead_orientation,
            position: [0.75, 0.5],
            paused_edit: true,
            ..input
        };
        let (unaccepted, _) = framer.apply(lookahead, &mut update(true));
        let unaccepted_world_axis = render::sensor_rotation(lookahead_orientation)
            * lookahead_compensation
            * render::view_rotation(unaccepted)
            * DVec3::Z;
        assert!((unaccepted_world_axis - visible_world_axis).length() > 0.2);

        framer.restore_picture(
            input.id,
            1.,
            visible,
            input.compensation,
            input.orientation,
            true,
        );
        let orientation = DQuat::from_euler(glam::EulerRot::YXZ, 1.3, -0.5, 0.4);
        let compensation = DQuat::from_rotation_x(0.6) * DQuat::from_rotation_z(-0.8);
        let sensor = render::sensor_rotation(orientation);
        let reference = View {
            roll: -28.,
            fov: 63.,
            ..unaccepted
        };
        let mut camera_only = update(false);
        camera_only.time = 1.6;
        let (held, applied) = framer.apply(
            FramingInput {
                target: sensor.inverse() * visible_sensor * input.target,
                reference,
                compensation,
                orientation,
                position: [0.8, 0.8],
                ..input
            },
            &mut camera_only,
        );
        let world_axis = sensor * compensation * render::view_rotation(held) * DVec3::Z;
        assert!(world_axis.abs_diff_eq(visible_world_axis, 1e-12));
        assert!((world_axis - unaccepted_world_axis).length() > 0.2);
        assert_eq!(held.roll, reference.roll);
        assert_eq!(held.fov, reference.fov);
        assert_eq!(applied.id, input.id);
        assert!(!applied.confirmed);
        assert!(camera_only.view.is_none());
        assert_eq!(camera_only.time, 1.6);
        assert_eq!(camera_only.confidence, 0.87);
        assert_eq!(camera_only.lost_at, None);
    }

    #[test]
    fn new_selection_and_explicit_reset_cannot_reuse_another_output_hold() {
        let mut framer = Framer::default();
        let input = input(7);
        framer.apply(input, &mut update(true));
        let reference = View {
            yaw: 180.,
            pitch: 0.,
            roll: 5.,
            fov: 80.,
        };
        let new = FramingInput {
            id: 8,
            target: DVec3::Z,
            reference,
            compensation: DQuat::IDENTITY,
            orientation: DQuat::IDENTITY,
            ..input
        };
        let (view, applied) = framer.apply(new, &mut update(false));
        assert_same_axis(view, reference);
        assert!(
            applied.actual.is_none(),
            "The real target is behind this new hold"
        );
        assert!(!applied.confirmed && applied.limited);
        framer.reset();
        let reference = View {
            yaw: 45.,
            ..reference
        };
        let (view, _) = framer.apply(FramingInput { reference, ..new }, &mut update(false));
        assert_same_axis(view, reference);
    }
}
