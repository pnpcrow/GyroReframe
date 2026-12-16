//! A damped camera on the unit sphere. Only rendered camera directions enter
//! this state. The detector and the local tracker always use the observed ray.
use glam::{DQuat, DVec3};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::app) enum Response {
    Off,
    Fast,
    #[default]
    Normal,
    Gentle,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Motion {
    last: Option<f64>,
    // World-space axis-angle velocity in radians per source second.
    velocity: DVec3,
    waiting: bool,
    recovery_start: Option<f64>,
}

impl Motion {
    pub fn restore(&mut self, time: f64) {
        *self = Self {
            last: Some(time),
            ..Self::default()
        };
    }

    pub fn hold(&mut self, time: f64) {
        self.restore(time);
        self.waiting = true;
    }

    pub fn follow(
        &mut self,
        time: f64,
        axis: DVec3,
        goal: DVec3,
        response: Response,
        instant: bool,
    ) -> DVec3 {
        let Some(previous) = self.last else {
            self.restore(time);
            return goal;
        };
        if instant || response == Response::Off || time < previous - 1e-8 {
            self.restore(time);
            return goal;
        }
        if self.waiting {
            // Do not spend hidden time on the move. The first confirmed
            // picture is the beginning of the pan, even after a long gap.
            self.restore(time);
            self.recovery_start = Some(time);
            return axis;
        }
        let elapsed = time - previous;
        if elapsed <= 1e-8 {
            return axis;
        }
        self.last = Some(time);
        let (rate, recovery_rate, max_speed): (f64, f64, f64) = match response {
            Response::Off => unreachable!(),
            Response::Fast => (16., 9., 78.),
            Response::Normal => (10.5, 6., 44.),
            Response::Gentle => (7.5, 4.6, 32.),
        };
        // Short source-time steps keep speed limiting and curved paths
        // consistent with sparse/irregular previews. Bound work after stalls.
        let span = elapsed.min(0.25);
        let steps = ((span * 120. - 1e-8).ceil() as u32).max(1);
        let dt = span / steps as f64;
        let mut current = axis;
        for i in 1..=steps {
            let now = previous + i as f64 * dt;
            let blend = self
                .recovery_start
                .map_or(1., |start| ((now - start - 0.45) / 0.40).clamp(0., 1.));
            let omega = recovery_rate + (rate - recovery_rate) * blend;
            let cross = current.cross(goal);
            let angle = cross.length().atan2(current.dot(goal));
            let direction = cross
                .try_normalize()
                .unwrap_or_else(|| current.any_orthonormal_vector());
            // Critically damped spring in the tangent plane. On a new
            // observation the velocity is continuous, including reversals.
            let error = direction * angle;
            let decay = (-omega * dt).exp();
            let rate_error = omega * error - self.velocity;
            let step = error - (error + rate_error * dt) * decay;
            let speed_limit = max_speed.to_radians();
            self.velocity =
                ((self.velocity + rate_error * (omega * dt)) * decay).clamp_length_max(speed_limit);
            current = (DQuat::from_scaled_axis(step.clamp_length_max(speed_limit * dt)) * current)
                .normalize();
            self.velocity -= current * self.velocity.dot(current);
        }
        if current.distance(goal) < 1e-6 && self.velocity.length() < 1e-5 {
            self.velocity = DVec3::ZERO;
            return goal;
        }
        current
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direction(yaw: f64) -> DVec3 {
        DQuat::from_rotation_y(yaw.to_radians()) * DVec3::Z
    }

    fn pan(fps: u32, response: Response) -> Vec<f64> {
        let mut motion = Motion::default();
        let mut axis = DVec3::Z;
        motion.hold(0.25);
        (0..=fps * 2)
            .map(|i| {
                let time = 4. + i as f64 / fps as f64;
                axis = motion.follow(time, axis, direction(30.), response, false);
                let repeated = motion.follow(time, axis, direction(30.), response, false);
                assert!(axis.abs_diff_eq(repeated, 1e-10));
                axis.x.atan2(axis.z).to_degrees()
            })
            .collect()
    }

    #[test]
    fn recovery_restarts_at_rest_and_converges_without_overshoot_at_multiple_frame_rates() {
        let reference = pan(60, Response::Normal);
        for fps in [12, 24, 30, 60] {
            let positions = pan(fps, Response::Normal);
            assert_eq!(positions[0], 0.);
            for segment in positions.windows(2) {
                let speed = (segment[1] - segment[0]) * fps as f64;
                assert!((-1e-7..=44.000001).contains(&speed), "{speed}");
            }
            for second in 0..=4 {
                let i = second * fps as usize / 2;
                assert!((positions[i] - reference[second * 30]).abs() < 1e-6);
            }
            assert!((positions.last().unwrap() - 30.).abs() < 0.01);
        }
        let gentle = pan(24, Response::Gentle);
        let fast = pan(24, Response::Fast);
        assert!(gentle[6] < reference[15] && reference[15] < fast[6]);
        assert!((pan(24, Response::Off)[0] - 30.).abs() < 1e-8);
    }

    #[test]
    fn suppresses_repeated_detector_corrections_and_tracks_sustained_motion() {
        let mut motion = Motion::default();
        let mut axis = DVec3::Z;
        motion.restore(0.);
        let mut travel = 0.;
        let mut peak = 0_f64;
        for frame in 1..=96 {
            let target = if frame % 8 == 0 { 2. } else { 0. };
            let next = motion.follow(
                frame as f64 / 24.,
                axis,
                direction(target),
                Response::Normal,
                false,
            );
            travel += axis.angle_between(next).to_degrees();
            peak = peak.max(next.angle_between(DVec3::Z).to_degrees());
            axis = next;
        }
        assert!(travel < 12. && peak < 0.6, "travel {travel} peak {peak}");
        for frame in 1..=48 {
            let t = frame as f64 / 24.;
            axis = motion.follow(4. + t, axis, direction(15. * t), Response::Normal, false);
        }
        assert!(axis.angle_between(direction(30.)).to_degrees() < 3.1);
    }

    #[test]
    fn takes_short_arc_and_resets_for_rewind_or_manual_placement() {
        let mut motion = Motion::default();
        motion.restore(3.);
        let previous = direction(179.);
        let target = direction(-179.);
        let mid = motion.follow(3.1, previous, target, Response::Normal, false);
        assert!(mid.z < -0.999 && mid.angle_between(target) < previous.angle_between(target));
        let rewind = motion.follow(1., mid, DVec3::Y, Response::Normal, false);
        assert_eq!(rewind, DVec3::Y);
        assert_eq!(
            motion.follow(1., rewind, target, Response::Gentle, true),
            target
        );
        let opposite = motion.follow(1.1, target, -target, Response::Normal, false);
        assert!(opposite.is_normalized() && opposite.angle_between(target).to_degrees() <= 4.41);
    }
}
