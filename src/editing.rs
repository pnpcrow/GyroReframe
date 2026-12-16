//! Capture a manual camera path, including the time spent holding an angle still.
use crate::model::{Keyframe, Project, Stabilization, View};

#[derive(Clone, Default)]
pub struct ManualRecorder {
    last: Option<Keyframe>,
    last_mode: Option<Stabilization>,
}

impl ManualRecorder {
    /// Async preview consumers can reject out-of-order delivery within a segment.
    /// Explicit user rewinds still work through capture_with_state/new segments.
    pub fn last_time(&self) -> Option<f64> {
        self.last.as_ref().map(|key| key.time)
    }

    /// Anchor every confirmed displayed frame, including an unchanged held view.
    /// A following adjustment must not interpolate backward through a shown hold.
    /// Exact duplicate states/timestamps remain suppressed; the legacy capture
    /// APIs retain their 12 Hz held-view throttle when called with playing=true.
    pub fn capture_frame(
        &mut self,
        project: &mut Project,
        time: f64,
        view: View,
        mode: Stabilization,
    ) -> bool {
        self.capture_with_state(project, time, view, mode, false)
    }

    /// Mark only camera samples recorded with follow smoothing. Manual edits
    /// and instant tracking must keep the original per-key interpolation.
    pub fn capture_follow_frame(
        &mut self,
        project: &mut Project,
        time: f64,
        view: View,
        mode: Stabilization,
        smooth_follow: bool,
    ) -> bool {
        self.capture_sample(project, time, view, mode, false, smooth_follow)
    }
    /// Sample held views at 12 Hz; record every actual camera adjustment immediately.
    /// Replacing a forward interval removes older keys in that recorded interval.
    pub fn capture(&mut self, project: &mut Project, time: f64, view: View, playing: bool) -> bool {
        let mode = project.stabilization_at(time);
        self.capture_with_state(project, time, view, mode, playing)
    }

    /// Capture manual view and stabilization state together. Mode changes are
    /// immediate even between held-view samples; baseline and outside events survive.
    pub fn capture_with_state(
        &mut self,
        project: &mut Project,
        time: f64,
        view: View,
        mode: Stabilization,
        playing: bool,
    ) -> bool {
        self.capture_sample(project, time, view, mode, playing, false)
    }

    fn capture_sample(
        &mut self,
        project: &mut Project,
        time: f64,
        view: View,
        mode: Stabilization,
        playing: bool,
        smooth_follow: bool,
    ) -> bool {
        if !time.is_finite()
            || time < 0.
            || ![view.yaw, view.pitch, view.roll, view.fov]
                .iter()
                .all(|v| v.is_finite())
            || !(10. ..=170.).contains(&view.fov)
            || view.pitch.abs() > 90.
            || project.source.as_ref().is_some_and(|s| time > s.duration)
        {
            return false;
        }
        if let Some(last) = &self.last {
            let crosses_mode_event = time >= last.time
                && project
                    .stabilization_keyframes
                    .iter()
                    .any(|key| key.time > last.time && key.time <= time);
            if view == last.view
                && self.last_mode == Some(mode)
                && project.stabilization_at(time) == mode
                && !crosses_mode_event
                && ((time - last.time).abs() < 0.001
                    || (playing && time >= last.time && time - last.time < 1. / 12.))
            {
                return false;
            }
            if time >= last.time {
                project
                    .keyframes
                    .retain(|key| key.time <= last.time || key.time > time);
                project
                    .stabilization_keyframes
                    .retain(|key| key.time <= last.time || key.time > time);
            }
        }
        let new_segment = self.last.as_ref().is_none_or(|last| time < last.time);
        if new_segment || self.last_mode != Some(mode) || project.stabilization_at(time) != mode {
            project.set_stabilization_keyframe(time, mode);
        }
        // Unlike the UI's near-time merge helper, interval recording replaces only
        // the exact timestamp: a key a fraction of a millisecond outside is retained.
        project.keyframes.retain(|key| key.time != time);
        let key = Keyframe {
            time,
            view,
            smooth_follow,
        };
        project.keyframes.push(key.clone());
        project.keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
        self.last = Some(key);
        self.last_mode = Some(mode);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn held_angle_stays_still_between_separate_manual_moves() {
        let mut project = Project::default();
        let mut recorder = ManualRecorder::default();
        let first = View {
            yaw: 20.,
            ..View::default()
        };
        assert!(recorder.capture(&mut project, 0., first, true));
        for tick in 1..=36 {
            recorder.capture(&mut project, tick as f64 / 12., first, true);
        }
        let second = View {
            yaw: 80.,
            fov: 60.,
            roll: 10.,
            ..first
        };
        assert!(recorder.capture(&mut project, 3.1, second, true));
        assert_eq!(
            project.view_at(1.5),
            first,
            "A later drag must not rotate through the preceding hold"
        );
        assert_eq!(project.view_at(3.1), second);
        project.validate().unwrap();
    }
    #[test]
    fn recording_replaces_old_animation_only_inside_recorded_span() {
        let mut project = Project::default();
        for time in [0.5, 1., 1.01, 1.05, 2., 3.] {
            project.set_keyframe(
                time,
                View {
                    yaw: 100.,
                    ..View::default()
                },
            );
        }
        let mut recorder = ManualRecorder::default();
        let held = View {
            yaw: -30.,
            ..View::default()
        };
        recorder.capture(&mut project, 1., held, true);
        recorder.capture(&mut project, 1.1, held, true);
        assert_eq!(project.view_at(1.04), held);
        assert!(project.keyframes.iter().any(|key| key.time == 0.5));
        assert!(project.keyframes.iter().any(|key| key.time == 2.));
        assert!(!project.keyframes.iter().any(|key| key.time == 1.05));
    }
    #[test]
    fn paused_changes_are_recorded_and_held_samples_are_bounded() {
        let mut project = Project::default();
        let mut recorder = ManualRecorder::default();
        let first = View::default();
        recorder.capture(&mut project, 1., first, false);
        for tick in 0..100 {
            assert!(
                !recorder.capture(&mut project, 1., first, false),
                "tick{tick}"
            );
        }
        let changed = View { fov: 45., ..first };
        assert!(recorder.capture(&mut project, 1., changed, false));
        assert_eq!(project.view_at(1.), changed);
        assert!(!recorder.capture(&mut project, f64::NAN, changed, true));
        assert!(!recorder.capture(&mut project, 1.01, changed, true));
        assert!(recorder.capture(&mut project, 1.1, changed, true));
        assert!(
            recorder.capture(&mut project, 1.12, changed, false),
            "Pause must anchor the final held angle"
        );
    }

    #[test]
    fn every_displayed_hold_is_anchored_before_next_frame_changes_fov_roll_and_mode() {
        let mut project = Project::default();
        let mut recorder = ManualRecorder::default();
        let held = View {
            yaw: 24.,
            pitch: -8.,
            roll: 6.,
            fov: 72.,
        };
        let changed = View {
            roll: 20.,
            fov: 44.,
            ..held
        };
        assert!(recorder.capture_frame(&mut project, 0., held, Stabilization::Off));
        assert!(recorder.capture_frame(&mut project, 1. / 24., held, Stabilization::Off));
        assert!(recorder.capture_frame(&mut project, 2. / 24., changed, Stabilization::Horizon));
        assert_eq!(project.view_at(1. / 24.), held);
        assert_eq!(project.stabilization_at(1. / 24.), Stabilization::Off);
        assert_eq!(project.view_at(2. / 24.), changed);
        assert_eq!(project.stabilization_at(2. / 24.), Stabilization::Horizon);
        assert_eq!(project.keyframes.len(), 3);
        assert!(!recorder.capture_frame(&mut project, 2. / 24., changed, Stabilization::Horizon));
        project.validate().unwrap();
    }

    #[test]
    fn modes_are_recorded_at_start_and_immediate_changes_with_held_view() {
        let mut project = Project::default();
        project.set_stabilization_keyframe(0.5, Stabilization::Horizon);
        project.set_stabilization_keyframe(1.01, Stabilization::Off);
        project.set_stabilization_keyframe(1.015, Stabilization::Lock);
        project.set_stabilization_keyframe(5., Stabilization::Lock);
        let mut recorder = ManualRecorder::default();
        let view = View {
            yaw: 24.,
            pitch: 12.,
            roll: -8.,
            fov: 65.,
        };
        assert!(recorder.capture_with_state(&mut project, 1., view, Stabilization::Horizon, true));
        // Crossed old mode events are erased immediately, even before the next12Hz view sample.
        assert!(recorder.capture_with_state(
            &mut project,
            1.02,
            view,
            Stabilization::Horizon,
            true
        ));
        assert_eq!(project.stabilization_at(1.012), Stabilization::Horizon);
        assert!(
            !project
                .stabilization_keyframes
                .iter()
                .any(|key| key.time == 1.01 || key.time == 1.015)
        );
        assert!(recorder.capture_with_state(&mut project, 1.025, view, Stabilization::Off, true));
        assert_eq!(project.stabilization_at(1.024), Stabilization::Horizon);
        assert_eq!(project.stabilization_at(1.025), Stabilization::Off);
        assert!(recorder.capture_with_state(&mut project, 1.026, view, Stabilization::Lock, false));
        assert_eq!(project.stabilization_at(1.026), Stabilization::Lock);
        assert_eq!(project.view_at(1.026), view);
        assert!(
            project
                .stabilization_keyframes
                .iter()
                .any(|key| key.time == 0.5)
        );
        assert!(
            project
                .stabilization_keyframes
                .iter()
                .any(|key| key.time == 5.)
        );
        assert_eq!(project.stabilization, Stabilization::Off);
        project.validate().unwrap();
    }

    #[test]
    fn recording_rewind_and_nearby_boundaries_keep_outside_view_and_mode_keys() {
        let mut project = Project::default();
        let future = View {
            yaw: 100.,
            ..View::default()
        };
        project.set_keyframe(3.00001, future);
        project.set_stabilization_keyframe(3.00001, Stabilization::Lock);
        let mut recorder = ManualRecorder::default();
        let first = View {
            yaw: 10.,
            roll: 8.,
            fov: 50.,
            ..View::default()
        };
        assert!(recorder.capture_with_state(&mut project, 2., first, Stabilization::Horizon, true));
        assert!(recorder.capture_with_state(
            &mut project,
            3.,
            first,
            Stabilization::Horizon,
            false
        ));
        let earlier = View {
            yaw: -40.,
            pitch: 20.,
            ..first
        };
        assert!(recorder.capture_with_state(&mut project, 1., earlier, Stabilization::Off, false));
        assert_eq!(project.view_at(3.00001), future);
        assert_eq!(project.stabilization_at(3.00001), Stabilization::Lock);
        assert!(project.keyframes.iter().any(|key| key.time == 2.));
        assert!(
            project
                .stabilization_keyframes
                .iter()
                .any(|key| key.time == 2.)
        );
        assert_eq!(project.view_at(1.), earlier);
        assert_eq!(recorder.last_time(), Some(1.));
        project.validate().unwrap();
    }
}
