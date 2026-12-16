//! Opt-in native object-selection/recovery probe. Only real RawInput clicks enter
//! the editor: no Candidate, Detection, ObjectUpdate or tracking state is injected.
use super::Editor;
use eframe::egui;
use glam::{DQuat, DVec3};
use gyro_reframe::{
    detection::Detection,
    model::{Project, Stabilization, View},
    object_tracking::{ObjectState, ObjectUpdate},
};
use serde_json::{Value, json};
use std::{
    fs,
    io::Read,
    path::PathBuf,
    time::{Duration, Instant},
};

const MAX_OBSERVATIONS: usize = 6_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    WaitingButton,
    ButtonDown,
    WaitingSelection,
    CanvasDown,
    WaitingDetection,
    Following,
    Replay,
}

#[derive(Clone, Copy)]
struct Sample {
    time: f64,
    view: View,
    mode: Stabilization,
}

#[derive(Clone, Copy)]
struct SelectionOrigin {
    time: f64,
    view: View,
    mode: Stabilization,
    compensation: DQuat,
    aspect: f64,
    panorama_compensation: DQuat,
    source_identity: usize,
    picture_identity: usize,
}

#[derive(Default)]
struct PresetButton {
    rect: Option<egui::Rect>,
    frame: Option<u64>,
    stable: u8,
    ready: bool,
    clicked: bool,
}

impl PresetButton {
    fn observe(&mut self, response: &egui::Response, scroll: bool) {
        self.clicked |= response.clicked();
        let frame = response.ctx.cumulative_frame_nr();
        let visible = response
            .interact_rect
            .contains_rect(response.rect.shrink(1.))
            && response
                .ctx
                .content_rect()
                .contains_rect(response.rect.shrink(1.));
        let stable = self.rect.is_some_and(|old| {
            old.min.distance(response.rect.min) < 0.5 && old.max.distance(response.rect.max) < 0.5
        });
        if self.frame != Some(frame) {
            self.stable = if stable {
                self.stable.saturating_add(1)
            } else {
                0
            };
            self.frame = Some(frame);
        }
        self.rect = Some(response.rect);
        self.ready = response.enabled() && visible && self.stable >= 2;
        if scroll && response.enabled() && !visible {
            response.scroll_to_me_animation(
                Some(egui::Align::Center),
                egui::style::ScrollAnimation::none(),
            );
            response.ctx.request_repaint();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PositionStage {
    InitialButton,
    InitialDown,
    InitialApplied,
    FollowingInitial,
    PauseDown,
    WaitingPaused,
    RightButton,
    RightDown,
    RightApplied,
    ResumeDown,
    WaitingResumed,
    FollowingRight,
    Complete,
}

#[derive(Clone, Copy)]
struct PositionSample {
    time: f64,
    requested: [f32; 2],
    projected: Option<[f64; 2]>,
    reported: Option<[f32; 2]>,
    error: Option<f64>,
    goal_projected: [f64; 2],
    goal_error: f64,
    target: DVec3,
    view: View,
    goal_view: View,
    smoothing: bool,
    mode: Stabilization,
    compensation: DQuat,
    aspect: f64,
}

struct PositionProbe {
    dynamic: bool,
    initial: [f32; 2],
    stage: PositionStage,
    stage_since: Instant,
    initial_button: PresetButton,
    right_button: PresetButton,
    revision_before: Option<u64>,
    initial_revision: Option<u64>,
    right_revision: Option<u64>,
    right_after_time: Option<f64>,
    paused_time: Option<f64>,
    paused_before: Option<View>,
    paused_target: Option<DVec3>,
    paused_after: Option<PositionSample>,
    paused_project_saved: bool,
    resume_observation_index: Option<usize>,
    camera_only_hold_seen: bool,
    camera_only_confirmed_at: Option<f64>,
    camera_only_confirmation_fresh: Option<bool>,
    tracking_id: Option<u64>,
    anchor_identity: Option<usize>,
    anchor_time: Option<f64>,
    settings: Option<(View, Stabilization)>,
    identity_preserved: bool,
    recording_playback_preserved: bool,
    initial_samples: Vec<PositionSample>,
    right_samples: Vec<PositionSample>,
    latest_samples: Vec<PositionSample>,
    replay_initial: bool,
    replay_right: bool,
}

impl PositionProbe {
    fn from_environment() -> Result<Option<Self>, String> {
        let dynamic =
            std::env::var("GYROREFRAME_OBJECT_COMPOSITION").is_ok_and(|value| value == "1");
        let raw = std::env::var("GYROREFRAME_OBJECT_POSITION").ok();
        if !dynamic && raw.is_none() {
            return Ok(None);
        }
        let initial = raw
            .as_deref()
            .map(parse_position)
            .transpose()?
            .unwrap_or([0.25, 0.5]);
        if dynamic && !position_matches(initial, [0.25, 0.5]) {
            return Err(
                "COMPOSITION uses the actual left[0.25,0.5] then right[0.75,0.5] presets".into(),
            );
        }
        Ok(Some(Self {
            dynamic,
            initial,
            stage: PositionStage::InitialButton,
            stage_since: Instant::now(),
            initial_button: PresetButton::default(),
            right_button: PresetButton::default(),
            revision_before: None,
            initial_revision: None,
            right_revision: None,
            right_after_time: None,
            paused_time: None,
            paused_before: None,
            paused_target: None,
            paused_after: None,
            paused_project_saved: false,
            resume_observation_index: None,
            camera_only_hold_seen: false,
            camera_only_confirmed_at: None,
            camera_only_confirmation_fresh: None,
            tracking_id: None,
            anchor_identity: None,
            anchor_time: None,
            settings: None,
            identity_preserved: true,
            recording_playback_preserved: true,
            initial_samples: Vec::new(),
            right_samples: Vec::new(),
            latest_samples: Vec::new(),
            replay_initial: false,
            replay_right: false,
        }))
    }

    fn advance(&mut self, stage: PositionStage) {
        self.stage = stage;
        self.stage_since = Instant::now();
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OriginalFile {
    path: PathBuf,
    length: u64,
    modified_ns: u128,
    fingerprint: u64,
}

impl OriginalFile {
    fn inspect(path: PathBuf) -> Result<Self, String> {
        let metadata =
            fs::metadata(&path).map_err(|error| format!("Read source metadata: {error}"))?;
        if !metadata.is_file() || metadata.len() > 128 * 1024 * 1024 {
            return Err("EXPECT_LOSS requires a regular fixture file no larger than128MiB for full-stream source protection checks".into());
        }
        let modified_ns = metadata
            .modified()
            .map_err(|error| error.to_string())?
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let mut file = fs::File::open(&path).map_err(|error| error.to_string())?;
        let mut buffer = [0u8; 64 * 1024];
        let mut fingerprint = 0xcbf29ce484222325u64;
        let mut read = 0;
        loop {
            let length = file.read(&mut buffer).map_err(|error| error.to_string())?;
            if length == 0 {
                break;
            }
            read += length as u64;
            for byte in &buffer[..length] {
                fingerprint = (fingerprint ^ u64::from(*byte)).wrapping_mul(0x100000001b3);
            }
        }
        if read != metadata.len() {
            return Err("Original fixture changed while it was inspected".into());
        }
        Ok(Self {
            path,
            length: read,
            modified_ns,
            fingerprint,
        })
    }
}

#[derive(Default)]
struct LossProbe {
    before: Option<Project>,
    original_files: Vec<OriginalFile>,
    terminal: Option<ObjectUpdate>,
    last_confirmed: Option<Sample>,
    stopped_since: Option<Instant>,
    stable_project: Option<Value>,
    stopped: bool,
    future_preserved: bool,
    no_provisional_tail: bool,
    original_files_unchanged: bool,
    late_results_ignored: bool,
}

pub(super) struct Session {
    report: PathBuf,
    began: Instant,
    phase: Phase,
    phase_since: Instant,
    click: [f32; 2],
    startup_only: bool,
    minimum_follow_seconds: f64,
    pick_surround: bool,
    selection_origin: Option<SelectionOrigin>,
    source_direction: Option<DVec3>,
    outside_original_output: Option<bool>,
    output_settings_preserved: Option<bool>,
    position: Option<PositionProbe>,
    picture_revisions: usize,
    loss: Option<LossProbe>,
    occlusion: [f64; 2],
    error: Option<String>,
    canvas: Option<egui::Rect>,
    button: Option<egui::Rect>,
    button_frame: Option<u64>,
    button_stable: u8,
    button_ready: bool,
    button_clicked: bool,
    entered_selection: bool,
    pending_seen: bool,
    live_started: bool,
    pointer: Option<egui::Pos2>,
    pending_input: Option<(&'static str, Vec<egui::Event>)>,
    emitted: Vec<Value>,
    selected: Option<Value>,
    start: Option<f64>,
    initial_epoch: Option<u64>,
    pause_epoch: Option<u64>,
    pause_seen: bool,
    pause_ticks: usize,
    paused_camera: Option<Value>,
    paused_samples: Vec<Sample>,
    pending_held_samples: Vec<Sample>,
    pause_camera_unchanged: bool,
    resumed: bool,
    resumed_epoch: Option<u64>,
    recovered_at: Option<f64>,
    required_pause_seen: bool,
    required_recovered_at: Option<f64>,
    confirmed_times: Vec<f64>,
    samples: Vec<Sample>,
    observations: Vec<ObjectUpdate>,
    disk_roundtrip: bool,
    replay_rewound: bool,
    replay_times: Vec<f64>,
    replay_matches: Vec<f64>,
    replay_pause_match: bool,
    replay_post_recovery_match: bool,
    completion: Option<Value>,
    screenshot_since: Option<Instant>,
    screenshot_saved: bool,
}

impl Session {
    fn new(report: PathBuf) -> Self {
        let click = std::env::var("GYROREFRAME_OBJECT_CLICK")
            .map(|value| parse_click(&value))
            .unwrap_or(Ok([0.47, 0.69]));
        let occlusion = std::env::var("GYROREFRAME_OBJECT_OCCLUSION")
            .map(|value| parse_occlusion(&value))
            .unwrap_or(Ok([0.8, 1.6]));
        let now = Instant::now();
        let startup_only =
            std::env::var("GYROREFRAME_OBJECT_STARTUP_ONLY").is_ok_and(|value| value == "1");
        let minimum_follow_seconds =
            std::env::var("GYROREFRAME_OBJECT_MIN_FOLLOW_SECONDS").map_or(Ok(0.), |value| {
                value
                    .parse::<f64>()
                    .ok()
                    .filter(|seconds| (0. ..=60.).contains(seconds))
                    .ok_or_else(|| "MIN_FOLLOW_SECONDS needs 0..60 source seconds".to_owned())
            });
        let expect_loss =
            std::env::var("GYROREFRAME_OBJECT_EXPECT_LOSS").is_ok_and(|value| value == "1");
        let position = PositionProbe::from_environment();
        let error = click
            .as_ref()
            .err()
            .cloned()
            .or_else(|| occlusion.as_ref().err().cloned())
            .or_else(|| minimum_follow_seconds.as_ref().err().cloned())
            .or_else(|| position.as_ref().err().cloned())
            .or_else(|| {
                (startup_only && expect_loss)
                    .then(|| "EXPECT_LOSS cannot also use STARTUP_ONLY".into())
            })
            .or_else(|| {
                (expect_loss
                    && minimum_follow_seconds
                        .as_ref()
                        .is_ok_and(|seconds| *seconds > 0.))
                .then(|| {
                    "MIN_FOLLOW_SECONDS requires a following/recovery probe, not EXPECT_LOSS".into()
                })
            })
            .or_else(|| {
                (expect_loss
                    && position
                        .as_ref()
                        .ok()
                        .and_then(|value| value.as_ref())
                        .is_some_and(|position| position.dynamic))
                .then(|| {
                    "COMPOSITION is a clean-video dynamic probe and cannot also EXPECT_LOSS".into()
                })
            });
        Self {
            report,
            began: now,
            phase: Phase::WaitingButton,
            phase_since: now,
            click: click.as_ref().copied().unwrap_or([0.47, 0.69]),
            startup_only,
            minimum_follow_seconds: minimum_follow_seconds.unwrap_or_default(),
            pick_surround: std::env::var("GYROREFRAME_OBJECT_PICK_SURROUND")
                .is_ok_and(|value| value == "1"),
            selection_origin: None,
            source_direction: None,
            outside_original_output: None,
            output_settings_preserved: None,
            position: position.ok().flatten(),
            picture_revisions: 0,
            loss: expect_loss.then(LossProbe::default),
            occlusion: occlusion.as_ref().copied().unwrap_or([0.8, 1.6]),
            error,
            canvas: None,
            button: None,
            button_frame: None,
            button_stable: 0,
            button_ready: false,
            button_clicked: false,
            entered_selection: false,
            pending_seen: false,
            live_started: false,
            pointer: None,
            pending_input: None,
            emitted: Vec::new(),
            selected: None,
            start: None,
            initial_epoch: None,
            pause_epoch: None,
            pause_seen: false,
            pause_ticks: 0,
            paused_camera: None,
            paused_samples: Vec::new(),
            pending_held_samples: Vec::new(),
            pause_camera_unchanged: true,
            resumed: false,
            resumed_epoch: None,
            recovered_at: None,
            required_pause_seen: false,
            required_recovered_at: None,
            confirmed_times: Vec::new(),
            samples: Vec::new(),
            observations: Vec::new(),
            disk_roundtrip: false,
            replay_rewound: false,
            replay_times: Vec::new(),
            replay_matches: Vec::new(),
            replay_pause_match: false,
            replay_post_recovery_match: false,
            completion: None,
            screenshot_since: None,
            screenshot_saved: false,
        }
    }

    /// Call only for an active object's worker result after generation/epoch
    /// validation. App state is inspected separately after the callback is applied.
    pub(super) fn observe(&mut self, update: &ObjectUpdate) {
        if self.completion.is_some() || self.phase == Phase::Replay {
            return;
        }
        if self.observations.len() >= MAX_OBSERVATIONS {
            self.error = Some("Object smoke exceeded its bounded observation limit".into());
            return;
        }
        if update.fresh
            && update.target.is_some()
            && matches!(
                update.state,
                ObjectState::Following | ObjectState::Recovered
            )
        {
            retain_time(&mut self.confirmed_times, update.time);
        }
        if update.fresh && update.state == ObjectState::Recovered {
            self.recovered_at.get_or_insert(update.time);
        }
        if update.state == ObjectState::Expired {
            if let Some(loss) = self.loss.as_mut() {
                loss.terminal.get_or_insert_with(|| update.clone());
            } else {
                self.error = Some(format!("Object recovery expired at {:.6}s", update.time));
            }
        }
        self.observations.push(update.clone());
    }

    fn advance(&mut self, phase: Phase) {
        self.phase = phase;
        self.phase_since = Instant::now();
    }

    fn queue(&mut self, label: &'static str, events: Vec<egui::Event>) {
        self.pending_input = Some((label, events));
    }

    fn accepted_picture(&self, time: f64) -> bool {
        self.observations.iter().rev().any(|update| {
            same_time(update.time, time)
                && update.target.is_some()
                && matches!(
                    update.state,
                    ObjectState::Following | ObjectState::Recovered
                )
        })
    }

    /// A newer accepted rendering of an already observed source time supersedes
    /// its earlier version. New source times must still be observed by the UI.
    pub(super) fn observe_picture_rerender(&mut self, frame: &super::DisplayedFrame) {
        if self.completion.is_some()
            || self.phase == Phase::Replay
            || !frame
                .framing
                .as_ref()
                .is_some_and(|framing| framing.confirmed)
        {
            return;
        }
        if let Some(sample) = self
            .samples
            .iter_mut()
            .find(|sample| same_time(sample.time, frame.time))
            && (sample.view != frame.view || sample.mode != frame.stabilization)
        {
            *sample = Sample {
                time: frame.time,
                view: frame.view,
                mode: frame.stabilization,
            };
            self.picture_revisions += 1;
        }
        if let Some(position) = self.position.as_mut()
            && position
                .latest_samples
                .iter()
                .any(|sample| same_time(sample.time, frame.time))
            && let Some(applied) = frame.framing
            && Some(applied.id) == position.tracking_id
        {
            match position_sample(frame, applied.target, applied.requested) {
                Ok(sample) => retain_position_sample(&mut position.latest_samples, sample),
                Err(error) => self.error = Some(error),
            }
        }
    }
}

fn parse_click(value: &str) -> Result<[f32; 2], String> {
    let numbers = value
        .split(',')
        .map(|part| part.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "GYROREFRAME_OBJECT_CLICK needs x,y inside0..1".to_owned())?;
    let point: [f32; 2] = numbers
        .try_into()
        .map_err(|_| "GYROREFRAME_OBJECT_CLICK needs exactly two numbers".to_owned())?;
    if point
        .iter()
        .all(|value| value.is_finite() && (0. ..=1.).contains(value))
    {
        Ok(point)
    } else {
        Err("GYROREFRAME_OBJECT_CLICK needs finite x,y inside0..1".into())
    }
}

fn position_matches(a: [f32; 2], b: [f32; 2]) -> bool {
    a.into_iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6)
}

fn parse_position(value: &str) -> Result<[f32; 2], String> {
    let position =
        parse_click(value).map_err(|error| error.replace("OBJECT_CLICK", "OBJECT_POSITION"))?;
    if !position.iter().all(|coordinate| {
        [0.25, 0.5, 0.75]
            .iter()
            .any(|preset| (*coordinate - *preset).abs() < 1e-6)
    }) {
        return Err("GYROREFRAME_OBJECT_POSITION must use an actual3x3 preset: each coordinate0.25,0.5 or0.75".into());
    }
    Ok(position)
}

fn project_target(
    direction: DVec3,
    view: View,
    compensation: DQuat,
    aspect: f64,
) -> Result<[f64; 2], String> {
    project_visible_target(direction, view, compensation, aspect)?
        .ok_or_else(|| "Confirmed target is behind the actual displayed output".into())
}

fn project_visible_target(
    direction: DVec3,
    view: View,
    compensation: DQuat,
    aspect: f64,
) -> Result<Option<[f64; 2]>, String> {
    let norm = direction.length_squared();
    let qnorm = compensation.length_squared();
    if !direction.is_finite()
        || !norm.is_finite()
        || norm <= 1e-18
        || !compensation.is_finite()
        || !qnorm.is_finite()
        || qnorm <= 1e-12
        || ![view.yaw, view.pitch, view.roll, view.fov, aspect]
            .iter()
            .all(|value| value.is_finite())
        || view.fov <= 0.
        || view.fov >= 180.
        || aspect <= 0.
    {
        return Err("Cannot project a confirmed target through invalid displayed geometry".into());
    }
    let rotation = compensation.normalize() * gyro_reframe::render::view_rotation(view);
    let local = rotation.inverse() * (direction / norm.sqrt());
    if local.z <= 1e-12 {
        return Ok(None);
    }
    let tangent = (view.fov.to_radians() * 0.5).tan();
    Ok(Some([
        0.5 + local.x / (2. * local.z * tangent),
        0.5 - aspect * local.y / (2. * local.z * tangent),
    ]))
}

fn parse_occlusion(value: &str) -> Result<[f64; 2], String> {
    let values = value
        .split(',')
        .map(|part| part.trim().parse::<f64>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "GYROREFRAME_OBJECT_OCCLUSION needs start,end relative seconds".to_owned())?;
    let interval: [f64; 2] = values
        .try_into()
        .map_err(|_| "GYROREFRAME_OBJECT_OCCLUSION needs exactly two numbers".to_owned())?;
    if interval.iter().all(|time| time.is_finite())
        && interval[0] >= 0.
        && interval[1] > interval[0]
        && interval[1] <= 60.
    {
        Ok(interval)
    } else {
        Err("GYROREFRAME_OBJECT_OCCLUSION needs0<=start<end<=60seconds".into())
    }
}

fn in_occlusion(time: f64, start: f64, interval: [f64; 2]) -> bool {
    time >= start + interval[0] - 1e-7 && time < start + interval[1] - 1e-7
}

fn button_event(point: egui::Pos2, pressed: bool) -> egui::Event {
    egui::Event::PointerButton {
        pos: point,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    }
}

fn space_events(pressed: bool) -> Vec<egui::Event> {
    vec![egui::Event::Key {
        key: egui::Key::Space,
        physical_key: Some(egui::Key::Space),
        pressed,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }]
}

fn position_sample(
    frame: &super::DisplayedFrame,
    target: DVec3,
    requested: [f32; 2],
) -> Result<PositionSample, String> {
    let applied = frame
        .framing
        .ok_or("Displayed composition omitted its applied geometry")?;
    if !applied.confirmed || !position_matches(applied.requested, requested) {
        return Err("Composition evidence was not confirmed at the requested position".into());
    }
    if applied.limited {
        return Err(
            "The normal composition fixture unexpectedly reached a pitch/pole limit".into(),
        );
    }
    let aspect = f64::from(frame.picture.width) / f64::from(frame.picture.height);
    let projected = project_visible_target(target, frame.view, frame.compensation, aspect)?;
    let goal_projected = project_target(target, applied.goal_view, frame.compensation, aspect)?;
    let (error, goal_error) = validate_position_projection(
        projected,
        applied.actual,
        goal_projected,
        requested,
        applied.smoothing,
    )?;
    if frame.view.fov != applied.goal_view.fov
        || frame.view.roll != applied.goal_view.roll
        || !applied
            .target
            .normalize()
            .abs_diff_eq(target.normalize(), 1e-7)
    {
        return Err("Composition altered its observed target or fixed FOV/roll".into());
    }
    Ok(PositionSample {
        time: frame.time,
        requested,
        projected,
        reported: applied.actual,
        error,
        goal_projected,
        goal_error,
        target,
        view: frame.view,
        goal_view: applied.goal_view,
        smoothing: applied.smoothing,
        mode: frame.stabilization,
        compensation: frame.compensation,
        aspect,
    })
}

fn validate_position_projection(
    projected: Option<[f64; 2]>,
    reported: Option<[f32; 2]>,
    goal_projected: [f64; 2],
    requested: [f32; 2],
    smoothing: bool,
) -> Result<(Option<f64>, f64), String> {
    let difference = |left: [f64; 2], right: [f32; 2]| {
        left.into_iter()
            .zip(right)
            .map(|(left, right)| (left - f64::from(right)).abs())
            .fold(0., f64::max)
    };
    if !goal_projected.iter().all(|value| value.is_finite())
        || !requested.iter().all(|value| value.is_finite())
        || projected.is_some_and(|point| !point.iter().all(|value| value.is_finite()))
        || reported.is_some_and(|point| !point.iter().all(|value| value.is_finite()))
    {
        return Err("Composition projection contains non-finite coordinates".into());
    }
    let goal_error = difference(goal_projected, requested);
    let error = projected.map(|point| difference(point, requested));
    let metadata_error = match (projected, reported) {
        (Some(point), Some(reported)) => difference(point, reported),
        (None, None) if smoothing => 0.,
        _ => return Err("Independent and reported target visibility disagree".into()),
    };
    if goal_error > 0.01
        || metadata_error > 1e-5
        || (!smoothing && error.is_none_or(|error| error > 0.01))
    {
        return Err(format!(
            "Independent target projection disagrees with composition: actual_error={error:?}, goal_error={goal_error:.8}, metadata_error={metadata_error:.8}, smoothing={smoothing}"
        ));
    }
    Ok((error, goal_error))
}

fn retain_position_sample(samples: &mut Vec<PositionSample>, sample: PositionSample) {
    if let Some(old) = samples
        .iter_mut()
        .find(|old| same_time(old.time, sample.time))
    {
        *old = sample;
    } else {
        samples.push(sample);
    }
}

/// An intentional Space restart can show a camera-only catch-up picture while
/// the forward-only identity worker reaches the accepted source time again.
/// Missing-object evidence is never covered by this exception.
fn camera_only_restart(probe: &Session) -> bool {
    probe.position.as_ref().is_some_and(|position| {
        position.dynamic
            && position.resume_observation_index.is_some_and(|index| {
                matches!(
                    position.stage,
                    PositionStage::ResumeDown
                        | PositionStage::WaitingResumed
                        | PositionStage::FollowingRight
                        | PositionStage::Complete
                ) && no_missing_identity(&probe.observations[index..])
            })
    })
}

fn no_missing_identity(updates: &[ObjectUpdate]) -> bool {
    !updates.iter().any(|update| {
        update.fresh
            && matches!(
                update.state,
                ObjectState::Pending | ObjectState::Searching | ObjectState::Expired
            )
    })
}

fn same_time(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-7
}

fn canonical_detection_valid(detection: &Detection) -> bool {
    let [left, top, right, bottom] = detection.bbox;
    detection.class_id < 80
        && detection.confidence.is_finite()
        && (0.3..=1.).contains(&detection.confidence)
        && detection
            .bbox
            .iter()
            .all(|value| value.is_finite() && (0. ..=1.).contains(value))
        && left < right
        && top < bottom
        && left <= 0.5
        && right >= 0.5
        && top <= 0.5
        && bottom >= 0.5
}

fn direction_outside_output(direction: DVec3, origin: SelectionOrigin) -> Result<bool, String> {
    let length = direction.length_squared();
    let compensation_length = origin.compensation.length_squared();
    if !direction.is_finite()
        || !length.is_finite()
        || length <= 1e-18
        || !origin.compensation.is_finite()
        || !compensation_length.is_finite()
        || compensation_length <= 1e-12
        || ![
            origin.view.yaw,
            origin.view.pitch,
            origin.view.roll,
            origin.view.fov,
            origin.aspect,
        ]
        .iter()
        .all(|value| value.is_finite())
        || origin.view.fov <= 0.
        || origin.view.fov >= 180.
        || origin.aspect <= 0.
    {
        return Err(
            "Cannot verify source selection against an invalid original output projection".into(),
        );
    }
    let rotation =
        origin.compensation.normalize() * gyro_reframe::render::view_rotation(origin.view);
    let local = rotation.inverse() * (direction / length.sqrt());
    let tangent = (origin.view.fov.to_radians() * 0.5).tan();
    let visible = local.z > 1e-12
        && local.x.abs() <= tangent * local.z + 1e-12
        && local.y.abs() <= tangent / origin.aspect * local.z + 1e-12;
    Ok(!visible)
}

fn overview_click_direction(point: [f32; 2], compensation: DQuat) -> DVec3 {
    let longitude = (f64::from(point[0]) - 0.5) * std::f64::consts::TAU;
    let latitude = (0.5 - f64::from(point[1])) * std::f64::consts::PI;
    compensation
        * DVec3::new(
            latitude.cos() * longitude.sin(),
            latitude.sin(),
            latitude.cos() * longitude.cos(),
        )
}

fn retain_time(times: &mut Vec<f64>, time: f64) {
    if !times.iter().any(|old| same_time(*old, time)) {
        times.push(time);
    }
}

fn retain_sample(samples: &mut Vec<Sample>, sample: Sample) {
    if let Some(old) = samples
        .iter_mut()
        .find(|old| same_time(old.time, sample.time))
    {
        *old = sample;
    } else {
        samples.push(sample);
    }
}

fn view_matches(a: View, b: View) -> bool {
    let angle = |x: f64, y: f64| ((x - y + 180.).rem_euclid(360.) - 180.).abs();
    angle(a.yaw, b.yaw) < 1e-6
        && (a.pitch - b.pitch).abs() < 1e-6
        && angle(a.roll, b.roll) < 1e-6
        && (a.fov - b.fov).abs() < 1e-6
}

fn camera_value(project: &Project) -> Value {
    json!({"camera": project.keyframes, "stabilization": project.stabilization_keyframes})
}

fn noncamera_value(project: &Project) -> Result<Value, String> {
    let mut value = serde_json::to_value(project).map_err(|error| error.to_string())?;
    let object = value.as_object_mut().ok_or("Project is not an object")?;
    object.remove("keyframes");
    object.remove("stabilization_keyframes");
    Ok(value)
}

fn future_keys_preserved(before: &Project, after: &Project, cutoff: f64) -> bool {
    let same_key = |a: &gyro_reframe::model::Keyframe, b: &gyro_reframe::model::Keyframe| {
        same_time(a.time, b.time) && view_matches(a.view, b.view)
    };
    let later = |time: f64| time > cutoff + 1e-7;
    after
        .keyframes
        .iter()
        .filter(|key| later(key.time))
        .all(|key| before.keyframes.iter().any(|old| same_key(key, old)))
        && before
            .keyframes
            .iter()
            .filter(|key| later(key.time))
            .all(|key| after.keyframes.iter().any(|new| same_key(key, new)))
        && after
            .stabilization_keyframes
            .iter()
            .filter(|key| later(key.time))
            .all(|key| before.stabilization_keyframes.contains(key))
        && before
            .stabilization_keyframes
            .iter()
            .filter(|key| later(key.time))
            .all(|key| after.stabilization_keyframes.contains(key))
}

fn mismatch(project: &Project, samples: &[Sample]) -> Option<String> {
    samples.iter().find_map(|sample| {
        let view = project.view_at(sample.time);
        let mode = project.stabilization_at(sample.time);
        (!view_matches(view, sample.view) || mode != sample.mode).then(|| {
            format!(
                "at {:.9}s observed {:?}/{:?}, saved {:?}/{:?}",
                sample.time, sample.view, sample.mode, view, mode
            )
        })
    })
}

impl Editor {
    pub fn enable_object_smoke(&mut self, report: PathBuf) {
        self.smoke = None;
        self.object_smoke = Some(Session::new(report));
        self.volume = 0.;
    }

    pub(super) fn object_smoke_input(&mut self, input: &mut egui::RawInput) {
        let Some(probe) = self.object_smoke.as_mut() else {
            return;
        };
        if probe.completion.is_some() {
            return;
        }
        input.focused = true;
        if let Some(viewport) = input.viewports.get_mut(&input.viewport_id) {
            viewport.focused = Some(true);
        }
        input.events.retain(|event| {
            !matches!(
                event,
                egui::Event::PointerMoved(_)
                    | egui::Event::PointerButton { .. }
                    | egui::Event::PointerGone
                    | egui::Event::MouseMoved(_)
                    | egui::Event::WindowFocused(_)
            )
        });
        if let Some((label, events)) = probe.pending_input.take() {
            let positions: Vec<_> = events
                .iter()
                .filter_map(|event| match event {
                    egui::Event::PointerMoved(point)
                    | egui::Event::PointerButton { pos: point, .. } => Some([point.x, point.y]),
                    _ => None,
                })
                .collect();
            probe
                .emitted
                .push(json!({"action": label, "positions": positions}));
            input.events.extend(events);
        }
    }

    pub(super) fn object_smoke_canvas(&mut self, rect: egui::Rect) {
        if let Some(probe) = self.object_smoke.as_mut()
            && !probe.pick_surround
        {
            probe.canvas = rect.is_positive().then_some(rect);
        }
    }

    pub(super) fn object_smoke_surround_canvas(&mut self, rect: egui::Rect) {
        if let Some(probe) = self.object_smoke.as_mut()
            && probe.pick_surround
        {
            probe.canvas = rect.is_positive().then_some(rect);
        }
    }

    pub(super) fn object_smoke_button(&mut self, response: &egui::Response) {
        let Some(probe) = self.object_smoke.as_mut() else {
            return;
        };
        probe.button_clicked |= response.clicked();
        if probe.position.as_ref().is_some_and(|position| {
            matches!(
                position.stage,
                PositionStage::InitialButton
                    | PositionStage::InitialDown
                    | PositionStage::InitialApplied
            )
        }) {
            return;
        }
        if probe.phase != Phase::WaitingButton {
            return;
        }
        let frame = response.ctx.cumulative_frame_nr();
        let visible = response
            .interact_rect
            .contains_rect(response.rect.shrink(1.))
            && response
                .ctx
                .content_rect()
                .contains_rect(response.rect.shrink(1.));
        let stable = probe.button.is_some_and(|old| {
            old.min.distance(response.rect.min) < 0.5 && old.max.distance(response.rect.max) < 0.5
        });
        if probe.button_frame != Some(frame) {
            probe.button_stable = if stable {
                probe.button_stable.saturating_add(1)
            } else {
                0
            };
            probe.button_frame = Some(frame);
        }
        probe.button = Some(response.rect);
        probe.button_ready = response.enabled() && visible && probe.button_stable >= 2;
        if response.enabled() && !visible {
            response.scroll_to_me_animation(
                Some(egui::Align::Center),
                egui::style::ScrollAnimation::none(),
            );
            response.ctx.request_repaint();
        }
    }

    pub(super) fn object_smoke_position_button(
        &mut self,
        response: &egui::Response,
        position: [f32; 2],
    ) {
        let Some(probe) = self
            .object_smoke
            .as_mut()
            .and_then(|probe| probe.position.as_mut())
        else {
            return;
        };
        if position_matches(position, probe.initial) {
            probe
                .initial_button
                .observe(response, probe.stage == PositionStage::InitialButton);
        }
        if probe.dynamic && position_matches(position, [0.75, 0.5]) {
            probe
                .right_button
                .observe(response, probe.stage == PositionStage::RightButton);
        }
    }

    fn object_smoke_initial_position(&mut self, probe: &mut Session) -> Result<bool, String> {
        let Some(position) = probe.position.as_mut() else {
            return Ok(true);
        };
        match position.stage {
            PositionStage::InitialButton if position.initial_button.ready => {
                let point = position
                    .initial_button
                    .rect
                    .ok_or("Initial position preset has no button")?
                    .center();
                position.revision_before = Some(self.composition_revision);
                position.advance(PositionStage::InitialDown);
                probe.queue(
                    "initial_position_press",
                    vec![egui::Event::PointerMoved(point), button_event(point, true)],
                );
                return Ok(false);
            }
            PositionStage::InitialDown => {
                let point = position
                    .initial_button
                    .rect
                    .ok_or("Initial position button disappeared")?
                    .center();
                position.advance(PositionStage::InitialApplied);
                probe.queue("initial_position_release", vec![button_event(point, false)]);
                return Ok(false);
            }
            PositionStage::InitialApplied => {
                if position.initial_button.clicked
                    && position_matches(self.tracking_position, position.initial)
                {
                    position.initial_revision = Some(self.composition_revision);
                    position.advance(PositionStage::FollowingInitial);
                    return Ok(true);
                }
            }
            PositionStage::InitialButton => {}
            _ => return Ok(true),
        }
        if position.stage_since.elapsed() > Duration::from_secs(15) {
            return Err(format!(
                "Actual initial composition preset was not applied: {:?}",
                position.initial
            ));
        }
        Ok(false)
    }

    fn object_smoke_step(&mut self, probe: &mut Session) -> Result<bool, String> {
        if let Some(error) = &probe.error {
            return Err(error.clone());
        }
        if let Some(error) = &self.error {
            return Err(format!("Native editor error: {error}"));
        }
        if probe.began.elapsed() > Duration::from_secs(120) {
            return Err(format!(
                "Object smoke timed out in {:?}: {}",
                probe.phase, self.status
            ));
        }
        if self.busy.is_some() || self.texture.is_none() {
            return Ok(false);
        }
        if probe.pending_input.is_some() {
            return Ok(false);
        }
        if !self.object_smoke_initial_position(probe)? {
            return Ok(false);
        }
        match probe.phase {
            Phase::WaitingButton if probe.button_ready => {
                if let Some(loss) = probe.loss.as_mut() {
                    let source = self
                        .project
                        .source
                        .as_ref()
                        .ok_or("Loss probe has no source")?;
                    let mut paths = vec![source.path.clone()];
                    paths.extend(source.second_path.iter().cloned());
                    paths.extend(self.project_path.iter().cloned());
                    for path in paths {
                        let path = fs::canonicalize(path).map_err(|error| error.to_string())?;
                        if !loss.original_files.iter().any(|file| file.path == path) {
                            loss.original_files.push(OriginalFile::inspect(path)?);
                        }
                    }
                    loss.before = Some(self.project.clone());
                }
                let point = probe
                    .button
                    .ok_or("Object button has no rectangle")?
                    .center();
                probe.queue(
                    "object_button_press",
                    vec![egui::Event::PointerMoved(point), button_event(point, true)],
                );
                probe.advance(Phase::ButtonDown);
            }
            Phase::ButtonDown => {
                let point = probe.button.ok_or("Object button disappeared")?.center();
                probe.queue("object_button_release", vec![button_event(point, false)]);
                probe.advance(Phase::WaitingSelection);
            }
            Phase::WaitingSelection if self.selecting_object => {
                if !probe.button_clicked {
                    return Err("Object selection began without an actual button click".into());
                }
                probe.entered_selection = true;
                if probe.pick_surround && probe.canvas.is_none() {
                    if probe.phase_since.elapsed() > Duration::from_secs(15) {
                        return Err(
                            "The actual RGB360degree selection surface did not become ready".into(),
                        );
                    }
                    return Ok(false);
                }
                let rect = probe
                    .canvas
                    .ok_or("Object selection has no visible canvas")?;
                if probe.pick_surround {
                    let frame = self
                        .displayed_frame
                        .as_ref()
                        .ok_or("Source360 selection has no displayed original output")?;
                    let surround = frame
                        .surround
                        .as_ref()
                        .ok_or("Source360 selection surface has no RGB/basis snapshot")?;
                    probe.selection_origin = Some(SelectionOrigin {
                        time: frame.time,
                        view: frame.view,
                        mode: frame.stabilization,
                        compensation: frame.compensation,
                        aspect: f64::from(frame.picture.width) / f64::from(frame.picture.height),
                        panorama_compensation: surround.compensation,
                        source_identity: std::sync::Arc::as_ptr(&frame.source) as usize,
                        picture_identity: std::sync::Arc::as_ptr(&frame.picture) as usize,
                    });
                }
                let point = rect.min
                    + egui::vec2(
                        rect.width() * probe.click[0],
                        rect.height() * probe.click[1],
                    );
                probe.pointer = Some(point);
                probe.queue(
                    "object_canvas_press",
                    vec![egui::Event::PointerMoved(point), button_event(point, true)],
                );
                probe.advance(Phase::CanvasDown);
            }
            Phase::CanvasDown => {
                let point = probe
                    .pointer
                    .ok_or("Object canvas press was not retained")?;
                probe.queue("object_canvas_release", vec![button_event(point, false)]);
                probe.advance(Phase::WaitingDetection);
            }
            Phase::WaitingDetection => {
                probe.pending_seen |= self.pending_object_selection.is_some();
                if probe.pick_surround
                    && let Some(pending) = self.pending_object_selection.as_ref()
                {
                    let direction = pending.source_direction.ok_or(
                        "Source360 click did not create an actual BODY-ray selection request",
                    )?;
                    let origin = probe
                        .selection_origin
                        .ok_or("Source360 click omitted the original output snapshot")?;
                    if !same_time(pending.origin.time, origin.time)
                        || !view_matches(pending.origin.view, origin.view)
                        || pending.origin.stabilization != origin.mode
                        || std::sync::Arc::as_ptr(&pending.origin.source) as usize
                            != origin.source_identity
                        || std::sync::Arc::as_ptr(&pending.origin.picture) as usize
                            != origin.picture_identity
                        || pending.origin.compensation.dot(origin.compensation).abs() < 1. - 1e-10
                    {
                        return Err("Source360 click did not retain the exact original output frame/time/state".into());
                    }
                    let expected =
                        overview_click_direction(probe.click, origin.panorama_compensation);
                    if !direction.is_finite()
                        || direction.length_squared() <= 1e-18
                        || !direction
                            .normalize()
                            .abs_diff_eq(expected.normalize(), 1e-5)
                    {
                        return Err("Source360 click BODY-ray differs from its actual panorama position/basis".into());
                    }
                    let outside = direction_outside_output(direction, origin)?;
                    probe.outside_original_output = Some(outside);
                    if !outside {
                        return Err("PICK_SURROUND requires a real target direction outside the original output crop".into());
                    }
                    probe.source_direction = Some(direction);
                }
                if let Some(live) = self.live_tracking.as_ref()
                    && let Some(candidate) = live.object.as_ref()
                {
                    if !self.record_manual || !self.playing || !probe.pending_seen {
                        return Err(
                            "Click did not pass pending detection and start recording/playback"
                                .into(),
                        );
                    }
                    if probe.pick_surround {
                        let origin = probe
                            .selection_origin
                            .ok_or("Source360 selection omitted its original output settings")?;
                        if probe.source_direction.is_none()
                            || probe.outside_original_output != Some(true)
                        {
                            return Err("Source360 tracking started without an observed outside-crop BODY-ray request".into());
                        }
                        let preserved = (self.view.fov - origin.view.fov).abs() < 1e-6
                            && ((self.view.roll - origin.view.roll + 180.).rem_euclid(360.) - 180.)
                                .abs()
                                < 1e-6
                            && self.preview_stabilization == origin.mode
                            && same_time(live.anchor_time, origin.time);
                        probe.output_settings_preserved = Some(preserved);
                        if !preserved {
                            return Err("Source360 selection replaced original output FOV/roll/stabilization or source time".into());
                        }
                    }
                    // select_inner first checks the click in the actual displayed
                    // picture, then returns its same-source canonical reference.
                    // That bbox belongs to the centered640x480 tracking picture,
                    // so comparing it to the original canvas click mixes views.
                    if !canonical_detection_valid(&candidate.detection) {
                        return Err(
                            "Selected canonical tracking box is invalid or misses its center"
                                .into(),
                        );
                    }
                    probe.selected = Some(json!({"detection": candidate.detection,
                        "bbox_coordinates": "normalized canonical tracking perspective640x480; not the original clicked canvas",
                        "original_click_checked_by": if probe.pick_surround {
                            "actual panorama BODY-ray -> same-source perspective center in ObjectWorker::select_inner"
                        } else { "ObjectWorker::select_inner in the displayed origin picture" },
                        "class": candidate.detection.class_name(),
                        "raw_yaw": candidate.target.yaw, "raw_pitch": candidate.target.pitch}));
                    probe.start = Some(live.anchor_time);
                    if let Some(position) = probe.position.as_mut() {
                        if !position.initial_button.clicked
                            || !position_matches(self.tracking_position, position.initial)
                        {
                            return Err(
                                "Tracking did not retain the actual initial position-preset click"
                                    .into(),
                            );
                        }
                        position.tracking_id = Some(live.id);
                        position.anchor_identity =
                            Some(std::sync::Arc::as_ptr(&live.anchor) as usize);
                        position.anchor_time = Some(live.anchor_time);
                        position.settings = Some((self.view, self.preview_stabilization));
                    }
                    probe.initial_epoch = Some(self.recording_id);
                    probe.live_started = true;
                    probe.advance(Phase::Following);
                } else if probe.phase_since.elapsed() > Duration::from_secs(35) {
                    return Err(format!(
                        "Object click did not produce a real detected target: {}",
                        self.status
                    ));
                }
            }
            Phase::Following => return self.object_smoke_following(probe),
            Phase::Replay => return self.object_smoke_replay(probe),
            _ => {}
        }
        Ok(false)
    }

    fn object_smoke_position_following(&mut self, probe: &mut Session) -> Result<(), String> {
        let camera_only = camera_only_restart(probe);
        let Some(position) = probe.position.as_mut() else {
            return Ok(());
        };
        let live = self
            .live_tracking
            .as_ref()
            .ok_or("Composition change lost the tracking request")?;
        let identity = Some(live.id) == position.tracking_id
            && Some(std::sync::Arc::as_ptr(&live.anchor) as usize) == position.anchor_identity
            && position
                .anchor_time
                .is_some_and(|time| same_time(time, live.anchor_time));
        position.identity_preserved &= identity;
        if !identity {
            return Err(
                "Position control replaced the selected identity/immutable anchor/source time"
                    .into(),
            );
        }
        if let Some((view, mode)) = position.settings
            && ((self.view.fov - view.fov).abs() > 1e-6
                || ((self.view.roll - view.roll + 180.).rem_euclid(360.) - 180.).abs() > 1e-6
                || self.preview_stabilization != mode)
        {
            return Err("Position control changed output FOV/roll/stabilization".into());
        }
        if position.dynamic && self.object_pause.is_some() && !camera_only {
            return Err(
                "Clean dynamic composition fixture unexpectedly lost its detected identity".into(),
            );
        }
        if camera_only && self.object_pause.is_some() {
            position.camera_only_hold_seen = true;
        }
        if let Some(frame) = self.displayed_frame.as_ref()
            && let Some(applied) = frame.framing
            && applied.confirmed
            && Some(applied.id) == position.tracking_id
            && (position_matches(applied.requested, position.initial)
                || (position.dynamic && position_matches(applied.requested, [0.75, 0.5])))
        {
            // UI-presentation history and model-vote history have distinct
            // lifetimes. Later local refinements supersede the picture, while
            // earlier real DNN votes remain historical evidence only.
            retain_position_sample(
                &mut position.latest_samples,
                position_sample(frame, applied.target, applied.requested)?,
            );
        }

        // A paused output can be a non-DNN intermediate frame. Freeze its actual
        // confirmed raw ray before the click; reproject that same ray afterwards
        // without pretending the rerender is a new detector observation.
        if position.stage == PositionStage::RightApplied
            && !self.playing
            && position.right_button.clicked
            && position_matches(self.tracking_position, [0.75, 0.5])
            && let Some(frame) = self.displayed_frame.as_ref()
            && position
                .paused_time
                .is_some_and(|time| same_time(time, frame.time))
            && frame.framing.is_some_and(|applied| {
                applied.confirmed
                    && Some(applied.id) == position.tracking_id
                    && position_matches(applied.requested, [0.75, 0.5])
            })
        {
            let sample = position_sample(
                frame,
                position
                    .paused_target
                    .ok_or("Paused composition omitted its original raw target")?,
                [0.75, 0.5],
            )?;
            if position
                .paused_before
                .is_some_and(|before| view_matches(before, frame.view))
            {
                return Err("Right preset did not change the paused rendered view".into());
            }
            if !self.record_manual
                || !same_time(self.playhead, frame.time)
                || !self.project.keyframes.iter().any(|key| {
                    same_time(key.time, frame.time) && view_matches(key.view, frame.view)
                })
                || mismatch(
                    &self.project,
                    &[Sample {
                        time: frame.time,
                        view: frame.view,
                        mode: frame.stabilization,
                    }],
                )
                .is_some()
            {
                return Err(
                    "Paused composition did not record the actual same-time rendered view".into(),
                );
            }
            position.right_revision = Some(self.composition_revision);
            if position.right_revision == position.initial_revision {
                return Err("Right preset did not advance the composition revision".into());
            }
            position.paused_after = Some(sample);
            position.paused_project_saved = true;
            position.right_after_time = Some(frame.time);
            retain_sample(
                &mut probe.samples,
                Sample {
                    time: frame.time,
                    view: frame.view,
                    mode: frame.stabilization,
                },
            );
            position.advance(PositionStage::ResumeDown);
            position.resume_observation_index = Some(probe.observations.len());
            probe.queue("composition_resume_space_press", space_events(true));
            return Ok(());
        }

        if let Some(frame) = self.displayed_frame.as_ref()
            && let Some(applied) = frame.framing
            && applied.confirmed
            && Some(applied.id) == position.tracking_id
            && let Some(target) = frame.object_update.as_ref().and_then(|update| {
                (update.fresh
                    && same_time(update.time, frame.time)
                    && matches!(
                        update.state,
                        ObjectState::Following | ObjectState::Recovered
                    ))
                .then_some(update.target)
                .flatten()
            })
        {
            if position_matches(applied.requested, position.initial)
                && matches!(
                    position.stage,
                    PositionStage::FollowingInitial
                        | PositionStage::PauseDown
                        | PositionStage::WaitingPaused
                        | PositionStage::RightButton
                        | PositionStage::RightDown
                )
            {
                retain_position_sample(
                    &mut position.initial_samples,
                    position_sample(frame, target.direction(), position.initial)?,
                );
            } else if position_matches(applied.requested, [0.75, 0.5]) {
                let sample = position_sample(frame, target.direction(), [0.75, 0.5])?;
                if matches!(
                    position.stage,
                    PositionStage::FollowingRight | PositionStage::Complete
                ) && self.playing
                    && self.record_manual
                    && position
                        .right_after_time
                        .is_some_and(|time| frame.time > time + 1e-7)
                {
                    retain_position_sample(&mut position.right_samples, sample);
                }
            }
        }
        // Static POSITION preserves the ordinary pending/recovery contract.
        if !position.dynamic {
            return Ok(());
        }
        let intentional_pause = matches!(
            position.stage,
            PositionStage::PauseDown
                | PositionStage::WaitingPaused
                | PositionStage::RightButton
                | PositionStage::RightDown
                | PositionStage::RightApplied
                | PositionStage::ResumeDown
                | PositionStage::WaitingResumed
        );
        if (!self.record_manual && !(camera_only && self.object_pause.is_some() && self.playing))
            || (!self.playing && !intentional_pause)
        {
            position.recording_playback_preserved = false;
            return Err("Composition controls unexpectedly stopped recording/playback".into());
        }
        match position.stage {
            PositionStage::FollowingInitial if position.initial_samples.len() >= 3 => {
                position.advance(PositionStage::PauseDown);
                probe.queue("composition_pause_space_press", space_events(true));
                return Ok(());
            }
            PositionStage::PauseDown => {
                position.advance(PositionStage::WaitingPaused);
                probe.queue("composition_pause_space_release", space_events(false));
                return Ok(());
            }
            PositionStage::WaitingPaused if !self.playing => {
                let frame = self
                    .displayed_frame
                    .as_ref()
                    .ok_or("Paused composition has no displayed picture")?;
                if frame.framing.is_some_and(|applied| {
                    applied.confirmed && Some(applied.id) == position.tracking_id
                }) && same_time(self.playhead, frame.time)
                {
                    position.paused_time = Some(frame.time);
                    position.paused_before = Some(frame.view);
                    position.paused_target = frame.framing.map(|applied| applied.target);
                    position.advance(PositionStage::RightButton);
                }
            }
            PositionStage::RightButton if position.right_button.ready => {
                if self.playing {
                    return Err(
                        "Playback resumed before the actual paused right-preset click".into(),
                    );
                }
                let point = position
                    .right_button
                    .rect
                    .ok_or("Right preset has no rectangle")?
                    .center();
                position.advance(PositionStage::RightDown);
                probe.queue(
                    "right_position_press",
                    vec![egui::Event::PointerMoved(point), button_event(point, true)],
                );
                return Ok(());
            }
            PositionStage::RightDown => {
                let point = position
                    .right_button
                    .rect
                    .ok_or("Right preset disappeared")?
                    .center();
                position.advance(PositionStage::RightApplied);
                probe.queue("right_position_release", vec![button_event(point, false)]);
                return Ok(());
            }
            PositionStage::ResumeDown => {
                position.advance(PositionStage::WaitingResumed);
                probe.queue("composition_resume_space_release", space_events(false));
                return Ok(());
            }
            PositionStage::WaitingResumed if self.playing && self.record_manual => {
                position.advance(PositionStage::FollowingRight)
            }
            PositionStage::FollowingRight if position.right_samples.len() >= 3 => {
                position.advance(PositionStage::Complete)
            }
            _ => {}
        }
        if position.stage_since.elapsed() > Duration::from_secs(20) {
            return Err(format!(
                "Composition UI did not advance beyond {:?}",
                position.stage
            ));
        }
        Ok(())
    }

    fn object_smoke_following(&mut self, probe: &mut Session) -> Result<bool, String> {
        let start = probe.start.ok_or("Object tracking has no anchor time")?;
        if probe
            .loss
            .as_ref()
            .is_some_and(|loss| loss.terminal.is_some())
        {
            return self.object_smoke_expected_loss(probe);
        }
        if !probe.startup_only
            && !probe
                .position
                .as_ref()
                .is_some_and(|position| position.dynamic)
            && probe.observations.iter().any(|update| {
                update.fresh
                    && update.target.is_some()
                    && if probe.loss.is_some() {
                        update.time >= start + probe.occlusion[0] - 1e-7
                    } else {
                        in_occlusion(update.time, start, probe.occlusion)
                    }
            })
        {
            return Err("A confirmed object observation was reported inside the required full-gray occlusion".into());
        }
        let sample = Sample {
            time: self.preview_time,
            view: self.preview_view,
            mode: self.displayed_stabilization,
        };
        if self.object_pause.is_some() {
            if self.record_manual || !self.playing {
                return Err(
                    "Object search must keep playback running with recording suspended".into(),
                );
            }
            probe.pause_seen = true;
            probe.pause_ticks += 1;
            probe.required_pause_seen |= in_occlusion(sample.time, start, probe.occlusion);
            if let Some(loss) = probe.loss.as_mut()
                && loss.last_confirmed.is_none()
            {
                let frame = self
                    .last_confirmed_tracking
                    .as_ref()
                    .ok_or("Pending object loss has no last confirmed displayed frame")?;
                loss.last_confirmed = Some(Sample {
                    time: frame.time,
                    view: frame.view,
                    mode: frame.stabilization,
                });
            }
            let camera = camera_value(&self.project);
            if let Some(previous) = &probe.paused_camera {
                if *previous != camera {
                    probe.pause_camera_unchanged = false;
                    return Err("Camera/mode keys changed while object recovery was pending".into());
                }
            } else {
                probe.paused_camera = Some(camera);
                probe.pause_epoch = Some(self.recording_id);
            }
            retain_sample(&mut probe.paused_samples, sample);
            retain_sample(&mut probe.pending_held_samples, sample);
        } else if self.record_manual && self.playing && probe.accepted_picture(sample.time) {
            retain_sample(&mut probe.samples, sample);
        }
        if probe.paused_camera.is_some()
            && self.object_pause.is_none()
            && self.record_manual
            && self.playing
        {
            if probe.pause_epoch == Some(self.recording_id)
                || probe.initial_epoch == Some(self.recording_id)
            {
                return Err("Object recovery resumed with an old recording epoch".into());
            }
            let first_held = probe
                .pending_held_samples
                .first()
                .ok_or("Object pause had no displayed hold frame")?
                .time;
            let camera_only = camera_only_restart(probe);
            let restart_index = probe
                .position
                .as_ref()
                .and_then(|position| position.resume_observation_index);
            let exact_following = self.displayed_frame.as_ref().filter(|frame| {
                camera_only
                    && frame.time >= first_held - 1e-7
                    && frame.framing.is_some_and(|applied| {
                        applied.confirmed
                            && probe
                                .position
                                .as_ref()
                                .is_some_and(|position| Some(applied.id) == position.tracking_id)
                    })
                    && frame.object_update.as_ref().is_some_and(|update| {
                        update.state == ObjectState::Following && update.target.is_some()
                    })
                    && self.live_tracking.as_ref().is_some_and(|live| {
                        probe
                            .position
                            .as_ref()
                            .is_some_and(|position| Some(live.id) == position.tracking_id)
                    })
            });
            let fresh_recovery = probe
                .observations
                .iter()
                .enumerate()
                .rev()
                .find(|(index, update)| {
                    update.fresh
                        && update.target.is_some()
                        && (update.state == ObjectState::Recovered
                            || (camera_only
                                && update.state == ObjectState::Following
                                && restart_index.is_some_and(|start| *index >= start)))
                        && update.time >= first_held - 1e-7
                })
                .map(|(_, update)| update.time);
            let recovered=exact_following.map(|frame|frame.time).or(fresh_recovery)
                .ok_or("Recording resumed without an actual confirmed core update (or fresh recovered-object observation)")?;
            if camera_only && let Some(position) = probe.position.as_mut() {
                position.camera_only_confirmed_at = Some(recovered);
                position.camera_only_confirmation_fresh =
                    Some(exact_following.is_none_or(|frame| {
                        frame.object_update.as_ref().is_some_and(|update| {
                            update.fresh && same_time(update.time, frame.time)
                        })
                    }));
            }
            if let Some(error) = mismatch(&self.project, &probe.pending_held_samples) {
                return Err(format!(
                    "Recovered hold buffer differs from displayed camera state {error}"
                ));
            }
            for sample in &probe.pending_held_samples {
                retain_sample(&mut probe.samples, *sample);
            }
            probe.resumed = true;
            probe.resumed_epoch = Some(self.recording_id);
            if probe.required_pause_seen && recovered >= start + probe.occlusion[1] - 1e-7 {
                probe.required_recovered_at.get_or_insert(recovered);
            }
            probe.paused_camera = None;
            probe.pending_held_samples.clear();
        }
        self.object_smoke_position_following(probe)?;
        let accepted = probe.confirmed_times.len();
        let post_recovery = probe.required_recovered_at.map_or(0, |time| {
            probe
                .confirmed_times
                .iter()
                .filter(|observed| **observed >= time - 1e-7)
                .count()
        });
        let post_recovery_pictures = probe.required_recovered_at.map_or(0, |time| {
            probe
                .samples
                .iter()
                .filter(|sample| sample.time >= time - 1e-7)
                .count()
        });
        let position_ready = probe.position.as_ref().is_none_or(|position| {
            if position.dynamic {
                position.stage == PositionStage::Complete
            } else if probe.startup_only {
                position.initial_samples.len() >= 3
            } else {
                probe.required_recovered_at.is_some_and(|time| {
                    position
                        .initial_samples
                        .iter()
                        .filter(|sample| sample.time >= time - 1e-7)
                        .count()
                        >= 3
                })
            }
        });
        let dynamic = probe
            .position
            .as_ref()
            .is_some_and(|position| position.dynamic);
        let ready = if dynamic {
            position_ready
        } else if probe.startup_only {
            accepted >= 3
                && probe.samples.len() >= 3
                && !probe.pause_seen
                && probe.samples.last().is_some_and(|sample| {
                    sample.time - start >= probe.minimum_follow_seconds - 1e-7
                })
        } else if probe.loss.is_some() {
            false
        } else {
            probe.pause_seen
                && probe.pause_ticks > 0
                && !probe.paused_samples.is_empty()
                && probe.resumed
                && probe.required_pause_seen
                && probe.required_recovered_at.is_some()
                && post_recovery >= 3
                && post_recovery_pictures >= 3
        };
        let followed_long_enough = probe
            .samples
            .last()
            .is_some_and(|sample| sample.time - start >= probe.minimum_follow_seconds - 1e-7);
        if ready && position_ready && followed_long_enough && self.record_manual && self.playing {
            self.object_smoke_begin_replay(probe)?;
        } else if (!self.playing && !dynamic)
            || self
                .live_tracking
                .as_ref()
                .is_none_or(|live| live.object.is_none())
        {
            return Err(format!(
                "Object tracking stopped before required evidence (confirmed={accepted}, pause={}, resumed={}): {}",
                probe.pause_seen, probe.resumed, self.status
            ));
        }
        Ok(false)
    }

    fn object_smoke_expected_loss(&mut self, probe: &mut Session) -> Result<bool, String> {
        if probe
            .position
            .as_ref()
            .is_some_and(|position| position.initial_samples.is_empty())
        {
            return Err(
                "Terminal loss has no independently projected confirmed composition before masking"
                    .into(),
            );
        }
        let loss = probe.loss.as_mut().ok_or("No expected-loss probe")?;
        let terminal = loss
            .terminal
            .as_ref()
            .ok_or("No terminal object observation")?;
        let confirmed = loss
            .last_confirmed
            .ok_or("No confirmed picture retained before object loss")?;
        let before = loss
            .before
            .as_ref()
            .ok_or("No original loss-test project")?;
        if !probe.pause_seen
            || !probe.required_pause_seen
            || probe.paused_samples.is_empty()
            || probe.confirmed_times.is_empty()
        {
            return Err("Expected loss did not first show a detected target and recording pause inside the masked interval".into());
        }
        if probe.resumed || probe.recovered_at.is_some() {
            return Err("A permanently masked target was falsely recovered".into());
        }
        if self.playing
            || self.record_manual
            || self.manual_recorder.is_some()
            || self.live_tracking.is_some()
            || self.object_pause.is_some()
            || !same_time(self.playhead, confirmed.time)
            || !same_time(self.preview_time, confirmed.time)
            || !view_matches(self.view, confirmed.view)
            || !view_matches(self.preview_view, confirmed.view)
            || self.preview_stabilization != confirmed.mode
            || self.displayed_stabilization != confirmed.mode
        {
            return Err(format!(
                "Terminal object loss did not stop/restore its last confirmed picture{:.9}: play={},record={},playhead={:.9},picture={:.9}",
                confirmed.time, self.playing, self.record_manual, self.playhead, self.preview_time
            ));
        }
        if self.recording_id == probe.pause_epoch.unwrap_or(self.recording_id) {
            return Err("Terminal object loss retained its paused recording epoch".into());
        }
        if camera_value(&self.project)
            != *probe
                .paused_camera
                .as_ref()
                .ok_or("No paused camera snapshot")?
        {
            return Err("Terminal object loss committed provisional camera/mode samples".into());
        }
        if !before
            .keyframes
            .iter()
            .any(|key| key.time > confirmed.time + 1e-7)
            || !before
                .stabilization_keyframes
                .iter()
                .any(|key| key.time > confirmed.time + 1e-7)
        {
            return Err("EXPECT_LOSS requires pre-existing future camera AND stabilization keys for a meaningful preservation check".into());
        }
        if !future_keys_preserved(before, &self.project, confirmed.time) {
            return Err("Terminal object loss altered existing future keys or retained a new provisional tail".into());
        }
        if noncamera_value(before)? != noncamera_value(&self.project)? {
            return Err(
                "Terminal object loss changed source, trim, export, calibration or sensor settings"
                    .into(),
            );
        }
        let confirmed_samples: Vec<_> = probe
            .samples
            .iter()
            .copied()
            .filter(|sample| sample.time <= confirmed.time + 1e-7)
            .collect();
        if let Some(error) = mismatch(&self.project, &confirmed_samples) {
            return Err(format!(
                "Terminal object loss changed confirmed camera samples {error}"
            ));
        }
        if let Some(missing) = terminal.first_missing_time {
            if confirmed.time >= missing - 1e-7 {
                return Err("Last confirmed picture overlaps the missing-object interval".into());
            }
        } else {
            return Err("Terminal object loss omitted its first missing source time".into());
        }
        let project_value =
            serde_json::to_value(&self.project).map_err(|error| error.to_string())?;
        if let Some(stable) = &loss.stable_project {
            if *stable != project_value {
                return Err("A late preview callback changed the stopped loss-test project".into());
            }
        } else {
            loss.stable_project = Some(project_value);
            loss.stopped_since = Some(Instant::now());
            loss.stopped = true;
            loss.future_preserved = true;
            loss.no_provisional_tail = true;
        }
        if !loss
            .stopped_since
            .is_some_and(|time| time.elapsed() >= Duration::from_millis(750))
        {
            return Ok(false);
        }
        for original in &loss.original_files {
            if *original != OriginalFile::inspect(original.path.clone())? {
                return Err(format!(
                    "Loss probe changed an original file: {}",
                    original.path.display()
                ));
            }
        }
        loss.original_files_unchanged = true;
        loss.late_results_ignored = true;
        self.object_smoke_save_project(probe)?;
        Ok(true)
    }

    fn object_smoke_begin_replay(&mut self, probe: &mut Session) -> Result<(), String> {
        self.toggle_recording();
        // The probe restarts playback in this same UI tick. Apply the stopped
        // audio state first, otherwise the next tick reads the previous stream's
        // position and can reach trim_end before the seek presents any frame.
        self.sync_audio();
        if let Some(error) = mismatch(&self.project, &probe.samples) {
            return Err(format!(
                "Recorded object camera path differs from presented frames {error}"
            ));
        }
        self.object_smoke_save_project(probe)?;
        let start = probe.start.ok_or("Object selection has no anchor time")?;
        self.playhead = start;
        self.view = self.project.view_at(start);
        self.preview_stabilization = self.project.stabilization_at(start);
        self.follow_keys = true;
        self.generation += 1;
        self.preview_signature.clear();
        self.toggle_playback();
        probe.advance(Phase::Replay);
        Ok(())
    }

    fn object_smoke_save_project(&mut self, probe: &mut Session) -> Result<(), String> {
        let saved = probe.report.with_extension("gyro");
        if let Some(original) = self.project_path.as_ref()
            && fs::canonicalize(original)
                .ok()
                .zip(fs::canonicalize(&saved).ok())
                .is_some_and(|(a, b)| a == b)
        {
            return Err("Object smoke output must not overwrite its input project".into());
        }
        if let Some(parent) = saved
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)
                .map_err(|error| format!("Create object smoke output: {error}"))?;
        }
        self.project
            .save(&saved)
            .map_err(|error| format!("Save object camera path: {error:#}"))?;
        let restored = Project::load(&saved)
            .map_err(|error| format!("Reload object camera path: {error:#}"))?;
        if camera_value(&self.project) != camera_value(&restored)
            || mismatch(&restored, &probe.samples).is_some()
        {
            return Err("Object camera/mode path changed after save/reload".into());
        }
        probe.disk_roundtrip = true;
        self.project = restored;
        Ok(())
    }

    fn object_smoke_replay(&mut self, probe: &mut Session) -> Result<bool, String> {
        let start = probe.start.ok_or("Replay has no recorded start time")?;
        let period = 1.
            / self
                .project
                .source
                .as_ref()
                .map_or(24., |source| source.fps.min(self.preview_fps));
        if self.preview_time <= start + period * 2. + 1e-7 {
            probe.replay_rewound = true;
        }
        if probe.replay_rewound {
            let sample = Sample {
                time: self.preview_time,
                view: self.preview_view,
                mode: self.displayed_stabilization,
            };
            if let Some(error) = mismatch(&self.project, &[sample]) {
                return Err(format!(
                    "Replayed frame differs from saved camera state {error}"
                ));
            }
            retain_time(&mut probe.replay_times, sample.time);
            if probe.samples.iter().any(|old| {
                same_time(old.time, sample.time)
                    && view_matches(old.view, sample.view)
                    && old.mode == sample.mode
            }) {
                retain_time(&mut probe.replay_matches, sample.time);
                probe.replay_pause_match |= probe.paused_samples.iter().any(|old| {
                    same_time(old.time, sample.time)
                        && in_occlusion(old.time, start, probe.occlusion)
                });
                probe.replay_post_recovery_match |= probe
                    .required_recovered_at
                    .is_some_and(|time| sample.time >= time - 1e-7);
            }
            if let Some(position) = probe.position.as_mut() {
                let matches = |old: &PositionSample| {
                    same_time(old.time, sample.time)
                        && view_matches(old.view, sample.view)
                        && old.mode == sample.mode
                };
                position.replay_initial |= position
                    .latest_samples
                    .iter()
                    .any(|old| position_matches(old.requested, position.initial) && matches(old));
                position.replay_right |= position
                    .latest_samples
                    .iter()
                    .any(|old| position_matches(old.requested, [0.75, 0.5]) && matches(old));
            }
            if probe.replay_matches.len() >= 3
                && (probe.startup_only
                    || probe
                        .position
                        .as_ref()
                        .is_some_and(|position| position.dynamic)
                    || (probe.replay_pause_match && probe.replay_post_recovery_match))
                && probe.position.as_ref().is_none_or(|position| {
                    position.replay_initial && (!position.dynamic || position.replay_right)
                })
            {
                return Ok(true);
            }
        }
        if probe.phase_since.elapsed() > Duration::from_secs(35) || !self.playing {
            return Err(format!(
                "Object replay lacks matched frames (matched={}, held={}, post_recovery={})",
                probe.replay_matches.len(),
                probe.replay_pause_match,
                probe.replay_post_recovery_match
            ));
        }
        Ok(false)
    }

    fn object_smoke_finish(
        &mut self,
        probe: &mut Session,
        error: Option<String>,
        ctx: &egui::Context,
    ) {
        self.playing = false;
        self.stop_manual_recording();
        self.sync_audio();
        let observations: Vec<_> = probe.observations.iter().map(|update| json!({
            "time": update.time, "state": format!("{:?}", update.state), "fresh": update.fresh,
            "matched_index": update.matched_index, "similarity": update.similarity,
            "evidence": update.evidence.map(|e| json!({
                "detector_confidence":e.confidence, "weak":e.weak,
                "anchor_similarity":e.anchor_similarity,"memory_similarity":e.memory_similarity,
                "memory_used":e.memory_used,
            })),
            "target": update.target.map(|target| json!({"yaw": target.yaw, "pitch": target.pitch})),
            "last_confirmed_time": update.last_confirmed_time,
            "first_missing_time": update.first_missing_time, "lost_at": update.lost_at,
        })).collect();
        let composition_samples:Vec<_>=probe.position.iter().flat_map(|position|position.initial_samples.iter().chain(position.right_samples.iter()))
        .filter(|sample|probe.samples.iter().any(|latest|same_time(latest.time,sample.time)&&view_matches(latest.view,sample.view)&&latest.mode==sample.mode))
        .map(|sample|json!({
            "time":sample.time,"target":sample.target.to_array(),"requested":sample.requested,
            "actual":sample.reported,"projected":sample.projected,"error":sample.error,
            "goal_view":sample.goal_view,"goal_projected":sample.goal_projected,
            "goal_error":sample.goal_error,"smoothing":sample.smoothing,
            "confirmed":true,"limited":false,"view":sample.view,"stabilization":sample.mode,
            "compensation_xyzw":sample.compensation.to_array(),"aspect":sample.aspect,
            "evidence":"same-source-time fresh accepted ObjectUpdate target independently projected through actual and exact goal views; smoothing lag is reported separately"
        })).collect();
        let composition=probe.position.as_ref().map(|position| {
            let paused_applied=position.paused_after.map(|sample|json!({"time":sample.time,"view":sample.view,
                "target":sample.target.to_array(),"requested":sample.requested,"actual":sample.reported,
                "projected":sample.projected,"error":sample.error,"confirmed":true,
                "goal_view":sample.goal_view,"goal_projected":sample.goal_projected,
                "goal_error":sample.goal_error,"smoothing":sample.smoothing,
                "fresh_observation_added":false}));
            json!({
                "dynamic":position.dynamic,"initial_requested":position.initial,
                "stage":format!("{:?}",position.stage),"initial_preset_clicked":position.initial_button.clicked,
                "right_preset_clicked":position.right_button.clicked,"initial_revision":position.initial_revision,
                "before_initial_revision":position.revision_before,
                "right_revision":position.right_revision,"tracking_id":position.tracking_id,
                "immutable_anchor_time":position.anchor_time,"identity_anchor_preserved":position.identity_preserved,
                "position_controls_preserved_recording_playback":position.recording_playback_preserved,
                "initial_fresh_displayed_frames":position.initial_samples.len(),"right_fresh_displayed_frames":position.right_samples.len(),
                "paused_source_time":position.paused_time,"paused_view_before":position.paused_before,
                "paused_composition_saved_at_same_time":position.paused_project_saved,
                "intentional_restart_camera_only_hold":position.camera_only_hold_seen,
                "intentional_restart_core_confirmation_time":position.camera_only_confirmed_at,
                "fresh_confirmation":position.camera_only_confirmation_fresh,
                "paused_applied":paused_applied,
                "latest_presented_picture_count":position.latest_samples.len(),
                "replayed_initial_composition":position.replay_initial,"replayed_right_composition":position.replay_right
            })
        });
        probe.completion = Some(json!({
            "ok": error.is_none(), "error": error, "probe": "actual native object click + DNN worker",
            "startup_only": probe.startup_only, "selected": probe.selected,
            "minimum_follow_seconds": probe.minimum_follow_seconds,
            "selection_surface": if probe.pick_surround {"source360_equirectangular"} else {"output_perspective"},
            "outside_original_output": probe.outside_original_output,
            "source_direction_request_observed": probe.source_direction.is_some(),
            "source_direction": probe.source_direction.map(|direction|direction.to_array()),
            "output_fov_roll_stabilization_preserved": probe.output_settings_preserved,
            "composition":composition,
            "composition_samples":composition_samples,
            "same_source_picture_revisions":probe.picture_revisions,
            "original_output": probe.selection_origin.map(|origin|json!({
                "time":origin.time,"view":origin.view,"stabilization":origin.mode,
                "aspect":origin.aspect,"compensation_xyzw":origin.compensation.to_array(),
                "panorama_compensation_xyzw":origin.panorama_compensation.to_array(),
                "source_and_picture_identity_checked_against_pending_request": probe.source_direction.is_some()
            })),
            "expected_terminal_loss": probe.loss.as_ref().map(|loss| json!({
                "stopped_recording_and_playback": loss.stopped,
                "last_confirmed_picture_time": loss.last_confirmed.map(|sample| sample.time),
                "terminal_model_observation_time": loss.terminal.as_ref().map(|update| update.time),
                "last_confirmed_model_time": loss.terminal.as_ref().map(|update| update.last_confirmed_time),
                "first_missing_time": loss.terminal.as_ref().and_then(|update| update.first_missing_time),
                "future_camera_and_mode_keys_preserved": loss.future_preserved,
                "provisional_tail_not_committed": loss.no_provisional_tail,
                "stable_after750ms": loss.late_results_ignored,
                "original_files_unchanged": loss.original_files_unchanged,
                "original_file_check": "full-stream FNV-1a64(non-cryptographic), byte length and modification time; maximum128MiB per fixture file",
                "original_files": loss.original_files.iter().map(|file| json!({
                    "path":file.path,"length":file.length,"modified_ns":file.modified_ns,
                    "fnv1a64":format!("{:016x}",file.fingerprint)
                })).collect::<Vec<_>>()
            })),
            "input": {"path": "native egui RawInput primary clicks; no detections or tracking state injected",
                "normalized_click": probe.click, "button_clicked": probe.button_clicked,
                "entered_object_selection": probe.entered_selection, "pending_detection_observed": probe.pending_seen,
                "live_recording_playback_started": probe.live_started, "actions": probe.emitted},
            "confirmed_source_frames": probe.confirmed_times.len(), "recorded_samples": probe.samples.len(),
            "recording_pause_observed": probe.pause_seen, "pause_ui_ticks": probe.pause_ticks,
            "provisional_displayed_frames": probe.paused_samples.len(), "camera_unchanged_during_pause": probe.pause_camera_unchanged,
            "recovered_at": probe.recovered_at, "recording_resumed": probe.resumed,
            "occlusion_contract": {"relative_seconds": probe.occlusion,
                "pause_in_required_window": probe.required_pause_seen,
                "recovered_after_required_window": probe.required_recovered_at},
            "recording_epochs": {"initial": probe.initial_epoch, "paused": probe.pause_epoch, "resumed": probe.resumed_epoch},
            "project_roundtrip": probe.disk_roundtrip, "replay_rewound": probe.replay_rewound,
            "replay_presented_frames": probe.replay_times.len(), "replayed_original_frame_matches": probe.replay_matches.len(),
            "replayed_committed_hold": probe.replay_pause_match, "replayed_after_recovery": probe.replay_post_recovery_match,
            "observations": observations, "backend": self.backend,
            "source": self.project.source.as_ref().map(|source| source.path.display().to_string()),
            "saved_project": probe.report.with_extension("gyro"), "screenshot": probe.report.with_extension("png"),
            "screenshot_saved": false, "elapsed_seconds": probe.began.elapsed().as_secs_f64(),
        }));
        probe.screenshot_since = Some(Instant::now());
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        ctx.request_repaint();
    }

    fn object_smoke_capture(&mut self, probe: &mut Session, ctx: &egui::Context) -> bool {
        let screenshot = ctx.input(|input| {
            input.events.iter().find_map(|event| {
                if let egui::Event::Screenshot { image, .. } = event {
                    Some(image.clone())
                } else {
                    None
                }
            })
        });
        if let Some(image) = screenshot {
            let pixels: Vec<_> = image
                .pixels
                .iter()
                .flat_map(|pixel| pixel.to_array())
                .collect();
            if let Some(parent) = probe
                .report
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                let _ = fs::create_dir_all(parent);
            }
            match image::save_buffer(
                probe.report.with_extension("png"),
                &pixels,
                image.size[0] as u32,
                image.size[1] as u32,
                image::ColorType::Rgba8,
            ) {
                Ok(()) => probe.screenshot_saved = true,
                Err(error) => {
                    if let Some(result) = probe.completion.as_mut() {
                        result["ok"] = false.into();
                        result["error"] = format!("Object screenshot: {error}").into();
                    }
                }
            }
        }
        if !probe.screenshot_saved
            && probe
                .screenshot_since
                .is_some_and(|time| time.elapsed() < Duration::from_secs(5))
        {
            ctx.request_repaint();
            return false;
        }
        if let Some(result) = probe.completion.as_mut() {
            result["screenshot_saved"] = probe.screenshot_saved.into();
            result["elapsed_seconds"] = probe.began.elapsed().as_secs_f64().into();
            if !probe.screenshot_saved {
                result["ok"] = false.into();
                result["error"] = "Object native screenshot did not arrive".into();
            }
            match serde_json::to_vec_pretty(result)
                .map_err(|error| error.to_string())
                .and_then(|bytes| {
                    fs::write(&probe.report, bytes).map_err(|error| error.to_string())
                }) {
                Ok(()) => {}
                Err(error) => eprintln!("Cannot write object smoke report: {error}"),
            }
        }
        self.allow_close = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        true
    }

    pub(super) fn object_smoke_tick(&mut self, ctx: &egui::Context) {
        let Some(mut probe) = self.object_smoke.take() else {
            return;
        };
        if probe.completion.is_some() {
            if !self.object_smoke_capture(&mut probe, ctx) {
                self.object_smoke = Some(probe);
            }
            return;
        }
        match self.object_smoke_step(&mut probe) {
            Ok(true) => self.object_smoke_finish(&mut probe, None, ctx),
            Err(error) => self.object_smoke_finish(&mut probe, Some(error), ctx),
            Ok(false) => {}
        }
        ctx.request_repaint();
        self.object_smoke = Some(probe);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn click_requires_exactly_two_finite_normalized_coordinates() {
        assert_eq!(parse_click(" 0.47, 0.69 ").unwrap(), [0.47, 0.69]);
        for value in ["NaN,0.5", "1.01,0.5", "-0.1,0.2", "0.5", "0.1,0.2,0.3"] {
            assert!(parse_click(value).is_err(), "{value}");
        }
    }

    #[test]
    fn canonical_box_checks_its_own_center_and_coco_contract() {
        let valid = Detection {
            bbox: [0.3, 0.2, 0.7, 0.9],
            class_id: 0,
            confidence: 0.9,
        };
        assert!(canonical_detection_valid(&valid));
        for detection in [
            Detection {
                bbox: [0.6, 0.2, 0.8, 0.9],
                ..valid.clone()
            },
            Detection {
                bbox: [0.3, f32::NAN, 0.7, 0.9],
                ..valid.clone()
            },
            Detection {
                confidence: f32::NAN,
                ..valid.clone()
            },
            Detection {
                confidence: 0.29,
                ..valid.clone()
            },
            Detection {
                class_id: 80,
                ..valid.clone()
            },
        ] {
            assert!(!canonical_detection_valid(&detection));
        }
    }

    #[test]
    fn occlusion_contract_uses_relative_half_open_source_times() {
        assert_eq!(parse_occlusion("0.8,1.6").unwrap(), [0.8, 1.6]);
        assert!(in_occlusion(79. + 20. / 24., 79., [0.8, 1.6]));
        assert!(!in_occlusion(79. + 19. / 24., 79., [0.8, 1.6]));
        assert!(!in_occlusion(80.6, 79., [0.8, 1.6]));
        for value in ["0.8,0.8", "1.6,0.8", "NaN,1.6", "-0.1,2", "0.8,1.6,2"] {
            assert!(parse_occlusion(value).is_err(), "{value}");
        }
    }

    #[test]
    fn saved_frame_check_detects_angle_and_mode_changes() {
        let mut project = Project::default();
        let sample = Sample {
            time: 1.,
            view: View::default(),
            mode: Stabilization::Off,
        };
        project.set_keyframe(1., sample.view);
        project.stabilization = Stabilization::Off;
        assert!(mismatch(&project, &[sample]).is_none());
        project.set_keyframe(
            1.,
            View {
                yaw: 30.,
                ..sample.view
            },
        );
        assert!(mismatch(&project, &[sample]).is_some());
        project.set_keyframe(1., sample.view);
        project.stabilization = Stabilization::Lock;
        assert!(mismatch(&project, &[sample]).is_some());
    }

    #[test]
    fn repeated_presentations_replace_one_sample_and_do_not_fake_three_frames() {
        let mut samples = Vec::new();
        let mut times = Vec::new();
        for yaw in [0., 5., 10.] {
            retain_sample(
                &mut samples,
                Sample {
                    time: 1.,
                    view: View {
                        yaw,
                        ..View::default()
                    },
                    mode: Stabilization::Off,
                },
            );
            retain_time(&mut times, 1.);
        }
        assert_eq!(times.len(), 1);
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].view.yaw, 10.);
    }

    #[test]
    fn terminal_loss_future_check_rejects_provisional_tail_and_deleted_sentinels() {
        let mut original = Project::default();
        original.set_keyframe(
            7.,
            View {
                yaw: 133.,
                ..View::default()
            },
        );
        original
            .stabilization_keyframes
            .push(gyro_reframe::model::StabilizationKeyframe {
                time: 7.,
                mode: Stabilization::Lock,
            });
        let mut stopped = original.clone();
        stopped.set_keyframe(
            0.5,
            View {
                yaw: 20.,
                ..View::default()
            },
        );
        assert!(future_keys_preserved(&original, &stopped, 0.5));
        let mut provisional = stopped.clone();
        provisional.set_keyframe(
            1.,
            View {
                yaw: 20.,
                ..View::default()
            },
        );
        assert!(!future_keys_preserved(&original, &provisional, 0.5));
        let mut deleted = stopped.clone();
        deleted.keyframes.retain(|key| key.time < 7.);
        assert!(!future_keys_preserved(&original, &deleted, 0.5));
        stopped.stabilization_keyframes.clear();
        assert!(!future_keys_preserved(&original, &stopped, 0.5));
    }

    #[test]
    fn original_fixture_check_reads_middle_bytes_and_detects_same_length_changes() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gyro-object-loss-source-{}-{unique}.bin",
            std::process::id()
        ));
        let mut data = vec![17; 200_000];
        fs::write(&path, &data).unwrap();
        let before = OriginalFile::inspect(path.clone()).unwrap();
        let identical = OriginalFile::inspect(path.clone()).unwrap();
        assert_eq!(before, identical);
        data[100_000] = 18;
        fs::write(&path, &data).unwrap();
        let changed = OriginalFile::inspect(path.clone()).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!(before.length, changed.length);
        assert_ne!(before.fingerprint, changed.fingerprint);
    }

    #[test]
    fn source360_probe_requires_a_ray_outside_actual_rolled_output_frustum() {
        let origin = SelectionOrigin {
            time: 0.,
            view: View {
                yaw: 120.,
                pitch: 0.,
                roll: 19.,
                fov: 35.,
            },
            mode: Stabilization::Off,
            compensation: DQuat::IDENTITY,
            aspect: 16. / 9.,
            panorama_compensation: DQuat::IDENTITY,
            source_identity: 0,
            picture_identity: 0,
        };
        let selected = overview_click_direction([0.47, 0.72], origin.panorama_compensation);
        assert!(direction_outside_output(selected, origin).unwrap());
        let rotation = origin.compensation * gyro_reframe::render::view_rotation(origin.view);
        assert!(!direction_outside_output(rotation * DVec3::Z, origin).unwrap());
        let tangent = (origin.view.fov.to_radians() * 0.5).tan();
        let edge = rotation * DVec3::new(tangent, 0., 1.).normalize();
        assert!(!direction_outside_output(edge, origin).unwrap());
        let beyond = rotation * DVec3::new(tangent + 1e-5, 0., 1.).normalize();
        assert!(direction_outside_output(beyond, origin).unwrap());
        let vertical = rotation * DVec3::new(0., 0.2, 1.).normalize();
        assert!(direction_outside_output(vertical, origin).unwrap());
        assert!(
            !direction_outside_output(
                vertical,
                SelectionOrigin {
                    aspect: 9. / 16.,
                    ..origin
                }
            )
            .unwrap()
        );
        assert!(direction_outside_output(DVec3::ZERO, origin).is_err());
        assert!(direction_outside_output(DVec3::new(f64::NAN, 0., 1.), origin).is_err());
    }

    #[test]
    fn source360_probe_click_ray_uses_the_displayed_panorama_basis() {
        let compensation = DQuat::from_rotation_x(-0.8) * DQuat::from_rotation_y(1.4);
        for (point, local) in [
            ([0.5, 0.5], DVec3::Z),
            ([0.75, 0.5], DVec3::X),
            ([0., 0.5], DVec3::NEG_Z),
            ([0.5, 0.], DVec3::Y),
        ] {
            let actual = overview_click_direction(point, compensation);
            assert!(actual.abs_diff_eq(compensation * local, 1e-12));
        }
    }

    #[test]
    fn composition_input_requires_real_visible_grid_presets() {
        for point in ["0.25,0.5", "0.75,0.5", "0.5,0.75", "0.25,0.25"] {
            assert!(parse_position(point).is_ok(), "{point}");
        }
        for point in ["0.1,0.5", "0.5,0.99", "NaN,0.5", "0.5", "0.5,0.5,0.5"] {
            assert!(parse_position(point).is_err(), "{point}");
        }
    }

    #[test]
    fn independent_composition_projection_preserves_roll_aspect_and_compensation() {
        let view = View {
            yaw: 137.,
            pitch: -28.,
            roll: 19.,
            fov: 73.,
        };
        let compensation = DQuat::from_rotation_y(-0.42) * DQuat::from_rotation_x(0.31);
        let rotation = compensation * gyro_reframe::render::view_rotation(view);
        let tangent = (view.fov.to_radians() * 0.5).tan();
        for aspect in [16. / 9., 9. / 16.] {
            for point in [[0.25, 0.5], [0.75, 0.5], [0.5, 0.25], [0.25, 0.75]] {
                let local = DVec3::new(
                    (point[0] - 0.5) * 2. * tangent,
                    (0.5 - point[1]) * 2. * tangent / aspect,
                    1.,
                )
                .normalize();
                let actual = project_target(rotation * local, view, compensation, aspect).unwrap();
                assert!((actual[0] - point[0]).abs() < 1e-12);
                assert!((actual[1] - point[1]).abs() < 1e-12);
            }
        }
        assert!(project_target(rotation * DVec3::NEG_Z, view, compensation, 16. / 9.).is_err());
        assert!(project_target(DVec3::ZERO, view, compensation, 16. / 9.).is_err());
        assert!(project_target(DVec3::Z, view, DQuat::from_xyzw(0., 0., 0., 0.), 1.).is_err());
    }

    #[test]
    fn composition_same_time_revision_does_not_invent_fresh_source_frames() {
        let base = PositionSample {
            time: 1.,
            requested: [0.25, 0.5],
            projected: Some([0.25, 0.5]),
            reported: Some([0.25, 0.5]),
            error: Some(0.),
            goal_projected: [0.25, 0.5],
            goal_error: 0.,
            target: DVec3::Z,
            view: View::default(),
            goal_view: View::default(),
            smoothing: false,
            mode: Stabilization::Off,
            compensation: DQuat::IDENTITY,
            aspect: 16. / 9.,
        };
        let mut samples = Vec::new();
        retain_position_sample(&mut samples, base);
        retain_position_sample(
            &mut samples,
            PositionSample {
                view: View {
                    yaw: 33.,
                    ..base.view
                },
                ..base
            },
        );
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].view.yaw, 33.);
        retain_position_sample(&mut samples, PositionSample { time: 1.1, ..base });
        assert_eq!(samples.len(), 2);
    }

    #[test]
    fn smoothing_separates_goal_accuracy_from_actual_target_metadata() {
        let requested = [0.25, 0.5];
        let goal = [0.25, 0.5];
        // A lagging camera may leave the observed target outside the picture.
        let actual = Some([1.25, 0.5]);
        let reported = Some([1.25, 0.5]);
        let (lag, goal_error) =
            validate_position_projection(actual, reported, goal, requested, true).unwrap();
        assert_eq!(lag, Some(1.));
        assert_eq!(goal_error, 0.);
        assert!(
            validate_position_projection(Some(goal), Some(requested), goal, requested, false)
                .is_ok()
        );
        assert!(validate_position_projection(actual, reported, goal, requested, false).is_err());
        assert!(
            validate_position_projection(actual, Some([1.24, 0.5]), goal, requested, true).is_err()
        );
        assert!(
            validate_position_projection(actual, reported, [0.3, 0.5], requested, true).is_err()
        );
        assert!(validate_position_projection(None, None, goal, requested, true).is_ok());
        assert!(validate_position_projection(None, None, goal, requested, false).is_err());
        assert!(validate_position_projection(None, reported, goal, requested, true).is_err());
        assert!(
            validate_position_projection(Some([f64::NAN, 0.5]), reported, goal, requested, true)
                .is_err()
        );
    }

    #[test]
    fn smoothing_visibility_distinguishes_offscreen_from_behind_camera() {
        let view = View::default();
        let outside = DVec3::new(10., 0., 1.).normalize();
        assert!(
            project_visible_target(outside, view, DQuat::IDENTITY, 1.)
                .unwrap()
                .unwrap()[0]
                > 1.
        );
        assert_eq!(
            project_visible_target(DVec3::NEG_Z, view, DQuat::IDENTITY, 1.).unwrap(),
            None
        );
        assert!(project_visible_target(DVec3::ZERO, view, DQuat::IDENTITY, 1.).is_err());
    }

    #[test]
    fn intentional_restart_exception_never_masks_fresh_missing_identity() {
        let following = ObjectUpdate {
            time: 1.,
            state: ObjectState::Following,
            fresh: true,
            matched_index: Some(0),
            target: None,
            tentative_index: None,
            tentative_target: None,
            last_confirmed_time: 1.,
            last_confirmed_target: gyro_reframe::object_tracking::SphericalTarget {
                yaw: 0.,
                pitch: 0.,
                half_width_deg: 10.,
                half_height_deg: 10.,
            },
            first_missing_time: None,
            lost_at: None,
            similarity: 0.9,
            evidence: None,
        };
        assert!(no_missing_identity(std::slice::from_ref(&following)));
        for state in [
            ObjectState::Pending,
            ObjectState::Searching,
            ObjectState::Expired,
        ] {
            let missing = ObjectUpdate {
                state,
                ..following.clone()
            };
            assert!(!no_missing_identity(&[following.clone(), missing]));
        }
        // A duplicated old state cannot provide either a recovery vote or a new
        // missing event. Fresh-state requirements are checked separately.
        assert!(no_missing_identity(&[ObjectUpdate {
            state: ObjectState::Pending,
            fresh: false,
            ..following
        }]));
    }
}
