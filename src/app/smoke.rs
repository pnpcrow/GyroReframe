//! Opt-in native integration probe, invoked only by the ui-smoke CLI command.
use super::Editor;
use eframe::egui;
use gyro_reframe::model::{Project, Stabilization, View};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(Default)]
struct LiveScenario {
    settings_changed: bool,
    manual_override: Option<View>,
    first_tracked_yaw: Option<f64>,
    last_tracked_yaw: Option<f64>,
    samples: Vec<(f64, View, Stabilization)>,
    replay_samples: Vec<(f64, View, Stabilization)>,
    replay_modes: [bool; 3],
    replay_has_rewound: bool,
    replay_state_matches: bool,
    disk_roundtrip: bool,
    uncertain_updates: usize,
    recovered_after_uncertainty: usize,
    terminal_losses: usize,
    awaiting_recovery: bool,
    confirmed_updates: usize,
    last_confirmed_time: Option<f64>,
    picture_revisions: usize,
}

#[derive(Default, Debug)]
enum LossStage {
    #[default]
    Tracking,
    Settling,
    ReselectButton,
    ReselectDown,
    ReselectEntered,
    CancelSent,
    Complete,
}

#[derive(Default)]
struct LossScenario {
    stage: LossStage,
    baseline: Option<Project>,
    terminal_observed: Option<Instant>,
    terminal_frame_time: Option<f64>,
    first_missing_time: Option<f64>,
    stop_time: Option<f64>,
    stable_project: Option<serde_json::Value>,
    stopped: bool,
    tail_unchanged: bool,
    stable_after_wait: bool,
    rejected_late_previews: usize,
    reselect_entered: bool,
    reselect_cancelled: bool,
    disk_roundtrip: bool,
    new_key_times: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SelectionStage {
    WaitingButton,
    ButtonDown,
    WaitingSelection,
    CanvasDown,
    Moving(u8),
    WaitingLive,
    Complete,
}

struct SelectionProbe {
    requested: [f64; 4],
    normal_drag: bool,
    selection_only: bool,
    stage: SelectionStage,
    armed: Option<Instant>,
    released: Option<Instant>,
    button: Option<egui::Rect>,
    button_ready: bool,
    button_last_frame: Option<u64>,
    button_stable: u8,
    button_clicked: bool,
    canvas: Option<egui::Rect>,
    drag_canvas: Option<egui::Rect>,
    start: Option<egui::Pos2>,
    end: Option<egui::Pos2>,
    pending: Option<(&'static str, Vec<egui::Event>)>,
    emitted: Vec<serde_json::Value>,
    entered_selection: bool,
    committed: Option<[f64; 4]>,
    live_started: bool,
    error: Option<String>,
}

fn selection_rectangle(value: &str) -> Result<[f64; 4], String> {
    let values = value
        .split(',')
        .map(|item| item.trim().parse::<f64>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            "GYROREFRAME_UI_SELECTION_RECT needs four finite comma-separated numbers".to_owned()
        })?;
    let rect: [f64; 4] = values
        .try_into()
        .map_err(|_| "GYROREFRAME_UI_SELECTION_RECT needs exactly four numbers".to_owned())?;
    if !rect
        .iter()
        .all(|value| value.is_finite() && (0. ..=1.).contains(value))
        || rect[0] >= rect[2]
        || rect[1] >= rect[3]
    {
        return Err(
            "GYROREFRAME_UI_SELECTION_RECT must be [left,top,right,bottom] inside0..1".into(),
        );
    }
    Ok(rect)
}

impl SelectionProbe {
    fn from_environment() -> Self {
        let requested = std::env::var("GYROREFRAME_UI_SELECTION_RECT")
            .map(|value| selection_rectangle(&value))
            .unwrap_or(Ok([0.38, 0.16, 0.62, 0.84]));
        let drag = std::env::var("GYROREFRAME_UI_SELECTION_DRAG").unwrap_or("fast".into());
        let error = requested.as_ref().err().cloned().or_else(|| {
            (!matches!(drag.as_str(), "fast" | "normal"))
                .then(|| "GYROREFRAME_UI_SELECTION_DRAG must be fast or normal".into())
        });
        Self {
            requested: requested.unwrap_or([0.38, 0.16, 0.62, 0.84]),
            normal_drag: drag == "normal",
            selection_only: std::env::var("GYROREFRAME_UI_SELECTION_ONLY")
                .is_ok_and(|value| value == "1"),
            stage: SelectionStage::WaitingButton,
            armed: None,
            released: None,
            button: None,
            button_ready: false,
            button_last_frame: None,
            button_stable: 0,
            button_clicked: false,
            canvas: None,
            drag_canvas: None,
            start: None,
            end: None,
            pending: None,
            emitted: Vec::new(),
            entered_selection: false,
            committed: None,
            live_started: false,
            error,
        }
    }

    fn queue(&mut self, label: &'static str, events: Vec<egui::Event>) {
        self.pending = Some((label, events));
    }
}

fn pointer_button(pos: egui::Pos2, pressed: bool) -> egui::Event {
    egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    }
}

fn drag_position(start: egui::Pos2, end: egui::Pos2, normal: bool, step: u8) -> Option<egui::Pos2> {
    let count = if normal { 4 } else { 1 };
    (1..=count)
        .contains(&step)
        .then(|| start + (end - start) * (step as f32 / count as f32))
}

pub(super) struct Session {
    report: PathBuf,
    began: Instant,
    playing_since: Option<Instant>,
    start: f64,
    max_lag: f64,
    replay_since: Option<Instant>,
    first_run_ended: bool,
    reopened: bool,
    manual_initial: Option<View>,
    manual_moved: bool,
    manual_verified: bool,
    last_picture: Option<f64>,
    first_run_pictures: usize,
    first_run_seconds: Option<f64>,
    rewind_preserved_keys: Option<bool>,
    live: Option<LiveScenario>,
    selection: Option<SelectionProbe>,
    loss: Option<LossScenario>,
    completion: Option<serde_json::Value>,
    screenshot_requested: Option<Instant>,
    screenshot_saved: bool,
}

impl Session {
    /// Revise an already presented source timestamp only from a later accepted
    /// rendered picture. This never invents a new UI observation or reads saved
    /// project values as the expected result.
    pub(super) fn observe_picture_rerender(&mut self, time: f64, view: View, mode: Stabilization) {
        if self.completion.is_some() || self.replay_since.is_some() {
            return;
        }
        let Some(live) = self.live.as_mut() else {
            return;
        };
        let revised = revise_existing_picture(&mut live.samples, time, view, mode);
        live.picture_revisions += usize::from(revised);
        if picture_trace_enabled() {
            eprintln!(
                "UI smoke accepted picture elapsed={:.6} time={time:.17} view={view:?} mode={mode:?} revised={revised}",
                self.began.elapsed().as_secs_f64()
            );
        }
    }

    pub(super) fn observe_tracking_update(
        &mut self,
        update: &gyro_reframe::tracking::LiveTrackingUpdate,
    ) {
        let Some(live) = self.live.as_mut() else {
            return;
        };
        if update.lost_at.is_some() {
            live.terminal_losses += 1;
            live.awaiting_recovery = false;
        } else if update.view.is_none() {
            live.uncertain_updates += 1;
            live.awaiting_recovery = true;
        } else if live.awaiting_recovery {
            live.recovered_after_uncertainty += 1;
            live.awaiting_recovery = false;
        }
        if update.view.is_some()
            && update.lost_at.is_none()
            && live
                .last_confirmed_time
                .is_none_or(|last| update.time > last + 1e-9)
        {
            live.confirmed_updates += 1;
            live.last_confirmed_time = Some(update.time);
        }
        if update.lost_at.is_some()
            && let Some(loss) = self.loss.as_mut()
            && loss.terminal_observed.is_none()
        {
            loss.terminal_observed = Some(Instant::now());
            loss.terminal_frame_time = Some(update.time);
            loss.first_missing_time = update.lost_at;
        }
    }

    /// Native worker results rejected by the app's generation/recording gate.
    /// A zero count means the native run did not exercise a late callback.
    pub(super) fn observe_rejected_preview(&mut self) {
        if let Some(loss) = &mut self.loss
            && loss.terminal_observed.is_some()
        {
            loss.rejected_late_previews += 1;
        }
    }
}
fn angle_error(a: f64, b: f64) -> f64 {
    ((a - b + 180.).rem_euclid(360.) - 180.).abs()
}
fn manual_end_matches(initial: View, end: View) -> bool {
    angle_error(end.yaw, initial.yaw + 25.) < 1e-8
        && (end.pitch - initial.pitch).abs() < 1e-8
        && (end.fov - (initial.fov - 10.).max(10.)).abs() < 1e-8
        && angle_error(end.roll, initial.roll + 5.) < 1e-8
}
fn view_matches(a: View, b: View, tolerance: f64) -> bool {
    angle_error(a.yaw, b.yaw) <= tolerance
        && (a.pitch - b.pitch).abs() <= tolerance
        && angle_error(a.roll, b.roll) < 1e-7
        && (a.fov - b.fov).abs() < 1e-7
}

fn retain_latest_sample(
    samples: &mut Vec<(f64, View, Stabilization)>,
    time: f64,
    view: View,
    mode: Stabilization,
) {
    // The same decoded source frame can be rendered again with changed controls.
    // The final visible version is the state that the recording must retain.
    if let Some(sample) = samples
        .iter_mut()
        .find(|sample| (sample.0 - time).abs() < 1e-9)
    {
        *sample = (time, view, mode);
    } else {
        samples.push((time, view, mode));
    }
}

fn picture_trace_enabled() -> bool {
    std::env::var("GYROREFRAME_UI_PICTURE_TRACE").is_ok_and(|value| value == "1")
}

fn revise_existing_picture(
    samples: &mut [(f64, View, Stabilization)],
    time: f64,
    view: View,
    mode: Stabilization,
) -> bool {
    if let Some(sample) = samples
        .iter_mut()
        .find(|sample| (sample.0 - time).abs() < 1e-9)
        && (sample.1 != view || sample.2 != mode)
    {
        *sample = (time, view, mode);
        true
    } else {
        false
    }
}

fn first_sample_mismatch(
    project: &Project,
    samples: &[(f64, View, Stabilization)],
) -> Option<String> {
    samples.iter().find_map(|(time, observed, observed_mode)| {
        let recorded = project.view_at(*time);
        let recorded_mode = project.stabilization_at(*time);
        (recorded_mode != *observed_mode || !view_matches(recorded, *observed, 1e-6))
            .then(|| format!("at {time:.9}s: observed {observed:?}, mode {observed_mode:?}; recorded {recorded:?}, mode {recorded_mode:?}"))
    })
}
fn roundtrip_matches(original: &Project, restored: &Project) -> bool {
    original.keyframes.len() == restored.keyframes.len()
        && serde_json::to_value(&original.calibration).is_ok_and(|value| {
            serde_json::to_value(&restored.calibration).is_ok_and(|loaded| loaded == value)
        })
        && original.stabilization_keyframes.len() == restored.stabilization_keyframes.len()
        && original.keyframes.iter().all(|key| {
            view_matches(restored.view_at(key.time), key.view, 1e-7)
                && restored.stabilization_at(key.time) == original.stabilization_at(key.time)
        })
        && original
            .stabilization_keyframes
            .iter()
            .all(|key| restored.stabilization_at(key.time) == key.mode)
        && original.export.width == restored.export.width
        && original.export.height == restored.export.height
}

fn same_camera_key(a: &gyro_reframe::model::Keyframe, b: &gyro_reframe::model::Keyframe) -> bool {
    a.time == b.time && view_matches(a.view, b.view, 1e-10)
}

/// Newly recorded/changed keys must end at the last confirmed frame. Existing
/// unplayed camera and mode edits must survive, so truncating everything is wrong.
fn unchanged_future(before: &Project, after: &Project, cutoff: f64) -> bool {
    after
        .keyframes
        .iter()
        .filter(|key| key.time > cutoff + 1e-9)
        .all(|key| before.keyframes.iter().any(|old| same_camera_key(key, old)))
        && before
            .keyframes
            .iter()
            .filter(|key| key.time > cutoff + 1e-9)
            .all(|key| after.keyframes.iter().any(|new| same_camera_key(key, new)))
        && after
            .stabilization_keyframes
            .iter()
            .filter(|key| key.time > cutoff + 1e-9)
            .all(|key| before.stabilization_keyframes.contains(key))
        && before
            .stabilization_keyframes
            .iter()
            .filter(|key| key.time > cutoff + 1e-9)
            .all(|key| after.stabilization_keyframes.contains(key))
}

impl Editor {
    pub fn enable_smoke(&mut self, report: PathBuf) {
        let loss =
            std::env::var("GYROREFRAME_UI_TRACKING_LOSS_SMOKE").is_ok_and(|value| value == "1");
        let live =
            loss || std::env::var("GYROREFRAME_UI_LIVE_SMOKE").is_ok_and(|value| value == "1");
        let selection = live
            .then(SelectionProbe::from_environment)
            .map(|mut probe| {
                if loss && probe.selection_only {
                    probe.error = Some("Tracking-loss smoke cannot also use SELECTION_ONLY".into());
                }
                probe
            });
        self.smoke = Some(Session {
            report,
            began: Instant::now(),
            playing_since: None,
            start: 0.,
            max_lag: 0.,
            replay_since: None,
            first_run_ended: false,
            reopened: false,
            manual_initial: None,
            manual_moved: false,
            manual_verified: false,
            last_picture: None,
            first_run_pictures: 0,
            first_run_seconds: None,
            rewind_preserved_keys: None,
            live: live.then(LiveScenario::default),
            selection,
            loss: loss.then(LossScenario::default),
            completion: None,
            screenshot_requested: None,
            screenshot_saved: false,
        });
        self.volume = 0.;
    }
    /// These events enter egui through the same RawInput path as native pointer input.
    /// No tracking request, selection, recording flag or play state is fabricated here.
    pub(super) fn smoke_input(&mut self, raw: &mut egui::RawInput) {
        let Some(probe) = self
            .smoke
            .as_mut()
            .and_then(|smoke| smoke.selection.as_mut())
        else {
            return;
        };
        if probe.armed.is_none() || probe.stage == SelectionStage::Complete {
            return;
        }
        // ui-smoke deliberately uses a hidden native viewport. Make its synthetic
        // input focused, including frames between pointer events, while retaining
        // screenshot/other nonpointer backend events.
        raw.focused = true;
        if let Some(viewport) = raw.viewports.get_mut(&raw.viewport_id) {
            viewport.focused = Some(true);
        }
        raw.events.retain(|event| {
            !matches!(
                event,
                egui::Event::PointerMoved(_)
                    | egui::Event::PointerButton { .. }
                    | egui::Event::PointerGone
                    | egui::Event::MouseMoved(_)
                    | egui::Event::WindowFocused(_)
            )
        });
        if let Some((label, events)) = probe.pending.take() {
            let positions: Vec<_> = events
                .iter()
                .filter_map(|event| match event {
                    egui::Event::PointerMoved(pos) | egui::Event::PointerButton { pos, .. } => {
                        Some([pos.x, pos.y])
                    }
                    _ => None,
                })
                .collect();
            probe
                .emitted
                .push(serde_json::json!({"action":label,"positions":positions}));
            raw.events.extend(events);
        }
    }

    pub(super) fn smoke_canvas_rect(&mut self, rect: egui::Rect) {
        if let Some(probe) = self
            .smoke
            .as_mut()
            .and_then(|smoke| smoke.selection.as_mut())
        {
            probe.canvas = rect.is_positive().then_some(rect);
        }
    }

    pub(super) fn smoke_tracking_button(&mut self, response: &egui::Response) {
        let Some(probe) = self
            .smoke
            .as_mut()
            .and_then(|smoke| smoke.selection.as_mut())
        else {
            return;
        };
        probe.button_clicked |= response.clicked();
        if probe.stage != SelectionStage::WaitingButton {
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
        if probe.button_last_frame != Some(frame) {
            probe.button_stable = if stable {
                probe.button_stable.saturating_add(1)
            } else {
                0
            };
            probe.button_last_frame = Some(frame);
        }
        probe.button = Some(response.rect);
        probe.button_ready = response.enabled() && visible && probe.button_stable >= 2;
        if probe.armed.is_some() && response.enabled() && !visible {
            response.scroll_to_me_animation(
                Some(egui::Align::Center),
                egui::style::ScrollAnimation::none(),
            );
            response.ctx.request_repaint();
        }
    }

    /// Called only by the real canvas selection success branch, before it resets state.
    pub(super) fn smoke_selection_rect(&mut self, normalized: [f64; 4]) {
        if let Some(probe) = self
            .smoke
            .as_mut()
            .and_then(|smoke| smoke.selection.as_mut())
        {
            probe.committed = Some(normalized);
        }
    }

    fn smoke_start_live(&mut self, smoke: &mut Session) -> Result<(), String> {
        if let Some(loss) = smoke.loss.as_mut()
            && loss.baseline.is_none()
        {
            loss.baseline = Some(self.project.clone());
        }
        let probe = smoke.selection.as_mut().unwrap();
        if let Some(error) = &probe.error {
            return Err(error.clone());
        }
        let armed = *probe.armed.get_or_insert_with(Instant::now);
        if armed.elapsed() > Duration::from_secs(10) {
            return Err(format!(
                "Native pointer selection timed out in {:?}; selecting={}, press={:?}, committed={:?}, status={}",
                probe.stage,
                self.selecting_target,
                self.selection_start,
                probe.committed,
                self.status
            ));
        }
        if probe.pending.is_some() {
            return Ok(());
        }
        match probe.stage {
            SelectionStage::WaitingButton if probe.button_ready => {
                let pos = probe.button.unwrap().center();
                probe.queue(
                    "tracking_button_press",
                    vec![egui::Event::PointerMoved(pos), pointer_button(pos, true)],
                );
                probe.stage = SelectionStage::ButtonDown;
            }
            SelectionStage::ButtonDown => {
                let pos = probe.button.unwrap().center();
                probe.queue("tracking_button_release", vec![pointer_button(pos, false)]);
                probe.stage = SelectionStage::WaitingSelection;
            }
            SelectionStage::WaitingSelection if self.selecting_target => {
                probe.entered_selection = true;
                let rect = probe
                    .canvas
                    .ok_or("Tracking selection has no displayed canvas rectangle")?;
                let [left, top, right, bottom] = probe.requested;
                let point = |x: f64, y: f64| {
                    rect.min + egui::vec2(rect.width() * x as f32, rect.height() * y as f32)
                };
                let (start, end) = (point(left, top), point(right, bottom));
                if end.x - start.x < 6. || end.y - start.y < 6. {
                    return Err("Smoke selection must span at least6 UI points per axis".into());
                }
                probe.drag_canvas = Some(rect);
                probe.start = Some(start);
                probe.end = Some(end);
                probe.queue(
                    "canvas_press",
                    vec![
                        egui::Event::PointerMoved(start),
                        pointer_button(start, true),
                    ],
                );
                probe.stage = SelectionStage::CanvasDown;
            }
            SelectionStage::CanvasDown | SelectionStage::Moving(_) => {
                let step = if let SelectionStage::Moving(step) = probe.stage {
                    step + 1
                } else {
                    1
                };
                if let Some(point) = drag_position(
                    probe.start.unwrap(),
                    probe.end.unwrap(),
                    probe.normal_drag,
                    step,
                ) {
                    probe.queue("canvas_move", vec![egui::Event::PointerMoved(point)]);
                    probe.stage = SelectionStage::Moving(step);
                } else {
                    probe.queue(
                        "canvas_release",
                        vec![pointer_button(probe.end.unwrap(), false)],
                    );
                    probe.released = Some(Instant::now());
                    probe.stage = SelectionStage::WaitingLive;
                }
            }
            SelectionStage::WaitingLive => {
                if let Some(request) = self.live_tracking.as_ref() {
                    if !probe.button_clicked
                        || !probe.entered_selection
                        || !self.record_manual
                        || !self.playing
                    {
                        return Err("Actual pointer selection did not start live playback/recording through the button".into());
                    }
                    let actual = probe.committed.ok_or(
                        "Successful selection did not report its actual normalized rectangle",
                    )?;
                    if actual
                        .iter()
                        .zip(probe.requested)
                        .any(|(actual, expected)| (*actual - expected).abs() > 1e-5)
                    {
                        return Err(format!(
                            "Pointer selection changed press origin: requested {:?}, committed {actual:?}",
                            probe.requested
                        ));
                    }
                    probe.live_started = true;
                    probe.stage = SelectionStage::Complete;
                    smoke.start = request.anchor_time;
                    smoke.manual_initial = Some(self.view);
                    smoke.playing_since = Some(Instant::now());
                } else if probe
                    .released
                    .is_some_and(|at| at.elapsed() > Duration::from_secs(2))
                {
                    return Err(format!(
                        "Actual pointer drag did not create a live request; selecting={}, press={:?}, committed={:?}, status={}",
                        self.selecting_target, self.selection_start, probe.committed, self.status
                    ));
                }
            }
            _ => (),
        }
        Ok(())
    }
    fn smoke_live_tick(&mut self, smoke: &mut Session) -> Result<(), String> {
        if picture_trace_enabled() {
            eprintln!(
                "UI smoke UI-end picture elapsed={:.6} time={:.17} view={:?} mode={:?} playhead={:.17}",
                smoke.began.elapsed().as_secs_f64(),
                self.preview_time,
                self.preview_view,
                self.displayed_stabilization,
                self.playhead
            );
        }
        let duration = self.project.trim_end - smoke.start;
        let live = smoke.live.as_mut().unwrap();
        if self.preview_time >= smoke.start {
            if smoke.replay_since.is_some() {
                if self.preview_time <= smoke.start + duration * 0.1 {
                    live.replay_has_rewound = true;
                }
                // The last first-run picture can still be displayed while a
                // replay seek is decoding. It must not satisfy replay coverage.
                if !live.replay_has_rewound {
                    return Ok(());
                }
                retain_latest_sample(
                    &mut live.replay_samples,
                    self.preview_time,
                    self.preview_view,
                    self.displayed_stabilization,
                );
                live.replay_state_matches =
                    first_sample_mismatch(&self.project, &live.replay_samples).is_none();
                live.replay_modes = [false; 3];
                for (_, _, mode) in &live.replay_samples {
                    live.replay_modes[match mode {
                        Stabilization::Off => 0,
                        Stabilization::Horizon => 1,
                        Stabilization::Lock => 2,
                    }] = true;
                }
            } else if self.record_manual {
                retain_latest_sample(
                    &mut live.samples,
                    self.preview_time,
                    self.preview_view,
                    self.displayed_stabilization,
                );
                if live.manual_override.is_none() && self.live_tracking.is_some() {
                    live.first_tracked_yaw.get_or_insert(self.preview_view.yaw);
                    live.last_tracked_yaw = Some(self.preview_view.yaw);
                }
            }
        }
        if smoke.replay_since.is_some() {
            return Ok(());
        }
        if live.manual_override.is_none()
            && self.preview_time > smoke.start + duration * 0.2
            && self.playing
            && self.live_tracking.is_none()
        {
            return Err("Native live tracker lost the generated textured target".into());
        }
        if !live.settings_changed && self.preview_time >= smoke.start + duration * 0.35 {
            let initial = smoke.manual_initial.unwrap();
            self.view.fov = (initial.fov - 10.).max(10.);
            self.view.roll = initial.roll + 15.;
            self.preview_stabilization = Stabilization::Horizon;
            self.preview_signature.clear();
            self.capture_manual();
            live.settings_changed = true;
        }
        if live.manual_override.is_none() && self.preview_time >= smoke.start + duration * 0.65 {
            self.stop_live_tracking();
            self.view.yaw = (self.preview_view.yaw + 20. + 180.).rem_euclid(360.) - 180.;
            self.view.pitch = (self.preview_view.pitch + 3.).clamp(-80., 80.);
            self.preview_stabilization = Stabilization::Lock;
            self.preview_signature.clear();
            self.capture_manual();
            live.manual_override = Some(self.view);
            smoke.manual_moved = true;
        }
        Ok(())
    }
    fn smoke_selection_only_tick(&mut self, smoke: &mut Session) -> Result<bool, String> {
        let live = smoke.live.as_mut().unwrap();
        if self.preview_time >= smoke.start && self.record_manual {
            retain_latest_sample(
                &mut live.samples,
                self.preview_time,
                self.preview_view,
                self.displayed_stabilization,
            );
        }
        if live.terminal_losses != 0 {
            return Err(
                "Selected actual-video region was lost before three confirmed source frames".into(),
            );
        }
        if live.confirmed_updates >= 3 && live.samples.len() >= 3 {
            self.playing = false;
            self.stop_manual_recording();
            if let Some(mismatch) = first_sample_mismatch(&self.project, &live.samples) {
                return Err(format!(
                    "Actual selection recording differs from presented frame {mismatch}"
                ));
            }
            let saved = smoke.report.with_extension("gyro");
            self.project
                .save(&saved)
                .map_err(|error| format!("Save actual-selection camera path: {error:#}"))?;
            let restored = Project::load(&saved)
                .map_err(|error| format!("Reload actual-selection camera path: {error:#}"))?;
            if !roundtrip_matches(&self.project, &restored) {
                return Err("Actual-selection camera path changed after save/reload".into());
            }
            self.project = restored;
            live.disk_roundtrip = true;
            return Ok(true);
        }
        if smoke
            .playing_since
            .is_some_and(|at| at.elapsed() > Duration::from_secs(8))
        {
            return Err(format!(
                "Actual selection did not present three confirmed source frames (confirmed={}, pictures={})",
                live.confirmed_updates,
                live.samples.len()
            ));
        }
        Ok(false)
    }
    fn smoke_loss_tick(&mut self, smoke: &mut Session) -> Result<bool, String> {
        let live = smoke.live.as_mut().unwrap();
        let loss = smoke.loss.as_mut().unwrap();
        let before = loss
            .baseline
            .as_ref()
            .ok_or("Loss probe has no original project")?;
        let stopped = !self.playing
            && !self.record_manual
            && self.manual_recorder.is_none()
            && self.live_tracking.is_none();
        match loss.stage {
            LossStage::Tracking => {
                if self.record_manual && self.preview_time >= smoke.start {
                    retain_latest_sample(
                        &mut live.samples,
                        self.preview_time,
                        self.preview_view,
                        self.displayed_stabilization,
                    );
                }
                if loss.terminal_observed.is_none() {
                    if !self.playing || self.live_tracking.is_none() {
                        return Err("Tracking ended without a terminal-loss callback".into());
                    }
                    if smoke
                        .playing_since
                        .is_some_and(|at| at.elapsed() > Duration::from_secs(12))
                    {
                        return Err("Permanent disappearance did not produce terminal loss".into());
                    }
                    return Ok(false);
                }
                let confirmed = live
                    .last_confirmed_time
                    .ok_or("Target was never confirmed before loss")?;
                let fps = before
                    .source
                    .as_ref()
                    .ok_or("Loss fixture has no source")?
                    .fps;
                let expected_missing = (1.2 * fps).ceil() / fps;
                if live.confirmed_updates < 8
                    || confirmed >= expected_missing - 1e-9
                    || expected_missing - confirmed > 2.5 / fps
                {
                    return Err(format!(
                        "Permanent-loss fixture was not followed to its visible boundary: confirmed={confirmed:.9}, expectedfirstmissing={expected_missing:.9}, updates={}",
                        live.confirmed_updates
                    ));
                }
                if !stopped
                    || (self.playhead - confirmed).abs() > 1e-8
                    || (self.preview_time - confirmed).abs() > 1e-8
                {
                    return Err(format!(
                        "Terminal loss did not stop/rewind to last confirmation {confirmed:.9}: playing={},recording={},recorder={},live={},playhead={:.9},picture={:.9}",
                        self.playing,
                        self.record_manual,
                        self.manual_recorder.is_some(),
                        self.live_tracking.is_some(),
                        self.playhead,
                        self.preview_time
                    ));
                }
                if self.project.trim_start != before.trim_start
                    || self.project.trim_end != before.trim_end
                    || self
                        .project
                        .source
                        .as_ref()
                        .map(|source| (source.duration, source.fps))
                        != before
                            .source
                            .as_ref()
                            .map(|source| (source.duration, source.fps))
                {
                    return Err(
                        "Automatic tracking-loss stop changed the user's export trim/source timing"
                            .into(),
                    );
                }
                loss.tail_unchanged = unchanged_future(before, &self.project, confirmed);
                if !loss.tail_unchanged {
                    return Err("Loss rollback retained a new hold tail or altered existing future camera/mode keys".into());
                }
                for (time, view, mode) in live
                    .samples
                    .iter()
                    .filter(|sample| sample.0 <= confirmed + 1e-9)
                {
                    if !view_matches(self.project.view_at(*time), *view, 1e-6)
                        || self.project.stabilization_at(*time) != *mode
                    {
                        return Err(format!(
                            "Loss rollback altered a confirmed recorded frame at {time:.9}"
                        ));
                    }
                }
                loss.new_key_times = self
                    .project
                    .keyframes
                    .iter()
                    .filter(|key| !before.keyframes.iter().any(|old| same_camera_key(key, old)))
                    .map(|key| key.time)
                    .collect();
                loss.stop_time = Some(confirmed);
                loss.stopped = true;
                loss.stable_project =
                    Some(serde_json::to_value(&self.project).map_err(|error| error.to_string())?);
                loss.stage = LossStage::Settling;
            }
            LossStage::Settling => {
                let confirmed = loss.stop_time.unwrap();
                if !stopped
                    || (self.playhead - confirmed).abs() > 1e-8
                    || serde_json::to_value(&self.project).map_err(|error| error.to_string())?
                        != *loss.stable_project.as_ref().unwrap()
                {
                    return Err("A late preview result resumed playback/recording or changed the stopped project".into());
                }
                if loss.terminal_observed.unwrap().elapsed() >= Duration::from_millis(750) {
                    loss.stable_after_wait = true;
                    let probe = smoke.selection.as_mut().unwrap();
                    probe.stage = SelectionStage::WaitingButton;
                    probe.button_ready = false;
                    probe.button_stable = 0;
                    loss.stage = LossStage::ReselectButton;
                }
            }
            LossStage::ReselectButton => {
                let probe = smoke.selection.as_mut().unwrap();
                if probe.button_ready && probe.pending.is_none() {
                    let point = probe.button.unwrap().center();
                    probe.queue(
                        "reselect_button_press",
                        vec![
                            egui::Event::PointerMoved(point),
                            pointer_button(point, true),
                        ],
                    );
                    probe.stage = SelectionStage::ButtonDown;
                    loss.stage = LossStage::ReselectDown;
                }
            }
            LossStage::ReselectDown => {
                let probe = smoke.selection.as_mut().unwrap();
                if probe.pending.is_none() {
                    probe.queue(
                        "reselect_button_release",
                        vec![pointer_button(probe.button.unwrap().center(), false)],
                    );
                    probe.stage = SelectionStage::WaitingSelection;
                    loss.stage = LossStage::ReselectEntered;
                }
            }
            LossStage::ReselectEntered => {
                let probe = smoke.selection.as_mut().unwrap();
                if probe.pending.is_none() && self.selecting_target {
                    if !stopped {
                        return Err("Reselecting after loss resumed playback/recording before a new target was committed".into());
                    }
                    loss.reselect_entered = true;
                    probe.queue(
                        "reselect_cancel_escape",
                        [true, false]
                            .into_iter()
                            .map(|pressed| egui::Event::Key {
                                key: egui::Key::Escape,
                                physical_key: Some(egui::Key::Escape),
                                pressed,
                                repeat: false,
                                modifiers: egui::Modifiers::NONE,
                            })
                            .collect(),
                    );
                    loss.stage = LossStage::CancelSent;
                }
            }
            LossStage::CancelSent => {
                let probe = smoke.selection.as_mut().unwrap();
                if probe.pending.is_none() && !self.selecting_target {
                    if !stopped
                        || (self.playhead - loss.stop_time.unwrap()).abs() > 1e-8
                        || serde_json::to_value(&self.project).map_err(|error| error.to_string())?
                            != *loss.stable_project.as_ref().unwrap()
                    {
                        return Err(
                            "Reselect/cancel changed the stopped camera path or resumed recording"
                                .into(),
                        );
                    }
                    loss.reselect_cancelled = true;
                    let saved = smoke.report.with_extension("gyro");
                    self.project
                        .save(&saved)
                        .map_err(|error| format!("Save stopped loss recording: {error:#}"))?;
                    let restored = Project::load(&saved)
                        .map_err(|error| format!("Reload stopped loss recording: {error:#}"))?;
                    if !roundtrip_matches(&self.project, &restored) {
                        return Err("Stopped loss recording changed after save/reload".into());
                    }
                    loss.disk_roundtrip = true;
                    live.disk_roundtrip = true;
                    probe.stage = SelectionStage::Complete;
                    loss.stage = LossStage::Complete;
                    return Ok(true);
                }
            }
            LossStage::Complete => return Ok(true),
        }
        if loss
            .terminal_observed
            .is_some_and(|at| at.elapsed() > Duration::from_secs(8))
        {
            return Err(format!(
                "Loss-stop/reselection verification timed out in {:?}",
                loss.stage
            ));
        }
        Ok(false)
    }
    fn smoke_verify_live(&mut self, smoke: &mut Session) -> Result<(), String> {
        let live = smoke.live.as_mut().unwrap();
        let motion = match (live.first_tracked_yaw, live.last_tracked_yaw) {
            (Some(first), Some(last)) => (last - first + 180.).rem_euclid(360.) - 180.,
            _ => return Err("No native live-tracking observations were presented".into()),
        };
        if motion < 8. || !live.settings_changed || live.samples.len() < 8 {
            return Err(format!(
                "Native live recording lacks motion/settings evidence ({motion:.2} degrees, {} samples)",
                live.samples.len()
            ));
        }
        let expected = live.manual_override.ok_or("Manual override did not run")?;
        if !view_matches(self.project.view_at(self.project.trim_end), expected, 1e-7) {
            return Err("Recorded manual override lost final yaw/pitch/roll/FOV".into());
        }
        if !self
            .project
            .stabilization_keyframes
            .iter()
            .any(|key| key.mode == Stabilization::Horizon)
            || !self
                .project
                .stabilization_keyframes
                .iter()
                .any(|key| key.mode == Stabilization::Lock)
        {
            return Err("Worker-frame recording did not retain Horizon and Lock events".into());
        }
        if let Some(mismatch) = first_sample_mismatch(&self.project, &live.samples) {
            return Err(format!(
                "Recorded state differs from presented frame {mismatch}"
            ));
        }
        let saved = smoke.report.with_extension("gyro");
        self.project
            .save(&saved)
            .map_err(|error| format!("Save live recording: {error:#}"))?;
        let restored =
            Project::load(&saved).map_err(|error| format!("Reload live recording: {error:#}"))?;
        if !roundtrip_matches(&self.project, &restored) {
            return Err("Live camera/mode path changed after disk roundtrip".into());
        }
        self.project = restored;
        live.disk_roundtrip = true;
        smoke.manual_verified = true;
        Ok(())
    }
    fn smoke_finish(&mut self, smoke: &mut Session, failure: Option<String>, ctx: &egui::Context) {
        self.playing = false;
        self.sync_audio();
        let mut failure = failure;
        let mut roundtrip = false;
        if failure.is_none() {
            match self
                .project
                .save(&smoke.report.with_extension("gyro"))
                .and_then(|()| Project::load(&smoke.report.with_extension("gyro")))
            {
                Ok(restored) => roundtrip = roundtrip_matches(&self.project, &restored),
                Err(error) => failure = Some(format!("Project roundtrip: {error:#}")),
            }
        }
        let live = smoke.live.as_ref();
        smoke.completion = Some(serde_json::json!({
            "ok":failure.is_none()&&roundtrip,"native_ui_initialized":true,"source_reopened":smoke.reopened,
            "manual_recording_holds_and_camera_settings":smoke.manual_verified,
            "rewind_recording_preserves_unplayed_keys":smoke.rewind_preserved_keys,
            "live_recording_scenario":live.is_some(),"live_worker_samples":live.map(|probe|probe.samples.len()),
            "selection_only_probe":smoke.selection.as_ref().is_some_and(|probe|probe.selection_only),
            "selection_input":smoke.selection.as_ref().map(|probe|serde_json::json!({
                "path":"native egui RawInput pointer events; no LiveTrackingRequest injection",
                "drag":if probe.normal_drag {"normal"} else {"fast"},
                "requested_normalized":probe.requested,"actual_normalized":probe.committed,
                "button_clicked":probe.button_clicked,"entered_selection":probe.entered_selection,
                "live_recording_and_playback_started":probe.live_started,"stage":format!("{:?}",probe.stage),
                "input_actions":probe.emitted,
            })),
            "live_confirmed_source_frames":live.map(|probe|probe.confirmed_updates),
            "same_source_picture_revisions":live.map(|probe|probe.picture_revisions),
            "tracking_loss_scenario":smoke.loss.as_ref().map(|loss|serde_json::json!({
                "stage":format!("{:?}",loss.stage),"terminal_frame_time":loss.terminal_frame_time,
                "first_missing_time":loss.first_missing_time,"last_confirmed_stop_time":loss.stop_time,
                "stopped_play_record_recorder_and_tracker":loss.stopped,
                "prior_future_keys_preserved_and_no_new_tail":loss.tail_unchanged,
                "new_keyframe_times":loss.new_key_times,"stable_after750ms_ui_pump":loss.stable_after_wait,
                "late_native_preview_results_rejected":loss.rejected_late_previews,
                "late_callback_exercised":loss.rejected_late_previews>0,
                "reselection_entered_via_actual_button":loss.reselect_entered,
                "reselection_cancelled_without_resuming":loss.reselect_cancelled,
                "stopped_path_saved_and_reloaded":loss.disk_roundtrip,
                "trim_unchanged":loss.baseline.as_ref().is_some_and(|before|before.trim_start==self.project.trim_start&&before.trim_end==self.project.trim_end),
            })),
            "live_tracking_motion_degrees":live.and_then(|probe|Some((probe.last_tracked_yaw?-probe.first_tracked_yaw?+180.).rem_euclid(360.)-180.)),
            "live_manual_override":live.is_some_and(|probe|probe.manual_override.is_some()),
            "live_disk_roundtrip_before_replay":live.map(|probe|probe.disk_roundtrip),
            "live_uncertain_updates":live.map(|probe|probe.uncertain_updates),
            "live_recoveries":live.map(|probe|probe.recovered_after_uncertainty),
            "live_terminal_losses":live.map(|probe|probe.terminal_losses),
            "replay_saved_camera_and_mode":live.map(|probe|probe.replay_state_matches),
            "replay_modes_off_horizon_lock":live.map(|probe|probe.replay_modes),
            "preview_fps_setting":self.preview_fps,"first_run_pictures_presented":smoke.first_run_pictures,
            "first_run_wall_seconds":smoke.first_run_seconds,"backend":self.backend,"preview_time":self.preview_time,
            "playback_start":smoke.start,"playback_end":self.playhead,"trim_reached_end":smoke.first_run_ended,
            "replayed":smoke.replay_since.is_some(),"maximum_observed_picture_lag":smoke.max_lag,
            "preview_ms":self.preview_ms,"preview_size":self.texture.as_ref().map(|texture|texture.size()),
            "audio_device_open":self.audio.is_some(),"audio_source_available":self.audio_available,
            "audio_error":self.audio_error,"project_roundtrip":roundtrip,"error":failure,
            "screenshot":smoke.report.with_extension("png"),"screenshot_saved":false,
            "elapsed_seconds":smoke.began.elapsed().as_secs_f64()
        }));
        smoke.screenshot_requested = Some(Instant::now());
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        ctx.request_repaint();
    }
    fn smoke_capture(&mut self, smoke: &mut Session, ctx: &egui::Context) -> bool {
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
            let pixels: Vec<u8> = image
                .pixels
                .iter()
                .flat_map(|pixel| pixel.to_array())
                .collect();
            if let Some(result) = smoke.completion.as_mut() {
                match image::save_buffer(
                    smoke.report.with_extension("png"),
                    &pixels,
                    image.size[0] as u32,
                    image.size[1] as u32,
                    image::ColorType::Rgba8,
                ) {
                    Ok(()) => {
                        smoke.screenshot_saved = true;
                        result["screenshot_saved"] = true.into();
                    }
                    Err(error) => {
                        result["ok"] = false.into();
                        result["error"] = format!("Save native screenshot: {error}").into();
                    }
                }
            }
        }
        let timeout = smoke
            .screenshot_requested
            .is_some_and(|started| started.elapsed() > Duration::from_secs(5));
        if !smoke.screenshot_saved && !timeout {
            ctx.request_repaint();
            return false;
        }
        if let Some(result) = smoke.completion.as_mut() {
            if !smoke.screenshot_saved {
                result["ok"] = false.into();
                result["error"] = "Native screenshot event did not arrive within 5 seconds".into();
            }
            result["elapsed_seconds"] = smoke.began.elapsed().as_secs_f64().into();
            match serde_json::to_vec_pretty(result)
                .map_err(anyhow::Error::from)
                .and_then(|bytes| std::fs::write(&smoke.report, bytes).map_err(anyhow::Error::from))
            {
                Ok(()) => {}
                Err(error) => eprintln!("Write UI smoke report: {error:#}"),
            }
        }
        self.dirty = false;
        self.allow_close = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        true
    }
    pub(super) fn smoke_tick(&mut self, ctx: &egui::Context) {
        let Some(mut smoke) = self.smoke.take() else {
            return;
        };
        if smoke.completion.is_some() {
            if !self.smoke_capture(&mut smoke, ctx) {
                self.smoke = Some(smoke);
            }
            return;
        }
        let mut failure = self.error.clone();
        if smoke.began.elapsed() > Duration::from_secs(40) {
            failure = Some("Native UI preview/playback timed out".into());
        }
        if failure.is_none()
            && self.texture.is_some()
            && self.busy.is_none()
            && smoke.playing_since.is_some()
            && smoke.loss.is_some()
        {
            match self.smoke_loss_tick(&mut smoke) {
                Ok(true) => self.smoke_finish(&mut smoke, None, ctx),
                Ok(false) => ctx.request_repaint(),
                Err(error) => self.smoke_finish(&mut smoke, Some(error), ctx),
            }
            self.smoke = Some(smoke);
            return;
        }
        // Actual-camera selection proof has a deliberately narrower contract than
        // the synthetic motion/three-mode/replay scenario; its report labels this.
        if failure.is_none()
            && self.texture.is_some()
            && self.busy.is_none()
            && smoke.playing_since.is_some()
            && smoke
                .selection
                .as_ref()
                .is_some_and(|probe| probe.selection_only)
        {
            match self.smoke_selection_only_tick(&mut smoke) {
                Ok(true) => self.smoke_finish(&mut smoke, None, ctx),
                Ok(false) => ctx.request_repaint(),
                Err(error) => self.smoke_finish(&mut smoke, Some(error), ctx),
            }
            self.smoke = Some(smoke);
            return;
        }
        let mut ready = false;
        if failure.is_none() && self.texture.is_some() && self.busy.is_none() {
            if let Some(started) = smoke.playing_since {
                let fresh = smoke.last_picture != Some(self.preview_time);
                if fresh {
                    if smoke.replay_since.is_none() {
                        smoke.first_run_pictures += 1;
                    }
                    smoke.last_picture = Some(self.preview_time);
                }
                smoke.max_lag = smoke
                    .max_lag
                    .max((self.playhead - self.preview_time).max(0.));
                let duration = self.project.trim_end - smoke.start;
                if smoke.live.is_some() {
                    if let Err(error) = self.smoke_live_tick(&mut smoke) {
                        failure = Some(error);
                    }
                } else if smoke.replay_since.is_none()
                    && !smoke.manual_moved
                    && self.playhead >= smoke.start + duration * 0.5
                {
                    let initial = smoke.manual_initial.unwrap();
                    self.view = View {
                        yaw: initial.yaw + 25.,
                        fov: (initial.fov - 10.).max(10.),
                        roll: initial.roll + 5.,
                        ..initial
                    };
                    self.capture_manual();
                    smoke.manual_moved = true;
                }
                if failure.is_none()
                    && smoke.replay_since.is_none()
                    && !self.playing
                    && self.playhead >= self.project.trim_end - 0.002
                {
                    smoke.first_run_ended = true;
                    smoke.first_run_seconds = Some(started.elapsed().as_secs_f64());
                    if smoke.live.is_some() {
                        if let Err(error) = self.smoke_verify_live(&mut smoke) {
                            failure = Some(error);
                        }
                    } else {
                        let initial = smoke.manual_initial.unwrap();
                        let hold = self.project.view_at(smoke.start + duration * 0.25);
                        let end = self.project.view_at(self.project.trim_end);
                        smoke.manual_verified = smoke.manual_moved
                            && view_matches(hold, initial, 1e-8)
                            && manual_end_matches(initial, end);
                        if !smoke.manual_verified {
                            failure =
                                Some("Manual recording lost held angle or final FOV/roll".into());
                        }
                    }
                    if failure.is_none() {
                        smoke.replay_since = Some(Instant::now());
                        smoke.last_picture = None;
                        self.follow_keys = true;
                        self.toggle_playback();
                    }
                }
                if let Some(replay) = smoke.replay_since {
                    let picture_ready = self.playhead > smoke.start + 0.1
                        && self.preview_time > smoke.start + 0.2
                        && self.playhead - self.preview_time < 0.4;
                    let state_ready = smoke.live.as_ref().is_none_or(|probe| {
                        probe.replay_modes.iter().all(|seen| *seen) && probe.replay_state_matches
                    });
                    if replay.elapsed() > Duration::from_millis(750) && picture_ready && state_ready
                    {
                        ready = true;
                    } else if replay.elapsed() > Duration::from_secs(10) {
                        failure = Some(
                            smoke
                                .live
                                .as_ref()
                                .and_then(|probe| {
                                    first_sample_mismatch(&self.project, &probe.replay_samples)
                                })
                                .map(|mismatch| {
                                    format!("Replay picture differs from saved state {mismatch}")
                                })
                                .unwrap_or_else(|| {
                                    "Playback replay camera/modes did not advance".into()
                                }),
                        );
                    }
                } else if started.elapsed() > Duration::from_secs(20) {
                    failure = Some("Trim playback timed out".into());
                }
            } else if !smoke.reopened {
                if let Some(path) = self.project_path.clone() {
                    self.open_path(path);
                    smoke.reopened = true;
                } else {
                    failure =
                        Some("Smoke requires a saved project to verify source reopening".into());
                }
            } else if smoke.live.is_some() {
                if let Err(error) = self.smoke_start_live(&mut smoke) {
                    failure = Some(error);
                }
            } else {
                if self.project.trim_start > 0.1 {
                    let time = self.project.trim_start * 0.5;
                    let sentinel = View {
                        yaw: 47.,
                        ..self.view
                    };
                    self.project.set_keyframe(time, sentinel);
                    self.playhead = 0.;
                    self.record_manual = true;
                    self.capture_manual();
                    self.toggle_playback();
                    let preserved = self
                        .project
                        .keyframes
                        .iter()
                        .any(|key| key.time == time && key.view == sentinel);
                    smoke.rewind_preserved_keys = Some(preserved);
                    if !preserved {
                        failure =
                            Some("Automatic trim rewind erased an unplayed manual path".into());
                    }
                }
                smoke.start = self.playhead;
                smoke.playing_since = Some(Instant::now());
                smoke.manual_initial = Some(self.view);
                self.record_manual = true;
                self.capture_manual();
                if !self.playing {
                    self.toggle_playback();
                }
            }
        }
        if ready || failure.is_some() {
            self.smoke_finish(&mut smoke, failure, ctx);
        }
        if smoke
            .selection
            .as_ref()
            .is_some_and(|probe| probe.armed.is_some() && probe.stage != SelectionStage::Complete)
        {
            ctx.request_repaint();
        }
        self.smoke = Some(smoke);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_manual_recording_checks_wrap_yaw_and_roll_but_reject_wrong_view() {
        let initial = View {
            yaw: 178.,
            roll: 179.,
            pitch: -7.,
            fov: 90.,
        };
        let end = View {
            yaw: -157.,
            roll: -176.,
            fov: 80.,
            ..initial
        };
        assert!(manual_end_matches(initial, end));
        for wrong in [
            View { yaw: -158., ..end },
            View { roll: 176., ..end },
            View { pitch: 7., ..end },
            View { fov: 90., ..end },
        ] {
            assert!(!manual_end_matches(initial, wrong));
        }
    }

    #[test]
    fn loss_boundary_rejects_new_tail_and_preserves_preexisting_future_edits() {
        let mut before = Project::default();
        before.set_keyframe(
            2.75,
            View {
                yaw: -70.,
                ..View::default()
            },
        );
        before.set_stabilization_keyframe(2.75, Stabilization::Lock);
        let mut stopped = before.clone();
        stopped.set_keyframe(
            0.5,
            View {
                yaw: 5.,
                ..View::default()
            },
        );
        stopped.set_keyframe(
            1.,
            View {
                yaw: 10.,
                ..View::default()
            },
        );
        stopped.set_stabilization_keyframe(0.5, Stabilization::Horizon);
        assert!(unchanged_future(&before, &stopped, 1.));
        let mut hold_tail = stopped.clone();
        hold_tail.set_keyframe(
            1.1,
            View {
                yaw: 10.,
                ..View::default()
            },
        );
        assert!(!unchanged_future(&before, &hold_tail, 1.));
        let mut erased = stopped.clone();
        erased.keyframes.retain(|key| key.time <= 1.);
        assert!(!unchanged_future(&before, &erased, 1.));
        let mut replaced = stopped.clone();
        replaced.set_keyframe(2.75, View::default());
        assert!(!unchanged_future(&before, &replaced, 1.));
        let mut missing_mode = stopped;
        missing_mode
            .stabilization_keyframes
            .retain(|key| key.time <= 1.);
        assert!(!unchanged_future(&before, &missing_mode, 1.));
    }

    #[test]
    fn selection_override_requires_ordered_finite_normalized_coordinates() {
        assert_eq!(
            selection_rectangle("0.40, 0.58,0.55,0.80").unwrap(),
            [0.4, 0.58, 0.55, 0.8]
        );
        for invalid in [
            "0,0,1",
            "0,0,1,1,1",
            "NaN,0,1,1",
            "0,0,inf,1",
            "-0.1,0,1,1",
            "0.8,0,0.4,1",
            "0,0.5,1,0.5",
        ] {
            assert!(selection_rectangle(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn fast_drag_first_move_reaches_endpoint_and_normal_drag_has_intermediate_frames() {
        let start = egui::pos2(100., 200.);
        let end = egui::pos2(340., 440.);
        assert_eq!(drag_position(start, end, false, 1), Some(end));
        assert_eq!(drag_position(start, end, false, 2), None);
        let normal: Vec<_> = (1..=5)
            .filter_map(|step| drag_position(start, end, true, step))
            .collect();
        assert_eq!(normal.len(), 4);
        assert_eq!(normal[0], egui::pos2(160., 260.));
        assert_eq!(normal[3], end);
        assert!(
            matches!(pointer_button(start, true), egui::Event::PointerButton { pos, pressed:true, button:egui::PointerButton::Primary, .. } if pos == start)
        );
        assert!(
            matches!(pointer_button(end, false), egui::Event::PointerButton { pos, pressed:false, .. } if pos == end)
        );
    }

    #[test]
    fn latest_render_wins_while_interpolated_settings_remain_a_failure() {
        let time = 1.0833333333333333;
        let old = View::default();
        let edited = View {
            fov: 50.,
            roll: 15.,
            ..old
        };
        let mut samples = Vec::new();
        retain_latest_sample(&mut samples, time, old, Stabilization::Off);
        retain_latest_sample(&mut samples, time, edited, Stabilization::Horizon);
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].1, edited);
        let mut project = Project::default();
        project.set_keyframe(time, edited);
        project.set_stabilization_keyframe(time, Stabilization::Horizon);
        assert!(first_sample_mismatch(&project, &samples).is_none());
        project.keyframes.retain(|key| key.time != time);
        project.set_keyframe(2., edited);
        let failure = first_sample_mismatch(&project, &samples).unwrap();
        assert!(failure.contains("observed View") && failure.contains("recorded View"));
    }

    #[test]
    fn accepted_rerender_revises_only_existing_ui_time_and_counts_only_changes() {
        let time = 47. / 24.;
        let original = View {
            yaw: 19.5,
            roll: 15.,
            fov: 50.,
            ..View::default()
        };
        let edited = View {
            yaw: 39.5,
            pitch: 3.,
            ..original
        };
        let mut samples = vec![(time, original, Stabilization::Horizon)];
        let mut revisions = 0;
        revisions += usize::from(revise_existing_picture(
            &mut samples,
            time,
            edited,
            Stabilization::Lock,
        ));
        assert_eq!(samples, vec![(time, edited, Stabilization::Lock)]);
        revisions += usize::from(revise_existing_picture(
            &mut samples,
            time,
            edited,
            Stabilization::Lock,
        ));
        revisions += usize::from(revise_existing_picture(
            &mut samples,
            2.,
            original,
            Stabilization::Off,
        ));
        assert_eq!(revisions, 1);
        assert_eq!(samples.len(), 1);
        let mut project = Project::default();
        project.set_keyframe(time, edited);
        project.set_stabilization_keyframe(time, Stabilization::Lock);
        assert!(first_sample_mismatch(&project, &samples).is_none());
        project.set_keyframe(time, original);
        assert!(first_sample_mismatch(&project, &samples).is_some());
    }
}
