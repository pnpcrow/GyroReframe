mod composition;
mod composition_ui;
mod export_ui;
mod framing;
mod guard_ui;
mod icons;
mod inspector;
mod object_projection;
mod object_smoke;
mod object_worker;
mod objects;
mod selection;
mod smoke;
mod surround;
mod surround_geometry;
mod timeline;
mod workspace;
mod workspace_smoke;
use eframe::egui::{self, Color32, RichText, Vec2};
use gyro_reframe::{
    audio::AudioPreview,
    engine::Renderer,
    media,
    model::*,
    object_tracking::{Candidate, ObjectState, ObjectUpdate, RecoveryConfig, SphericalTarget},
    render::RgbFrame,
    telemetry::{self, Telemetry},
    tracking,
};
use icons::{Icon, IconButton};
use std::{
    cell::OnceCell,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

const MUTED: Color32 = Color32::from_rgb(162, 173, 188);
const ACCENT: Color32 = Color32::from_rgb(115, 224, 190);
struct PreviewRequest {
    project: Project,
    time: f64,
    view: View,
    telemetry: Arc<Telemetry>,
    width: u32,
    height: u32,
    playing: bool,
    follow_keys: bool,
    generation: u64,
    fps: f64,
    tracking: Option<LiveTrackingRequest>,
    recording: Option<u64>,
    object_click: Option<objects::ObjectClickRequest>,
    surround: bool,
    tracking_position: [f32; 2],
    tracking_response: framing::Response,
    composition_revision: u64,
    tracking_snapshot: Option<DisplayedFrame>,
}
#[derive(Clone)]
struct LiveTrackingRequest {
    id: u64,
    selection: tracking::LiveSelection,
    anchor: Arc<RgbFrame>,
    anchor_time: f64,
    object: Option<Candidate>,
    recovery: RecoveryConfig,
}
struct PreviewResult {
    frame: RgbFrame,
    time: f64,
    elapsed: f64,
    generation: u64,
    backend: String,
    view: View,
    stabilization: Stabilization,
    tracking: Option<(u64, tracking::LiveTrackingUpdate)>,
    recording: Option<u64>,
    compensation: glam::DQuat,
    source_frame: Arc<RgbFrame>,
    was_playing: bool,
    object_update: Option<ObjectUpdate>,
    object_target: Option<SphericalTarget>,
    selected_object: Option<(u64, Result<Candidate, String>)>,
    surround: Option<SurroundFrame>,
    render_project: Arc<Project>,
    orientation: glam::DQuat,
    framing: Option<framing::AppliedFraming>,
}

#[derive(Clone)]
struct SurroundFrame {
    picture: Arc<RgbFrame>,
    compensation: glam::DQuat,
}

#[derive(Clone)]
struct DisplayedFrame {
    picture: Arc<RgbFrame>,
    source: Arc<RgbFrame>,
    time: f64,
    view: View,
    stabilization: Stabilization,
    compensation: glam::DQuat,
    elapsed: f64,
    backend: String,
    surround: Option<SurroundFrame>,
    render_project: Arc<Project>,
    orientation: glam::DQuat,
    framing: Option<framing::AppliedFraming>,
    object_update: Option<ObjectUpdate>,
}

struct TrackingRecordingCheckpoint {
    keyframes: Vec<Keyframe>,
    stabilization_keyframes: Vec<StabilizationKeyframe>,
    tracking_id: u64,
}

type PreviewEnvelope = (u64, u64, Option<u64>, Result<PreviewResult, String>);

impl TrackingRecordingCheckpoint {
    fn capture(project: &Project, tracking_id: u64) -> Self {
        Self {
            keyframes: project.keyframes.clone(),
            stabilization_keyframes: project.stabilization_keyframes.clone(),
            tracking_id,
        }
    }
    fn restore(self, project: &mut Project, tracking_id: u64) -> bool {
        if self.tracking_id != tracking_id {
            return false;
        }
        project.keyframes = self.keyframes;
        project.stabilization_keyframes = self.stabilization_keyframes;
        true
    }
}
enum JobResult {
    NeedsSecond(PathBuf),
    Loaded(Box<Project>, Arc<Telemetry>, Option<PathBuf>, bool),
    Progress(f32),
    Exported(PathBuf),
    Tracked(tracking::TrackingResult),
    Error(String),
}

pub struct Editor {
    project: Project,
    project_path: Option<PathBuf>,
    telemetry: Arc<Telemetry>,
    view: View,
    playhead: f64,
    playing: bool,
    last_tick: Instant,
    dirty: bool,
    status: String,
    error: Option<String>,
    texture: Option<egui::TextureHandle>,
    preview_tx: mpsc::Sender<PreviewRequest>,
    preview_rx: mpsc::Receiver<PreviewEnvelope>,
    preview_signature: String,
    preview_time: f64,
    preview_ms: f64,
    preview_fps: f64,
    preview_shutdown: Arc<AtomicBool>,
    preview_abort: Arc<Mutex<Option<media::DecoderAbort>>>,
    preview_worker: Option<std::thread::JoinHandle<()>>,
    job_tx: mpsc::Sender<JobResult>,
    job_rx: mpsc::Receiver<JobResult>,
    busy: Option<String>,
    progress: f32,
    cancel: Arc<AtomicBool>,
    history: Vec<Project>,
    future: Vec<Project>,
    follow_keys: bool,
    record_manual: bool,
    manual_recorder: Option<gyro_reframe::editing::ManualRecorder>,
    recording_id: u64,
    recording_since: Option<f64>,
    preview_stabilization: Stabilization,
    preview_view: View,
    preview_source: Option<Arc<RgbFrame>>,
    displayed_stabilization: Stabilization,
    displayed_compensation: glam::DQuat,
    live_tracking: Option<LiveTrackingRequest>,
    next_tracking_id: u64,
    selecting_target: bool,
    selection_start: Option<egui::Pos2>,
    resume_after_selection: bool,
    tracking_feedback: Option<String>,
    displayed_frame: Option<DisplayedFrame>,
    last_confirmed_tracking: Option<DisplayedFrame>,
    tracking_checkpoint: Option<TrackingRecordingCheckpoint>,
    selecting_object: bool,
    pending_object_selection: Option<objects::ObjectClickRequest>,
    object_pause: Option<objects::ObjectRecordingPause>,
    object_search_seconds: f64,
    object_target: Option<SphericalTarget>,
    object_label: Option<String>,
    tracking_position: [f32; 2],
    tracking_response: framing::Response,
    composition_revision: u64,
    show_surround: bool,
    surround_texture: Option<egui::TextureHandle>,
    audio: Option<AudioPreview>,
    audio_available: bool,
    audio_running: bool,
    audio_buffering: bool,
    audio_exhausted: bool,
    volume: f32,
    tab: inspector::Tab,
    workspace: workspace::Workspace,
    workspace_smoke: Option<workspace_smoke::Session>,
    pending_open: Option<PathBuf>,
    pending_close: bool,
    allow_close: bool,
    close_after_cancel: bool,
    generation: u64,
    audio_error: Option<String>,
    backend: String,
    smoke: Option<smoke::Session>,
    object_smoke: Option<object_smoke::Session>,
    pending_calibration: Option<gyro_reframe::calibration::FitResult>,
}
impl Editor {
    pub fn new(cc: &eframe::CreationContext<'_>, initial: Option<PathBuf>) -> Self {
        workspace::install_style(&cc.egui_ctx);
        if let Ok(bytes) = std::fs::read("C:/Windows/Fonts/malgun.ttf") {
            let mut fonts = egui::FontDefinitions::default();
            fonts
                .font_data
                .insert("Korean".into(), egui::FontData::from_owned(bytes).into());
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "Korean".into());
            cc.egui_ctx.set_fonts(fonts);
        }
        let (preview_tx, requests) = mpsc::channel::<PreviewRequest>();
        let (results, preview_rx) = mpsc::channel();
        let ctx = cc.egui_ctx.clone();
        let preview_shutdown = Arc::new(AtomicBool::new(false));
        let shutdown = preview_shutdown.clone();
        let preview_abort = Arc::new(Mutex::new(None::<media::DecoderAbort>));
        let abort_handle = preview_abort.clone();
        let preview_worker = std::thread::spawn(move || {
            let mut renderer = Renderer::new();
            let mut cached: Option<(String, f64, Arc<RgbFrame>)> = None;
            let mut decoder: Option<(String, f64, media::FrameDecoder)> = None;
            let mut last_request = Instant::now();
            let mut decoder_generation = None;
            let mut live_tracker: Option<(u64, tracking::LiveTracker)> = None;
            let mut tracking_panorama: Option<(Arc<RgbFrame>, OnceCell<RgbFrame>)> = None;
            let mut object_worker = object_worker::ObjectWorker::default();
            let mut framer = framing::Framer::default();
            let mut tracking_progress: Option<(u64, f64)> = None;
            let mut held_controls = None;
            let mut surround_cache: Option<(Arc<RgbFrame>, String, SurroundFrame)> = None;
            while !shutdown.load(Ordering::Acquire) {
                let mut request = match requests.recv_timeout(Duration::from_millis(100)) {
                    Ok(request) => request,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if last_request.elapsed() > Duration::from_secs(2) {
                            decoder = None;
                            if let Ok(mut handle) = abort_handle.lock() {
                                *handle = None;
                            }
                        }
                        continue;
                    }
                };
                while let Ok(newer) = requests.try_recv() {
                    request = newer;
                }
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                if decoder_generation != Some(request.generation) {
                    decoder = None;
                    live_tracker = None;
                    tracking_panorama = None;
                    if let Ok(mut handle) = abort_handle.lock() {
                        *handle = None;
                    }
                    decoder_generation = Some(request.generation);
                }
                last_request = Instant::now();
                let started = Instant::now();
                let result = (|| -> anyhow::Result<PreviewResult> {
                    let source = request
                        .project
                        .source
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("영상 파일을 열어주세요"))?;
                    let identity = format!(
                        "{:?}|{:?}|{:?}|{}|{}",
                        source.path,
                        source.second_path,
                        source.layout,
                        source.rear_first,
                        request.fps
                    );
                    let needs_decode = (request.playing && decoder.is_none())
                        || cached.as_ref().is_none_or(|(id, time, _)| {
                            id != &identity || (time - request.time).abs() > 0.0001
                        });
                    // Pausing can rewind from an in-flight observation to the
                    // last displayed picture. Edit that exact picture while
                    // paused; on resume, render held camera predictions until
                    // playback catches the core tracker's monotonic clock.
                    let retained = request.tracking_snapshot.as_ref().filter(|_| {
                        !request.playing
                            || tracking_progress.is_some_and(|(id, time)| {
                                request
                                    .tracking
                                    .as_ref()
                                    .is_some_and(|active| active.id == id)
                                    && request.time + 1e-8 < time
                            })
                    });
                    let same_picture = retained.filter(|_| !request.playing);
                    if same_picture.is_none() && needs_decode {
                        // Playback reuses a decoder; scrubbing seeks on demand.
                        let fps = request.fps.min(source.fps);
                        let continue_stream = request.playing
                            && decoder.as_ref().is_some_and(|(id, next, _)| {
                                id == &identity
                                    && request.time >= *next - 0.001
                                    && request.time - *next < 2.0
                            });
                        if !continue_stream {
                            decoder = Some((
                                identity.clone(),
                                request.time,
                                media::FrameDecoder::new(source, request.time, fps, 768)?,
                            ));
                            if let Ok(mut handle) = abort_handle.lock() {
                                *handle = decoder
                                    .as_ref()
                                    .map(|(_, _, decoder)| decoder.abort_handle());
                            }
                            if shutdown.load(Ordering::Acquire) {
                                if let Some((_, _, decoder)) = &decoder {
                                    decoder.abort_handle().cancel();
                                }
                                anyhow::bail!("Preview stopped");
                            }
                        }
                        let (_, next, stream) = decoder.as_mut().unwrap();
                        let mut actual = *next;
                        let mut frame = stream
                            .next_frame()?
                            .ok_or_else(|| anyhow::anyhow!("영상의 끝에 도달했습니다"))?;
                        *next += 1. / fps;
                        while *next <= request.time {
                            let Some(newer) = stream.next_frame()? else {
                                break;
                            };
                            frame = newer;
                            actual = *next;
                            *next += 1. / fps;
                        }
                        // Keep the paused frame's decoder warm so play does not seek and
                        // buffer both HEVC streams again while audio has already started.
                        cached = Some((identity, actual, Arc::new(frame)));
                    }
                    let frame = same_picture
                        .map_or_else(|| &cached.as_ref().unwrap().2, |snapshot| &snapshot.source);
                    let native_fps = source.fps;
                    let mut project = request.project;
                    // Stream advancement accumulates floating-point roundoff,
                    // whereas a seek starts at the UI's exact grid expression.
                    // Keep a rerender of the same source frame at one timestamp.
                    let actual_time = same_picture.map_or_else(
                        || {
                            canonical_preview_time(
                                cached.as_ref().unwrap().1,
                                project.trim_start,
                                request.fps.min(native_fps),
                            )
                        },
                        |snapshot| snapshot.time,
                    );
                    if !request.follow_keys {
                        project.keyframes = vec![Keyframe {
                            smooth_follow: false,
                            time: 0.,
                            view: request.view,
                        }];
                    }
                    let orientation = request.telemetry.frame_orientation_at_fps(
                        actual_time,
                        native_fps,
                        project.imu_offset_seconds,
                    );
                    let mut rendered_view = if request.follow_keys {
                        project.view_at(actual_time)
                    } else {
                        request.view
                    };
                    let stabilization = project.stabilization_at(actual_time);
                    let compensation = gyro_reframe::render::stabilization_rotation_at(
                        &project,
                        actual_time,
                        orientation,
                    );
                    let mut tracked = None;
                    let mut applied_framing = None;
                    let mut object_update = None;
                    let mut object_target = None;
                    let mut retained_target = None;
                    let selected_object = request.object_click.as_ref().map(|click| {
                        (
                            click.id,
                            object_worker.select(
                                click,
                                &click.origin.render_project,
                                click.origin.orientation,
                                &mut renderer,
                            ),
                        )
                    });
                    if let Some(selection) = &request.tracking {
                        let reference = rendered_view;
                        if tracking_panorama
                            .as_ref()
                            .is_none_or(|(source, _)| !Arc::ptr_eq(source, frame))
                        {
                            tracking_panorama = Some((Arc::clone(frame), OnceCell::new()));
                        }
                        // Only local texture tracking needs the raw panorama.
                        // The displayed stabilized overview has a separate cache.
                        let cache = &tracking_panorama.as_ref().unwrap().1;
                        let panorama = || {
                            cache.get_or_init(|| {
                                gyro_reframe::render::equirectangular(
                                    frame,
                                    &project,
                                    tracking::LIVE_PANORAMA_WIDTH,
                                    tracking::LIVE_PANORAMA_HEIGHT,
                                )
                            })
                        };
                        if let Some(snapshot) = retained {
                            let framing = snapshot.framing.unwrap();
                            framer.restore_picture(
                                selection.id,
                                snapshot.time,
                                snapshot.view,
                                snapshot.compensation,
                                snapshot.orientation,
                                framing.confirmed,
                            );
                            let raw = gyro_reframe::render::sensor_rotation(orientation).inverse()
                                * gyro_reframe::render::sensor_rotation(snapshot.orientation)
                                * framing.target;
                            retained_target = Some(raw);
                            let target = raw.normalize();
                            object_target =
                                selection.object.as_ref().map(|candidate| SphericalTarget {
                                    yaw: target.x.atan2(target.z).to_degrees(),
                                    pitch: target.y.clamp(-1., 1.).asin().to_degrees(),
                                    ..candidate.target
                                });
                            tracked = Some((
                                selection.id,
                                tracking::LiveTrackingUpdate {
                                    time: actual_time,
                                    view: (!request.playing && framing.confirmed)
                                        .then_some(rendered_view),
                                    confidence: 0.,
                                    lost_at: None,
                                },
                            ));
                        } else if selection.object.is_some() {
                            let anchor_orientation = request.telemetry.frame_orientation_at_fps(
                                selection.anchor_time,
                                native_fps,
                                project.imu_offset_seconds,
                            );
                            let result = object_worker.track(
                                selection,
                                frame,
                                panorama,
                                &project,
                                actual_time,
                                rendered_view,
                                compensation,
                                orientation,
                                anchor_orientation,
                                &mut renderer,
                            )?;
                            rendered_view = result.view;
                            tracked = Some((selection.id, result.tracking));
                            object_update = Some(result.object);
                            object_target = Some(result.target);
                        } else {
                            let panorama = panorama();
                            if live_tracker
                                .as_ref()
                                .is_none_or(|(id, _)| *id != selection.id)
                            {
                                let reference = if Arc::ptr_eq(&selection.anchor, frame) {
                                    None
                                } else {
                                    Some(gyro_reframe::render::equirectangular(
                                        &selection.anchor,
                                        &project,
                                        tracking::LIVE_PANORAMA_WIDTH,
                                        tracking::LIVE_PANORAMA_HEIGHT,
                                    ))
                                };
                                live_tracker = Some((
                                    selection.id,
                                    tracking::LiveTracker::new(
                                        reference.as_ref().unwrap_or(panorama),
                                        selection.anchor_time,
                                        selection.selection,
                                    )?,
                                ));
                            }
                            let update = live_tracker.as_mut().unwrap().1.update(
                                panorama,
                                actual_time,
                                rendered_view,
                                compensation,
                            )?;
                            // A queued request may predate the last successful
                            // tracking result delivered to the UI. On loss, hold
                            // the worker's confirmed target, not that stale UI aim.
                            rendered_view = match update.view {
                                Some(view) => view,
                                None => live_tracker
                                    .as_ref()
                                    .unwrap()
                                    .1
                                    .held_view(rendered_view, compensation)?,
                            };
                            tracked = Some((selection.id, update));
                        }
                        // Keep identity/local tracking centered on the actual
                        // subject. Composition affects only the final camera.
                        if retained.is_none() {
                            tracking_progress = Some((selection.id, actual_time));
                        }
                        let target = retained_target.unwrap_or_else(|| {
                            object_target.map_or_else(
                                || {
                                    compensation
                                        * gyro_reframe::render::view_rotation(rendered_view)
                                        * glam::DVec3::Z
                                },
                                |target| target.direction(),
                            )
                        });
                        let controls = (
                            selection.id,
                            request.composition_revision,
                            [
                                reference.roll.to_bits(),
                                reference.fov.to_bits(),
                                (request.width as f64 / request.height as f64).to_bits(),
                            ],
                            stabilization,
                        );
                        if retained.is_none()
                            && held_controls != Some(controls)
                            && let Some(snapshot) = &request.tracking_snapshot
                            && let Some(framing) = snapshot.framing
                        {
                            // A rejected result from earlier controls must not
                            // become the starting camera for the next movement.
                            framer.restore_picture(
                                selection.id,
                                snapshot.time,
                                snapshot.view,
                                snapshot.compensation,
                                snapshot.orientation,
                                framing.confirmed,
                            );
                        }
                        let (view, framing) = framer.apply(
                            framing::FramingInput {
                                id: selection.id,
                                target,
                                reference,
                                centered: rendered_view,
                                compensation,
                                orientation,
                                aspect: request.width as f64 / request.height as f64,
                                position: request.tracking_position,
                                response: request.tracking_response,
                                paused_edit: !request.playing && held_controls != Some(controls),
                            },
                            &mut tracked.as_mut().unwrap().1,
                        );
                        rendered_view = view;
                        applied_framing = Some(framing);
                        held_controls = Some(controls);
                        project.keyframes = vec![Keyframe {
                            smooth_follow: false,
                            time: 0.,
                            view: rendered_view,
                        }];
                    } else {
                        live_tracker = None;
                        tracking_panorama = None;
                        object_worker.reset();
                        framer.reset();
                        tracking_progress = None;
                        held_controls = None;
                    }
                    let image = renderer.render(
                        frame,
                        &project,
                        actual_time,
                        request.width,
                        request.height,
                        orientation,
                    );
                    let surround = if request.surround {
                        let compensation = gyro_reframe::render::stabilization_rotation_for_mode(
                            Stabilization::Horizon,
                            orientation,
                        );
                        let key = serde_json::to_string(&(
                            &project.calibration,
                            project.source.as_ref().map(|source| source.layout),
                        ))?;
                        if surround_cache.as_ref().is_none_or(
                            |(cached_source, cached_key, cached)| {
                                !Arc::ptr_eq(cached_source, frame)
                                    || *cached_key != key
                                    || cached.compensation != compensation
                            },
                        ) {
                            let surround = SurroundFrame {
                                picture: Arc::new(
                                    gyro_reframe::render::equirectangular_with_compensation(
                                        frame,
                                        &project,
                                        1024,
                                        512,
                                        compensation,
                                    ),
                                ),
                                compensation,
                            };
                            surround_cache = Some((Arc::clone(frame), key, surround));
                        }
                        Some(surround_cache.as_ref().unwrap().2.clone())
                    } else {
                        surround_cache = None;
                        None
                    };
                    Ok(PreviewResult {
                        frame: image,
                        time: actual_time,
                        elapsed: started.elapsed().as_secs_f64() * 1000.,
                        generation: request.generation,
                        backend: renderer.label().to_owned(),
                        view: rendered_view,
                        stabilization,
                        tracking: tracked,
                        recording: request.recording,
                        compensation,
                        source_frame: Arc::clone(frame),
                        was_playing: request.playing,
                        object_update,
                        object_target,
                        selected_object,
                        surround,
                        render_project: Arc::new(project),
                        orientation,
                        framing: applied_framing,
                    })
                })()
                .map_err(|e| format!("{e:#}"));
                if results
                    .send((
                        request.generation,
                        request.composition_revision,
                        request.recording,
                        result,
                    ))
                    .is_err()
                {
                    break;
                }
                ctx.request_repaint();
            }
        });
        let (job_tx, job_rx) = mpsc::channel();
        let (audio, audio_error) = match AudioPreview::new() {
            Ok(audio) => (Some(audio), None),
            Err(e) => (None, Some(format!("오디오 장치: {e:#}"))),
        };
        let mut app = Self {
            project: Project::default(),
            project_path: None,
            telemetry: Arc::new(Telemetry::default()),
            view: View::default(),
            playhead: 0.,
            playing: false,
            last_tick: Instant::now(),
            dirty: false,
            status: "360° 영상을 열어 편집을 시작하세요".into(),
            error: None,
            texture: None,
            preview_tx,
            preview_rx,
            preview_signature: String::new(),
            preview_time: 0.,
            preview_ms: 0.,
            preview_fps: 24.,
            preview_shutdown,
            preview_abort,
            preview_worker: Some(preview_worker),
            job_tx,
            job_rx,
            busy: None,
            progress: 0.,
            cancel: Arc::new(AtomicBool::new(false)),
            history: vec![],
            future: vec![],
            follow_keys: true,
            record_manual: false,
            manual_recorder: None,
            recording_id: 0,
            recording_since: None,
            preview_stabilization: Stabilization::Off,
            preview_view: View::default(),
            preview_source: None,
            displayed_stabilization: Stabilization::Off,
            displayed_compensation: glam::DQuat::IDENTITY,
            live_tracking: None,
            next_tracking_id: 0,
            selecting_target: false,
            selection_start: None,
            resume_after_selection: false,
            tracking_feedback: None,
            displayed_frame: None,
            last_confirmed_tracking: None,
            tracking_checkpoint: None,
            selecting_object: false,
            pending_object_selection: None,
            object_pause: None,
            object_search_seconds: 5.,
            object_target: None,
            object_label: None,
            tracking_position: [0.5, 0.5],
            tracking_response: framing::Response::default(),
            composition_revision: 0,
            show_surround: false,
            surround_texture: None,
            audio,
            audio_available: false,
            audio_running: false,
            audio_buffering: false,
            audio_exhausted: false,
            volume: 1.,
            tab: Default::default(),
            workspace: Default::default(),
            workspace_smoke: None,
            pending_open: None,
            pending_close: false,
            allow_close: false,
            close_after_cancel: false,
            generation: 0,
            audio_error,
            backend: "loading".into(),
            smoke: None,
            object_smoke: None,
            pending_calibration: None,
        };
        if let Some(path) = initial {
            app.open_path(path);
        }
        app
    }
    fn remember(&mut self) {
        self.finish_manual_segment(None);
        self.push_history(self.project.clone());
    }
    fn push_history(&mut self, previous: Project) {
        self.history.push(previous);
        if self.history.len() > 80 {
            self.history.remove(0);
        }
        self.future.clear();
        self.dirty = true;
    }
    fn restore_edit_view(&mut self) {
        self.playing = false;
        self.follow_keys = true;
        self.view = self.project.view_at(self.playhead);
        self.preview_stabilization = self.project.stabilization_at(self.playhead);
        self.dirty = true;
        self.generation = self.generation.wrapping_add(1);
        self.preview_signature.clear();
    }
    fn undo(&mut self) {
        self.stop_manual_recording();
        if let Some(old) = self.history.pop() {
            self.future.push(self.project.clone());
            self.project = old;
            self.restore_edit_view();
            self.status = "실행을 취소했습니다.".into();
        }
    }
    fn redo(&mut self) {
        self.stop_manual_recording();
        if let Some(next) = self.future.pop() {
            self.history.push(self.project.clone());
            self.project = next;
            self.restore_edit_view();
            self.status = "변경을 다시 적용했습니다.".into();
        }
    }
    fn open_path(&mut self, path: PathBuf) {
        if self.busy.is_some() {
            return;
        }
        if self.dirty || self.has_draft() {
            self.pause_for_dialog();
            self.pending_open = Some(path);
            return;
        }
        self.load_media(path, None);
    }
    fn stop_manual_recording(&mut self) {
        self.finish_manual_segment(None);
        self.record_manual = false;
        self.stop_live_tracking();
    }
    fn finish_manual_segment(&mut self, previous: Option<&mut Project>) {
        if let Some(mut recorder) = self.manual_recorder.take() {
            let (time, view, mode) = self
                .displayed_frame
                .as_ref()
                .filter(|_| self.live_tracking.is_some())
                .map_or(
                    (self.playhead, self.view, self.preview_stabilization),
                    |frame| (frame.time, frame.view, frame.stabilization),
                );
            if let Some(previous) = previous {
                recorder
                    .clone()
                    .capture_with_state(previous, time, view, mode, false);
            }
            if recorder.capture_with_state(&mut self.project, time, view, mode, false) {
                self.dirty = true;
            }
        }
        self.recording_since = None;
    }
    fn capture_manual(&mut self) {
        if !self.record_manual || self.busy.is_some() || self.project.source.is_none() {
            if let Some(mut recorder) = self.manual_recorder.take()
                && self.busy.is_none()
                && recorder.capture_with_state(
                    &mut self.project,
                    self.playhead,
                    self.view,
                    self.preview_stabilization,
                    false,
                )
            {
                self.dirty = true;
            }
            self.manual_recorder = None;
            return;
        }
        if self.manual_recorder.is_none() {
            self.remember();
            self.manual_recorder = Some(Default::default());
            self.recording_id = self.recording_id.wrapping_add(1);
            let (time, view, mode) = self
                .displayed_frame
                .as_ref()
                .filter(|_| !self.playing && self.live_tracking.is_some())
                .map_or(
                    (self.playhead, self.view, self.preview_stabilization),
                    |frame| (frame.time, frame.view, frame.stabilization),
                );
            self.recording_since = Some(time);
            self.manual_recorder.as_mut().unwrap().capture_with_state(
                &mut self.project,
                time,
                view,
                mode,
                false,
            );
        }
        self.follow_keys = false;
        // During playback, capture the actual rendered frame in handle_messages.
        // UI/audio time can be ahead of the displayed source frame.
        if !self.playing
            && self.live_tracking.is_none()
            && self.manual_recorder.as_mut().unwrap().capture_with_state(
                &mut self.project,
                self.playhead,
                self.view,
                self.preview_stabilization,
                false,
            )
        {
            self.dirty = true;
        }
    }
    fn toggle_recording(&mut self) {
        if self.object_pause.is_some() {
            let confirmed = self
                .last_confirmed_tracking
                .as_ref()
                .map(|f| (f.time, f.view, f.stabilization));
            self.stop_manual_recording();
            self.playing = false;
            self.follow_keys = true;
            if let Some((time, view, mode)) = confirmed {
                self.playhead = time;
                self.view = view;
                self.preview_stabilization = mode;
                self.preview_signature.clear();
            }
            self.status = "다시 찾기를 끝내고 녹화를 중지했습니다.".into();
            return;
        }
        if self.record_manual {
            self.stop_manual_recording();
            self.playing = false;
            self.follow_keys = true;
            self.status = "앵글을 기록했습니다. 재생으로 확인하고 프로젝트를 저장하세요.".into();
        } else if self.project.source.is_some() && self.busy.is_none() {
            if self.playhead < self.project.trim_start
                || self.playhead >= self.project.trim_end - 0.002
            {
                self.stop_manual_recording();
                self.playhead = self.project.trim_start;
                self.view = self.project.view_at(self.playhead);
                self.preview_stabilization = self.project.stabilization_at(self.playhead);
                self.generation += 1;
            }
            self.record_manual = true;
            if !self.playing {
                self.toggle_playback();
            }
            self.capture_manual();
            self.status = "리프레임 녹화 중 · 앵글과 편집 내용을 기록합니다.".into();
        }
        self.preview_signature.clear();
    }
    fn stop_live_tracking(&mut self) {
        if self.live_tracking.take().is_some() || self.selecting_target {
            self.generation += 1;
            self.preview_signature.clear();
            self.status = "대상 추적을 해제했습니다. 직접 앵글을 조절할 수 있습니다.".into();
        }
        self.selecting_target = false;
        self.selection_start = None;
        self.resume_after_selection = false;
        self.tracking_feedback = None;
        self.last_confirmed_tracking = None;
        self.tracking_checkpoint = None;
        self.selecting_object = false;
        self.pending_object_selection = None;
        self.object_pause = None;
        self.object_target = None;
        self.object_label = None;
    }
    fn select_tracking_target(&mut self) {
        if self.texture.is_none() || self.displayed_frame.is_none() || self.busy.is_some() {
            return;
        }
        let resume = self.playing;
        self.finish_manual_segment(None);
        self.stop_live_tracking();
        self.playing = false;
        self.playhead = self.preview_time;
        self.view = self.preview_view;
        self.preview_stabilization = self.displayed_stabilization;
        self.selecting_target = true;
        self.resume_after_selection = resume;
        self.generation += 1;
        self.preview_signature.clear();
        self.status = "인물이나 대상의 무늬가 보이는 영역을 드래그하세요. 지정 후 재생하며 녹화합니다. Esc 취소".into();
        self.tracking_feedback = Some("대상을 드래그해 선택하세요 · Esc 취소".into());
    }
    fn begin_selected_tracking(
        &mut self,
        selected: egui::Rect,
        bounds: egui::Rect,
    ) -> Result<(), String> {
        let anchor = self
            .preview_source
            .clone()
            .ok_or("미리보기가 준비되면 다시 지정하세요")?;
        let normalized = [
            (selected.left() - bounds.left()) as f64 / bounds.width() as f64,
            (selected.top() - bounds.top()) as f64 / bounds.height() as f64,
            (selected.right() - bounds.left()) as f64 / bounds.width() as f64,
            (selected.bottom() - bounds.top()) as f64 / bounds.height() as f64,
        ];
        let selection = tracking::LiveSelection::from_view_rect(
            self.preview_view,
            bounds.aspect_ratio() as f64,
            normalized,
            self.displayed_compensation,
        )
        .map_err(|error| format!("영역을 다시 지정해 주세요: {error}"))?;
        self.smoke_selection_rect(normalized);
        self.record_manual = true;
        self.capture_manual();
        self.next_tracking_id = self.next_tracking_id.wrapping_add(1);
        self.live_tracking = Some(LiveTrackingRequest {
            id: self.next_tracking_id,
            selection,
            anchor,
            anchor_time: self.preview_time,
            object: None,
            recovery: RecoveryConfig::default(),
        });
        // The selected picture is the reference if the next decoded frame is
        // already occluded. Subsequent confirmed observations replace it.
        self.last_confirmed_tracking = self.displayed_frame.clone();
        self.tracking_checkpoint = None;
        self.selecting_target = false;
        self.selection_start = None;
        self.follow_keys = false;
        self.resume_after_selection = false;
        self.playing = true;
        self.last_tick = Instant::now();
        self.preview_signature.clear();
        self.status =
            "선택한 인물 / 대상을 따라가며 녹화합니다. 회전·화각을 함께 조절할 수 있습니다.".into();
        self.tracking_feedback = Some("추적을 시작합니다 · 재생하며 앵글을 녹화합니다".into());
        Ok(())
    }
    fn display_frame(&mut self, ctx: &egui::Context, frame: DisplayedFrame) {
        if let Some(smoke) = self.object_smoke.as_mut() {
            smoke.observe_picture_rerender(&frame);
        }
        if self.record_manual
            && self.playing
            && let Some(smoke) = self.smoke.as_mut()
        {
            smoke.observe_picture_rerender(frame.time, frame.view, frame.stabilization);
        }
        if let Some(surround) = &frame.surround {
            let image = egui::ColorImage::from_rgb(
                [
                    surround.picture.width as usize,
                    surround.picture.height as usize,
                ],
                &surround.picture.data,
            );
            if let Some(texture) = self.surround_texture.as_mut() {
                texture.set(image, egui::TextureOptions::LINEAR);
            } else {
                self.surround_texture =
                    Some(ctx.load_texture("360-surround", image, egui::TextureOptions::LINEAR));
            }
        } else {
            self.surround_texture = None;
        }
        let image = egui::ColorImage::from_rgb(
            [frame.picture.width as usize, frame.picture.height as usize],
            &frame.picture.data,
        );
        if let Some(texture) = self.texture.as_mut() {
            texture.set(image, egui::TextureOptions::LINEAR);
        } else {
            self.texture = Some(ctx.load_texture("reframe", image, egui::TextureOptions::LINEAR));
        }
        self.preview_view = frame.view;
        self.preview_source = Some(Arc::clone(&frame.source));
        self.displayed_stabilization = frame.stabilization;
        self.displayed_compensation = frame.compensation;
        self.preview_time = frame.time;
        self.preview_ms = frame.elapsed;
        self.backend = frame.backend.clone();
        self.displayed_frame = Some(frame);
    }
    fn stop_lost_tracking_recording(&mut self, ctx: &egui::Context) {
        // Uncertain frames may have been displayed while recovery was attempted.
        // Restore before that interval, including any pre-existing future edits.
        if let Some(checkpoint) = self.tracking_checkpoint.take()
            && let Some(active) = &self.live_tracking
        {
            checkpoint.restore(&mut self.project, active.id);
        }
        let last = self.last_confirmed_tracking.take();
        // Do not finish_manual_segment here: it would record the audio/UI clock
        // beyond the last confirmed observation and overwrite the restored tail.
        self.manual_recorder = None;
        self.record_manual = false;
        self.recording_since = None;
        self.recording_id = self.recording_id.wrapping_add(1);
        self.playing = false;
        self.stop_live_tracking();
        self.follow_keys = true;
        if let Some(last) = last {
            self.playhead = last.time;
            self.view = last.view;
            self.preview_stabilization = last.stabilization;
            self.display_frame(ctx, last);
        }
        self.last_tick = Instant::now();
        self.preview_signature.clear();
        self.dirty = true;
        self.status =
            "대상을 놓쳐 녹화와 재생을 중지했습니다. 마지막으로 확인한 프레임에서 다시 지정하세요."
                .into();
        self.tracking_feedback = Some("추적 실패 · 녹화 중지 · 영역을 다시 지정하세요".into());
    }
    fn load_media(&mut self, path: PathBuf, second: Option<PathBuf>) {
        self.stop_manual_recording();
        self.playing = false;
        self.progress = 0.;
        self.busy = Some("영상과 메타데이터 읽는 중".into());
        self.generation += 1;
        self.preview_signature.clear();
        if let Some(abort) = self
            .preview_abort
            .lock()
            .ok()
            .and_then(|handle| handle.clone())
        {
            abort.cancel();
        }
        self.error = None;
        self.cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.cancel.clone();
        let tx = self.job_tx.clone();
        std::thread::spawn(move || {
            let result = (|| -> anyhow::Result<_> {
                if path
                    .extension()
                    .is_some_and(|e| e.to_string_lossy().eq_ignore_ascii_case("gyro"))
                {
                    let project = Project::load(&path)?;
                    let source = project
                        .source
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("프로젝트에 영상이 없습니다"))?;
                    let has_audio = media::probe(&source.path)?.has_audio;
                    let telemetry = telemetry::inspect(&source.path).unwrap_or_else(|e| {
                        let mut t = Telemetry::default();
                        t.warnings.push(format!("INSV metadata: {e:#}"));
                        t
                    });
                    return Ok((project, Arc::new(telemetry), Some(path), has_audio));
                }
                let imported = gyro_reframe::import::open_media(&path, second.as_deref())?;
                Ok((
                    imported.project,
                    Arc::new(imported.telemetry),
                    None,
                    imported.has_audio,
                ))
            })();
            let message = match result {
                _ if cancel.load(Ordering::Acquire) => {
                    JobResult::Error("불러오기를 취소했습니다".into())
                }
                Ok((p, t, path, audio)) => JobResult::Loaded(Box::new(p), t, path, audio),
                Err(e) => {
                    if let Some(missing) =
                        e.downcast_ref::<gyro_reframe::import::MissingSecondLens>()
                    {
                        JobResult::NeedsSecond(missing.first.clone())
                    } else {
                        JobResult::Error(format!("{e:#}"))
                    }
                }
            };
            let _ = tx.send(message);
        });
    }
    fn toggle_playback(&mut self) {
        if self.project.source.is_none() || self.busy.is_some() {
            return;
        }
        if self.selecting_target {
            self.stop_live_tracking();
        }
        if self.record_manual {
            if self.playing && self.live_tracking.is_some() {
                self.playhead = self.preview_time;
                self.view = self.preview_view;
                self.preview_stabilization = self.displayed_stabilization;
            }
            // Close this sample stream before pause/resume. Results already in
            // flight must not write backwards over the paused endpoint.
            self.finish_manual_segment(None);
        }
        self.playing = !self.playing;
        if self.playing {
            self.audio_exhausted = false;
        }
        if self.playing
            && (self.playhead >= self.project.trim_end - 0.002
                || self.playhead < self.project.trim_start)
        {
            self.stop_manual_recording();
            self.playhead = self.project.trim_start;
            self.generation += 1;
            self.preview_signature.clear();
        }
        self.last_tick = Instant::now();
    }
    fn sync_audio(&mut self) {
        let Some(audio) = self.audio.as_mut() else {
            return;
        };
        if let Some(error) = audio.try_error() {
            self.audio_error = Some(error);
            self.audio_available = false;
            audio.pause();
            self.audio_running = false;
            self.audio_buffering = false;
        }
        if !self.playing || !self.audio_available {
            if self.audio_running {
                audio.pause();
                self.audio_running = false;
                self.audio_buffering = false;
            }
            return;
        }
        if self.audio_running && audio.is_finished() {
            audio.pause();
            self.audio_running = false;
            self.audio_exhausted = true;
            self.audio_buffering = false;
            return;
        }
        if self.audio_exhausted {
            return;
        }
        if self.audio_running {
            let period = 1.
                / self
                    .project
                    .source
                    .as_ref()
                    .map_or(self.preview_fps, |source| source.fps.min(self.preview_fps));
            let lag = self.playhead - self.preview_time;
            let buffering = lag
                > if self.audio_buffering {
                    (period * 1.5).max(0.12)
                } else {
                    (period * 3.).max(0.25)
                };
            if buffering != self.audio_buffering {
                audio.set_buffering(buffering);
                self.audio_buffering = buffering;
            }
        }
        if !self.audio_running
            && self.texture.is_some()
            && (self.preview_time - self.playhead).abs() < 0.15
            && let Some(source) = &self.project.source
        {
            match audio.play(&source.path, self.playhead, self.project.trim_end) {
                Ok(()) => {
                    audio.set_volume(self.volume);
                    self.audio_running = true;
                    self.audio_buffering = false;
                }
                Err(error) => {
                    self.audio_error = Some(error.to_string());
                    self.audio_available = false;
                }
            }
        }
    }
    fn export_to_file(&mut self) {
        let Ok((width, height)) = self.project.export.output_dimensions() else {
            self.error = Some(export_ui::dimensions_error(&self.project.export).into());
            return;
        };
        if let Err(e) = self.project.validate() {
            self.error = Some(e.to_string());
            return;
        }
        let extension = if self.project.export.codec == Codec::ProRes {
            "mov"
        } else {
            "mp4"
        };
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Video", &[extension])
            .set_file_name(self.suggested_name(true, extension))
            .save_file()
        else {
            return;
        };
        self.stop_manual_recording();
        self.playing = false;
        self.busy = Some(format!("{width} × {height} 내보내는 중"));
        self.progress = 0.;
        self.cancel = Arc::new(AtomicBool::new(false));
        let (p, t, tx, cancel) = (
            self.project.clone(),
            self.telemetry.clone(),
            self.job_tx.clone(),
            self.cancel.clone(),
        );
        std::thread::spawn(move || {
            let result = media::export(
                &p,
                &path,
                Some(&t),
                |v| {
                    let _ = tx.send(JobResult::Progress(v));
                },
                &cancel,
            );
            let _ = tx.send(match result {
                Ok(()) => JobResult::Exported(path),
                Err(e) => JobResult::Error(format!("{e:#}")),
            });
        });
    }
    fn launch_track(&mut self, auto: bool) {
        if self.busy.is_some() || self.project.source.is_none() {
            return;
        }
        self.stop_manual_recording();
        self.playing = false;
        self.busy = Some(
            if auto {
                "자동 프레이밍 분석 중"
            } else {
                "대상 추적 분석 중"
            }
            .into(),
        );
        self.progress = 0.;
        self.cancel = Arc::new(AtomicBool::new(false));
        let (p, tx, cancel, view, start) = (
            self.project.clone(),
            self.job_tx.clone(),
            self.cancel.clone(),
            self.view,
            self.playhead.max(self.project.trim_start),
        );
        std::thread::spawn(move || {
            let report = |v| {
                let _ = tx.send(JobResult::Progress(v));
            };
            let result = if auto {
                tracking::auto_frame_from_view(&p, start, p.trim_end, view, report, &cancel)
            } else {
                tracking::track_from_view(&p, start, p.trim_end, view, report, &cancel)
            };
            let _ = tx.send(match result {
                Ok(t) => JobResult::Tracked(t),
                Err(e) => JobResult::Error(format!("{e:#}")),
            });
        });
    }
    fn handle_messages(&mut self, ctx: &egui::Context) {
        while let Ok((generation, composition_revision, recording, result)) =
            self.preview_rx.try_recv()
        {
            if generation != self.generation
                || composition_revision != self.composition_revision
                || recording != self.record_manual.then_some(self.recording_id)
            {
                if let Some(smoke) = self.smoke.as_mut() {
                    smoke.observe_rejected_preview();
                }
                continue;
            }
            match result {
                Ok(result) => {
                    if result.generation != self.generation {
                        continue;
                    }
                    let active_update = result
                        .tracking
                        .as_ref()
                        .filter(|(id, _)| {
                            self.live_tracking
                                .as_ref()
                                .is_some_and(|active| active.id == *id)
                        })
                        .map(|(_, update)| update);
                    if active_update.is_some()
                        && (result.view.fov != self.view.fov
                            || result.view.roll != self.view.roll
                            || result.stabilization != self.preview_stabilization
                            || result.render_project.export.width != self.project.export.width
                            || result.render_project.export.height != self.project.export.height)
                    {
                        // Await the view rendered with the latest controls;
                        // combining its old angles with new FOV/roll is invalid.
                        continue;
                    }
                    if let Some(update) = active_update {
                        if let Some(object) = &result.object_update
                            && let Some(smoke) = self.object_smoke.as_mut()
                        {
                            smoke.observe(object);
                        }
                        if let Some(smoke) = self.smoke.as_mut() {
                            smoke.observe_tracking_update(update);
                        }
                        if update.lost_at.is_some() {
                            self.stop_lost_tracking_recording(ctx);
                            continue;
                        }
                        if result.object_update.is_none()
                            && result.framing.is_some_and(|framing| !framing.confirmed)
                            && self
                                .live_tracking
                                .as_ref()
                                .is_some_and(|active| active.object.is_some())
                        {
                            // Camera-only paused/catch-up pictures are not new
                            // identity evidence. Retain them provisionally.
                            self.suspend_object_recording();
                            self.retain_object_wait_frame(
                                result.time,
                                result.view,
                                result.stabilization,
                            );
                        }
                        if let Some(object) = &result.object_update {
                            if matches!(object.state, ObjectState::Pending | ObjectState::Searching)
                            {
                                self.suspend_object_recording();
                                self.retain_object_wait_frame(
                                    result.time,
                                    result.view,
                                    result.stabilization,
                                );
                            } else if matches!(
                                object.state,
                                ObjectState::Following | ObjectState::Recovered
                            ) && self.playing
                            {
                                self.resume_object_recording(
                                    result.time,
                                    result.view,
                                    result.stabilization,
                                );
                            }
                        }
                        if update.view.is_some() {
                            self.tracking_checkpoint = None;
                        } else if self.record_manual
                            && self.playing
                            && self.tracking_checkpoint.is_none()
                            && result.object_update.is_none()
                            && let Some(active) = &self.live_tracking
                        {
                            self.tracking_checkpoint = Some(TrackingRecordingCheckpoint::capture(
                                &self.project,
                                active.id,
                            ));
                        }
                    }
                    if result.recording == Some(self.recording_id)
                        && self.record_manual
                        && self.playing
                        && result.was_playing
                        && self
                            .recording_since
                            .is_some_and(|start| result.time >= start)
                        && let Some(recorder) = self.manual_recorder.as_mut()
                        && recorder.last_time().is_none_or(|last| result.time >= last)
                        && recorder.capture_follow_frame(
                            &mut self.project,
                            result.time,
                            result.view,
                            result.stabilization,
                            active_update.is_some_and(|update| update.view.is_some())
                                && self.tracking_response != framing::Response::Off,
                        )
                    {
                        self.dirty = true;
                    }
                    if active_update.is_some_and(|update| update.view.is_some())
                        && result.recording == Some(self.recording_id)
                        && self.record_manual
                        && !self.playing
                        && !result.was_playing
                        && let Some(recorder) = self.manual_recorder.as_mut()
                        && recorder.capture_frame(
                            &mut self.project,
                            result.time,
                            result.view,
                            result.stabilization,
                        )
                    {
                        self.dirty = true;
                    }
                    if let Some(update) = active_update {
                        if let Some(view) = update.view {
                            self.view.yaw = view.yaw;
                            self.view.pitch = view.pitch;
                            self.status = format!(
                                "대상 추적 녹화 중 · 일치도 {:.0}%",
                                update.confidence * 100.
                            );
                            self.tracking_feedback = Some(self.status.clone());
                        } else {
                            self.view.yaw = result.view.yaw;
                            self.view.pitch = result.view.pitch;
                            self.status =
                                "대상 확인 중 · 마지막 추적 앵글을 유지하며 녹화합니다.".into();
                            self.tracking_feedback =
                                Some("대상 확인 중 · 마지막 앵글로 녹화합니다".into());
                        }
                    }
                    if active_update.is_some() {
                        self.object_target = result.object_target;
                    }
                    if let Some(object) = &result.object_update {
                        let label = self.object_label.as_deref().unwrap_or("오브젝트");
                        self.status = match object.state {
                            ObjectState::Following => format!("{label} 추적 녹화 중"),
                            ObjectState::Recovered => {
                                format!("{label} 다시 확인 · 추적 녹화를 이어갑니다")
                            }
                            ObjectState::Pending | ObjectState::Searching => format!(
                                "{label} {} · 녹화 일시 중지 · {:.1}/{:.0}초",
                                if object.tentative_target.is_some() {
                                    "외형 재확인 중"
                                } else {
                                    "다시 찾는 중"
                                },
                                object
                                    .first_missing_time
                                    .map_or(0., |start| (result.time - start).max(0.)),
                                self.object_search_seconds
                            ),
                            ObjectState::Expired => "대상을 찾지 못해 녹화를 중지했습니다".into(),
                        };
                        self.tracking_feedback = Some(self.status.clone());
                    }
                    let confirmed = active_update.is_some_and(|update| update.view.is_some());
                    let selected_object = result.selected_object;
                    let frame = DisplayedFrame {
                        picture: Arc::new(result.frame),
                        source: result.source_frame,
                        time: result.time,
                        view: result.view,
                        stabilization: result.stabilization,
                        compensation: result.compensation,
                        elapsed: result.elapsed,
                        backend: result.backend,
                        surround: result.surround,
                        render_project: result.render_project,
                        orientation: result.orientation,
                        framing: result.framing,
                        object_update: result.object_update,
                    };
                    if confirmed {
                        self.last_confirmed_tracking = Some(frame.clone());
                    }
                    self.display_frame(ctx, frame);
                    if let Some((id, candidate)) = selected_object {
                        self.finish_object_selection(ctx, id, candidate);
                    }
                }
                Err(error) => {
                    if self.live_tracking.is_some() {
                        self.stop_lost_tracking_recording(ctx);
                    } else {
                        self.stop_manual_recording();
                    }
                    self.error = Some(error);
                    self.playing = false;
                }
            }
        }
        while let Ok(message) = self.job_rx.try_recv() {
            match message {
                JobResult::NeedsSecond(first) => {
                    self.busy = None;
                    let mut dialog = rfd::FileDialog::new()
                        .set_title("반대쪽 렌즈 파일을 선택하세요")
                        .add_filter("INSV lens", &["insv", "mp4", "mov"]);
                    if let Some(parent) = first.parent() {
                        dialog = dialog.set_directory(parent);
                    }
                    if let Some(second) = dialog.pick_file() {
                        self.load_media(first, Some(second));
                    } else {
                        self.status = "두 번째 렌즈 파일 선택을 취소했습니다".into();
                    }
                }
                JobResult::Loaded(project, telemetry, path, has_audio) => {
                    self.stop_manual_recording();
                    self.pending_calibration = None;
                    self.project = *project;
                    self.reset_workspace(ctx);
                    self.telemetry = telemetry;
                    self.project_path = path;
                    self.playhead = self.project.trim_start;
                    self.view = self.project.view_at(self.playhead);
                    self.preview_stabilization = self.project.stabilization_at(self.playhead);
                    self.preview_view = self.view;
                    self.dirty = false;
                    self.busy = None;
                    self.texture = None;
                    self.preview_source = None;
                    self.displayed_frame = None;
                    self.generation += 1;
                    self.audio_available = has_audio;
                    self.audio_exhausted = false;
                    if let Some(audio) = self.audio.as_mut() {
                        audio.stop();
                    }
                    self.audio_running = false;
                    self.history.clear();
                    self.future.clear();
                    self.preview_signature.clear();
                    self.status = match self.telemetry.camera {
                        CameraModel::Unknown => {
                            "영상을 열었습니다. 드래그로 구도를 조절하세요.".into()
                        }
                        camera => format!(
                            "Insta360 {camera:?}  ·  센서 데이터 {}개",
                            self.telemetry.samples.len()
                        ),
                    };
                }
                JobResult::Progress(v) => self.progress = v,
                JobResult::Exported(path) => {
                    self.busy = None;
                    self.status = format!("내보내기 완료 · {}", path.display());
                    self.workspace.exported = Some(path);
                }
                JobResult::Tracked(result) => {
                    self.busy = None;
                    if let (Some(first), Some(last)) =
                        (result.keyframes.first(), result.keyframes.last())
                    {
                        self.remember();
                        self.project
                            .keyframes
                            .retain(|k| k.time < first.time || k.time > last.time);
                    }
                    for key in result.keyframes {
                        self.project.set_keyframe(key.time, key.view);
                    }
                    self.status = format!(
                        "분석 완료 · 신뢰도 {:.0}%{}",
                        result.confidence * 100.,
                        result
                            .lost_at
                            .map(|t| format!(" · {t:.2}s에서 대상 유실"))
                            .unwrap_or_default()
                    );
                    self.view = self.project.view_at(self.playhead);
                    self.follow_keys = true;
                }
                JobResult::Error(e) => {
                    self.busy = None;
                    if self.cancel.load(Ordering::Acquire) {
                        self.status = "작업을 취소했습니다.".into();
                    } else {
                        self.error = Some(e);
                    }
                }
            }
        }
    }
    fn canvas(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(13, 16, 21))
                    .inner_margin(egui::Margin::symmetric(14, 9)),
            )
            .show(ctx, |ui| {
                let rect = self.preview_layout(ui);
                self.workspace_smoke_rect("output", rect);
                self.smoke_canvas_rect(rect);
                self.object_smoke_canvas(rect);
                let response = ui.interact(
                    rect,
                    ui.id().with("output_view"),
                    if !self.input_blocked() && self.texture.is_some() {
                        egui::Sense::click_and_drag()
                    } else {
                        egui::Sense::hover()
                    },
                );
                if let Some(texture) = &self.texture {
                    ui.painter().image(
                        texture.id(),
                        rect,
                        egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
                        Color32::WHITE,
                    );
                } else {
                    self.preview_placeholder(ui, rect);
                    return;
                }
                if self.workspace.grid {
                    workspace::guides(ui.painter(), rect);
                }
                if self.input_blocked() {
                    return;
                }
                if !self.selecting_target {
                    if response.dragged() {
                        ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
                    } else if response.hovered() {
                        ctx.set_cursor_icon(egui::CursorIcon::Grab);
                    }
                }
                let mut changed = false;
                if self.selecting_target && self.selecting_object {
                    if self.pending_object_selection.is_none()
                        && response.clicked()
                        && let Some(position) = response.interact_pointer_pos()
                    {
                        self.click_object_target([
                            (position.x - rect.left()) / rect.width(),
                            (position.y - rect.top()) / rect.height(),
                        ]);
                    }
                    if response.hovered() {
                        ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                    }
                } else if self.selecting_target {
                    match selection::update(&response, ctx, rect, &mut self.selection_start) {
                        selection::SelectionAction::Preview(selected) => {
                            ui.painter().rect_stroke(
                                selected,
                                2.,
                                egui::Stroke::new(2_f32, ACCENT),
                                egui::StrokeKind::Inside,
                            );
                        }
                        selection::SelectionAction::Complete(selected) => {
                            if let Err(error) = self.begin_selected_tracking(selected, rect) {
                                self.status = error.clone();
                                self.tracking_feedback = Some(error);
                            }
                        }
                        selection::SelectionAction::TooSmall => {
                            self.status =
                                "영역이 너무 작습니다. 대상의 무늬가 포함되도록 넓게 드래그하세요."
                                    .into();
                            self.tracking_feedback = Some(self.status.clone());
                        }
                        selection::SelectionAction::Cancelled => {
                            self.tracking_feedback =
                                Some("선택이 취소됐습니다 · 영역을 다시 드래그하세요".into());
                        }
                        selection::SelectionAction::None => {}
                    }
                } else if self.live_tracking.is_some()
                    && ctx.input(|input| input.modifiers.shift)
                    && (response.clicked() || response.dragged())
                {
                    if let Some(position) = response.interact_pointer_pos() {
                        self.set_tracking_position([
                            (position.x - rect.left()) / rect.width(),
                            (position.y - rect.top()) / rect.height(),
                        ]);
                    }
                } else if response.dragged() {
                    self.stop_live_tracking();
                    let delta = ctx.input(|i| i.pointer.delta());
                    self.view.yaw = (self.view.yaw
                        - delta.x as f64 * self.view.fov / rect.width() as f64
                        + 180.)
                        .rem_euclid(360.)
                        - 180.;
                    self.view.pitch = (self.view.pitch
                        + delta.y as f64 * self.view.fov / rect.width() as f64)
                        .clamp(-89., 89.);
                    changed = true;
                }
                if response.hovered() && self.busy.is_none() && !self.selecting_target {
                    let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
                    if scroll != 0. {
                        self.scroll_fov(scroll);
                    }
                }
                if changed {
                    self.follow_keys = false;
                }
                self.paint_object_target(ui, rect);
                self.paint_tracking_position(ui, rect);
            });
    }
}
impl eframe::App for Editor {
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        self.smoke_input(raw_input);
        self.object_smoke_input(raw_input);
        self.workspace_smoke_input(raw_input);
    }
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_messages(ctx);
        self.check_close(ctx);
        self.shortcuts(ctx);
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_tick).as_secs_f64();
        self.last_tick = now;
        if self.playing {
            if self.record_manual {
                self.follow_keys = false;
            }
            if self.audio_running {
                if let Some(position) = self.audio.as_ref().and_then(AudioPreview::position) {
                    self.playhead = position;
                }
            } else if !self.audio_available || self.audio.is_none() || self.audio_exhausted {
                self.playhead += elapsed.min(0.2);
            }
            if self.playhead >= self.project.trim_end {
                if self.object_pause.is_some() {
                    self.stop_lost_tracking_recording(ctx);
                } else {
                    let recorded = self.record_manual;
                    self.playhead = self.project.trim_end;
                    self.stop_manual_recording();
                    self.playing = false;
                    if recorded {
                        self.status =
                            "선택 구간 끝까지 녹화했습니다. 다시 재생하거나 내보내세요.".into();
                    }
                }
            }
            if self.follow_keys {
                self.view = self.project.view_at(self.playhead);
            }
        }
        if !self.record_manual && self.object_pause.is_none() {
            self.preview_stabilization = self.project.stabilization_at(self.playhead);
        }
        self.draw_workspace(ctx);
        self.capture_manual();
        if self.busy.is_none()
            && let Some(source) = &self.project.source
        {
            let preview_fps = source.fps.min(self.preview_fps);
            let mut request_time = if self.playing {
                self.project.trim_start
                    + ((self.playhead - self.project.trim_start).max(0.) * preview_fps).floor()
                        / preview_fps
            } else {
                self.playhead
            }
            .clamp(0., (source.duration - 0.001).max(0.));
            if self.live_tracking.is_some() {
                request_time = request_time.max(self.preview_time);
            }
            let request_view = if self.playing && self.follow_keys {
                self.project.view_at(request_time)
            } else {
                self.view
            };
            // Retained optical observations are save/validation evidence. They do
            // not affect rendering and must not be serialized every preview tick.
            let mut preview_project = self.project.clone();
            preview_project.calibration.measurement = None;
            preview_project.export.enhancement = Default::default();
            if self.record_manual || self.object_pause.is_some() {
                preview_project.stabilization = self.preview_stabilization;
                preview_project.stabilization_keyframes.clear();
            }
            let signature = format!(
                "{:.3}|{:?}|{}|{}|{:?}|{}|{:?}|{}|{}|{}",
                request_time,
                request_view,
                self.playing,
                preview_fps,
                self.live_tracking.as_ref().map(|active| active.id),
                self.recording_id,
                self.pending_object_selection
                    .as_ref()
                    .map(|pending| pending.id),
                serde_json::to_string(&preview_project).unwrap_or_default(),
                self.show_surround,
                self.composition_revision
            );
            if signature != self.preview_signature {
                let aspect = self.project.export.width as f64 / self.project.export.height as f64;
                let (w, h) = if aspect >= 1. {
                    (640, (640. / aspect).round() as u32)
                } else {
                    ((480. * aspect).round() as u32, 480)
                };
                let _ = self.preview_tx.send(PreviewRequest {
                    project: preview_project,
                    time: request_time,
                    view: request_view,
                    telemetry: self.telemetry.clone(),
                    width: w.max(2),
                    height: h.max(2),
                    playing: self.playing,
                    follow_keys: self.follow_keys,
                    generation: self.generation,
                    fps: preview_fps,
                    tracking: self.live_tracking.clone(),
                    recording: self.record_manual.then_some(self.recording_id),
                    object_click: self.pending_object_selection.clone(),
                    surround: self.show_surround,
                    tracking_position: self.tracking_position,
                    tracking_response: self.tracking_response,
                    composition_revision: self.composition_revision,
                    tracking_snapshot: self
                        .displayed_frame
                        .as_ref()
                        .filter(|frame| {
                            self.live_tracking.as_ref().is_some_and(|active| {
                                frame.framing.is_some_and(|framing| framing.id == active.id)
                            })
                        })
                        .cloned(),
                });
                self.preview_signature = signature;
            }
        }
        self.dialogs(ctx);
        self.sync_audio();
        self.smoke_tick(ctx);
        self.object_smoke_tick(ctx);
        self.workspace_smoke_tick(ctx);
        if self.history.len() > 80 {
            self.history.drain(..self.history.len() - 80);
        }
        ctx.request_repaint_after(Duration::from_millis(
            if self.playing || self.busy.is_some() {
                33
            } else {
                120
            },
        ));
    }
}
impl Drop for Editor {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(audio) = self.audio.as_mut() {
            audio.stop();
        }
        self.preview_shutdown.store(true, Ordering::Release);
        let abort = self
            .preview_abort
            .lock()
            .ok()
            .and_then(|handle| handle.clone());
        if let Some(abort) = abort {
            abort.cancel();
        }
        if let Some(worker) = self.preview_worker.take() {
            let _ = worker.join();
        }
    }
}
fn timecode(time: f64) -> String {
    let ms = (time.max(0.) * 1000.).round() as u64;
    format!("{:02}:{:02}.{:03}", ms / 60000, (ms / 1000) % 60, ms % 1000)
}

fn canonical_preview_time(time: f64, start: f64, fps: f64) -> f64 {
    let on_grid = start + ((time - start) * fps).round() / fps;
    if (on_grid - time).abs() < 1e-7 {
        on_grid
    } else {
        // An arbitrary paused seek is not a preview-grid frame.
        time
    }
}

#[cfg(test)]
mod tracking_loss_checkpoint_tests {
    use super::*;
    use gyro_reframe::editing::ManualRecorder;

    #[test]
    fn loss_restores_the_uncertain_path_and_future_edits_across_recording_segments() {
        let mut project = Project::default();
        let future = View {
            yaw: 90.,
            ..View::default()
        };
        project.set_keyframe(2.1, future);
        project.set_stabilization_keyframe(2.1, Stabilization::Lock);
        let mut recorder = ManualRecorder::default();
        recorder.capture_frame(&mut project, 2., View::default(), Stabilization::Off);
        let checkpoint = TrackingRecordingCheckpoint::capture(&project, 41);
        let confirmed_keys: Vec<_> = project
            .keyframes
            .iter()
            .map(|key| (key.time, key.view))
            .collect();
        let confirmed_modes = project.stabilization_keyframes.clone();
        recorder.capture_frame(&mut project, 2.3, View::default(), Stabilization::Off);
        assert!(!project.keyframes.iter().any(|key| key.time == 2.1));
        // Pausing closes one recorder; resuming opens another while the same
        // target is still uncertain. The checkpoint belongs to that target.
        let mut resumed = ManualRecorder::default();
        resumed.capture_frame(&mut project, 2.4, View::default(), Stabilization::Horizon);
        project.export.width = 1080;
        project.export.height = 1920;
        project.imu_offset_seconds = 0.012;
        assert!(checkpoint.restore(&mut project, 41));
        assert_eq!(
            project
                .keyframes
                .iter()
                .map(|key| (key.time, key.view))
                .collect::<Vec<_>>(),
            confirmed_keys
        );
        assert_eq!(project.stabilization_keyframes, confirmed_modes);
        assert_eq!(project.export.width, 1080);
        assert_eq!(project.export.height, 1920);
        assert_eq!(project.imu_offset_seconds, 0.012);
    }

    #[test]
    fn an_old_target_checkpoint_cannot_replace_the_new_targets_path() {
        let mut project = Project::default();
        let checkpoint = TrackingRecordingCheckpoint::capture(&project, 41);
        project.set_keyframe(
            3.,
            View {
                yaw: 90.,
                ..View::default()
            },
        );
        let changed: Vec<_> = project
            .keyframes
            .iter()
            .map(|key| (key.time, key.view))
            .collect();
        assert!(!checkpoint.restore(&mut project, 42));
        assert_eq!(
            project
                .keyframes
                .iter()
                .map(|key| (key.time, key.view))
                .collect::<Vec<_>>(),
            changed
        );
    }
}

#[cfg(test)]
mod preview_time_tests {
    use super::canonical_preview_time;
    use gyro_reframe::{editing::ManualRecorder, model::*};

    #[test]
    fn streamed_and_seeked_versions_of_one_frame_replace_the_same_state() {
        let fps = 24.;
        let seeked = 47. / fps;
        let streamed = (0..47).fold(0., |time, _| time + 1. / fps);
        assert!(streamed > seeked);
        let canonical = canonical_preview_time(streamed, 0., fps);
        assert_eq!(canonical, seeked);
        let mut project = Project::default();
        let mut recorder = ManualRecorder::default();
        recorder.capture_frame(
            &mut project,
            canonical,
            View::default(),
            Stabilization::Horizon,
        );
        let changed = View {
            yaw: 39.5,
            pitch: 3.,
            roll: 15.,
            fov: 50.,
        };
        recorder.capture_frame(&mut project, seeked, changed, Stabilization::Lock);
        assert_eq!(project.view_at(seeked), changed);
        assert_eq!(project.stabilization_at(seeked), Stabilization::Lock);
        assert_eq!(project.stabilization_keyframes.len(), 1);
        assert_eq!(canonical_preview_time(0.512345, 0., fps), 0.512345);
    }
}
