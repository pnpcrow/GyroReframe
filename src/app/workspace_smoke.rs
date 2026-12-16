//! Opt-in real keyboard/screenshot probe; never saves the input project.
use super::{Editor, egui, inspector::Tab};
use image::ImageEncoder;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    time::{Duration, Instant},
};

pub(super) struct Session {
    input: PathBuf,
    output: PathBuf,
    original: Vec<u8>,
    started: Instant,
    stage_started: Instant,
    stage: usize,
    sent: bool,
    stable: u8,
    last_frame: Option<u64>,
    pending: Vec<egui::Event>,
    capture: Option<(&'static str, Instant)>,
    screenshots: Vec<Value>,
    actions: Vec<Value>,
    help_before: Option<Value>,
    help_key: usize,
    trim_before: Option<Value>,
    step_origin: Option<f64>,
    step_target: Option<f64>,
    grid_initial: bool,
    portrait_set: bool,
    rects: HashMap<&'static str, (egui::Rect, u8, Instant)>,
    pointer: Option<PointerGesture>,
    draft_before: Option<Value>,
    draft_view: Option<gyro_reframe::model::View>,
    draft_time: Option<f64>,
    pointer_checks: Vec<Value>,
    landscape_set: bool,
    split_width_before: Option<f32>,
    output_width_before_focus: Option<f32>,
}

struct PointerGesture {
    origin: egui::Pos2,
    target: egui::Pos2,
    phase: u8,
}

fn pointer_button(position: egui::Pos2, pressed: bool) -> egui::Event {
    egui::Event::PointerButton {
        pos: position,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    }
}

fn key_events(key: egui::Key, modifiers: egui::Modifiers) -> Vec<egui::Event> {
    [true, false]
        .into_iter()
        .map(|pressed| egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed,
            repeat: false,
            modifiers,
        })
        .collect()
}

fn tab_name(editor: &Editor) -> &'static str {
    match &editor.tab {
        Tab::Frame => "frame",
        Tab::Track => "track",
        Tab::Optics => "optics",
        Tab::Export => "export",
    }
}

fn state(editor: &Editor) -> Value {
    json!({"tab":tab_name(editor),"focus":editor.workspace.focus,"help":editor.workspace.help,
        "grid":editor.workspace.grid,"split":editor.show_surround,"playing":editor.playing,
        "recording":editor.record_manual,"playhead":editor.playhead,"preview_time":editor.preview_time,
        "view":editor.view,"trim":[editor.project.trim_start,editor.project.trim_end],
        "has_texture":editor.texture.is_some(),"busy":editor.busy})
}

fn blocked_state(editor: &Editor) -> Value {
    json!({"project":editor.project,"playing":editor.playing,"recording":editor.record_manual,
        "playhead":editor.playhead,"view":editor.view})
}

impl Session {
    fn new(input: PathBuf, output: PathBuf, grid_initial: bool) -> anyhow::Result<Self> {
        let input = fs::canonicalize(input)?;
        anyhow::ensure!(
            input
                .extension()
                .is_some_and(|ext| ext.to_string_lossy().eq_ignore_ascii_case("gyro")),
            "workspace-smoke needs an input.gyro project"
        );
        anyhow::ensure!(
            fs::metadata(&input)?.len() <= 16 * 1024 * 1024,
            "Project exceeds 16 MiB"
        );
        let original = fs::read(&input)?;
        if let Some(parent) = output.parent().filter(|path| !path.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(&output)?;
        let output = fs::canonicalize(output)?;
        let now = Instant::now();
        Ok(Self {
            input,
            output,
            original,
            started: now,
            stage_started: now,
            stage: 0,
            sent: false,
            stable: 0,
            last_frame: None,
            pending: Vec::new(),
            capture: None,
            screenshots: Vec::new(),
            actions: Vec::new(),
            help_before: None,
            help_key: 0,
            trim_before: None,
            step_origin: None,
            step_target: None,
            grid_initial,
            portrait_set: false,
            rects: HashMap::new(),
            pointer: None,
            draft_before: None,
            draft_view: None,
            draft_time: None,
            pointer_checks: Vec::new(),
            landscape_set: false,
            split_width_before: None,
            output_width_before_focus: None,
        })
    }
    fn advance(&mut self) {
        self.stage += 1;
        self.sent = false;
        self.stable = 0;
        self.last_frame = None;
        self.stage_started = Instant::now();
    }
    fn key(&mut self, key: egui::Key, label: &str) {
        self.pending.extend(key_events(key, egui::Modifiers::NONE));
        self.actions
            .push(json!({"action":label,"key":format!("{key:?}")}));
        self.sent = true;
    }
    fn ready(&mut self, ctx: &egui::Context, condition: bool) -> bool {
        let frame = ctx.cumulative_frame_nr();
        if self.last_frame != Some(frame) {
            self.stable = if condition {
                self.stable.saturating_add(1)
            } else {
                0
            };
            self.last_frame = Some(frame);
        }
        condition && self.stable >= 3 && self.stage_started.elapsed() >= Duration::from_millis(150)
    }
    fn screenshot(&mut self, ctx: &egui::Context, name: &'static str) {
        self.capture = Some((name, Instant::now()));
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
    }
    fn rect(&self, id: &str, ctx: &egui::Context) -> Option<egui::Rect> {
        self.rects
            .get(id)
            .filter(|(rect, stable, seen)| {
                *stable >= 2
                    && seen.elapsed() < Duration::from_millis(600)
                    && rect.is_positive()
                    && ctx.content_rect().contains_rect(rect.shrink(1.))
            })
            .map(|(rect, _, _)| *rect)
    }
    fn drag(&mut self, origin: egui::Pos2, target: egui::Pos2, label: &str) {
        self.pending.extend([
            egui::Event::PointerMoved(origin),
            pointer_button(origin, true),
        ]);
        self.pointer = Some(PointerGesture {
            origin,
            target,
            phase: 1,
        });
        self.sent = true;
        self.actions.push(
            json!({"action":label,"origin":[origin.x,origin.y],"target":[target.x,target.y]}),
        );
    }
}

impl Editor {
    pub(super) fn workspace_smoke_rect(&mut self, id: &'static str, rect: egui::Rect) {
        if let Some(probe) = self.workspace_smoke.as_mut() {
            let stable = probe.rects.get(id).map_or(0, |(old, count, _)| {
                if old.min.distance(rect.min) < 0.5 && old.max.distance(rect.max) < 0.5 {
                    count.saturating_add(1)
                } else {
                    0
                }
            });
            probe.rects.insert(id, (rect, stable, Instant::now()));
        }
    }
    pub fn enable_workspace_smoke(
        &mut self,
        input: PathBuf,
        output: PathBuf,
    ) -> anyhow::Result<()> {
        self.smoke = None;
        self.object_smoke = None;
        self.volume = 0.;
        self.workspace_smoke = Some(Session::new(input, output, self.workspace.grid)?);
        Ok(())
    }
    pub(super) fn workspace_smoke_input(&mut self, input: &mut egui::RawInput) {
        let Some(probe) = self.workspace_smoke.as_mut() else {
            return;
        };
        input.focused = true;
        if let Some(viewport) = input.viewports.get_mut(&input.viewport_id) {
            viewport.focused = Some(true);
        }
        input.events.retain(|event| {
            !matches!(
                event,
                egui::Event::Key { .. }
                    | egui::Event::Text(_)
                    | egui::Event::PointerMoved(_)
                    | egui::Event::PointerButton { .. }
                    | egui::Event::PointerGone
                    | egui::Event::MouseMoved(_)
                    | egui::Event::WindowFocused(_)
                    | egui::Event::MouseWheel { .. }
            )
        });
        input.events.append(&mut probe.pending);
    }
    fn workspace_smoke_step(
        &mut self,
        probe: &mut Session,
        ctx: &egui::Context,
    ) -> anyhow::Result<bool> {
        anyhow::ensure!(
            probe.started.elapsed() < Duration::from_secs(120),
            "Workspace probe timed out at stage {}",
            probe.stage
        );
        if let Some(error) = &self.error {
            anyhow::bail!("Editor error: {error}");
        }
        if !probe.pending.is_empty() {
            return Ok(false);
        }
        if let Some(pointer) = probe.pointer.as_mut() {
            match pointer.phase {
                1 => probe.pending.push(egui::Event::PointerMoved(
                    pointer.origin.lerp(pointer.target, 0.5),
                )),
                2 => probe
                    .pending
                    .push(egui::Event::PointerMoved(pointer.target)),
                3 => probe.pending.push(pointer_button(pointer.target, false)),
                _ => {}
            }
            if pointer.phase < 4 {
                pointer.phase += 1;
                return Ok(false);
            }
            probe.pointer = None;
        }
        if let Some((name, requested)) = probe.capture {
            let screenshot = ctx.input(|input| {
                input.events.iter().find_map(|event| match event {
                    egui::Event::Screenshot { image, .. } => Some(image.clone()),
                    _ => None,
                })
            });
            if let Some(image) = screenshot {
                let bytes: Vec<u8> = image
                    .pixels
                    .iter()
                    .flat_map(|pixel| pixel.to_array())
                    .collect();
                let file = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(probe.output.join(format!("{name}.png")))?;
                image::codecs::png::PngEncoder::new(file).write_image(
                    &bytes,
                    image.size[0] as u32,
                    image.size[1] as u32,
                    image::ExtendedColorType::Rgba8,
                )?;
                probe.screenshots.push(json!({"name":name,"pixels":image.size,"pixels_per_point":ctx.pixels_per_point(),"state":state(self)}));
                probe.capture = None;
                probe.advance();
            } else {
                anyhow::ensure!(
                    requested.elapsed() < Duration::from_secs(8),
                    "Screenshot {name} did not arrive"
                );
            }
            return Ok(false);
        }
        let loaded =
            self.busy.is_none() && self.texture.is_some() && self.displayed_frame.is_some();
        match probe.stage {
            0 => {
                if probe.ready(ctx, self.project.source.is_none() && self.busy.is_none()) {
                    probe.screenshot(ctx, "welcome");
                }
            }
            1 => {
                if !probe.sent {
                    self.open_path(probe.input.clone());
                    probe.sent = true;
                }
                if probe.ready(ctx, loaded) {
                    probe.advance();
                }
            }
            2..=5 => {
                let (key, name) = match probe.stage {
                    2 => (egui::Key::Num1, "frame"),
                    3 => (egui::Key::Num2, "track"),
                    4 => (egui::Key::Num3, "optics"),
                    _ => (egui::Key::Num4, "export"),
                };
                if !probe.sent {
                    probe.key(key, name);
                }
                if loaded && probe.stage == 2 {
                    anyhow::ensure!(
                        self.follow_keys && !self.has_draft() && !self.dirty,
                        "Opening Frame tab must preserve the saved view"
                    );
                }
                if probe.ready(ctx, loaded && tab_name(self) == name) {
                    probe.screenshot(ctx, name);
                }
            }
            6 => {
                if !probe.sent {
                    probe.key(egui::Key::V, "split");
                }
                if probe.ready(
                    ctx,
                    loaded
                        && self.show_surround
                        && self
                            .displayed_frame
                            .as_ref()
                            .is_some_and(|frame| frame.surround.is_some())
                        && self.surround_texture.is_some(),
                ) {
                    probe.screenshot(ctx, "split");
                }
            }
            7 => {
                if !probe.sent {
                    probe.key(egui::Key::V, "single");
                }
                if probe.ready(ctx, !self.show_surround) {
                    probe.advance();
                }
            }
            8 => {
                if !probe.sent {
                    probe.output_width_before_focus = probe.rect("output", ctx).map(|r| r.width());
                    probe.key(egui::Key::F, "focus");
                }
                if probe.ready(ctx, self.workspace.focus && !self.show_surround) {
                    if let Some((before, after)) = probe
                        .output_width_before_focus
                        .zip(probe.rect("output", ctx))
                    {
                        anyhow::ensure!(
                            after.width() >= before - 1.,
                            "Enlarging the output shrank the picture"
                        );
                        probe.pointer_checks.push(json!({"check":"focus_output_size","before_width":before,"after_width":after.width(),"ok":true}));
                    }
                    probe.screenshot(ctx, "focus");
                }
            }
            9 => {
                if !probe.sent {
                    probe.key(egui::Key::F, "unfocus");
                }
                if probe.ready(ctx, !self.workspace.focus) {
                    probe.advance();
                }
            }
            10 => {
                if !probe.sent {
                    probe.key(egui::Key::G, "grid");
                }
                if probe.ready(ctx, self.workspace.grid != probe.grid_initial) {
                    probe.screenshot(ctx, "grid");
                }
            }
            11 => {
                if !probe.sent {
                    probe.key(egui::Key::F1, "help");
                }
                if probe.ready(ctx, self.workspace.help) {
                    probe.screenshot(ctx, "help");
                }
            }
            12 => {
                let keys = [
                    egui::Key::Space,
                    egui::Key::R,
                    egui::Key::ArrowRight,
                    egui::Key::I,
                ];
                if !probe.sent {
                    probe.help_before = Some(blocked_state(self));
                    probe
                        .pending
                        .extend(key_events(keys[0], egui::Modifiers::NONE));
                    probe
                        .actions
                        .push(json!({"action":"help_blocks_key","key":format!("{:?}",keys[0])}));
                    probe.sent = true;
                }
                if probe.ready(ctx, true) {
                    anyhow::ensure!(
                        self.workspace.help && Some(blocked_state(self)) == probe.help_before,
                        "Help did not block playback/record/step/trim"
                    );
                    if probe.help_key + 1 < keys.len() {
                        probe.help_key += 1;
                        probe
                            .pending
                            .extend(key_events(keys[probe.help_key], egui::Modifiers::NONE));
                        probe.actions.push(json!({"action":"help_blocks_key","key":format!("{:?}",keys[probe.help_key])}));
                        probe.stable = 0;
                        probe.last_frame = None;
                        probe.stage_started = Instant::now();
                    } else {
                        probe.screenshot(ctx, "help-blocked");
                    }
                }
            }
            13 => {
                if !probe.sent {
                    probe.key(egui::Key::Escape, "close_help");
                }
                if probe.ready(ctx, !self.workspace.help) {
                    probe.advance();
                }
            }
            14 => {
                if !probe.sent {
                    probe.trim_before = Some(serde_json::to_value(&self.project)?);
                    probe.step_origin = Some(self.playhead);
                    let fps = self.project.source.as_ref().unwrap().fps;
                    probe.step_target = Some(((self.playhead * fps + 1e-7).floor() + 1.) / fps);
                    probe.key(egui::Key::ArrowRight, "frame_step");
                }
                if probe.ready(
                    ctx,
                    loaded
                        && probe.step_target.is_some_and(|time| {
                            (self.playhead - time).abs() < 1e-6
                                && (self.preview_time - time).abs() < 1e-6
                        }),
                ) {
                    probe.advance();
                }
            }
            15 => {
                if !probe.sent {
                    probe.key(egui::Key::I, "trim_in");
                }
                if probe.ready(
                    ctx,
                    probe
                        .step_target
                        .is_some_and(|time| (self.project.trim_start - time).abs() < 1e-6)
                        && self.dirty,
                ) {
                    probe.advance();
                }
            }
            16 => {
                if !probe.sent {
                    let modifiers = egui::Modifiers {
                        ctrl: true,
                        command: true,
                        ..Default::default()
                    };
                    probe.pending.extend(key_events(egui::Key::Z, modifiers));
                    probe
                        .actions
                        .push(json!({"action":"undo_trim","keys":["Ctrl+Z"]}));
                    probe.sent = true;
                }
                if probe.ready(
                    ctx,
                    Some(serde_json::to_value(&self.project)?) == probe.trim_before,
                ) {
                    probe.screenshot(ctx, "keyboard");
                }
            }
            17 => {
                if !probe.sent {
                    probe.key(egui::Key::Num1, "portrait_frame_tab");
                }
                if tab_name(self) == "frame" && !probe.portrait_set {
                    self.project.export.width = 1080;
                    self.project.export.height = 1920;
                    self.preview_signature.clear();
                    self.generation += 1;
                    probe.portrait_set = true;
                    probe.stable = 0;
                }
                let portrait = self.displayed_frame.as_ref().is_some_and(|frame| {
                    (f64::from(frame.picture.width) / f64::from(frame.picture.height) - 9. / 16.)
                        .abs()
                        < 0.005
                });
                if probe.ready(ctx, loaded && portrait) {
                    probe.screenshot(ctx, "portrait");
                }
            }
            18 => {
                if !probe.sent
                    && let Some(rect) = probe.rect("output", ctx)
                {
                    probe.draft_before = Some(serde_json::to_value(&self.project)?);
                    let origin = rect.center();
                    let target = origin
                        + egui::vec2(
                            (rect.width() * 0.12).clamp(12., 42.),
                            (rect.height() * 0.04).clamp(6., 18.),
                        );
                    probe.drag(origin, target, "draft_output_drag");
                }
                if probe.sent && probe.pointer.is_none() && probe.ready(ctx, self.has_draft()) {
                    anyhow::ensure!(
                        Some(serde_json::to_value(&self.project)?) == probe.draft_before,
                        "Preview drag committed camera keys before K"
                    );
                    probe.draft_view = Some(self.view);
                    probe.draft_time = Some(self.playhead);
                    probe.pointer_checks.push(json!({"check":"drag_creates_uncommitted_draft","ok":true,"view":self.view,"time":self.playhead}));
                    probe.advance();
                }
            }
            19 => {
                if !probe.sent {
                    let modifiers = egui::Modifiers {
                        ctrl: true,
                        command: true,
                        ..Default::default()
                    };
                    probe.pending.extend(key_events(egui::Key::S, modifiers));
                    probe
                        .actions
                        .push(json!({"action":"draft_save_intent","keys":["Ctrl+S"]}));
                    probe.sent = true;
                }
                if probe.ready(
                    ctx,
                    self.input_blocked()
                        && self.has_draft()
                        && !self.workspace.help
                        && self.busy.is_none(),
                ) {
                    anyhow::ensure!(
                        fs::read(&probe.input)? == probe.original,
                        "Draft save modified input project"
                    );
                    probe.pointer_checks.push(
                        json!({"check":"save_asks_about_draft_without_disk_write","ok":true}),
                    );
                    probe.screenshot(ctx, "draft");
                }
            }
            20 => {
                if !probe.sent {
                    probe.key(egui::Key::Escape, "cancel_draft_save");
                }
                if probe.ready(ctx, !self.input_blocked() && self.has_draft()) {
                    anyhow::ensure!(
                        Some(serde_json::to_value(&self.project)?) == probe.draft_before,
                        "Cancelling draft dialog changed project"
                    );
                    probe
                        .pointer_checks
                        .push(json!({"check":"escape_cancels_save_keeps_draft","ok":true}));
                    probe.advance();
                }
            }
            21 => {
                if !probe.sent {
                    probe.key(egui::Key::K, "commit_draft_key");
                }
                let committed =
                    probe
                        .draft_time
                        .zip(probe.draft_view)
                        .is_some_and(|(time, view)| {
                            self.project.keyframes.iter().any(|key| {
                                (key.time - time).abs() < 0.001
                                    && [
                                        key.view.yaw - view.yaw,
                                        key.view.pitch - view.pitch,
                                        key.view.roll - view.roll,
                                        key.view.fov - view.fov,
                                    ]
                                    .iter()
                                    .all(|value| value.abs() < 1e-6)
                            })
                        });
                if probe.ready(ctx, committed && !self.has_draft() && self.dirty) {
                    probe.pointer_checks.push(json!({"check":"K_commits_actual_draft_view","ok":true,"time":probe.draft_time}));
                    probe.screenshot(ctx, "committed");
                }
            }
            22 => {
                if !probe.sent
                    && let Some(rect) = probe.rect("keymenu", ctx)
                {
                    probe.drag(rect.center(), rect.center(), "open_keymenu");
                }
                if probe.sent
                    && probe.pointer.is_none()
                    && probe.ready(ctx, egui::Popup::is_any_open(ctx))
                {
                    probe.screenshot(ctx, "keymenu");
                }
            }
            23 => {
                if !probe.sent {
                    probe.key(egui::Key::Escape, "close_keymenu");
                }
                if probe.ready(ctx, !egui::Popup::is_any_open(ctx)) {
                    probe.advance();
                }
            }
            24 => {
                if !probe.landscape_set {
                    self.project.export.width = 1920;
                    self.project.export.height = 1080;
                    self.preview_signature.clear();
                    self.generation += 1;
                    probe.landscape_set = true;
                    probe.stable = 0;
                }
                if !probe.sent {
                    probe.key(egui::Key::V, "split_for_resize");
                }
                let landscape = self.displayed_frame.as_ref().is_some_and(|frame| {
                    (f64::from(frame.picture.width) / f64::from(frame.picture.height) - 16. / 9.)
                        .abs()
                        < 0.01
                });
                if probe.ready(
                    ctx,
                    self.show_surround
                        && landscape
                        && probe.rect("splitter", ctx).is_some()
                        && probe.rect("output", ctx).is_some(),
                ) {
                    probe.advance();
                }
            }
            25 => {
                if !probe.sent
                    && let (Some(handle), Some(output)) =
                        (probe.rect("splitter", ctx), probe.rect("output", ctx))
                {
                    probe.split_width_before = Some(output.width());
                    probe.drag(
                        handle.center(),
                        handle.center() - egui::vec2(80., 0.),
                        "resize_splitter_left",
                    );
                }
                let wider = probe
                    .rect("output", ctx)
                    .zip(probe.split_width_before)
                    .is_some_and(|(rect, before)| rect.width() > before + 8.);
                if probe.sent && probe.pointer.is_none() && probe.ready(ctx, wider) {
                    probe.pointer_checks.push(json!({"check":"splitter_left_grows_output","ok":true,"before_width":probe.split_width_before,"after_width":probe.rect("output",ctx).map(|rect|rect.width())}));
                    probe.screenshot(ctx, "resized");
                }
            }
            _ => return Ok(true),
        }
        anyhow::ensure!(
            probe.stage_started.elapsed() < Duration::from_secs(30),
            "Workspace stage {} did not reach its expected state (sent={}, pointer_active={}): {}",
            probe.stage,
            probe.sent,
            probe.pointer.is_some(),
            state(self)
        );
        Ok(false)
    }
    pub(super) fn workspace_smoke_tick(&mut self, ctx: &egui::Context) {
        let Some(mut probe) = self.workspace_smoke.take() else {
            return;
        };
        let result = self.workspace_smoke_step(&mut probe, ctx);
        let error = match result {
            Ok(false) => {
                self.workspace_smoke = Some(probe);
                ctx.request_repaint();
                return;
            }
            Ok(true) => None,
            Err(error) => Some(format!("{error:#}")),
        };
        let unchanged = fs::read(&probe.input).is_ok_and(|bytes| bytes == probe.original);
        let report = json!({"ok":error.is_none()&&unchanged,"error":error,"input":probe.input,"input_bytes_unchanged":unchanged,
            "project_saved":false,"stage_reached":probe.stage,"actions":probe.actions,"screenshots":probe.screenshots,
            "keyboard_frame_step":[probe.step_origin,probe.step_target],"elapsed_seconds":probe.started.elapsed().as_secs_f64(),
            "pointer_checks":probe.pointer_checks,
            "method":"Hidden native egui viewport; real keyboard RawInput and Screenshot events. Initial project open uses Editor::open_path; portrait is an explicit ephemeral fixture change."});
        if let Err(error) = (|| -> anyhow::Result<()> {
            use std::io::Write;
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(probe.output.join("report.json"))?;
            file.write_all(&serde_json::to_vec_pretty(&report)?)?;
            Ok(())
        })() {
            eprintln!("Workspace report: {error:#}");
        }
        self.playing = false;
        self.stop_manual_recording();
        self.dirty = false;
        self.allow_close = true;
        self.pending_open = None;
        self.pending_close = false;
        self.error = None;
        self.sync_audio();
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }
}
