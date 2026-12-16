//! Compact playback desk and zoomable timeline; key editors are virtualized.
use super::*;

const MUTED: Color32 = Color32::from_rgb(162, 173, 188);
const TEXT: Color32 = Color32::from_rgb(235, 240, 246);
const ORANGE: Color32 = Color32::from_rgb(242, 186, 112);

#[derive(Clone, Copy, Debug, PartialEq)]
enum SelectedKey {
    Camera(f64),
    Mode(f64),
}

#[derive(Clone, Copy)]
enum Draft {
    Camera {
        original: f64,
        time: f64,
        view: View,
    },
    Mode {
        original: f64,
        time: f64,
        mode: Stabilization,
    },
}

#[derive(Clone)]
pub(super) struct TimelineState {
    source: String,
    zoom: f64,
    center: f64,
    last_playhead: f64,
    previous_volume: f32,
    selected: Option<SelectedKey>,
    draft: Option<Draft>,
}

impl Default for TimelineState {
    fn default() -> Self {
        Self {
            source: String::new(),
            zoom: 1.,
            center: 0.,
            last_playhead: 0.,
            previous_volume: 1.,
            selected: None,
            draft: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Window {
    start: f64,
    end: f64,
}

impl Window {
    fn new(duration: f64, center: f64, zoom: f64, fps: f64) -> Self {
        let duration = duration.max(0.001);
        let span = (duration / zoom.clamp(1., 256.))
            .max((8. / fps.max(1.)).min(duration))
            .min(duration);
        let start = (center - span * 0.5).clamp(0., (duration - span).max(0.));
        Self {
            start,
            end: start + span,
        }
    }
    fn x(self, rect: egui::Rect, time: f64) -> f32 {
        rect.left() + ((time - self.start) / (self.end - self.start)) as f32 * rect.width()
    }
    fn time(self, rect: egui::Rect, x: f32) -> f64 {
        self.start
            + f64::from(((x - rect.left()) / rect.width()).clamp(0., 1.)) * (self.end - self.start)
    }
}

fn parse_timecode(text: &str) -> Option<f64> {
    let text = text.trim();
    let value = if let Some((m, s)) = text.split_once(':') {
        let mins = m.trim().parse::<u32>().ok()?;
        let secs = s.trim().parse::<f64>().ok()?;
        if !(0. ..60.).contains(&secs) {
            return None;
        }
        f64::from(mins) * 60. + secs
    } else {
        text.parse().ok()?
    };
    (value.is_finite() && value >= 0.).then_some(value)
}

fn frame_step(time: f64, duration: f64, fps: f64, forward: bool) -> f64 {
    if !time.is_finite() || !duration.is_finite() || duration <= 0. || !fps.is_finite() || fps <= 0.
    {
        return 0.;
    }
    let frame = time.max(0.) * fps;
    let next = if forward {
        (frame + 1e-7).floor() + 1.
    } else {
        (frame - 1e-7).ceil() - 1.
    };
    let last = (duration * fps - 1e-7).floor().max(0.);
    next.clamp(0., last) / fps
}

fn adjacent_key(project: &Project, time: f64, forward: bool) -> Option<f64> {
    let camera = if forward {
        project
            .keyframes
            .get(
                project
                    .keyframes
                    .partition_point(|key| key.time <= time + 1e-7),
            )
            .map(|key| key.time)
    } else {
        let index = project
            .keyframes
            .partition_point(|key| key.time < time - 1e-7);
        index
            .checked_sub(1)
            .map(|index| project.keyframes[index].time)
    };
    let mode = if forward {
        project
            .stabilization_keyframes
            .get(
                project
                    .stabilization_keyframes
                    .partition_point(|key| key.time <= time + 1e-7),
            )
            .map(|key| key.time)
    } else {
        let index = project
            .stabilization_keyframes
            .partition_point(|key| key.time < time - 1e-7);
        index
            .checked_sub(1)
            .map(|index| project.stabilization_keyframes[index].time)
    };
    match (camera, mode) {
        (Some(a), Some(b)) => Some(if forward { a.min(b) } else { a.max(b) }),
        (a, b) => a.or(b),
    }
}

fn tick_interval(span: f64, width: f32) -> f64 {
    let wanted = span / (f64::from(width) / 100.).max(1.);
    let scale = 10_f64.powf(wanted.max(1e-9).log10().floor());
    [1., 2., 5., 10.]
        .into_iter()
        .map(|step| step * scale)
        .find(|step| *step >= wanted)
        .unwrap_or(scale * 10.)
}

fn select_key(state: &mut TimelineState, project: &Project, key: SelectedKey) {
    state.selected = Some(key);
    state.draft = match key {
        SelectedKey::Camera(time) => {
            project
                .keyframes
                .iter()
                .find(|key| key.time == time)
                .map(|key| Draft::Camera {
                    original: time,
                    time,
                    view: key.view,
                })
        }
        SelectedKey::Mode(time) => project
            .stabilization_keyframes
            .iter()
            .find(|key| key.time == time)
            .map(|key| Draft::Mode {
                original: time,
                time,
                mode: key.mode,
            }),
    };
}

fn nearest_key(
    project: &Project,
    window: Window,
    rect: egui::Rect,
    position: egui::Pos2,
) -> Option<SelectedKey> {
    let time = window.time(rect, position.x);
    let mut nearest = None;
    let mut distance = 9_f32;
    let camera_y = rect.bottom() - 10.;
    let mode_y = rect.top() + rect.height() * 0.52;
    let camera_index = project.keyframes.partition_point(|key| key.time < time);
    let mode_index = project
        .stabilization_keyframes
        .partition_point(|key| key.time < time);
    for index in [camera_index.checked_sub(1), Some(camera_index)]
        .into_iter()
        .flatten()
    {
        if let Some(key) = project.keyframes.get(index) {
            let d = position.distance(egui::pos2(window.x(rect, key.time), camera_y));
            if d < distance {
                distance = d;
                nearest = Some(SelectedKey::Camera(key.time));
            }
        }
    }
    for index in [mode_index.checked_sub(1), Some(mode_index)]
        .into_iter()
        .flatten()
    {
        if let Some(key) = project.stabilization_keyframes.get(index) {
            let d = position.distance(egui::pos2(window.x(rect, key.time), mode_y));
            if d < distance {
                distance = d;
                nearest = Some(SelectedKey::Mode(key.time));
            }
        }
    }
    nearest
}

enum KeyAction {
    Seek(f64),
    Apply(Draft),
    Delete(SelectedKey),
}

fn edited_project(project: &Project, draft: Draft) -> anyhow::Result<(Project, SelectedKey)> {
    let mut proposed = project.clone();
    let selected = match draft {
        Draft::Camera {
            original,
            time,
            view,
        } => {
            let index = proposed
                .keyframes
                .iter()
                .position(|key| key.time == original)
                .ok_or_else(|| anyhow::anyhow!("선택한 키가 바뀌었습니다. 다시 선택하세요."))?;
            if proposed
                .keyframes
                .iter()
                .any(|key| key.time == time && key.time != original)
            {
                anyhow::bail!("이 시각에 다른 카메라 키가 있습니다. 다른 시각을 선택하세요.");
            }
            let key = &mut proposed.keyframes[index];
            if key.view != view {
                key.smooth_follow = false;
            }
            key.time = time;
            key.view = view;
            proposed.keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
            SelectedKey::Camera(time)
        }
        Draft::Mode {
            original,
            time,
            mode,
        } => {
            if !proposed
                .stabilization_keyframes
                .iter()
                .any(|key| key.time == original)
            {
                anyhow::bail!("선택한 수평 보정 키가 바뀌었습니다. 다시 선택하세요.");
            }
            if proposed
                .stabilization_keyframes
                .iter()
                .any(|key| key.time == time && key.time != original)
            {
                anyhow::bail!("이 시각에 다른 수평 보정 키가 있습니다. 다른 시각을 선택하세요.");
            }
            proposed
                .stabilization_keyframes
                .retain(|key| key.time != original);
            proposed.set_stabilization_keyframe(time, mode);
            SelectedKey::Mode(time)
        }
    };
    proposed.validate()?;
    Ok((proposed, selected))
}

fn key_editor(
    ui: &mut egui::Ui,
    project: &Project,
    state: &mut TimelineState,
    duration: f64,
) -> Option<KeyAction> {
    let mut action = None;
    ui.set_width(306.);
    ui.spacing_mut().item_spacing.y = 4.;
    ui.spacing_mut().interact_size.y = 25.;
    if let Some(draft) = state.draft.as_mut() {
        let (time, original) = match draft {
            Draft::Camera { time, original, .. } | Draft::Mode { time, original, .. } => {
                (time, *original)
            }
        };
        ui.label(RichText::new("선택한 키프레임").strong());
        ui.add(
            egui::DragValue::new(time)
                .range(0. ..=duration)
                .speed(0.01)
                .custom_formatter(|value, _| timecode(value))
                .custom_parser(parse_timecode)
                .prefix("시각 "),
        );
        match draft {
            Draft::Camera { view, .. } => {
                for (value, label, range) in [
                    (&mut view.yaw, "방향", -180. ..=180.),
                    (&mut view.pitch, "상하", -90. ..=90.),
                    (&mut view.roll, "회전", -180. ..=180.),
                    (&mut view.fov, "화각", 10. ..=170.),
                ] {
                    ui.add(egui::Slider::new(value, range).text(label).suffix("°"));
                }
            }
            Draft::Mode { mode, .. } => {
                ui.horizontal(|ui| {
                    ui.selectable_value(mode, Stabilization::Off, "끄기");
                    ui.selectable_value(mode, Stabilization::Lock, "방향 고정");
                    ui.selectable_value(mode, Stabilization::Horizon, "수평 유지");
                });
            }
        }
        ui.horizontal(|ui| {
            if ui.button("이동").clicked() {
                action = Some(KeyAction::Seek(original));
                ui.close();
            }
            if ui.button("변경 적용").clicked() {
                action = Some(KeyAction::Apply(*draft));
                ui.close();
            }
            if ui
                .add(IconButton::new(Icon::Close, "삭제").small())
                .clicked()
            {
                action = state.selected.map(KeyAction::Delete);
                ui.close();
            }
        });
        ui.separator();
    }
    ui.label(format!(
        "카메라 {}개 · 수평 보정 {}개",
        project.keyframes.len(),
        project.stabilization_keyframes.len()
    ));
    let row_height = 25.;
    let short = ui.ctx().content_rect().height() < 740.;
    egui::ScrollArea::vertical()
        .max_height(if short { 87. } else { 174. })
        .show_rows(ui, row_height, project.keyframes.len(), |ui, rows| {
            for index in rows {
                let key = &project.keyframes[index];
                if ui
                    .selectable_label(
                        state.selected == Some(SelectedKey::Camera(key.time)),
                        format!(
                            "{}   방향 {:.1}° · 화각 {:.0}°",
                            timecode(key.time),
                            key.view.yaw,
                            key.view.fov
                        ),
                    )
                    .clicked()
                {
                    select_key(state, project, SelectedKey::Camera(key.time));
                }
            }
        });
    ui.collapsing("수평 보정 키", |ui| {
        egui::ScrollArea::vertical()
            .id_salt("timeline-mode-list")
            .max_height(if short { 56. } else { 106. })
            .show_rows(
                ui,
                row_height,
                project.stabilization_keyframes.len(),
                |ui, rows| {
                    for index in rows {
                        let key = &project.stabilization_keyframes[index];
                        if ui
                            .selectable_label(
                                state.selected == Some(SelectedKey::Mode(key.time)),
                                format!(
                                    "{}   {}",
                                    timecode(key.time),
                                    match key.mode {
                                        Stabilization::Lock => "방향 고정",
                                        Stabilization::Off => "끄기",
                                        Stabilization::Horizon => "수평 유지",
                                    }
                                ),
                            )
                            .clicked()
                        {
                            select_key(state, project, SelectedKey::Mode(key.time));
                        }
                    }
                },
            );
    });
    action
}

impl Editor {
    fn timeline_seek(&mut self, time: f64) {
        let Some(source) = &self.project.source else {
            return;
        };
        if self.busy.is_some() || !time.is_finite() {
            return;
        }
        // Seeking infinitesimally before container duration can be after the
        // final video PTS. Use the last native-frame position instead.
        let maximum = frame_step(source.duration, source.duration, source.fps, true);
        self.stop_manual_recording();
        self.playing = false;
        self.playhead = time.clamp(0., maximum);
        self.status = format!("재생 위치  {}", timecode(self.playhead));
        self.view = self.project.view_at(self.playhead);
        self.preview_stabilization = self.project.stabilization_at(self.playhead);
        self.follow_keys = true;
        self.generation = self.generation.wrapping_add(1);
        self.preview_signature.clear();
        self.last_tick = Instant::now();
    }

    pub(super) fn step_frame(&mut self, forward: bool) {
        let Some(source) = &self.project.source else {
            return;
        };
        if self.busy.is_some() {
            return;
        }
        let time = if self.playing && self.displayed_frame.is_some() {
            self.preview_time
        } else {
            self.playhead
        };
        let next = frame_step(time, source.duration, source.fps, forward);
        self.timeline_seek(next);
    }

    pub(super) fn mark_trim(&mut self, start: bool) {
        let Some(source) = &self.project.source else {
            return;
        };
        if self.busy.is_some() {
            return;
        }
        let (duration, fps) = (source.duration, source.fps);
        let minimum = (1. / fps.max(1.)).min(duration);
        let time = if self.playing && self.displayed_frame.is_some() {
            self.preview_time
        } else {
            self.playhead
        };
        let (a, b) = if start {
            (
                time.clamp(0., (self.project.trim_end - minimum).max(0.)),
                self.project.trim_end,
            )
        } else {
            (
                self.project.trim_start,
                time.clamp((self.project.trim_start + minimum).min(duration), duration),
            )
        };
        self.timeline_set_trim(a, b);
    }

    fn timeline_set_trim(&mut self, start: f64, end: f64) {
        if self.busy.is_some()
            || self.project.source.is_none()
            || (self.project.trim_start == start && self.project.trim_end == end)
        {
            return;
        }
        self.stop_manual_recording();
        self.playing = false;
        self.remember();
        self.project.trim_start = start;
        self.project.trim_end = end;
        self.status = format!("출력 구간  {} – {}", timecode(start), timecode(end));
        self.preview_signature.clear();
    }

    fn timeline_key_action(&mut self, action: KeyAction, state: &mut TimelineState) {
        match action {
            KeyAction::Seek(time) => self.timeline_seek(time),
            KeyAction::Delete(key) => {
                self.stop_manual_recording();
                self.playing = false;
                self.remember();
                match key {
                    SelectedKey::Camera(time) => {
                        self.project.keyframes.retain(|key| key.time != time)
                    }
                    SelectedKey::Mode(time) => self
                        .project
                        .stabilization_keyframes
                        .retain(|key| key.time != time),
                }
                state.selected = None;
                state.draft = None;
                self.status = "키프레임을 삭제했습니다.".into();
                self.timeline_seek(self.playhead);
            }
            KeyAction::Apply(draft) => {
                let time = match draft {
                    Draft::Camera { time, .. } | Draft::Mode { time, .. } => time,
                };
                if !time.is_finite() {
                    return;
                }
                self.stop_manual_recording();
                self.playing = false;
                // Close recording before cloning the edited path, so its final
                // displayed-frame anchor is not lost when the draft is applied.
                let (proposed, selected) = match edited_project(&self.project, draft) {
                    Ok(proposed) => proposed,
                    Err(error) => {
                        self.error = Some(error.to_string());
                        return;
                    }
                };
                self.remember();
                // Only edit camera/mode keys; unrelated output/profile settings survive.
                self.project.keyframes = proposed.keyframes;
                self.project.stabilization_keyframes = proposed.stabilization_keyframes;
                select_key(state, &self.project, selected);
                self.timeline_seek(time);
                self.status = "키프레임을 수정했습니다.".into();
            }
        }
    }

    pub(super) fn timeline(&mut self, ctx: &egui::Context) {
        let id = egui::Id::new("editor-timeline-state");
        let mut state = ctx.data_mut(|data| data.get_temp::<TimelineState>(id).unwrap_or_default());
        let duration = self
            .project
            .source
            .as_ref()
            .map_or(10., |source| source.duration);
        let fps = self
            .project
            .source
            .as_ref()
            .map_or(30., |source| source.fps);
        let identity = self
            .project
            .source
            .as_ref()
            .map_or_else(String::new, |source| {
                format!("{}|{}", source.path.display(), source.duration)
            });
        if state.source != identity {
            let span = (self.project.trim_end - self.project.trim_start).max(0.001);
            state = TimelineState {
                source: identity,
                zoom: (duration / (span * 1.16)).clamp(1., 256.),
                center: (self.project.trim_end + self.project.trim_start) * 0.5,
                ..Default::default()
            };
        }
        let short = ctx.content_rect().height() < 700.;
        let ready = self.project.source.is_some() && !self.input_blocked();
        let focus = self.workspace.focus;
        egui::TopBottomPanel::bottom("timeline")
            .exact_height(if focus {
                if short { 72. } else { 84. }
            } else if short {
                140.
            } else {
                166.
            })
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(23, 27, 34))
                    .inner_margin(egui::Margin::symmetric(12, if short { 5 } else { 8 })),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8., if short { 4. } else { 7. });
                ui.spacing_mut().interact_size.y = 28.;
                ui.visuals_mut().widgets.inactive.bg_fill = Color32::from_rgb(39, 45, 55);
                ui.visuals_mut().override_text_color = Some(TEXT);
                self.transport_controls(ui, ready, duration, fps, &mut state);
                if !focus {
                    self.timeline_controls(ui, ready, duration, &mut state);
                }
                self.draw_ruler(ui, ready, duration, fps, &mut state);
                if focus {
                    return;
                }
                ui.horizontal(|ui| {
                    let performance = if self.texture.is_some() {
                        format!(
                            "{} · {:.0}ms · {}",
                            self.backend,
                            self.preview_ms,
                            timecode(self.preview_time)
                        )
                    } else {
                        String::new()
                    };
                    let reserve = if short { 170. } else { 220. };
                    ui.allocate_ui_with_layout(
                        Vec2::new(
                            ui.available_width() - reserve,
                            if short { 14. } else { 18. },
                        ),
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&self.status).size(11.).color(MUTED),
                                )
                                .truncate(),
                            )
                            .on_hover_text(&self.status);
                        },
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new(performance).size(10.).color(MUTED));
                    });
                });
            });
        ctx.data_mut(|data| data.insert_temp(id, state));
    }
    fn transport_controls(
        &mut self,
        ui: &mut egui::Ui,
        ready: bool,
        duration: f64,
        fps: f64,
        state: &mut TimelineState,
    ) {
        ui.horizontal(|ui| {
            ui.add_enabled_ui(ready, |ui| {
                if ui
                    .add(IconButton::new(
                        if self.playing {
                            Icon::Pause
                        } else {
                            Icon::Play
                        },
                        if self.playing {
                            "일시 정지"
                        } else {
                            "재생"
                        },
                    ))
                    .on_hover_text("Space · 재생 / 일시 정지")
                    .clicked()
                {
                    self.toggle_playback();
                }
                let recording = self.record_manual || self.object_pause.is_some();
                if ui
                    .add_enabled(
                        !self.selecting_target,
                        IconButton::new(
                            if recording { Icon::Stop } else { Icon::Record },
                            if recording {
                                "녹화 중지"
                            } else {
                                "녹화 시작"
                            },
                        )
                        .selected(recording)
                        .fill(if recording {
                            Color32::from_rgb(158, 57, 65)
                        } else {
                            Color32::from_rgb(72, 38, 46)
                        }),
                    )
                    .on_hover_text("R · 앵글·회전·화각·수평 보정과 추적 움직임을 기록합니다")
                    .clicked()
                {
                    self.toggle_recording();
                }
                if ui
                    .add(IconButton::new(Icon::BackToStart, "구간 시작으로 이동").icon_only())
                    .clicked()
                {
                    self.timeline_seek(self.project.trim_start);
                }
                if ui
                    .button("−1F")
                    .on_hover_text("← · 원본 한 프레임 이전")
                    .clicked()
                {
                    self.step_frame(false);
                }
                if ui
                    .button("+1F")
                    .on_hover_text("→ · 원본 한 프레임 다음")
                    .clicked()
                {
                    self.step_frame(true);
                }
                ui.separator();
                let mut seek = self.playhead;
                let edit = ui.add(
                    egui::DragValue::new(&mut seek)
                        .range(0. ..=duration)
                        .speed(1. / fps.max(1.))
                        .custom_formatter(|value, _| timecode(value))
                        .custom_parser(parse_timecode),
                );
                if edit
                    .on_hover_text("클릭해 분:초.밀리초 또는 초 단위로 입력")
                    .changed()
                {
                    self.timeline_seek(seek);
                }
            });
            ui.label(
                RichText::new(format!(
                    "/ {}",
                    timecode(if self.project.source.is_some() {
                        duration
                    } else {
                        0.
                    })
                ))
                .monospace()
                .color(MUTED),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.audio.is_some() && self.audio_available {
                    let mut volume = self.volume;
                    if ui
                        .add_enabled(
                            ready,
                            egui::Button::new(if self.volume > 0. {
                                "소리 켜짐"
                            } else {
                                "음소거"
                            }),
                        )
                        .on_hover_text("미리보기 소리 켜기 / 끄기")
                        .clicked()
                    {
                        if volume > 0. {
                            state.previous_volume = volume;
                            volume = 0.;
                        } else {
                            volume = state.previous_volume;
                        }
                    }
                    if ui.available_width() > 205. {
                        ui.spacing_mut().slider_width = 78.;
                        ui.add_enabled(
                            ready,
                            egui::Slider::new(&mut volume, 0. ..=1.).show_value(false),
                        )
                        .on_hover_text(format!(
                            "미리보기 음량 {:.0}% · 출력 음량은 유지됩니다.",
                            volume * 100.
                        ));
                    }
                    if volume != self.volume {
                        self.volume = volume;
                        if let Some(audio) = self.audio.as_mut() {
                            audio.set_volume(volume);
                        }
                    }
                } else {
                    ui.label(RichText::new("오디오 없음").small().color(MUTED))
                        .on_hover_text(
                            self.audio_error
                                .as_deref()
                                .unwrap_or("원본에 오디오가 없습니다"),
                        );
                }
                if self.audio_buffering {
                    ui.spinner();
                    ui.label(RichText::new("버퍼링").small().color(MUTED));
                }
            });
        });
    }
    fn timeline_controls(
        &mut self,
        ui: &mut egui::Ui,
        ready: bool,
        duration: f64,
        state: &mut TimelineState,
    ) {
        ui.horizontal(|ui| {
            ui.add_enabled_ui(ready, |ui| {
                if ui
                    .button("시작 I")
                    .on_hover_text("현재 위치를 구간 시작으로")
                    .clicked()
                {
                    self.mark_trim(true);
                }
                if ui
                    .button("끝 O")
                    .on_hover_text("현재 위치를 구간 끝으로")
                    .clicked()
                {
                    self.mark_trim(false);
                }
                if ui
                    .small_button("전체")
                    .on_hover_text("원본 전체 구간으로 초기화")
                    .clicked()
                {
                    self.timeline_set_trim(0., duration);
                }
            });
            let range_label = if ui.ctx().content_rect().width() >= 1150. {
                format!(
                    "{} – {}  ·  {:.2}초",
                    timecode(self.project.trim_start),
                    timecode(self.project.trim_end),
                    self.project.trim_end - self.project.trim_start
                )
            } else {
                format!(
                    "선택 {:.2}초",
                    self.project.trim_end - self.project.trim_start
                )
            };
            ui.label(RichText::new(range_label).small().color(MUTED))
                .on_hover_text(format!(
                    "{} – {}",
                    timecode(self.project.trim_start),
                    timecode(self.project.trim_end)
                ));
            ui.separator();
            let before = adjacent_key(&self.project, self.playhead, false);
            let after = adjacent_key(&self.project, self.playhead, true);
            if ui
                .add_enabled(ready && before.is_some(), egui::Button::new("이전 키"))
                .clicked()
            {
                self.timeline_seek(before.unwrap());
            }
            if ui
                .add_enabled(ready && after.is_some(), egui::Button::new("다음 키"))
                .clicked()
            {
                self.timeline_seek(after.unwrap());
            }
            let mut action = None;
            ui.add_enabled_ui(ready, |ui| {
                let menu = ui.button(format!("키 편집  {}", self.project.keyframes.len()));
                self.workspace_smoke_rect("keymenu", menu.rect);
                if menu.clicked() {
                    let nearest = self.project.keyframes.iter().min_by(|a, b| {
                        (a.time - self.playhead)
                            .abs()
                            .total_cmp(&(b.time - self.playhead).abs())
                    });
                    if let Some(key) = nearest
                        && (key.time - self.playhead).abs() < 1e-6
                        && state.selected != Some(SelectedKey::Mode(self.playhead))
                    {
                        select_key(state, &self.project, SelectedKey::Camera(key.time));
                    }
                }
                egui::Popup::menu(&menu)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        action = key_editor(ui, &self.project, state, duration);
                    });
            });
            if let Some(action) = action {
                self.timeline_key_action(action, state);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(ready, egui::Button::new("선택 맞춤"))
                    .clicked()
                {
                    state.zoom = (duration / (self.project.trim_end - self.project.trim_start))
                        .clamp(1., 256.);
                    state.center = (self.project.trim_start + self.project.trim_end) * 0.5;
                }
                if ui
                    .add_enabled(ready, egui::Button::new("전체 보기"))
                    .clicked()
                {
                    state.zoom = 1.;
                    state.center = duration * 0.5;
                }
                if ui
                    .add_enabled(ready, egui::Button::new("+"))
                    .on_hover_text("타임라인 확대 · 휠로도 확대")
                    .clicked()
                {
                    state.zoom = (state.zoom * 2.).min(256.);
                    state.center = self.playhead;
                }
                if ui
                    .add_enabled(ready, egui::Button::new("−"))
                    .on_hover_text("타임라인 축소")
                    .clicked()
                {
                    state.zoom = (state.zoom / 2.).max(1.);
                    state.center = self.playhead;
                }
            });
        });
    }
    fn draw_ruler(
        &mut self,
        ui: &mut egui::Ui,
        ready: bool,
        duration: f64,
        fps: f64,
        state: &mut TimelineState,
    ) {
        let focus = self.workspace.focus;
        let short = ui.ctx().content_rect().height() < 700.;
        let mut window = Window::new(duration, state.center, state.zoom, fps);
        if (self.playing || state.last_playhead != self.playhead)
            && (self.playhead < window.start || self.playhead > window.end)
        {
            state.center = self.playhead;
            window = Window::new(duration, state.center, state.zoom, fps);
        }
        state.last_playhead = self.playhead;
        let (rect, response) = ui.allocate_exact_size(
            Vec2::new(
                ui.available_width(),
                if focus {
                    30.
                } else if short {
                    40.
                } else {
                    52.
                },
            ),
            if ready {
                egui::Sense::click_and_drag()
            } else {
                egui::Sense::hover()
            },
        );
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 5., Color32::from_rgb(15, 18, 24));
        let x = |time: f64| window.x(rect, time).clamp(rect.left(), rect.right());
        let trim = egui::Rect::from_min_max(
            egui::pos2(x(self.project.trim_start), rect.top() + 18.),
            egui::pos2(x(self.project.trim_end), rect.bottom()),
        );
        if self.project.source.is_some() && trim.width() > 0. {
            painter.rect_filled(trim, 2., Color32::from_rgb(29, 55, 53));
        }
        let interval = tick_interval(window.end - window.start, rect.width());
        let mut tick = (window.start / interval).ceil() * interval;
        while tick <= window.end + interval * 1e-5 {
            let px = x(tick);
            painter.line_segment(
                [
                    egui::pos2(px, rect.top() + 17.),
                    egui::pos2(px, rect.bottom()),
                ],
                egui::Stroke::new(1_f32, Color32::from_rgb(39, 45, 55)),
            );
            if px < rect.right() - 65. {
                painter.text(
                    egui::pos2(px + 4., rect.top() + 2.),
                    egui::Align2::LEFT_TOP,
                    timecode(tick),
                    egui::FontId::monospace(10.),
                    MUTED,
                );
            }
            tick += interval;
        }
        // At most one marker per pixel per lane, even for recorded paths
        // with tens of thousands of keys. No per-key widgets or clones.
        let bins = rect.width().ceil().max(1.) as usize;
        let mut occupied = vec![false; bins];
        let first = self
            .project
            .keyframes
            .partition_point(|key| key.time < window.start);
        for key in self.project.keyframes[first..]
            .iter()
            .take_while(|key| key.time <= window.end)
        {
            let px = x(key.time);
            let bin = ((px - rect.left()) as usize).min(bins - 1);
            if occupied[bin] {
                continue;
            }
            occupied[bin] = true;
            painter.circle_filled(egui::pos2(px, rect.bottom() - 10.), 2.5, ACCENT);
        }
        occupied.fill(false);
        let first = self
            .project
            .stabilization_keyframes
            .partition_point(|key| key.time < window.start);
        for key in self.project.stabilization_keyframes[first..]
            .iter()
            .take_while(|key| key.time <= window.end)
        {
            let px = x(key.time);
            let bin = ((px - rect.left()) as usize).min(bins - 1);
            if occupied[bin] {
                continue;
            }
            occupied[bin] = true;
            painter.rect_filled(
                egui::Rect::from_center_size(
                    egui::pos2(px, rect.top() + rect.height() * 0.52),
                    Vec2::splat(4.),
                ),
                1.,
                ORANGE,
            );
        }
        if let Some(key) = state.selected {
            let (time, y, color) = match key {
                SelectedKey::Camera(time) => (time, rect.bottom() - 10., ACCENT),
                SelectedKey::Mode(time) => (time, rect.top() + rect.height() * 0.52, ORANGE),
            };
            if (window.start..=window.end).contains(&time) {
                painter.circle_stroke(
                    egui::pos2(x(time), y),
                    5.,
                    egui::Stroke::new(1.5_f32, color),
                );
            }
        }
        for (time, label) in [(self.project.trim_start, "I"), (self.project.trim_end, "O")] {
            if (window.start..=window.end).contains(&time) {
                let px = x(time);
                painter.line_segment(
                    [
                        egui::pos2(px, rect.top() + 17.),
                        egui::pos2(px, rect.bottom()),
                    ],
                    egui::Stroke::new(1_f32, ACCENT),
                );
                painter.text(
                    egui::pos2(px + 3., rect.bottom() - 4.),
                    egui::Align2::LEFT_BOTTOM,
                    label,
                    egui::FontId::monospace(10.),
                    ACCENT,
                );
            }
        }
        if self.project.source.is_some() && (window.start..=window.end).contains(&self.playhead) {
            let px = x(self.playhead);
            painter.line_segment(
                [egui::pos2(px, rect.top()), egui::pos2(px, rect.bottom())],
                egui::Stroke::new(1.5_f32, TEXT),
            );
            painter.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(px - 4., rect.top()),
                    egui::pos2(px + 4., rect.top()),
                    egui::pos2(px, rect.top() + 5.),
                ],
                TEXT,
                egui::Stroke::NONE,
            ));
        }
        if ready
            && (response.clicked() || response.dragged())
            && let Some(position) = response.interact_pointer_pos()
        {
            let key = nearest_key(&self.project, window, rect, position);
            if response.clicked()
                && let Some(key) = key
            {
                select_key(state, &self.project, key);
            }
            let time = if response.clicked() {
                match key {
                    Some(SelectedKey::Camera(t) | SelectedKey::Mode(t)) => t,
                    None => window.time(rect, position.x),
                }
            } else {
                window.time(rect, position.x)
            };
            self.timeline_seek(time);
        }
        if ready && response.hovered() {
            let (scroll, shift, pointer) = ui.input(|i| {
                (
                    i.smooth_scroll_delta,
                    i.modifiers.shift,
                    i.pointer.hover_pos().unwrap_or(rect.center()),
                )
            });
            if scroll != Vec2::ZERO {
                let span = window.end - window.start;
                if shift || scroll.x.abs() > scroll.y.abs() {
                    let direction = if scroll.x.abs() > scroll.y.abs() {
                        scroll.x
                    } else {
                        scroll.y
                    };
                    state.center = ((window.start + window.end) * 0.5
                        - f64::from(direction) * 0.002 * span)
                        .clamp(span * 0.5, (duration - span * 0.5).max(span * 0.5));
                } else {
                    state.zoom = (state.zoom * (f64::from(scroll.y) * 0.01).exp()).clamp(1., 256.);
                    let adjusted = Window::new(duration, state.center, state.zoom, fps);
                    let anchor = window.time(rect, pointer.x);
                    state.center = anchor
                        + (0.5 - (anchor - window.start) / span) * (adjusted.end - adjusted.start);
                }
                ui.ctx().input_mut(|i| i.smooth_scroll_delta = Vec2::ZERO);
            }
        }
        if let Some(pos) = response.hover_pos() {
            let target = window.time(rect, pos.x);
            let text = match nearest_key(&self.project, window, rect, pos) {
                Some(SelectedKey::Camera(t)) => format!("{}  ·  카메라 키", timecode(t)),
                Some(SelectedKey::Mode(t)) => format!("{}  ·  수평 보정 키", timecode(t)),
                None => timecode(target),
            };
            painter.vline(
                pos.x,
                rect.y_range(),
                egui::Stroke::new(1_f32, Color32::from_white_alpha(100)),
            );
            response.on_hover_text_at_pointer(format!(
                "{text}\n휠로 확대·축소   ·   Shift + 휠로 이동"
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_positions_accept_seconds_and_timecodes_and_never_nonfinite_values() {
        for (text, target) in [
            ("79.5", 79.5),
            ("01:19.500", 79.5),
            ("121:02", 7262.),
            ("00:00.001", 0.001),
        ] {
            assert_eq!(parse_timecode(text), Some(target));
            assert_eq!(parse_timecode(&timecode(target)), Some(target));
        }
        for text in ["", "01:60", "-3", "NaN", "inf", "2:3:4", "1:-1"] {
            assert_eq!(parse_timecode(text), None);
        }
    }
    #[test]
    fn frame_steps_follow_native_ntsc_grid_and_do_not_skip_after_arbitrary_seek() {
        let fps = 60000. / 1001.;
        assert!((frame_step(30. / fps, 10., fps, true) - 31. / fps).abs() < 1e-12);
        assert!((frame_step(30. / fps, 10., fps, false) - 29. / fps).abs() < 1e-12);
        assert!((frame_step(30.4 / fps, 10., fps, true) - 31. / fps).abs() < 1e-12);
        assert!((frame_step(30.4 / fps, 10., fps, false) - 30. / fps).abs() < 1e-12);
        assert_eq!(frame_step(0., 10., fps, false), 0.);
        assert!(frame_step(10., 10., fps, true) < 10.);
    }

    #[test]
    fn previous_next_navigation_merges_camera_and_mode_keys_without_duplicate_stops() {
        let mut project = Project::default();
        project.set_keyframe(2., View::default());
        project.set_keyframe(4., View::default());
        project.set_stabilization_keyframe(1., Stabilization::Lock);
        project.set_stabilization_keyframe(2., Stabilization::Off);
        assert_eq!(adjacent_key(&project, 0., false), None);
        assert_eq!(adjacent_key(&project, 0., true), Some(1.));
        assert_eq!(adjacent_key(&project, 2., false), Some(1.));
        assert_eq!(adjacent_key(&project, 2., true), Some(4.));
        assert_eq!(adjacent_key(&project, 4., true), None);
    }

    #[test]
    fn zoomed_window_maps_edges_exactly_and_never_leaves_media_bounds() {
        let rect = egui::Rect::from_min_size(egui::pos2(12., 30.), Vec2::new(896., 52.));
        for center in [0., 30., 60.] {
            let window = Window::new(60., center, 8., 60.);
            assert!(window.start >= 0. && window.end <= 60.);
            assert!((window.time(rect, rect.left()) - window.start).abs() < 1e-12);
            assert!((window.time(rect, rect.right()) - window.end).abs() < 1e-12);
            assert_eq!(window.x(rect, window.start), rect.left());
            assert_eq!(window.x(rect, window.end), rect.right());
        }
    }

    #[test]
    fn dense_marker_hit_testing_selects_the_closest_key_in_its_own_lane() {
        let mut project = Project {
            keyframes: (0..20_000)
                .map(|index| Keyframe::new(index as f64 / 1000., View::default()))
                .collect(),
            ..Default::default()
        };
        project.set_stabilization_keyframe(10., Stabilization::Horizon);
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(900., 52.));
        let window = Window {
            start: 9.,
            end: 11.,
        };
        assert_eq!(
            nearest_key(
                &project,
                window,
                rect,
                egui::pos2(450., rect.top() + rect.height() * 0.52)
            ),
            Some(SelectedKey::Mode(10.))
        );
        assert_eq!(
            nearest_key(
                &project,
                window,
                rect,
                egui::pos2(450., rect.bottom() - 10.)
            ),
            Some(SelectedKey::Camera(10.))
        );
    }

    #[test]
    fn precise_key_edit_preserves_other_edits_and_rejects_timestamp_collisions() {
        let mut project = Project::default();
        let future = View {
            yaw: 47.,
            roll: 12.,
            fov: 60.,
            ..View::default()
        };
        project.set_keyframe(2., future);
        project.set_stabilization_keyframe(2., Stabilization::Horizon);
        let edited = View {
            yaw: -35.,
            ..View::default()
        };
        let (result, selection) = edited_project(
            &project,
            Draft::Camera {
                original: 0.,
                time: 1.,
                view: edited,
            },
        )
        .unwrap();
        assert_eq!(selection, SelectedKey::Camera(1.));
        assert_eq!(result.view_at(1.), edited);
        assert_eq!(result.view_at(2.), future);
        assert_eq!(
            result.stabilization_keyframes,
            project.stabilization_keyframes
        );
        assert!(
            edited_project(
                &project,
                Draft::Camera {
                    original: 0.,
                    time: 2.,
                    view: edited
                }
            )
            .is_err()
        );
        assert!(
            edited_project(
                &project,
                Draft::Camera {
                    original: 7.,
                    time: 1.,
                    view: edited
                }
            )
            .is_err()
        );
        assert!(
            edited_project(
                &project,
                Draft::Camera {
                    original: 0.,
                    time: 1.,
                    view: View {
                        pitch: 91.,
                        ..edited
                    }
                }
            )
            .is_err()
        );
        assert_eq!(project.view_at(2.), future);
    }
}
