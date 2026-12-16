//! Editor chrome and actions. All display preferences live outside the project.
use super::*;
use egui::{
    Align, Color32 as Color, FontId, Key, Layout, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, pos2,
    vec2,
};
use inspector::Tab;

mod dialogs;
#[cfg(test)]
mod tests;
mod welcome;

const PANEL: Color = Color::from_rgb(23, 27, 34);
const BASE: Color = Color::from_rgb(13, 16, 21);
const BORDER: Color = Color::from_rgb(48, 55, 66);
const TEXT: Color = Color::from_rgb(232, 238, 245);
const WARNING: Color = Color::from_rgb(250, 195, 119);

#[derive(Clone, Copy)]
pub(super) enum Intent {
    Save(bool),
    Export,
}

#[derive(Default)]
pub(super) struct Workspace {
    pub(super) focus: bool,
    pub(super) help: bool,
    pub(super) grid: bool,
    pub(super) exported: Option<PathBuf>,
    intent: Option<Intent>,
    split: Option<f32>,
}

pub(super) fn install_style(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = PANEL;
    visuals.window_fill = Color::from_rgb(29, 34, 43);
    visuals.extreme_bg_color = BASE;
    visuals.faint_bg_color = Color::from_rgb(31, 36, 45);
    visuals.window_stroke = Stroke::new(1_f32, BORDER);
    visuals.selection.bg_fill = Color::from_rgb(34, 82, 75);
    visuals.selection.stroke = Stroke::new(1_f32, ACCENT);
    visuals.weak_text_color = Some(MUTED);
    visuals.hyperlink_color = ACCENT;
    visuals.slider_trailing_fill = true;
    visuals.interact_cursor = Some(egui::CursorIcon::PointingHand);
    visuals.disabled_alpha = 0.45;
    let w = &mut visuals.widgets;
    w.noninteractive.fg_stroke.color = TEXT;
    w.noninteractive.bg_stroke = Stroke::new(1_f32, BORDER);
    w.noninteractive.bg_fill = PANEL;
    for (v, background, foreground) in [
        (&mut w.inactive, Color::from_rgb(39, 45, 55), TEXT),
        (&mut w.hovered, Color::from_rgb(54, 64, 78), Color::WHITE),
        (&mut w.active, Color::from_rgb(39, 84, 79), ACCENT),
        (&mut w.open, Color::from_rgb(38, 63, 65), ACCENT),
    ] {
        v.bg_fill = background;
        v.weak_bg_fill = background;
        v.fg_stroke.color = foreground;
        v.bg_stroke = Stroke::NONE;
        v.corner_radius = 5.into();
        v.expansion = 0.;
    }
    w.hovered.bg_stroke = Stroke::new(1_f32, Color::from_rgb(88, 108, 122));
    style.visuals = visuals;
    style.spacing.item_spacing = vec2(8., 7.);
    style.spacing.button_padding = vec2(9., 5.);
    style.spacing.interact_size.y = 28.;
    style.spacing.window_margin = egui::Margin::same(18);
    for (kind, size) in [
        (egui::TextStyle::Body, 14.),
        (egui::TextStyle::Button, 14.),
        (egui::TextStyle::Small, 12.),
        (egui::TextStyle::Heading, 20.),
    ] {
        style.text_styles.insert(kind, FontId::proportional(size));
    }
    ctx.set_style(style);
}

fn fit(bounds: Rect, aspect: f32) -> Rect {
    let w = bounds.width().min(bounds.height() * aspect).max(1.);
    Rect::from_center_size(bounds.center(), vec2(w, w / aspect))
}

pub(super) fn guides(p: &egui::Painter, r: Rect) {
    let p = p.with_clip_rect(r);
    for fraction in [1. / 3., 2. / 3.] {
        let pt = r.min + r.size() * fraction;
        for segment in [
            [pos2(pt.x, r.top()), pos2(pt.x, r.bottom())],
            [pos2(r.left(), pt.y), pos2(r.right(), pt.y)],
        ] {
            p.line_segment(segment, Stroke::new(2_f32, Color::from_black_alpha(85)));
            p.line_segment(segment, Stroke::new(1_f32, Color::from_white_alpha(165)));
        }
    }
    for d in [vec2(7., 0.), vec2(0., 7.)] {
        p.line_segment(
            [r.center() - d, r.center() + d],
            Stroke::new(1.4_f32, Color::WHITE),
        );
    }
}

fn different(a: View, b: View) -> bool {
    let arc = |x: f64, y: f64| ((x - y + 180.).rem_euclid(360.) - 180.).abs();
    arc(a.yaw, b.yaw) > 1e-5
        || (a.pitch - b.pitch).abs() > 1e-5
        || arc(a.roll, b.roll) > 1e-5
        || (a.fov - b.fov).abs() > 1e-5
}

fn button(ui: &mut Ui, icon: Icon, text: &str, compact: bool) -> egui::Response {
    let btn = IconButton::new(icon, text);
    if compact {
        ui.add(btn.icon_only())
    } else {
        ui.add(btn)
    }
}

impl Editor {
    pub(super) fn reset_workspace(&mut self, ctx: &egui::Context) {
        self.follow_keys = true;
        self.show_surround = false;
        self.surround_texture = None;
        self.workspace.focus = false;
        self.workspace.split = None;
        self.workspace.intent = None;
        self.workspace.exported = None;
        self.tracking_feedback = None;
        self.tab = if self.smoke.is_some() || self.object_smoke.is_some() {
            Tab::Track
        } else {
            Tab::Frame
        };
        ctx.data_mut(|d| {
            d.remove::<timeline::TimelineState>(egui::Id::new("editor-timeline-state"))
        });
    }

    pub(super) fn has_draft(&self) -> bool {
        self.project.source.is_some()
            && !self.record_manual
            && !self.follow_keys
            && self.live_tracking.is_none()
            && self.object_pause.is_none()
            && !self.selecting_target
            && different(self.view, self.project.view_at(self.playhead))
    }

    pub(super) fn add_camera_key(&mut self) {
        if self.busy.is_some()
            || self.project.source.is_none()
            || self.object_pause.is_some()
            || self.selecting_target
        {
            return;
        }
        if self.record_manual {
            self.status = "녹화 중에는 앵글이 자동으로 기록됩니다.".into();
            return;
        }
        self.remember();
        self.project.set_keyframe(self.playhead, self.view);
        self.follow_keys = true;
        self.status = format!("{}에 앵글을 기록했습니다.", timecode(self.playhead));
    }

    pub(super) fn scroll_fov(&mut self, scroll: f32) {
        self.view.fov = (self.view.fov - f64::from(scroll) * 0.12).clamp(10., 170.);
        self.follow_keys = false;
    }

    fn choose_file(&mut self, project_only: bool) {
        self.pause_for_dialog();
        let dlg = rfd::FileDialog::new();
        let dlg = if project_only {
            dlg.set_title("프로젝트 열기")
                .add_filter("GyroReframe", &["gyro"])
        } else {
            dlg.set_title("영상 또는 프로젝트 열기")
                .add_filter("영상 및 프로젝트", &["insv", "mp4", "mov", "mkv", "gyro"])
                .add_filter("GyroReframe", &["gyro"])
        };
        if let Some(path) = dlg.pick_file() {
            self.open_path(path);
        }
    }

    fn choose_tab(&mut self, tab: Tab) {
        self.workspace.focus = false;
        self.tab = tab;
    }

    fn toggle_surround(&mut self) {
        self.show_surround = !self.show_surround;
        self.preview_signature.clear();
    }

    fn cancel_selection(&mut self) {
        let resume = self.resume_after_selection;
        self.stop_live_tracking();
        self.playing = resume;
        self.status = "대상 선택을 취소했습니다.".into();
        self.last_tick = Instant::now();
    }

    pub(super) fn shortcuts(&mut self, ctx: &egui::Context) {
        if self.input_blocked() || ctx.wants_keyboard_input() || egui::Popup::is_any_open(ctx) {
            return;
        }
        let Some((key, command, shift)) =
            ctx.input(|input| input.events.iter().find_map(key_action))
        else {
            return;
        };
        if key == Key::F1 {
            self.open_help();
            return;
        }
        if command && key == Key::O {
            self.choose_file(false);
            return;
        }
        if self.project.source.is_none() {
            return;
        }
        if command {
            match key {
                Key::S => self.request_save(shift),
                Key::Z if !shift && !self.history.is_empty() => self.undo(),
                Key::Y | Key::Z if !self.future.is_empty() && (shift || key == Key::Y) => {
                    self.redo()
                }
                Key::E => self.choose_tab(Tab::Export),
                _ => {}
            }
        } else {
            match key {
                Key::Escape if self.selecting_target => self.cancel_selection(),
                Key::Escape if self.workspace.focus => self.workspace.focus = false,
                Key::Space => self.toggle_playback(),
                Key::R if !self.selecting_target => self.toggle_recording(),
                Key::K => self.add_camera_key(),
                Key::ArrowLeft | Key::ArrowRight => self.step_frame(key == Key::ArrowRight),
                Key::I | Key::O => self.mark_trim(key == Key::I),
                Key::Num1 => self.choose_tab(Tab::Frame),
                Key::Num2 => self.choose_tab(Tab::Track),
                Key::Num3 => self.choose_tab(Tab::Optics),
                Key::Num4 => self.choose_tab(Tab::Export),
                Key::G => self.workspace.grid = !self.workspace.grid,
                Key::F => self.workspace.focus = !self.workspace.focus,
                Key::V => self.toggle_surround(),
                _ => {}
            }
        }
    }

    pub(super) fn draw_workspace(&mut self, ctx: &egui::Context) {
        if !self.input_blocked()
            && let Some(path) =
                ctx.input(|i| i.raw.dropped_files.first().and_then(|f| f.path.clone()))
        {
            self.open_path(path);
        }
        if !self.workspace.focus {
            self.toolbar(ctx);
        }
        if self.project.source.is_some() {
            self.timeline(ctx);
            if !self.workspace.focus {
                self.inspector(ctx);
            }
            self.canvas(ctx);
        } else {
            self.welcome(ctx);
        }
        if !self.input_blocked() && ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            let r = ctx.content_rect();
            let p = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Tooltip,
                egui::Id::new("file_drop"),
            ));
            p.rect_filled(r, 0., Color::from_black_alpha(195));
            p.rect_stroke(
                r.shrink(16.),
                10.,
                Stroke::new(2_f32, ACCENT),
                StrokeKind::Inside,
            );
            p.text(
                r.center(),
                egui::Align2::CENTER_CENTER,
                "여기에 놓아 영상 또는 프로젝트 열기",
                FontId::proportional(24.),
                Color::WHITE,
            );
        }
    }

    fn toolbar(&mut self, ctx: &egui::Context) {
        let loaded = self.project.source.is_some();
        let compact = ctx.content_rect().width() < 1120.;
        egui::TopBottomPanel::top("toolbar")
            .exact_height(if ctx.content_rect().height() < 700. {
                48.
            } else {
                56.
            })
            .frame(
                egui::Frame::new()
                    .fill(PANEL)
                    .inner_margin(egui::Margin::symmetric(16, 0)),
            )
            .show(ctx, |ui| {
                if self.input_blocked() {
                    ui.disable();
                }
                ui.horizontal_centered(|ui| {
                    icons::app_mark(ui, 27., ACCENT);
                    ui.label(RichText::new("GyroReframe").size(18.).strong().color(TEXT));
                    if loaded {
                        ui.add_space(6.);
                        if button(ui, Icon::Open, "열기", compact)
                            .on_hover_text("영상 또는 프로젝트 열기  Ctrl+O")
                            .clicked()
                        {
                            self.choose_file(false);
                        }
                        if button(ui, Icon::Save, "저장", compact)
                            .on_hover_text("프로젝트 저장  Ctrl+S")
                            .clicked()
                        {
                            self.request_save(false);
                        }
                        if ui
                            .button(if compact {
                                "다른 이름"
                            } else {
                                "다른 이름으로 저장"
                            })
                            .on_hover_text("다른 이름으로 저장  Ctrl+Shift+S")
                            .clicked()
                        {
                            self.request_save(true);
                        }
                        ui.add_space(4.);
                        if ui
                            .add_enabled(
                                !self.history.is_empty(),
                                IconButton::new(Icon::Undo, "실행 취소  Ctrl+Z").icon_only(),
                            )
                            .clicked()
                        {
                            self.undo();
                        }
                        if ui
                            .add_enabled(
                                !self.future.is_empty(),
                                IconButton::new(Icon::Redo, "다시 실행  Ctrl+Y").icon_only(),
                            )
                            .clicked()
                        {
                            self.redo();
                        }
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if loaded {
                            let export_ready = self.tab == Tab::Export && !self.workspace.focus;
                            if ui
                                .add(
                                    IconButton::new(
                                        Icon::Export,
                                        if export_ready {
                                            "내보내기"
                                        } else {
                                            "출력 설정"
                                        },
                                    )
                                    .text_color(BASE)
                                    .fill(ACCENT),
                                )
                                .on_hover_text(if export_ready {
                                    "저장할 영상 파일 선택"
                                } else {
                                    "구간과 코덱 확인 후 내보내기  Ctrl+E"
                                })
                                .clicked()
                            {
                                if export_ready {
                                    self.launch_export();
                                } else {
                                    self.choose_tab(Tab::Export);
                                }
                            }
                        }
                        if ui
                            .button("단축키")
                            .on_hover_text("단축키와 조작 안내  F1")
                            .clicked()
                        {
                            self.open_help();
                        }
                        if let Some(src) = &self.project.source {
                            let file = self.project_path.as_deref().unwrap_or(&src.path);
                            if self.dirty {
                                ui.label(RichText::new("저장 전").small().color(WARNING));
                            }
                            let name = file.file_name().unwrap_or_default().to_string_lossy();
                            ui.add(egui::Label::new(RichText::new(name).color(MUTED)).truncate())
                                .on_hover_text(file.display().to_string());
                        }
                    });
                });
            });
    }

    fn preview_toolbar(&mut self, ui: &mut Ui) {
        let width = ui.available_width();
        let compact = width < 660.;
        ui.horizontal(|ui| {
            if self.input_blocked() {
                ui.disable();
            }
            ui.spacing_mut().item_spacing.x = 5.;
            if ui
                .selectable_label(!self.show_surround, "출력 화면")
                .on_hover_text("출력 구도만 보기  V")
                .clicked()
                && self.show_surround
            {
                self.toggle_surround();
            }
            if ui
                .selectable_label(self.show_surround, "360° 비교")
                .on_hover_text("전체 영상과 출력 화면을 함께 보기  V")
                .clicked()
                && !self.show_surround
            {
                self.toggle_surround();
            }
            if width > 770. {
                ui.add_space(6.);
                ui.label(
                    RichText::new(format!(
                        "{}   ·   화각 {:.0}°",
                        export_ui::size_label(&self.project.export),
                        self.view.fov
                    ))
                    .small()
                    .color(MUTED),
                );
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let focus_label = if self.workspace.focus {
                    "편집 화면  F"
                } else {
                    "화면 확대"
                };
                ui.toggle_value(&mut self.workspace.focus, focus_label)
                    .on_hover_text("미리보기 크게 보기 / 편집 화면 복귀  F");
                ui.toggle_value(&mut self.workspace.grid, "격자")
                    .on_hover_text("삼분할 안내선  G · 출력에는 포함되지 않습니다.");
                egui::ComboBox::from_id_salt("preview_rate")
                    .width(if compact { 83. } else { 126. })
                    .selected_text(if compact {
                        format!("{:.0} fps", self.preview_fps)
                    } else {
                        format!("미리보기 {:.0} fps", self.preview_fps)
                    })
                    .show_ui(ui, |ui| {
                        for fps in [12., 24., 30.] {
                            if ui
                                .selectable_value(
                                    &mut self.preview_fps,
                                    fps,
                                    format!("{fps:.0} fps"),
                                )
                                .changed()
                            {
                                self.stop_live_tracking();
                                self.preview_signature.clear();
                                self.generation += 1;
                            }
                        }
                    })
                    .response
                    .on_hover_text(
                        "미리보기 프레임률을 조절합니다. 출력 프레임률은 출력 탭에서 설정하세요.",
                    );
            });
        });
    }

    fn preview_status(&mut self, ui: &mut Ui, area: Rect) {
        let mut row = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(area)
                .layout(Layout::left_to_right(Align::Center)),
        );
        let ui = &mut row;
        if self.input_blocked() {
            ui.disable();
        }
        let draft = self.has_draft();
        let (label, color) = if self.object_pause.is_some() {
            ("다시 찾는 중", WARNING)
        } else if self.selecting_target {
            ("대상 선택", ACCENT)
        } else if self.record_manual {
            (
                if self.playing {
                    "녹화 중"
                } else {
                    "녹화 대기"
                },
                Color::from_rgb(255, 135, 144),
            )
        } else if draft {
            ("미기록 앵글", WARNING)
        } else if self.playing {
            ("재생 중", ACCENT)
        } else {
            ("미리보기", MUTED)
        };
        let (dot, _) = ui.allocate_exact_size(Vec2::splat(8.), Sense::hover());
        ui.painter().circle_filled(dot.center(), 3.5, color);
        ui.label(RichText::new(label).small().color(color));
        ui.separator();
        let mut action = None;
        let hint = if self.selecting_target {
            action = Some("취소  Esc");
            if self.pending_object_selection.is_some() {
                "선택한 대상을 확인하고 있습니다."
            } else if self.selecting_object {
                "전체 영상이나 출력 화면에서 대상을 클릭하세요."
            } else {
                "출력 화면에서 추적할 영역을 드래그하세요."
            }
        } else if self.live_tracking.is_some() {
            action = Some("추적 해제");
            self.tracking_feedback
                .as_deref()
                .unwrap_or("Shift + 클릭으로 화면 안의 대상 위치 조절")
        } else if draft {
            action = Some("앵글 기록  K");
            "이 구도를 영상에 반영하려면 앵글을 기록하세요."
        } else if self.record_manual {
            "드래그로 앵글 이동   ·   휠로 화각 조절   ·   R로 녹화 중지"
        } else if self.tracking_feedback.is_some()
            && !self.playing
            && self.status.contains("대상을 놓쳐")
        {
            "대상을 놓쳐 녹화를 멈췄습니다. 추적 탭에서 다시 지정하세요."
        } else if self.show_surround {
            "왼쪽 화면 클릭으로 앵글 이동   ·   가운데 경계를 드래그해 크기 조절"
        } else {
            "드래그로 앵글 이동   ·   휠로 화각 조절   ·   K로 앵글 기록"
        };
        let reserve = if action.is_some() { 112. } else { 0. };
        ui.add_sized(
            [(ui.available_width() - reserve).max(10.), 20.],
            egui::Label::new(RichText::new(hint).small().color(MUTED)).truncate(),
        )
        .on_hover_text(hint);
        if let Some(text) = action
            && ui.button(text).clicked()
        {
            if self.selecting_target {
                self.cancel_selection();
            } else if self.live_tracking.is_some() {
                self.stop_live_tracking();
            } else {
                self.add_camera_key();
            }
        }
    }

    pub(super) fn preview_layout(&mut self, ui: &mut Ui) -> Rect {
        self.preview_toolbar(ui);
        let space = ui.available_rect_before_wrap();
        self.preview_status(
            ui,
            Rect::from_min_max(pos2(space.left(), space.bottom() - 30.), space.max),
        );
        let area = Rect::from_min_max(
            space.min,
            pos2(space.right(), (space.bottom() - 37.).max(space.top() + 1.)),
        );
        let aspect =
            self.project.export.width.max(1) as f32 / self.project.export.height.max(1) as f32;
        let output = if self.show_surround {
            let ratio = self
                .workspace
                .split
                .unwrap_or_else(|| default_split(aspect));
            let gap = 14.;
            let center = area.left() + area.width() * ratio;
            let handle =
                Rect::from_center_size(pos2(center, area.center().y), vec2(gap, area.height()));
            self.workspace_smoke_rect("splitter", handle);
            let response = ui.interact(
                handle,
                ui.id().with("splitter"),
                if self.input_blocked() {
                    Sense::hover()
                } else {
                    Sense::click_and_drag()
                },
            );
            if response.double_clicked() {
                self.workspace.split = None;
            } else if response.dragged()
                && let Some(pos) = response.interact_pointer_pos()
            {
                self.workspace.split =
                    Some(((pos.x - area.left()) / area.width()).clamp(0.30, 0.72));
            }
            let color = if response.hovered() || response.dragged() {
                ACCENT
            } else {
                Color::from_rgb(78, 90, 107)
            };
            ui.painter().rect_filled(
                Rect::from_center_size(handle.center(), vec2(3., 42.)),
                2.,
                color,
            );
            response
                .on_hover_cursor(egui::CursorIcon::ResizeHorizontal)
                .on_hover_text("드래그로 크기 조절 · 두 번 클릭해 초기화");
            let left = Rect::from_min_max(area.min, pos2(handle.left(), area.bottom()));
            let right = Rect::from_min_max(pos2(handle.right(), area.top()), area.max);
            let source = fit(inset_title(left), 2.);
            let output = fit(inset_title(right), aspect);
            title(
                ui,
                source,
                if source.width() > 295. {
                    "360° 원본    ·    민트색 테두리가 출력 범위입니다"
                } else {
                    "360° 원본"
                },
                ACCENT,
            );
            title(ui, output, "출력 화면", TEXT);
            self.surround_canvas(ui, source);
            output
        } else {
            fit(area, aspect)
        };
        ui.painter().rect_stroke(
            output.expand(1.),
            1.,
            Stroke::new(1_f32, BORDER),
            StrokeKind::Outside,
        );
        output
    }

    pub(super) fn preview_placeholder(&self, ui: &mut Ui, rect: Rect) {
        ui.painter().rect_filled(rect, 6., PANEL);
        if rect.width() > 140. {
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "미리보기 준비 중",
                FontId::proportional(14.),
                MUTED,
            );
        }
    }
}

fn key_action(event: &egui::Event) -> Option<(Key, bool, bool)> {
    if let egui::Event::Key {
        key,
        pressed: true,
        modifiers,
        repeat,
        ..
    } = event
        && !modifiers.alt
        && (!modifiers.shift || modifiers.command)
        && (!*repeat || matches!(key, Key::ArrowLeft | Key::ArrowRight))
    {
        Some((*key, modifiers.command, modifiers.shift))
    } else {
        None
    }
}
fn default_split(aspect: f32) -> f32 {
    (2. / (2. + aspect)).clamp(0.48, 0.67)
}
fn inset_title(rect: Rect) -> Rect {
    Rect::from_min_max(rect.min + vec2(0., 22.), rect.max)
}
fn title(ui: &Ui, r: Rect, text: &str, color: Color) {
    let label = Rect::from_min_size(r.left_top() - vec2(0., 22.), vec2(r.width(), 22.));
    ui.painter().with_clip_rect(label).text(
        label.left_top(),
        egui::Align2::LEFT_TOP,
        text,
        FontId::proportional(12.),
        color,
    );
}
