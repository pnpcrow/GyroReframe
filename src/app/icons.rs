//! Small native vector icons: no symbol font, image asset, or icon package.
//!
//! Labels remain ordinary egui text. `IconButton` keeps button interaction,
//! disabled-state opacity, keyboard focus, and a descriptive accessibility label.
use eframe::egui::{
    self, Color32, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind, TextStyle, TextWrapMode,
    Ui, Vec2, Widget, WidgetInfo, WidgetText, WidgetType, pos2, vec2,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Icon {
    AppMark,
    Play,
    Pause,
    Undo,
    Redo,
    Export,
    Record,
    Stop,
    Keyframe,
    BackToStart,
    Close,
    Open,
    Save,
}

impl Icon {
    fn label(self) -> &'static str {
        match self {
            Self::AppMark => "GyroReframe",
            Self::Play => "재생",
            Self::Pause => "일시 정지",
            Self::Undo => "실행 취소",
            Self::Redo => "다시 실행",
            Self::Export => "내보내기",
            Self::Record => "녹화",
            Self::Stop => "정지",
            Self::Keyframe => "앵글 키프레임",
            Self::BackToStart => "구간 시작으로 이동",
            Self::Close => "닫기",
            Self::Open => "열기",
            Self::Save => "저장",
        }
    }
}

#[must_use = "Add this button with ui.add or ui.add_enabled"]
pub(super) struct IconButton<'a> {
    icon: Icon,
    label: &'a str,
    icon_only: bool,
    small: bool,
    selected: bool,
    fill: Option<Color32>,
    text_color: Option<Color32>,
}

impl<'a> IconButton<'a> {
    pub(super) fn new(icon: Icon, label: &'a str) -> Self {
        Self {
            icon,
            label,
            icon_only: label.is_empty(),
            small: false,
            selected: false,
            fill: None,
            text_color: None,
        }
    }

    /// Keep `label` as the tooltip and accessibility name while hiding its text.
    pub(super) fn icon_only(mut self) -> Self {
        self.icon_only = true;
        self
    }

    pub(super) fn small(mut self) -> Self {
        self.small = true;
        self
    }

    pub(super) fn selected(mut self, selected: bool) -> Self {
        self.selected = selected;
        self
    }

    pub(super) fn fill(mut self, fill: Color32) -> Self {
        self.fill = Some(fill);
        self
    }

    pub(super) fn text_color(mut self, color: Color32) -> Self {
        self.text_color = Some(color);
        self
    }
}

impl Widget for IconButton<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        let accessible_label = if self.label.is_empty() {
            self.icon.label()
        } else {
            self.label
        };
        let text = if self.icon_only { "" } else { self.label };
        let galley = WidgetText::from(text).into_galley(
            ui,
            Some(TextWrapMode::Extend),
            f32::INFINITY,
            TextStyle::Button,
        );
        let icon_size = ui.text_style_height(&TextStyle::Button).max(16.);
        let gap = if text.is_empty() { 0. } else { 6. };
        let mut padding = ui.spacing().button_padding;
        if self.small {
            padding.y = 0.;
        }
        let content = vec2(
            icon_size + gap + galley.size().x,
            icon_size.max(galley.size().y),
        );
        let mut desired = content + padding * 2.;
        if !self.small {
            desired.y = desired.y.max(ui.spacing().interact_size.y);
        }
        let (rect, response) = ui.allocate_exact_size(desired, Sense::click());
        response.widget_info(|| {
            WidgetInfo::labeled(WidgetType::Button, ui.is_enabled(), accessible_label)
        });
        if ui.is_rect_visible(rect) {
            let visuals = ui.style().interact_selectable(&response, self.selected);
            let color = self.text_color.unwrap_or(visuals.text_color());
            ui.painter().rect(
                rect.expand(visuals.expansion),
                visuals.corner_radius,
                self.fill.unwrap_or(visuals.weak_bg_fill),
                visuals.bg_stroke,
                StrokeKind::Inside,
            );
            let origin = rect.center() - content * 0.5;
            let icon_rect = Rect::from_min_size(
                pos2(origin.x, rect.center().y - icon_size * 0.5),
                Vec2::splat(icon_size),
            );
            paint_icon(ui.painter(), icon_rect, self.icon, color);
            if !text.is_empty() {
                ui.painter().galley(
                    pos2(
                        origin.x + icon_size + gap,
                        rect.center().y - galley.size().y * 0.5,
                    ),
                    galley,
                    color,
                );
            }
        }
        if self.icon_only {
            response.on_hover_text(accessible_label)
        } else {
            response
        }
    }
}

/// Allocate a noninteractive app mark in the header without relying on U+25C9.
pub(super) fn app_mark(ui: &mut Ui, size: f32, color: Color32) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    if ui.is_rect_visible(rect) {
        paint_icon(ui.painter(), rect, Icon::AppMark, color);
    }
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Label, ui.is_enabled(), "GyroReframe"));
    response
}

/// Paint inside a square centered in `rect`. Useful for timeline markers too.
pub(super) fn paint_icon(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32) {
    let side = rect.width().min(rect.height());
    if !side.is_finite() || side <= 0. {
        return;
    }
    let bounds = Rect::from_center_size(rect.center(), Vec2::splat(side));
    let point = |x: f32, y: f32| bounds.min + vec2(x, y) * side;
    let stroke = Stroke::new((side * 0.085).clamp(1., 2.2), color);
    let line = |points: &[[f32; 2]]| {
        painter.line(points.iter().map(|[x, y]| point(*x, *y)).collect(), stroke);
    };
    let polygon = |points: &[[f32; 2]]| {
        painter.add(Shape::convex_polygon(
            points.iter().map(|[x, y]| point(*x, *y)).collect(),
            color,
            Stroke::NONE,
        ));
    };
    let filled_rect = |min: [f32; 2], max: [f32; 2]| {
        painter.rect_filled(
            Rect::from_min_max(point(min[0], min[1]), point(max[0], max[1])),
            0.5,
            color,
        );
    };
    match icon {
        Icon::AppMark => {
            painter.circle_stroke(point(0.5, 0.5), side * 0.33, stroke);
            let orbit: Vec<Pos2> = (0..=40)
                .map(|i| {
                    let angle = i as f32 * std::f32::consts::TAU / 40.;
                    let x = angle.cos() * 0.46;
                    let y = angle.sin() * 0.15;
                    point(0.5 + x * 0.91 - y * 0.42, 0.5 + x * 0.42 + y * 0.91)
                })
                .collect();
            painter.line(orbit, stroke);
            painter.circle_filled(point(0.5, 0.5), side * 0.09, color);
        }
        Icon::Play => polygon(&[[0.26, 0.16], [0.83, 0.5], [0.26, 0.84]]),
        Icon::Pause => {
            filled_rect([0.23, 0.18], [0.42, 0.82]);
            filled_rect([0.58, 0.18], [0.77, 0.82]);
        }
        Icon::Undo | Icon::Redo => {
            let mirror = |points: &[[f32; 2]]| -> Vec<[f32; 2]> {
                points
                    .iter()
                    .map(|[x, y]| [if icon == Icon::Redo { 1. - x } else { *x }, *y])
                    .collect()
            };
            line(&mirror(&[
                [0.78, 0.78],
                [0.84, 0.64],
                [0.82, 0.45],
                [0.70, 0.31],
                [0.53, 0.25],
                [0.23, 0.25],
            ]));
            line(&mirror(&[[0.41, 0.08], [0.23, 0.25], [0.41, 0.42]]));
        }
        Icon::Export => {
            line(&[
                [0.47, 0.20],
                [0.18, 0.20],
                [0.18, 0.82],
                [0.80, 0.82],
                [0.80, 0.55],
            ]);
            line(&[[0.43, 0.57], [0.82, 0.18]]);
            line(&[[0.58, 0.18], [0.82, 0.18], [0.82, 0.42]]);
        }
        Icon::Record => {
            painter.circle_filled(point(0.5, 0.5), side * 0.30, color);
        }
        Icon::Stop => filled_rect([0.22, 0.22], [0.78, 0.78]),
        Icon::Keyframe => polygon(&[[0.5, 0.10], [0.90, 0.5], [0.5, 0.90], [0.10, 0.5]]),
        Icon::BackToStart => {
            filled_rect([0.17, 0.17], [0.29, 0.83]);
            polygon(&[[0.79, 0.17], [0.35, 0.5], [0.79, 0.83]]);
        }
        Icon::Close => {
            line(&[[0.25, 0.25], [0.75, 0.75]]);
            line(&[[0.75, 0.25], [0.25, 0.75]]);
        }
        Icon::Open => {
            line(&[
                [0.15, 0.78],
                [0.15, 0.22],
                [0.42, 0.22],
                [0.52, 0.35],
                [0.83, 0.35],
            ]);
            line(&[
                [0.15, 0.78],
                [0.29, 0.45],
                [0.90, 0.45],
                [0.76, 0.78],
                [0.15, 0.78],
            ]);
        }
        Icon::Save => {
            line(&[
                [0.20, 0.16],
                [0.70, 0.16],
                [0.82, 0.28],
                [0.82, 0.84],
                [0.20, 0.84],
                [0.20, 0.16],
            ]);
            line(&[[0.34, 0.16], [0.34, 0.40], [0.65, 0.40], [0.65, 0.16]]);
            line(&[[0.34, 0.83], [0.34, 0.58], [0.67, 0.58], [0.67, 0.83]]);
        }
    }
}
