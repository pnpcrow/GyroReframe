use super::*;
use std::f32::consts::TAU;

impl Editor {
    pub(super) fn welcome(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BASE))
            .show(ctx, |ui| {
                let bounds = ui.max_rect();
                let size = vec2(
                    (bounds.width() - 72.).clamp(360., 884.),
                    (bounds.height() - 64.).clamp(300., 390.),
                );
                let r = Rect::from_center_size(bounds.center(), size);
                let p = ui.painter();
                p.rect_filled(r, 18., PANEL);
                p.rect_stroke(r, 18., Stroke::new(1_f32, BORDER), StrokeKind::Inside);
                let compact = size.x < 760.;
                if !compact {
                    panorama_mark(
                        p,
                        r.center() + vec2(size.x * 0.24, 0.),
                        (size.y * 0.37).min(size.x * 0.17),
                    );
                }
                let left = if compact {
                    r.center().x - 155.
                } else {
                    r.left() + 52.
                };
                let y = r.center().y;
                let text = |h: f32, t: &str, size: f32, color: Color| {
                    p.text(
                        pos2(left, y + h),
                        egui::Align2::LEFT_CENTER,
                        t,
                        FontId::proportional(size),
                        color,
                    );
                };
                text(-113., "360°   /   REFRAME", 13., ACCENT);
                text(-59., "360° 영상 열기", 33., TEXT);
                text(
                    -10.,
                    "영상이나 프로젝트를 이곳에 끌어다 놓으세요.",
                    15.,
                    MUTED,
                );
                text(
                    118.,
                    "INSV   ·   MP4   ·   MOV   ·   MKV   ·   GYRO",
                    12.,
                    MUTED,
                );
                let buttons = Rect::from_min_size(pos2(left, y + 28.), vec2(336., 42.));
                let mut row = ui.new_child(
                    egui::UiBuilder::new()
                        .max_rect(buttons)
                        .layout(Layout::left_to_right(Align::Center)),
                );
                if self.input_blocked() {
                    row.disable();
                }
                row.spacing_mut().interact_size.y = 40.;
                row.spacing_mut().button_padding.x = 16.;
                if row
                    .add(
                        IconButton::new(Icon::Open, "영상 열기")
                            .fill(ACCENT)
                            .text_color(BASE),
                    )
                    .on_hover_text("영상 또는 프로젝트 열기  Ctrl+O")
                    .clicked()
                {
                    self.choose_file(false);
                }
                if row.button("프로젝트 열기").clicked() {
                    self.choose_file(true);
                }
            });
    }
}

// Scalable equirectangular graticule, camera path and framing marks.
fn panorama_mark(p: &egui::Painter, center: Pos2, r: f32) {
    let at = |x: f32, y: f32| center + vec2(x, y) * r;
    let outline = Color::from_rgb(53, 103, 102);
    p.circle_filled(center, r, Color::from_rgb(19, 39, 45));
    p.circle_stroke(center, r, Stroke::new(1.3_f32, outline));
    for i in 0..72 {
        let (s, c) = (TAU * i as f32 / 72.).sin_cos();
        let d = if i % 6 == 0 { 1.15 } else { 1.1 };
        p.line_segment(
            [at(1.07 * c, 1.07 * s), at(d * c, d * s)],
            Stroke::new(1_f32, if i % 6 == 0 { MUTED } else { BORDER }),
        );
    }
    let grid = Stroke::new(1_f32, Color::from_rgb(39, 71, 76));
    for k in -3..=3 {
        let t = k as f32 * 0.245;
        let w = (1. - t * t).sqrt();
        p.line_segment([at(-w, t), at(w, t)], grid);
        let points = (0..=60)
            .map(|i| {
                let a = TAU * (i as f32 / 120. - 0.25);
                at(t * a.cos(), a.sin())
            })
            .collect();
        p.line(points, grid);
    }
    let point = |t: f32| at(t, 0.30 * (t * 3.1).sin() - 0.06);
    p.line(
        (0..=120).map(|i| point(i as f32 / 50. - 1.2)).collect(),
        Stroke::new(2_f32, ACCENT),
    );
    for t in [-0.80, 0., 0.80] {
        p.circle_filled(point(t), 5., ACCENT);
        p.circle_filled(point(t), 2.4, PANEL);
    }
    for (x, y) in [(1., 1.), (-1., 1.), (-1., -1.), (1., -1.)] {
        p.line(
            vec![
                at(x * 0.44, y * 0.375),
                at(x * 0.64, y * 0.375),
                at(x * 0.64, y * 0.2),
            ],
            Stroke::new(2.8_f32, TEXT),
        );
    }
}
