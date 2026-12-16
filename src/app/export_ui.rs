use eframe::egui::{self, RichText};
use gyro_reframe::{
    enhancement::{Denoise, Upscale},
    model::ExportSettings,
};

pub(super) fn dimensions_error(settings: &ExportSettings) -> &'static str {
    if settings.enhancement.upscale == Upscale::X15
        && (!settings.width.is_multiple_of(4) || !settings.height.is_multiple_of(4))
    {
        "1.5배 확대는 리프레임 가로와 세로를 모두 4의 배수로 맞춰 주세요."
    } else {
        "최종 가로와 세로는 각각 8192 이하여야 합니다. 확대 배율이나 해상도를 낮춰 주세요."
    }
}

pub(super) fn size_label(settings: &ExportSettings) -> String {
    match settings.output_dimensions() {
        Ok((width, height)) => format!("{width} × {height}"),
        Err(_) => "출력 크기 확인".into(),
    }
}

pub(super) fn controls(ui: &mut egui::Ui, settings: &mut ExportSettings) -> bool {
    let before = settings.enhancement;
    ui.separator();
    ui.label(RichText::new("내보내기 화질").strong());
    ui.horizontal_wrapped(|ui| {
        ui.label("노이즈 제거");
        for (level, label) in [
            (Denoise::Off, "끔"),
            (Denoise::Light, "약"),
            (Denoise::Medium, "보통"),
            (Denoise::Strong, "강"),
        ] {
            ui.selectable_value(&mut settings.enhancement.denoise, level, label);
        }
    });
    if settings.enhancement.denoise == Denoise::Strong {
        ui.small("빠른 움직임에는 잔상이 생길 수 있습니다.");
    }
    ui.horizontal_wrapped(|ui| {
        ui.label("업스케일");
        for (scale, label) in [
            (Upscale::Off, "1배"),
            (Upscale::X15, "1.5배"),
            (Upscale::X2, "2배"),
        ] {
            let mut proposed = settings.enhancement;
            proposed.upscale = scale;
            let valid = proposed
                .output_dimensions(settings.width, settings.height)
                .is_ok();
            let mut reason = settings.clone();
            reason.enhancement = proposed;
            if ui
                .add_enabled(
                    valid,
                    egui::Button::selectable(settings.enhancement.upscale == scale, label),
                )
                .on_disabled_hover_text(dimensions_error(&reason))
                .clicked()
            {
                settings.enhancement.upscale = scale;
            }
        }
    });
    ui.checkbox(&mut settings.enhancement.sharpen, "윤곽 선명하게")
        .on_hover_text(
            "밝기 경계를 약하게 강조합니다. 노이즈가 많은 장면은 노이즈 제거를 먼저 켜세요.",
        );
    if settings.output_dimensions().is_ok() {
        ui.label(
            RichText::new(format!("최종 출력  {}", size_label(settings)))
                .color(super::ACCENT)
                .strong(),
        );
    } else {
        ui.colored_label(
            egui::Color32::from_rgb(242, 186, 112),
            dimensions_error(settings),
        );
    }
    ui.small("저장할 영상에만 적용합니다. 미리보기와 추적은 그대로 유지됩니다.");
    if !settings.enhancement.is_disabled() && ui.small_button("화질 설정 초기화").clicked() {
        settings.enhancement = Default::default();
    }
    settings.enhancement != before
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{Event, Modifiers, PointerButton, Pos2, Rect, Vec2};
    use gyro_reframe::enhancement::EnhancementSettings;

    fn text_shapes(shape: &egui::Shape, clip: Rect, text: &mut Vec<(String, Rect)>) {
        match shape {
            egui::Shape::Text(shape) => {
                let bounds = shape
                    .galley
                    .rect
                    .translate(shape.pos.to_vec2())
                    .intersect(clip);
                if bounds.is_positive() {
                    text.push((shape.galley.job.text.clone(), bounds));
                }
            }
            egui::Shape::Vec(shapes) => {
                for shape in shapes {
                    text_shapes(shape, clip, text);
                }
            }
            _ => {}
        }
    }

    struct Probe {
        context: egui::Context,
        settings: ExportSettings,
        text: Vec<(String, Rect)>,
        time: f64,
    }

    impl Probe {
        fn new(settings: ExportSettings) -> Self {
            let mut probe = Self {
                context: egui::Context::default(),
                settings,
                text: Vec::new(),
                time: 0.,
            };
            assert!(!probe.frame(Vec::new()));
            assert!(!probe.frame(Vec::new()));
            probe
        }

        fn frame(&mut self, events: Vec<Event>) -> bool {
            self.time += 1. / 60.;
            let context = self.context.clone();
            let mut changed = false;
            let output = context.run(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(285., 640.))),
                    time: Some(self.time),
                    focused: true,
                    events,
                    ..Default::default()
                },
                |context| {
                    egui::CentralPanel::default().show(context, |ui| {
                        changed = controls(ui, &mut self.settings);
                    });
                },
            );
            self.text.clear();
            for clipped in output.shapes {
                text_shapes(&clipped.shape, clipped.clip_rect, &mut self.text);
            }
            changed
        }

        fn visible(&self, label: &str) -> bool {
            self.text.iter().any(|(text, _)| text == label)
        }

        fn click(&mut self, label: &str) -> bool {
            let rectangles: Vec<_> = self
                .text
                .iter()
                .filter(|(text, _)| text == label)
                .map(|(_, rect)| *rect)
                .collect();
            assert_eq!(
                rectangles.len(),
                1,
                "Need one visible {label:?}: {:?}",
                self.text.iter().map(|(text, _)| text).collect::<Vec<_>>()
            );
            let position = rectangles[0].center();
            assert!(position.x > 0. && position.x < 285. && position.y > 0. && position.y < 640.);
            let button = |pressed| Event::PointerButton {
                pos: position,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            let pressed = self.frame(vec![Event::PointerMoved(position), button(true)]);
            let released = self.frame(vec![button(false)]);
            assert!(
                !self.frame(Vec::new()),
                "Idle frames must not mutate export settings"
            );
            pressed || released
        }

        fn unchanged_click(&mut self, label: &str) {
            let before = serde_json::to_value(&self.settings).unwrap();
            assert!(!self.click(label));
            assert_eq!(serde_json::to_value(&self.settings).unwrap(), before);
        }
    }

    #[test]
    fn real_pointer_controls_preserve_default_off_and_apply_each_setting_then_reset() {
        let mut probe = Probe::new(ExportSettings::default());
        assert!(probe.settings.enhancement.is_disabled());
        assert!(probe.visible("1배") && !probe.visible("원본 크기"));
        assert!(!probe.visible("화질 설정 초기화"));
        probe.unchanged_click("끔");
        probe.unchanged_click("1배");
        assert!(probe.click("1.5배"));
        assert_eq!(probe.settings.enhancement.upscale, Upscale::X15);
        assert_eq!(probe.settings.output_dimensions().unwrap(), (2880, 1620));
        assert!(probe.click("2배"));
        assert_eq!(probe.settings.output_dimensions().unwrap(), (3840, 2160));
        for (label, expected) in [
            ("약", Denoise::Light),
            ("보통", Denoise::Medium),
            ("강", Denoise::Strong),
        ] {
            assert!(probe.click(label));
            assert_eq!(probe.settings.enhancement.denoise, expected);
        }
        assert!(probe.visible("빠른 움직임에는 잔상이 생길 수 있습니다."));
        assert!(probe.click("윤곽 선명하게"));
        assert!(probe.settings.enhancement.sharpen);
        assert!(probe.click("화질 설정 초기화"));
        assert!(probe.settings.enhancement.is_disabled());
        assert_eq!(probe.settings.output_dimensions().unwrap(), (1920, 1080));
        assert!(!probe.visible("화질 설정 초기화"));
    }

    #[test]
    fn actual_disabled_scale_buttons_ignore_pointer_and_invalid_selection_can_reset() {
        let mut probe = Probe::new(ExportSettings {
            width: 190,
            height: 126,
            ..Default::default()
        });
        probe.unchanged_click("1.5배");
        assert!(probe.click("2배"));
        assert_eq!(probe.settings.output_dimensions().unwrap(), (380, 252));
        assert!(probe.click("1배"));
        assert!(probe.settings.enhancement.is_disabled());

        let mut large = Probe::new(ExportSettings {
            width: 8192,
            height: 128,
            ..Default::default()
        });
        large.unchanged_click("1.5배");
        large.unchanged_click("2배");
        assert_eq!(large.settings.output_dimensions().unwrap(), (8192, 128));

        let mut invalid = Probe::new(ExportSettings {
            width: 8192,
            height: 128,
            enhancement: EnhancementSettings {
                upscale: Upscale::X2,
                ..Default::default()
            },
            ..Default::default()
        });
        assert!(invalid.settings.output_dimensions().is_err());
        invalid.unchanged_click("2배");
        assert!(invalid.click("화질 설정 초기화"));
        assert!(invalid.settings.enhancement.is_disabled());
        assert_eq!(invalid.settings.output_dimensions().unwrap(), (8192, 128));
    }
}
