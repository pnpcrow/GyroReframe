use super::*;

pub(super) fn motion_controls(ui: &mut egui::Ui, response: &mut framing::Response) -> bool {
    use framing::Response;
    let before = *response;
    ui.label(RichText::new("추적 움직임").strong());
    ui.horizontal_wrapped(|ui| {
        for (preset, label) in [
            (Response::Off, "끔"),
            (Response::Fast, "빠르게"),
            (Response::Normal, "보통"),
            (Response::Gentle, "부드럽게"),
        ] {
            ui.selectable_value(response, preset, label);
        }
    }).response.on_hover_text("카메라가 대상을 따라가는 속도와 흔들림 완화를 조절합니다. 끔은 검출된 위치를 바로 반영합니다.");
    *response != before
}

impl Editor {
    pub(super) fn set_tracking_position(&mut self, position: [f32; 2]) {
        if !position.iter().all(|value| value.is_finite()) {
            return;
        }
        let position = position.map(|value| value.clamp(0.1, 0.9));
        if position != self.tracking_position {
            self.tracking_position = position;
            // Reject in-flight views from the preceding composition without
            // resetting the decoder, tracker identity or recording segment.
            self.composition_revision = self.composition_revision.wrapping_add(1);
            self.preview_signature.clear();
        }
    }

    pub(super) fn tracking_position_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("출력 안의 대상 위치").strong());
        ui.add_enabled_ui(self.busy.is_none(), |ui| {
            let button_width = (ui.available_width() - 8.) / 3.;
            egui::Grid::new("tracking_position_presets")
                .spacing([4., 4.])
                .show(ui, |ui| {
                    for (row, y) in [("위", 0.25), ("중간", 0.5), ("아래", 0.75)] {
                        for (column, x) in [("왼쪽", 0.25), ("중앙", 0.5), ("오른쪽", 0.75)]
                        {
                            let position = [x, y];
                            let label = match (x, y) {
                                (0.25, 0.25) => "왼쪽 위",
                                (0.5, 0.25) => "위",
                                (0.75, 0.25) => "오른쪽 위",
                                (0.25, 0.5) => "왼쪽",
                                (0.5, 0.5) => "중앙",
                                (0.75, 0.5) => "오른쪽",
                                (0.25, 0.75) => "왼쪽 아래",
                                (0.5, 0.75) => "아래",
                                _ => "오른쪽 아래",
                            };
                            let response = ui
                                .add_sized(
                                    [button_width, 28.],
                                    egui::Button::selectable(
                                        self.tracking_position == position,
                                        label,
                                    ),
                                )
                                .on_hover_text(format!("{column} {row}"));
                            self.object_smoke_position_button(&response, position);
                            if response.clicked() {
                                self.set_tracking_position(position);
                            }
                        }
                        ui.end_row();
                    }
                });
            ui.collapsing("위치 미세 조절", |ui| {
                let mut x = self.tracking_position[0] * 100.;
                let mut y = self.tracking_position[1] * 100.;
                let changed_x = ui
                    .add(
                        egui::Slider::new(&mut x, 10. ..=90.)
                            .text("좌우")
                            .suffix("%"),
                    )
                    .changed();
                let changed_y = ui
                    .add(
                        egui::Slider::new(&mut y, 10. ..=90.)
                            .text("상하")
                            .suffix("%"),
                    )
                    .changed();
                if changed_x || changed_y {
                    self.set_tracking_position([x / 100., y / 100.]);
                }
            });
        });
        ui.label(
            RichText::new(
                "추적 중에도 변경할 수 있습니다. 화면에서 Shift+드래그로 직접 조절하세요.",
            )
            .small()
            .color(MUTED),
        );
        if let Some(applied) = self
            .displayed_frame
            .as_ref()
            .and_then(|frame| frame.framing)
            && self.live_tracking.is_some()
        {
            if !applied.confirmed {
                ui.colored_label(ACCENT, "다시 찾는 동안 마지막 구도를 유지합니다. 새 위치는 대상을 확인하면 적용합니다.");
            } else if applied.limited {
                ui.colored_label(
                    ACCENT,
                    "현재 회전·수평 범위에서 가능한 위치로 조절했습니다.",
                );
            } else if applied.smoothing
                && applied.actual.is_none_or(|point| {
                    point
                        .iter()
                        .zip(applied.requested)
                        .any(|(a, b)| (a - b).abs() > 0.08)
                })
            {
                ui.colored_label(ACCENT, "설정한 구도로 카메라가 이동하고 있습니다.");
            }
        }
    }

    pub(super) fn paint_tracking_position(&self, ui: &egui::Ui, rect: egui::Rect) {
        if self.live_tracking.is_none() && !self.selecting_target {
            return;
        }
        let point = egui::pos2(
            rect.left() + rect.width() * self.tracking_position[0],
            rect.top() + rect.height() * self.tracking_position[1],
        );
        let painter = ui.painter().with_clip_rect(rect);
        painter.circle_stroke(point, 8., egui::Stroke::new(1.5_f32, ACCENT));
        for offset in [Vec2::new(12., 0.), Vec2::new(0., 12.)] {
            painter.line_segment(
                [point - offset, point + offset],
                egui::Stroke::new(1_f32, ACCENT),
            );
        }
    }
}
