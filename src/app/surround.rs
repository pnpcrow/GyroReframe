use super::surround_geometry::{body_direction, output_outline, panorama_uv};
use super::*;

impl Editor {
    /// The two pictures belong to one decoded frame. Coordinates always use
    /// that picture's compensation, never the ahead-running playback clock.
    pub(super) fn surround_canvas(&mut self, ui: &mut egui::Ui, area: egui::Rect) {
        let rect = area;
        if !rect.is_positive() {
            return;
        }
        let response = ui.interact(
            rect,
            ui.id().with("source_panorama"),
            if !self.input_blocked() {
                egui::Sense::click_and_drag()
            } else {
                egui::Sense::hover()
            },
        );
        let ready = self
            .displayed_frame
            .as_ref()
            .and_then(|frame| frame.surround.as_ref())
            .is_some();
        if ready && let Some(texture) = &self.surround_texture {
            ui.painter().image(
                texture.id(),
                rect,
                egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1., 1.)),
                Color32::WHITE,
            );
        } else {
            ui.painter()
                .rect_filled(rect, 4., Color32::from_rgb(21, 28, 34));
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "360° 미리보기 준비 중",
                egui::FontId::proportional(15.),
                Color32::GRAY,
            );
        }
        if ready {
            self.object_smoke_surround_canvas(rect);
            if let Some(frame) = &self.displayed_frame
                && let Some(surround) = &frame.surround
            {
                let painter = ui.painter().with_clip_rect(rect);
                let position = |point: [f32; 2]| {
                    rect.min + egui::vec2(point[0] * rect.width(), point[1] * rect.height())
                };
                for line in output_outline(
                    frame.view,
                    frame.compensation,
                    frame.picture.width as f64 / frame.picture.height as f64,
                    surround.compensation,
                ) {
                    if line.len() > 1 {
                        painter.add(egui::Shape::line(
                            line.into_iter().map(position).collect(),
                            egui::Stroke::new(2_f32, ACCENT),
                        ));
                    }
                }
                if let Some(target) = self.object_target
                    && let Some(point) = panorama_uv(target.direction(), surround.compensation)
                {
                    let point = position(point);
                    let color = if self.object_pause.is_some() {
                        Color32::from_rgb(242, 186, 112)
                    } else {
                        ACCENT
                    };
                    painter.circle_stroke(point, 7., egui::Stroke::new(2_f32, color));
                    painter.circle_filled(point, 2., color);
                }
            }
            if self.input_blocked() {
                return;
            }
            if self.selecting_target && self.selecting_object {
                if self.pending_object_selection.is_none()
                    && response.clicked()
                    && let Some(point) = response.interact_pointer_pos()
                {
                    self.surround_pick(rect, point, true);
                }
                if response.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                }
            } else if !self.selecting_target
                && (response.clicked() || response.dragged())
                && let Some(point) = response.interact_pointer_pos()
            {
                self.surround_pick(rect, point, false);
            }
            if response.hovered() && self.busy.is_none() && !self.selecting_target {
                let scroll = ui.input(|input| input.smooth_scroll_delta.y);
                if scroll != 0. {
                    self.scroll_fov(scroll);
                }
            }
        }
    }

    fn surround_pick(&mut self, bounds: egui::Rect, position: egui::Pos2, select: bool) {
        let point = [
            ((position.x - bounds.left()) / bounds.width()).clamp(0., 1.),
            ((position.y - bounds.top()) / bounds.height()).clamp(0., 1.),
        ];
        let Some(frame) = self.displayed_frame.as_ref() else {
            return;
        };
        let Some(surround) = &frame.surround else {
            return;
        };
        let Some(direction) = body_direction(point, surround.compensation) else {
            return;
        };
        if select {
            self.queue_object_target(point, Some(direction));
        } else {
            let direction = frame.compensation.inverse() * direction;
            self.stop_live_tracking();
            self.view.yaw = direction.x.atan2(direction.z).to_degrees();
            self.view.pitch = direction
                .y
                .clamp(-1., 1.)
                .asin()
                .to_degrees()
                .clamp(-89., 89.);
            self.follow_keys = false;
            self.preview_signature.clear();
            self.capture_manual();
        }
    }
}
