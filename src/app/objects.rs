use super::*;
use gyro_reframe::editing::ManualRecorder;

#[derive(Clone)]
pub(super) struct ObjectClickRequest {
    pub id: u64,
    pub point: [f32; 2],
    pub origin: DisplayedFrame,
    pub source_direction: Option<glam::DVec3>,
}

struct PausedCameraFrame {
    time: f64,
    view: View,
    mode: Stabilization,
}

pub(super) struct ObjectRecordingPause {
    recorder: ManualRecorder,
    since: f64,
    frames: Vec<PausedCameraFrame>,
}

impl Editor {
    pub(super) fn select_object_target(&mut self) {
        self.select_tracking_target();
        if self.selecting_target {
            self.show_surround = true;
            self.selecting_object = true;
            self.status = "추적할 사람이나 사물을 한 번 클릭하세요. Esc 취소".into();
            self.tracking_feedback = Some(self.status.clone());
        }
    }

    pub(super) fn click_object_target(&mut self, point: [f32; 2]) {
        self.queue_object_target(point, None);
    }

    pub(super) fn queue_object_target(
        &mut self,
        point: [f32; 2],
        source_direction: Option<glam::DVec3>,
    ) {
        if self.pending_object_selection.is_some() {
            return;
        }
        let Some(origin) = self.displayed_frame.clone() else {
            return;
        };
        self.next_tracking_id = self.next_tracking_id.wrapping_add(1);
        self.pending_object_selection = Some(ObjectClickRequest {
            id: self.next_tracking_id,
            point,
            origin,
            source_direction,
        });
        self.generation += 1;
        self.preview_signature.clear();
        self.status = "클릭한 오브젝트를 확인하는 중입니다…".into();
        self.tracking_feedback = Some(self.status.clone());
    }

    pub(super) fn finish_object_selection(
        &mut self,
        ctx: &egui::Context,
        id: u64,
        candidate: Result<Candidate, String>,
    ) {
        if !self
            .pending_object_selection
            .as_ref()
            .is_some_and(|pending| pending.id == id)
        {
            return;
        }
        let pending = self.pending_object_selection.take().unwrap();
        let candidate = match candidate {
            Ok(candidate) => candidate,
            Err(error) => {
                self.status = format!("대상을 선택하지 못했습니다: {error}");
                self.tracking_feedback = Some(self.status.clone());
                return;
            }
        };
        let selection = match object_worker::local_selection(&candidate) {
            Ok(selection) => selection,
            Err(error) => {
                self.status = format!("이 방향에서 추적을 시작할 수 없습니다: {error}");
                self.tracking_feedback = Some(self.status.clone());
                return;
            }
        };
        self.playhead = pending.origin.time;
        self.view = pending.origin.view;
        self.preview_stabilization = pending.origin.stabilization;
        self.display_frame(ctx, pending.origin.clone());
        self.record_manual = true;
        self.capture_manual();
        self.object_label = Some(
            if candidate.detection.class_id == 0 {
                "인물"
            } else {
                candidate.detection.class_name()
            }
            .to_owned(),
        );
        self.object_target = Some(candidate.target);
        self.live_tracking = Some(LiveTrackingRequest {
            id,
            selection,
            anchor: Arc::clone(&pending.origin.source),
            anchor_time: pending.origin.time,
            object: Some(candidate),
            recovery: RecoveryConfig {
                search_seconds: self.object_search_seconds,
                ..RecoveryConfig::default()
            },
        });
        self.last_confirmed_tracking = Some(pending.origin);
        self.tracking_checkpoint = None;
        self.selecting_target = false;
        self.selecting_object = false;
        self.selection_start = None;
        self.resume_after_selection = false;
        self.follow_keys = false;
        self.playing = true;
        self.last_tick = Instant::now();
        self.preview_signature.clear();
        self.status = format!(
            "{} 오브젝트 추적 녹화를 시작합니다.",
            self.object_label.as_deref().unwrap_or("선택한")
        );
        self.tracking_feedback = Some(self.status.clone());
    }

    pub(super) fn suspend_object_recording(&mut self) {
        if !self.record_manual || self.object_pause.is_some() {
            return;
        }
        if let Some(recorder) = self.manual_recorder.take() {
            self.object_pause = Some(ObjectRecordingPause {
                recorder,
                since: self.recording_since.unwrap_or(self.preview_time),
                frames: Vec::new(),
            });
        }
        self.record_manual = false;
        self.recording_since = None;
        self.recording_id = self.recording_id.wrapping_add(1);
        self.preview_signature.clear();
    }

    pub(super) fn retain_object_wait_frame(&mut self, time: f64, view: View, mode: Stabilization) {
        let Some(pause) = self.object_pause.as_mut() else {
            return;
        };
        if pause.recorder.last_time().is_some_and(|last| time < last) {
            return;
        }
        let sample = PausedCameraFrame { time, view, mode };
        if let Some(last) = pause.frames.last_mut()
            && (last.time - time).abs() < 1e-9
        {
            *last = sample;
        } else if pause.frames.last().is_none_or(|last| time > last.time) {
            pause.frames.push(sample);
        }
    }

    pub(super) fn resume_object_recording(&mut self, time: f64, view: View, mode: Stabilization) {
        let Some(mut pause) = self.object_pause.take() else {
            return;
        };
        // Held pictures are provisional until identity is confirmed again. A
        // final loss discards this buffer, leaving the saved path unchanged.
        for sample in pause.frames.into_iter().filter(|sample| sample.time < time) {
            pause
                .recorder
                .capture_frame(&mut self.project, sample.time, sample.view, sample.mode);
        }
        pause.recorder.capture_follow_frame(
            &mut self.project,
            time,
            view,
            mode,
            self.tracking_response != framing::Response::Off,
        );
        self.manual_recorder = Some(pause.recorder);
        self.record_manual = true;
        self.recording_since = Some(pause.since);
        self.recording_id = self.recording_id.wrapping_add(1);
        self.follow_keys = false;
        self.preview_signature.clear();
        self.dirty = true;
    }

    pub(super) fn paint_object_target(&self, ui: &egui::Ui, bounds: egui::Rect) {
        let Some(target) = self.object_target else {
            return;
        };
        let inverse = (self.displayed_compensation
            * gyro_reframe::render::view_rotation(self.preview_view))
        .inverse();
        let tangent = (self.preview_view.fov.to_radians() * 0.5).tan();
        let aspect = f64::from(bounds.aspect_ratio());
        let mut points = Vec::new();
        for yaw in [
            target.yaw - target.half_width_deg,
            target.yaw + target.half_width_deg,
        ] {
            for pitch in [
                (target.pitch - target.half_height_deg).max(-89.9),
                (target.pitch + target.half_height_deg).min(89.9),
            ] {
                let point = inverse
                    * SphericalTarget {
                        yaw,
                        pitch,
                        ..target
                    }
                    .direction();
                if point.z > 0.01 {
                    let u = 0.5 + point.x / point.z / tangent * 0.5;
                    let v = 0.5 - point.y / point.z / tangent * aspect * 0.5;
                    points.push(
                        bounds.min
                            + egui::vec2(u as f32 * bounds.width(), v as f32 * bounds.height()),
                    );
                }
            }
        }
        if points.len() == 4 {
            let mut region = egui::Rect::NOTHING;
            for point in points {
                region.extend_with(point);
            }
            region = region.intersect(bounds);
            if region.is_positive() {
                let color = if self.object_pause.is_some() {
                    Color32::from_rgb(242, 186, 112)
                } else {
                    ACCENT
                };
                ui.painter().rect_stroke(
                    region,
                    3.,
                    egui::Stroke::new(2_f32, color),
                    egui::StrokeKind::Inside,
                );
            }
        }
    }
}
