use super::Editor;
use super::icons::{Icon, IconButton};
use anyhow::{Context, Result, bail};
use eframe::egui::{self, Color32, RichText};
use gyro_reframe::model::*;
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const PROFILE_LIMIT: u64 = 16 * 1024 * 1024;
const NOTICE: Color32 = Color32::from_rgb(242, 186, 112);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) enum Tab {
    #[default]
    Frame,
    Track,
    Optics,
    Export,
}

fn tab_bar(ui: &mut egui::Ui, selected: &mut Tab) {
    let width = (ui.available_width() - 12.) / 4.;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.;
        for (tab, label) in [
            (Tab::Frame, "구도"),
            (Tab::Track, "추적"),
            (Tab::Optics, "보정"),
            (Tab::Export, "출력"),
        ] {
            let active = *selected == tab;
            let label = RichText::new(label).strong().color(if active {
                super::ACCENT
            } else {
                super::MUTED
            });
            if ui
                .add_sized([width, 32.], egui::Button::selectable(active, label))
                .clicked()
            {
                *selected = tab;
            }
        }
    });
}

// Keep the original flat JSON for non-embedded profiles. Older applications
// must reject a file-specific profile instead of dropping its curve and using
// a generic Standard correction.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct InsvProfile {
    insv_profile_version: u32,
    calibration: Calibration,
}

pub(super) fn decode_profile(bytes: &[u8]) -> Result<Calibration> {
    let value: serde_json::Value = serde_json::from_slice(bytes)?;
    if value.get("insv_profile_version").is_some() {
        let saved: InsvProfile = serde_json::from_slice(bytes)?;
        if saved.insv_profile_version != 1 || saved.calibration.embedded_guard.is_none() {
            bail!("지원하지 않는 INSV 보정 프로필이거나 커버 곡선이 누락됐습니다.");
        }
        return Ok(saved.calibration);
    }
    Ok(serde_json::from_slice(bytes)?)
}

pub(super) fn encode_profile(profile: &Calibration) -> Result<Vec<u8>> {
    if profile.embedded_guard.is_some() {
        Ok(serde_json::to_vec_pretty(&InsvProfile {
            insv_profile_version: 1,
            calibration: profile.clone(),
        })?)
    } else {
        Ok(serde_json::to_vec_pretty(profile)?)
    }
}

fn codec_name(codec: Codec) -> &'static str {
    match codec {
        Codec::H264 => "H.264 · MP4",
        Codec::H265 => "H.265 · MP4",
        Codec::ProRes => "ProRes · MOV",
    }
}

fn guard_name(guard: LensGuard) -> &'static str {
    match guard {
        LensGuard::None => "커버 없음",
        LensGuard::Standard => "표준 커버",
        LensGuard::Premium => "프리미엄 커버",
    }
}

/// Remember the first changed frame of a drag, including sliders whose value does
/// not change until after drag_started. Keyboard/text edits remain individual edits.
fn gesture_checkpoint(response: &egui::Response) -> bool {
    let id = response.id.with("inspector_undo_gesture");
    if response.drag_started() || response.drag_stopped() {
        response.ctx.data_mut(|data| data.remove::<bool>(id));
    }
    if !response.changed() {
        return false;
    }
    if response.dragged() {
        response.ctx.data_mut(|data| {
            if data.get_temp::<bool>(id).unwrap_or(false) {
                false
            } else {
                data.insert_temp(id, true);
                true
            }
        })
    } else {
        response.ctx.data_mut(|data| data.remove::<bool>(id));
        true
    }
}

fn absolute(path: &Path) -> Result<PathBuf> {
    Ok(fs::canonicalize(path).or_else(|_| std::path::absolute(path))?)
}

fn load_profile(path: &Path, current: &Project) -> Result<Calibration> {
    let file = fs::File::open(path).context("보정 프로필을 열 수 없습니다")?;
    if file.metadata()?.len() > PROFILE_LIMIT {
        bail!("보정 프로필은 16 MiB 이하여야 합니다");
    }
    let mut bytes = Vec::new();
    file.take(PROFILE_LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > PROFILE_LIMIT {
        bail!("보정 프로필은 16 MiB 이하여야 합니다");
    }
    let profile = decode_profile(&bytes).context("보정 프로필 JSON 형식이 올바르지 않습니다")?;
    let mut candidate = current.clone();
    candidate.calibration = profile.clone();
    candidate
        .validate()
        .context("보정 프로필의 값 또는 촬영 조건을 확인해 주세요")?;
    Ok(profile)
}

fn save_profile(path: &Path, project: &Project, project_path: Option<&Path>) -> Result<()> {
    if !path
        .extension()
        .is_some_and(|extension| extension.to_string_lossy().eq_ignore_ascii_case("json"))
    {
        bail!("보정 프로필은 .json 확장자로 저장해 주세요");
    }
    project.validate()?;
    let parent = fs::canonicalize(
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    let target = parent.join(path.file_name().context("프로필 파일 이름이 없습니다")?);
    let resolved_target = absolute(&target)?;
    if let Some(source) = &project.source {
        for protected in std::iter::once(source.path.as_path()).chain(source.second_path.as_deref())
        {
            if absolute(protected)? == resolved_target {
                bail!("보정 프로필로 원본 영상을 덮어쓸 수 없습니다");
            }
        }
    }
    if let Some(project_path) = project_path
        && absolute(project_path)? == resolved_target
    {
        bail!("보정 프로필로 편집 프로젝트를 덮어쓸 수 없습니다");
    }
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let temporary = parent.join(format!(".gyro-profile-{}-{nonce}.tmp", std::process::id()));
    let result = (|| -> Result<()> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(&encode_profile(&project.calibration)?)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, &target).context("보정 프로필을 저장할 수 없습니다")?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

impl Editor {
    fn apply_optical_profile(&mut self, profile: Calibration) {
        self.remember();
        self.stop_live_tracking();
        self.project.calibration = profile;
        self.generation += 1;
        self.preview_signature.clear();
    }

    fn inspector_history(&mut self, mut previous: Project) {
        self.finish_manual_segment(Some(&mut previous));
        self.push_history(previous);
        self.preview_signature.clear();
    }

    pub(super) fn inspector(&mut self, ctx: &egui::Context) {
        let compact = ctx.content_rect().width() <= 1030.;
        egui::SidePanel::right("inspector")
            .default_width(if compact { 302. } else { 326. })
            .width_range(if compact { 302. ..=326. } else { 310. ..=400. })
            .resizable(true)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(23, 27, 34))
                    .inner_margin(egui::Margin::symmetric(12, 10)),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8., 7.);
                ui.spacing_mut().button_padding = egui::vec2(9., 5.);
                ui.spacing_mut().interact_size.y = 28.;
                ui.spacing_mut().slider_width = 135.;
                if self.input_blocked() {
                    ui.disable();
                }
                tab_bar(ui, &mut self.tab);
                ui.add_space(3.);
                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt(("inspector_scroll", self.tab))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        match self.tab {
                            Tab::Frame => self.inspector_frame(ui),
                            Tab::Track => self.inspector_track(ui),
                            Tab::Optics => self.inspector_optics(ui),
                            Tab::Export => self.inspector_export(ui),
                        }
                    });
            });
        if !self.pending_close && self.error.is_none() {
            self.measured_calibration_dialog(ctx);
        }
    }

    fn inspector_frame(&mut self, ui: &mut egui::Ui) {
        self.inspector_aspect(ui);
        ui.separator();
        ui.label(RichText::new("카메라 앵글").strong().size(16.));
        ui.label(
            RichText::new("드래그로 회전 · 휠로 화각 조절")
                .small()
                .color(super::MUTED),
        );
        if self.view.yaw.is_finite() {
            self.view.yaw = (self.view.yaw + 180.).rem_euclid(360.) - 180.;
        }
        if self.view.roll.is_finite() {
            self.view.roll = (self.view.roll + 180.).rem_euclid(360.) - 180.;
        }
        let slider_width = (ui.available_width() - 128.).max(90.);
        ui.spacing_mut().slider_width = slider_width;
        let responses = [
            ("좌우", &mut self.view.yaw, -180. ..=180.),
            ("상하", &mut self.view.pitch, -90. ..=90.),
            ("회전", &mut self.view.roll, -180. ..=180.),
            ("화각", &mut self.view.fov, 10. ..=170.),
        ]
        .map(|(label, value, range)| {
            ui.horizontal(|ui| {
                ui.add_sized([32., 28.], egui::Label::new(label));
                ui.add(egui::Slider::new(value, range).suffix("°"))
            })
            .inner
        });
        let view_changed = responses.iter().any(egui::Response::changed);
        if responses[..2].iter().any(egui::Response::changed) {
            self.stop_live_tracking();
        }
        if view_changed {
            self.follow_keys = false;
        }
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    !self.selecting_target && !self.record_manual && self.object_pause.is_none(),
                    IconButton::new(Icon::Keyframe, "앵글 기록  K")
                        .fill(Color32::from_rgb(33, 73, 68))
                        .text_color(super::ACCENT),
                )
                .on_hover_text("현재 위치에 앵글 키프레임을 추가하거나 갱신합니다.")
                .clicked()
            {
                self.add_camera_key();
            }
            if ui.button("초기화").clicked() {
                self.stop_live_tracking();
                self.view = View::default();
                self.follow_keys = false;
            }
        });
        if ui
            .add_enabled(
                !self.record_manual && self.object_pause.is_none(),
                egui::Checkbox::new(&mut self.follow_keys, "키프레임 경로 따라 재생"),
            )
            .changed()
            && self.follow_keys
        {
            self.view = self.project.view_at(self.playhead);
            self.preview_signature.clear();
        }
        ui.label(
            RichText::new(if self.object_pause.is_some() {
                "대상을 다시 찾는 동안 녹화를 기다립니다"
            } else if self.record_manual {
                if self.playing {
                    "녹화 중 · 현재 앵글과 편집을 저장합니다"
                } else {
                    "녹화 대기 · 일시 정지 중"
                }
            } else {
                "하단 녹화 시작으로 재생 중 편집을 기록하세요"
            })
            .small()
            .color(if self.record_manual || self.object_pause.is_some() {
                Color32::from_rgb(255, 127, 135)
            } else {
                super::MUTED
            }),
        );

        ui.separator();
        ui.label(RichText::new("수평 보정").strong());
        let previous_mode = self.preview_stabilization;
        egui::ComboBox::from_id_salt("stabilization")
            .selected_text(match self.preview_stabilization {
                Stabilization::Off => "끄기",
                Stabilization::Lock => "방향 고정",
                Stabilization::Horizon => "수평 유지",
            })
            .show_ui(ui, |ui| {
                for (mode, label) in [
                    (Stabilization::Off, "끄기"),
                    (Stabilization::Lock, "방향 고정"),
                    (Stabilization::Horizon, "수평 유지"),
                ] {
                    ui.selectable_value(&mut self.preview_stabilization, mode, label);
                }
            });
        if previous_mode != self.preview_stabilization {
            if !self.record_manual && self.object_pause.is_none() {
                self.remember();
                if self.project.stabilization_keyframes.is_empty() {
                    self.project.stabilization = self.preview_stabilization;
                } else {
                    self.project
                        .set_stabilization_keyframe(self.playhead, self.preview_stabilization);
                }
            } else {
                self.capture_manual();
            }
            self.preview_signature.clear();
        }
        ui.label(RichText::new("녹화 중 바꾸면 그 시점부터 적용됩니다. 타임라인의 주황색 표시는 수평 보정 변경입니다.").small().color(super::MUTED));
        if !self.project.stabilization_keyframes.is_empty() {
            ui.collapsing(
                format!(
                    "수평 보정 기록 {}개",
                    self.project.stabilization_keyframes.len()
                ),
                |ui| {
                    let keys = self.project.stabilization_keyframes.clone();
                    for key in keys {
                        ui.horizontal(|ui| {
                            let label = match key.mode {
                                Stabilization::Off => "끄기",
                                Stabilization::Lock => "방향 고정",
                                Stabilization::Horizon => "수평 유지",
                            };
                            if ui
                                .selectable_label(
                                    (self.playhead - key.time).abs() < 0.05,
                                    format!("{} · {label}", super::timecode(key.time)),
                                )
                                .clicked()
                            {
                                self.stop_manual_recording();
                                self.playhead = key.time;
                                self.playing = false;
                                self.view = self.project.view_at(key.time);
                                self.preview_stabilization = key.mode;
                                self.follow_keys = true;
                                self.generation += 1;
                            }
                            if ui
                                .add(
                                    IconButton::new(Icon::Close, "수평 보정 기록 삭제")
                                        .small()
                                        .icon_only(),
                                )
                                .clicked()
                            {
                                self.stop_manual_recording();
                                self.remember();
                                self.project
                                    .stabilization_keyframes
                                    .retain(|event| event.time != key.time);
                                self.preview_stabilization =
                                    self.project.stabilization_at(self.playhead);
                                self.preview_signature.clear();
                            }
                        });
                    }
                },
            );
        }
    }

    fn inspector_aspect(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("화면 비율").strong());
        let width = (ui.available_width() - 16.) / 3.;
        ui.horizontal(|ui| {
            for (name, w, h) in [
                ("16:9", 1920, 1080),
                ("9:16", 1080, 1920),
                ("1:1", 1080, 1080),
            ] {
                let active = u64::from(self.project.export.width) * u64::from(h)
                    == u64::from(self.project.export.height) * u64::from(w);
                if ui
                    .add_sized([width, 30.], egui::Button::selectable(active, name))
                    .clicked()
                    && !active
                {
                    self.remember();
                    self.project.export.width = w;
                    self.project.export.height = h;
                    self.preview_signature.clear();
                }
            }
        });
    }

    fn inspector_track(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("대상 따라가기").strong().size(16.));
        let can_track = self.project.source.is_some()
            && self.busy.is_none()
            && self.playhead < self.project.trim_end;
        let can_live =
            can_track && self.texture.is_some() && self.playhead >= self.project.trim_start;
        let object_button = ui.add_enabled(can_live, egui::Button::new(RichText::new("클릭으로 추적 녹화").strong().color(super::ACCENT)).fill(Color32::from_rgb(33,73,68)).min_size(egui::vec2(ui.available_width(), 34.)))
            .on_hover_text("추적할 사람이나 사물을 한 번 클릭하세요. 잠시 가려지면 같은 대상을 다시 찾아 녹화를 이어갑니다.");
        self.object_smoke_button(&object_button);
        if object_button.clicked() {
            self.select_object_target();
        }
        let tracking_button = ui
            .add_enabled(
                can_live,
                egui::Button::new("영역을 지정해 추적 녹화")
                    .min_size(egui::vec2(ui.available_width(), 32.)),
            )
            .on_hover_text(
                "옷이나 얼굴처럼 무늬가 있는 영역을 드래그하면 재생하며 앵글을 녹화합니다.",
            );
        self.smoke_tracking_button(&tracking_button);
        if tracking_button.clicked() {
            self.select_tracking_target();
        }
        if !can_live
            && self.project.source.is_some()
            && self.busy.is_none()
            && (self.playhead < self.project.trim_start || self.playhead >= self.project.trim_end)
            && ui.button("구간 시작으로 이동").clicked()
        {
            self.stop_manual_recording();
            self.stop_live_tracking();
            self.playing = false;
            self.playhead = self.project.trim_start;
            self.view = self.project.view_at(self.playhead);
            self.preview_stabilization = self.project.stabilization_at(self.playhead);
            self.follow_keys = true;
            self.generation += 1;
            self.preview_signature.clear();
        }
        if self.live_tracking.is_some() && ui.button("추적 해제 · 직접 앵글 조절").clicked()
        {
            self.stop_live_tracking();
        }
        if self.selecting_target {
            ui.colored_label(
                super::ACCENT,
                if self.selecting_object {
                    "미리보기에서 대상을 클릭하세요 · Esc 취소"
                } else {
                    "미리보기에서 영역을 드래그하세요 · Esc 취소"
                },
            );
        } else if let Some(feedback) = &self.tracking_feedback {
            ui.label(RichText::new(feedback).small().color(super::ACCENT));
        }
        ui.separator();
        self.tracking_position_controls(ui);
        ui.separator();
        if super::composition_ui::motion_controls(ui, &mut self.tracking_response) {
            self.composition_revision = self.composition_revision.wrapping_add(1);
            self.preview_signature.clear();
        }
        ui.collapsing("재탐색 / 고급 추적", |ui| {
            ui.add_enabled(self.live_tracking.is_none(), egui::Slider::new(&mut self.object_search_seconds, 1.0..=15.).text("다시 찾기").suffix("초"));
            ui.label(RichText::new(format!("마지막 방향 {:.0}° 안에서 외형을 두 번 확인합니다.", gyro_reframe::object_tracking::NEARBY_SEARCH_RADIUS_DEG)).small().color(super::MUTED));
            if ui.add_enabled(can_track, egui::Button::new("현재 화면 중앙의 대상 추적")).clicked() { self.launch_track(false); }
            if ui.add_enabled(can_track, egui::Button::new("자동 프레이밍 (대비 / 색상)")).clicked() { self.launch_track(true); }
            ui.label(RichText::new("클릭 추적은 대상을 다시 찾으면 녹화를 이어갑니다. 영역 추적은 최종 상실 시 중지합니다. 방향을 직접 움직이면 추적이 해제됩니다.").small().color(super::MUTED));
        });
    }

    fn inspector_optics(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("광학 보정").strong());
        let embedded: Vec<Calibration> = self
            .telemetry
            .calibration
            .iter()
            .chain(self.telemetry.calibration_alternatives.iter())
            .cloned()
            .collect();
        if !embedded.is_empty()
            && let Some(next) =
                super::guard_ui::projection_picker(ui, &self.project.calibration, &embedded)
        {
            let mut candidate = self.project.clone();
            candidate.calibration = next;
            match candidate.validate() {
                Ok(()) => self.apply_optical_profile(candidate.calibration),
                Err(error) => self.error = Some(format!("보정값을 적용할 수 없습니다: {error:#}")),
            }
        }
        let optical_before = self.project.clone();
        let mut optical_changed = false;
        let mut optical_checkpoint = false;
        let old_camera = self.project.calibration.camera;
        egui::ComboBox::from_id_salt("camera")
            .selected_text(format!("{:?}", self.project.calibration.camera))
            .show_ui(ui, |ui| {
                for camera in [
                    CameraModel::Unknown,
                    CameraModel::X3,
                    CameraModel::X4,
                    CameraModel::X5,
                ] {
                    let response = ui.selectable_value(
                        &mut self.project.calibration.camera,
                        camera,
                        format!("{camera:?}"),
                    );
                    optical_changed |= response.changed();
                    optical_checkpoint |= response.changed();
                }
            });
        if old_camera != self.project.calibration.camera {
            let profile = &mut self.project.calibration;
            profile.embedded_guard = None;
            profile.guard_correction = false;
        }
        let profiles = self
            .telemetry
            .provenance
            .embedded_optical_profiles
            .as_deref()
            .unwrap_or_default();
        if super::guard_ui::guard_controls(ui, &mut self.project.calibration, profiles) {
            optical_changed = true;
            optical_checkpoint = true;
        }
        if self.project.calibration.camera == CameraModel::X5
            && matches!(self.project.calibration.lens_type, Some(115 | 156))
            && self.project.calibration.reference_guard == LensGuard::None
        {
            ui.small("기준 프로필 · 종류 미확인");
        } else {
            ui.small(format!(
                "기준 프로필 · {}",
                guard_name(self.project.calibration.reference_guard)
            ));
        }
        ui.collapsing("보정 프로필 상세",|ui|{
            ui.label(RichText::new(&self.project.calibration.name).small());
            if self.project.calibration.embedded_guard.is_none() && self.project.calibration.guard_correction {
                ui.small("SDK 분석에서 복원한 범용값을 사용합니다. 기기별 실측값과 차이가 있을 수 있습니다.");
            }
        });
        if !self.project.calibration.verified {
            ui.colored_label(NOTICE, "보정 결과를 실제 영상으로 확인해 주세요.");
        }
        if let Some(report) = &self.project.calibration.measurement {
            ui.collapsing("실측 보정 근거", |ui| {
                        ui.label(&report.session.provenance);
                        for (index, lens) in report.lenses.iter().enumerate() {
                            ui.label(format!("렌즈 {} · 학습 {:.3}px / 검증 {:.3}px RMS", index + 1, lens.training.rms_px, lens.validation.rms_px));
                            ui.label(format!("검증 최대 {:.3}px · 측정각 {:.1}°", lens.validation.max_px, lens.validation_coverage.max_angle_deg));
                            let measured = lens.training_coverage.max_angle_deg.min(lens.validation_coverage.max_angle_deg);
                            ui.label(format!("측정 밖 가장자리 외삽 {:.2}°", (lens.geometry.fov * 0.5 - measured).max(0.)));
                        }
                        ui.label(RichText::new("입력한 광선·렌즈 자세를 기준으로 계산한 오차입니다. 독립된 실사 품질 인증은 아닙니다.").small().color(NOTICE));
                    });
        }
        ui.collapsing("렌즈 / 스티칭 조정", |ui| {
            for (index, lens) in self.project.calibration.lenses.iter_mut().enumerate() {
                ui.push_id(index, |ui| {
                    ui.label(format!("렌즈 {}", index + 1));
                    if let Some(mei) = &lens.mei {
                        ui.label(RichText::new("Mei 투영 · 실험 보정").small().color(NOTICE));
                        ui.label(
                            RichText::new(format!(
                                "초점 {:.4} / {:.4} · ξ {:.3}",
                                mei.focal[0], mei.focal[1], mei.xi
                            ))
                            .small(),
                        );
                    } else {
                        ui.label(
                            RichText::new(if lens.radial.is_empty() {
                                "등거리 투영"
                            } else {
                                "다항식 투영"
                            })
                            .small()
                            .color(super::MUTED),
                        );
                    }
                    let mut responses = vec![
                        ui.add(egui::Slider::new(&mut lens.fov, 180.0..=240.).text("화각")),
                        ui.add_enabled(
                            lens.mei.is_none(),
                            egui::Slider::new(&mut lens.radius, 0.01..=2.).text("반경"),
                        ),
                    ];
                    for (axis, label) in [(0, "중심 X"), (1, "중심 Y")] {
                        responses.push(
                            ui.add(
                                egui::DragValue::new(&mut lens.center[axis])
                                    .range(-1.0..=2.)
                                    .speed(0.001)
                                    .prefix(format!("{label} ")),
                            ),
                        );
                    }
                    for (axis, label) in [(0, "좌우"), (1, "상하"), (2, "회전")] {
                        responses.push(
                            ui.add(
                                egui::DragValue::new(&mut lens.rotation[axis])
                                    .range(-360.0..=360.)
                                    .clamp_existing_to_range(false)
                                    .speed(0.02)
                                    .prefix(format!("{label} ")),
                            ),
                        );
                    }
                    for response in responses {
                        optical_changed |= response.changed();
                        optical_checkpoint |= gesture_checkpoint(&response);
                    }
                });
            }
            let response = ui.add(
                egui::Slider::new(&mut self.project.calibration.seam_blend_deg, 0.1..=30.)
                    .text("이음새 블렌드"),
            );
            optical_changed |= response.changed();
            optical_checkpoint |= gesture_checkpoint(&response);
        });
        if optical_changed {
            self.stop_live_tracking();
            self.generation += 1;
            self.project.calibration.verified = false;
            self.project.calibration.measurement = None;
            if optical_checkpoint {
                self.inspector_history(optical_before);
            } else {
                self.dirty = true;
                self.preview_signature.clear();
            }
        }
        ui.horizontal(|ui| {
            if ui.button("프로필 불러오기").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("Calibration", &["json"])
                    .pick_file()
            {
                match load_profile(&path, &self.project) {
                    Ok(profile) => {
                        self.apply_optical_profile(profile);
                        self.status = "보정 프로필을 불러왔습니다".into();
                    }
                    Err(error) => self.error = Some(format!("{error:#}")),
                }
            }
            if ui.button("프로필 저장").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("Calibration", &["json"])
                    .set_file_name("lens-calibration.json")
                    .save_file()
            {
                match save_profile(&path, &self.project, self.project_path.as_deref()) {
                    Ok(()) => self.status = "보정 프로필을 저장했습니다".into(),
                    Err(error) => self.error = Some(format!("{error:#}")),
                }
            }
        });
        if ui
            .button("실측 세션으로 프로필 계산")
            .on_hover_text("알려진 광선 방향과 원본 렌즈 픽셀을 기록한 JSON 세션을 선택합니다.")
            .clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("Measured calibration session", &["json"])
                .pick_file()
        {
            match crate::calibration_io::load_session(&path)
                .and_then(|session| gyro_reframe::calibration::fit(&session))
            {
                Ok(result) => self.pending_calibration = Some(result),
                Err(error) => {
                    self.error = Some(format!("실측 프로필을 계산할 수 없습니다: {error:#}"))
                }
            }
        }

        ui.collapsing("센서 진단 / 시차", |ui| {
                let previous = self.project.clone();
                let response = ui.add(egui::DragValue::new(&mut self.project.imu_offset_seconds).range(-60.0..=60.).clamp_existing_to_range(false).speed(0.001).prefix("센서 시차 ").suffix(" s"));
                if response.changed() { if gesture_checkpoint(&response) { self.inspector_history(previous); } else { self.dirty = true; self.preview_signature.clear(); } }
                ui.label(format!("자이로 / 가속도 {}개 샘플", self.telemetry.samples.len()));
                ui.collapsing("메타데이터 진단", |ui| {
                    let provenance = &self.telemetry.provenance;
                    if let Some(raw) = provenance.offset_state_raw {
                        let label = match raw { 0 => "일반", 4 | 5 if self.telemetry.camera == CameraModel::X5 => "커버 장착 감지 · 종류 미확인", 4 => "표준 설정", 5 => "프리미엄 설정", 6 => "자동", _ => "기타 / 미확인" };
                        ui.label(format!("기록된 커버 설정: {label} ({raw})"));
                    }
                    if let Some(raw) = provenance.guard_detected_type_raw {
                        let label = match raw { 1 | 2 if self.telemetry.camera == CameraModel::X5 => "커버 감지 · 종류 미확인", 1 => "플라스틱", 2 => "유리", 3 => "커버 없음", 4 => "플라스틱 / 유리 평균", _ => "기타 / 미확인" };
                        ui.label(format!("기록된 자동 판별: {label} ({raw})"));
                    }
                    if let Some(profiles) = &provenance.embedded_optical_profiles {
                        ui.label(format!("파일 내 광학 프로필: {}종", profiles.len()));
                        for profile in profiles {
                            let fov = profile.full_fov_degrees.map(|value| format!("{value:.1}°")).unwrap_or_else(|| "미기록".into());
                            ui.label(format!("{} · FOV {fov}", profile.name));
                        }
                        ui.label("렌즈 / 스티칭 보정에서 지원하는 커버를 선택하면 원본 곡선을 적용할 수 있습니다.");
                    }
                    ui.label("촬영 설정 힌트만으로 실제 장착 커버나 보정 품질을 확정할 수 없습니다.");
                    for warning in &self.telemetry.warnings { ui.colored_label(NOTICE, warning); }
                });
                });

        if self.project.source.is_some() {
            let previous = self.project.clone();
            let mut changed = false;
            ui.collapsing("원본 영상", |ui| {
                let source = self.project.source.as_mut().unwrap();
                ui.label(source.path.display().to_string());
                ui.label(format!("{:.2}s · {:.3}fps", source.duration, source.fps));
                let old = source.layout;
                egui::ComboBox::from_id_salt("layout")
                    .selected_text(match source.layout {
                        SourceLayout::Equirectangular => "360 파노라마",
                        SourceLayout::DualFisheye => "좌우 반구 영상",
                        SourceLayout::DualTracks => "한 파일 · 두 영상 트랙",
                        SourceLayout::DualFiles => "두 렌즈 파일",
                    })
                    .show_ui(ui, |ui| {
                        for (layout, label) in [
                            (SourceLayout::Equirectangular, "360 파노라마"),
                            (SourceLayout::DualFisheye, "좌우 반구 영상"),
                            (SourceLayout::DualTracks, "한 파일 · 두 영상 트랙"),
                            (SourceLayout::DualFiles, "두 렌즈 파일"),
                        ] {
                            ui.selectable_value(&mut source.layout, layout, label);
                        }
                    });
                if source.layout != old
                    && source.layout == SourceLayout::DualFiles
                    && source.second_path.is_none()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Second lens", &["insv", "mp4", "mov", "mkv"])
                        .pick_file()
                    {
                        source.second_path = Some(path);
                    } else {
                        source.layout = old;
                    }
                }
                changed |= source.layout != old;
                if source.layout == SourceLayout::DualTracks {
                    changed |= ui
                        .checkbox(&mut source.rear_first, "영상 트랙 순서 바꾸기")
                        .changed();
                }
                if let Some(path) = &source.second_path {
                    ui.label(RichText::new(path.display().to_string()).small());
                }
                if ui.button("두 번째 렌즈 파일 지정").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("Video", &["insv", "mp4", "mov", "mkv"])
                        .pick_file()
                {
                    source.second_path = Some(path);
                    source.layout = SourceLayout::DualFiles;
                    changed = true;
                }
            });
            if changed {
                self.stop_live_tracking();
                self.inspector_history(previous);
                self.playing = false;
                if let Some(audio) = self.audio.as_mut() {
                    audio.pause();
                }
                self.audio_running = false;
                self.generation += 1;
            }
        }
    }

    fn inspector_export(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("영상 내보내기").strong().size(16.));
        let duration = (self.project.trim_end - self.project.trim_start).max(0.);
        egui::Frame::new()
            .fill(Color32::from_rgb(16, 19, 25))
            .inner_margin(10.)
            .corner_radius(6.)
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(
                    RichText::new(super::export_ui::size_label(&self.project.export))
                        .strong()
                        .size(20.)
                        .color(super::ACCENT),
                );
                ui.label(
                    RichText::new(format!(
                        "{duration:.2}초  ·  {:.2} fps  ·  {}",
                        self.project.export.fps,
                        codec_name(self.project.export.codec)
                    ))
                    .color(super::MUTED),
                );
                ui.small(format!(
                    "{} — {}",
                    super::timecode(self.project.trim_start),
                    super::timecode(self.project.trim_end)
                ));
            });
        let ready = self.project.source.is_some()
            && self.busy.is_none()
            && duration > 0.
            && self.project.export.output_dimensions().is_ok();
        if ui
            .add_enabled(
                ready,
                egui::Button::new(
                    RichText::new("내보내기")
                        .strong()
                        .color(Color32::from_rgb(16, 19, 25)),
                )
                .fill(super::ACCENT)
                .min_size(egui::vec2(ui.available_width(), 38.)),
            )
            .clicked()
        {
            self.launch_export();
        }
        ui.add_space(4.);
        ui.label(RichText::new("파일 설정").strong());
        let previous = self.project.clone();
        let mut changed = false;
        let mut checkpoint = false;
        ui.horizontal(|ui| {
            ui.label("코덱");
            egui::ComboBox::from_id_salt("codec")
                .width(128.)
                .selected_text(codec_name(self.project.export.codec))
                .show_ui(ui, |ui| {
                    for codec in [Codec::H264, Codec::H265, Codec::ProRes] {
                        let response = ui.selectable_value(
                            &mut self.project.export.codec,
                            codec,
                            codec_name(codec),
                        );
                        changed |= response.changed();
                        checkpoint |= response.changed();
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label("해상도");
            for (index, dimension) in [
                &mut self.project.export.width,
                &mut self.project.export.height,
            ]
            .into_iter()
            .enumerate()
            {
                if index == 1 {
                    ui.label("×");
                }
                let response = ui.add(
                    egui::DragValue::new(&mut *dimension)
                        .range(2..=8192)
                        .speed(2)
                        .max_decimals(0),
                );
                if response.changed() {
                    *dimension = (*dimension).clamp(2, 8192) / 2 * 2;
                }
                changed |= response.changed();
                checkpoint |= gesture_checkpoint(&response);
            }
        });
        let fps = ui
            .horizontal(|ui| {
                ui.label("프레임률");
                let fps = ui.add(
                    egui::DragValue::new(&mut self.project.export.fps)
                        .range(1.0..=240.)
                        .max_decimals(3)
                        .suffix(" fps"),
                );
                if let Some(src) = &self.project.source
                    && (1. ..=240.).contains(&src.fps)
                    && ui
                        .small_button("원본과 동일")
                        .on_hover_text(format!("{:.3} fps", src.fps))
                        .clicked()
                    && self.project.export.fps != src.fps
                {
                    self.project.export.fps = src.fps;
                    changed = true;
                    checkpoint = true;
                }
                fps
            })
            .inner;
        changed |= fps.changed();
        checkpoint |= gesture_checkpoint(&fps);
        let quality = ui
            .add_enabled(
                self.project.export.codec != Codec::ProRes,
                egui::Slider::new(&mut self.project.export.crf, 0..=51).text("CRF"),
            )
            .on_hover_text("수치가 낮을수록 화질이 높아지고 파일이 커집니다.");
        changed |= quality.changed();
        checkpoint |= gesture_checkpoint(&quality);
        if self.project.export.codec == Codec::ProRes {
            ui.label(RichText::new("ProRes HQ · MOV").small().color(super::MUTED));
        }
        let effects = super::export_ui::controls(ui, &mut self.project.export);
        if changed {
            if checkpoint || effects {
                self.inspector_history(previous);
            } else {
                self.dirty = true;
                self.preview_signature.clear();
            }
        } else if effects {
            // Encoding-only changes must not cut a live tracking take.
            self.push_history(previous);
        }
    }

    fn measured_calibration_dialog(&mut self, ctx: &egui::Context) {
        let Some(result) = self.pending_calibration.as_ref() else {
            return;
        };
        let mut apply = false;
        let mut dismiss = false;
        let modal = egui::Modal::new(egui::Id::new("measured_calibration_result")).show(ctx, |ui| {
            ui.set_width((ctx.content_rect().width() - 64.).clamp(260., 560.));
            ui.label(RichText::new("실측 프로필 계산 결과").strong().size(18.));
            egui::ScrollArea::vertical().max_height((ctx.content_rect().height() - 110.).max(80.)).show(ui, |ui| {
            ui.label(RichText::new(&result.calibration.name).strong());
            ui.label(format!("{:?} · {}", result.calibration.camera, guard_name(result.calibration.guard)));
            ui.label(&result.report.session.provenance);
            for (index, lens) in result.report.lenses.iter().enumerate() {
                ui.separator();
                ui.label(format!("렌즈 {} · 학습 {}점 / 검증 {}점", index + 1, lens.training.count, lens.validation.count));
                ui.label(format!("RMS 학습 {:.3}px · 검증 {:.3}px · 검증 최대 {:.3}px", lens.training.rms_px, lens.validation.rms_px, lens.validation.max_px));
                ui.label(format!("측정 최대각 학습 {:.1}° · 검증 {:.1}°", lens.training_coverage.max_angle_deg, lens.validation_coverage.max_angle_deg));
                let measured = lens.training_coverage.max_angle_deg.min(lens.validation_coverage.max_angle_deg);
                ui.label(format!("선언 시야각까지 가장자리 외삽 {:.2}° (최대 허용 5°)", (lens.geometry.fov * 0.5 - measured).max(0.)));
            }
            ui.separator();
            ui.label("렌즈 자세와 광선 방향은 입력값입니다. 실제 촬영 결과를 확인한 뒤 프로필을 저장하세요.");
            ui.horizontal(|ui| {
                apply = ui.add_enabled(self.busy.is_none(), egui::Button::new("프로젝트에 적용")).clicked();
                dismiss = ui.button("닫기").clicked();
            });
            });
        });
        if apply {
            let result = self.pending_calibration.take().unwrap();
            let mut candidate = self.project.clone();
            candidate.calibration = result.calibration;
            match candidate.validate() {
                Ok(()) => {
                    self.apply_optical_profile(candidate.calibration);
                    self.status = "실측 프로필을 적용했습니다. 실제 영상을 확인해 주세요.".into();
                }
                Err(error) => {
                    self.error = Some(format!("실측 프로필을 적용할 수 없습니다: {error:#}"))
                }
            }
        } else if dismiss || modal.should_close() {
            self.pending_calibration = None;
        }
    }
}
