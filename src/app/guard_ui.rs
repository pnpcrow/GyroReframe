use eframe::egui::{self, Color32, RichText};
use gyro_reframe::{
    model::{Calibration, CameraModel, LensGuard},
    optics::{self, EmbeddedGuard},
    telemetry::EmbeddedOpticalProfile,
};

#[cfg(test)]
mod tests;

fn file_pair(
    profile: &Calibration,
    guard: LensGuard,
    profiles: &[EmbeddedOpticalProfile],
) -> Option<EmbeddedGuard> {
    EmbeddedGuard::from_profiles(profile, guard, profiles)
}

/// Resolve a deliberate change of cover. Opening an existing project does not
/// pass through this path, even when more metadata is available now.
fn select_guard(
    profile: &Calibration,
    desired: LensGuard,
    profiles: &[EmbeddedOpticalProfile],
) -> Option<Calibration> {
    let mut result = profile.clone();
    result.guard = desired;
    result.embedded_guard = file_pair(profile, desired, profiles);
    result.guard_correction = desired != result.reference_guard;
    if result.guard_correction
        && result.embedded_guard.is_none()
        && !optics::supports_calibration(&result)
    {
        return None;
    }
    Some(result)
}

/// Switching between the input's V1/V3 alternatives keeps a saved correction
/// and its enabled/disabled state. Never replace a stored pair in the background.
pub(super) fn switch_projection(current: &Calibration, mut next: Calibration) -> Calibration {
    next.guard = current.guard;
    next.embedded_guard = current.embedded_guard.clone();
    next.seam_blend_deg = current.seam_blend_deg;
    next.guard_correction = if current.embedded_guard.is_some() {
        current.guard_correction
    } else {
        next.guard != next.reference_guard
            && optics::supports_calibration(&next)
            && (current.guard == current.reference_guard || current.guard_correction)
    };
    next.verified = false;
    next
}

pub(super) fn projection_picker(
    ui: &mut egui::Ui,
    current: &Calibration,
    options: &[Calibration],
) -> Option<Calibration> {
    let mut change = None;
    let mut mei_available = false;
    ui.horizontal_wrapped(|ui| {
        for (index, candidate) in options.iter().enumerate() {
            let mei = candidate.lenses.iter().all(|lens| lens.mei.is_some());
            mei_available |= mei;
            let label = if !mei {
                "V1 등거리"
            } else if candidate.name.ends_with("(original)") {
                "V3 Mei 원본"
            } else {
                "V3 Mei"
            };
            let active = current.name == candidate.name
                && current.camera == candidate.camera
                && current.lens_type == candidate.lens_type;
            if ui
                .push_id(index, |ui| {
                    ui.selectable_label(active, label)
                        .on_hover_text(&candidate.name)
                        .clicked()
                })
                .inner
            {
                change = Some(switch_projection(current, candidate.clone()));
            }
        }
    });
    if mei_available
        && current.guard_correction
        && current.guard != current.reference_guard
        && current.lenses.iter().all(|lens| lens.mei.is_none())
    {
        ui.small("경계가 겹쳐 보이면 V3 Mei를 선택해 비교하세요.");
    }
    change
}

pub(super) fn guard_controls(
    ui: &mut egui::Ui,
    profile: &mut Calibration,
    profiles: &[EmbeddedOpticalProfile],
) -> bool {
    let mut changed = false;
    let notice = Color32::from_rgb(242, 186, 112);
    if profile.camera == CameraModel::X5 && matches!(profile.lens_type, Some(115 | 156)) {
        ui.colored_label(notice, "이 렌즈 번호로는 커버 종류를 구분할 수 없습니다.");
    }
    ui.label("촬영에 사용한 렌즈커버");
    ui.horizontal(|ui| {
        for (guard, text) in [
            (LensGuard::None, "없음"),
            (LensGuard::Standard, "표준"),
            (LensGuard::Premium, "프리미엄"),
        ] {
            let option = select_guard(profile, guard, profiles);
            let selected = profile.guard == guard;
            let response = ui
                .add_enabled(
                    selected || option.is_some(),
                    egui::Button::selectable(selected, text),
                )
                .on_disabled_hover_text(
                    "이 렌즈에 맞는 보정값이 없습니다. 해당 커버로 측정한 프로필을 불러오세요.",
                );
            if !selected
                && response.clicked()
                && let Some(next) = option
            {
                *profile = next;
                changed = true;
            }
        }
    });
    let different = profile.guard != profile.reference_guard;
    let generic = optics::supports_calibration(profile);
    let from_file = file_pair(profile, profile.guard, profiles);
    let stored = profile.embedded_guard.as_ref();
    let differs = stored.is_some() && stored != from_file.as_ref();
    if different && (from_file.is_some() || stored.is_some()) {
        let mut selection = None;
        ui.horizontal(|ui| {
            ui.label("보정값");
            if differs {
                ui.selectable_label(true, "저장값")
                    .on_hover_text("프로젝트 또는 불러온 프로필의 곡선을 유지합니다.");
            }
            if let Some(pair) = &from_file
                && ui.selectable_label(stored == Some(pair), "INSV").clicked()
                && stored != Some(pair)
            {
                selection = Some(Some(pair.clone()));
            }
            if generic
                && ui.selectable_label(stored.is_none(), "범용").clicked()
                && stored.is_some()
            {
                selection = Some(None);
            }
        });
        if let Some(pair) = selection {
            profile.embedded_guard = pair;
            profile.guard_correction = true;
            changed = true;
        }
    }
    let supported = generic || profile.embedded_guard.is_some();
    if let Some(pair) = &profile.embedded_guard {
        let source = if Some(pair) == from_file.as_ref() {
            "원본 INSV"
        } else {
            "저장된 INSV"
        };
        ui.small(format!(
            "{source} · {} · {:.1}°",
            pair.name(),
            pair.full_fov_degrees()
        ));
        let other = if profile.guard == LensGuard::Premium {
            LensGuard::Standard
        } else {
            LensGuard::Premium
        };
        if Some(pair) == from_file.as_ref()
            && file_pair(profile, other, profiles).is_some_and(|other| pair.same_projection(&other))
        {
            ui.colored_label(notice, "이 영상은 표준과 프리미엄의 보정값이 같습니다.");
        }
    } else if profile.camera == CameraModel::X5
        && profile.lens_type == Some(113)
        && file_pair(profile, LensGuard::Premium, profiles).is_none()
    {
        ui.small("이 원본에는 사용할 수 있는 프리미엄 보정값이 없습니다.");
    }
    let mut enabled = different && profile.guard_correction;
    if ui
        .add_enabled(
            supported && different,
            egui::Checkbox::new(&mut enabled, "촬영 커버에 맞춰 추가 보정"),
        )
        .changed()
    {
        profile.guard_correction = enabled;
        changed = true;
    }
    if !different
        && profile.camera == CameraModel::X5
        && matches!(profile.lens_type, Some(115 | 156))
        && profile.reference_guard == LensGuard::None
    {
        ui.small("원본 광학 모델 유지 · 추가 변환 없음");
    } else if !different {
        ui.small("기준 프로필과 같은 커버입니다.");
    } else if !supported {
        ui.colored_label(notice, "해당 커버로 측정한 프로필이 필요합니다.");
    } else if !enabled {
        ui.colored_label(notice, "추가 커버 보정이 꺼져 있습니다.");
    } else {
        let source = if profile.embedded_guard.is_some() {
            "INSV"
        } else {
            "범용"
        };
        ui.label(
            RichText::new(format!("{source} 커버 보정 적용 중"))
                .small()
                .color(super::ACCENT),
        );
    }
    changed
}
