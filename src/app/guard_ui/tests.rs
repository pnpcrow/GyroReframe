//! Exercise the actual narrow inspector controls through egui pointer input.
//! Text comes from the rendered galley; no widget response or profile mutation
//! is injected to simulate clicking, and no native window/model/files are needed.
use super::guard_controls;
use eframe::egui::{self, Event, Modifiers, PointerButton, Pos2, Rect, Vec2};
use gyro_reframe::{
    model::{Calibration, CameraModel, LensGuard},
    optics::EmbeddedGuard,
    telemetry::EmbeddedOpticalProfile,
};

const CORRECTION_LABEL: &str = "촬영 커버에 맞춰 추가 보정";

fn bare(camera: CameraModel, lens_type: u32) -> Calibration {
    Calibration {
        camera,
        lens_type: Some(lens_type),
        guard: LensGuard::None,
        reference_guard: LensGuard::None,
        guard_correction: false,
        ..Calibration::default()
    }
}

fn file_profiles() -> Vec<EmbeddedOpticalProfile> {
    // Positive, distinct synthetic linear curves are sufficient to exercise
    // source selection. They do not claim to calibrate a physical lens cover.
    [
        ("bare", 0.03, 200.),
        ("ProtectorA", 0.0315, 196.),
        ("ProtectorS", 0.032, 194.),
    ]
    .map(|(name, slope, fov)| EmbeddedOpticalProfile {
        name: name.into(),
        polynomial: Some([0., slope, 0., 0., 0., 0.]),
        full_fov_degrees: Some(fov),
    })
    .into()
}

fn text_shapes(shape: &egui::Shape, clip: Rect, output: &mut Vec<(String, Rect)>) {
    match shape {
        egui::Shape::Text(text) => {
            // The logical text survives missing Korean glyphs in the built-in
            // headless font. The actual layout rect supplies screen coordinates.
            let rect = text.galley.rect.translate(text.pos.to_vec2());
            let visible = rect.intersect(clip);
            if visible.is_positive() {
                output.push((text.galley.job.text.clone(), visible));
            }
        }
        egui::Shape::Vec(shapes) => {
            for shape in shapes {
                text_shapes(shape, clip, output);
            }
        }
        _ => {}
    }
}

struct Probe {
    ctx: egui::Context,
    profile: Calibration,
    profiles: Vec<EmbeddedOpticalProfile>,
    time: f64,
    text: Vec<(String, Rect)>,
}

impl Probe {
    fn new(profile: Calibration, profiles: Vec<EmbeddedOpticalProfile>) -> Self {
        let mut probe = Self {
            ctx: egui::Context::default(),
            profile,
            profiles,
            time: 0.,
            text: Vec::new(),
        };
        // Register geometry and initialize fonts before the first hit test.
        assert!(!probe.frame(Vec::new()));
        assert!(!probe.frame(Vec::new()));
        probe
    }

    fn frame(&mut self, events: Vec<Event>) -> bool {
        self.time += 1. / 60.;
        let ctx = self.ctx.clone();
        let mut changed = false;
        let output = ctx.run(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(285., 640.))),
                time: Some(self.time),
                focused: true,
                events,
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    changed |= guard_controls(ui, &mut self.profile, &self.profiles);
                });
            },
        );
        self.text.clear();
        for clipped in output.shapes {
            text_shapes(&clipped.shape, clipped.clip_rect, &mut self.text);
        }
        changed
    }

    fn text_center(&self, label: &str) -> Pos2 {
        let matches: Vec<_> = self
            .text
            .iter()
            .filter(|(text, _)| text == label)
            .map(|(_, rect)| *rect)
            .collect();
        assert_eq!(
            matches.len(),
            1,
            "Need one visible {label:?} widget at285px; rendered text={:?}",
            self.text.iter().map(|(text, _)| text).collect::<Vec<_>>()
        );
        let center = matches[0].center();
        assert!(center.x > 0. && center.x < 285.);
        assert!(center.y > 0. && center.y < 640.);
        center
    }

    fn click(&mut self, label: &str) -> bool {
        let position = self.text_center(label);
        let button = |pressed| Event::PointerButton {
            pos: position,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let on_press = self.frame(vec![Event::PointerMoved(position), button(true)]);
        let on_release = self.frame(vec![button(false)]);
        // Keep both input frames even if a widget changes on its press.
        let changed = on_press || on_release;
        assert!(
            !self.frame(Vec::new()),
            "An idle UI frame must not replace a saved profile"
        );
        changed
    }

    fn click_without_change(&mut self, label: &str) {
        let previous = serde_json::to_value(&self.profile).unwrap();
        assert!(
            !self.click(label),
            "Disabled/selected {label:?} must not report a change"
        );
        assert_eq!(serde_json::to_value(&self.profile).unwrap(), previous);
    }

    fn assert_embedded(&self, guard: LensGuard, name: &str, enabled: bool) {
        assert_eq!(self.profile.guard, guard);
        assert_eq!(self.profile.reference_guard, LensGuard::None);
        assert_eq!(self.profile.guard_correction, enabled);
        assert_eq!(self.profile.embedded_guard.as_ref().unwrap().name(), name);
        assert_eq!(self.profile.camera, CameraModel::X5);
        assert_eq!(self.profile.lens_type, Some(113));
    }
}

#[test]
fn actual_cover_buttons_prefer_file_profiles_and_checkbox_preserves_the_selected_pair() {
    let profile = bare(CameraModel::X5, 113);
    let profiles = file_profiles();
    assert!(EmbeddedGuard::from_profiles(&profile, LensGuard::Premium, &profiles).is_some());
    assert!(EmbeddedGuard::from_profiles(&profile, LensGuard::Standard, &profiles).is_some());
    let mut probe = Probe::new(profile, profiles);

    assert!(probe.click("프리미엄"));
    probe.assert_embedded(LensGuard::Premium, "ProtectorS", true);
    assert!(probe.click(CORRECTION_LABEL));
    probe.assert_embedded(LensGuard::Premium, "ProtectorS", false);
    assert!(probe.click(CORRECTION_LABEL));
    probe.assert_embedded(LensGuard::Premium, "ProtectorS", true);

    assert!(probe.click("표준"));
    probe.assert_embedded(LensGuard::Standard, "ProtectorA", true);
    assert!(probe.click("없음"));
    assert_eq!(probe.profile.guard, LensGuard::None);
    assert_eq!(probe.profile.reference_guard, LensGuard::None);
    assert!(!probe.profile.guard_correction);
    assert!(probe.profile.embedded_guard.is_none());
    probe.click_without_change(CORRECTION_LABEL);
}

#[test]
fn missing_or_invalid_file_premium_is_disabled_in_the_real_ui() {
    let mut empty = Probe::new(bare(CameraModel::X5, 113), Vec::new());
    empty.click_without_change("프리미엄");
    assert_eq!(empty.profile.guard, LensGuard::None);
    assert!(!empty.profile.guard_correction);
    assert!(empty.profile.embedded_guard.is_none());

    let mut profiles = file_profiles();
    profiles[2].polynomial = Some([0., -0.032, 0., 0., 0., 0.]);
    let mut malformed = Probe::new(bare(CameraModel::X5, 113), profiles);
    malformed.click_without_change("프리미엄");
    // Invalid S must not prevent using the independent valid A profile.
    assert!(malformed.click("표준"));
    malformed.assert_embedded(LensGuard::Standard, "ProtectorA", true);
    malformed.click_without_change("프리미엄");
}

#[test]
#[cfg(feature = "legacy-guard-curves")]
fn explicit_standard_source_radios_switch_between_file_and_generic_without_changing_cover() {
    let mut probe = Probe::new(bare(CameraModel::X5, 113), file_profiles());
    assert!(probe.click("표준"));
    probe.assert_embedded(LensGuard::Standard, "ProtectorA", true);
    assert!(probe.click("범용"));
    assert_eq!(probe.profile.guard, LensGuard::Standard);
    assert_eq!(probe.profile.reference_guard, LensGuard::None);
    assert!(probe.profile.embedded_guard.is_none());
    assert!(probe.profile.guard_correction);
    assert!(probe.click("INSV"));
    probe.assert_embedded(LensGuard::Standard, "ProtectorA", true);
    assert!(probe.click(CORRECTION_LABEL));
    probe.assert_embedded(LensGuard::Standard, "ProtectorA", false);
    probe.click_without_change("INSV");
    probe.assert_embedded(LensGuard::Standard, "ProtectorA", false);
}

#[test]
#[cfg(feature = "legacy-guard-curves")]
fn x4_generic_buttons_and_checkbox_do_not_adopt_x5_file_curves() {
    let mut probe = Probe::new(bare(CameraModel::X4, 71), file_profiles());
    for label in ["프리미엄", "표준"] {
        assert!(probe.click(label));
        assert!(probe.profile.guard_correction);
        assert!(probe.profile.embedded_guard.is_none());
        assert_eq!(probe.profile.reference_guard, LensGuard::None);
        assert!(probe.click(CORRECTION_LABEL));
        assert!(!probe.profile.guard_correction);
        assert!(probe.click(CORRECTION_LABEL));
        assert!(probe.profile.guard_correction);
    }
    assert_eq!(probe.profile.guard, LensGuard::Standard);
    assert!(probe.click("없음"));
    assert_eq!(probe.profile.guard, LensGuard::None);
    assert_eq!(probe.profile.lens_type, Some(71));
    assert!(!probe.profile.guard_correction);
    assert!(probe.profile.embedded_guard.is_none());
}

#[test]
fn rendering_an_existing_disabled_profile_never_replaces_its_saved_file_pair() {
    let mut profile = bare(CameraModel::X5, 113);
    let old_profiles = file_profiles();
    profile.guard = LensGuard::Standard;
    profile.embedded_guard =
        EmbeddedGuard::from_profiles(&profile, LensGuard::Standard, &old_profiles);
    profile.guard_correction = false;
    let previous = serde_json::to_value(&profile).unwrap();
    let mut replacement = old_profiles;
    replacement[1].polynomial = Some([0., 0.033, 0., 0., 0., 0.]);
    let mut probe = Probe::new(profile, replacement);
    assert_eq!(serde_json::to_value(&probe.profile).unwrap(), previous);
    probe.assert_embedded(LensGuard::Standard, "ProtectorA", false);
    probe.click_without_change("표준");
    probe.click_without_change("저장값");
    assert_eq!(serde_json::to_value(&probe.profile).unwrap(), previous);
}

#[test]
fn changing_projection_preserves_curve_seam_and_checkbox() {
    let mut initial = bare(CameraModel::X5, 113);
    initial.seam_blend_deg = 7.;
    let mut probe = Probe::new(initial, file_profiles());
    assert!(probe.click("프리미엄"));
    for enabled in [true, false] {
        if !enabled {
            assert!(probe.click(CORRECTION_LABEL));
        }
        let mut alternative = bare(CameraModel::X5, 113);
        alternative.name = "Other factory projection".into();
        let next = super::switch_projection(&probe.profile, alternative);
        assert_eq!(next.name, "Other factory projection");
        assert_eq!(next.embedded_guard, probe.profile.embedded_guard);
        assert_eq!(next.guard, LensGuard::Premium);
        assert_eq!(next.guard_correction, enabled);
        assert_eq!(next.seam_blend_deg, 7.);
    }
}

#[test]
fn profile_files_reject_missing_embedded_data_and_keep_old_flat_format_for_bare() {
    use super::super::inspector::{decode_profile, encode_profile};
    let mut profile = bare(CameraModel::X5, 113);
    let flat = encode_profile(&profile).unwrap();
    assert!(serde_json::from_slice::<Calibration>(&flat).is_ok());
    assert!(decode_profile(&flat).unwrap().embedded_guard.is_none());
    profile.guard = LensGuard::Standard;
    profile.guard_correction = true;
    profile.embedded_guard =
        EmbeddedGuard::from_profiles(&profile, profile.guard, &file_profiles());
    let wrapped = encode_profile(&profile).unwrap();
    assert!(serde_json::from_slice::<Calibration>(&wrapped).is_err());
    let loaded = decode_profile(&wrapped).unwrap();
    assert_eq!(loaded.embedded_guard, profile.embedded_guard);
    let mut invalid: serde_json::Value = serde_json::from_slice(&wrapped).unwrap();
    invalid["insv_profile_version"] = 2.into();
    assert!(decode_profile(&serde_json::to_vec(&invalid).unwrap()).is_err());
    invalid["insv_profile_version"] = 1.into();
    invalid["calibration"]["embedded_guard"] = serde_json::Value::Null;
    assert!(decode_profile(&serde_json::to_vec(&invalid).unwrap()).is_err());
}
