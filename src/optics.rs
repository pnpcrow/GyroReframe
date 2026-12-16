//! Explicit per-file accessory projection and legacy generic accessory-angle conversion.
//!
//! Coefficient subset from OpenSpeleo/insta360-rs, src-rust/profile/curves.rs and
//! profile.rs, commit 7dd9b3ee7b6e54d6fc955b2eb40bcb3ade238e7e.
//! Copyright 2026 Underwater Speleological and Archaeological Heritage Institute.
//! Licensed under Apache-2.0; see third_party/insta360-rs/LICENSE.md and NOTICE.md.
//! Modified: selected seven physical quartics; implemented a new inverse-angle
//! composition and interpolation table. No vendor assets or native libraries are used.
//!
//! These are generic recovered physical curves, NOT measured guard calibration for
//! the user's unit. X3 curves are the HongJing/71 family. X5 Premium needs file data.
//! Tables use `legacy-guard-curves`, enabled in the default build. No SDK runtime.
use crate::model::{Calibration, CameraModel, LensGuard};
mod embedded;
pub use embedded::EmbeddedGuard;

/// One correction at a time, shared by CPU stitching and GPU lookup generation.
pub(crate) enum GuardMap {
    Generic(AngleMap),
    Embedded(EmbeddedGuard),
}
impl GuardMap {
    pub(crate) fn for_calibration(profile: &Calibration) -> Option<Self> {
        if !profile.guard_correction || profile.reference_guard == profile.guard {
            return None;
        }
        if let Some(pair) = &profile.embedded_guard {
            // An invalid snapshot must never silently select the legacy path.
            pair.validate_for(profile).ok()?;
            return Some(Self::Embedded(pair.clone()));
        }
        if !supports_calibration(profile) {
            return None;
        }
        AngleMap::new(profile.camera, profile.reference_guard, profile.guard).map(Self::Generic)
    }

    /// Returns the projection angle and the scale about the optical center after distortion.
    pub(crate) fn sample(&self, theta: f64) -> Option<(f64, f64)> {
        match self {
            Self::Generic(map) => Some((map.sample(theta)?, 1.)),
            Self::Embedded(pair) => Some((theta, pair.radius_scale(theta)?)),
        }
    }
}

#[derive(Clone, Copy)]
struct Curve {
    coefficients: [f64; 5],
    half_fov: f64,
}

#[cfg(not(feature = "legacy-guard-curves"))]
fn curve(_camera: CameraModel, _guard: LensGuard) -> Option<Curve> {
    None
}

#[cfg(feature = "legacy-guard-curves")]
fn curve(camera: CameraModel, guard: LensGuard) -> Option<Curve> {
    use CameraModel::*;
    use LensGuard::*;
    let (coefficients, half_fov) = match (camera, guard) {
        // Bare HongJing lens 71 is shared by X3 and X4 in upstream's registry.
        (X3 | X4, None) => ([0., 0.02249, -5.79e-5, 1.932e-6, -1.295e-8], 100.),
        // Standard A/plastic protector: X3 lens77, X4 lens107.
        (X3, Standard) => ([0., 0.02296, -5.413e-5, 1.95e-6, -1.334e-8], 95.),
        (X4, Standard) => ([0., 0.02264, -4.94e-5, 1.811e-6, -1.228e-8], 95.),
        // Premium S/glass protector: X3 lens76, X4 lens106.
        (X3, Premium) => ([0., 0.02302, -5.102e-5, 1.855e-6, -1.285e-8], 95.),
        (X4, Premium) => ([0., 0.02279, -4.871e-5, 1.795e-6, -1.235e-8], 95.),
        // Legacy generic X5 table. ID 115 alone does not establish guard type.
        (X5, None) => ([0., 0.03159, -8.415e-5, 2.201e-6, -1.284e-8], 100.),
        (X5, Standard) => ([0., 0.0321906505, -9.37245e-5, 2.5248e-6, -1.5e-8], 97.),
        _ => return Option::None,
    };
    Some(Curve {
        coefficients,
        half_fov,
    })
}

impl Curve {
    fn evaluate(self, theta_degrees: f64) -> f64 {
        self.coefficients
            .iter()
            .rev()
            .fold(0., |sum, coefficient| sum * theta_degrees + coefficient)
    }
    fn inverse(self, radius: f64) -> Option<f64> {
        if !radius.is_finite() || radius < 0. || radius > self.evaluate(self.half_fov) + 1e-12 {
            return None;
        }
        let (mut low, mut high) = (0., self.half_fov);
        for _ in 0..48 {
            let mid = (low + high) * 0.5;
            if self.evaluate(mid) < radius {
                low = mid;
            } else {
                high = mid;
            }
        }
        Some((low + high) * 0.5)
    }
}

/// Whether this exact model/accessory family has a sourced generic physical curve.
pub fn supports(camera: CameraModel, guard: LensGuard) -> bool {
    curve(camera, guard).is_some()
}

/// Accessory already encoded by a known per-recording lens model. This is the
/// calibration's baseline, not a guess about which cover was physically installed.
/// Unknown suppliers, averaged A/S models, and underwater models stay unknown.
pub fn recorded_guard(camera: CameraModel, lens_type: Option<u32>) -> Option<LensGuard> {
    match (camera, lens_type) {
        (CameraModel::X3 | CameraModel::X4, Some(71)) | (CameraModel::X5, Some(113)) => {
            Some(LensGuard::None)
        }
        (CameraModel::X3, Some(77)) | (CameraModel::X4, Some(107)) => Some(LensGuard::Standard),
        (CameraModel::X3, Some(76)) | (CameraModel::X4, Some(106)) => Some(LensGuard::Premium),
        _ => None,
    }
}

/// Whether an additional generic angle conversion has a known camera/lens family
/// and both required curves. Independent of the checkbox so UI can enable it.
/// A measured profile may deliberately change reference_guard without changing
/// the family ID. Identity rendering needs no generic conversion or this gate.
pub fn supports_calibration(calibration: &Calibration) -> bool {
    // Preserve an explicit Standard baseline saved by the legacy importer.
    // New imports leave 115 unspecified. Never infer it from that ID alone.
    let legacy_x5 = calibration.camera == CameraModel::X5
        && calibration.lens_type == Some(115)
        && calibration.reference_guard == LensGuard::Standard;
    (legacy_x5 || recorded_guard(calibration.camera, calibration.lens_type).is_some())
        && supports(calibration.camera, calibration.reference_guard)
        && supports(calibration.camera, calibration.guard)
}

/// Convert desired scene angle (radians) to angle passed to stored reference geometry:
/// theta_source = inverse(P_reference)(P_desired(theta_scene)).
/// Invalid/unavailable angles return None; missing rays are never clamped to a valid edge.
pub fn corrected_theta(
    camera: CameraModel,
    reference: LensGuard,
    desired: LensGuard,
    theta: f64,
) -> Option<f64> {
    let source = curve(camera, reference)?;
    let target = curve(camera, desired)?;
    if !theta.is_finite() || theta < 0. || theta.to_degrees() > target.half_fov + 1e-10 {
        return None;
    }
    if reference == desired {
        return Some(theta);
    }
    source
        .inverse(target.evaluate(theta.to_degrees()))
        .map(f64::to_radians)
}

/// Per-frame lookup avoids solving a polynomial inverse for every rendered pixel.
pub struct AngleMap {
    values: Vec<f64>,
    maximum: f64,
}
impl AngleMap {
    pub fn new(camera: CameraModel, reference: LensGuard, desired: LensGuard) -> Option<Self> {
        let source = curve(camera, reference)?;
        let target = curve(camera, desired)?;
        let maximum_degrees = if target.evaluate(target.half_fov) > source.evaluate(source.half_fov)
        {
            target.inverse(source.evaluate(source.half_fov))?
        } else {
            target.half_fov
        };
        let maximum = maximum_degrees.to_radians();
        let mut values = Vec::with_capacity(1025);
        for index in 0..=1024 {
            values.push(corrected_theta(
                camera,
                reference,
                desired,
                maximum * index as f64 / 1024.,
            )?);
        }
        Some(Self { values, maximum })
    }
    pub fn sample(&self, theta: f64) -> Option<f64> {
        if !theta.is_finite() || theta < 0. || theta > self.maximum {
            return None;
        }
        let position = theta / self.maximum * 1024.;
        let left = (position.floor() as usize).min(1023);
        let t = position - left as f64;
        Some(self.values[left] * (1. - t) + self.values[left + 1] * t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encoded_guard_baselines_are_camera_specific_and_unknown_families_stay_unknown() {
        let cases = [
            (CameraModel::X3, 71, LensGuard::None),
            (CameraModel::X3, 77, LensGuard::Standard),
            (CameraModel::X3, 76, LensGuard::Premium),
            (CameraModel::X4, 71, LensGuard::None),
            (CameraModel::X4, 107, LensGuard::Standard),
            (CameraModel::X4, 106, LensGuard::Premium),
            (CameraModel::X5, 113, LensGuard::None),
        ];
        for (camera, lens_type, guard) in cases {
            assert_eq!(recorded_guard(camera, Some(lens_type)), Some(guard));
        }
        for (camera, lens_type) in [
            (CameraModel::X3, Some(70)),
            (CameraModel::X3, Some(107)),
            (CameraModel::X4, Some(108)),
            (CameraModel::X4, Some(77)),
            (CameraModel::X5, Some(114)),
            (CameraModel::X5, Some(115)),
            (CameraModel::X5, Some(156)),
            (CameraModel::X5, Some(116)),
            (CameraModel::Unknown, Some(71)),
            (CameraModel::X4, None),
        ] {
            assert_eq!(recorded_guard(camera, lens_type), None);
        }
    }

    #[test]
    #[cfg(feature = "legacy-guard-curves")]
    fn imported_matching_guard_baseline_is_identity_without_double_correction() {
        for (camera, lens_type) in [
            (CameraModel::X3, 77),
            (CameraModel::X3, 76),
            (CameraModel::X4, 107),
            (CameraModel::X4, 106),
        ] {
            let baseline = recorded_guard(camera, Some(lens_type)).unwrap();
            // Mirrors the parser contract: encoded lens identity establishes both
            // initial selection and stored calibration baseline.
            let calibration = Calibration {
                camera,
                lens_type: Some(lens_type),
                guard: baseline,
                reference_guard: baseline,
                ..Default::default()
            };
            assert!(supports_calibration(&calibration));
            let identity =
                AngleMap::new(camera, calibration.reference_guard, calibration.guard).unwrap();
            for angle in [0., 0.3, 1., 1.5] {
                assert!((identity.sample(angle).unwrap() - angle).abs() < 1e-12);
            }
            let double_applied = AngleMap::new(camera, LensGuard::None, baseline).unwrap();
            assert!((double_applied.sample(1.).unwrap() - 1.).abs() > 1e-4);
        }
    }

    #[test]
    #[cfg(feature = "legacy-guard-curves")]
    fn x5_115_only_converts_an_explicit_legacy_standard_baseline() {
        let mut profile = Calibration {
            camera: CameraModel::X5,
            lens_type: Some(115),
            guard: LensGuard::Standard,
            guard_correction: true,
            ..Default::default()
        };
        assert!(!supports_calibration(&profile));
        assert!(GuardMap::for_calibration(&profile).is_none());
        profile.reference_guard = LensGuard::Standard;
        assert!(supports_calibration(&profile));
        assert!(GuardMap::for_calibration(&profile).is_none());
        profile.guard = LensGuard::None;
        let (angle, scale) = GuardMap::for_calibration(&profile)
            .unwrap()
            .sample(1.)
            .unwrap();
        assert!((angle - 1.).abs() > 1e-4);
        assert_eq!(scale, 1.);
    }

    #[test]
    #[cfg(feature = "legacy-guard-curves")]
    fn conversion_gate_uses_known_family_and_preserves_custom_reference_choice() {
        let mut calibration = Calibration {
            camera: CameraModel::X4,
            lens_type: Some(107),
            guard: LensGuard::Premium,
            reference_guard: LensGuard::None,
            ..Default::default()
        };
        assert!(
            supports_calibration(&calibration),
            "Measured reference need not match the encoded ID's original guard"
        );
        calibration.guard_correction = true;
        assert!(
            supports_calibration(&calibration),
            "Checkbox does not change curve availability"
        );
        for (camera, lens_type) in [
            (CameraModel::X3, Some(70)),
            (CameraModel::X4, Some(108)),
            (CameraModel::X4, None),
            (CameraModel::X5, Some(114)),
            (CameraModel::Unknown, Some(71)),
        ] {
            calibration.camera = camera;
            calibration.lens_type = lens_type;
            calibration.guard = LensGuard::Standard;
            assert!(!supports_calibration(&calibration));
        }
        calibration.camera = CameraModel::X5;
        calibration.lens_type = Some(113);
        calibration.guard = LensGuard::Premium;
        assert!(
            !supports_calibration(&calibration),
            "X5 Premium has no sourced curve"
        );
    }

    #[test]
    #[cfg(feature = "legacy-guard-curves")]
    fn supported_curves_are_monotonic_and_invertible_over_sourced_field() {
        for camera in [CameraModel::X3, CameraModel::X4, CameraModel::X5] {
            for guard in [LensGuard::None, LensGuard::Standard, LensGuard::Premium] {
                let Some(curve) = curve(camera, guard) else {
                    continue;
                };
                let mut previous = 0.;
                for index in 0..=1000 {
                    let angle = curve.half_fov * index as f64 / 1000.;
                    let radius = curve.evaluate(angle);
                    assert!(radius >= previous);
                    assert!((curve.inverse(radius).unwrap() - angle).abs() < 1e-8);
                    previous = radius;
                }
            }
        }
    }
    #[test]
    #[cfg(feature = "legacy-guard-curves")]
    fn matching_reference_is_identity_and_unavailable_profiles_are_explicit() {
        for camera in [CameraModel::X3, CameraModel::X4, CameraModel::X5] {
            for angle in [0., 0.1, 0.8, 1.5] {
                assert_eq!(
                    corrected_theta(camera, LensGuard::None, LensGuard::None, angle),
                    Some(angle)
                );
            }
        }
        assert!(!supports(CameraModel::X5, LensGuard::Premium));
        assert!(!supports(CameraModel::Unknown, LensGuard::None));
        assert!(
            corrected_theta(
                CameraModel::X4,
                LensGuard::None,
                LensGuard::Standard,
                f64::NAN
            )
            .is_none()
        );
        assert!(
            corrected_theta(CameraModel::X4, LensGuard::None, LensGuard::Standard, 2.).is_none()
        );
    }
    #[test]
    #[cfg(feature = "legacy-guard-curves")]
    fn guard_transform_changes_angle_dependently_and_lut_matches_exact_inverse() {
        for camera in [CameraModel::X3, CameraModel::X4] {
            let standard =
                corrected_theta(camera, LensGuard::None, LensGuard::Standard, 1.2).unwrap();
            let premium =
                corrected_theta(camera, LensGuard::None, LensGuard::Premium, 1.2).unwrap();
            assert!((standard - 1.2).abs() > 1e-4);
            assert!((standard - premium).abs() > 1e-5);
            let small = corrected_theta(camera, LensGuard::None, LensGuard::Standard, 0.3).unwrap();
            assert!((standard / 1.2 - small / 0.3).abs() > 1e-4);
            let map = AngleMap::new(camera, LensGuard::None, LensGuard::Standard).unwrap();
            for index in 0..950 {
                let angle = (index as f64 / 10.).to_radians();
                let expected =
                    corrected_theta(camera, LensGuard::None, LensGuard::Standard, angle).unwrap();
                assert!((map.sample(angle).unwrap() - expected).abs() < 1e-6);
            }
        }
    }
    #[test]
    #[cfg(feature = "legacy-guard-curves")]
    fn inverse_conversion_does_not_apply_correction_twice() {
        let input = 1.;
        let forward =
            corrected_theta(CameraModel::X4, LensGuard::None, LensGuard::Standard, input).unwrap();
        let inverse = corrected_theta(
            CameraModel::X4,
            LensGuard::Standard,
            LensGuard::None,
            forward,
        )
        .unwrap();
        assert!((input - inverse).abs() < 1e-10);
    }

    #[test]
    #[cfg(not(feature = "legacy-guard-curves"))]
    fn build_without_recovered_curves_excludes_accessory_tables() {
        for camera in [CameraModel::X3, CameraModel::X4, CameraModel::X5] {
            for guard in [LensGuard::None, LensGuard::Standard, LensGuard::Premium] {
                assert!(!supports(camera, guard));
                assert!(AngleMap::new(camera, LensGuard::None, guard).is_none());
            }
        }
    }
}
