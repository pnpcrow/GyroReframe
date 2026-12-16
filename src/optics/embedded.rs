//! X5 field 145. Values are read from the input, never filled from a fallback
//! table. See docs/development.md for the optical model and source references.
use crate::{
    model::{Calibration, CameraModel, LensGuard},
    telemetry::EmbeddedOpticalProfile,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    name: String,
    polynomial: [f64; 6],
    full_fov_degrees: f64,
}

impl Profile {
    fn unique(profiles: &[EmbeddedOpticalProfile], name: &str) -> Option<Self> {
        let mut matches = profiles.iter().filter(|p| p.name == name);
        let p = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        Some(Self {
            name: p.name.clone(),
            polynomial: p.polynomial?,
            full_fov_degrees: p.full_fov_degrees?,
        })
    }

    /// Bernstein coefficients of dP/dt over [0, end] with t in degrees.
    /// Positive control values guarantee positive slope over the whole interval.
    fn slopes(&self, end: f64) -> [f64; 5] {
        let [_, c1, c2, c3, c4, c5] = self.polynomial;
        let a = c1;
        let b = 2. * c2 * end;
        let c = 3. * c3 * end.powi(2);
        let d = 4. * c4 * end.powi(3);
        let e = 5. * c5 * end.powi(4);
        [
            a,
            a + b / 4.,
            a + b / 2. + c / 6.,
            a + 0.75 * b + c / 2. + d / 4.,
            a + b + c + d + e,
        ]
    }

    fn valid(&self) -> bool {
        (180.0..=240.).contains(&self.full_fov_degrees)
            && self.polynomial[0] == 0.
            && self
                .slopes(self.full_fov_degrees / 2.)
                .iter()
                .all(|s| s.is_finite() && *s > 0.)
    }

    /// P(t)/t. Cancel the common zero explicitly so the optical-axis limit
    /// is c1(cover)/c1(bare), with no small-angle discontinuity.
    fn height_per_degree(&self, degrees: f64) -> f64 {
        self.polynomial[1..]
            .iter()
            .rev()
            .fold(0., |v, c| v * degrees + c)
    }
}

/// The exact, validated pair saved with the project, independent of later
/// changes to the input metadata or to the installed generic curve tables.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddedGuard {
    bare: Profile,
    cover: Profile,
}

fn label(guard: LensGuard) -> Option<&'static str> {
    match guard {
        LensGuard::Standard => Some("ProtectorA"),
        LensGuard::Premium => Some("ProtectorS"),
        LensGuard::None => None,
    }
}

impl EmbeddedGuard {
    pub fn from_profiles(
        profile: &Calibration,
        desired: LensGuard,
        profiles: &[EmbeddedOpticalProfile],
    ) -> Option<Self> {
        let pair = Self {
            bare: Profile::unique(profiles, "bare")?,
            cover: Profile::unique(profiles, label(desired)?)?,
        };
        pair.validate(profile, desired).ok()?;
        Some(pair)
    }

    pub fn name(&self) -> &str {
        &self.cover.name
    }

    pub fn full_fov_degrees(&self) -> f64 {
        self.cover.full_fov_degrees
    }

    pub fn same_projection(&self, other: &Self) -> bool {
        self.bare == other.bare
            && self.cover.polynomial == other.cover.polynomial
            && self.cover.full_fov_degrees == other.cover.full_fov_degrees
    }

    pub(crate) fn validate_for(&self, profile: &Calibration) -> Result<()> {
        self.validate(profile, profile.guard)
    }

    fn validate(&self, profile: &Calibration, desired: LensGuard) -> Result<()> {
        ensure!(
            profile.camera == CameraModel::X5
                && profile.lens_type == Some(113)
                && profile.reference_guard == LensGuard::None
                && profile.measurement.is_none(),
            "Embedded cover correction requires X5 bare lens 113"
        );
        ensure!(
            self.bare.name == "bare" && Some(self.cover.name.as_str()) == label(desired),
            "The INSV guard curve does not match the selected cover"
        );
        ensure!(
            self.bare.valid()
                && self.cover.valid()
                && self.cover.full_fov_degrees <= self.bare.full_fov_degrees,
            "Invalid INSV optical polynomial or field of view"
        );
        let end = self.cover.full_fov_degrees * 0.5;
        // Reject gross unit mismatches, overflow and ill-conditioned pairs.
        // This is a numeric safety envelope, not a fitted accessory parameter.
        for (a, b) in self
            .bare
            .slopes(end)
            .into_iter()
            .zip(self.cover.slopes(end))
        {
            ensure!(
                (1e-8..=1e4).contains(&a) && (0.5..=2.).contains(&(b / a)),
                "Incompatible INSV bare and guard profile scales"
            );
        }
        Ok(())
    }

    pub(super) fn radius_scale(&self, theta: f64) -> Option<f64> {
        if !(0.0..=self.full_fov_degrees().to_radians() * 0.5).contains(&theta) {
            return None;
        }
        let t = theta.to_degrees();
        let scale = self.cover.height_per_degree(t) / self.bare.height_per_degree(t);
        (scale.is_finite() && scale > 0.).then_some(scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{model::Project, optics::GuardMap};

    fn x5() -> Calibration {
        Calibration {
            camera: CameraModel::X5,
            lens_type: Some(113),
            ..Calibration::default()
        }
    }

    fn inputs() -> [EmbeddedOpticalProfile; 3] {
        [
            (
                "bare",
                [0., 0.03159, -8.415e-5, 2.201e-6, -1.284e-8, 0.],
                200.,
            ),
            // Intentionally different A and S. Using A as an S fallback must fail.
            ("ProtectorA", [0., 0.031, 0., 0., 0., 2e-13], 194.),
            (
                "ProtectorS",
                [0., 0.0321906505, -9.37245e-5, 2.5248e-6, -1.5e-8, 0.],
                195.,
            ),
        ]
        .map(|(name, coefficients, fov)| EmbeddedOpticalProfile {
            name: name.into(),
            polynomial: Some(coefficients),
            full_fov_degrees: Some(fov),
        })
    }

    #[test]
    fn degree_ratio_is_applied_once_at_the_center_and_to_the_exact_rim() {
        let mut cal = x5();
        let values = inputs();
        let premium = EmbeddedGuard::from_profiles(&cal, LensGuard::Premium, &values).unwrap();
        let standard = EmbeddedGuard::from_profiles(&cal, LensGuard::Standard, &values).unwrap();
        assert!(!premium.same_projection(&standard));
        for (guard, pair) in [
            (LensGuard::Premium, premium),
            (LensGuard::Standard, standard),
        ] {
            cal.guard = guard;
            cal.embedded_guard = Some(pair);
            cal.guard_correction = false;
            assert!(GuardMap::for_calibration(&cal).is_none());
            cal.guard_correction = true;
            let map = GuardMap::for_calibration(&cal).unwrap();
            if guard == LensGuard::Premium {
                for (degrees, expected) in [
                    (0.0_f64, 0.0321906505 / 0.03159),
                    (0.001, 1.0190136918576804),
                    (30., 1.0178019701808356),
                    (60., 1.022886524191604),
                    (90., 1.0242297649567913),
                    (97.5, 1.022934146687991),
                ] {
                    let (theta, scale) = map.sample(degrees.to_radians()).unwrap();
                    assert_eq!(theta, degrees.to_radians());
                    assert!((scale - expected).abs() < 1e-13);
                }
            } else {
                let (theta, scale) = map.sample(90_f64.to_radians()).unwrap();
                assert_eq!(theta, 90_f64.to_radians());
                let expected = (0.031 + 2e-13 * 90_f64.powi(4))
                    / (0.03159 - 8.415e-5 * 90. + 2.201e-6 * 8100. - 1.284e-8 * 729000.);
                assert!((scale - expected).abs() < 1e-13);
                assert!(map.sample(97.1_f64.to_radians()).is_none());
            }
            for theta in [f64::NAN, f64::INFINITY, -0.01, 97.50001_f64.to_radians()] {
                assert!(map.sample(theta).is_none());
            }
        }
    }

    #[test]
    fn rejects_incomplete_unrelated_or_ambiguous_pair() {
        let mut values = inputs().to_vec();
        let select = |values: &[EmbeddedOpticalProfile]| {
            EmbeddedGuard::from_profiles(&x5(), LensGuard::Premium, values)
        };
        assert!(select(&values[1..]).is_none());
        assert!(select(&values[..2]).is_none());
        let only_s = [values[0].clone(), values[2].clone()];
        assert!(select(&only_s).is_some());
        assert!(EmbeddedGuard::from_profiles(&x5(), LensGuard::Standard, &only_s).is_none());
        values[2].name = "ProtectorAS".into();
        assert!(select(&values).is_none());
        values[2].name = "ProtectorS".into();
        values.push(values[2].clone());
        assert!(select(&values).is_none());
        for id in [None, Some(115), Some(156), Some(71)] {
            let mut cal = x5();
            cal.lens_type = id;
            assert!(EmbeddedGuard::from_profiles(&cal, LensGuard::Premium, &inputs()).is_none());
        }
        for index in [0, 2] {
            for fov in [None, Some(0.), Some(179.), Some(260.), Some(f64::NAN)] {
                let mut p = inputs();
                p[index].full_fov_degrees = fov;
                assert!(select(&p).is_none());
            }
            for poly in [
                None,
                Some([0.; 6]),
                Some([1., 0.03, 0., 0., 0., 0.]),
                Some([0., 0.03, -1e-3, 0., 0., 0.]),
                Some([0., 0.03, 0., 0., 0., f64::MAX]),
                Some([0., f64::NAN, 0., 0., 0., 0.]),
                Some([0., 3., 0., 0., 0., 0.]),
            ] {
                let mut p = inputs();
                p[index].polynomial = poly;
                assert!(select(&p).is_none());
            }
        }
    }

    #[test]
    fn invalid_saved_curves_cannot_become_generic_or_hide_behind_the_checkbox() {
        let mut project = Project {
            calibration: x5(),
            ..Project::default()
        };
        let profile = &mut project.calibration;
        profile.guard = LensGuard::Standard;
        profile.embedded_guard = EmbeddedGuard::from_profiles(profile, profile.guard, &inputs());
        project.validate().unwrap();
        for enabled in [false, true] {
            for modified in 0..6 {
                let mut p = project.clone();
                let cal = &mut p.calibration;
                cal.guard_correction = enabled;
                match modified {
                    0 => cal.embedded_guard.as_mut().unwrap().cover.name = "ProtectorS".into(),
                    1 => cal.embedded_guard.as_mut().unwrap().bare.polynomial[1] = 0.,
                    2 => cal.reference_guard = LensGuard::Standard,
                    3 => cal.camera = CameraModel::X4,
                    4 => cal.guard = LensGuard::None,
                    _ => cal.embedded_guard.as_mut().unwrap().cover.full_fov_degrees = 210.,
                }
                assert!(GuardMap::for_calibration(cal).is_none());
                assert!(p.validate().is_err());
            }
        }
    }
}
