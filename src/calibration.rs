//! Native absolute optical calibration from independently measured rays and pixels.
//!
//! Lens pose and field of view are fixed inputs. The five fitted parameters are
//! principal point and an odd fifth-order angular radius polynomial. No accessory
//! curve or SDK is involved. Flagged holdouts never participate in the solution.

use crate::model::{Calibration, CameraModel, LensCalibration, LensGuard, Project};
use anyhow::{Context, Result, ensure};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

const MAX_OBSERVATIONS: usize = 10_000;
const METHOD: &str = "native odd5 angular radius; fixed lens extrinsics/FOV; column-scaled pivoted Householder QR; Frobenius condition; declared independent holdouts";
const MAX_CONDITION: f64 = 1e6;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationSession {
    pub version: u32,
    pub name: String,
    pub camera: CameraModel,
    pub guard: LensGuard,
    /// How ray directions, lens poses, crop and installed cover were measured.
    pub provenance: String,
    pub lenses: [LensSession; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LensSession {
    pub image_size: [u32; 2],
    /// Lens-local to body yaw/pitch/roll, degrees; identical to renderer convention.
    pub rotation: [f64; 3],
    pub fov: f64,
    pub observations: Vec<Observation>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    /// Body-frame direction: right, up, forward. Nonzero finite vectors are normalized.
    pub ray: [f64; 3],
    /// Indexed subpixel centers: (0,0) is the first pixel's center, as in OpenCV.
    pub pixel: [f64; 2],
    /// Must come from independent capture/pose evidence; the fitter cannot prove this.
    #[serde(default)]
    pub validation: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResidualSummary {
    pub count: usize,
    pub rms_px: f64,
    pub median_px: f64,
    pub p95_px: f64,
    pub max_px: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoverageReport {
    pub min_angle_deg: f64,
    pub max_angle_deg: f64,
    pub quadrants: [usize; 4],
    pub radial_bands: [usize; 5],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LensFitReport {
    pub image_size: [u32; 2],
    pub training: ResidualSummary,
    pub validation: ResidualSummary,
    pub training_coverage: CoverageReport,
    pub validation_coverage: CoverageReport,
    /// ||A_scaled||F * ||A_scaled^+||F, computed from R without forming AᵀA.
    /// Unlike the infinity norm of R, this is invariant under pivot/orthogonal changes.
    pub condition_estimate: f64,
    pub rank: usize,
    /// Binds evidence to the exact geometry, detecting stale or altered profiles.
    pub geometry: LensCalibration,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub version: u32,
    pub name: String,
    pub camera: CameraModel,
    pub guard: LensGuard,
    pub provenance: String,
    pub method: String,
    pub lenses: [LensFitReport; 2],
    /// Retained observations allow loaded reports to be checked, not merely trusted.
    pub session: CalibrationSession,
}

#[derive(Clone, Debug)]
pub struct FitResult {
    pub calibration: Calibration,
    pub report: CalibrationReport,
}

pub fn fit(session: &CalibrationSession) -> Result<FitResult> {
    validate_session_header(session)?;
    let (front, front_report) = fit_lens(&session.lenses[0]).context("Lens 0 calibration")?;
    let (rear, rear_report) = fit_lens(&session.lenses[1]).context("Lens 1 calibration")?;
    let report = CalibrationReport {
        version: 1,
        name: session.name.clone(),
        camera: session.camera,
        guard: session.guard,
        provenance: session.provenance.clone(),
        method: METHOD.into(),
        lenses: [front_report, rear_report],
        session: session.clone(),
    };
    let calibration = Calibration {
        name: session.name.clone(),
        camera: session.camera,
        guard: session.guard,
        reference_guard: session.guard,
        guard_correction: false,
        embedded_guard: None,
        lens_type: None,
        verified: false,
        lenses: [front, rear],
        seam_blend_deg: 10.,
        measurement: Some(std::sync::Arc::new(report.clone())),
    };
    Project {
        calibration: calibration.clone(),
        ..Project::default()
    }
    .validate()
    .context("Validate measured calibration profile")?;
    Ok(FitResult {
        calibration,
        report,
    })
}

impl CalibrationReport {
    /// Recompute the fit and diagnostics from bounded retained observations. This
    /// rejects stale geometry, fabricated summaries and unsupported future schemas;
    /// it does not certify that a human's asserted measurements are authentic.
    pub fn validate_for(&self, calibration: &Calibration) -> Result<()> {
        validate_session_header(&self.session)?;
        ensure!(
            self.version == 1 && self.method == METHOD,
            "Unsupported measurement report version/method"
        );
        ensure!(
            self.name == self.session.name
                && self.camera == self.session.camera
                && self.guard == self.session.guard
                && self.provenance == self.session.provenance,
            "Measurement report disagrees with retained session"
        );
        ensure!(
            calibration.name == self.name
                && calibration.camera == self.camera
                && calibration.guard == self.guard
                && calibration.reference_guard == self.guard
                && !calibration.guard_correction
                && calibration.lens_type.is_none(),
            "Measurement evidence does not match this absolute cover profile"
        );
        ensure!(
            !calibration.verified,
            "A native fit report cannot assert independent optical verification"
        );
        for (index, (session, stored)) in self.session.lenses.iter().zip(&self.lenses).enumerate() {
            check_residuals(&stored.training)?;
            check_residuals(&stored.validation)?;
            check_coverage(&stored.training_coverage, session.fov, true)?;
            check_coverage(&stored.validation_coverage, session.fov, false)?;
            let (geometry, recomputed) =
                fit_lens(session).with_context(|| format!("Recheck measured lens {index}"))?;
            ensure!(
                geometry_matches(&geometry, &calibration.lenses[index])
                    && geometry_matches(&geometry, &stored.geometry),
                "Measurement evidence is stale for lens {index}"
            );
            ensure!(
                stored.image_size == recomputed.image_size
                    && stored.rank == 5
                    && close(stored.condition_estimate, recomputed.condition_estimate)
                    && residual_matches(&stored.training, &recomputed.training)
                    && residual_matches(&stored.validation, &recomputed.validation)
                    && coverage_matches(&stored.training_coverage, &recomputed.training_coverage)
                    && coverage_matches(
                        &stored.validation_coverage,
                        &recomputed.validation_coverage
                    ),
                "Measurement diagnostics are invalid for lens {index}"
            );
        }
        Ok(())
    }
}

fn validate_session_header(session: &CalibrationSession) -> Result<()> {
    ensure!(
        session.version == 1,
        "Unsupported calibration session version"
    );
    ensure!(
        !session.name.trim().is_empty() && session.name.len() <= 256,
        "Calibration name must contain 1–256 bytes"
    );
    ensure!(
        !session.provenance.trim().is_empty() && session.provenance.len() <= 4096,
        "Describe independent ray/pose/crop/cover measurement provenance (1–4096 bytes)"
    );
    Ok(())
}

struct Point {
    t: f64,
    theta_deg: f64,
    dx: f64,
    dy: f64,
    target: [f64; 2],
    validation: bool,
}

fn fit_lens(session: &LensSession) -> Result<(LensCalibration, LensFitReport)> {
    let [width, height] = session.image_size;
    ensure!(
        width == height && (16..=32768).contains(&width),
        "Measurements require individual square lens images, side 16–32768 pixels"
    );
    ensure!(
        session.fov.is_finite() && (180. ..=240.).contains(&session.fov),
        "Lens full FOV must be 180–240 degrees"
    );
    ensure!(
        session
            .rotation
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 3600.),
        "Invalid fixed lens pose"
    );
    ensure!(
        session.observations.len() <= MAX_OBSERVATIONS,
        "Too many observations (maximum {MAX_OBSERVATIONS} per lens)"
    );
    let [yaw, pitch, roll] = session.rotation.map(f64::to_radians);
    let inverse = (DQuat::from_rotation_y(yaw)
        * DQuat::from_rotation_x(-pitch)
        * DQuat::from_rotation_z(roll))
    .conjugate();
    let edge = session.fov.to_radians() * 0.5;
    let mut points = Vec::with_capacity(session.observations.len());
    for (index, observation) in session.observations.iter().enumerate() {
        let ray = DVec3::from_array(observation.ray);
        let length = ray.length();
        ensure!(
            ray.is_finite() && length.is_finite() && length > 1e-9,
            "Observation {index} has an invalid body ray"
        );
        ensure!(
            observation
                .pixel
                .iter()
                .all(|v| v.is_finite() && (0. ..=width as f64 - 1.).contains(v)),
            "Observation {index} lies outside indexed image pixel centers"
        );
        let local = inverse * (ray / length);
        let lateral = local.x.hypot(local.y);
        let theta = lateral.atan2(local.z);
        ensure!(
            theta <= edge + 1e-10,
            "Observation {index} ray exceeds declared FOV"
        );
        let (dx, dy) = if lateral > 1e-12 {
            (local.x / lateral, -local.y / lateral)
        } else {
            (0., 0.)
        };
        points.push(Point {
            t: (theta / edge).min(1.),
            theta_deg: theta.to_degrees(),
            dx,
            dy,
            target: observation.pixel.map(|v| (v + 0.5) / width as f64),
            validation: observation.validation,
        });
    }
    let training: Vec<&Point> = points.iter().filter(|p| !p.validation).collect();
    let validation: Vec<&Point> = points.iter().filter(|p| p.validation).collect();
    ensure!(
        training.len() >= 20,
        "At least 20 training observations are required per lens"
    );
    ensure!(
        validation.len() >= 8,
        "At least 8 independent holdout observations are required per lens"
    );
    let training_coverage = coverage(&training);
    let validation_coverage = coverage(&validation);
    check_coverage(&training_coverage, session.fov, true).context("Training coverage")?;
    check_coverage(&validation_coverage, session.fov, false).context("Holdout coverage")?;
    let mut matrix = Vec::with_capacity(training.len() * 2);
    let mut target = Vec::with_capacity(training.len() * 2);
    for point in &training {
        let powers = [point.t, point.t.powi(3), point.t.powi(5)];
        matrix.push([
            1.,
            0.,
            point.dx * powers[0],
            point.dx * powers[1],
            point.dx * powers[2],
        ]);
        matrix.push([
            0.,
            1.,
            point.dy * powers[0],
            point.dy * powers[1],
            point.dy * powers[2],
        ]);
        target.extend_from_slice(&point.target);
    }
    let (solution, condition) = solve_qr(matrix, target)?;
    ensure!(
        condition <= MAX_CONDITION,
        "Calibration design is ill-conditioned ({condition:.3e})"
    );
    let b = [solution[2], solution[3], solution[4]];
    ensure!(
        monotone(b),
        "Fitted angular radius is not strictly increasing across the declared FOV"
    );
    let radius = b.iter().sum::<f64>();
    ensure!(
        radius.is_finite() && (0.01..=2.).contains(&radius),
        "Fitted lens radius is outside supported bounds"
    );
    let lens = LensCalibration {
        center: [solution[0], solution[1]],
        radius,
        fov: session.fov,
        radial: vec![
            b[0] / (radius * edge),
            0.,
            b[1] / (radius * edge.powi(3)),
            0.,
            b[2] / (radius * edge.powi(5)),
        ],
        rotation: session.rotation,
        mei: None,
    };
    ensure!(
        lens.center
            .iter()
            .all(|v| v.is_finite() && (-1. ..=2.).contains(v)),
        "Fitted principal point is outside supported bounds"
    );
    let training_residuals = residuals(&training, solution, width);
    let validation_residuals = residuals(&validation, solution, width);
    check_residuals(&training_residuals).context("Training error")?;
    check_residuals(&validation_residuals).context("Independent holdout error")?;
    let report = LensFitReport {
        image_size: session.image_size,
        training: training_residuals,
        validation: validation_residuals,
        training_coverage,
        validation_coverage,
        condition_estimate: condition,
        rank: 5,
        geometry: lens.clone(),
    };
    Ok((lens, report))
}

fn coverage(points: &[&Point]) -> CoverageReport {
    let mut report = CoverageReport {
        min_angle_deg: f64::INFINITY,
        max_angle_deg: 0.,
        quadrants: [0; 4],
        radial_bands: [0; 5],
    };
    for point in points {
        report.min_angle_deg = report.min_angle_deg.min(point.theta_deg);
        report.max_angle_deg = report.max_angle_deg.max(point.theta_deg);
        report.radial_bands[((point.t * 5. + 1e-10).floor() as usize).min(4)] += 1;
        if point.t > 1e-8 {
            let quadrant = usize::from(point.dx < -1e-12) + 2 * usize::from(point.dy < -1e-12);
            report.quadrants[quadrant] += 1;
        }
    }
    report
}

fn check_coverage(report: &CoverageReport, fov: f64, training: bool) -> Result<()> {
    let edge = fov * 0.5;
    ensure!(
        report.min_angle_deg.is_finite()
            && report.max_angle_deg.is_finite()
            && report.min_angle_deg >= 0.
            && report.max_angle_deg >= report.min_angle_deg
            && report.max_angle_deg <= edge + 1e-8
            && report
                .quadrants
                .iter()
                .chain(&report.radial_bands)
                .all(|v| *v <= MAX_OBSERVATIONS),
        "Invalid measurement coverage diagnostics"
    );
    ensure!(
        report.min_angle_deg <= edge * 0.2 + 1e-8,
        "Known near-axis rays are required; overlap-only calibration is insufficient"
    );
    ensure!(
        report.max_angle_deg >= edge - 5. - 1e-8,
        "Measured rays must reach the last five degrees of the declared half FOV; extrapolation beyond five degrees is refused"
    );
    ensure!(
        report
            .quadrants
            .iter()
            .all(|v| *v >= if training { 2 } else { 1 }),
        "Measurements must cover all four image quadrants"
    );
    if training {
        ensure!(
            report.radial_bands.iter().all(|v| *v >= 2),
            "Training measurements need at least two rays in each of five radial bands"
        );
    } else {
        ensure!(
            report.radial_bands.iter().filter(|v| **v > 0).count() >= 3,
            "Independent holdouts need at least three radial bands"
        );
    }
    Ok(())
}

fn residuals(points: &[&Point], solution: [f64; 5], side: u32) -> ResidualSummary {
    let mut errors: Vec<f64> = points
        .iter()
        .map(|p| {
            let rho = solution[2] * p.t + solution[3] * p.t.powi(3) + solution[4] * p.t.powi(5);
            let x = solution[0] + p.dx * rho - p.target[0];
            let y = solution[1] + p.dy * rho - p.target[1];
            x.hypot(y) * side as f64
        })
        .collect();
    errors.sort_by(f64::total_cmp);
    ResidualSummary {
        count: errors.len(),
        rms_px: (errors.iter().map(|v| v * v).sum::<f64>() / errors.len() as f64).sqrt(),
        median_px: errors[errors.len() / 2],
        p95_px: errors[((errors.len() as f64 * 0.95).ceil() as usize).saturating_sub(1)],
        max_px: *errors.last().unwrap(),
    }
}

fn check_residuals(summary: &ResidualSummary) -> Result<()> {
    ensure!(
        summary.count > 0 && summary.count <= MAX_OBSERVATIONS,
        "Invalid residual observation count"
    );
    ensure!(
        [
            summary.rms_px,
            summary.median_px,
            summary.p95_px,
            summary.max_px
        ]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.),
        "Nonfinite residual diagnostics"
    );
    ensure!(
        summary.rms_px <= summary.max_px + 1e-12
            && summary.median_px <= summary.p95_px
            && summary.p95_px <= summary.max_px,
        "Inconsistent residual diagnostics"
    );
    ensure!(
        summary.rms_px <= 1.5 && summary.p95_px <= 3. && summary.max_px <= 5.,
        "Fit exceeds pixel-error limits (RMS {:.3}/1.5, p95 {:.3}/3, max {:.3}/5); no observations were removed",
        summary.rms_px,
        summary.p95_px,
        summary.max_px
    );
    Ok(())
}

fn monotone(b: [f64; 3]) -> bool {
    let [a, linear, quadratic] = [b[0], 3. * b[1], 5. * b[2]];
    let mut minimum = a.min(a + linear + quadratic);
    if quadratic > 0. {
        let vertex = -linear / (2. * quadratic);
        if (0. ..1.).contains(&vertex) {
            minimum = minimum.min(a + vertex * (linear + quadratic * vertex));
        }
    }
    minimum.is_finite() && minimum > 1e-8
}

/// Column-scaled Householder QR with column pivoting; never forms AᵀA.
fn solve_qr(mut rows: Vec<[f64; 5]>, mut rhs: Vec<f64>) -> Result<([f64; 5], f64)> {
    ensure!(
        rows.len() >= 5 && rows.len() == rhs.len(),
        "Insufficient least-squares rows"
    );
    let mut scales = [0_f64; 5];
    let mut permutation = [0, 1, 2, 3, 4];
    for column in 0..5 {
        scales[column] = rows
            .iter()
            .map(|r| r[column] * r[column])
            .sum::<f64>()
            .sqrt();
        ensure!(
            scales[column].is_finite() && scales[column] > 1e-12,
            "Calibration design is rank-deficient"
        );
        for row in &mut rows {
            row[column] /= scales[column];
        }
    }
    for k in 0..5 {
        let pivot = (k..5)
            .max_by(|&a, &b| {
                let norm = |column| rows[k..].iter().map(|r| r[column] * r[column]).sum::<f64>();
                norm(a).total_cmp(&norm(b))
            })
            .unwrap();
        if pivot != k {
            for row in &mut rows {
                row.swap(k, pivot);
            }
            permutation.swap(k, pivot);
        }
        let norm = rows[k..].iter().map(|r| r[k] * r[k]).sum::<f64>().sqrt();
        ensure!(
            norm.is_finite() && norm > 1e-10,
            "Calibration design is rank-deficient"
        );
        let alpha = -norm.copysign(rows[k][k]);
        let mut v: Vec<f64> = rows[k..].iter().map(|r| r[k]).collect();
        v[0] -= alpha;
        let beta = 2. / v.iter().map(|x| x * x).sum::<f64>();
        for column in k..5 {
            let dot = v
                .iter()
                .zip(&rows[k..])
                .map(|(x, r)| x * r[column])
                .sum::<f64>()
                * beta;
            for (row, x) in rows[k..].iter_mut().zip(&v) {
                row[column] -= dot * x;
            }
        }
        let dot = v.iter().zip(&rhs[k..]).map(|(x, y)| x * y).sum::<f64>() * beta;
        for (y, x) in rhs[k..].iter_mut().zip(&v) {
            *y -= dot * x;
        }
        rows[k][k] = alpha;
        for row in &mut rows[k + 1..] {
            row[k] = 0.;
        }
    }
    let mut solved = [0.; 5];
    for k in (0..5).rev() {
        solved[k] = (rhs[k] - (k + 1..5).map(|j| rows[k][j] * solved[j]).sum::<f64>()) / rows[k][k];
    }
    let mut result = [0.; 5];
    for k in 0..5 {
        result[permutation[k]] = solved[k] / scales[permutation[k]];
    }
    let norm_r_squared = (0..5)
        .map(|i| rows[i][i..].iter().map(|v| v * v).sum::<f64>())
        .sum::<f64>();
    let mut inverse_norm_squared = 0.;
    for column in 0..5 {
        let mut inverse_column = [0.; 5];
        for i in (0..5).rev() {
            inverse_column[i] = ((if i == column { 1. } else { 0. })
                - (i + 1..5)
                    .map(|j| rows[i][j] * inverse_column[j])
                    .sum::<f64>())
                / rows[i][i];
            inverse_norm_squared += inverse_column[i] * inverse_column[i];
        }
    }
    // Orthogonal invariance gives ||A||F=||R||F and ||A^+||F=||R^-1||F.
    // Column pivoting can change R's infinity norm discontinuously after one ULP
    // of input rounding; its Frobenius condition describes the underlying design.
    let condition = (norm_r_squared * inverse_norm_squared).sqrt();
    ensure!(
        result.iter().all(|v| v.is_finite()) && condition.is_finite(),
        "Nonfinite least-squares solution"
    );
    Ok((result, condition))
}

fn close(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.)
}
fn geometry_matches(a: &LensCalibration, b: &LensCalibration) -> bool {
    a.mei.is_none()
        && b.mei.is_none()
        && a.radial.len() == b.radial.len()
        && a.center.iter().zip(b.center).all(|(a, b)| close(*a, b))
        && close(a.radius, b.radius)
        && close(a.fov, b.fov)
        && a.rotation.iter().zip(b.rotation).all(|(a, b)| close(*a, b))
        && a.radial.iter().zip(&b.radial).all(|(a, b)| close(*a, *b))
}
fn residual_matches(a: &ResidualSummary, b: &ResidualSummary) -> bool {
    a.count == b.count
        && close(a.rms_px, b.rms_px)
        && close(a.median_px, b.median_px)
        && close(a.p95_px, b.p95_px)
        && close(a.max_px, b.max_px)
}
fn coverage_matches(a: &CoverageReport, b: &CoverageReport) -> bool {
    a.quadrants == b.quadrants
        && a.radial_bands == b.radial_bands
        && close(a.min_angle_deg, b.min_angle_deg)
        && close(a.max_angle_deg, b.max_angle_deg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(noise: bool) -> CalibrationSession {
        let lenses = std::array::from_fn(|index| {
            let rotation = [index as f64 * 180. + 2., -1., 0.5];
            let [yaw, pitch, roll] = rotation.map(f64::to_radians);
            let pose = DQuat::from_rotation_y(yaw)
                * DQuat::from_rotation_x(-pitch)
                * DQuat::from_rotation_z(roll);
            let center = [0.492 + index as f64 * 0.004, 0.503];
            let mut observations = Vec::new();
            for validation in [false, true] {
                for t in [0.05_f64, 0.18, 0.32, 0.46, 0.60, 0.74, 0.88, 0.99] {
                    for azimuth in 0..16 {
                        let phi = (azimuth as f64 + if validation { 0.5 } else { 0. })
                            * std::f64::consts::TAU
                            / 16.;
                        let theta = t * 100_f64.to_radians();
                        let local = DVec3::new(
                            theta.sin() * phi.cos(),
                            -theta.sin() * phi.sin(),
                            theta.cos(),
                        );
                        let rho = 0.43 * t + 0.045 * t.powi(3) + 0.02 * t.powi(5);
                        let mut pixel = [
                            (center[0] + rho * phi.cos()) * 1000. - 0.5,
                            (center[1] + rho * phi.sin()) * 1000. - 0.5,
                        ];
                        if noise {
                            pixel[0] += (observations.len() as f64 * 1.37).sin() * 0.2;
                            pixel[1] += (observations.len() as f64 * 0.79).cos() * 0.2;
                        }
                        observations.push(Observation {
                            ray: (pose * local * 3.).to_array(),
                            pixel,
                            validation,
                        });
                    }
                }
            }
            LensSession {
                image_size: [1000, 1000],
                rotation,
                fov: 200.,
                observations,
            }
        });
        CalibrationSession {
            version: 1,
            name: "Independent measured Premium optics".into(),
            camera: CameraModel::X5,
            guard: LensGuard::Premium,
            provenance:
                "Synthetic independently known body rays, fixed extrinsics, square1000 capture"
                    .into(),
            lenses,
        }
    }

    #[test]
    fn noiseless_absolute_fit_preserves_cover_and_renderer_normalization() {
        let fitted = fit(&session(false)).unwrap();
        assert_eq!(fitted.calibration.guard, LensGuard::Premium);
        assert_eq!(fitted.calibration.reference_guard, LensGuard::Premium);
        assert!(!fitted.calibration.guard_correction && !fitted.calibration.verified);
        assert!(fitted.calibration.lens_type.is_none());
        for (index, lens) in fitted.calibration.lenses.iter().enumerate() {
            assert!(lens.mei.is_none());
            assert!((lens.center[0] - (0.492 + index as f64 * 0.004)).abs() < 1e-12);
            assert!((lens.radius - 0.495).abs() < 1e-12);
            let edge = lens.fov.to_radians() * 0.5;
            let value = lens.radial.iter().rev().fold(0., |sum, c| (sum + c) * edge);
            assert!((value - 1.).abs() < 1e-12);
            assert!(fitted.report.lenses[index].validation.max_px < 1e-8);
        }
    }

    #[test]
    fn noisy_independent_holdouts_pass_and_roundtrip_evidence_rechecks() {
        let fitted = fit(&session(true)).unwrap();
        for lens in &fitted.report.lenses {
            assert!(lens.training.rms_px < 0.3 && lens.validation.rms_px < 0.3);
            assert_eq!(lens.training.count, 128);
            assert_eq!(lens.validation.count, 128);
        }
        let json = serde_json::to_vec(&fitted.calibration).unwrap();
        let restored: Calibration = serde_json::from_slice(&json).unwrap();
        Project {
            calibration: restored,
            ..Project::default()
        }
        .validate()
        .unwrap();
    }

    #[test]
    fn poor_holdouts_and_annotation_outliers_are_rejected_without_silent_removal() {
        let mut bad = session(false);
        for observation in &mut bad.lenses[0].observations {
            if observation.validation {
                observation.pixel[0] += 8.;
            }
        }
        assert!(fit(&bad).is_err());
        let mut outlier = session(false);
        outlier.lenses[0].observations[18].pixel[0] += 25.;
        assert!(fit(&outlier).is_err());
    }

    #[test]
    fn overlap_only_and_missing_outer_field_are_not_full_field_calibration() {
        for keep in [0, 1] {
            let mut narrow = session(false);
            narrow.lenses[0].observations.retain(|p| {
                // Use known generation order's radius inferred independently from image.
                let rho = (p.pixel[0] + 0.5 - 492.).hypot(p.pixel[1] + 0.5 - 503.);
                if keep == 0 { rho > 350. } else { rho < 350. }
            });
            assert!(fit(&narrow).is_err());
        }
    }

    #[test]
    fn qr_rejects_single_ring_rank_deficiency_and_monotonicity_is_analytic() {
        let mut rows = Vec::new();
        for azimuth in 0..20 {
            let phi = azimuth as f64 * std::f64::consts::TAU / 20.;
            rows.push([
                1.,
                0.,
                phi.cos() * 0.7,
                phi.cos() * 0.7_f64.powi(3),
                phi.cos() * 0.7_f64.powi(5),
            ]);
            rows.push([
                0.,
                1.,
                phi.sin() * 0.7,
                phi.sin() * 0.7_f64.powi(3),
                phi.sin() * 0.7_f64.powi(5),
            ]);
        }
        assert!(solve_qr(rows, vec![0.; 40]).is_err());
        assert!(monotone([0.43, 0.045, 0.02]));
        // A narrow derivative dip around t²=.5 may fall between sampled grid points.
        assert!(!monotone([0.25 - 1e-7, -1. / 3., 1. / 5.]));
    }

    #[test]
    fn condition_diagnostic_is_invariant_under_equivalent_column_orders() {
        let mut rows = Vec::new();
        for t in [0.06_f64, 0.2, 0.4, 0.6, 0.8, 1.] {
            for direction in 0..8 {
                let phi = direction as f64 * std::f64::consts::TAU / 8.;
                rows.push([
                    1.,
                    0.,
                    phi.cos() * t,
                    phi.cos() * t.powi(3),
                    phi.cos() * t.powi(5),
                ]);
                rows.push([
                    0.,
                    1.,
                    phi.sin() * t,
                    phi.sin() * t.powi(3),
                    phi.sin() * t.powi(5),
                ]);
            }
        }
        let rhs = vec![0.; rows.len()];
        let (_, original) = solve_qr(rows.clone(), rhs.clone()).unwrap();
        for first in 0..5 {
            for second in first + 1..5 {
                let mut permuted = rows.clone();
                for row in &mut permuted {
                    row.swap(first, second);
                }
                let (_, other) = solve_qr(permuted, rhs.clone()).unwrap();
                assert!(
                    close(original, other),
                    "Equivalent columns {first}/{second}: {original:.17} versus {other:.17}"
                );
            }
        }
    }

    #[test]
    fn malformed_measurements_and_unsupported_versions_fail_explicitly() {
        let mut malformed = session(false);
        malformed.version = 2;
        assert!(fit(&malformed).is_err());
        malformed = session(false);
        malformed.lenses[0].observations[0].ray = [0.; 3];
        assert!(fit(&malformed).is_err());
        malformed = session(false);
        malformed.lenses[0].observations[0].pixel = [f64::NAN, 10.];
        assert!(fit(&malformed).is_err());
        malformed = session(false);
        malformed.lenses[0].image_size = [1000, 999];
        assert!(fit(&malformed).is_err());
    }

    #[test]
    fn loaded_evidence_rejects_forged_diagnostics_and_stale_geometry() {
        let fitted = fit(&session(false)).unwrap();
        let mut forged = fitted.calibration.clone();
        std::sync::Arc::make_mut(forged.measurement.as_mut().unwrap()).lenses[0]
            .training
            .rms_px = -1.;
        assert!(
            Project {
                calibration: forged,
                ..Project::default()
            }
            .validate()
            .is_err()
        );
        let mut tiny_negative = fitted.calibration.clone();
        std::sync::Arc::make_mut(tiny_negative.measurement.as_mut().unwrap()).lenses[0]
            .training
            .rms_px = -1e-10;
        assert!(
            Project {
                calibration: tiny_negative,
                ..Project::default()
            }
            .validate()
            .is_err()
        );
        let mut stale = fitted.calibration;
        stale.lenses[0].center[0] += 0.001;
        assert!(
            Project {
                calibration: stale,
                ..Project::default()
            }
            .validate()
            .is_err()
        );
    }

    /// Same six-ring/eight-direction design as the standalone Python numerical
    /// fixture generator. Body rays use explicit elementary rotations, not the
    /// renderer's quaternion transform. These are invented optics, not camera data.
    fn symmetric_capture_fixture() -> CalibrationSession {
        let lenses = std::array::from_fn(|index| {
            let rotation: [f64; 3] = if index == 0 {
                [0.4, -0.8, 0.2]
            } else {
                [179.3, 0.5, -0.4]
            };
            let center = if index == 0 {
                [0.492, 0.506]
            } else {
                [0.507, 0.489]
            };
            let [yaw, pitch, roll] = rotation.map(f64::to_radians);
            let mut observations = Vec::new();
            for (validation, rings) in [
                (false, [0.06_f64, 0.2, 0.4, 0.6, 0.8, 1.]),
                (true, [0.08, 0.3, 0.5, 0.7, 0.92, 1.]),
            ] {
                for t in rings {
                    for direction in 0..8 {
                        let phi = (direction as f64 + if validation { 0.3 } else { 0. })
                            * std::f64::consts::TAU
                            / 8.;
                        let theta = 100_f64.to_radians() * t;
                        let (x, y, z) = (
                            theta.sin() * phi.cos(),
                            theta.sin() * phi.sin(),
                            theta.cos(),
                        );
                        let (x, y) = (
                            roll.cos() * x - roll.sin() * y,
                            roll.sin() * x + roll.cos() * y,
                        );
                        let (y, z) = (
                            pitch.cos() * y + pitch.sin() * z,
                            -pitch.sin() * y + pitch.cos() * z,
                        );
                        let ray = [
                            yaw.cos() * x + yaw.sin() * z,
                            y,
                            -yaw.sin() * x + yaw.cos() * z,
                        ];
                        let rho = 0.39 * t + 0.03 * t.powi(3) + 0.01 * t.powi(5);
                        let mut pixel = [
                            (center[0] + phi.cos() * rho) * 1024. - 0.5,
                            (center[1] - phi.sin() * rho) * 1024. - 0.5,
                        ];
                        if validation {
                            pixel[0] += 0.08 * (phi * 3. + t).sin();
                            pixel[1] += 0.08 * (phi * 2. - t).cos();
                        }
                        observations.push(Observation {
                            ray,
                            pixel,
                            validation,
                        });
                    }
                }
            }
            LensSession {
                image_size: [1024, 1024],
                rotation,
                fov: 200.,
                observations,
            }
        });
        CalibrationSession { version:1,name:"Synthetic numerical fixture - NOT camera calibration".into(),
            camera:CameraModel::X5,guard:LensGuard::Premium,
            provenance:"Invented independently generated rays/pixels; no actual camera or cover was measured".into(),lenses }
    }

    #[test]
    fn symmetric_capture_reports_survive_repeated_json_and_one_ulp_ray_changes() {
        let fitted = fit(&symmetric_capture_fixture()).unwrap();
        assert!(close(
            fitted.report.lenses[0].condition_estimate,
            fitted.report.lenses[1].condition_estimate
        ));
        let mut project = Project {
            calibration: fitted.calibration,
            ..Project::default()
        };
        let original_ray = project
            .calibration
            .measurement
            .as_ref()
            .unwrap()
            .session
            .lenses[0]
            .observations[3]
            .ray;
        for _ in 0..8 {
            let json = serde_json::to_vec_pretty(&project).unwrap();
            project = serde_json::from_slice(&json).unwrap();
            let returned_ray = project
                .calibration
                .measurement
                .as_ref()
                .unwrap()
                .session
                .lenses[0]
                .observations[3]
                .ray;
            assert!(
                returned_ray
                    .iter()
                    .zip(original_ray)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "Measurement doubles must survive JSON exactly"
            );
            project.validate().unwrap();
        }
        // An equivalent decimal source or another build's arithmetic can differ
        // by one ULP without changing the identifiable design or optical solution.
        let retained = std::sync::Arc::make_mut(project.calibration.measurement.as_mut().unwrap());
        for lens in &mut retained.session.lenses {
            for observation in &mut lens.observations {
                observation.ray = observation.ray.map(f64::next_up);
            }
        }
        project.validate().unwrap();
    }
}
