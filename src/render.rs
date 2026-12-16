//! CPU reference renderer. Sphere coordinates are right/up/forward; FOV is horizontal.
use crate::model::{LensCalibration, Project, SourceLayout, Stabilization, View};
use glam::{DQuat, DVec3};
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};

#[derive(Clone, Debug)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbFrame {
    pub fn valid(&self) -> bool {
        self.width > 0
            && self.height > 0
            && self.width as usize * self.height as usize * 3 == self.data.len()
    }
}

pub fn view_rotation(view: View) -> DQuat {
    DQuat::from_rotation_y(view.yaw.to_radians())
        * DQuat::from_rotation_x(-view.pitch.to_radians())
        * DQuat::from_rotation_z(view.roll.to_radians())
}

/// Converts telemetry's right/down/forward frame to renderer's right/up/forward frame.
pub fn sensor_rotation(orientation: DQuat) -> DQuat {
    if !orientation.is_finite() || orientation.length_squared() < 1e-12 {
        return DQuat::IDENTITY;
    }
    DQuat::from_xyzw(-orientation.x, orientation.y, -orientation.z, orientation.w).normalize()
}

pub fn stabilization_rotation(project: &Project, orientation: DQuat) -> DQuat {
    stabilization_rotation_for_mode(project.stabilization, orientation)
}

pub fn stabilization_rotation_at(project: &Project, time: f64, orientation: DQuat) -> DQuat {
    stabilization_rotation_for_mode(project.stabilization_at(time), orientation)
}

pub fn stabilization_rotation_for_mode(mode: Stabilization, orientation: DQuat) -> DQuat {
    let sensor = sensor_rotation(orientation);
    match mode {
        Stabilization::Off => DQuat::IDENTITY,
        Stabilization::Lock => sensor.inverse(),
        Stabilization::Horizon => {
            let forward = sensor * DVec3::Z;
            let heading = DQuat::from_rotation_y(forward.x.atan2(forward.z));
            sensor.inverse() * heading
        }
    }
}

/// Render perspective output directly from a panorama or packed pair of fisheyes.
/// `orientation` is the body-to-world quaternion returned by Telemetry::orientation_at.
pub fn render(
    source: &RgbFrame,
    project: &Project,
    time: f64,
    width: u32,
    height: u32,
    orientation: DQuat,
) -> RgbFrame {
    let rotation = stabilization_rotation_at(project, time, orientation)
        * view_rotation(project.view_at(time));
    let tangent = (project.view_at(time).fov.clamp(10., 170.).to_radians() * 0.5).tan();
    let aspect = width.max(1) as f64 / height.max(1) as f64;
    draw(source, project, width, height, |x, y| {
        rotation
            * DVec3::new(
                (2. * x - 1.) * tangent,
                (1. - 2. * y) * tangent / aspect,
                1.,
            )
            .normalize()
    })
}

/// Build an unstabilized panorama for template tracking, diagnostics and export tests.
pub fn equirectangular(source: &RgbFrame, project: &Project, width: u32, height: u32) -> RgbFrame {
    equirectangular_with_compensation(source, project, width, height, DQuat::IDENTITY)
}

/// Build a panorama whose output-sphere rays are rotated into the raw source
/// sphere by `compensation`, as in the perspective renderer. This accepts a
/// renderer-space rotation, not telemetry's right/down/forward quaternion.
/// Non-finite, zero-length or overflowing rotations safely use identity.
pub fn equirectangular_with_compensation(
    source: &RgbFrame,
    project: &Project,
    width: u32,
    height: u32,
    compensation: DQuat,
) -> RgbFrame {
    let length_squared = compensation.length_squared();
    let compensation =
        if compensation.is_finite() && length_squared.is_finite() && length_squared >= 1e-12 {
            compensation.normalize()
        } else {
            DQuat::IDENTITY
        };
    draw(source, project, width, height, |x, y| {
        let longitude = (x - 0.5) * TAU;
        let latitude = (0.5 - y) * PI;
        compensation
            * DVec3::new(
                latitude.cos() * longitude.sin(),
                latitude.sin(),
                latitude.cos() * longitude.cos(),
            )
    })
}

fn draw<F>(source: &RgbFrame, project: &Project, width: u32, height: u32, ray: F) -> RgbFrame
where
    F: Fn(f64, f64) -> DVec3 + Sync,
{
    let mut frame = RgbFrame {
        width,
        height,
        data: vec![0; width as usize * height as usize * 3],
    };
    if !source.valid() || width == 0 || height == 0 {
        return frame;
    }
    let packed = project
        .source
        .as_ref()
        .is_some_and(|s| s.layout != SourceLayout::Equirectangular);
    let rotations = project.calibration.lenses.each_ref().map(|lens| {
        let [yaw, pitch, roll] = lens.rotation;
        (DQuat::from_rotation_y(yaw.to_radians())
            * DQuat::from_rotation_x(-pitch.to_radians())
            * DQuat::from_rotation_z(roll.to_radians()))
        .inverse()
    });
    let accessory = crate::optics::GuardMap::for_calibration(&project.calibration);
    frame
        .data
        .par_chunks_mut(width as usize * 3)
        .enumerate()
        .for_each(|(row, pixels)| {
            for (column, pixel) in pixels.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let direction = ray(
                    (column as f64 + 0.5) / width as f64,
                    (row as f64 + 0.5) / height as f64,
                );
                let color = if packed {
                    stitch(source, direction, project, &rotations, accessory.as_ref())
                } else {
                    let x =
                        (direction.x.atan2(direction.z) / TAU + 0.5) * source.width as f64 - 0.5;
                    let y =
                        (0.5 - direction.y.clamp(-1., 1.).asin() / PI) * source.height as f64 - 0.5;
                    bilinear(source, x, y, 0, source.width, true)
                };
                for c in 0..3 {
                    pixel[c] = color[c].round().clamp(0., 255.) as u8;
                }
            }
        });
    frame
}

fn smoothstep(low: f64, high: f64, value: f64) -> f64 {
    let t = ((value - low) / (high - low).max(1e-10)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn stitch(
    source: &RgbFrame,
    direction: DVec3,
    project: &Project,
    rotations: &[DQuat; 2],
    accessory: Option<&crate::optics::GuardMap>,
) -> [f64; 3] {
    let lens_width = source.width / 2;
    if lens_width == 0 {
        return [0.; 3];
    }
    let blend = project
        .calibration
        .seam_blend_deg
        .to_radians()
        .clamp(0.001, PI / 6.);
    let mut sum = [0.; 3];
    let mut total = 0.;
    for (index, lens) in project.calibration.lenses.iter().enumerate() {
        let local = rotations[index] * direction;
        let theta = local.z.clamp(-1., 1.).acos();
        let (projected_theta, radius_scale) = if let Some(map) = accessory {
            let Some(correction) = map.sample(theta) else {
                continue;
            };
            correction
        } else {
            (theta, 1.)
        };
        if !radius_scale.is_finite() || radius_scale < 0. {
            continue;
        }
        let Some([nx, ny]) = lens_coordinates(lens, local, projected_theta) else {
            continue;
        };
        // Embedded cover curves scale the final distorted image displacement,
        // including Mei's Brown terms. The optical center stays fixed.
        let [nx, ny] = if radius_scale == 1. {
            [nx, ny]
        } else {
            [
                lens.center[0] + (nx - lens.center[0]) * radius_scale,
                lens.center[1] + (ny - lens.center[1]) * radius_scale,
            ]
        };
        // Reject unrecorded canvas pixels instead of smearing their boundary into the seam.
        if !(0.0..=1.).contains(&nx) || !(0.0..=1.).contains(&ny) {
            continue;
        }
        let weight = 1. - smoothstep(PI * 0.5 - blend * 0.5, PI * 0.5 + blend * 0.5, theta);
        if weight <= 0. {
            continue;
        }
        let color = bilinear(
            source,
            nx * lens_width as f64 - 0.5 + index as f64 * lens_width as f64,
            ny * source.height as f64 - 0.5,
            index as u32 * lens_width,
            lens_width,
            false,
        );
        for c in 0..3 {
            sum[c] += color[c] * weight;
        }
        total += weight;
    }
    if total > 1e-12 {
        for channel in &mut sum {
            *channel /= total;
        }
    }
    sum
}

/// Lens-local coordinates use Y up; all image distortion parameters use Y down.
/// Accessory correction has already selected the reference lens's source angle.
fn lens_coordinates(lens: &LensCalibration, local: DVec3, theta: f64) -> Option<[f64; 2]> {
    let half_fov = lens.fov.to_radians() * 0.5;
    if !theta.is_finite() || theta < 0. || theta > half_fov {
        return None;
    }
    let lateral = local.x.hypot(local.y);
    let [nx, ny] = if let Some(mei) = &lens.mei {
        let denominator = theta.cos() + mei.xi;
        if !denominator.is_finite() || denominator <= 1e-9 {
            return None;
        }
        let projected_radius = theta.sin() / denominator;
        let (x, y) = if lateral > 1e-12 {
            (
                local.x / lateral * projected_radius,
                -local.y / lateral * projected_radius,
            )
        } else {
            (0., 0.)
        };
        let r2 = x * x + y * y;
        let [k1, k2, k3] = mei.radial;
        let [p1, p2] = mei.tangential;
        let radial = 1. + r2 * (k1 + r2 * (k2 + r2 * k3));
        let xd = x * radial + 2. * p1 * x * y + p2 * (r2 + 2. * x * x);
        let yd = y * radial + p1 * (r2 + 2. * y * y) + 2. * p2 * x * y;
        [
            lens.center[0] + mei.focal[0] * xd,
            lens.center[1] + mei.focal[1] * yd,
        ]
    } else {
        let radial = radial_fraction(lens, theta, half_fov);
        if !radial.is_finite() || radial < 0. {
            return None;
        }
        let factor = if lateral > 1e-12 {
            lens.radius * radial / lateral
        } else {
            0.
        };
        [
            lens.center[0] + factor * local.x,
            lens.center[1] - factor * local.y,
        ]
    };
    if nx.is_finite() && ny.is_finite() {
        Some([nx, ny])
    } else {
        None
    }
}

/// Coefficients describe c1*theta + c2*theta² + …, normalized at the field edge.
fn radial_fraction(lens: &LensCalibration, theta: f64, edge: f64) -> f64 {
    if lens.radial.is_empty() {
        return theta / edge;
    }
    let polynomial = |angle: f64| {
        lens.radial
            .iter()
            .rev()
            .fold(0., |sum, coefficient| (sum + coefficient) * angle)
    };
    let at_edge = polynomial(edge);
    if at_edge.abs() < 1e-12 {
        return f64::NAN;
    }
    polynomial(theta) / at_edge
}

fn bilinear(frame: &RgbFrame, x: f64, y: f64, left: u32, width: u32, wrap: bool) -> [f64; 3] {
    let floor_x = x.floor();
    let floor_y = y.floor();
    let tx = x - floor_x;
    let ty = y - floor_y;
    let column = |n: f64| {
        if wrap {
            (n as i64).rem_euclid(width as i64) as u32
        } else {
            n.clamp(left as f64, (left + width - 1) as f64) as u32
        }
    };
    let row = |n: f64| n.clamp(0., (frame.height - 1) as f64) as u32;
    let mut result = [0.; 3];
    for (px, wx) in [(column(floor_x), 1. - tx), (column(floor_x + 1.), tx)] {
        for (py, wy) in [(row(floor_y), 1. - ty), (row(floor_y + 1.), ty)] {
            let offset = ((py * frame.width + px) * 3) as usize;
            for (c, value) in result.iter_mut().enumerate() {
                *value += frame.data[offset + c] as f64 * wx * wy;
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MediaSource;
    fn packed_project() -> Project {
        Project {
            source: Some(MediaSource {
                rear_first: false,
                path: "dummy".into(),
                second_path: None,
                layout: SourceLayout::DualFisheye,
                duration: 1.,
                fps: 30.,
            }),
            ..Default::default()
        }
    }
    #[test]
    fn overlap_normalizes_color_without_black_seam() {
        let source = RgbFrame {
            width: 200,
            height: 100,
            data: vec![137; 200 * 100 * 3],
        };
        let result = equirectangular(&source, &packed_project(), 360, 180);
        // Equator crosses both side seams; poles touch unrecorded square corners.
        let row = &result.data[90 * 360 * 3..91 * 360 * 3];
        assert!(row.iter().all(|v| *v == 137));
    }
    #[test]
    fn each_lens_is_sampled_without_crossing_packed_boundary() {
        let mut frame = RgbFrame {
            width: 40,
            height: 20,
            data: vec![0; 40 * 20 * 3],
        };
        for y in 0..20 {
            for x in 0..40 {
                frame.data[(y * 40 + x) * 3 + if x < 20 { 0 } else { 2 }] = 255;
            }
        }
        let project = packed_project();
        let front = render(&frame, &project, 0., 3, 3, DQuat::IDENTITY);
        assert_eq!(&front.data[12..15], &[255, 0, 0]);
        let mut rear_project = project;
        rear_project.keyframes[0].view.yaw = 180.;
        let rear = render(&frame, &rear_project, 0., 3, 3, DQuat::IDENTITY);
        assert_eq!(&rear.data[12..15], &[0, 0, 255]);
    }
    #[test]
    fn panorama_wrap_interpolates_across_longitude_seam() {
        let frame = RgbFrame {
            width: 2,
            height: 1,
            data: vec![0, 0, 0, 200, 200, 200],
        };
        assert_eq!(bilinear(&frame, -0.5, 0., 0, 2, true), [100.; 3]);
    }

    fn panorama_pattern(width: u32, height: u32) -> RgbFrame {
        let mut data = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                data.extend_from_slice(&[
                    ((x * 29 + y * 7) % 256) as u8,
                    ((x * 3 + y * 41) % 256) as u8,
                    ((x * 13 + y * 19) % 256) as u8,
                ]);
            }
        }
        RgbFrame {
            width,
            height,
            data,
        }
    }

    #[test]
    fn compensated_panorama_identity_preserves_pixel_centers_and_invalid_rotations() {
        let source = panorama_pattern(72, 36);
        let project = Project::default();
        let unchanged = equirectangular(&source, &project, 72, 36);
        assert_eq!(unchanged.data, source.data);
        for compensation in [
            DQuat::IDENTITY,
            DQuat::from_xyzw(0., 0., 0., 2.),
            DQuat::from_xyzw(0., 0., 0., 0.),
            DQuat::from_xyzw(f64::NAN, 0., 0., 1.),
            DQuat::from_xyzw(0., f64::INFINITY, 0., 1.),
            DQuat::from_xyzw(1e308, 0., 0., 1.),
        ] {
            let actual = equirectangular_with_compensation(&source, &project, 72, 36, compensation);
            assert_eq!(actual.data, unchanged.data, "Rotation {compensation:?}");
        }
    }

    #[test]
    fn compensated_panorama_positive_yaw_shifts_source_columns_and_wraps_seam() {
        let source = panorama_pattern(72, 36);
        let actual = equirectangular_with_compensation(
            &source,
            &Project::default(),
            72,
            36,
            DQuat::from_rotation_y(PI * 0.5),
        );
        for y in 0..36usize {
            for x in 0..72usize {
                let output = (y * 72 + x) * 3;
                let input = (y * 72 + (x + 18) % 72) * 3;
                assert_eq!(
                    actual.data[output..output + 3],
                    source.data[input..input + 3],
                    "Output pixel {x},{y}"
                );
            }
        }
    }

    #[test]
    fn compensated_panorama_matches_independent_rotated_rays_and_perspective_centers() {
        let source = panorama_pattern(96, 48);
        let project = Project::default();
        for [yaw, pitch, roll] in [[0., -33., 0.], [0., 0., 42.], [79., -33., 42.]] {
            let (sy, cy) = f64::to_radians(yaw).sin_cos();
            let (sx, cx) = f64::to_radians(-pitch).sin_cos();
            let (sz, cz) = f64::to_radians(roll).sin_cos();
            let compensation = DQuat::from_rotation_y(yaw.to_radians())
                * DQuat::from_rotation_x(-pitch.to_radians())
                * DQuat::from_rotation_z(roll.to_radians());
            let actual = equirectangular_with_compensation(&source, &project, 12, 6, compensation);
            for row in 0..6usize {
                for column in 0..12usize {
                    // Scalar rotation matrices, independent of quaternion-vector
                    // multiplication and the panorama closure under test.
                    let longitude = ((column as f64 + 0.5) / 12. - 0.5) * TAU;
                    let latitude = (0.5 - (row as f64 + 0.5) / 6.) * PI;
                    let x = latitude.cos() * longitude.sin();
                    let y = latitude.sin();
                    let z = latitude.cos() * longitude.cos();
                    let (zx, zy) = (cz * x - sz * y, sz * x + cz * y);
                    let (xy, xz) = (cx * zy - sx * z, sx * zy + cx * z);
                    let ray = DVec3::new(cy * zx + sy * xz, xy, -sy * zx + cy * xz);
                    let u = (ray.x.atan2(ray.z) / TAU + 0.5) * 96. - 0.5;
                    let v = (0.5 - ray.y.clamp(-1., 1.).asin() / PI) * 48. - 0.5;
                    let x0 = u.floor() as i64;
                    let y0 = v.floor() as i64;
                    let (tx, ty) = (u - u.floor(), v - v.floor());
                    let sample = |x: i64, y: i64, channel: usize| {
                        let index = (y.clamp(0, 47) as usize * 96 + x.rem_euclid(96) as usize) * 3
                            + channel;
                        source.data[index] as f64
                    };
                    let offset = (row * 12 + column) * 3;
                    for channel in 0..3 {
                        let top =
                            sample(x0, y0, channel) * (1. - tx) + sample(x0 + 1, y0, channel) * tx;
                        let bottom = sample(x0, y0 + 1, channel) * (1. - tx)
                            + sample(x0 + 1, y0 + 1, channel) * tx;
                        let expected = (top * (1. - ty) + bottom * ty).round() as u8;
                        assert_eq!(actual.data[offset + channel], expected);
                    }
                    let mut centered = project.clone();
                    centered.keyframes[0].view.yaw = ray.x.atan2(ray.z).to_degrees();
                    centered.keyframes[0].view.pitch = ray.y.clamp(-1., 1.).asin().to_degrees();
                    let perspective = render(&source, &centered, 0., 1, 1, DQuat::IDENTITY);
                    assert_eq!(actual.data[offset..offset + 3], perspective.data);
                }
            }
        }
    }
    #[test]
    fn positive_pitch_looks_up_and_positive_yaw_looks_right() {
        let direction = view_rotation(View {
            yaw: 30.,
            pitch: 20.,
            ..Default::default()
        }) * DVec3::Z;
        assert!(direction.x > 0. && direction.y > 0.);
    }

    #[test]
    fn rendering_resolves_step_mode_at_frame_time_and_keeps_legacy_baseline_helper() {
        let mut source = RgbFrame {
            width: 256,
            height: 128,
            data: vec![0; 256 * 128 * 3],
        };
        for y in 0..128 {
            for x in 0..256 {
                let offset = (y * 256 + x) * 3;
                source.data[offset..offset + 3].copy_from_slice(&[
                    x as u8,
                    (y * 2) as u8,
                    ((x + y) % 256) as u8,
                ]);
            }
        }
        let mut timed = Project::default();
        timed.set_stabilization_keyframe(1., Stabilization::Lock);
        timed.set_stabilization_keyframe(2., Stabilization::Horizon);
        timed.set_stabilization_keyframe(3., Stabilization::Off);
        let sensor = DQuat::from_rotation_y(0.35)
            * DQuat::from_rotation_x(-0.2)
            * DQuat::from_rotation_z(0.1);
        assert_eq!(stabilization_rotation(&timed, sensor), DQuat::IDENTITY);
        let mut outputs = Vec::new();
        for (time, mode) in [
            (0.9, Stabilization::Off),
            (1., Stabilization::Lock),
            (1.9, Stabilization::Lock),
            (2., Stabilization::Horizon),
            (3., Stabilization::Off),
        ] {
            let reference = Project {
                stabilization: mode,
                ..Project::default()
            };
            let actual = render(&source, &timed, time, 7, 5, sensor);
            let expected = render(&source, &reference, time, 7, 5, sensor);
            assert_eq!(actual.data, expected.data, "Mode at {time}");
            outputs.push(actual.data);
        }
        assert_ne!(outputs[0], outputs[1]);
        assert_ne!(outputs[1], outputs[3]);
        assert_eq!(outputs[0], outputs[4]);
    }
    #[test]
    #[cfg(feature = "legacy-guard-curves")]
    fn accessory_curve_changes_sample_geometry_and_matching_reference_is_identity() {
        use crate::model::{CameraModel, LensGuard};
        let mut frame = RgbFrame {
            width: 2000,
            height: 1000,
            data: vec![0; 2000 * 1000 * 3],
        };
        for y in 0..1000 {
            for x in 0..2000 {
                frame.data[(y * 2000 + x) * 3] = ((x % 1000) as f64 / 999. * 255.) as u8;
            }
        }
        let mut project = packed_project();
        project.calibration.camera = CameraModel::X4;
        project.calibration.lens_type = Some(71);
        project.keyframes[0].view.yaw = 60.;
        let bare = render(&frame, &project, 0., 1, 1, DQuat::IDENTITY);
        project.calibration.guard = LensGuard::Standard;
        project.calibration.guard_correction = true;
        let guard = render(&frame, &project, 0., 1, 1, DQuat::IDENTITY);
        assert!(
            guard.data[0] > bare.data[0],
            "Guard angle must sample farther from the source lens center"
        );
        project.calibration.reference_guard = LensGuard::Standard;
        assert_eq!(
            render(&frame, &project, 0., 1, 1, DQuat::IDENTITY).data,
            bare.data
        );
    }
    #[test]
    fn mei_axis_and_anisotropic_focal_lengths_use_image_down_coordinates() {
        use crate::model::MeiProjection;
        let lens = LensCalibration {
            center: [0.47, 0.53],
            mei: Some(MeiProjection {
                xi: 1.,
                focal: [0.8, 0.4],
                radial: [0.; 3],
                tangential: [0.; 2],
            }),
            ..Default::default()
        };
        assert_eq!(lens_coordinates(&lens, DVec3::Z, 0.).unwrap(), lens.center);
        let local = DVec3::new(0.5, 0.5, 0.5_f64.sqrt());
        let [x, y] = lens_coordinates(&lens, local, std::f64::consts::FRAC_PI_4).unwrap();
        assert!(x > lens.center[0] && y < lens.center[1]);
        assert!(((x - lens.center[0]) / (lens.center[1] - y) - 2.).abs() < 1e-12);
    }
    #[test]
    fn mei_brown_radial_and_tangential_terms_match_independent_numeric_projection() {
        use crate::model::MeiProjection;
        let lens = LensCalibration {
            center: [0.4, 0.6],
            mei: Some(MeiProjection {
                xi: 1.,
                focal: [0.4, 0.5],
                radial: [0.1, -0.02, 0.003],
                tangential: [0.01, -0.02],
            }),
            ..Default::default()
        };
        let theta = std::f64::consts::PI / 3.;
        let local = DVec3::new(0.6 * theta.sin(), 0.8 * theta.sin(), theta.cos());
        let [x, y] = lens_coordinates(&lens, local, theta).unwrap();
        // Independent Python scalar calculation, with p1 vertical and p2 horizontal.
        assert!((x - 0.5370236759559711).abs() < 1e-12);
        assert!((y - 0.36884942896227035).abs() < 1e-12);
    }
    #[test]
    fn mei_rejects_nonphysical_denominator_and_beyond_field_rays() {
        use crate::model::MeiProjection;
        let mut lens = LensCalibration {
            mei: Some(MeiProjection {
                xi: 0.,
                focal: [0.5; 2],
                radial: [0.; 3],
                tangential: [0.; 2],
            }),
            ..Default::default()
        };
        let theta = 95_f64.to_radians();
        assert!(lens_coordinates(&lens, DVec3::new(theta.sin(), 0., theta.cos()), theta).is_none());
        lens.mei.as_mut().unwrap().xi = 2.;
        assert!(lens_coordinates(&lens, DVec3::Z, 101_f64.to_radians()).is_none());
        assert!(lens_coordinates(&lens, DVec3::Z, f64::NAN).is_none());
    }
}
