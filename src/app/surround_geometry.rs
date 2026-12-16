//! ERP overview geometry in the exact displayed panorama/output frames.
use glam::{DQuat, DVec3};
use gyro_reframe::{model::View, render};
use std::f64::consts::{PI, TAU};

const EDGE_SAMPLES: usize = 32;

fn rotation(value: DQuat) -> Option<DQuat> {
    let length = value.length_squared();
    (value.is_finite() && length.is_finite() && length > 1e-12).then(|| value.normalize())
}

fn direction(value: DVec3) -> Option<DVec3> {
    let length = value.length_squared();
    (value.is_finite() && length.is_finite() && length > 1e-24).then(|| value.normalize())
}

/// Normalized overview pixel position to raw right/up/forward body direction.
/// `panorama_compensation` describes the panorama that is actually displayed.
pub(super) fn body_direction(point: [f32; 2], panorama_compensation: DQuat) -> Option<DVec3> {
    if !point
        .iter()
        .all(|v| v.is_finite() && (0. ..=1.).contains(v))
    {
        return None;
    }
    let compensation = rotation(panorama_compensation)?;
    let longitude = (f64::from(point[0]) - 0.5) * TAU;
    let latitude = (0.5 - f64::from(point[1])) * PI;
    let (slon, clon) = longitude.sin_cos();
    let (slat, clat) = latitude.sin_cos();
    direction(compensation * DVec3::new(clat * slon, slat, clat * clon))
}

fn uv_in_panorama(body: DVec3, inverse: DQuat) -> Option<[f64; 2]> {
    let local = inverse * direction(body)?;
    Some([
        (local.x.atan2(local.z) / TAU + 0.5).clamp(0., 1.),
        (0.5 - local.y.clamp(-1., 1.).asin() / PI).clamp(0., 1.),
    ])
}

/// Raw body direction to normalized ERP overview coordinates. The two horizontal
/// seam endpoints represent the same ray; longitude at a pole is arbitrary.
pub(super) fn panorama_uv(body: DVec3, panorama_compensation: DQuat) -> Option<[f32; 2]> {
    let inverse = rotation(panorama_compensation)?.inverse();
    Some(uv_in_panorama(body, inverse)?.map(|value| value as f32))
}

fn split_seam(points: &[[f64; 2]]) -> Vec<Vec<[f32; 2]>> {
    let Some(first) = points.first() else {
        return Vec::new();
    };
    let mut result = Vec::new();
    let mut current = vec![first.map(|value| value as f32)];
    for pair in points.windows(2) {
        let [previous, next] = [pair[0], pair[1]];
        let jump = next[0] - previous[0];
        if jump.abs() > 0.5 {
            // Interpolate the unwrapped ERP edge to its0/1 seam crossing.
            // Add both copies of the crossing, never a line across the canvas.
            let (unwrapped, boundary, opposite) = if jump < 0. {
                (next[0] + 1., 1., 0.)
            } else {
                (next[0] - 1., 0., 1.)
            };
            let fraction = ((boundary - previous[0]) / (unwrapped - previous[0])).clamp(0., 1.);
            let vertical = (previous[1] + fraction * (next[1] - previous[1])).clamp(0., 1.);
            current.push([boundary as f32, vertical as f32]);
            if current.len() >= 2 {
                result.push(current);
            }
            current = vec![[opposite as f32, vertical as f32]];
        }
        current.push(next.map(|value| value as f32));
    }
    if current.len() >= 2 {
        result.push(current);
    }
    result
}

/// Perspective output border in the overview. Use the actual displayed frame's
/// View/compensation and output width/height, rather than pending UI controls.
/// Four edges are sampled32times each and ERP seam crossings are split.
pub(super) fn output_outline(
    view: View,
    output_comp: DQuat,
    aspect: f64,
    panorama_comp: DQuat,
) -> Vec<Vec<[f32; 2]>> {
    if ![view.yaw, view.pitch, view.roll, view.fov, aspect]
        .iter()
        .all(|value| value.is_finite())
        || view.pitch.abs() > 90.
        || view.fov <= 0.
        || view.fov >= 180.
        || aspect <= 0.
    {
        return Vec::new();
    }
    let (Some(output_comp), Some(panorama_comp)) = (rotation(output_comp), rotation(panorama_comp))
    else {
        return Vec::new();
    };
    let tangent = (view.fov.to_radians() * 0.5).tan();
    let vertical = tangent / aspect;
    if !tangent.is_finite() || !vertical.is_finite() || tangent <= 0. || vertical <= 0. {
        return Vec::new();
    }
    let output_rotation = output_comp * render::view_rotation(view);
    let inverse = panorama_comp.inverse();
    let mut points = Vec::with_capacity(4 * EDGE_SAMPLES);
    for edge in 0..4 {
        for sample in 0..EDGE_SAMPLES {
            let fraction = sample as f64 / (EDGE_SAMPLES - 1) as f64;
            let [x, y] = match edge {
                0 => [fraction, 0.],
                1 => [1., fraction],
                2 => [1. - fraction, 1.],
                _ => [0., 1. - fraction],
            };
            let local = DVec3::new((2. * x - 1.) * tangent, (1. - 2. * y) * vertical, 1.);
            let Some(body) = direction(local) else {
                return Vec::new();
            };
            let Some(point) = uv_in_panorama(output_rotation * body, inverse) else {
                return Vec::new();
            };
            points.push(point);
        }
    }
    split_seam(&points)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_paths(paths: &[Vec<[f32; 2]>]) {
        assert!(!paths.is_empty());
        for path in paths {
            assert!(path.len() >= 2);
            assert!(
                path.iter()
                    .flatten()
                    .all(|v| v.is_finite() && (0. ..=1.).contains(v))
            );
            assert!(
                path.windows(2)
                    .all(|points| (points[1][0] - points[0][0]).abs() <= 0.500001)
            );
        }
    }

    #[test]
    fn overview_axes_seam_and_poles_map_to_expected_body_directions() {
        for (uv, expected) in [
            ([0.5, 0.5], DVec3::Z),
            ([0.75, 0.5], DVec3::X),
            ([0.25, 0.5], -DVec3::X),
            ([0., 0.5], -DVec3::Z),
            ([1., 0.5], -DVec3::Z),
            ([0.2, 0.], DVec3::Y),
            ([0.8, 1.], -DVec3::Y),
        ] {
            assert!((body_direction(uv, DQuat::IDENTITY).unwrap() - expected).length() < 1e-12);
        }
    }

    #[test]
    fn overview_roundtrip_uses_nonidentity_compensation_without_mirroring() {
        let comp = DQuat::from_euler(glam::EulerRot::YXZ, 2.1, -0.8, 0.4);
        for uv in [
            [0., 0.5],
            [1., 0.5],
            [0.001, 0.001],
            [0.999, 0.999],
            [0.32, 0.68],
            [0.17, 0.],
            [0.9, 1.],
        ] {
            let body = body_direction(uv, comp).unwrap();
            let recovered = panorama_uv(body, comp).unwrap();
            let recovered_body = body_direction(recovered, comp).unwrap();
            assert!((recovered_body - body).length() < 3e-7);
            if uv[1] > 0. && uv[1] < 1. {
                let distance = (f64::from(recovered[0]) - f64::from(uv[0])).abs();
                assert!(distance.min((1. - distance).abs()) < 1e-6);
                assert!((recovered[1] - uv[1]).abs() < 1e-6);
            }
        }
        assert!((body_direction([0.5, 0.5], comp).unwrap() - comp * DVec3::Z).length() < 1e-12);
    }

    #[test]
    fn output_edges_and_corners_match_the_actual_perspective_frustum() {
        let view = View {
            yaw: 27.,
            pitch: -13.,
            roll: 19.,
            fov: 72.,
        };
        let output = DQuat::from_euler(glam::EulerRot::YXZ, 0.2, 0.5, -0.1);
        let pano = output * render::view_rotation(view);
        let paths = output_outline(view, output, 1.7, pano);
        assert_paths(&paths);
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].len(), 4 * EDGE_SAMPLES);
        assert_eq!(paths[0].first(), paths[0].last());
        let inverse = (output * render::view_rotation(view)).inverse();
        let tangent = (view.fov.to_radians() * 0.5).tan();
        for point in &paths[0] {
            let local = inverse * body_direction(*point, pano).unwrap();
            let x = local.x / local.z / tangent;
            let y = local.y / local.z / tangent * 1.7;
            assert!(x.abs() <= 1.000002 && y.abs() <= 1.000002);
            assert!((x.abs() - 1.).abs() < 2e-6 || (y.abs() - 1.).abs() < 2e-6);
        }
        for point in [
            paths[0][0],
            paths[0][EDGE_SAMPLES - 1],
            paths[0][2 * EDGE_SAMPLES - 1],
            paths[0][3 * EDGE_SAMPLES - 1],
        ] {
            let local = inverse * body_direction(point, pano).unwrap();
            assert!((local.x.abs() / local.z / tangent - 1.).abs() < 2e-6);
            assert!((local.y.abs() / local.z / tangent * 1.7 - 1.).abs() < 2e-6);
        }
        let centered = panorama_uv(output * render::view_rotation(view) * DVec3::Z, pano).unwrap();
        assert!((centered[0] - 0.5).abs() < 1e-6 && (centered[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn seam_crossings_end_at_both_boundaries_without_canvas_wide_segments() {
        let view = View {
            yaw: 180.,
            fov: 90.,
            ..View::default()
        };
        let paths = output_outline(view, DQuat::IDENTITY, 16. / 9., DQuat::IDENTITY);
        assert_paths(&paths);
        assert!(paths.len() > 1);
        for pair in paths.windows(2) {
            let a = pair[0].last().unwrap();
            let b = pair[1].first().unwrap();
            assert!((a[0] - b[0]).abs() == 1.);
            assert_eq!(a[1], b[1]);
        }
        let crossing = split_seam(&[[0.98, 0.4], [0.02, 0.6]]);
        assert_eq!(crossing.len(), 2);
        assert_eq!(*crossing[0].last().unwrap(), [1., 0.5]);
        assert_eq!(crossing[1][0], [0., 0.5]);
        let reverse = split_seam(&[[0.02, 0.6], [0.98, 0.4]]);
        assert_eq!(*reverse[0].last().unwrap(), [0., 0.5]);
        assert_eq!(reverse[1][0], [1., 0.5]);
    }

    #[test]
    fn rolled_polar_views_and_different_panorama_compensation_remain_finite() {
        let output = DQuat::from_euler(glam::EulerRot::YXZ, -2.8, 0.3, 0.9);
        let pano = DQuat::from_euler(glam::EulerRot::YXZ, 1.1, -0.7, -0.4);
        for pitch in [-90., -89.99, 0., 89.99, 90.] {
            for roll in [-179., -45., 0., 53., 179.] {
                for aspect in [9. / 16., 1., 16. / 9.] {
                    let view = View {
                        yaw: 179.9,
                        pitch,
                        roll,
                        fov: 120.,
                    };
                    assert_paths(&output_outline(view, output, aspect, pano));
                }
            }
        }
    }

    #[test]
    fn malformed_inputs_fail_safe_without_partial_outlines() {
        let invalid_quaternions = [
            DQuat::from_xyzw(0., 0., 0., 0.),
            DQuat::from_xyzw(f64::NAN, 0., 0., 1.),
            DQuat::from_xyzw(f64::MAX, 0., 0., 1.),
        ];
        for value in invalid_quaternions {
            assert!(body_direction([0.5, 0.5], value).is_none());
            assert!(panorama_uv(DVec3::Z, value).is_none());
            assert!(output_outline(View::default(), value, 1., DQuat::IDENTITY).is_empty());
            assert!(output_outline(View::default(), DQuat::IDENTITY, 1., value).is_empty());
        }
        for point in [
            [-0.01, 0.5],
            [1.01, 0.5],
            [0.5, f32::NAN],
            [f32::INFINITY, 0.5],
        ] {
            assert!(body_direction(point, DQuat::IDENTITY).is_none());
        }
        for body in [DVec3::ZERO, DVec3::splat(f64::NAN), DVec3::splat(f64::MAX)] {
            assert!(panorama_uv(body, DQuat::IDENTITY).is_none());
        }
        for aspect in [0., -1., f64::NAN, f64::INFINITY, 1e-320] {
            assert!(
                output_outline(View::default(), DQuat::IDENTITY, aspect, DQuat::IDENTITY)
                    .is_empty()
            );
        }
        for view in [
            View {
                fov: 0.,
                ..View::default()
            },
            View {
                fov: 180.,
                ..View::default()
            },
            View {
                yaw: f64::NAN,
                ..View::default()
            },
            View {
                pitch: 91.,
                ..View::default()
            },
        ] {
            assert!(output_outline(view, DQuat::IDENTITY, 1., DQuat::IDENTITY).is_empty());
        }
    }
}
