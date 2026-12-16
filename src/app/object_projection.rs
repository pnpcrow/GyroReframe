//! Same-frame search-tile ownership in the actual perspective frusta.
use glam::{DQuat, DVec3};
use gyro_reframe::{model::View, object_tracking::SphericalTarget, render};

const EPSILON: f64 = 1e-12;

pub(super) struct Projection {
    inverse: DQuat,
    forward: DVec3,
    tangent: [f64; 2],
    valid: bool,
}

impl Projection {
    /// Use the exact View, compensation and width/height of the inference RGB.
    /// Invalid geometry participates in neither visibility nor ownership.
    pub(super) fn new(view: View, compensation: DQuat, aspect: f64) -> Self {
        let length = compensation.length_squared();
        let valid = [view.yaw, view.pitch, view.roll, view.fov, aspect]
            .iter()
            .all(|value| value.is_finite())
            && view.pitch.abs() <= 90.
            && view.fov > 0.
            && view.fov < 180.
            && aspect > 0.
            && compensation.is_finite()
            && length.is_finite()
            && length > EPSILON;
        if !valid {
            return Self {
                inverse: DQuat::IDENTITY,
                forward: DVec3::Z,
                tangent: [0.; 2],
                valid: false,
            };
        }
        let rotation = (compensation.normalize() * render::view_rotation(view)).normalize();
        let horizontal = (view.fov.to_radians() * 0.5).tan();
        let vertical = horizontal / aspect;
        Self {
            inverse: rotation.inverse(),
            forward: rotation * DVec3::Z,
            tangent: [horizontal, vertical],
            valid: horizontal.is_finite()
                && vertical.is_finite()
                && horizontal > 0.
                && vertical > 0.,
        }
    }

    fn score(&self, ray: DVec3) -> Option<f64> {
        if !self.valid {
            return None;
        }
        let local = self.inverse * ray;
        (local.z > EPSILON
            && local.x.abs() <= self.tangent[0] * local.z + EPSILON
            && local.y.abs() <= self.tangent[1] * local.z + EPSILON)
            .then(|| self.forward.dot(ray))
    }
}

/// A ray belongs to its closest visible tile axis. Coincident axes keep the
/// lowest original index; an invisible narrow tile cannot suppress a wide tile.
/// This partitions rays, not semantic identities or full detection silhouettes.
pub(super) fn owns_candidate(
    projections: &[Projection],
    index: usize,
    target: SphericalTarget,
) -> bool {
    if index >= projections.len()
        || !target.yaw.is_finite()
        || !target.pitch.is_finite()
        || target.pitch.abs() > 90.
    {
        return false;
    }
    let ray = target.direction();
    let mut owner = None;
    let mut best = f64::NEG_INFINITY;
    for (candidate, projection) in projections.iter().enumerate() {
        if let Some(score) = projection.score(ray)
            && score > best
        {
            best = score;
            owner = Some(candidate);
        }
    }
    owner == Some(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(yaw: f64, pitch: f64) -> SphericalTarget {
        SphericalTarget {
            yaw,
            pitch,
            half_width_deg: 5.,
            half_height_deg: 8.,
        }
    }

    fn projection(yaw: f64, pitch: f64, fov: f64, aspect: f64) -> Projection {
        Projection::new(
            View {
                yaw,
                pitch,
                fov,
                ..View::default()
            },
            DQuat::IDENTITY,
            aspect,
        )
    }

    #[test]
    fn wider_coaxial_tile_owns_rays_outside_narrow_vertical_field() {
        let projections = [
            projection(0., 0., 90., 4. / 3.),
            projection(0., 0., 110., 1.),
        ];
        //90deg horizontal at4:3 has only36.87deg vertical half-field.
        assert!(!owns_candidate(&projections, 0, target(0., 40.)));
        assert!(owns_candidate(&projections, 1, target(0., 40.)));
        assert!(owns_candidate(&projections, 1, target(0., -40.)));
        // Both tiles see the central ray: the original first index wins.
        assert!(owns_candidate(&projections, 0, target(0., 0.)));
        assert!(!owns_candidate(&projections, 1, target(0., 0.)));
        assert!(!owns_candidate(&projections, 0, target(180., 0.)));
        assert!(!owns_candidate(&projections, 1, target(180., 0.)));
    }

    #[test]
    fn frustum_pixel_edges_are_inclusive_without_accepting_outside_rays() {
        let projections = [projection(0., 0., 90., 4. / 3.)];
        let vertical = 0.75f64.atan().to_degrees();
        for (yaw, pitch) in [(45., 0.), (-45., 0.), (0., vertical), (0., -vertical)] {
            assert!(owns_candidate(&projections, 0, target(yaw, pitch)));
        }
        for (yaw, pitch) in [(45.000001, 0.), (-45.000001, 0.), (0., vertical + 0.000001)] {
            assert!(!owns_candidate(&projections, 0, target(yaw, pitch)));
        }
    }

    #[test]
    fn square_cube_and_arbitrary_focus_cover_seam_poles_and_full_sphere_once() {
        for (focus_pitch, roll, compensation) in [
            (0., 0., DQuat::IDENTITY),
            (-50.5, 0., DQuat::IDENTITY),
            (
                23.,
                37.,
                DQuat::from_euler(glam::EulerRot::YXZ, 2.4, -0.8, 0.3),
            ),
        ] {
            let mut projections = vec![Projection::new(
                View {
                    yaw: -7.,
                    pitch: focus_pitch,
                    roll,
                    fov: 90.,
                },
                compensation,
                4. / 3.,
            )];
            for (yaw, pitch) in [
                (-7., 0.),
                (-97., 0.),
                (83., 0.),
                (173., 0.),
                (-7., -90.),
                (-7., 90.),
            ] {
                projections.push(Projection::new(
                    View {
                        yaw,
                        pitch,
                        fov: 110.,
                        ..View::default()
                    },
                    compensation,
                    1.,
                ));
            }
            for pitch in (-90..=90).step_by(5) {
                for yaw in (-180..=180).step_by(5) {
                    let ray = target(f64::from(yaw), f64::from(pitch));
                    let owners: Vec<_> = (0..projections.len())
                        .filter(|index| owns_candidate(&projections, *index, ray))
                        .collect();
                    assert_eq!(
                        owners.len(),
                        1,
                        "No unique tile for{yaw},{pitch}; focus{focus_pitch}"
                    );
                    assert!(projections[owners[0]].score(ray.direction()).is_some());
                }
            }
        }
    }

    #[test]
    fn compensation_and_roll_use_the_actual_rendered_camera_frame() {
        let compensation = DQuat::from_euler(glam::EulerRot::YXZ, 1.7, 0.3, -0.5);
        let view = View {
            yaw: -83.,
            pitch: 34.,
            roll: 57.,
            fov: 90.,
        };
        let projections = [Projection::new(view, compensation, 4. / 3.)];
        let rotation = compensation * render::view_rotation(view);
        let raw_target = |local: DVec3| {
            let ray = rotation * local.normalize();
            target(ray.x.atan2(ray.z).to_degrees(), ray.y.asin().to_degrees())
        };
        assert!(owns_candidate(
            &projections,
            0,
            raw_target(DVec3::new(0.9, 0.7, 1.))
        ));
        assert!(!owns_candidate(
            &projections,
            0,
            raw_target(DVec3::new(0.9, 0.8, 1.))
        ));
        assert!(!owns_candidate(&projections, 0, raw_target(-DVec3::Z)));
    }

    #[test]
    fn malformed_geometry_and_invalid_indices_never_own_candidates() {
        let valid_view = View {
            fov: 90.,
            ..View::default()
        };
        for (view, rotation, aspect) in [
            (valid_view, DQuat::IDENTITY, 0.),
            (valid_view, DQuat::IDENTITY, f64::NAN),
            (
                View {
                    fov: 180.,
                    ..valid_view
                },
                DQuat::IDENTITY,
                1.,
            ),
            (
                View {
                    pitch: 91.,
                    ..valid_view
                },
                DQuat::IDENTITY,
                1.,
            ),
            (valid_view, DQuat::from_xyzw(0., 0., 0., 0.), 1.),
            (valid_view, DQuat::from_xyzw(f64::MAX, 0., 0., 1.), 1.),
        ] {
            assert!(!owns_candidate(
                &[Projection::new(view, rotation, aspect)],
                0,
                target(0., 0.)
            ));
        }
        let projections = [projection(0., 0., 90., 1.)];
        assert!(!owns_candidate(&[], 0, target(0., 0.)));
        assert!(!owns_candidate(&projections, 1, target(0., 0.)));
        assert!(!owns_candidate(&projections, 0, target(f64::NAN, 0.)));
        assert!(!owns_candidate(&projections, 0, target(0., 91.)));
    }
}
