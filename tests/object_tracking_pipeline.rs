//! Invented detections/RGB and embeddings verify association policy. These vectors
//! do NOT measure the accuracy of the actual detector or person-ReID model.
use anyhow::Result;
use glam::DQuat;
use gyro_reframe::{
    detection::{Detection, PERSON_EMBEDDING_DIM},
    model::View,
    object_tracking::{Candidate, ObjectState, ObjectTracker, RecoveryConfig},
    render::RgbFrame,
};

const BBOX: [f32; 4] = [0.2, 0.1, 0.8, 0.9];

fn picture(seed: u32, tint: [f32; 3], flat: bool) -> RgbFrame {
    let (width, height) = (240u32, 160u32);
    let mut data = vec![0; (width * height * 3) as usize];
    for y in 0..height {
        for x in 0..width {
            let cell_x = x / 3;
            let cell_y = y / 3;
            let mut hash = cell_x.wrapping_mul(0x9e3779b9)
                ^ cell_y.wrapping_mul(0x85ebca6b)
                ^ seed.wrapping_mul(0xc2b2ae35);
            hash ^= hash >> 16;
            hash = hash.wrapping_mul(0x7feb352d);
            hash ^= hash >> 15;
            let value = if flat {
                130.
            } else {
                50. + (hash % 180) as f32
            };
            for c in 0..3 {
                data[((y * width + x) * 3 + c as u32) as usize] =
                    (value * tint[c]).clamp(0., 255.) as u8;
            }
        }
    }
    RgbFrame {
        width,
        height,
        data,
    }
}

fn candidate(class: u32, yaw: f64, seed: u32, tint: [f32; 3]) -> Candidate {
    Candidate::from_detection(
        &picture(seed, tint, false),
        &Detection {
            bbox: BBOX,
            class_id: class,
            confidence: 0.95,
        },
        View {
            yaw,
            fov: 90.,
            ..View::default()
        },
        1.5,
        DQuat::IDENTITY,
    )
    .unwrap()
}
fn object(yaw: f64) -> Candidate {
    candidate(2, yaw, 1, [1., 0.65, 0.25])
}
fn embedding(a: f32, b: f32) -> Vec<f32> {
    let mut v = vec![0.; PERSON_EMBEDDING_DIM];
    v[0] = a;
    v[1] = b;
    v
}
fn person(yaw: f64, a: f32, b: f32) -> Candidate {
    candidate(0, yaw, 1, [1., 0.65, 0.25])
        .with_embedding(embedding(a, b))
        .unwrap()
}
fn select(c: Candidate) -> ObjectTracker {
    ObjectTracker::select(&[c], [0.5, 0.5], 0., RecoveryConfig::default()).unwrap()
}

fn confidence(mut candidate: Candidate, value: f32) -> Candidate {
    candidate.detection.confidence = value;
    candidate
}

#[test]
fn only_trusted_recent_poses_can_help_a_borderline_return() -> Result<()> {
    let turned = person(1., 0.85, 0.52678);
    let returning = person(8., 0.65, 0.75993);
    for confidence_level in [0.5, 0.95] {
        let mut tracker = select(person(0., 1., 0.));
        let observed =
            tracker.observe(0.1, &[confidence(turned.clone(), confidence_level)], None)?;
        assert_eq!(observed.state, ObjectState::Following);
        tracker.missing(0.2)?;
        let first = tracker.observe(0.6, std::slice::from_ref(&returning), None)?;
        assert!(first.target.is_none());
        let second = tracker.observe(0.85, std::slice::from_ref(&returning), None)?;
        if confidence_level < 0.65 {
            assert!(first.tentative_target.is_none() && second.target.is_none());
        } else {
            assert_eq!(second.state, ObjectState::Recovered);
            let evidence = second.evidence.unwrap();
            assert!(evidence.memory_used && evidence.memory_similarity.unwrap() > 0.95);
            assert!((evidence.anchor_similarity - 0.65).abs() < 1e-4);
            assert_eq!(
                tracker
                    .observe(0.95, std::slice::from_ref(&returning), None)?
                    .state,
                ObjectState::Following
            );
            tracker.missing(1.)?;
            // Close to the recent pose, too different from the original click.
            assert!(
                tracker
                    .observe(1.4, &[person(9., 0.55, 0.83516)], None)?
                    .tentative_target
                    .is_none()
            );
        }
    }
    // Neither of the two observations that recover the first pose may train memory.
    let mut tracker = select(person(0., 1., 0.));
    tracker.missing(0.1)?;
    tracker.observe(0.4, std::slice::from_ref(&turned), None)?;
    assert_eq!(
        tracker.observe(0.65, &[turned], None)?.state,
        ObjectState::Recovered
    );
    tracker.missing(0.8)?;
    assert!(
        tracker
            .observe(1.2, &[returning], None)?
            .tentative_target
            .is_none()
    );
    Ok(())
}

#[test]
fn weak_detections_can_propose_but_never_confirm_or_start_a_track() -> Result<()> {
    for target in [person(0., 1., 0.), object(0.)] {
        let weak = confidence(target.clone(), 0.2);
        assert!(
            ObjectTracker::select(
                std::slice::from_ref(&weak),
                [0.5, 0.5],
                0.,
                RecoveryConfig::default()
            )
            .is_err()
        );
        let mut tracker = select(target.clone());
        assert!(
            tracker
                .observe(0.1, std::slice::from_ref(&weak), None)?
                .tentative_target
                .is_none()
        );
        assert!(
            tracker
                .observe(0.4, &[confidence(target.clone(), 0.119)], None)?
                .tentative_target
                .is_none()
        );
        for time in [0.65, 0.9] {
            let proposed = tracker.observe(time, std::slice::from_ref(&weak), None)?;
            assert!(proposed.evidence.unwrap().weak);
            assert!(proposed.tentative_target.is_some() && proposed.target.is_none());
            assert_eq!(proposed.last_confirmed_time, 0.);
        }
        assert_eq!(
            tracker.observe(1.15, &[target], None)?.state,
            ObjectState::Recovered
        );
    }
    Ok(())
}

#[test]
fn weak_boxes_cannot_override_reliable_matches_or_resolve_a_tie() -> Result<()> {
    let mut tracker = select(person(0., 1., 0.));
    tracker.missing(0.1)?;
    let strong = person(6., 0.8, 0.6);
    let weak = confidence(person(0., 1., 0.), 0.25);
    assert!(
        tracker
            .observe(0.5, &[confidence(strong.clone(), 0.25)], None)?
            .tentative_target
            .is_none()
    );
    assert!(
        tracker
            .observe(
                0.75,
                &[weak.clone(), strong.clone(), person(-6., 0.8, 0.6)],
                None
            )?
            .tentative_target
            .is_none()
    );
    let trial = tracker.observe(1., &[weak.clone(), strong.clone()], None)?;
    assert_eq!(trial.tentative_index, Some(1));
    let confirmed = tracker.observe(1.25, &[weak, strong], None)?;
    assert_eq!(confirmed.matched_index, Some(1));
    Ok(())
}

#[test]
fn detector_click_prefers_a_specific_near_equal_confidence_box_and_requires_actual_hit()
-> Result<()> {
    let mut outer = object(0.);
    outer.detection.bbox = [0.05, 0.05, 0.95, 0.95];
    outer.detection.confidence = 0.95;
    let mut inner = object(0.);
    inner.detection.bbox = [0.3, 0.3, 0.7, 0.7];
    inner.detection.class_id = 3;
    inner.detection.confidence = 0.90;
    let mut tracker = ObjectTracker::select(
        &[outer.clone(), inner.clone()],
        [0.5, 0.5],
        0.,
        RecoveryConfig::default(),
    )?;
    let update = tracker.observe(0.1, &[outer, inner], None)?;
    assert_eq!(update.matched_index, Some(1));
    assert!(
        ObjectTracker::select(&[object(0.)], [0.01, 0.01], 0., RecoveryConfig::default()).is_err()
    );
    Ok(())
}

#[test]
fn spherical_motion_crosses_longitude_seam_without_a_360_degree_jump() -> Result<()> {
    let mut tracker = select(object(179.));
    let observed = tracker.observe(1. / 24., &[object(-179.)], None)?;
    assert_eq!(observed.state, ObjectState::Following);
    assert!(observed.target.unwrap().yaw < -178.);
    let duplicate = tracker.observe(1. / 24., &[object(90.)], None)?;
    assert!(!duplicate.fresh);
    assert_eq!(duplicate.target, observed.target);
    assert!(tracker.missing(0.).is_err());
    Ok(())
}

#[test]
fn camera_rotation_transports_recovery_votes_without_manufacturing_evidence() -> Result<()> {
    let mut transported = select(person(0., 1., 0.));
    let mut untransported = select(person(0., 1., 0.));
    for tracker in [&mut transported, &mut untransported] {
        tracker.missing(0.1)?;
        let first = tracker.observe(0.6, &[person(0., 1., 0.)], None)?;
        assert!(first.tentative_target.is_some() && first.target.is_none());
    }
    // The camera turns right by90deg; an unchanged world target is now left.
    // delta maps the previous body's rays into the new body's coordinates.
    let prior_tentative = transported.last_update().tentative_target.unwrap();
    let prior_confirmed = transported.last_update().last_confirmed_target;
    let delta = DQuat::from_rotation_y(-90f64.to_radians());
    transported.compensate_camera_rotation(delta)?;
    let cached = transported.last_update();
    assert_eq!(cached.time, 0.6);
    assert_eq!(cached.last_confirmed_time, 0.);
    assert_eq!(cached.state, ObjectState::Searching);
    assert!(
        (cached.tentative_target.unwrap().direction() - delta * prior_tentative.direction())
            .length()
            < 1e-12
    );
    assert!(
        (cached.last_confirmed_target.direction() - delta * prior_confirmed.direction()).length()
            < 1e-12
    );
    let duplicate = transported.observe(0.6, &[person(-90., 1., 0.)], None)?;
    assert!(!duplicate.fresh && duplicate.target.is_none());
    let recovered = transported.observe(0.72, &[person(-90., 1., 0.)], None)?;
    assert_eq!(recovered.state, ObjectState::Recovered);
    assert_eq!(recovered.last_confirmed_time, 0.72);
    let rejected = untransported.observe(0.72, &[person(-90., 1., 0.)], None)?;
    assert_eq!(rejected.state, ObjectState::Searching);
    assert!(rejected.target.is_none());

    let before = transported.last_update().target.unwrap();
    assert!(
        transported
            .compensate_camera_rotation(DQuat::from_xyzw(0., 0., 0., 0.))
            .is_err()
    );
    assert!(
        transported
            .compensate_camera_rotation(DQuat::from_xyzw(f64::NAN, 0., 0., 1.))
            .is_err()
    );
    assert_eq!(transported.last_update().target, Some(before));
    // A rotation is an isometry even across poles and the longitude seam.
    let rotation = DQuat::from_euler(glam::EulerRot::YXZ, 2.8, 1.4, -0.8);
    transported.compensate_camera_rotation(rotation)?;
    let moved = transported.last_update().target.unwrap();
    assert!((moved.direction() - rotation * before.direction()).length() < 1e-12);
    assert_eq!(moved.half_width_deg, before.half_width_deg);
    assert_eq!(moved.half_height_deg, before.half_height_deg);
    Ok(())
}

#[test]
fn person_similarity_is_a_read_only_normalized_cosine_diagnostic() {
    let anchor = person(0., 2., 0.);
    assert!((anchor.person_similarity(&person(0., 0.8, 0.6)).unwrap() - 0.8).abs() < 1e-6);
    assert_eq!(anchor.person_similarity(&person(0., -1., 0.)), Some(-1.));
    assert_eq!(anchor.person_similarity(&object(0.)), None);
    assert_eq!(object(0.).person_similarity(&anchor), None);
}

#[test]
fn measured_box_radius_is_rotation_invariant_at_poles_and_under_roll() -> Result<()> {
    let make = |rotation, class_id| {
        Candidate::from_detection(
            &picture(1, [1., 0.65, 0.25], false),
            &Detection {
                bbox: [0.43, 0.38, 0.57, 0.62],
                class_id,
                confidence: 0.95,
            },
            View {
                fov: 90.,
                ..View::default()
            },
            1.5,
            rotation,
        )
    };
    let anchor = make(DQuat::IDENTITY, 2)?;
    for delta in [
        DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2),
        DQuat::from_rotation_x(-std::f64::consts::FRAC_PI_2),
        DQuat::from_euler(glam::EulerRot::YXZ, 2.7, 1.55, 0.9),
        DQuat::from_euler(glam::EulerRot::YXZ, -3., -1.55, -1.8),
    ] {
        let moved = make(delta, 2)?;
        assert!((moved.angular_radius_deg - anchor.angular_radius_deg).abs() < 1e-10);
        assert!((moved.target.direction() - delta * anchor.target.direction()).length() < 1e-7);
        let mut tracker = select(anchor.clone());
        tracker.compensate_camera_rotation(delta)?;
        let update = tracker.observe(0.1, &[moved], None)?;
        assert_eq!(update.state, ObjectState::Following);
    }
    let pole = make(DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2), 2)?;
    let old_rectangle_size_ratio = (pole.target.half_width_deg * pole.target.half_height_deg
        / (anchor.target.half_width_deg * anchor.target.half_height_deg))
        .sqrt();
    assert!(
        old_rectangle_size_ratio > 2.8,
        "Fixture must expose the previous coordinate-distorted size gate"
    );

    let anchor = make(DQuat::IDENTITY, 0)?.with_embedding(embedding(1., 0.))?;
    let mut tracker = select(anchor.clone());
    tracker.missing(0.1)?;
    assert!(
        tracker
            .observe(0.5, &[anchor], None)?
            .tentative_target
            .is_some()
    );
    let delta = DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
    tracker.compensate_camera_rotation(delta)?;
    let moved = make(delta, 0)?.with_embedding(embedding(1., 0.))?;
    assert_eq!(
        tracker.observe(0.6, &[moved], None)?.state,
        ObjectState::Recovered
    );
    Ok(())
}

#[test]
fn genuine_angular_size_changes_remain_gated() -> Result<()> {
    let mut tracker = select(object(0.));
    let mut larger = object(0.);
    larger.angular_radius_deg *= 3.;
    assert_eq!(
        tracker.observe(0.1, &[larger], None)?.state,
        ObjectState::Pending
    );
    let mut smaller = object(0.);
    smaller.angular_radius_deg *= 0.3;
    assert!(
        tracker
            .observe(0.2, &[smaller], None)?
            .tentative_target
            .is_none()
    );
    Ok(())
}

#[test]
fn invalid_angular_size_is_rejected_without_advancing_source_time() -> Result<()> {
    let mut tracker = select(object(0.));
    for radius in [f64::NAN, f64::INFINITY, 0., -1., 180.0001] {
        let mut invalid = object(0.);
        invalid.angular_radius_deg = radius;
        assert!(
            tracker
                .observe(0.1, std::slice::from_ref(&invalid), None)
                .is_err()
        );
        assert!(
            ObjectTracker::select(&[invalid], [0.5, 0.5], 0., RecoveryConfig::default()).is_err()
        );
    }
    assert_eq!(tracker.last_update().time, 0.);
    Ok(())
}

#[test]
fn grace_search_and_two_distinct_60fps_observations_are_required_before_recovery() -> Result<()> {
    let mut tracker = select(object(0.));
    let pending = tracker.missing(0.1)?;
    assert_eq!(pending.state, ObjectState::Pending);
    assert!(pending.target.is_none() && pending.matched_index.is_none());
    assert_eq!(tracker.missing(0.41)?.state, ObjectState::Searching);
    let first = tracker.observe(0.8, &[object(4.)], None)?;
    assert_eq!(first.state, ObjectState::Searching);
    assert_eq!(first.tentative_index, Some(0));
    assert!(first.target.is_none() && first.tentative_target.is_some());
    let repeated = tracker.observe(0.8, &[object(4.)], None)?;
    assert!(!repeated.fresh && repeated.target.is_none());
    let recovered = tracker.observe(0.8 + 1. / 60., &[object(4.3)], None)?;
    assert_eq!(recovered.state, ObjectState::Recovered);
    assert_eq!(recovered.matched_index, Some(0));
    assert_eq!(recovered.last_confirmed_time, 0.8 + 1. / 60.);
    assert!(recovered.first_missing_time.is_none());
    assert_eq!(
        tracker.observe(0.9, &[object(4.5)], None)?.state,
        ObjectState::Following
    );
    Ok(())
}

#[test]
fn class_color_texture_motion_and_ambiguity_cannot_be_replaced_by_box_overlap() -> Result<()> {
    let mut tracker = select(object(0.));
    tracker.missing(0.1)?;
    let wrong_class = candidate(3, 0., 1, [1., 0.65, 0.25]);
    let wrong_color = candidate(2, 0., 1, [0.15, 0.4, 1.]);
    let wrong_texture = candidate(2, 0., 199, [1., 0.65, 0.25]);
    for (i, c) in [wrong_class, wrong_color, wrong_texture]
        .into_iter()
        .enumerate()
    {
        let out = tracker.observe(0.5 + i as f64 * 0.1, &[c], None)?;
        assert!(
            out.target.is_none() && out.tentative_target.is_none(),
            "False appearance accepted at{i}"
        );
    }
    let ambiguous = tracker.observe(0.9, &[object(5.), object(-5.)], None)?;
    assert!(ambiguous.target.is_none() && ambiguous.tentative_target.is_none());
    let mut nearby = select(object(0.));
    let far = nearby.observe(0.1, &[object(100.)], None)?;
    assert!(far.target.is_none() && far.tentative_target.is_none());
    // A caller's gyro prior can explain rotation, but cannot explain wrong appearance.
    let target = object(100.).target;
    assert!(
        nearby
            .observe(0.2, &[candidate(2, 100., 2, [0.1, 0.4, 1.])], Some(target))?
            .tentative_target
            .is_none()
    );
    assert!(
        nearby
            .observe(0.3, &[object(100.)], Some(target))?
            .tentative_target
            .is_some()
    );
    assert_eq!(
        nearby.observe(0.4, &[object(100.)], Some(target))?.state,
        ObjectState::Recovered
    );
    Ok(())
}

#[test]
fn person_selection_and_recovery_require_reid_not_a_person_class_or_same_outfit() -> Result<()> {
    let no_embedding = candidate(0, 0., 1, [1., 0.65, 0.25]);
    assert!(
        ObjectTracker::select(
            std::slice::from_ref(&no_embedding),
            [0.5, 0.5],
            0.,
            RecoveryConfig::default()
        )
        .is_err()
    );
    let mut tracker = select(person(0., 1., 0.));
    tracker.missing(0.1)?;
    assert!(
        tracker
            .observe(0.5, &[no_embedding], None)?
            .tentative_target
            .is_none()
    );
    assert!(
        tracker
            .observe(0.6, &[person(0., 0., 1.)], None)?
            .tentative_target
            .is_none()
    );
    let changed = candidate(0, 3., 88, [0.1, 0.2, 1.]).with_embedding(embedding(2., 0.))?;
    assert!(
        tracker
            .observe(0.7, std::slice::from_ref(&changed), None)?
            .tentative_target
            .is_some()
    );
    let recovered = tracker.observe(0.8, &[changed], None)?;
    assert_eq!(recovered.state, ObjectState::Recovered);
    assert!(
        (recovered.similarity - 1.).abs() < 1e-6,
        "Embedding should be normalized"
    );
    Ok(())
}

#[test]
fn immutable_person_anchor_does_not_drift_to_a_recovered_lookalike() -> Result<()> {
    let mut tracker = select(person(0., 1., 0.));
    tracker.missing(0.1)?;
    tracker.observe(0.5, &[person(2., 0.8, 0.6)], None)?;
    assert_eq!(
        tracker.observe(0.6, &[person(2., 0.8, 0.6)], None)?.state,
        ObjectState::Recovered
    );
    tracker.missing(0.7)?;
    // This vector has .8 cosine to the recovered .8/.6 vector, but only .28 to
    // the immutable original. Updating the anchor on recovery would switch ID.
    assert!(
        tracker
            .observe(1.1, &[person(3., 0.28, 0.96)], None)?
            .tentative_target
            .is_none()
    );
    assert!(
        tracker
            .observe(1.2, &[person(3., 0.28, 0.96)], None)?
            .target
            .is_none()
    );
    assert!(
        tracker
            .observe(1.3, &[person(3., 1., 0.)], None)?
            .tentative_target
            .is_some()
    );
    assert_eq!(
        tracker.observe(1.4, &[person(3., 1., 0.)], None)?.state,
        ObjectState::Recovered
    );
    Ok(())
}

#[test]
fn ambiguous_person_embeddings_and_intervening_failure_never_supply_two_recovery_votes()
-> Result<()> {
    let mut tracker = select(person(0., 1., 0.));
    tracker.missing(0.1)?;
    assert!(
        tracker
            .observe(0.5, &[person(3., 1., 0.), person(-3., 1., 0.)], None)?
            .tentative_target
            .is_none()
    );
    assert!(
        tracker
            .observe(0.6, &[person(3., 1., 0.)], None)?
            .tentative_target
            .is_some()
    );
    tracker.missing(0.7)?;
    assert!(
        tracker
            .observe(0.8, &[person(3., 1., 0.)], None)?
            .target
            .is_none()
    );
    assert_eq!(
        tracker.observe(0.9, &[person(3., 1., 0.)], None)?.state,
        ObjectState::Recovered
    );
    Ok(())
}

#[test]
fn nearby_recovery_rejects_distant_people_and_objects_even_after_a_long_wait() -> Result<()> {
    for (anchor, distant, nearby) in [
        (
            person(179., 1., 0.),
            person(-135., 1., 0.),
            person(-137., 1., 0.),
        ),
        (object(179.), object(-135.), object(-137.)),
    ] {
        let mut tracker = select(anchor);
        tracker.missing(0.1)?;
        for time in [2., 3., 4.] {
            let update = tracker.observe(time, std::slice::from_ref(&distant), None)?;
            assert!(update.target.is_none() && update.tentative_target.is_none());
        }
        let first = tracker.observe(4.25, std::slice::from_ref(&nearby), None)?;
        assert!(first.tentative_target.is_some() && first.target.is_none());
        assert_eq!(
            tracker.observe(4.5, &[nearby], None)?.state,
            ObjectState::Recovered
        );
    }
    Ok(())
}

#[test]
fn explicit_wide_person_recovery_requires_stronger_reid_and_consistent_two_frame_appearance()
-> Result<()> {
    let mut tracker = ObjectTracker::select(
        &[person(0., 1., 0.)],
        [0.5, 0.5],
        0.,
        RecoveryConfig {
            maximum_recovery_angle_deg: 180.,
            ..RecoveryConfig::default()
        },
    )?;
    tracker.missing(0.1)?;
    // This is acceptable ordinary ReID similarity, but too weak for a160°jump.
    assert!(
        tracker
            .observe(0.5, &[person(160., 0.8, 0.6)], None)?
            .tentative_target
            .is_none()
    );
    assert!(
        tracker
            .observe(0.6, &[person(160., 1., 0.)], None)?
            .tentative_target
            .is_some()
    );
    assert_eq!(
        tracker.observe(0.7, &[person(161., 1., 0.)], None)?.state,
        ObjectState::Recovered
    );
    let mut inconsistent = select(person(0., 1., 0.));
    inconsistent.missing(0.1)?;
    inconsistent.observe(0.5, &[person(2., 0.75, 0.6614378)], None)?;
    // Both candidates pass the anchor gate, but are mutually different (.125cos).
    let opposite = person(2., 0.75, -0.6614378);
    assert!(
        inconsistent
            .observe(0.6, std::slice::from_ref(&opposite), None)?
            .target
            .is_none()
    );
    assert_eq!(
        inconsistent.observe(0.7, &[opposite], None)?.state,
        ObjectState::Recovered
    );
    Ok(())
}

#[test]
fn expiration_is_source_timed_terminal_and_monotonic_even_after_expiration() -> Result<()> {
    let mut tracker = select(person(0., 1., 0.));
    tracker.missing(0.1)?;
    assert_eq!(tracker.missing(5.39)?.state, ObjectState::Searching);
    assert!(!tracker.recovery_expired(5.39));
    assert!(tracker.recovery_expired(5.4));
    assert_eq!(tracker.state(), ObjectState::Searching);
    let expired = tracker.observe(5.4, &[person(0., 1., 0.)], None)?;
    assert_eq!(expired.state, ObjectState::Expired);
    assert_eq!(expired.lost_at, Some(0.1));
    assert_eq!(expired.last_confirmed_time, 0.);
    let returned = tracker.observe(6., &[person(0., 1., 0.)], None)?;
    assert_eq!(returned.state, ObjectState::Expired);
    assert!(returned.target.is_none() && !returned.fresh);
    assert!(tracker.observe(5.9, &[person(0., 1., 0.)], None).is_err());
    Ok(())
}

#[test]
fn malformed_observations_embeddings_and_configuration_fail_explicitly() -> Result<()> {
    for values in [
        vec![0.; 768],
        vec![1.; 767],
        vec![f32::NAN; 768],
        vec![f32::INFINITY; 768],
    ] {
        assert!(
            candidate(0, 0., 1, [1., 0.7, 0.3])
                .with_embedding(values)
                .is_err()
        );
    }
    let frame = picture(1, [1., 0.7, 0.3], false);
    for bbox in [
        [0.5, 0., 0.4, 1.],
        [-0.1, 0., 0.8, 1.],
        [0., 0., f32::NAN, 1.],
        [0.5, 0.5, 0.501, 0.501],
    ] {
        assert!(
            Candidate::from_detection(
                &frame,
                &Detection {
                    bbox,
                    class_id: 2,
                    confidence: 0.9
                },
                View::default(),
                1.5,
                DQuat::IDENTITY
            )
            .is_err()
        );
    }
    let invalid = RgbFrame {
        width: u32::MAX,
        height: u32::MAX,
        data: vec![],
    };
    assert!(
        Candidate::from_detection(
            &invalid,
            &Detection {
                bbox: BBOX,
                class_id: 2,
                confidence: 0.9
            },
            View::default(),
            1.5,
            DQuat::IDENTITY
        )
        .is_err()
    );
    let config = RecoveryConfig {
        search_seconds: f64::NAN,
        ..RecoveryConfig::default()
    };
    assert!(ObjectTracker::select(&[object(0.)], [0.5, 0.5], 0., config).is_err());
    let mut tracker = select(object(0.));
    assert!(tracker.missing(f64::NAN).is_err());
    assert!(tracker.observe(1., &vec![object(0.); 257], None).is_err());
    assert!(
        tracker
            .observe(
                1.,
                &[object(0.)],
                Some(gyro_reframe::object_tracking::SphericalTarget {
                    yaw: 0.,
                    pitch: 91.,
                    half_width_deg: 1.,
                    half_height_deg: 1.
                })
            )
            .is_err()
    );
    Ok(())
}

#[test]
fn full_detection_geometry_is_preserved_while_classical_reseed_patch_is_bounded() -> Result<()> {
    let frame = picture(1, [1., 0.7, 0.3], false);
    let wide = Candidate::from_detection(
        &frame,
        &Detection {
            bbox: [0.01, 0.01, 0.99, 0.99],
            class_id: 2,
            confidence: 0.9,
        },
        View {
            yaw: 175.,
            fov: 120.,
            ..View::default()
        },
        1.,
        DQuat::from_rotation_y(0.1),
    )?;
    assert!(wide.target.half_width_deg > 45. && wide.target.half_height_deg > 40.);
    let seed = wide.live_selection()?;
    assert!(seed.half_width_deg <= 45. && seed.half_height_deg <= 40.);
    assert!((seed.yaw - wide.target.yaw).abs() < 1e-10);
    Ok(())
}
