use super::object_projection::{Projection, owns_candidate};
use super::*;
use glam::{DQuat, DVec3};
use gyro_reframe::{
    detection::{Detector, ReIdentifier},
    object_tracking::{NEARBY_SEARCH_RADIUS_DEG, ObjectTracker},
    render,
};
mod upright;

const SEARCH_INTERVAL_SECONDS: f64 = 0.25;

struct ActiveObject {
    id: u64,
    association: ObjectTracker,
    local: Option<tracking::LiveTracker>,
    last_update: ObjectUpdate,
    last_target: SphericalTarget,
    world_direction: DVec3,
    model_world_direction: DVec3,
    last_time: f64,
    last_detection: f64,
    association_sensor: DQuat,
    class_id: u32,
}

#[derive(Default)]
pub(super) struct ObjectWorker {
    detector: Option<Detector>,
    reid: Option<ReIdentifier>,
    active: Option<ActiveObject>,
    selected: Option<(u64, Result<Candidate, String>)>,
    trace_index: u64,
}

pub(super) struct ObjectFrame {
    pub view: View,
    pub tracking: tracking::LiveTrackingUpdate,
    pub object: ObjectUpdate,
    pub target: SphericalTarget,
}

fn target_in_view(target: SphericalTarget, compensation: DQuat, view: View) -> View {
    let direction = compensation.inverse() * target.direction();
    View {
        yaw: direction.x.atan2(direction.z).to_degrees(),
        pitch: direction.y.clamp(-1., 1.).asin().to_degrees(),
        ..view
    }
}

fn direction_target(direction: DVec3, size: SphericalTarget) -> SphericalTarget {
    let direction = direction.normalize();
    SphericalTarget {
        yaw: direction.x.atan2(direction.z).to_degrees(),
        pitch: direction.y.clamp(-1., 1.).asin().to_degrees(),
        ..size
    }
}

fn angular_distance(a: SphericalTarget, b: SphericalTarget) -> f64 {
    a.direction()
        .dot(b.direction())
        .clamp(-1., 1.)
        .acos()
        .to_degrees()
}

fn inference_window(target: SphericalTarget, compensation: DQuat, searching: bool) -> (View, u32) {
    (
        target_in_view(
            target,
            compensation,
            View {
                roll: 0.,
                fov: if searching { 110. } else { 90. },
                ..View::default()
            },
        ),
        if searching { 640 } else { 480 },
    )
}

fn within_inference_range(
    expected: SphericalTarget,
    target: SphericalTarget,
    searching: bool,
) -> bool {
    angular_distance(expected, target)
        <= if searching {
            NEARBY_SEARCH_RADIUS_DEG
        } else {
            65.
        }
}

fn source_pick_view(direction: DVec3, compensation: DQuat) -> anyhow::Result<View> {
    let length = direction.length_squared();
    anyhow::ensure!(
        direction.is_finite() && length.is_finite() && length > 1e-18,
        "전체360도 선택 방향은 유한한 0이 아닌 원본 BODY 광선이어야 합니다."
    );
    let local = compensation.inverse() * (direction / length.sqrt());
    Ok(View {
        yaw: local.x.atan2(local.z).to_degrees(),
        pitch: local.y.clamp(-1., 1.).asin().to_degrees(),
        roll: 0.,
        fov: 90.,
    })
}

pub(super) fn local_selection(candidate: &Candidate) -> anyhow::Result<tracking::LiveSelection> {
    let mut selection = candidate.live_selection()?;
    selection.half_width_deg = (selection.half_width_deg * 0.4).clamp(0.5, 12.);
    selection.half_height_deg = (selection.half_height_deg * 0.4).clamp(0.5, 12.);
    Ok(selection)
}

impl ObjectWorker {
    pub fn reset(&mut self) {
        self.active = None;
    }

    fn load_detector(&mut self) -> anyhow::Result<&mut Detector> {
        if self.detector.is_none() {
            self.detector = Some(Detector::discover()?);
        }
        Ok(self.detector.as_mut().unwrap())
    }

    fn load_reid(&mut self) -> anyhow::Result<&mut ReIdentifier> {
        if self.reid.is_none() {
            self.reid = Some(ReIdentifier::discover()?);
        }
        Ok(self.reid.as_mut().unwrap())
    }

    pub fn select(
        &mut self,
        request: &objects::ObjectClickRequest,
        project: &Project,
        orientation: DQuat,
        renderer: &mut Renderer,
    ) -> Result<Candidate, String> {
        if let Some((id, result)) = &self.selected
            && *id == request.id
        {
            return result.clone();
        }
        let result = self
            .select_inner(request, project, orientation, renderer)
            .map_err(|error| format!("{error:#}"));
        self.selected = Some((request.id, result.clone()));
        result
    }

    fn select_inner(
        &mut self,
        request: &objects::ObjectClickRequest,
        project: &Project,
        orientation: DQuat,
        renderer: &mut Renderer,
    ) -> anyhow::Result<Candidate> {
        let origin = &request.origin;
        let inference_compensation =
            render::stabilization_rotation_for_mode(Stabilization::Horizon, orientation);
        // A source overview click is a BODY direction, not a point in the output
        // crop. Render its exact selected source frame around that direction;
        // neither the output picture nor its user's View is changed here.
        let redirected = if let Some(direction) = request.source_direction {
            let view = source_pick_view(direction, inference_compensation)?;
            let mut selection_project = project.clone();
            selection_project.stabilization = Stabilization::Horizon;
            selection_project.stabilization_keyframes.clear();
            selection_project.keyframes = vec![Keyframe::new(0., view)];
            Some((
                renderer.render(
                    &origin.source,
                    &selection_project,
                    origin.time,
                    640,
                    480,
                    orientation,
                ),
                view,
            ))
        } else {
            None
        };
        let (selection_picture, selection_view, selection_compensation, selection_point) =
            if let Some((picture, view)) = redirected.as_ref() {
                (picture, *view, inference_compensation, [0.5, 0.5])
            } else {
                (
                    origin.picture.as_ref(),
                    origin.view,
                    origin.compensation,
                    request.point,
                )
            };
        if let Some(directory) = std::env::var_os("GYROREFRAME_OBJECT_TRACE_DIR") {
            let directory = PathBuf::from(directory);
            let _ = std::fs::create_dir_all(&directory);
            let path = directory.join("anchor.png");
            if !path.exists() {
                let _ = image::save_buffer(
                    &path,
                    &selection_picture.data,
                    selection_picture.width,
                    selection_picture.height,
                    image::ColorType::Rgb8,
                );
            }
            eprintln!(
                "Object selection source direction {:?}, view {:?}, point {:?}, source time {:.17}",
                request.source_direction, selection_view, selection_point, origin.time
            );
        }
        let detections = self.load_detector()?.infer(selection_picture)?;
        let mut candidates = Vec::new();
        for detection in detections
            .into_iter()
            .filter(|d| {
                selection_point[0] >= d.bbox[0]
                    && selection_point[0] <= d.bbox[2]
                    && selection_point[1] >= d.bbox[1]
                    && selection_point[1] <= d.bbox[3]
            })
            .take(12)
        {
            let Ok(mut candidate) = Candidate::from_detection(
                selection_picture,
                &detection,
                selection_view,
                selection_picture.width as f64 / selection_picture.height as f64,
                selection_compensation,
            ) else {
                continue;
            };
            if detection.class_id == 0 {
                candidate = candidate
                    .with_embedding(self.load_reid()?.embed(selection_picture, detection.bbox)?)?;
            }
            candidates.push(candidate);
        }
        anyhow::ensure!(
            !candidates.is_empty(),
            "클릭한 위치에서 검출된 오브젝트가 없습니다. 확대해서 다시 클릭하거나 영역 지정을 사용하세요."
        );
        let selected = ObjectTracker::select(
            &candidates,
            selection_point,
            origin.time,
            RecoveryConfig::default(),
        )?;
        let update = selected.last_update();
        let candidate = candidates[update
            .matched_index
            .ok_or_else(|| anyhow::anyhow!("선택한 오브젝트가 없습니다"))?]
        .clone();
        // ReID needs a consistent perspective: the displayed 16:9 box can cut
        // off a body at the edge while the tracking 4:3 crop sees the whole body.
        // Establish its immutable reference in the tracking projection, using
        // the SAME source frame and the already selected object's center ray.
        let crop = target_in_view(
            candidate.target,
            inference_compensation,
            View {
                roll: 0.,
                fov: 90.,
                ..origin.view
            },
        );
        let mut crop_project = project.clone();
        crop_project.stabilization = Stabilization::Horizon;
        crop_project.stabilization_keyframes.clear();
        crop_project.keyframes = vec![Keyframe {
            smooth_follow: false,
            time: 0.,
            view: crop,
        }];
        let picture = renderer.render(
            &origin.source,
            &crop_project,
            origin.time,
            640,
            480,
            orientation,
        );
        let canonical: Vec<_> = self
            .infer_candidates(
                &picture,
                crop,
                inference_compensation,
                candidate.detection.class_id,
                candidate.target,
                None,
            )?
            .into_iter()
            .filter(|candidate| {
                let [left, top, right, bottom] = candidate.detection.bbox;
                left <= 0.5 && right >= 0.5 && top <= 0.5 && bottom >= 0.5
            })
            .collect();
        anyhow::ensure!(
            canonical.len() == 1,
            "선택 위치에서 여러 대상이 겹치거나 중심을 확인할 수 없습니다. 다른 위치에서 다시 클릭하세요."
        );
        let center = [0.5, 0.5];
        let selected =
            ObjectTracker::select(&canonical, center, origin.time, RecoveryConfig::default())?;
        let canonical = canonical[selected.last_update().matched_index.unwrap()].clone();
        anyhow::ensure!(
            angular_distance(candidate.target, canonical.target) <= 25.,
            "선택한 오브젝트의 중심을 확인할 수 없습니다. 다른 위치에서 다시 클릭하세요."
        );
        anyhow::ensure!(
            candidate.detection.class_id != 0
                || candidate
                    .person_similarity(&canonical)
                    .is_some_and(|score| score >= 0.5),
            "같은 프레임의 인물 외형을 확인할 수 없습니다. 다른 위치에서 다시 클릭하세요."
        );
        if let Some(directory) = std::env::var_os("GYROREFRAME_OBJECT_TRACE_DIR") {
            let path = PathBuf::from(directory).join("canonical-anchor.png");
            if !path.exists() {
                let _ = image::save_buffer(
                    &path,
                    &picture.data,
                    picture.width,
                    picture.height,
                    image::ColorType::Rgb8,
                );
            }
            eprintln!(
                "Object canonical anchor {:?}, {:?}, original cosine {:?}",
                crop,
                canonical.detection,
                canonical.person_similarity(&candidate)
            );
        }
        Ok(canonical)
    }

    fn infer_candidates(
        &mut self,
        image: &RgbFrame,
        view: View,
        compensation: DQuat,
        class_id: u32,
        expected: SphericalTarget,
        recovery_anchor: Option<&Candidate>,
    ) -> anyhow::Result<Vec<Candidate>> {
        let searching = recovery_anchor.is_some();
        let detections = if searching {
            self.load_detector()?.infer_recovery(image)?
        } else {
            self.load_detector()?.infer(image)?
        };
        let mut choices = Vec::new();
        for detection in detections.into_iter().filter(|d| d.class_id == class_id) {
            let Ok(candidate) = Candidate::from_detection(
                image,
                &detection,
                view,
                image.width as f64 / image.height as f64,
                compensation,
            ) else {
                continue;
            };
            let distance = angular_distance(expected, candidate.target);
            // Reject distant identities before computing ReID embeddings.
            if within_inference_range(expected, candidate.target, searching) {
                choices.push((distance, candidate));
            }
        }
        let weak = |c: &Candidate| {
            c.detection.confidence < RecoveryConfig::default().minimum_detection_confidence
        };
        choices.sort_by(|a, b| {
            weak(&a.1)
                .cmp(&weak(&b.1))
                .then_with(|| a.0.total_cmp(&b.0))
        });
        // Evaluate several plausible people so a close impostor cannot hide a
        // second ambiguous identity. Bound work on crowded model detections.
        let mut candidates = Vec::new();
        let mut corrected_budget = 2;
        for (distance, mut candidate) in choices.into_iter().take(6) {
            if class_id == 0 {
                let bbox = candidate.detection.bbox;
                candidate = candidate.with_embedding(self.load_reid()?.embed(image, bbox)?)?;
                // A wide view may tilt a returning person at the edge. A second
                // descriptor uses only pixels inside that same detection window.
                if let Some(anchor) = recovery_anchor
                    && corrected_budget > 0
                    && distance >= 10.
                    && let Some(raw) = candidate.person_similarity(anchor)
                    && (0.40..0.80).contains(&raw)
                    && let Some(patch) =
                        upright::rectify(image, view, compensation, anchor, &candidate)
                {
                    corrected_budget -= 1;
                    let aligned = candidate
                        .clone()
                        .with_embedding(self.load_reid()?.embed(&patch, [0., 0., 1., 1.])?)?;
                    if let Some(cosine) = aligned.person_similarity(anchor) {
                        if std::env::var_os("GYROREFRAME_OBJECT_TRACE_DIR").is_some() {
                            eprintln!(
                                "Upright ReID raw={raw:.5} aligned={cosine:.5} angle={distance:.2}"
                            );
                        }
                        if cosine > raw {
                            candidate = aligned;
                        }
                    }
                }
            }
            candidates.push(candidate);
        }
        Ok(candidates)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn track<'a>(
        &mut self,
        request: &LiveTrackingRequest,
        source: &RgbFrame,
        panorama: impl Fn() -> &'a RgbFrame,
        project: &Project,
        time: f64,
        view: View,
        compensation: DQuat,
        orientation: DQuat,
        anchor_orientation: DQuat,
        renderer: &mut Renderer,
    ) -> anyhow::Result<ObjectFrame> {
        let anchor = request
            .object
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Missing selected object"))?;
        if self
            .active
            .as_ref()
            .is_none_or(|active| active.id != request.id)
        {
            let reference = render::equirectangular(
                &request.anchor,
                project,
                tracking::LIVE_PANORAMA_WIDTH,
                tracking::LIVE_PANORAMA_HEIGHT,
            );
            let click = [
                (anchor.detection.bbox[0] + anchor.detection.bbox[2]) * 0.5,
                (anchor.detection.bbox[1] + anchor.detection.bbox[3]) * 0.5,
            ];
            let association = ObjectTracker::select(
                std::slice::from_ref(anchor),
                click,
                request.anchor_time,
                request.recovery,
            )?;
            let update = association.last_update().clone();
            self.active = Some(ActiveObject {
                id: request.id,
                association,
                local: tracking::LiveTracker::new(
                    &reference,
                    request.anchor_time,
                    local_selection(anchor)?,
                )
                .ok(),
                last_update: update,
                last_target: anchor.target,
                world_direction: render::sensor_rotation(anchor_orientation)
                    * anchor.target.direction(),
                model_world_direction: render::sensor_rotation(anchor_orientation)
                    * anchor.target.direction(),
                last_time: request.anchor_time,
                last_detection: request.anchor_time,
                association_sensor: render::sensor_rotation(anchor_orientation),
                class_id: anchor.detection.class_id,
            });
        }
        let mut active = self.active.take().unwrap();
        let result = (|| -> anyhow::Result<ObjectFrame> {
            let sensor = render::sensor_rotation(orientation);
            let model_predicted = direction_target(
                sensor.inverse() * active.model_world_direction,
                active.last_target,
            );
            let mut predicted = direction_target(
                sensor.inverse() * active.world_direction,
                active.last_target,
            );
            if angular_distance(predicted, model_predicted) > 20. {
                predicted = model_predicted;
            }
            let current = target_in_view(predicted, compensation, view);
            let duplicate = (time - active.last_time).abs() <= 1e-9;
            let waiting = matches!(
                active.last_update.state,
                ObjectState::Pending | ObjectState::Searching | ObjectState::Expired
            );
            // While missing, a texture match cannot confirm identity. Rebuild
            // the local template only after the second independent model vote.
            let mut local = if waiting {
                None
            } else {
                active.local.as_mut().and_then(|tracker| {
                    tracker.update(panorama(), time, current, compensation).ok()
                })
            };
            let expired = active.association.recovery_expired(time);
            let model_due = !duplicate
                && !expired
                && (time - active.last_detection
                    >= if waiting {
                        SEARCH_INTERVAL_SECONDS
                    } else {
                        0.35
                    }
                    || (!waiting && local.as_ref().is_none_or(|update| update.view.is_none())));
            if model_due {
                // Keep inference upright and independent of the editor's
                // temporary roll/zoom/stabilization choices. Output still uses
                // the user's chosen compensation through raw spherical rays.
                let inference_compensation =
                    render::stabilization_rotation_for_mode(Stabilization::Horizon, orientation);
                // Search only around the last confirmed model direction. Gyro
                // motion transports this window; tentative matches cannot move
                // it around the sphere, nor can the wait duration enlarge it.
                let expected = if waiting { model_predicted } else { predicted };
                let (crop, height) = inference_window(expected, inference_compensation, waiting);
                let projections = [Projection::new(
                    crop,
                    inference_compensation,
                    640. / height as f64,
                )];
                let candidates = {
                    let mut crop_project = project.clone();
                    crop_project.stabilization = Stabilization::Horizon;
                    crop_project.stabilization_keyframes.clear();
                    crop_project.keyframes = vec![Keyframe {
                        smooth_follow: false,
                        time: 0.,
                        view: crop,
                    }];
                    let picture =
                        renderer.render(source, &crop_project, time, 640, height, orientation);
                    let found: Vec<_> = self
                        .infer_candidates(
                            &picture,
                            crop,
                            inference_compensation,
                            active.class_id,
                            expected,
                            waiting.then_some(anchor),
                        )?
                        .into_iter()
                        .filter(|candidate| owns_candidate(&projections, 0, candidate.target))
                        .collect();
                    if let Some(directory) = std::env::var_os("GYROREFRAME_OBJECT_TRACE_DIR") {
                        let directory = PathBuf::from(directory);
                        let _ = std::fs::create_dir_all(&directory);
                        self.trace_index += 1;
                        let path = directory.join(format!("{:04}-{time:.3}.png", self.trace_index));
                        if !path.exists() {
                            let _ = image::save_buffer(
                                &path,
                                &picture.data,
                                picture.width,
                                picture.height,
                                image::ColorType::Rgb8,
                            );
                        }
                        eprintln!(
                            "Object frame{time:.6} crop{crop:?} predicted{predicted:?} candidates{:?}",
                            found
                                .iter()
                                .map(|candidate| (
                                    candidate.detection.confidence,
                                    candidate.target,
                                    angular_distance(predicted, candidate.target),
                                    candidate.person_similarity(anchor)
                                ))
                                .collect::<Vec<_>>()
                        );
                    }
                    found
                };
                active
                    .association
                    .compensate_camera_rotation(sensor.inverse() * active.association_sensor)?;
                active.association_sensor = sensor;
                let update = active
                    .association
                    .observe(time, &candidates, Some(expected))?;
                active.last_detection = time;
                if let Some(index) = update.matched_index {
                    let candidate = &candidates[index];
                    active.last_target = candidate.target;
                    active.world_direction = sensor * candidate.target.direction();
                    active.model_world_direction = active.world_direction;
                    let corrected = target_in_view(candidate.target, compensation, view);
                    active.local = local_selection(candidate).ok().and_then(|selection| {
                        tracking::LiveTracker::new(panorama(), time, selection).ok()
                    });
                    local = Some(tracking::LiveTrackingUpdate {
                        time,
                        view: Some(corrected),
                        confidence: update.similarity,
                        lost_at: None,
                    });
                }
                active.last_update = update;
            } else if !duplicate && expired {
                active.last_update = active.association.missing(time)?;
            }
            active.last_time = time;
            let pending = matches!(
                active.last_update.state,
                ObjectState::Pending | ObjectState::Searching | ObjectState::Expired
            );
            let result_view = if pending {
                current
            } else {
                local
                    .as_ref()
                    .and_then(|update| update.view)
                    .unwrap_or(current)
            };
            if !pending
                && let Some(update) = &local
                && let Some(confirmed) = update.view
            {
                let raw = compensation * render::view_rotation(confirmed) * DVec3::Z;
                let target = direction_target(raw, active.last_target);
                active.last_target = target;
                active.world_direction = sensor * raw;
            }
            let mut object = active.last_update.clone();
            if !model_due {
                object.fresh = false;
            }
            let tracking = tracking::LiveTrackingUpdate {
                time,
                view: (!pending).then_some(result_view),
                confidence: if pending {
                    object.similarity
                } else {
                    local
                        .as_ref()
                        .map_or(object.similarity, |update| update.confidence)
                },
                lost_at: (object.state == ObjectState::Expired)
                    .then_some(object.lost_at.unwrap_or(time)),
            };
            Ok(ObjectFrame {
                view: result_view,
                tracking,
                object,
                target: direction_target(
                    sensor.inverse() * active.world_direction,
                    active.last_target,
                ),
            })
        })();
        self.active = Some(active);
        result
    }
}

#[cfg(test)]
mod source_pick_tests {
    use super::*;

    #[test]
    fn waiting_and_timeout_skip_texture_panorama_and_unnecessary_inference() -> anyhow::Result<()> {
        let source = Arc::new(RgbFrame {
            width: tracking::LIVE_PANORAMA_WIDTH,
            height: tracking::LIVE_PANORAMA_HEIGHT,
            data: (0..tracking::LIVE_PANORAMA_WIDTH * tracking::LIVE_PANORAMA_HEIGHT * 3)
                .map(|n| (n.wrapping_mul(0x9e3779b9) >> 24) as u8)
                .collect(),
        });
        let anchor = Candidate::from_detection(
            &source,
            &gyro_reframe::detection::Detection {
                bbox: [0.35, 0.3, 0.65, 0.7],
                confidence: 0.95,
                class_id: 2,
            },
            View::default(),
            2.,
            DQuat::IDENTITY,
        )?;
        let config = RecoveryConfig::default();
        let selection = local_selection(&anchor)?;
        let mut association =
            ObjectTracker::select(std::slice::from_ref(&anchor), [0.5, 0.5], 0., config)?;
        let missing = association.missing(0.1)?;
        let direction = anchor.target.direction();
        let active = ActiveObject {
            id: 1,
            association,
            local: Some(tracking::LiveTracker::new(&source, 0., selection)?),
            last_update: missing,
            last_target: anchor.target,
            world_direction: direction,
            model_world_direction: direction,
            last_time: 0.1,
            last_detection: 0.1,
            association_sensor: DQuat::IDENTITY,
            class_id: anchor.detection.class_id,
        };
        let request = LiveTrackingRequest {
            id: 1,
            selection,
            anchor: source.clone(),
            anchor_time: 0.,
            object: Some(anchor),
            recovery: config,
        };
        let mut worker = ObjectWorker {
            active: Some(active),
            ..Default::default()
        };
        let mut renderer = Renderer::new();
        for (time, state) in [(0.2, ObjectState::Pending), (5.4, ObjectState::Expired)] {
            let frame = worker.track(
                &request,
                &source,
                || panic!("unused tracking panorama requested"),
                &Project::default(),
                time,
                View::default(),
                DQuat::IDENTITY,
                DQuat::IDENTITY,
                DQuat::IDENTITY,
                &mut renderer,
            )?;
            assert_eq!(frame.object.state, state);
            assert!(frame.tracking.view.is_none() && !frame.object.fresh);
            assert!(worker.detector.is_none() && worker.reid.is_none());
        }
        Ok(())
    }

    #[test]
    fn nearby_recovery_covers_crop_exit_without_accepting_far_directions() {
        let target = |yaw, pitch| SphericalTarget {
            yaw,
            pitch,
            half_width_deg: 4.,
            half_height_deg: 8.,
        };
        // Beyond a35degree output's edge, still near the last actual target.
        assert!(within_inference_range(
            target(0., 0.),
            target(30., 0.),
            true
        ));
        assert!(within_inference_range(
            target(0., 0.),
            target(44.9, 0.),
            true
        ));
        for yaw in [45.1, 90., 120., 180.] {
            assert!(!within_inference_range(
                target(0., 0.),
                target(yaw, 0.),
                true
            ));
        }
        assert!(within_inference_range(
            target(179., 0.),
            target(-179., 0.),
            true
        ));
        assert!(within_inference_range(
            target(0., 89.),
            target(180., 89.),
            true
        ));
    }

    #[test]
    fn nearby_window_follows_camera_motion_and_keeps_a_fixed_angular_budget() {
        let original = DVec3::new(0.3, -0.4, 0.8).normalize();
        let sensor_before = render::sensor_rotation(DQuat::from_rotation_y(0.7));
        let sensor_after = render::sensor_rotation(DQuat::from_rotation_y(2.1));
        let body = sensor_after.inverse() * sensor_before * original;
        let target = direction_target(
            body,
            SphericalTarget {
                yaw: 0.,
                pitch: 0.,
                half_width_deg: 5.,
                half_height_deg: 8.,
            },
        );
        let compensation = DQuat::from_rotation_z(0.4) * DQuat::from_rotation_y(-0.8);
        let (crop, height) = inference_window(target, compensation, true);
        assert!((compensation * render::view_rotation(crop) * DVec3::Z).abs_diff_eq(body, 1e-12));
        assert_eq!((crop.fov, crop.roll, height), (110., 0., 640));
        assert_eq!(NEARBY_SEARCH_RADIUS_DEG, 45.);
        assert_eq!(SEARCH_INTERVAL_SECONDS, 0.25);
        let (normal, height) = inference_window(target, compensation, false);
        assert_eq!((normal.fov, normal.roll, height), (90., 0., 480));
    }

    #[test]
    fn source_pick_centers_body_rays_in_an_independent_upright_projection() {
        let rays = [
            DVec3::Z,
            DVec3::NEG_Z,
            DVec3::X,
            DVec3::NEG_X,
            DVec3::Y,
            DVec3::NEG_Y,
            DVec3::new(0.4, -0.7, -0.3).normalize(),
        ];
        for compensation in [
            DQuat::IDENTITY,
            DQuat::from_rotation_y(1.2) * DQuat::from_rotation_x(-0.8),
            DQuat::from_rotation_z(2.4),
        ] {
            for direction in rays {
                let view = source_pick_view(direction * 3., compensation).unwrap();
                let restored = compensation * render::view_rotation(view) * DVec3::Z;
                assert!(restored.abs_diff_eq(direction, 1e-12));
                assert_eq!(view.fov, 90.);
                assert_eq!(view.roll, 0.);
            }
        }
    }

    #[test]
    fn source_pick_rejects_invalid_body_rays_before_model_loading() {
        for direction in [
            DVec3::ZERO,
            DVec3::new(f64::NAN, 0., 1.),
            DVec3::new(1., f64::INFINITY, 0.),
            DVec3::splat(f64::MAX),
        ] {
            assert!(source_pick_view(direction, DQuat::IDENTITY).is_err());
        }
    }
}
