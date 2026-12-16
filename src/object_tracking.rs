//! Single-target association with an immutable selection and trusted recent observations.
//!
//! All motion is in the renderer's raw-body right/up/forward sphere. A detector
//! class is never identity evidence. Color/texture association can reject ambiguity
//! but cannot establish a person's identity. Person selection/recovery requires
//! the fixed YouTuReID768D embedding supplied by the detector runtime.
use crate::{
    detection::{Detection, PERSON_EMBEDDING_DIM, RECOVERY_CONFIDENCE_FLOOR},
    model::View,
    render::{self, RgbFrame},
    tracking::LiveSelection,
};
use anyhow::{Context, Result, ensure};
use glam::{DQuat, DVec3};

mod appearance_memory;
use appearance_memory::{AppearanceMemory, Evidence};

const PATCH: usize = 32;
const MAX_CANDIDATES: usize = 256;
/// Spherical distance from the gyro-compensated last confirmed direction.
pub const NEARBY_SEARCH_RADIUS_DEG: f64 = 45.;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphericalTarget {
    pub yaw: f64,
    pub pitch: f64,
    pub half_width_deg: f64,
    pub half_height_deg: f64,
}

impl SphericalTarget {
    pub fn direction(self) -> DVec3 {
        let (sy, cy) = self.yaw.to_radians().sin_cos();
        let (sp, cp) = self.pitch.to_radians().sin_cos();
        DVec3::new(cp * sy, sp, cp * cy)
    }

    fn validate(self) -> Result<()> {
        ensure!(
            [
                self.yaw,
                self.pitch,
                self.half_width_deg,
                self.half_height_deg
            ]
            .iter()
            .all(|v| v.is_finite())
                && self.pitch.abs() <= 90.
                && (0.01..=180.).contains(&self.half_width_deg)
                && (0.01..=180.).contains(&self.half_height_deg),
            "Invalid raw spherical target"
        );
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Embedding {
    values: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Appearance {
    color: [f32; 96],
    spatial_color: [f32; 48],
    texture: Vec<f32>,
    gradient: [f32; 128],
    embedding: Option<Embedding>,
    textured: bool,
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub detection: Detection,
    pub target: SphericalTarget,
    /// Maximum3D center-to-box ray angle; invariant under camera rotation.
    /// The yaw/pitch rectangle remains available for overlays and local seeds.
    pub angular_radius_deg: f64,
    pub appearance: Appearance,
    pub reference_compensation: DQuat,
}

impl Candidate {
    /// Normalized brightness template of the original box (no feature vectors
    /// are saved with a project). Used only to align a nearby person crop.
    pub fn alignment_template(&self) -> (&[f32], usize) {
        (&self.appearance.texture, PATCH)
    }
    /// `bbox` is normalized XYXY in this exact RGB frame. View and compensation
    /// must describe that displayed/inference crop, including its source time.
    pub fn from_detection(
        frame: &RgbFrame,
        detection: &Detection,
        view: View,
        aspect: f64,
        compensation: DQuat,
    ) -> Result<Self> {
        validate_detection(detection)?;
        ensure!(
            [view.yaw, view.pitch, view.roll, view.fov, aspect]
                .iter()
                .all(|v| v.is_finite())
                && view.pitch.abs() <= 90.
                && (10. ..=170.).contains(&view.fov)
                && aspect > 0.,
            "Invalid detection projection"
        );
        ensure!(
            compensation.is_finite() && compensation.length_squared() > 1e-12,
            "Invalid detection compensation"
        );
        let rotation = compensation.normalize() * render::view_rotation(view);
        let tangent = (view.fov.to_radians() * 0.5).tan();
        let ray = |x: f64, y: f64| {
            rotation
                * DVec3::new(
                    (2. * x - 1.) * tangent,
                    (1. - 2. * y) * tangent / aspect,
                    1.,
                )
                .normalize()
        };
        let [left, top, right, bottom] = detection.bbox.map(f64::from);
        let center = ray((left + right) * 0.5, (top + bottom) * 0.5);
        let yaw = center.x.atan2(center.z).to_degrees();
        let pitch = center.y.clamp(-1., 1.).asin().to_degrees();
        let (mut width, mut height, mut radius) = (0f64, 0f64, 0f64);
        for x in [left, (left + right) * 0.5, right] {
            for y in [top, (top + bottom) * 0.5, bottom] {
                let corner = ray(x, y);
                radius = radius.max(center.dot(corner).clamp(-1., 1.).acos().to_degrees());
                width = width.max(wrapped_angle(corner.x.atan2(corner.z).to_degrees() - yaw).abs());
                height = height.max((corner.y.clamp(-1., 1.).asin().to_degrees() - pitch).abs());
            }
        }
        let target = SphericalTarget {
            yaw,
            pitch,
            half_width_deg: width.max(0.01),
            half_height_deg: height.max(0.01),
        };
        target.validate()?;
        ensure!(
            radius.is_finite() && radius > 0. && radius <= 180.,
            "Invalid object angular radius"
        );
        Ok(Self {
            detection: detection.clone(),
            target,
            angular_radius_deg: radius,
            appearance: Appearance::extract(frame, detection.bbox)?,
            reference_compensation: compensation.normalize(),
        })
    }

    /// Use the detector's complete box for appearance, but a bounded textured
    /// inner region for the classical panorama tracker. Pole reseeding is explicit.
    pub fn live_selection(&self) -> Result<LiveSelection> {
        self.target.validate()?;
        let pole_margin = 88. - self.target.pitch.abs();
        ensure!(
            pole_margin >= 0.5,
            "Detected target is too close to a panorama pole for local tracking"
        );
        Ok(LiveSelection {
            yaw: self.target.yaw,
            pitch: self.target.pitch,
            half_width_deg: self.target.half_width_deg.clamp(0.5, 45.),
            half_height_deg: self.target.half_height_deg.clamp(0.5, 40.).min(pole_margin),
            reference_compensation: self.reference_compensation,
        })
    }

    /// Only the packaged YouTuReID768D output belongs here. The runtime owns
    /// model selection; finite dimension checks do not authenticate a model.
    pub fn with_embedding(mut self, values: Vec<f32>) -> Result<Self> {
        ensure!(
            values.len() == PERSON_EMBEDDING_DIM && values.iter().all(|v| v.is_finite()),
            "Invalid person ReID embedding; expected finite768D YouTuReID output"
        );
        let norm = values
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt();
        ensure!(norm > 1e-9, "Zero ReID embedding");
        self.appearance.embedding = Some(Embedding {
            values: values
                .iter()
                .map(|v| (f64::from(*v) / norm) as f32)
                .collect(),
        });
        Ok(self)
    }

    /// Diagnostic cosine of the two normalized person embeddings. This is an
    /// appearance affinity, never a calibrated probability of identity.
    pub fn person_similarity(&self, other: &Self) -> Option<f32> {
        let a = self.appearance.embedding.as_ref()?;
        let b = other.appearance.embedding.as_ref()?;
        Some(
            a.values
                .iter()
                .zip(&b.values)
                .map(|(a, b)| a * b)
                .sum::<f32>()
                .clamp(-1., 1.),
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RecoveryConfig {
    pub grace_seconds: f64,
    pub search_seconds: f64,
    pub minimum_detection_confidence: f32,
    pub minimum_recovery_similarity: f32,
    pub minimum_person_similarity: f32,
    /// Limit both person and generic recovery, independently of elapsed time.
    pub maximum_recovery_angle_deg: f64,
    /// Additional evidence when a person is outside the ordinary motion prior.
    pub minimum_wide_person_similarity: f32,
    pub ambiguity_margin: f32,
    pub maximum_motion_deg_per_second: f64,
}
impl Default for RecoveryConfig {
    fn default() -> Self {
        Self {
            grace_seconds: 0.3,
            search_seconds: 5.,
            minimum_detection_confidence: 0.3,
            minimum_recovery_similarity: 0.78,
            minimum_person_similarity: 0.72,
            maximum_recovery_angle_deg: NEARBY_SEARCH_RADIUS_DEG,
            minimum_wide_person_similarity: 0.85,
            ambiguity_margin: 0.07,
            maximum_motion_deg_per_second: 45.,
        }
    }
}
impl RecoveryConfig {
    fn validate(self) -> Result<()> {
        ensure!(
            self.grace_seconds.is_finite()
                && (0. ..=2.).contains(&self.grace_seconds)
                && self.search_seconds.is_finite()
                && (0.1..=30.).contains(&self.search_seconds)
                && self.maximum_motion_deg_per_second.is_finite()
                && (1. ..=180.).contains(&self.maximum_motion_deg_per_second)
                && self.minimum_detection_confidence.is_finite()
                && (0. ..=1.).contains(&self.minimum_detection_confidence)
                && self.minimum_recovery_similarity.is_finite()
                && (0.5..=1.).contains(&self.minimum_recovery_similarity)
                && self.minimum_person_similarity.is_finite()
                && (0.4..=1.).contains(&self.minimum_person_similarity)
                && self.maximum_recovery_angle_deg.is_finite()
                && (1. ..=180.).contains(&self.maximum_recovery_angle_deg)
                && self.minimum_wide_person_similarity.is_finite()
                && (0.4..=1.).contains(&self.minimum_wide_person_similarity)
                && self.ambiguity_margin.is_finite()
                && (0. ..=0.5).contains(&self.ambiguity_margin),
            "Invalid object recovery configuration"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectState {
    Following,
    Pending,
    Searching,
    Recovered,
    Expired,
}

#[derive(Clone, Debug)]
pub struct ObjectUpdate {
    pub time: f64,
    pub state: ObjectState,
    /// Duplicate frames never supply new evidence or a second recovery vote.
    pub fresh: bool,
    pub matched_index: Option<usize>,
    /// Present only for an accepted observation, never for a search prediction.
    pub target: Option<SphericalTarget>,
    /// Search focus only; never a confirmed match or permission to record.
    pub tentative_index: Option<usize>,
    pub tentative_target: Option<SphericalTarget>,
    pub last_confirmed_time: f64,
    pub last_confirmed_target: SphericalTarget,
    pub first_missing_time: Option<f64>,
    pub lost_at: Option<f64>,
    /// Appearance affinity, not probability of identity.
    pub similarity: f32,
    /// Observation diagnostics only. Never persisted as identity or a project track.
    pub evidence: Option<MatchEvidence>,
}

#[derive(Clone, Copy, Debug)]
pub struct MatchEvidence {
    pub confidence: f32,
    pub weak: bool,
    pub anchor_similarity: f32,
    pub memory_similarity: Option<f32>,
    pub memory_used: bool,
}

#[derive(Clone)]
struct Tentative {
    time: f64,
    target: SphericalTarget,
    appearance: Appearance,
    weak: bool,
}

pub struct ObjectTracker {
    config: RecoveryConfig,
    class_id: u32,
    anchor: Appearance,
    memory: AppearanceMemory,
    anchor_radius_deg: f64,
    last_time: f64,
    last_confirmed_time: f64,
    last_confirmed_target: SphericalTarget,
    first_missing_time: Option<f64>,
    tentative: Option<Tentative>,
    last_update: ObjectUpdate,
}

impl ObjectTracker {
    pub fn select(
        candidates: &[Candidate],
        click: [f32; 2],
        time: f64,
        config: RecoveryConfig,
    ) -> Result<Self> {
        config.validate()?;
        validate_time(time)?;
        validate_candidates(candidates)?;
        ensure!(
            click
                .iter()
                .all(|v| v.is_finite() && (0. ..=1.).contains(v)),
            "Invalid object selection click"
        );
        let mut choices: Vec<_> = candidates
            .iter()
            .enumerate()
            .filter(|(_, candidate)| {
                let [x1, y1, x2, y2] = candidate.detection.bbox;
                candidate.detection.confidence >= config.minimum_detection_confidence
                    && click[0] >= x1
                    && click[0] <= x2
                    && click[1] >= y1
                    && click[1] <= y2
            })
            .collect();
        // A confidence gap matters; near-equal nested detections prefer the more
        // specific smaller box rather than an unrelated containing class.
        choices.sort_by(|a, b| {
            b.1.detection
                .confidence
                .total_cmp(&a.1.detection.confidence)
        });
        let confidence = choices
            .first()
            .context("No sufficiently confident detection contains the click")?
            .1
            .detection
            .confidence;
        let &(index, candidate) = choices
            .iter()
            .filter(|(_, candidate)| candidate.detection.confidence >= confidence - 0.1)
            .min_by(|a, b| bbox_area(a.1.detection.bbox).total_cmp(&bbox_area(b.1.detection.bbox)))
            .unwrap();
        ensure!(
            candidate.detection.class_id != 0 || candidate.appearance.embedding.is_some(),
            "Person one-click selection requires the loaded YouTuReID model and its768D embedding; class/color alone are insufficient"
        );
        ensure!(
            candidate.detection.class_id == 0 || candidate.appearance.textured,
            "Selected object has insufficient appearance texture; class/color alone cannot establish association"
        );
        let update = ObjectUpdate {
            time,
            state: ObjectState::Following,
            fresh: true,
            matched_index: Some(index),
            target: Some(candidate.target),
            tentative_index: None,
            tentative_target: None,
            last_confirmed_time: time,
            last_confirmed_target: candidate.target,
            first_missing_time: None,
            lost_at: None,
            similarity: 1.,
            evidence: None,
        };
        Ok(Self {
            config,
            class_id: candidate.detection.class_id,
            anchor: candidate.appearance.clone(),
            memory: AppearanceMemory::default(),
            anchor_radius_deg: candidate.angular_radius_deg,
            last_time: time,
            last_confirmed_time: time,
            last_confirmed_target: candidate.target,
            first_missing_time: None,
            tentative: None,
            last_update: update,
        })
    }

    pub fn state(&self) -> ObjectState {
        self.last_update.state
    }

    /// Includes the constructor's chosen detection before the first new frame.
    pub fn last_update(&self) -> &ObjectUpdate {
        &self.last_update
    }

    /// Transport stored raw-body directions before the next observation.
    /// `delta = current_body_to_world.inverse() * previous_body_to_world`.
    /// The caller applies exactly one delta spanning the last transported frame
    /// to this frame, including across skipped inference frames. This supplies
    /// no appearance evidence, confirmation vote, or change to source times.
    pub fn compensate_camera_rotation(&mut self, delta: DQuat) -> Result<()> {
        ensure!(
            delta.is_finite() && delta.length_squared() > 1e-12,
            "Invalid camera rotation for object association"
        );
        let delta = delta.normalize();
        let rotate = |target: &mut SphericalTarget| {
            let ray = delta * target.direction();
            target.yaw = ray.x.atan2(ray.z).to_degrees();
            target.pitch = ray.y.clamp(-1., 1.).asin().to_degrees();
        };
        rotate(&mut self.last_confirmed_target);
        if let Some(tentative) = &mut self.tentative {
            rotate(&mut tentative.target);
        }
        rotate(&mut self.last_update.last_confirmed_target);
        if let Some(target) = &mut self.last_update.target {
            rotate(target);
        }
        if let Some(target) = &mut self.last_update.tentative_target {
            rotate(target);
        }
        Ok(())
    }

    /// Provide one observation per actual source timestamp. `predicted` may be a
    /// gyro/classical raw-body prior; it narrows location, never supplies identity.
    pub fn observe(
        &mut self,
        time: f64,
        candidates: &[Candidate],
        predicted: Option<SphericalTarget>,
    ) -> Result<ObjectUpdate> {
        validate_candidates(candidates)?;
        if let Some(predicted) = predicted {
            predicted.validate()?;
        }
        if let Some(cached) = self.begin(time)? {
            return Ok(cached);
        }
        if self.recovery_expired(time) {
            return Ok(self.publish(ObjectState::Expired, None, None, 0., true));
        }
        let recovering = self.first_missing_time.is_some();
        let expected = predicted.unwrap_or(self.last_confirmed_target);
        let elapsed = (time - self.last_confirmed_time).max(0.);
        let base = (self.anchor_radius_deg * 0.6).clamp(6., 20.);
        let ordinary_gate = (base + self.config.maximum_motion_deg_per_second * elapsed).min(120.);
        let gate = match (recovering, self.class_id) {
            (true, 0) => self.config.maximum_recovery_angle_deg,
            (true, _) => ordinary_gate.min(self.config.maximum_recovery_angle_deg),
            (false, _) => ordinary_gate,
        };
        let mut ranked = Vec::new();
        for (index, candidate) in candidates.iter().enumerate() {
            let weak = candidate.detection.confidence < self.config.minimum_detection_confidence;
            if candidate.detection.class_id != self.class_id
                || (weak
                    && (!recovering || candidate.detection.confidence < RECOVERY_CONFIDENCE_FLOOR))
            {
                continue;
            }
            let distance = angular_distance(expected, candidate.target);
            let size = candidate.angular_radius_deg / self.anchor_radius_deg;
            if distance > gate || !(0.35..=2.8).contains(&size) {
                continue;
            }
            if let Some(evidence) = self.memory.assess(
                &self.anchor,
                candidate,
                self.config,
                recovering,
                distance > ordinary_gate,
            ) {
                ranked.push((index, evidence, distance));
            }
        }
        // A lower-confidence observation is a second chance. It cannot
        // displace a reliable match or resolve an ambiguous strong pair.
        ranked.sort_by(|a, b| {
            a.1.detail
                .weak
                .cmp(&b.1.detail.weak)
                .then_with(|| b.1.score.total_cmp(&a.1.score))
                .then_with(|| a.2.total_cmp(&b.2))
        });
        let Some(&(index, Evidence { score, detail }, _)) = ranked.first() else {
            return Ok(self.mark_missing(time, 0.));
        };
        if ranked.get(1).is_some_and(|second| {
            detail.weak == second.1.detail.weak
                && score - second.1.score < self.config.ambiguity_margin
        }) {
            return Ok(self.mark_missing(time, score));
        }
        let target = candidates[index].target;
        if recovering {
            let coherent = self.tentative.as_ref().is_some_and(|previous| {
                let pair = previous.appearance.compare(&candidates[index].appearance);
                !detail.weak
                    && time > previous.time + 1e-9
                    && time - previous.time <= 1.5
                    && angular_distance(previous.target, target)
                        <= (if previous.weak { 2. } else { 4. })
                            + self.config.maximum_motion_deg_per_second * (time - previous.time)
                    && pair.accepted(
                        true,
                        self.class_id == 0,
                        self.config.minimum_recovery_similarity,
                        self.config.minimum_person_similarity,
                    )
            });
            self.tentative = Some(Tentative {
                time,
                target,
                appearance: candidates[index].appearance.clone(),
                weak: detail.weak,
            });
            if !coherent {
                let mut update = self.publish(self.missing_state(time), None, None, score, true);
                update.tentative_index = Some(index);
                update.tentative_target = Some(target);
                update.evidence = Some(detail);
                self.last_update = update.clone();
                return Ok(update);
            }
        }
        if !recovering && !detail.memory_used && ranked.len() == 1 {
            self.memory
                .remember(&candidates[index], detail, self.config);
        }
        self.last_confirmed_time = time;
        self.last_confirmed_target = target;
        self.first_missing_time = None;
        self.tentative = None;
        let mut update = self.publish(
            if recovering {
                ObjectState::Recovered
            } else {
                ObjectState::Following
            },
            Some(index),
            Some(target),
            score,
            true,
        );
        update.evidence = Some(detail);
        self.last_update = update.clone();
        Ok(update)
    }

    /// Classical loss or a detector frame with no candidates. Do not call this
    /// merely because inference was skipped while local tracking still succeeds.
    pub fn missing(&mut self, time: f64) -> Result<ObjectUpdate> {
        if let Some(cached) = self.begin(time)? {
            return Ok(cached);
        }
        if self.recovery_expired(time) {
            return Ok(self.publish(ObjectState::Expired, None, None, 0., true));
        }
        Ok(self.mark_missing(time, 0.))
    }

    fn begin(&mut self, time: f64) -> Result<Option<ObjectUpdate>> {
        validate_time(time)?;
        ensure!(
            time + 1e-9 >= self.last_time,
            "Object association cannot move backward; create a new selection after a seek"
        );
        if (time - self.last_time).abs() <= 1e-9 {
            let mut cached = self.last_update.clone();
            cached.fresh = false;
            return Ok(Some(cached));
        }
        self.last_time = time;
        if self.last_update.state == ObjectState::Expired {
            return Ok(Some(self.publish(
                ObjectState::Expired,
                None,
                None,
                0.,
                false,
            )));
        }
        Ok(None)
    }
    /// Query the source-time deadline before paying for another detector frame.
    /// Call missing(time) once due to publish the terminal observation.
    pub fn recovery_expired(&self, time: f64) -> bool {
        self.first_missing_time.is_some_and(|since| {
            time - since >= self.config.grace_seconds + self.config.search_seconds
        })
    }
    fn missing_state(&self, time: f64) -> ObjectState {
        if self
            .first_missing_time
            .is_some_and(|since| time - since >= self.config.grace_seconds)
        {
            ObjectState::Searching
        } else {
            ObjectState::Pending
        }
    }
    fn mark_missing(&mut self, time: f64, score: f32) -> ObjectUpdate {
        self.first_missing_time.get_or_insert(time);
        self.tentative = None;
        self.publish(self.missing_state(time), None, None, score, true)
    }
    fn publish(
        &mut self,
        state: ObjectState,
        index: Option<usize>,
        target: Option<SphericalTarget>,
        score: f32,
        fresh: bool,
    ) -> ObjectUpdate {
        self.last_update = ObjectUpdate {
            time: self.last_time,
            state,
            fresh,
            matched_index: index,
            target,
            tentative_index: None,
            tentative_target: None,
            last_confirmed_time: self.last_confirmed_time,
            last_confirmed_target: self.last_confirmed_target,
            first_missing_time: self.first_missing_time,
            lost_at: (state == ObjectState::Expired)
                .then_some(self.first_missing_time)
                .flatten(),
            similarity: score,
            evidence: None,
        };
        self.last_update.clone()
    }
}

fn validate_time(time: f64) -> Result<()> {
    ensure!(
        time.is_finite() && time >= 0.,
        "Invalid object source timestamp"
    );
    Ok(())
}
fn validate_detection(detection: &Detection) -> Result<()> {
    let b = detection.bbox;
    ensure!(
        b.iter().all(|v| v.is_finite() && (0. ..=1.).contains(v))
            && b[0] < b[2]
            && b[1] < b[3]
            && detection.confidence.is_finite()
            && (0. ..=1.).contains(&detection.confidence),
        "Invalid normalized detection"
    );
    Ok(())
}
fn validate_candidates(candidates: &[Candidate]) -> Result<()> {
    ensure!(
        candidates.len() <= MAX_CANDIDATES,
        "Too many object candidates"
    );
    for candidate in candidates {
        validate_detection(&candidate.detection)?;
        candidate.target.validate()?;
        ensure!(
            candidate.angular_radius_deg.is_finite()
                && candidate.angular_radius_deg > 0.
                && candidate.angular_radius_deg <= 180.,
            "Invalid object angular radius"
        );
    }
    Ok(())
}
fn bbox_area(b: [f32; 4]) -> f32 {
    (b[2] - b[0]) * (b[3] - b[1])
}
fn wrapped_angle(value: f64) -> f64 {
    (value + 180.).rem_euclid(360.) - 180.
}
fn angular_distance(a: SphericalTarget, b: SphericalTarget) -> f64 {
    a.direction()
        .dot(b.direction())
        .clamp(-1., 1.)
        .acos()
        .to_degrees()
}

#[derive(Clone, Copy)]
struct Affinity {
    color: f32,
    spatial: f32,
    texture: f32,
    gradient: f32,
    embedding: Option<f32>,
    embedding_required: bool,
    textured: bool,
    score: f32,
}
impl Affinity {
    fn accepted(self, recovering: bool, person: bool, minimum: f32, minimum_person: f32) -> bool {
        if person && (recovering || self.embedding.is_some()) {
            // Pose, lighting and partial cover can change the entire color/texture
            // signature. A valid person embedding is the appearance evidence;
            // class, motion, size, ambiguity and two-frame gates still apply.
            return self.embedding.is_some_and(|v| v >= minimum_person);
        }
        if recovering && self.embedding_required {
            return self.embedding.is_some_and(|v| v >= 0.8)
                && self.color >= 0.55
                && self.score >= minimum;
        }
        if !self.textured {
            return false;
        }
        self.color >= if recovering { 0.72 } else { 0.6 }
            && self.spatial >= 0.65
            && self.texture >= if recovering { 0.42 } else { 0.25 }
            && self.gradient >= 0.4
            && self.score >= if recovering { minimum } else { minimum - 0.12 }
    }
}

impl Appearance {
    fn extract(frame: &RgbFrame, bbox: [f32; 4]) -> Result<Self> {
        let expected = (frame.width as usize)
            .checked_mul(frame.height as usize)
            .and_then(|v| v.checked_mul(3));
        ensure!(
            frame.width > 0 && frame.height > 0 && expected == Some(frame.data.len()),
            "Invalid appearance RGB frame"
        );
        let [left, top, right, bottom] = bbox.map(f64::from);
        ensure!(
            (right - left) * frame.width as f64 >= 8. && (bottom - top) * frame.height as f64 >= 8.,
            "Detection is too small for reliable appearance"
        );
        let mut color = [0f32; 96];
        let mut spatial_color = [0f32; 48];
        let mut gray = vec![0f32; PATCH * PATCH];
        for y in 0..PATCH {
            for x in 0..PATCH {
                let px = (left + (x as f64 + 0.5) / PATCH as f64 * (right - left))
                    * frame.width as f64
                    - 0.5;
                let py = (top + (y as f64 + 0.5) / PATCH as f64 * (bottom - top))
                    * frame.height as f64
                    - 0.5;
                let rgb = sample_rgb(frame, px, py);
                gray[y * PATCH + x] = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
                let (h, s, v) = hsv(rgb);
                let bin = ((h * 12.).floor() as usize).min(11) * 8
                    + ((s * 4.).floor() as usize).min(3) * 2
                    + usize::from(v >= 0.5);
                color[bin] += 1.;
                let cell = ((y / 8) * 4 + x / 8) * 3;
                let sum = rgb.iter().sum::<f32>().max(1.);
                for c in 0..3 {
                    spatial_color[cell + c] += rgb[c] / sum;
                }
            }
        }
        for value in &mut color {
            *value = (*value / (PATCH * PATCH) as f32).sqrt();
        }
        normalize(&mut spatial_color);
        let mut gradient = [0f32; 128];
        for y in 1..PATCH - 1 {
            for x in 1..PATCH - 1 {
                let dx = gray[y * PATCH + x + 1] - gray[y * PATCH + x - 1];
                let dy = gray[(y + 1) * PATCH + x] - gray[(y - 1) * PATCH + x];
                let angle =
                    dy.atan2(dx).rem_euclid(std::f32::consts::PI) / std::f32::consts::PI * 8.;
                let bin = (angle.floor() as usize).min(7);
                gradient[((y / 8) * 4 + x / 8) * 8 + bin] += dx.hypot(dy);
            }
        }
        normalize(&mut gradient);
        let mean = gray.iter().sum::<f32>() / gray.len() as f32;
        let variance = gray.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / gray.len() as f32;
        for value in &mut gray {
            *value -= mean;
        }
        normalize(&mut gray);
        Ok(Self {
            color,
            spatial_color,
            texture: gray,
            gradient,
            embedding: None,
            textured: variance >= 9.,
        })
    }

    fn compare(&self, other: &Self) -> Affinity {
        let color = dot(&self.color, &other.color).clamp(0., 1.);
        let spatial = dot(&self.spatial_color, &other.spatial_color).clamp(0., 1.);
        let gradient = dot(&self.gradient, &other.gradient).clamp(0., 1.);
        let mut texture = -1f32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let mut correlation = 0.;
                for y in 0..PATCH as i32 {
                    for x in 0..PATCH as i32 {
                        if (0..PATCH as i32).contains(&(x + dx))
                            && (0..PATCH as i32).contains(&(y + dy))
                        {
                            correlation += self.texture[(y as usize) * PATCH + x as usize]
                                * other.texture[((y + dy) as usize) * PATCH + (x + dx) as usize];
                        }
                    }
                }
                texture = texture.max(correlation);
            }
        }
        let embedding = match (&self.embedding, &other.embedding) {
            (Some(a), Some(b)) if a.values.len() == b.values.len() => {
                Some(dot(&a.values, &b.values).clamp(-1., 1.))
            }
            _ => None,
        };
        let base =
            (0.3 * color + 0.15 * spatial + 0.35 * texture.max(0.) + 0.2 * gradient).clamp(0., 1.);
        let score = embedding.map_or(base, |embedding| {
            (0.65 * embedding.max(0.) + 0.35 * base).clamp(0., 1.)
        });
        Affinity {
            color,
            spatial,
            texture,
            gradient,
            embedding,
            embedding_required: self.embedding.is_some(),
            textured: self.textured && other.textured,
            score,
        }
    }
}

fn normalize(values: &mut [f32]) {
    let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-9 {
        for value in values {
            *value /= norm;
        }
    }
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn sample_rgb(frame: &RgbFrame, x: f64, y: f64) -> [f32; 3] {
    let x = x.clamp(0., (frame.width - 1) as f64);
    let y = y.clamp(0., (frame.height - 1) as f64);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = (
        (x0 + 1).min(frame.width as usize - 1),
        (y0 + 1).min(frame.height as usize - 1),
    );
    let (fx, fy) = ((x - x.floor()) as f32, (y - y.floor()) as f32);
    let mut rgb = [0.; 3];
    for (c, value) in rgb.iter_mut().enumerate() {
        let at = |x: usize, y: usize| frame.data[(y * frame.width as usize + x) * 3 + c] as f32;
        *value = (at(x0, y0) * (1. - fx) + at(x1, y0) * fx) * (1. - fy)
            + (at(x0, y1) * (1. - fx) + at(x1, y1) * fx) * fy;
    }
    rgb
}
fn hsv(rgb: [f32; 3]) -> (f32, f32, f32) {
    let [r, g, b] = rgb.map(|v| v / 255.);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let hue = if delta < 1e-6 {
        0.
    } else if max == r {
        ((g - b) / delta).rem_euclid(6.) / 6.
    } else if max == g {
        ((b - r) / delta + 2.) / 6.
    } else {
        ((r - g) / delta + 4.) / 6.
    };
    (hue, if max > 1e-6 { delta / max } else { 0. }, max)
}
