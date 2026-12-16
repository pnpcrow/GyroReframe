//! Classical image tracking, deliberately exposing loss rather than inventing subject detections.
use crate::{
    media::{self, FrameDecoder},
    model::{Keyframe, Project, View},
    render::{self, RgbFrame},
    telemetry,
};
use anyhow::{Context, Result, bail};
use glam::{DQuat, DVec3};
use std::{
    f64::consts::{PI, TAU},
    sync::atomic::{AtomicBool, Ordering},
};

const WIDTH: u32 = 720;
const HEIGHT: u32 = 360;
const HALF_PATCH: i32 = 12;
const TRACK_FPS: f64 = 4.;

/// Live tracking consumes an unstabilized panorama with this exact geometry.
pub const LIVE_PANORAMA_WIDTH: u32 = WIDTH;
pub const LIVE_PANORAMA_HEIGHT: u32 = HEIGHT;

/// A selected region in the raw camera body's spherical image. The UI can build
/// this from a rectangle on the displayed perspective image without confusing
/// stabilized view coordinates with the original source panorama.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveSelection {
    pub yaw: f64,
    pub pitch: f64,
    pub half_width_deg: f64,
    pub half_height_deg: f64,
    /// Raw-body transform of the displayed picture used for the anchor.
    pub reference_compensation: DQuat,
}

impl LiveSelection {
    /// `rect` is [left, top, right, bottom], normalized to the displayed picture.
    /// `compensation` maps view-space spherical directions to raw body directions
    /// and must correspond to the picture actually selected, including its time.
    pub fn from_view_rect(
        view: View,
        aspect: f64,
        rect: [f64; 4],
        compensation: DQuat,
    ) -> Result<Self> {
        validate_live_view(view)?;
        if !aspect.is_finite()
            || aspect <= 0.
            || !rect.iter().all(|v| v.is_finite())
            || rect[0] < 0.
            || rect[1] < 0.
            || rect[2] > 1.
            || rect[3] > 1.
            || rect[2] <= rect[0]
            || rect[3] <= rect[1]
        {
            bail!("Invalid tracking selection rectangle");
        }
        let rotation = valid_compensation(compensation)? * render::view_rotation(view);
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
        let center = ray((rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5);
        let yaw = center.x.atan2(center.z).to_degrees();
        let pitch = center.y.clamp(-1., 1.).asin().to_degrees();
        let mut half_width_deg = 0f64;
        let mut half_height_deg = 0f64;
        // Edge midpoints catch latitude extrema when the perspective rectangle
        // has roll. This bounding region remains axis-aligned in the panorama.
        for x in [rect[0], (rect[0] + rect[2]) * 0.5, rect[2]] {
            for y in [rect[1], (rect[1] + rect[3]) * 0.5, rect[3]] {
                let corner = ray(x, y);
                let corner_yaw = corner.x.atan2(corner.z).to_degrees();
                let corner_pitch = corner.y.clamp(-1., 1.).asin().to_degrees();
                half_width_deg =
                    half_width_deg.max(((corner_yaw - yaw + 180.).rem_euclid(360.) - 180.).abs());
                half_height_deg = half_height_deg.max((corner_pitch - pitch).abs());
            }
        }
        let selection = Self {
            yaw,
            pitch,
            half_width_deg,
            half_height_deg,
            reference_compensation: valid_compensation(compensation)?,
        };
        selection.validate()?;
        Ok(selection)
    }

    fn validate(self) -> Result<()> {
        if ![
            self.yaw,
            self.pitch,
            self.half_width_deg,
            self.half_height_deg,
        ]
        .iter()
        .all(|v| v.is_finite())
            || self.pitch.abs() > 90.
            || !(0.5..=45.).contains(&self.half_width_deg)
            || !(0.5..=40.).contains(&self.half_height_deg)
            || self.pitch.abs() + self.half_height_deg >= 89.
        {
            bail!("Select a smaller textured region away from the panorama poles");
        }
        valid_compensation(self.reference_compensation)?;
        Ok(())
    }
}

/// A confirmed observation at a source-frame timestamp. `view=None` with no
/// `lost_at` is a bounded uncertain hold; with `lost_at` it is terminal loss.
/// Neither state is a predicted target observation or an identity claim.
#[derive(Clone, Debug)]
pub struct LiveTrackingUpdate {
    pub time: f64,
    pub view: Option<View>,
    /// Whole-patch correlation or mean agreeing-part correlation, not a person-identity probability.
    pub confidence: f32,
    pub lost_at: Option<f64>,
}

/// Incremental selected-region tracking for the preview worker. This follows
/// visual texture inside the chosen person/object region; it does not classify
/// people or recover identity after occlusion. Recreate after a seek or loss.
pub struct LiveTracker {
    center: (i32, i32),
    offsets: Vec<(f64, f64)>,
    template: Vec<f64>,
    anchor: Vec<f64>,
    anchor_detail: Option<Vec<f64>>,
    anchor_color: [f64; 2],
    parts: Vec<AnchorPart>,
    last_gray: Gray,
    columns: usize,
    rows: usize,
    compensation: DQuat,
    velocity: (f64, f64),
    scale: f64,
    angle: f64,
    last_time: f64,
    last_good_time: f64,
    uncertain_since: Option<f64>,
    recovery_center: Option<(i32, i32)>,
    recovery_count: u8,
    confidence: f32,
    lost_at: Option<f64>,
}

fn validate_live_view(view: View) -> Result<()> {
    if ![view.yaw, view.pitch, view.roll, view.fov]
        .iter()
        .all(|v| v.is_finite())
        || view.pitch.abs() > 90.
        || !(10. ..=170.).contains(&view.fov)
    {
        bail!("Invalid live tracking view");
    }
    Ok(())
}

fn valid_compensation(compensation: DQuat) -> Result<DQuat> {
    if !compensation.is_finite() || compensation.length_squared() < 1e-12 {
        bail!("Invalid tracking stabilization rotation");
    }
    Ok(compensation.normalize())
}

fn wrapped_pixels(value: f64) -> f64 {
    (value + WIDTH as f64 * 0.5).rem_euclid(WIDTH as f64) - WIDTH as f64 * 0.5
}

fn direction_at_fractional(x: f64, y: f64) -> DVec3 {
    direction(
        (x / WIDTH as f64 - 0.5) * 360.,
        (0.5 - y / HEIGHT as f64) * 180.,
    )
}

fn panorama_coordinates(direction: DVec3) -> (f64, f64) {
    (
        (direction.x.atan2(direction.z) / TAU + 0.5) * WIDTH as f64,
        (0.5 - direction.y.clamp(-1., 1.).asin() / PI) * HEIGHT as f64,
    )
}

struct SampleOffset {
    x: i32,
    y: i32,
    weights: [f64; 4],
}
struct SampleGrid {
    offsets: Vec<SampleOffset>,
    min_y: i32,
    max_y: i32,
    exclude_x: i32,
    exclude_y: i32,
}
impl SampleGrid {
    fn new(offsets: &[(f64, f64)]) -> Self {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = i32::MAX;
        let mut max_y = i32::MIN;
        let offsets = offsets
            .iter()
            .map(|(x, y)| {
                min_x = min_x.min(*x);
                max_x = max_x.max(*x);
                let (ix, iy) = (x.floor() as i32, y.floor() as i32);
                min_y = min_y.min(iy);
                max_y = max_y.max(iy + 1);
                let (fx, fy) = (x - x.floor(), y - y.floor());
                SampleOffset {
                    x: ix,
                    y: iy,
                    weights: [
                        (1. - fx) * (1. - fy),
                        fx * (1. - fy),
                        (1. - fx) * fy,
                        fx * fy,
                    ],
                }
            })
            .collect();
        Self {
            offsets,
            min_y,
            max_y,
            exclude_x: ((max_x - min_x) * 0.35).max(3.) as i32,
            exclude_y: ((max_y - min_y) as f64 * 0.35).max(3.) as i32,
        }
    }
    fn fits(&self, y: i32, height: i32) -> bool {
        y + self.min_y >= 0 && y + self.max_y < height
    }
    fn sample(gray: &Gray, x: i32, y: i32, offset: &SampleOffset) -> f64 {
        let (x, y) = (x + offset.x, y + offset.y);
        if offset.weights[0] == 1. {
            return gray.at(x, y);
        }
        gray.at(x, y) * offset.weights[0]
            + gray.at(x + 1, y) * offset.weights[1]
            + gray.at(x, y + 1) * offset.weights[2]
            + gray.at(x + 1, y + 1) * offset.weights[3]
    }
    fn patch(&self, gray: &Gray, x: i32, y: i32) -> Vec<f64> {
        self.offsets
            .iter()
            .map(|offset| Self::sample(gray, x, y, offset))
            .collect()
    }
    fn mean_color(&self, gray: &Gray, x: i32, y: i32) -> [f64; 2] {
        let mut color = [0.; 2];
        for offset in &self.offsets {
            let (x, y) = (x + offset.x, y + offset.y);
            for ((dx, dy), weight) in [(0, 0), (1, 0), (0, 1), (1, 1)]
                .into_iter()
                .zip(offset.weights)
            {
                if weight == 0. {
                    continue;
                }
                let value = gray.color_at(x + dx, y + dy);
                for c in 0..2 {
                    color[c] += value[c] * weight;
                }
            }
        }
        color.map(|value| value / self.offsets.len() as f64)
    }
    fn correlation(&self, gray: &Gray, x: i32, y: i32, template: &[f64]) -> f64 {
        let (mut sum, mut squares, mut dot) = (0., 0., 0.);
        for (offset, reference) in self.offsets.iter().zip(template) {
            let value = Self::sample(gray, x, y, offset);
            sum += value;
            squares += value * value;
            dot += value * reference;
        }
        let count = self.offsets.len() as f64;
        let energy = squares - sum * sum / count;
        if energy / count < 16. {
            -1.
        } else {
            dot / energy.sqrt()
        }
    }
}

#[derive(Clone, Copy)]
struct LocalPeak {
    x: i32,
    y: i32,
    score: f64,
    second: f64,
}

struct LiveCandidate {
    peak: LocalPeak,
    offsets: Vec<(f64, f64)>,
    projected: (f64, f64),
    scale: f64,
    angle: f64,
    patch: Vec<f64>,
    anchor_score: f64,
    detail_score: f64,
    color_distance: f64,
}
impl LiveCandidate {
    fn accepted(&self, recovering: bool) -> bool {
        self.peak.score >= if recovering { 0.78 } else { 0.62 }
            && self.anchor_score >= if recovering { 0.70 } else { 0.45 }
            && self.detail_score >= if recovering { 0.40 } else { 0.15 }
            && self.color_distance <= 0.12
            && !(self.peak.second > 0.7 && self.peak.score - self.peak.second < 0.035)
    }
}

// Fixed spatial anchors remain independent of the adaptive whole template.
// Interior 5x5 sample patches leave gaps between regions so an occlusion along
// a cell boundary does not contaminate every adjacent region at once.
struct AnchorPart {
    indices: Vec<usize>,
    template: Vec<f64>,
    color: [f64; 2],
    grid: (usize, usize),
}
struct MotionObservation {
    center: (i32, i32),
    offsets: Vec<(f64, f64)>,
    projected: (f64, f64),
    confidence: f32,
}
fn color_distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}
fn anchor_parts(
    gray: &Gray,
    offsets: &[(f64, f64)],
    center: (i32, i32),
    columns: usize,
    rows: usize,
) -> Vec<AnchorPart> {
    if columns < 21 || rows < 21 {
        return Vec::new();
    }
    let mut parts = Vec::new();
    for gy in 0..3 {
        for gx in 0..3 {
            let cx = (gx * columns / 3 + (gx + 1) * columns / 3) / 2;
            let cy = (gy * rows / 3 + (gy + 1) * rows / 3) / 2;
            let indices: Vec<_> = (cy - 2..=cy + 2)
                .flat_map(|y| (cx - 2..=cx + 2).map(move |x| y * columns + x))
                .collect();
            let local: Vec<_> = indices.iter().map(|index| offsets[*index]).collect();
            let sampler = SampleGrid::new(&local);
            if let Some(template) = normalized(sampler.patch(gray, center.0, center.1)) {
                parts.push(AnchorPart {
                    indices,
                    template,
                    color: sampler.mean_color(gray, center.0, center.1),
                    grid: (gx, gy),
                });
            }
        }
    }
    parts
}
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) * 0.5
    } else {
        values[middle]
    }
}

fn local_peak(
    gray: &Gray,
    predicted: (i32, i32),
    radius: i32,
    sampler: &SampleGrid,
    template: &[f64],
) -> Option<LocalPeak> {
    let mut candidates = Vec::new();
    for dy in -4..=4 {
        for dx in -4..=4 {
            let (x, y) = (predicted.0 + dx, predicted.1 + dy);
            if sampler.fits(y, gray.height) {
                candidates.push((x, y, sampler.correlation(gray, x, y, template)));
            }
        }
    }
    let first = candidates
        .iter()
        .copied()
        .max_by(|a, b| a.2.total_cmp(&b.2))?;
    if first.2 < 0.97 {
        for dy in (-radius..=radius).step_by(2) {
            for dx in (-radius..=radius).step_by(2) {
                let (x, y) = (predicted.0 + dx, predicted.1 + dy);
                if sampler.fits(y, gray.height) {
                    candidates.push((x, y, sampler.correlation(gray, x, y, template)));
                }
            }
        }
        candidates.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
        let peaks: Vec<_> = candidates.iter().take(4).copied().collect();
        for (px, py, _) in peaks {
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let (x, y) = (px + dx, py + dy);
                    if sampler.fits(y, gray.height) {
                        candidates.push((x, y, sampler.correlation(gray, x, y, template)));
                    }
                }
            }
        }
    }
    let &(x, y, score) = candidates.iter().max_by(|a, b| a.2.total_cmp(&b.2))?;
    let second = candidates
        .iter()
        .filter(|(cx, cy, _)| {
            (cx - x).abs() > sampler.exclude_x || (cy - y).abs() > sampler.exclude_y
        })
        .map(|candidate| candidate.2)
        .fold(-1., f64::max);
    Some(LocalPeak {
        x,
        y,
        score,
        second,
    })
}

fn normalize_unit(values: &mut [f64]) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    for value in values.iter_mut() {
        *value -= mean;
    }
    let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for value in values {
            *value /= norm;
        }
    }
}

fn detail_descriptor(patch: &[f64], columns: usize, rows: usize) -> Option<Vec<f64>> {
    let mut detail = Vec::new();
    for y in 1..rows - 1 {
        for x in 1..columns - 1 {
            detail.push(patch[y * columns + x + 1] - patch[y * columns + x - 1]);
            detail.push(patch[(y + 1) * columns + x] - patch[(y - 1) * columns + x]);
        }
    }
    normalized(detail)
}

fn live_frame(frame: &RgbFrame, time: f64) -> Result<Gray> {
    if !time.is_finite() || time < 0. {
        bail!("Invalid live tracking timestamp");
    }
    if frame.width != WIDTH || frame.height != HEIGHT || !frame.valid() {
        bail!("Live tracking needs a valid unstabilized 720x360 panorama");
    }
    let mut gray = Gray::from_frame(frame);
    gray.colors = Some(frame.data.as_chunks::<3>().0.to_vec());
    Ok(gray)
}

impl LiveTracker {
    pub fn new(panorama: &RgbFrame, time: f64, selection: LiveSelection) -> Result<Self> {
        selection.validate()?;
        let gray = live_frame(panorama, time)?;
        let mut center = coordinates(direction(selection.yaw, selection.pitch));
        center.0 = center.0.rem_euclid(WIDTH as i32);
        let half_width = (selection.half_width_deg * WIDTH as f64 / 360.).round() as i32;
        let half_height = (selection.half_height_deg * HEIGHT as f64 / 180.).round() as i32;
        let half_width = half_width.max(1);
        let half_height = half_height.max(1);
        if center.1 < half_height || center.1 >= HEIGHT as i32 - half_height {
            bail!("Tracking selection reaches a panorama pole");
        }
        let columns = (half_width * 2 + 1).min(25);
        let rows = (half_height * 2 + 1).min(25);
        let mut offsets = Vec::with_capacity((columns * rows) as usize);
        for y in 0..rows {
            for x in 0..columns {
                offsets.push((
                    (-half_width as f64 + 2. * half_width as f64 * x as f64 / (columns - 1) as f64)
                        .round(),
                    (-half_height as f64 + 2. * half_height as f64 * y as f64 / (rows - 1) as f64)
                        .round(),
                ));
            }
        }
        let sampler = SampleGrid::new(&offsets);
        let patch = sampler.patch(&gray, center.0, center.1);
        let anchor_detail = detail_descriptor(&patch, columns as usize, rows as usize);
        let anchor_color = sampler.mean_color(&gray, center.0, center.1);
        let parts = anchor_parts(&gray, &offsets, center, columns as usize, rows as usize);
        let template =
            normalized(patch).context("Selected region has too little visual texture")?;
        Ok(Self {
            center,
            offsets,
            anchor: template.clone(),
            template,
            anchor_detail,
            anchor_color,
            parts,
            last_gray: gray,
            columns: columns as usize,
            rows: rows as usize,
            compensation: selection.reference_compensation.normalize(),
            velocity: (0., 0.),
            scale: 1.,
            angle: 0.,
            last_time: time,
            last_good_time: time,
            uncertain_since: None,
            recovery_center: None,
            recovery_count: 0,
            confidence: 1.,
            lost_at: None,
        })
    }

    /// Compose the last confirmed raw spherical aim with the current frame's
    /// stabilization, retaining current roll/FOV. This is a camera hold, not a
    /// new target observation: callers must keep `update.view=None` and the
    /// loss indication when using this after failure. Keeping the hold inside
    /// the tracker avoids stale queued UI yaw/pitch replacing a newer match.
    pub fn held_view(&self, current_view: View, compensation: DQuat) -> Result<View> {
        validate_live_view(current_view)?;
        let compensation = valid_compensation(compensation)?;
        let target = compensation.inverse() * direction_at(self.center.0, self.center.1);
        Ok(View {
            yaw: target.x.atan2(target.z).to_degrees(),
            pitch: target.y.clamp(-1., 1.).asin().to_degrees(),
            ..current_view
        })
    }

    /// The caller provides the controls and stabilization at this actual frame
    /// time. Only yaw/pitch are replaced; edited FOV and roll remain intact.
    pub fn update(
        &mut self,
        panorama: &RgbFrame,
        time: f64,
        current_view: View,
        compensation: DQuat,
    ) -> Result<LiveTrackingUpdate> {
        validate_live_view(current_view)?;
        let compensation = valid_compensation(compensation)?;
        if !time.is_finite() || time < 0. || time + 1e-9 < self.last_time {
            bail!("Live tracking cannot move backward; reselect after seeking");
        }
        if self.lost_at.is_none() && time > self.last_time + 1e-9 {
            let gray = live_frame(panorama, time)?;
            self.observe(&gray, time, compensation);
            self.last_time = time;
        }
        let view = if self.lost_at.is_none() && self.uncertain_since.is_none() {
            Some(self.held_view(current_view, compensation)?)
        } else {
            None
        };
        Ok(LiveTrackingUpdate {
            time,
            view,
            confidence: self.confidence,
            lost_at: self.lost_at,
        })
    }

    fn observe(&mut self, gray: &Gray, time: f64, compensation: DQuat) {
        const GRACE_SECONDS: f64 = 0.30;
        if self
            .uncertain_since
            .is_some_and(|since| time - since > GRACE_SECONDS + 1e-9)
        {
            self.lost_at = self.uncertain_since;
            self.confidence = 0.;
            return;
        }
        let elapsed = (time - self.last_good_time).max(1. / 120.);
        let rotation = compensation * self.compensation.inverse();
        let projected = (self.center.0 as f64, self.center.1 as f64);
        let offsets = &self.offsets;
        let predicted = (
            (projected.0 + self.velocity.0 * elapsed).round() as i32,
            (projected.1 + self.velocity.1 * elapsed).round() as i32,
        );
        // At 24 fps this allows about four degrees beyond gyro/velocity motion,
        // rather than searching an unrelated person 36 degrees away each frame.
        let radius = (elapsed * 180.).ceil().clamp(8., 24.) as i32;
        let mut hypotheses = vec![(offsets.clone(), projected)];
        let sampler = SampleGrid::new(offsets);
        let mut candidate = local_peak(gray, predicted, radius, &sampler, &self.template)
            .map(|peak| self.refine_candidate(gray, peak, offsets, projected));
        // Compensation can change because the user toggles stabilization even
        // when the raw image did not rotate. Keep both hypotheses and let the
        // observed texture support the warp instead of assuming every delta is gyro.
        if candidate
            .as_ref()
            .is_none_or(|candidate| candidate.peak.score < 0.98)
            && rotation.angle_between(DQuat::IDENTITY) > 1e-5
        {
            let warped_center =
                panorama_coordinates(rotation * direction_at(self.center.0, self.center.1));
            let warped_offsets: Vec<_> = self
                .offsets
                .iter()
                .map(|(dx, dy)| {
                    let point = panorama_coordinates(
                        rotation
                            * direction_at_fractional(
                                self.center.0 as f64 + dx,
                                self.center.1 as f64 + dy,
                            ),
                    );
                    (
                        wrapped_pixels(point.0 - warped_center.0),
                        point.1 - warped_center.1,
                    )
                })
                .collect();
            hypotheses.push((warped_offsets.clone(), warped_center));
            let sampler = SampleGrid::new(&warped_offsets);
            let predicted = (
                (warped_center.0 + self.velocity.0 * elapsed).round() as i32,
                (warped_center.1 + self.velocity.1 * elapsed).round() as i32,
            );
            if let Some(peak) = local_peak(gray, predicted, radius, &sampler, &self.template) {
                let warped = self.refine_candidate(gray, peak, &warped_offsets, warped_center);
                let recovering = self.uncertain_since.is_some();
                // A high-NCC impostor rejected by the immutable anchor/detail
                // gates must not suppress a lower-scoring valid hypothesis.
                let replace = candidate.as_ref().is_none_or(|plain| {
                    match (plain.accepted(recovering), warped.accepted(recovering)) {
                        (false, true) => true,
                        (true, false) => false,
                        _ => warped.peak.score > plain.peak.score + 0.01,
                    }
                });
                if replace {
                    candidate = Some(warped);
                }
            }
        }
        let recovering = self.uncertain_since.is_some();
        if candidate
            .as_ref()
            .is_none_or(|candidate| !candidate.accepted(recovering))
        {
            let mut partial = None;
            for (offsets, projected) in &hypotheses {
                if let Some(observation) =
                    self.part_consensus(gray, offsets, *projected, elapsed, radius, recovering)
                    && partial.as_ref().is_none_or(|previous: &MotionObservation| {
                        observation.confidence > previous.confidence
                    })
                {
                    partial = Some(observation);
                }
            }
            if let Some(observation) = partial {
                // No whole-template adaptation on partial evidence: occluder
                // pixels are never assimilated into the selected appearance.
                self.accept_motion(gray, time, compensation, observation, radius);
                return;
            }
        }
        let Some(candidate) = candidate else {
            self.miss(time, 0.);
            return;
        };
        let accepted = candidate.accepted(recovering);
        let LiveCandidate {
            peak: best,
            offsets: best_offsets,
            projected,
            scale: selected_scale,
            angle: selected_angle,
            patch,
            anchor_score,
            detail_score,
            ..
        } = candidate;
        self.confidence = best.score.clamp(0., 1.) as f32;
        if !accepted {
            self.miss(time, self.confidence);
            return;
        }
        let observation = MotionObservation {
            center: (best.x, best.y),
            offsets: best_offsets,
            projected,
            confidence: self.confidence,
        };
        if !self.accept_motion(gray, time, compensation, observation, radius) {
            return;
        }
        self.scale *= selected_scale;
        self.angle += selected_angle;
        if best.score > 0.78
            && anchor_score > 0.65
            && detail_score > 0.4
            && let Some(current) = normalized(patch)
        {
            for (old, new) in self.template.iter_mut().zip(current) {
                *old = *old * 0.88 + new * 0.12;
            }
            normalize_unit(&mut self.template);
        }
    }

    fn refine_candidate(
        &self,
        gray: &Gray,
        mut best: LocalPeak,
        offsets: &[(f64, f64)],
        projected: (f64, f64),
    ) -> LiveCandidate {
        let mut best_offsets = offsets.to_vec();
        let mut selected_scale = 1.;
        let mut selected_angle = 0.;
        // Refine only the local peak; never multiply a full image search by all
        // scales/rotations. An exact high-confidence match needs no refinement.
        let base_center = (best.x, best.y);
        if best.score < 0.995 {
            for scale in [0.94, 1., 1.06] {
                if !(0.5..=2.5).contains(&(self.scale * scale)) {
                    continue;
                }
                for angle in [-4f64, 0., 4.] {
                    if (self.angle + angle).abs() > 50. {
                        continue;
                    }
                    if scale == 1. && angle == 0. {
                        continue;
                    }
                    let (s, c) = angle.to_radians().sin_cos();
                    let transformed: Vec<_> = offsets
                        .iter()
                        .map(|(x, y)| (scale * (c * x - s * y), scale * (s * x + c * y)))
                        .collect();
                    let variant = SampleGrid::new(&transformed);
                    for dy in [-2, 0, 2] {
                        for dx in [-2, 0, 2] {
                            let (x, y) = (base_center.0 + dx, base_center.1 + dy);
                            if !variant.fits(y, gray.height) {
                                continue;
                            }
                            let score = variant.correlation(gray, x, y, &self.template);
                            if score > best.score + 0.003 {
                                best = LocalPeak {
                                    x,
                                    y,
                                    score,
                                    second: best.second,
                                };
                                best_offsets = transformed.clone();
                                selected_scale = scale;
                                selected_angle = angle;
                            }
                        }
                    }
                }
            }
        }
        let sampler = SampleGrid::new(&best_offsets);
        // Exact pixel refinement avoids the coarse-grid miss for tiny selections.
        let center = (best.x, best.y);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (x, y) = (center.0 + dx, center.1 + dy);
                if !sampler.fits(y, gray.height) {
                    continue;
                }
                let score = sampler.correlation(gray, x, y, &self.template);
                if score > best.score {
                    best.x = x;
                    best.y = y;
                    best.score = score;
                }
            }
        }
        let patch = sampler.patch(gray, best.x, best.y);
        let anchor_score = sampler.correlation(gray, best.x, best.y, &self.anchor);
        let detail_score = match (
            &self.anchor_detail,
            detail_descriptor(&patch, self.columns, self.rows),
        ) {
            (Some(anchor), Some(current)) => {
                anchor.iter().zip(current).map(|(a, b)| a * b).sum::<f64>()
            }
            (Some(_), None) => -1.,
            (None, _) => 1.,
        };
        let color_distance =
            color_distance(sampler.mean_color(gray, best.x, best.y), self.anchor_color);
        LiveCandidate {
            peak: best,
            offsets: best_offsets,
            projected,
            scale: selected_scale,
            angle: selected_angle,
            patch,
            anchor_score,
            detail_score,
            color_distance,
        }
    }

    fn accept_motion(
        &mut self,
        gray: &Gray,
        time: f64,
        compensation: DQuat,
        observation: MotionObservation,
        radius: i32,
    ) -> bool {
        self.confidence = observation.confidence;
        if self.uncertain_since.is_some() {
            let coherent = self.recovery_center.is_some_and(|previous| {
                wrapped_pixels((observation.center.0 - previous.0) as f64).abs()
                    <= radius as f64 * 0.5
                    && (observation.center.1 - previous.1).abs() <= radius / 2
            });
            self.recovery_count = if coherent {
                self.recovery_count.saturating_add(1)
            } else {
                1
            };
            self.recovery_center = Some(observation.center);
            if self.recovery_count < 2 {
                return false;
            }
        }
        let elapsed = (time - self.last_good_time).max(1. / 120.);
        let measured = (
            wrapped_pixels(observation.center.0 as f64 - observation.projected.0) / elapsed,
            (observation.center.1 as f64 - observation.projected.1) / elapsed,
        );
        self.velocity = (
            self.velocity.0 * 0.65 + measured.0.clamp(-180., 180.) * 0.35,
            self.velocity.1 * 0.65 + measured.1.clamp(-180., 180.) * 0.35,
        );
        self.center = (
            observation.center.0.rem_euclid(gray.width),
            observation.center.1,
        );
        self.offsets = observation.offsets;
        self.compensation = compensation;
        self.last_good_time = time;
        self.last_gray = gray.clone();
        self.uncertain_since = None;
        self.recovery_center = None;
        self.recovery_count = 0;
        true
    }

    // Run only when the whole-patch gates fail. Immutable local appearance,
    // chromaticity, backward match, a majority vote, and two-dimensional spread
    // are separate requirements; a surviving strip/background is insufficient.
    fn part_consensus(
        &self,
        gray: &Gray,
        offsets: &[(f64, f64)],
        projected: (f64, f64),
        elapsed: f64,
        radius: i32,
        recovering: bool,
    ) -> Option<MotionObservation> {
        if self.parts.len() < 6 {
            return None;
        }
        let predicted = (
            (projected.0 + self.velocity.0 * elapsed).round() as i32,
            (projected.1 + self.velocity.1 * elapsed).round() as i32,
        );
        let mut matches = Vec::new();
        for part in &self.parts {
            let current_offsets: Vec<_> = part.indices.iter().map(|i| offsets[*i]).collect();
            let sampler = SampleGrid::new(&current_offsets);
            let Some(peak) = local_peak(gray, predicted, radius.min(12), &sampler, &part.template)
            else {
                continue;
            };
            if peak.score < if recovering { 0.88 } else { 0.82 }
                || peak.second > 0.65 && peak.score - peak.second < 0.08
                || color_distance(sampler.mean_color(gray, peak.x, peak.y), part.color) > 0.10
            {
                continue;
            }
            let Some(current) = normalized(sampler.patch(gray, peak.x, peak.y)) else {
                continue;
            };
            let previous_offsets: Vec<_> = part.indices.iter().map(|i| self.offsets[*i]).collect();
            let previous_sampler = SampleGrid::new(&previous_offsets);
            let Some(backward) =
                local_peak(&self.last_gray, self.center, 3, &previous_sampler, &current)
            else {
                continue;
            };
            if backward.score < 0.80
                || wrapped_pixels((backward.x - self.center.0) as f64).abs() > 1.5
                || (backward.y - self.center.1).abs() > 1
            {
                continue;
            }
            matches.push((peak, part.grid));
        }
        let required = (self.parts.len() * 55).div_ceil(100).max(4);
        let inliers = matches
            .iter()
            .map(|(seed, _)| {
                matches
                    .iter()
                    .filter(|(peak, _)| {
                        wrapped_pixels((peak.x - seed.x) as f64).hypot((peak.y - seed.y) as f64)
                            <= 2.25
                    })
                    .collect::<Vec<_>>()
            })
            .max_by_key(Vec::len)?;
        if inliers.len() < required {
            return None;
        }
        let min_x = inliers.iter().map(|(_, grid)| grid.0).min()?;
        let max_x = inliers.iter().map(|(_, grid)| grid.0).max()?;
        let min_y = inliers.iter().map(|(_, grid)| grid.1).min()?;
        let max_y = inliers.iter().map(|(_, grid)| grid.1).max()?;
        if min_x == max_x || min_y == max_y {
            return None;
        }
        let x = projected.0
            + median(
                inliers
                    .iter()
                    .map(|(peak, _)| wrapped_pixels(peak.x as f64 - projected.0))
                    .collect(),
            );
        let y = median(inliers.iter().map(|(peak, _)| peak.y as f64).collect());
        Some(MotionObservation {
            center: (x.round() as i32, y.round() as i32),
            offsets: offsets.to_vec(),
            projected,
            confidence: (inliers.iter().map(|(peak, _)| peak.score).sum::<f64>()
                / inliers.len() as f64)
                .clamp(0., 1.) as f32,
        })
    }

    fn miss(&mut self, time: f64, confidence: f32) {
        self.confidence = confidence;
        self.uncertain_since.get_or_insert(time);
        self.recovery_count = 0;
        self.recovery_center = None;
    }
}

#[derive(Clone, Debug)]
pub struct TrackingResult {
    pub keyframes: Vec<Keyframe>,
    /// Mean normalized cross-correlation, clamped to [0,1]. Not a probability of identity.
    pub confidence: f32,
    /// First failed source timestamp. Keys end before this point.
    pub lost_at: Option<f64>,
}

#[derive(Clone)]
struct Gray {
    width: i32,
    height: i32,
    pixels: Vec<f64>,
    colors: Option<Vec<[u8; 3]>>,
}
impl Gray {
    fn from_frame(frame: &RgbFrame) -> Self {
        Self {
            width: frame.width as i32,
            height: frame.height as i32,
            colors: None,
            pixels: frame
                .data
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
                .collect(),
        }
    }
    fn color_at(&self, x: i32, y: i32) -> [f64; 2] {
        let Some(colors) = &self.colors else {
            return [0.; 2];
        };
        let rgb =
            colors[(y.clamp(0, self.height - 1) * self.width + x.rem_euclid(self.width)) as usize];
        let total = (rgb[0] as f64 + rgb[1] as f64 + rgb[2] as f64).max(1.);
        [rgb[0] as f64 / total, rgb[1] as f64 / total]
    }
    fn at(&self, x: i32, y: i32) -> f64 {
        self.pixels[(y.clamp(0, self.height - 1) * self.width + x.rem_euclid(self.width)) as usize]
    }
    fn patch(&self, x: i32, y: i32) -> Vec<f64> {
        (-HALF_PATCH..=HALF_PATCH)
            .flat_map(|dy| (-HALF_PATCH..=HALF_PATCH).map(move |dx| self.at(x + dx, y + dy)))
            .collect()
    }
}

fn direction(yaw: f64, pitch: f64) -> DVec3 {
    let yaw = yaw.to_radians();
    let pitch = pitch.to_radians();
    DVec3::new(
        pitch.cos() * yaw.sin(),
        pitch.sin(),
        pitch.cos() * yaw.cos(),
    )
}
fn coordinates(direction: DVec3) -> (i32, i32) {
    (
        ((direction.x.atan2(direction.z) / TAU + 0.5) * WIDTH as f64).round() as i32,
        ((0.5 - direction.y.clamp(-1., 1.).asin() / PI) * HEIGHT as f64).round() as i32,
    )
}
fn direction_at(x: i32, y: i32) -> DVec3 {
    direction(
        (x as f64 / WIDTH as f64 - 0.5) * 360.,
        (0.5 - y as f64 / HEIGHT as f64) * 180.,
    )
}

fn normalized(mut patch: Vec<f64>) -> Option<Vec<f64>> {
    let mean = patch.iter().sum::<f64>() / patch.len() as f64;
    for value in &mut patch {
        *value -= mean;
    }
    let energy = patch.iter().map(|value| value * value).sum::<f64>();
    if energy / (patch.len() as f64) < 16. {
        return None;
    }
    let norm = energy.sqrt();
    for value in &mut patch {
        *value /= norm;
    }
    Some(patch)
}

fn correlation(gray: &Gray, x: i32, y: i32, template: &[f64]) -> f64 {
    let mut sum = 0.;
    let mut sum_squares = 0.;
    let mut dot = 0.;
    let mut index = 0;
    for dy in -HALF_PATCH..=HALF_PATCH {
        for dx in -HALF_PATCH..=HALF_PATCH {
            let value = gray.at(x + dx, y + dy);
            sum += value;
            sum_squares += value * value;
            dot += value * template[index];
            index += 1;
        }
    }
    let energy = sum_squares - sum * sum / index as f64;
    if energy / (index as f64) < 16. {
        return -1.;
    }
    // The template has zero mean and unit norm, so subtracting patch mean cancels in the dot product.
    dot / energy.sqrt()
}

fn find_patch(gray: &Gray, template: &[f64], previous: (i32, i32)) -> Option<(i32, i32, f64)> {
    find_patch_with(gray, previous, HALF_PATCH, |x, y| {
        correlation(gray, x, y, template)
    })
}

fn find_patch_with(
    gray: &Gray,
    previous: (i32, i32),
    half_height: i32,
    correlation: impl Fn(i32, i32) -> f64,
) -> Option<(i32, i32, f64)> {
    let (px, py) = previous;
    let mut candidates = Vec::new();
    for dy in (-48..=48).step_by(3) {
        for dx in (-72..=72).step_by(3) {
            let y = py + dy;
            if y < half_height || y >= gray.height - half_height {
                continue;
            }
            candidates.push((px + dx, y, correlation(px + dx, y)));
        }
    }
    let &(mut bx, mut by, mut best) = candidates.iter().max_by(|a, b| a.2.total_cmp(&b.2))?;
    for y in (by - 3)..=(by + 3) {
        for x in (bx - 3)..=(bx + 3) {
            if y < half_height || y >= gray.height - half_height {
                continue;
            }
            let score = correlation(x, y);
            if score > best {
                bx = x;
                by = y;
                best = score;
            }
        }
    }
    let second = candidates
        .iter()
        .filter(|(x, y, _)| (x - bx).abs() > 15 || (y - by).abs() > 15)
        .map(|c| c.2)
        .fold(-1., f64::max);
    // Low matches and repeated, indistinguishable patterns are explicit losses.
    if best < 0.52 || (second > 0.7 && best - second < 0.035) {
        None
    } else {
        Some((bx.rem_euclid(gray.width), by, best))
    }
}

/// Follow a patch selected at the current camera center. Keys use source timeline seconds.
pub fn track(
    project: &Project,
    start: f64,
    end: f64,
    initial_yaw: f64,
    initial_pitch: f64,
    progress: impl Fn(f32),
    cancel: &AtomicBool,
) -> Result<TrackingResult> {
    let initial = View {
        yaw: initial_yaw,
        pitch: initial_pitch,
        ..project.view_at(start)
    };
    track_from_view(project, start, end, initial, progress, cancel)
}

fn view_with_tracked_aim(
    project: &Project,
    start: f64,
    initial: View,
    time: f64,
    target: DVec3,
) -> View {
    let reference = project.view_at(start);
    let animated = project.view_at(time);
    let roll_delta = (animated.roll - reference.roll + 180.).rem_euclid(360.) - 180.;
    View {
        yaw: target.x.atan2(target.z).to_degrees(),
        pitch: target.y.clamp(-1., 1.).asin().to_degrees(),
        roll: (initial.roll + roll_delta + 180.).rem_euclid(360.) - 180.,
        fov: (animated.fov + initial.fov - reference.fov).clamp(10., 170.),
    }
}

/// Track from the view actually displayed to the user, including unsaved zoom/roll.
/// Existing zoom and roll animation is retained relative to this edited start view.
pub fn track_from_view(
    project: &Project,
    start: f64,
    end: f64,
    initial: View,
    progress: impl Fn(f32),
    cancel: &AtomicBool,
) -> Result<TrackingResult> {
    if cancel.load(Ordering::Acquire) {
        bail!("Tracking cancelled");
    }
    let source = project
        .source
        .as_ref()
        .context("Open a source before tracking")?;
    if ![
        start,
        end,
        initial.yaw,
        initial.pitch,
        initial.roll,
        initial.fov,
    ]
    .iter()
    .all(|v| v.is_finite())
        || start < 0.
        || end <= start
        || end > source.duration + 0.05
        || initial.pitch.abs() > 90.
        || !(10.0..=170.).contains(&initial.fov)
    {
        bail!("Invalid tracking range");
    }
    let motion = if project.needs_stabilization() {
        Some(
            telemetry::inspect(&source.path)
                .context("Tracking with stabilization requires readable IMU telemetry")?,
        )
    } else {
        None
    };
    let compensate = |time: f64| {
        render::stabilization_rotation_at(
            project,
            time,
            motion
                .as_ref()
                .map(|m| m.frame_orientation_at_fps(time, source.fps, project.imu_offset_seconds))
                .unwrap_or(glam::DQuat::IDENTITY),
        )
    };
    let mut decoder = FrameDecoder::new(source, start, TRACK_FPS, HEIGHT)?;
    let first = decoder
        .next_frame()?
        .context("No frame at tracking start")?;
    if cancel.load(Ordering::Acquire) {
        bail!("Tracking cancelled");
    }
    let gray = Gray::from_frame(&render::equirectangular(&first, project, WIDTH, HEIGHT));
    let mut center = coordinates(compensate(start) * direction(initial.yaw, initial.pitch));
    center.0 = center.0.rem_euclid(WIDTH as i32);
    if center.1 < HALF_PATCH || center.1 >= HEIGHT as i32 - HALF_PATCH {
        bail!("Tracking target is too close to a panorama pole; pitch toward the equator");
    }
    let Some(template) = normalized(gray.patch(center.0, center.1)) else {
        return Ok(TrackingResult {
            keyframes: vec![],
            confidence: 0.,
            lost_at: Some(start),
        });
    };
    let mut result = TrackingResult {
        keyframes: vec![Keyframe {
            smooth_follow: false,
            time: start,
            view: initial,
        }],
        confidence: 0.,
        lost_at: None,
    };
    let count = ((end - start) * TRACK_FPS).ceil() as usize;
    let mut total_confidence = 0.;
    progress(0.);
    for index in 1..count {
        if cancel.load(Ordering::Acquire) {
            bail!("Tracking cancelled");
        }
        let time = start + index as f64 / TRACK_FPS;
        if time > end {
            break;
        }
        let Some(frame) = decoder.next_frame()? else {
            result.lost_at = Some(time);
            break;
        };
        let gray = Gray::from_frame(&render::equirectangular(&frame, project, WIDTH, HEIGHT));
        let Some((x, y, score)) = find_patch(&gray, &template, center) else {
            result.lost_at = Some(time);
            break;
        };
        center = (x, y);
        let target = compensate(time).inverse() * direction_at(x, y);
        let view = view_with_tracked_aim(project, start, initial, time, target);
        result.keyframes.push(Keyframe::new(time, view));
        total_confidence += score;
        progress(index as f32 / count.max(1) as f32);
    }
    result.confidence = (total_confidence / result.keyframes.len().saturating_sub(1).max(1) as f64)
        .clamp(0., 1.) as f32;
    if cancel.load(Ordering::Acquire) {
        bail!("Tracking cancelled");
    }
    // The selected range must remain tracked through its endpoint. Without this
    // boundary key, an old future key pulls the camera back during the final
    // partial sample interval when the caller merges this path into the project.
    // Never extend a path beyond a reported loss or claim a new detection here.
    if result.lost_at.is_none()
        && let Some(last) = result.keyframes.last()
    {
        let endpoint = end.min(source.duration);
        if endpoint > last.time + 1e-9 {
            let aim = direction(last.view.yaw, last.view.pitch);
            result.keyframes.push(Keyframe {
                smooth_follow: false,
                time: endpoint,
                view: view_with_tracked_aim(project, start, initial, endpoint, aim),
            });
        }
    }
    progress(1.);
    Ok(result)
}

/// Pick the strongest local contrast/color region, then follow it with the same loss-aware tracker.
/// This is a saliency heuristic, not semantic person or object recognition.
pub fn auto_frame(
    project: &Project,
    start: f64,
    end: f64,
    progress: impl Fn(f32),
    cancel: &AtomicBool,
) -> Result<TrackingResult> {
    auto_frame_from_view(
        project,
        start,
        end,
        project.view_at(start),
        progress,
        cancel,
    )
}

/// Automatic target selection with the displayed zoom/roll retained as the anchor.
pub fn auto_frame_from_view(
    project: &Project,
    start: f64,
    end: f64,
    initial: View,
    progress: impl Fn(f32),
    cancel: &AtomicBool,
) -> Result<TrackingResult> {
    if cancel.load(Ordering::Acquire) {
        bail!("Tracking cancelled");
    }
    let source = project
        .source
        .as_ref()
        .context("Open a source before auto framing")?;
    let image = media::decode_frame(source, start, HEIGHT)?;
    let panorama = render::equirectangular(&image, project, WIDTH, HEIGHT);
    let gray = Gray::from_frame(&panorama);
    let mut best = (WIDTH as i32 / 2, HEIGHT as i32 / 2, 0.);
    for y in (60..(HEIGHT as i32 - 60)).step_by(8) {
        for x in (0..WIDTH as i32).step_by(8) {
            let mut contrast = 0.;
            let mut saturation = 0.;
            for dy in (-12..=12).step_by(4) {
                for dx in (-12..=12).step_by(4) {
                    contrast += (gray.at(x + dx + 1, y + dy) - gray.at(x + dx - 1, y + dy)).abs()
                        + (gray.at(x + dx, y + dy + 1) - gray.at(x + dx, y + dy - 1)).abs();
                    let index = (((y + dy) * WIDTH as i32 + (x + dx).rem_euclid(WIDTH as i32)) * 3)
                        as usize;
                    let pixel = &panorama.data[index..index + 3];
                    saturation +=
                        (pixel.iter().max().unwrap() - pixel.iter().min().unwrap()) as f64;
                }
            }
            let equator_weight =
                1. - 0.35 * ((y as f64 - HEIGHT as f64 / 2.) / (HEIGHT as f64 / 2.)).abs();
            let score = (contrast + 0.12 * saturation) * equator_weight;
            if score > best.2 {
                best = (x, y, score);
            }
        }
    }
    let raw_direction = direction_at(best.0, best.1);
    let sensor = if project.needs_stabilization() {
        Some(
            telemetry::inspect(&source.path)
                .context("Auto framing with stabilization requires IMU telemetry")?,
        )
    } else {
        None
    };
    let compensation = render::stabilization_rotation_at(
        project,
        start,
        sensor
            .as_ref()
            .map(|m| m.frame_orientation_at_fps(start, source.fps, project.imu_offset_seconds))
            .unwrap_or(glam::DQuat::IDENTITY),
    );
    let target = compensation.inverse() * raw_direction;
    track_from_view(
        project,
        start,
        end,
        View {
            yaw: target.x.atan2(target.z).to_degrees(),
            pitch: target.y.clamp(-1., 1.).asin().to_degrees(),
            ..initial
        },
        progress,
        cancel,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matching_follows_texture_across_longitude_wrap() {
        let width = 240;
        let height = 60;
        let pixels = (0..width * height)
            .map(|i| {
                let i = i as u64;
                ((i * 7919 + i * i * 13) % 251) as f64
            })
            .collect::<Vec<_>>();
        let first = Gray {
            colors: None,
            width,
            height,
            pixels,
        };
        let template = normalized(first.patch(237, 30)).unwrap();
        let mut second = Gray {
            colors: None,
            width,
            height,
            pixels: vec![0.; (width * height) as usize],
        };
        for y in 0..height {
            for x in 0..width {
                second.pixels[(y * width + x) as usize] = first.at(x - 6, y - 3);
            }
        }
        let (x, y, score) = find_patch(&second, &template, (237, 30)).unwrap();
        assert_eq!((x, y), (3, 33));
        assert!(score > 0.999);
    }
    #[test]
    fn featureless_patch_has_no_invented_match() {
        assert!(normalized(vec![100.; 625]).is_none());
    }
}
