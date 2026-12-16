//! Bounded random-access reader for Insta360's trailer, independent of the video decoder.
//!
//! Format and motion conventions are adapted from GyroView (MIT), Copyright (c) 2026 Bubo².
//! Permission is hereby granted, free of charge, to any person obtaining a copy of this
//! software and associated documentation files (the "Software"), to deal in the Software
//! without restriction, including without limitation the rights to use, copy, modify,
//! merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//! permit persons to whom the Software is furnished to do so, subject to the following
//! conditions: The above copyright notice and this permission notice shall be included
//! in all copies or substantial portions of the Software.
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
//! INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
//! PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
//! HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//! CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
//! OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

use crate::model::{Calibration, CameraModel, LensCalibration, LensGuard, MeiProjection};
use anyhow::{Context, Result, bail, ensure};
use glam::{DQuat, DVec3, EulerRot};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

const MAGIC: &[u8; 32] = b"8db42d694ccc418790edff439fe026bf";
const FOOTER_SIZE: u64 = 72;
const HEADER_SIZE: u64 = 6;
const MAX_INDEX_BYTES: usize = 65_536;
const MAX_INFO_BYTES: usize = 4 * 1024 * 1024;
const MAX_RECORDS: usize = 1024;
const MAX_IMU_SAMPLES: usize = 4_000_000;
const MAX_EXPOSURES: usize = 1_000_000;
const MAX_OPTICAL_PROFILE_BYTES: usize = 65_536;
const MAX_OPTICAL_PROFILES: usize = 32;
const GRAVITY: f64 = 9.80665;

#[derive(Clone, Copy, Debug, Default)]
pub struct ImuSample {
    /// Seconds relative to the first captured video frame, including measured gyro offset.
    pub timestamp: f64,
    /// Sensor-frame radians per second, before the camera-specific body-axis transform.
    pub gyro: [f64; 3],
    /// Sensor-frame specific force in metres per second squared (rest is opposite gravity).
    pub accel: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct Exposure {
    /// Frame capture time relative to the first video frame; does not include gyro offset.
    pub timestamp: f64,
    pub duration: f64,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct SensorWindow {
    pub sensor_width: u32,
    pub sensor_height: u32,
    pub crop_width: u32,
    pub crop_height: u32,
    pub offset_x: u32,
    pub offset_y: u32,
}

/// Raw file-local field-145 data, not a selected or independently measured calibration.
#[derive(Clone, Debug, serde::Serialize)]
pub struct EmbeddedOpticalProfile {
    /// Exact metadata label. Unknown labels are preserved without accessory inference.
    pub name: String,
    /// Ascending c0..c5. Orbis interprets their input as degrees and output as sensor mm;
    /// these are NOT normalized-image radial coefficients used by `LensCalibration`.
    pub polynomial: Option<[f64; 6]>,
    pub full_fov_degrees: Option<f64>,
}

/// Provenance is separate from successful byte decoding: parsing is not device validation.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Provenance {
    pub footer_version: Option<u32>,
    pub indexed_trailer: bool,
    pub model_name: Option<String>,
    pub firmware: Option<String>,
    pub raw_gyro: Option<bool>,
    pub gyro_layout_declared: bool,
    pub sensor_ranges_declared: bool,
    pub capture_clock_declared: bool,
    pub measured_gyro_offset: bool,
    pub sensor_window: Option<SensorWindow>,
    /// True for Stream10First, false for Stream00First. Unknown enums remain unknown.
    pub video_track_rear_first: Option<bool>,
    /// Metadata field establishing the hint: 80, or fallback stream-type field 131.
    pub video_track_order_source: Option<u32>,
    /// Field 68, preserved independently from encoded factory lens-family IDs.
    pub offset_state_raw: Option<u32>,
    /// Field 104; a detection hint, not proof which physical accessory was installed.
    pub guard_detected_type_raw: Option<u32>,
    /// Field 145 named file-local curves/FOVs. Only applied on explicit cover selection.
    pub embedded_optical_profiles: Option<Vec<EmbeddedOpticalProfile>>,
    pub exposure_clock_usable: bool,
    pub exposure_first_frame_index: Option<usize>,
    pub exposure_median_interval_seconds: Option<f64>,
    /// Filter initialization evidence; successful estimation is not independent sensor validation.
    pub initial_gravity_usable: bool,
    pub initial_gravity_window_seconds: Option<f64>,
    pub initial_gravity_magnitude_g: Option<f64>,
    pub initial_gravity_dispersion_g: Option<f64>,
    /// Axis mapping has evidence in upstream; this repository still needs real-file validation.
    pub imu_frame_verified_upstream: bool,
    /// Suitable for the implemented filter without a missing clock, scale or axis assumption.
    pub orientation_usable: bool,
    /// Preserves current/original strings, including unsupported calibration versions.
    pub calibration_strings: BTreeMap<u32, String>,
}

#[derive(Clone, Debug, Default)]
pub struct Telemetry {
    pub camera: CameraModel,
    pub samples: Vec<ImuSample>,
    pub warnings: Vec<String>,
    pub calibration: Option<Calibration>,
    /// Explicit alternatives; discovering a newer optical model never changes selection.
    pub calibration_alternatives: Vec<Calibration>,
    pub exposures: Vec<Exposure>,
    pub provenance: Provenance,
    orientations: Vec<(f64, DQuat)>,
    exposure_frame_clock: Option<ExposureFrameClock>,
}

#[derive(Clone, Copy, Debug)]
struct ExposureFrameClock {
    first_index: usize,
    interval: f64,
    entries: usize,
}

impl Telemetry {
    /// Camera-body (x right, y down, z lens 0) to world (y down) orientation.
    /// Interpolates between valid readings, holds at the endpoints, and never extrapolates.
    pub fn orientation_at(&self, seconds: f64) -> DQuat {
        if self.orientations.is_empty() || !seconds.is_finite() {
            return DQuat::IDENTITY;
        }
        let after = self
            .orientations
            .partition_point(|(time, _)| *time <= seconds);
        if after == 0 {
            return self.orientations[0].1;
        }
        if after == self.orientations.len() {
            return self.orientations[after - 1].1;
        }
        let (ta, a) = self.orientations[after - 1];
        let (tb, b) = self.orientations[after];
        a.slerp(b, ((seconds - ta) / (tb - ta)).clamp(0., 1.))
            .normalize()
    }

    /// Approximate legacy lookup by nearby capture timestamps. Capture clocks can drift from
    /// track PTS, so CFR sources should use `frame_orientation_at_fps` instead.
    pub fn frame_orientation_at(&self, seconds: f64) -> DQuat {
        let index = self
            .exposures
            .partition_point(|entry| entry.timestamp <= seconds + 0.001);
        let shutter = index
            .checked_sub(1)
            .and_then(|i| self.exposures.get(i))
            .filter(|entry| (entry.timestamp - seconds).abs() <= 0.01)
            .map_or(0., |entry| entry.duration * 0.5);
        self.orientation_at(seconds + shutter)
    }

    /// Map a CFR video's original frame index into its validated exposure table. Returns
    /// capture timestamp plus half its shutter, not the capture entry nearest a late PTS.
    /// Missing/damaged/nonuniform tables, incompatible FPS and out-of-table requests fall
    /// back to PTS without extrapolation. The caller must establish the coded track is CFR;
    /// a scalar FPS alone cannot distinguish a VFR track from an irregular query time.
    pub fn frame_capture_time_at(&self, frame_pts: f64, native_fps: f64) -> f64 {
        let Some(clock) = self.exposure_frame_clock else {
            return frame_pts;
        };
        if !frame_pts.is_finite()
            || frame_pts < 0.
            || !native_fps.is_finite()
            || native_fps <= 0.
            || self.exposures.len() != clock.entries
            || (native_fps * clock.interval - 1.).abs() > 0.02
        {
            return frame_pts;
        }
        let frame = (frame_pts * native_fps).round();
        if !frame.is_finite() || frame < 0. || frame >= usize::MAX as f64 {
            return frame_pts;
        }
        let Some(index) = clock.first_index.checked_add(frame as usize) else {
            return frame_pts;
        };
        let Some(exposure) = self.exposures.get(index) else {
            return frame_pts;
        };
        exposure.timestamp + exposure.duration * 0.5
    }

    /// Manual IMU offset shifts the final query, never frame-index/exposure lookup.
    /// `native_fps` is the original video FPS, not its preview or export sampling rate.
    pub fn frame_orientation_at_fps(
        &self,
        frame_pts: f64,
        native_fps: f64,
        offset_seconds: f64,
    ) -> DQuat {
        self.orientation_at(self.frame_capture_time_at(frame_pts, native_fps) + offset_seconds)
    }

    fn prepare_exposure_clock(&mut self, intact: bool, reported_fps: Option<f64>) {
        self.exposure_frame_clock = None;
        self.provenance.exposure_clock_usable = false;
        self.provenance.exposure_first_frame_index = None;
        self.provenance.exposure_median_interval_seconds = None;
        let candidate = (|| -> Result<ExposureFrameClock> {
            ensure!(
                self.provenance.capture_clock_declared,
                "first-frame capture anchor missing"
            );
            ensure!(
                intact,
                "exposure record missing, truncated or containing rejected entries"
            );
            ensure!(
                self.exposures.len() >= 3,
                "fewer than three exposure entries"
            );
            let mut intervals = self
                .exposures
                .windows(2)
                .map(|w| w[1].timestamp - w[0].timestamp)
                .collect::<Vec<_>>();
            ensure!(
                intervals.iter().all(|v| v.is_finite() && *v > 0.),
                "nonmonotonic exposure timestamps"
            );
            intervals.sort_by(f64::total_cmp);
            let median = intervals[intervals.len() / 2];
            ensure!(
                (1. / 1000. ..=1.).contains(&median),
                "unsupported exposure cadence"
            );
            self.provenance.exposure_median_interval_seconds = Some(median);
            ensure!(
                intervals.iter().all(|v| (*v / median - 1.).abs() <= 0.02),
                "variable exposure cadence or missing frames; CFR indexing is unsafe"
            );
            let fps = reported_fps.context("nominal source frame rate missing from metadata")?;
            ensure!(
                fps.is_finite() && fps > 0. && (fps * median - 1.).abs() <= 0.02,
                "exposure cadence disagrees with nominal video frame rate"
            );
            let after = self.exposures.partition_point(|entry| entry.timestamp < 0.);
            let mut first = after.min(self.exposures.len() - 1);
            if after > 0
                && self.exposures[after - 1].timestamp.abs() < self.exposures[first].timestamp.abs()
            {
                first = after - 1;
            }
            ensure!(
                self.exposures[first].timestamp.abs() <= median * 0.5,
                "no exposure lies near the first-frame capture anchor"
            );
            Ok(ExposureFrameClock {
                first_index: first,
                interval: median,
                entries: self.exposures.len(),
            })
        })();
        match candidate {
            Ok(clock) => {
                self.provenance.exposure_clock_usable = true;
                self.provenance.exposure_first_frame_index = Some(clock.first_index);
                self.exposure_frame_clock = Some(clock);
            }
            Err(error) => self.warnings.push(format!("Frame capture clock falls back to video PTS: {error}. VFR or out-of-table frames are not extrapolated.")),
        }
    }

    fn integrate(&mut self) {
        if self.samples.is_empty() {
            return;
        }
        let mapped = |v: [f64; 3]| body_vector(self.camera, DVec3::from_array(v));
        let first = self.samples[0].timestamp;
        let bias = estimate_bias(&self.samples, self.camera);
        let gravity = initial_force_estimate(&self.samples, self.camera, bias);
        let gravity_down = gravity
            .as_ref()
            .filter(|v| v.dispersion <= 0.2 * GRAVITY)
            .and_then(|v| measured_down(v.force));
        self.provenance.initial_gravity_usable = gravity_down.is_some();
        self.provenance.initial_gravity_window_seconds = gravity.as_ref().map(|v| v.seconds);
        self.provenance.initial_gravity_magnitude_g =
            gravity.as_ref().map(|v| v.force.length() / GRAVITY);
        self.provenance.initial_gravity_dispersion_g =
            gravity.as_ref().map(|v| v.dispersion / GRAVITY);
        let mut orientation = gravity_down.map_or(DQuat::IDENTITY, |down| {
            DQuat::from_rotation_arc(down, DVec3::Y)
        });
        if gravity_down.is_none() {
            self.warnings.push("Initial gravity estimate is unavailable, outside 0.9–1.1 g or has excessive force variation; initial leveling uses identity until filtered gravity becomes reliable.".into());
        }
        // Filter force vectors, not their magnitudes. All bins share a gyro-transported
        // reference frame, so filtering does not turn camera rotation into tilt lag.
        let mut force_filter = ForceFilter::new(
            gravity.map_or_else(|| mapped(self.samples[0].accel), |v| v.force),
            gravity_down.is_some(),
        );
        let mut gap_count = 0;
        self.orientations.reserve(self.samples.len());
        self.orientations.push((first, orientation));
        for pair in self.samples.windows(2) {
            let dt = pair[1].timestamp - pair[0].timestamp;
            // Missing angular motion cannot be reconstructed: hold, don't integrate a guessed
            // rate through the gap. Gravity correction can recover tilt after readings resume.
            if dt > 0.05 {
                gap_count += 1;
                force_filter = ForceFilter::new(mapped(pair[1].accel), false);
            } else {
                let rate = mapped(pair[0].gyro) - bias;
                let delta = DQuat::from_scaled_axis(rate * dt);
                let filtered_force =
                    force_filter.advance(mapped(pair[0].accel), mapped(pair[1].accel), rate, dt);
                let predicted = (orientation * delta).normalize();
                let correction = filtered_force
                    .and_then(measured_down)
                    .map_or(DVec3::ZERO, |down| {
                        down.cross(predicted.conjugate() * DVec3::Y)
                    });
                orientation =
                    (predicted * DQuat::from_scaled_axis(correction * (0.2 * dt))).normalize();
            }
            self.orientations.push((pair[1].timestamp, orientation));
        }
        if gap_count > 0 {
            self.provenance.orientation_usable = false;
            self.warnings.push(format!("{gap_count} IMU gaps exceed 50 ms; orientation holds through gaps and cannot recover their missing rotation."));
        }
    }
}

pub fn inspect(path: &Path) -> Result<Telemetry> {
    let file =
        File::open(path).with_context(|| format!("Open telemetry source {}", path.display()))?;
    let size = file.metadata()?.len();
    inspect_reader(&mut BufReader::with_capacity(65_536, file), size)
}

#[derive(Clone, Copy, Debug)]
struct Record {
    id: u8,
    format: u8,
    start: u64,
    size: u32,
}

fn inspect_reader<R: Read + Seek>(reader: &mut R, size: u64) -> Result<Telemetry> {
    let mut result = Telemetry::default();
    if size < FOOTER_SIZE {
        result.warnings.push(
            "No Insta360 trailer; gyro stabilization and embedded calibration are unavailable."
                .into(),
        );
        return Ok(result);
    }
    let footer = read_at(reader, size - FOOTER_SIZE, FOOTER_SIZE as usize)?;
    if &footer[40..] != MAGIC {
        result.warnings.push("No Insta360 trailer magic; this may be an ordinary video or the other lens of a split-file recording.".into());
        return Ok(result);
    }
    let trailer_size = u32_at(&footer, 32) as u64;
    let version = u32_at(&footer, 36);
    ensure!(
        version == 3,
        "Unsupported Insta360 trailer version {version}; supported version is 3"
    );
    ensure!(
        (FOOTER_SIZE + HEADER_SIZE..=size).contains(&trailer_size),
        "Invalid Insta360 trailer size {trailer_size} for {size}-byte file"
    );
    result.provenance.footer_version = Some(version);
    let start = size - trailer_size;
    let records = locate_records(reader, start, size - FOOTER_SIZE, &mut result.provenance)?;
    let info = match records.iter().find(|record| record.id == 1) {
        Some(record) => {
            ensure!(
                record.format == 1,
                "Unsupported Insta360 info encoding {}; expected protobuf format 1",
                record.format
            );
            ensure!(
                record.size as usize <= MAX_INFO_BYTES,
                "Insta360 info record exceeds 4 MiB limit"
            );
            parse_info(&read_at(reader, record.start, record.size as usize)?)?
        }
        None => {
            result.warnings.push(
                "Info record missing; camera, capture clock and calibration are unknown.".into(),
            );
            Info::default()
        }
    };
    result.camera = match info.model.as_deref().map(str::trim) {
        Some("Insta360 X3" | "X3") => CameraModel::X3,
        Some("Insta360 X4" | "X4") => CameraModel::X4,
        Some("Insta360 X5" | "X5") => CameraModel::X5,
        _ => CameraModel::Unknown,
    };
    result.provenance.model_name = info.model.clone();
    result.provenance.firmware = info.firmware.clone();
    result.provenance.calibration_strings = info.calibrations.clone();
    result.provenance.imu_frame_verified_upstream =
        matches!(result.camera, CameraModel::X3 | CameraModel::X5);
    result.provenance.gyro_layout_declared = info.raw.is_some();
    result.provenance.capture_clock_declared = info.first_frame.is_some();
    result.provenance.measured_gyro_offset = info.gyro_offset.is_some();
    result.provenance.sensor_window = info.window;
    result.provenance.video_track_rear_first = info.video_track_rear_first;
    result.provenance.video_track_order_source = info.video_track_order_source;
    result.provenance.offset_state_raw = info.offset_state_raw;
    result.provenance.guard_detected_type_raw = info.guard_detected_type_raw;
    result.provenance.embedded_optical_profiles = info.embedded_optical_profiles.clone();
    result.warnings.extend(info.warnings.iter().cloned());
    if let Some(text) = info.calibrations.get(&5) {
        match legacy_calibration(text, result.camera, info.window) {
            Ok(calibration) => result.calibration = Some(calibration),
            Err(error) => result.warnings.push(format!(
                "Embedded legacy lens calibration rejected: {error}"
            )),
        }
    }
    let mut v3_strings = Vec::new();
    for field in [54, 56] {
        let Some(text) = info.calibrations.get(&field) else {
            continue;
        };
        if v3_strings.contains(&text) {
            continue;
        }
        v3_strings.push(text);
        match v3_calibration(text, result.camera, info.window) {
            Ok(mut calibration) => {
                if field == 56 {
                    calibration.name.push_str(" (original)");
                }
                result.calibration_alternatives.push(calibration);
            }
            Err(error) => result.warnings.push(format!(
                "Embedded V3 lens candidate (field {field}) rejected: {error}"
            )),
        }
    }
    if !result.calibration_alternatives.is_empty() {
        result.warnings.push("Embedded V3 Mei calibration is available as an explicit alternative. Lens translations, crop interpretation, physically installed guard and visual accuracy remain unverified; the selected profile was not changed.".into());
    }
    if result.calibration.is_none() && info.calibrations.keys().any(|key| matches!(key, 53 | 111)) {
        result.warnings.push("Embedded V2/V6 lens strings are preserved in telemetry provenance; these models are not imported by this parser.".into());
    }
    if result.calibration.is_some() {
        result.warnings.push("Imported embedded V1 lens calibration. Known lens IDs establish its encoded accessory baseline, not proof of the physically installed cover; stitch accuracy still requires validation.".into());
        if result
            .calibration
            .as_ref()
            .is_some_and(|calibration| calibration.name.contains("centered crop hypothesis"))
        {
            result.warnings.push("X4 rectangular sensor calibration uses a centered square crop inferred from field 27 sensor/crop dimensions. Zero crop offsets do not establish this mapping; stitch scale and lens centers require visual validation.".into());
        }
    }
    let mut unknown_types = Vec::new();
    for calibration in result
        .calibration
        .iter()
        .chain(result.calibration_alternatives.iter())
    {
        if crate::optics::recorded_guard(calibration.camera, calibration.lens_type).is_none()
            && !unknown_types.contains(&calibration.lens_type)
        {
            unknown_types.push(calibration.lens_type);
            result.warnings.push(format!("Encoded guard baseline is unknown for {:?} lens type {:?}; generic guard conversion requires a known family or measured profile.", calibration.camera, calibration.lens_type));
        }
    }
    let Some(gyro) = records.iter().find(|record| record.id == 3) else {
        result
            .warnings
            .push("No gyro record; stabilization is unavailable.".into());
        return Ok(result);
    };
    ensure!(
        gyro.format == 0,
        "Unsupported gyro record encoding {}",
        gyro.format
    );
    let raw = match info.raw {
        Some(raw) => raw,
        None => {
            let probe = read_at(reader, gyro.start, (gyro.size as usize).min(56 * 32))?;
            let raw = infer_layout(&probe)?;
            result.warnings.push(format!(
                "Gyro layout was inferred as {} from timestamps; metadata did not declare it.",
                if raw { "20-byte raw" } else { "56-byte float" }
            ));
            raw
        }
    };
    result.provenance.raw_gyro = Some(raw);
    let acc_range = info.acc_range.unwrap_or(16.);
    let gyro_range = info.gyro_range.unwrap_or(2000.);
    result.provenance.sensor_ranges_declared =
        !raw || (info.acc_range.is_some() && info.gyro_range.is_some());
    if raw && !result.provenance.sensor_ranges_declared {
        result.warnings.push("Raw sensor range metadata is missing; assumed 16 g and/or 2000 deg/s. Stabilization scale needs verification.".into());
    }
    let unit = if raw { 1e6 } else { 1e3 };
    let sample_size = if raw { 20 } else { 56 };
    let count = gyro.size as usize / sample_size;
    ensure!(
        count <= MAX_IMU_SAMPLES,
        "Gyro record has {count} samples; current safety limit is {MAX_IMU_SAMPLES}"
    );
    if !(gyro.size as usize).is_multiple_of(sample_size) {
        result.warnings.push(format!(
            "Gyro record ends with {} incomplete bytes; ignored.",
            gyro.size as usize % sample_size
        ));
    }
    // Iterate directly over bounded chunks; neither the video nor the whole trailer is loaded.
    let mut clock_origin = info.first_frame;
    let mut rejected = 0;
    let mut unwritten = 0;
    let offset = info.gyro_offset.unwrap_or(0.);
    visit_samples(reader, *gyro, sample_size, count, |bytes| {
        if bytes.iter().all(|b| *b == 0) {
            unwritten += 1;
            return Ok(());
        }
        let stamp = u64_at(bytes, 0);
        let origin = clock_origin.unwrap_or(stamp);
        // Subtract as integers before conversion so a long-running camera clock loses no bits.
        let timestamp = clock_difference(stamp, origin) / unit - offset;
        let mut accel = [0.; 3];
        let mut angular = [0.; 3];
        for axis in 0..3 {
            if raw {
                accel[axis] =
                    (u16_at(bytes, 8 + axis * 2) as f64 - 32768.) * acc_range / 32768. * GRAVITY;
                angular[axis] = ((u16_at(bytes, 14 + axis * 2) as f64 - 32768.) * gyro_range
                    / 32768.)
                    .to_radians();
            } else {
                accel[axis] = f64_at(bytes, 8 + axis * 8) * GRAVITY;
                angular[axis] = f64_at(bytes, 32 + axis * 8);
            }
        }
        if !timestamp.is_finite()
            || timestamp.abs() > 7. * 24. * 3600.
            || !accel
                .iter()
                .all(|v| v.is_finite() && v.abs() <= 64. * GRAVITY)
            || !angular.iter().all(|v| v.is_finite() && v.abs() <= 100.)
            || result
                .samples
                .last()
                .is_some_and(|last| last.timestamp >= timestamp)
        {
            rejected += 1;
            return Ok(());
        }
        clock_origin.get_or_insert(stamp);
        result.samples.push(ImuSample {
            timestamp,
            gyro: angular,
            accel,
        });
        Ok(())
    })?;
    if unwritten > 0 {
        result
            .warnings
            .push(format!("Ignored {unwritten} unwritten zero IMU slots."));
    }
    if rejected > 0 {
        result.warnings.push(format!("Rejected {rejected} nonfinite, implausible or nonmonotonic IMU samples; timestamps were not silently repaired."));
    }
    if !result.provenance.capture_clock_declared {
        result.warnings.push("First-frame capture timestamp is missing; IMU time zero uses its first sample and needs manual video synchronization.".into());
    }
    if !result.provenance.imu_frame_verified_upstream {
        result.warnings.push(if result.camera == CameraModel::X4 {
            "X4 IMU axes provisionally use X3/X5's (x,z,-y) mapping; ordinary X4 motion has not been verified."
        } else { "Unknown camera IMU frame assumes aligned axes; orientation is unverified." }.into());
    }
    let mut exposure_record_intact = false;
    if let (Some(exposure), Some(origin)) = (records.iter().find(|r| r.id == 4), clock_origin) {
        ensure!(
            exposure.format == 0,
            "Unsupported exposure encoding {}",
            exposure.format
        );
        let count = exposure.size as usize / 16;
        ensure!(
            count <= MAX_EXPOSURES,
            "Exposure record exceeds {MAX_EXPOSURES} entries"
        );
        let mut invalid = 0;
        visit_samples(reader, *exposure, 16, count, |bytes| {
            let timestamp = clock_difference(u64_at(bytes, 0), origin) / unit;
            let duration = f64_at(bytes, 8);
            if !duration.is_finite()
                || !(0.0..=60.).contains(&duration)
                || timestamp.abs() > 7. * 24. * 3600.
                || result
                    .exposures
                    .last()
                    .is_some_and(|last| last.timestamp >= timestamp)
            {
                invalid += 1;
            } else {
                result.exposures.push(Exposure {
                    timestamp,
                    duration,
                });
            }
            Ok(())
        })?;
        if invalid > 0 || exposure.size % 16 != 0 {
            result.warnings.push(format!(
                "Exposure record had {invalid} invalid entries and {} trailing bytes.",
                exposure.size % 16
            ));
        }
        exposure_record_intact = invalid == 0 && exposure.size % 16 == 0;
    }
    result.prepare_exposure_clock(exposure_record_intact, info.frame_rate);
    result.provenance.orientation_usable = result.samples.len() >= 2
        && result.provenance.imu_frame_verified_upstream
        && result.provenance.capture_clock_declared
        && result.provenance.sensor_ranges_declared;
    result.warnings.push("Orientation uses gyro integration and acceleration-gated Mahony tilt correction; yaw drift, rolling-shutter correction and proprietary FlowState are not implemented. Capture clock assumes the first decoded video frame is at time zero.".into());
    if result.samples.len() < 2 {
        result
            .warnings
            .push("Fewer than two valid IMU samples; no motion can be integrated.".into());
    }
    result.integrate();
    Ok(result)
}

fn locate_records<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
    provenance: &mut Provenance,
) -> Result<Vec<Record>> {
    let last = parse_header(
        &read_at(reader, end - HEADER_SIZE, HEADER_SIZE as usize)?,
        end,
        start,
    )?;
    let mut records = Vec::new();
    if last.id == 0 {
        provenance.indexed_trailer = true;
        ensure!(
            last.format == 0,
            "Unsupported index encoding {}",
            last.format
        );
        ensure!(
            last.size as usize <= MAX_INDEX_BYTES,
            "Trailer index exceeds 64 KiB safety limit"
        );
        ensure!(
            last.size > 0 && last.size % 10 == 0,
            "Trailer index size {} is not a nonzero multiple of 10",
            last.size
        );
        let index = read_at(reader, last.start, last.size as usize)?;
        for slot in index.as_chunks::<10>().0 {
            let size = u32_at(slot, 2);
            if size == 0 {
                continue;
            }
            ensure!(
                slot[0] != 0,
                "Nonempty index slot uses reserved record id 0"
            );
            let absolute = start
                .checked_add(u32_at(slot, 6) as u64)
                .context("Index offset overflow")?;
            let payload_end = absolute
                .checked_add(size as u64)
                .context("Index payload overflow")?;
            ensure!(
                payload_end <= last.start,
                "Index record {} range {absolute}+{size} reaches outside trailer payload",
                slot[0]
            );
            records.push(Record {
                id: slot[0],
                format: slot[1],
                start: absolute,
                size,
            });
        }
    } else {
        let mut cursor = end;
        while cursor > start {
            ensure!(
                records.len() < MAX_RECORDS,
                "Trailer exceeds {MAX_RECORDS} records"
            );
            ensure!(
                cursor - start >= HEADER_SIZE,
                "Truncated trailer record header"
            );
            let header = read_at(reader, cursor - HEADER_SIZE, HEADER_SIZE as usize)?;
            let record = parse_header(&header, cursor, start)?;
            cursor = record.start;
            records.push(record);
        }
    }
    records.sort_by_key(|record| record.start);
    let mut ids = [false; 256];
    for (i, record) in records.iter().enumerate() {
        ensure!(
            !ids[record.id as usize],
            "Duplicate Insta360 record id {}",
            record.id
        );
        ids[record.id as usize] = true;
        if i > 0 {
            let previous = records[i - 1];
            ensure!(
                previous.start + previous.size as u64 <= record.start,
                "Overlapping trailer records {} and {}",
                previous.id,
                record.id
            );
        }
    }
    Ok(records)
}

fn parse_header(bytes: &[u8], end: u64, payload_start: u64) -> Result<Record> {
    let size = u32_at(bytes, 2);
    let start = end
        .checked_sub(HEADER_SIZE)
        .and_then(|n| n.checked_sub(size as u64))
        .context("Trailer record size underflows file")?;
    ensure!(
        start >= payload_start,
        "Record {} begins before trailer payload",
        bytes[1]
    );
    Ok(Record {
        id: bytes[1],
        format: bytes[0],
        start,
        size,
    })
}

fn read_at<R: Read + Seek>(reader: &mut R, offset: u64, length: usize) -> Result<Vec<u8>> {
    reader
        .seek(SeekFrom::Start(offset))
        .context("Seek trailer record")?;
    let mut bytes = vec![0; length];
    reader
        .read_exact(&mut bytes)
        .context("Truncated trailer record")?;
    Ok(bytes)
}

fn visit_samples<R: Read + Seek>(
    reader: &mut R,
    record: Record,
    stride: usize,
    count: usize,
    mut visit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    reader.seek(SeekFrom::Start(record.start))?;
    let per_chunk = 65_536 / stride;
    let mut buffer = vec![0; per_chunk * stride];
    let mut remaining = count;
    while remaining > 0 {
        let items = remaining.min(per_chunk);
        reader
            .read_exact(&mut buffer[..items * stride])
            .context("Truncated sensor record")?;
        for sample in buffer[..items * stride].chunks_exact(stride) {
            visit(sample)?;
        }
        remaining -= items;
    }
    Ok(())
}

#[derive(Default)]
struct Info {
    model: Option<String>,
    firmware: Option<String>,
    raw: Option<bool>,
    first_frame: Option<u64>,
    gyro_offset: Option<f64>,
    acc_range: Option<f64>,
    gyro_range: Option<f64>,
    window: Option<SensorWindow>,
    video_track_rear_first: Option<bool>,
    video_track_order_source: Option<u32>,
    offset_state_raw: Option<u32>,
    guard_detected_type_raw: Option<u32>,
    embedded_optical_profiles: Option<Vec<EmbeddedOpticalProfile>>,
    frame_rate: Option<f64>,
    warnings: Vec<String>,
    calibrations: BTreeMap<u32, String>,
}

fn parse_info(bytes: &[u8]) -> Result<Info> {
    let fields = protobuf(bytes)?;
    let mut info = Info {
        model: string_field(&fields, 2)?,
        firmware: string_field(&fields, 3)?,
        raw: integer_field(&fields, 62)?.map(|value| value != 0),
        first_frame: integer_field(&fields, 24)?,
        frame_rate: integer_field(&fields, 20)?
            .filter(|v| *v > 0)
            .map(|v| v as f64),
        ..Default::default()
    };
    // Accessory metadata is optional diagnostic evidence. A malformed extension must not
    // discard otherwise usable factory/IMU metadata or silently select an accessory.
    info.offset_state_raw = accessory_enum(&fields, 68, 12, &mut info.warnings);
    info.guard_detected_type_raw = accessory_enum(&fields, 104, 8, &mut info.warnings);
    let profiles =
        bytes_field(&fields, 145).and_then(|bytes| bytes.map(parse_optical_profiles).transpose());
    match profiles {
        Ok(profiles) => {
            info.embedded_optical_profiles = profiles;
            if let Some(profiles) = &info.embedded_optical_profiles {
                info.warnings.push("File-local optical profiles (field 145) were read. No cover was selected automatically on import.".into());
                for profile in profiles {
                    if !matches!(
                        profile.name.as_str(),
                        "bare"
                            | "ProtectorA"
                            | "ProtectorS"
                            | "ProtectorAS"
                            | "InvisibleDiveWater"
                            | "InvisibleDiveAir"
                    ) {
                        info.warnings.push(format!("Unrecognized file-local optical profile {:?}; its label and values are preserved without accessory inference.", profile.name));
                    }
                }
            }
        }
        Err(error) => info.warnings.push(format!(
            "File-local optical profiles (field 145) rejected: {error}; no correction was applied."
        )),
    }
    let track_order = integer_field(&fields, 80)?
        .map(|value| u32::try_from(value).context("Track-order enum exceeds u32"))
        .transpose()?;
    let stream_type = integer_field(&fields, 131)?
        .map(|value| u32::try_from(value).context("Stream-type enum exceeds u32"))
        .transpose()?;
    info.video_track_rear_first = match track_order {
        Some(1) => Some(true),
        Some(2) => Some(false),
        None | Some(0) => None,
        Some(value) => {
            info.warnings.push(format!(
                "Unknown track-order enum {value} in field 80; no order is inferred from it."
            ));
            None
        }
    };
    if info.video_track_rear_first.is_some() {
        info.video_track_order_source = Some(80);
    } else {
        info.video_track_rear_first = match stream_type {
            Some(3) => Some(false),
            Some(4) => Some(true),
            _ => None,
        };
        if info.video_track_rear_first.is_some() {
            info.video_track_order_source = Some(131);
        }
    }
    if stream_type.is_some_and(|value| value > 4) {
        info.warnings.push(format!(
            "Unknown stream-type enum {} in field 131; no order is inferred from it.",
            stream_type.unwrap()
        ));
    }
    if integer_field(&fields, 29)? == Some(1) {
        info.gyro_offset = double_field(&fields, 28)?.map(|v| v / 1000.);
        ensure!(
            info.gyro_offset
                .is_none_or(|value| value.is_finite() && value.abs() <= 10.),
            "Invalid measured gyro timestamp offset"
        );
    }
    if let Some(config) = bytes_field(&fields, 65)? {
        let config = protobuf(config)?;
        info.acc_range = integer_field(&config, 1)?.map(|value| value as f64);
        info.gyro_range = integer_field(&config, 2)?.map(|value| value as f64);
        ensure!(
            info.acc_range.is_none_or(|v| (1.0..=64.).contains(&v)),
            "Invalid accelerometer range"
        );
        ensure!(
            info.gyro_range.is_none_or(|v| (1.0..=8000.).contains(&v)),
            "Invalid gyroscope range"
        );
    }
    if let Some(window) = bytes_field(&fields, 27)? {
        let window = protobuf(window)?;
        let mut dimensions = [0; 6];
        let mut complete = true;
        for (index, dimension) in dimensions.iter_mut().enumerate() {
            match integer_field(&window, index as u32 + 1)? {
                Some(value) => {
                    *dimension = u32::try_from(value).context("Sensor window dimension overflow")?
                }
                None => complete = false,
            }
        }
        if complete {
            info.window = Some(SensorWindow {
                sensor_width: dimensions[0],
                sensor_height: dimensions[1],
                crop_width: dimensions[2],
                crop_height: dimensions[3],
                offset_x: dimensions[4],
                offset_y: dimensions[5],
            });
        }
    }
    for key in [5, 17, 53, 54, 55, 56, 111, 112] {
        if let Some(text) = string_field(&fields, key)?.filter(|text| !text.is_empty()) {
            info.calibrations.insert(key, text);
        }
    }
    Ok(info)
}

#[derive(Clone, Copy)]
enum Value<'a> {
    Integer(u64),
    Double(f64),
    Bytes(&'a [u8]),
    Other,
}
type Fields<'a> = BTreeMap<u32, Value<'a>>;

/// Minimal schema-specific protobuf wire reader: unknown standard fields are skipped, lengths
/// and varints are checked, deprecated groups are explicitly unsupported. No generated schema
/// or recursion over untrusted unknown embedded messages is needed.
fn protobuf(bytes: &[u8]) -> Result<Fields<'_>> {
    Ok(protobuf_entries(bytes)?.into_iter().collect())
}

/// Repeated fields must retain ordering; collapsing these into the singular Info map
/// would silently keep only the last polynomial coefficient and accessory entry.
fn protobuf_entries(mut bytes: &[u8]) -> Result<Vec<(u32, Value<'_>)>> {
    let mut fields = Vec::new();
    let mut count = 0;
    while !bytes.is_empty() {
        count += 1;
        ensure!(count <= 4096, "Protobuf exceeds 4096 fields");
        let tag = varint(&mut bytes)?;
        let number = tag >> 3;
        ensure!(
            number > 0 && number < (1 << 29),
            "Invalid protobuf field number"
        );
        let value = match tag & 7 {
            0 => Value::Integer(varint(&mut bytes)?),
            1 => Value::Double(f64::from_le_bytes(take(&mut bytes, 8)?.try_into().unwrap())),
            2 => {
                let length =
                    usize::try_from(varint(&mut bytes)?).context("Protobuf length overflow")?;
                Value::Bytes(take(&mut bytes, length)?)
            }
            5 => {
                take(&mut bytes, 4)?;
                Value::Other
            }
            wire => bail!("Unsupported protobuf wire type {wire}"),
        };
        fields.push((number as u32, value));
    }
    Ok(fields)
}

fn accessory_enum(
    fields: &Fields<'_>,
    key: u32,
    max_known: u32,
    warnings: &mut Vec<String>,
) -> Option<u32> {
    let value = integer_field(fields, key).and_then(|value| {
        value
            .map(|value| u32::try_from(value).context("Accessory enum exceeds u32"))
            .transpose()
    });
    match value {
        Ok(value) => {
            if value.is_some_and(|value| value > max_known) {
                warnings.push(format!("Unknown accessory enum {} in field {key}; raw value preserved without inference.", value.unwrap()));
            }
            value
        }
        Err(error) => {
            warnings.push(format!("Accessory hint field {key} rejected: {error}"));
            None
        }
    }
}

/// Independent schema-specific decoding of named entries observed in file-local metadata.
/// Reference: Orbis InsvTrailer.cpp, commit 33dde5d8b9164f7a7c99de44d114d3cb41c7b1be
/// (src/insv files MIT OR Apache-2.0). No SDK assets or recovered constant tables are used.
fn parse_optical_profiles(bytes: &[u8]) -> Result<Vec<EmbeddedOpticalProfile>> {
    ensure!(
        bytes.len() <= MAX_OPTICAL_PROFILE_BYTES,
        "Optical profiles exceed 64 KiB"
    );
    let mut profiles = BTreeMap::<String, EmbeddedOpticalProfile>::new();
    for (group, value) in protobuf_entries(bytes)? {
        // Actual X5 group 3 contains integer descriptors (heat/invisibleDive), not curves.
        // Unknown groups remain uninterpreted rather than recursively searching for names.
        if group != 1 && group != 2 {
            continue;
        }
        let Value::Bytes(entry) = value else {
            bail!("Optical profile group {group} is not a nested message");
        };
        let mut name = None;
        let mut values = Vec::new();
        for (key, value) in protobuf_entries(entry)? {
            match (key, value) {
                (1, Value::Bytes(bytes)) => {
                    ensure!(name.is_none(), "Duplicate optical profile name");
                    ensure!(
                        !bytes.is_empty() && bytes.len() <= 64,
                        "Invalid optical profile name length"
                    );
                    let text =
                        std::str::from_utf8(bytes).context("Invalid optical profile name UTF-8")?;
                    ensure!(
                        !text.chars().any(char::is_control),
                        "Control character in optical profile name"
                    );
                    name = Some(text.to_owned());
                }
                (1, _) => bail!("Optical profile name has wrong wire type"),
                (2, Value::Double(value)) => values.push(value),
                (2, Value::Bytes(packed)) => {
                    ensure!(
                        packed.len() % 8 == 0 && packed.len() <= 48,
                        "Invalid packed optical coefficients"
                    );
                    values.extend(
                        packed
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .copied()
                            .map(f64::from_le_bytes),
                    );
                }
                (2, _) => bail!("Optical profile values have wrong wire type"),
                _ => (),
            }
            ensure!(values.len() <= 6, "Too many optical profile values");
        }
        let name = name.context("Optical profile name missing")?;
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "Nonfinite optical profile value"
        );
        if !profiles.contains_key(&name) {
            ensure!(
                profiles.len() < MAX_OPTICAL_PROFILES,
                "Too many named optical profiles"
            );
        }
        let profile = profiles
            .entry(name.clone())
            .or_insert(EmbeddedOpticalProfile {
                name,
                polynomial: None,
                full_fov_degrees: None,
            });
        if group == 1 {
            ensure!(
                values.len() == 6,
                "Optical polynomial must contain exactly six coefficients"
            );
            ensure!(profile.polynomial.is_none(), "Duplicate optical polynomial");
            profile.polynomial = Some(values.try_into().unwrap());
        } else {
            ensure!(
                values.len() == 1 && values[0] > 0. && values[0] <= 360.,
                "Invalid full optical FOV"
            );
            ensure!(profile.full_fov_degrees.is_none(), "Duplicate optical FOV");
            profile.full_fov_degrees = Some(values[0]);
        }
    }
    ensure!(!profiles.is_empty(), "No named polynomial or FOV entries");
    Ok(profiles.into_values().collect())
}

fn varint(bytes: &mut &[u8]) -> Result<u64> {
    let mut value = 0;
    for shift in (0..70).step_by(7) {
        let byte = *bytes.first().context("Truncated protobuf varint")?;
        *bytes = &bytes[1..];
        ensure!(shift != 63 || byte <= 1, "Overflowed protobuf varint");
        value |= ((byte & 127) as u64) << shift;
        if byte & 128 == 0 {
            return Ok(value);
        }
    }
    bail!("Overlong protobuf varint")
}

fn take<'a>(bytes: &mut &'a [u8], length: usize) -> Result<&'a [u8]> {
    ensure!(
        length <= bytes.len(),
        "Protobuf field length exceeds record bounds"
    );
    let (value, rest) = bytes.split_at(length);
    *bytes = rest;
    Ok(value)
}
fn integer_field(fields: &Fields<'_>, key: u32) -> Result<Option<u64>> {
    match fields.get(&key) {
        None => Ok(None),
        Some(Value::Integer(v)) => Ok(Some(*v)),
        _ => bail!("Protobuf field {key} has wrong wire type; expected integer"),
    }
}
fn double_field(fields: &Fields<'_>, key: u32) -> Result<Option<f64>> {
    match fields.get(&key) {
        None => Ok(None),
        Some(Value::Double(v)) => Ok(Some(*v)),
        _ => bail!("Protobuf field {key} has wrong wire type; expected double"),
    }
}
fn bytes_field<'a>(fields: &Fields<'a>, key: u32) -> Result<Option<&'a [u8]>> {
    match fields.get(&key) {
        None => Ok(None),
        Some(Value::Bytes(v)) => Ok(Some(*v)),
        _ => bail!("Protobuf field {key} has wrong wire type; expected bytes"),
    }
}
fn string_field(fields: &Fields<'_>, key: u32) -> Result<Option<String>> {
    bytes_field(fields, key)?
        .map(|value| {
            Ok(std::str::from_utf8(value)
                .context("Invalid UTF-8 in info string")?
                .to_owned())
        })
        .transpose()
}

fn infer_layout(probe: &[u8]) -> Result<bool> {
    let plausible = |stride: usize, divisor: f64| {
        let mut steps: Vec<f64> = probe
            .chunks_exact(stride)
            .map(|s| u64_at(s, 0))
            .collect::<Vec<_>>()
            .windows(2)
            .filter_map(|w| w[1].checked_sub(w[0]).map(|v| v as f64 / divisor))
            .filter(|v| *v > 0.)
            .collect();
        if steps.is_empty() {
            return false;
        }
        steps.sort_by(f64::total_cmp);
        (0.0001..=0.01).contains(&steps[steps.len() / 2])
    };
    match (plausible(20, 1e6), plausible(56, 1e3)) {
        (true, false) => Ok(true),
        (false, true) => Ok(false),
        _ => bail!("Cannot unambiguously infer IMU layout without raw-gyro metadata"),
    }
}

fn legacy_calibration(
    text: &str,
    camera: CameraModel,
    window: Option<SensorWindow>,
) -> Result<Calibration> {
    let numbers: Vec<f64> = text
        .split('_')
        .map(|token| {
            ensure!(!token.trim().is_empty(), "Empty lens calibration token");
            let value: f64 = token.parse().context("Nonnumeric lens calibration token")?;
            ensure!(value.is_finite(), "Nonfinite lens calibration token");
            Ok(value)
        })
        .collect::<Result<_>>()?;
    ensure!(
        numbers.len() == 16 && numbers[0] == 2.,
        "Legacy calibration must contain two 6-value lens blocks, canvas dimensions and version word"
    );
    let (width, height) = (numbers[13], numbers[14]);
    let frame = calibration_window(width, height, camera, window)?;
    let mut lenses = [LensCalibration::default(), LensCalibration::default()];
    for (index, lens) in lenses.iter_mut().enumerate() {
        let block = &numbers[1 + index * 6..1 + (index + 1) * 6];
        let radius = block[0] / frame.side;
        let center = frame.center(index, block[1], block[2]);
        ensure!(
            (0.01..=2.).contains(&radius) && center.iter().all(|v| (-1.0..=2.).contains(v)),
            "Implausible legacy lens center or radius"
        );
        *lens = LensCalibration {
            center,
            radius,
            fov: 192.,
            radial: vec![],
            rotation: lens_pose(index, block[3], block[4], block[5]),
            mei: None,
        };
    }
    let crop_note = if frame.centered_crop {
        "centered crop hypothesis, "
    } else {
        ""
    };
    // V1 stores the optical/supplier family in the low byte, with separate flags
    // above it (telemetry-parser rig.rs). The real X3 word 0x0b47 must yield 71,
    // corroborated by its explicit V2/V3 IDs; a ten-bit mask incorrectly yields 839.
    // Preserve only an exact nonzero
    // integer ID: unknown/fractional words must not select a supplier's accessory curve.
    let encoded_word = numbers[15];
    let lens_type =
        (encoded_word >= 0. && encoded_word <= u32::MAX as f64 && encoded_word.fract() == 0.)
            .then_some(encoded_word as u32 & 0xff)
            .filter(|value| *value != 0);
    let (baseline, baseline_note) = calibration_baseline(camera, lens_type);
    Ok(Calibration {
        name: format!("Embedded {camera:?} V1 — {crop_note}{baseline_note}, stitch unverified"),
        camera,
        guard: baseline,
        lens_type,
        reference_guard: baseline,
        guard_correction: false,
        embedded_guard: None,
        verified: false,
        lenses,
        seam_blend_deg: 10.,
        measurement: None,
    })
}

fn calibration_baseline(camera: CameraModel, lens_type: Option<u32>) -> (LensGuard, String) {
    match crate::optics::recorded_guard(camera, lens_type) {
        Some(guard) => (guard, format!("encoded baseline {guard:?}")),
        None => (LensGuard::None, "encoded baseline unknown".into()),
    }
}

#[derive(Clone, Copy)]
struct CalibrationWindow {
    lens_width: f64,
    side: f64,
    offset: [f64; 2],
    centered_crop: bool,
}

impl CalibrationWindow {
    fn center(&self, lens: usize, x: f64, y: f64) -> [f64; 2] {
        [
            (x - lens as f64 * self.lens_width - self.offset[0]) / self.side,
            (y - self.offset[1]) / self.side,
        ]
    }
}

fn calibration_window(
    width: f64,
    height: f64,
    camera: CameraModel,
    window: Option<SensorWindow>,
) -> Result<CalibrationWindow> {
    ensure!(
        width.is_finite() && height.is_finite() && width > 0. && height > 0.,
        "Calibration canvas must have finite positive dimensions"
    );
    let centered_crop = (width / height - 2.).abs() >= 0.01;
    let (side, offset) = if centered_crop {
        // X4: 8000×6000 sensor, 5760² crop, 2880² encoded. Centering is a disclosed
        // hypothesis; recorded offsets 0 do not independently establish that geometry.
        let window =
            window.context("Rectangular calibration canvas requires sensor/crop metadata")?;
        ensure!(
            camera == CameraModel::X4 && window.offset_x == 0 && window.offset_y == 0,
            "Rectangular canvas crop convention is unimplemented for this camera/offset"
        );
        ensure!(
            (width / 2. - window.sensor_width as f64).abs() < 0.01
                && (height - window.sensor_height as f64).abs() < 0.01
                && window.crop_width > 0
                && window.crop_width == window.crop_height
                && window.crop_width <= window.sensor_width
                && window.crop_height <= window.sensor_height,
            "Rectangular calibration canvas disagrees with square sensor crop metadata"
        );
        (
            window.crop_width as f64,
            [
                (window.sensor_width - window.crop_width) as f64 / 2.,
                (window.sensor_height - window.crop_height) as f64 / 2.,
            ],
        )
    } else {
        (height, [0., 0.])
    };
    Ok(CalibrationWindow {
        lens_width: width / 2.,
        side,
        offset,
        centered_crop,
    })
}

/// Converts source body-to-lens Euler readings into renderer lens-to-body +Y-up Euler.
fn lens_pose(index: usize, yaw: f64, pitch: f64, roll: f64) -> [f64; 3] {
    // Reduce before the mounting arithmetic so finite but enormous metadata angles cannot
    // overflow while reflecting roll. Rotations are periodic in full turns.
    let yaw = yaw.rem_euclid(360.);
    let pitch = pitch.rem_euclid(360.);
    let roll = roll.rem_euclid(360.);
    let mirrored_roll = (2. * (roll / 90.).round() * 90. - roll).to_radians();
    let body_to_lens = DQuat::from_rotation_z(mirrored_roll)
        * DQuat::from_rotation_x(index as f64 * std::f64::consts::PI)
        * DQuat::from_rotation_x(pitch.to_radians())
        * DQuat::from_rotation_y(yaw.to_radians());
    let down = body_to_lens.conjugate();
    let up = DQuat::from_xyzw(-down.x, down.y, -down.z, down.w);
    let (yaw, pitch, roll) = up.to_euler(EulerRot::YXZ);
    [yaw.to_degrees(), -pitch.to_degrees(), roll.to_degrees()]
}

fn v3_calibration(
    text: &str,
    camera: CameraModel,
    window: Option<SensorWindow>,
) -> Result<Calibration> {
    let numbers = text
        .split('_')
        .map(|token| {
            ensure!(!token.trim().is_empty(), "Empty V3 calibration token");
            let value: f64 = token.parse().context("Nonnumeric V3 calibration token")?;
            ensure!(value.is_finite(), "Nonfinite V3 calibration token");
            Ok(value)
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        numbers.len() == 40 && numbers[0] == 2.,
        "V3 calibration requires two 19-value lens blocks and a version word"
    );
    let word = numbers[39];
    ensure!(
        word >= 0. && word <= u32::MAX as f64 && word.fract() == 0. && (word as u32 >> 16) == 3,
        "V3 calibration has an invalid or mismatched version word"
    );
    let first = &numbers[1..20];
    let second = &numbers[20..39];
    ensure!(
        first[16] == second[16] && first[17] == second[17],
        "V3 lens blocks disagree about canvas dimensions"
    );
    let frame = calibration_window(first[16], first[17], camera, window)?;
    let mut lenses = [LensCalibration::default(), LensCalibration::default()];
    let mut types = [None; 2];
    for (index, block) in [first, second].into_iter().enumerate() {
        let center = frame.center(index, block[3], block[4]);
        let focal = [block[1] / frame.side, block[2] / frame.side];
        ensure!(
            center
                .iter()
                .all(|v| v.is_finite() && (-1.0..=2.).contains(v))
                && focal.iter().all(|v| v.is_finite() && *v > 0.)
                && (0.0..=10.).contains(&block[0]),
            "Implausible V3 center, focal length or xi"
        );
        types[index] = (block[18] > 0. && block[18] <= 1023. && block[18].fract() == 0.)
            .then_some(block[18] as u32);
        lenses[index] = LensCalibration {
            center,
            fov: 200.,
            rotation: lens_pose(index, block[5], block[6], block[7]),
            mei: Some(MeiProjection {
                xi: block[0],
                focal,
                radial: [block[11], block[12], block[13]],
                tangential: [block[14], block[15]],
            }),
            // Equidistant-only radius/radial fields are intentionally unused for a Mei lens.
            ..LensCalibration::default()
        };
    }
    let crop_note = if frame.centered_crop {
        "centered crop hypothesis, "
    } else {
        ""
    };
    let lens_type = if types[0] == types[1] { types[0] } else { None };
    let (baseline, baseline_note) = calibration_baseline(camera, lens_type);
    Ok(Calibration {
        name: format!(
            "Embedded {camera:?} V3 Mei candidate — {crop_note}{baseline_note}, stitch unverified"
        ),
        camera,
        lenses,
        lens_type,
        guard: baseline,
        reference_guard: baseline,
        guard_correction: false,
        embedded_guard: None,
        verified: false,
        seam_blend_deg: 10.,
        measurement: None,
    })
}

fn body_vector(camera: CameraModel, v: DVec3) -> DVec3 {
    match camera {
        CameraModel::X3 | CameraModel::X4 | CameraModel::X5 => DVec3::new(v.x, v.z, -v.y),
        CameraModel::Unknown => v,
    }
}
fn measured_down(accel: DVec3) -> Option<DVec3> {
    let magnitude = accel.length();
    (0.9 * GRAVITY..=1.1 * GRAVITY)
        .contains(&magnitude)
        .then(|| -accel / magnitude)
}

struct ForceEstimate {
    force: DVec3,
    seconds: f64,
    dispersion: f64,
}

/// Three 100 ms bins bound latency and storage independently of capture rate.
/// Gyro transport removes rotational lag; the median rejects an isolated impact bin.
struct ForceFilter {
    relative: DQuat,
    history: Vec<DVec3>,
    weighted_force: DVec3,
    bin_time: f64,
    estimate: DVec3,
    dispersion: f64,
}

impl ForceFilter {
    fn new(force: DVec3, trusted: bool) -> Self {
        Self {
            relative: DQuat::IDENTITY,
            history: if trusted {
                vec![force; 3]
            } else {
                Vec::with_capacity(3)
            },
            weighted_force: DVec3::ZERO,
            bin_time: 0.,
            estimate: force,
            dispersion: if trusted { 0. } else { f64::INFINITY },
        }
    }

    fn advance(&mut self, a: DVec3, b: DVec3, rate: DVec3, full_dt: f64) -> Option<DVec3> {
        let mut elapsed = 0.;
        while elapsed < full_dt - 1e-12 {
            let dt = (full_dt - elapsed).min(0.1 - self.bin_time);
            let midpoint = self.relative * DQuat::from_scaled_axis(rate * (dt * 0.5));
            self.weighted_force += (midpoint * a.lerp(b, (elapsed + dt * 0.5) / full_dt)) * dt;
            self.bin_time += dt;
            self.relative = (self.relative * DQuat::from_scaled_axis(rate * dt)).normalize();
            elapsed += dt;
            if self.bin_time >= 0.1 - 1e-10 {
                if self.history.len() == 3 {
                    self.history.remove(0);
                }
                self.history.push(self.weighted_force / self.bin_time);
                if self.history.len() == 3 {
                    (self.estimate, self.dispersion) = geometric_force_median(&self.history);
                }
                self.weighted_force = DVec3::ZERO;
                self.bin_time = 0.;
            }
        }
        (self.dispersion <= 0.2 * GRAVITY).then(|| self.relative.conjugate() * self.estimate)
    }
}

fn geometric_force_median(values: &[DVec3]) -> (DVec3, f64) {
    let mut center = values.iter().copied().sum::<DVec3>() / values.len() as f64;
    for _ in 0..64 {
        let mut weighted = DVec3::ZERO;
        let mut weights = 0.;
        for value in values {
            let weight = 1. / (*value - center).length().max(1e-9 * GRAVITY);
            weighted += *value * weight;
            weights += weight;
        }
        let next = weighted / weights;
        let change = (next - center).length();
        center = next;
        if change < 1e-10 * GRAVITY {
            break;
        }
    }
    let mut residuals: Vec<f64> = values
        .iter()
        .map(|value| (*value - center).length())
        .collect();
    residuals.sort_by(f64::total_cmp);
    (center, residuals[residuals.len() / 2])
}

/// Average high-frequency specific force before testing its physical plausibility.
/// Each 100 ms vector bin is expressed in the first sample's body frame using
/// measured gyro rotation. A geometric median of at most two seconds of bins is
/// rotationally invariant and limits isolated impacts. Neither this estimator nor
/// an IMU alone can distinguish gravity from all sustained linear accelerations.
fn initial_force_estimate(
    samples: &[ImuSample],
    camera: CameraModel,
    bias: DVec3,
) -> Option<ForceEstimate> {
    let first = samples.first()?;
    let mut relative = DQuat::IDENTITY;
    let mut bins = Vec::with_capacity(20);
    let mut weighted_force = DVec3::ZERO;
    let mut bin_time = 0.;
    let mut covered = 0.;
    for pair in samples.windows(2) {
        let full_dt = pair[1].timestamp - pair[0].timestamp;
        if full_dt <= 0. || full_dt > 0.05 {
            return None; // No invented rotation through missing capture intervals.
        }
        let interval_start = pair[0].timestamp - first.timestamp;
        if interval_start >= 2. - 1e-9 {
            break;
        }
        let rate = body_vector(camera, DVec3::from_array(pair[0].gyro)) - bias;
        let acc_a = body_vector(camera, DVec3::from_array(pair[0].accel));
        let acc_b = body_vector(camera, DVec3::from_array(pair[1].accel));
        let mut elapsed = 0.;
        let interval_dt = full_dt.min(2. - interval_start);
        while elapsed < interval_dt - 1e-12 {
            let dt = (interval_dt - elapsed).min(0.1 - bin_time);
            let midpoint = relative * DQuat::from_scaled_axis(rate * (dt * 0.5));
            let force = acc_a.lerp(acc_b, (elapsed + dt * 0.5) / full_dt);
            weighted_force += (midpoint * force) * dt;
            bin_time += dt;
            covered += dt;
            relative = (relative * DQuat::from_scaled_axis(rate * dt)).normalize();
            elapsed += dt;
            if bin_time >= 0.1 - 1e-10 {
                bins.push(weighted_force / bin_time);
                weighted_force = DVec3::ZERO;
                bin_time = 0.;
            }
        }
    }
    // Short files retain the available evidence; do not add a tiny last fragment to
    // a collection of full bins where it would receive disproportionate weight.
    if bins.is_empty() && bin_time > 0. {
        bins.push(weighted_force / bin_time);
    }
    if bins.is_empty() {
        bins.push(body_vector(camera, DVec3::from_array(first.accel)));
    }
    let (center, dispersion) = geometric_force_median(&bins);
    Some(ForceEstimate {
        force: center,
        seconds: covered,
        dispersion,
    })
}

fn estimate_bias(samples: &[ImuSample], camera: CameraModel) -> DVec3 {
    if samples.len() < 2 {
        return DVec3::ZERO;
    }
    // Time-based sliding windows avoid a fixed sample-count assumption on irregular capture.
    let mut end = 0;
    let mut sum_rate = DVec3::ZERO;
    let mut sum_magnitude = 0.;
    let mut bad_gaps = 0;
    let mut best = f64::INFINITY;
    let mut bias = DVec3::ZERO;
    for start in 0..samples.len() {
        while end < samples.len() && samples[end].timestamp - samples[start].timestamp <= 0.5 {
            if end > start && samples[end].timestamp - samples[end - 1].timestamp > 0.05 {
                bad_gaps += 1;
            }
            let rate = body_vector(camera, DVec3::from_array(samples[end].gyro));
            sum_rate += rate;
            sum_magnitude += rate.length();
            end += 1;
        }
        let covered = samples[end - 1].timestamp - samples[start].timestamp;
        let count = end - start;
        // A short/fragmentary span is not evidence of rest. Also require low individual rate
        // magnitudes so equal opposite rotations cannot cancel into a false bias estimate.
        if covered >= 0.45 && bad_gaps == 0 {
            let mean_magnitude = sum_magnitude / count as f64;
            if mean_magnitude < best && mean_magnitude <= 0.02 {
                best = mean_magnitude;
                bias = sum_rate / count as f64;
            }
        }
        let rate = body_vector(camera, DVec3::from_array(samples[start].gyro));
        sum_rate -= rate;
        sum_magnitude -= rate.length();
        if start + 1 < end && samples[start + 1].timestamp - samples[start].timestamp > 0.05 {
            bad_gaps -= 1;
        }
    }
    bias
}

fn clock_difference(stamp: u64, origin: u64) -> f64 {
    if stamp >= origin {
        (stamp - origin) as f64
    } else {
        -((origin - stamp) as f64)
    }
}
fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}
fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn f64_at(bytes: &[u8], offset: usize) -> f64 {
    f64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn encode_varint(mut value: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        while value >= 128 {
            bytes.push(value as u8 | 128);
            value >>= 7;
        }
        bytes.push(value as u8);
        bytes
    }
    fn int(key: u32, value: u64) -> Vec<u8> {
        [encode_varint((key as u64) << 3), encode_varint(value)].concat()
    }
    fn blob(key: u32, value: &[u8]) -> Vec<u8> {
        [
            encode_varint(((key as u64) << 3) | 2),
            encode_varint(value.len() as u64),
            value.to_vec(),
        ]
        .concat()
    }
    fn double(key: u32, value: f64) -> Vec<u8> {
        [
            encode_varint(((key as u64) << 3) | 1),
            value.to_le_bytes().to_vec(),
        ]
        .concat()
    }
    fn info(raw: bool, stamp: u64) -> Vec<u8> {
        let ranges = [int(1, 32), int(2, 2000)].concat();
        [
            blob(2, b"Insta360 X5"),
            blob(3, b"v1.7.0"),
            int(24, stamp),
            int(62, raw as u64),
            blob(65, &ranges),
        ]
        .concat()
    }
    fn optical_entry(group: u32, name: &[u8], values: &[f64], packed: bool) -> Vec<u8> {
        let values = if packed {
            blob(
                2,
                &values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        } else {
            values.iter().flat_map(|value| double(2, *value)).collect()
        };
        blob(group, &[blob(1, name), values].concat())
    }
    fn raw_sample(stamp: u64, values: [u16; 6]) -> Vec<u8> {
        let mut bytes = stamp.to_le_bytes().to_vec();
        for value in values {
            bytes.extend(value.to_le_bytes());
        }
        bytes
    }
    fn float_sample(stamp: u64, accel: [f64; 3], gyro: [f64; 3]) -> Vec<u8> {
        let mut bytes = stamp.to_le_bytes().to_vec();
        for value in accel.into_iter().chain(gyro) {
            bytes.extend(value.to_le_bytes());
        }
        bytes
    }
    fn fixture(records: &[(u8, u8, Vec<u8>)], indexed: bool) -> Vec<u8> {
        let mut trailer = Vec::new();
        let mut index = Vec::new();
        for (id, format, payload) in records {
            if indexed {
                trailer.extend([0; 37]);
            }
            let offset = trailer.len() as u32;
            trailer.extend(payload);
            trailer.push(*format);
            trailer.push(*id);
            trailer.extend((payload.len() as u32).to_le_bytes());
            index.push(*id);
            index.push(*format);
            index.extend((payload.len() as u32).to_le_bytes());
            index.extend(offset.to_le_bytes());
        }
        if indexed {
            trailer.extend(&index);
            trailer.extend([0, 0]);
            trailer.extend((index.len() as u32).to_le_bytes());
        }
        let mut footer = vec![0; 72];
        footer[32..36].copy_from_slice(&((trailer.len() + 72) as u32).to_le_bytes());
        footer[36..40].copy_from_slice(&3_u32.to_le_bytes());
        footer[40..].copy_from_slice(MAGIC);
        [vec![0xAA; 96], trailer, footer].concat()
    }
    fn inspect_bytes(bytes: Vec<u8>) -> Result<Telemetry> {
        let size = bytes.len() as u64;
        inspect_reader(&mut Cursor::new(bytes), size)
    }
    fn basic(indexed: bool) -> Vec<u8> {
        let data = [
            raw_sample(1_000_000, [32768, 32768, 31744, 32768, 32768, 32768]),
            raw_sample(1_001_000, [32768, 32768, 31744, 49152, 32768, 32768]),
        ]
        .concat();
        fixture(&[(1, 1, info(true, 1_000_000)), (3, 0, data)], indexed)
    }

    #[test]
    fn raw_units_and_capture_clock_match_indexed_and_contiguous_trailers() {
        for indexed in [false, true] {
            let telemetry = inspect_bytes(basic(indexed)).unwrap();
            assert_eq!(telemetry.camera, CameraModel::X5);
            assert_eq!(telemetry.samples.len(), 2);
            assert_eq!(telemetry.provenance.indexed_trailer, indexed);
            assert!((telemetry.samples[1].timestamp - 0.001).abs() < 1e-12);
            assert!((telemetry.samples[1].gyro[0] - 1000_f64.to_radians()).abs() < 1e-12);
            assert!((telemetry.samples[0].accel[2] + GRAVITY).abs() < 1e-12);
            assert!(telemetry.provenance.orientation_usable);
        }
    }

    #[test]
    fn file_local_optical_profiles_preserve_repeated_values_and_raw_hints() {
        let bare = [0., 0.03159, -8.415e-5, 2.201e-6, -1.284e-8, 0.];
        let protector = [0., 0.0321906505, -9.37245e-5, 2.5248e-6, -1.5e-8, 0.];
        let payload = [
            // FOV may precede its polynomial; both unpacked and packed doubles are valid.
            optical_entry(2, b"ProtectorA", &[195.], false),
            optical_entry(1, b"bare", &bare, false),
            optical_entry(1, b"ProtectorA", &protector, true),
            optical_entry(2, b"bare", &[200.], true),
            // Observed X5 group3 is integer metadata, never a polynomial/FOV.
            blob(3, &[blob(1, b"heat_bare"), int(2, 10)].concat()),
        ]
        .concat();
        let metadata = [
            info(true, 1_000_000),
            int(68, 0),
            int(104, 3),
            blob(145, &payload),
        ]
        .concat();
        let data = raw_sample(1_000_000, [32768; 6]);
        let telemetry = inspect_bytes(fixture(&[(1, 1, metadata), (3, 0, data)], true)).unwrap();
        assert_eq!(telemetry.provenance.offset_state_raw, Some(0));
        assert_eq!(telemetry.provenance.guard_detected_type_raw, Some(3));
        let profiles = telemetry.provenance.embedded_optical_profiles.unwrap();
        assert_eq!(profiles.len(), 2);
        let by_name = |name: &str| {
            profiles
                .iter()
                .find(|profile| profile.name == name)
                .unwrap()
        };
        assert_eq!(by_name("bare").polynomial, Some(bare));
        assert_eq!(by_name("bare").full_fov_degrees, Some(200.));
        assert_eq!(by_name("ProtectorA").polynomial, Some(protector));
        assert_eq!(by_name("ProtectorA").full_fov_degrees, Some(195.));
        assert!(telemetry.calibration.is_none());
        assert!(
            telemetry
                .warnings
                .iter()
                .any(|warning| warning.contains("No cover was selected automatically"))
        );
    }

    #[test]
    fn missing_and_unknown_accessory_metadata_never_infer_a_cover() {
        let absent = parse_info(&[]).unwrap();
        assert!(absent.offset_state_raw.is_none());
        assert!(absent.guard_detected_type_raw.is_none());
        assert!(absent.embedded_optical_profiles.is_none());
        let custom = [0., 0.1, 0., 0., 0., 0.];
        let payload = optical_entry(1, b"FutureCover123", &custom, false);
        let parsed =
            parse_info(&[int(68, 900), int(104, 901), blob(145, &payload)].concat()).unwrap();
        assert_eq!(parsed.offset_state_raw, Some(900));
        assert_eq!(parsed.guard_detected_type_raw, Some(901));
        let profiles = parsed.embedded_optical_profiles.unwrap();
        assert_eq!(profiles[0].name, "FutureCover123");
        assert_eq!(profiles[0].polynomial, Some(custom));
        assert_eq!(profiles[0].full_fov_degrees, None);
        assert!(
            parsed
                .warnings
                .iter()
                .any(|warning| warning.contains("Unrecognized"))
        );
        for hint in [
            blob(68, b"bad wire"),
            double(104, 3.),
            int(68, u32::MAX as u64 + 1),
        ] {
            let parsed = parse_info(&hint).unwrap();
            assert!(parsed.offset_state_raw.is_none());
            assert!(parsed.guard_detected_type_raw.is_none());
            assert!(!parsed.warnings.is_empty());
        }
    }

    #[test]
    fn malformed_file_local_profiles_warn_without_discarding_other_metadata() {
        let valid = optical_entry(1, b"bare", &[0., 0.1, 0., 0., 0., 0.], false);
        let malformed = [
            vec![10, 99, 0], // Nested length exceeds extension bounds.
            optical_entry(1, b"bare", &[0.; 5], false),
            optical_entry(1, b"bare", &[0.; 7], false),
            optical_entry(1, b"bare", &[0., f64::NAN, 0., 0., 0., 0.], false),
            optical_entry(1, &[0xff], &[0.; 6], false),
            optical_entry(1, b"bad\nname", &[0.; 6], false),
            optical_entry(2, b"bare", &[0.], false),
            optical_entry(2, b"bare", &[361.], false),
            [valid.clone(), valid.clone()].concat(),
            blob(1, &[blob(1, b"bare"), int(2, 1)].concat()),
            blob(1, &[blob(1, b"bare"), blob(2, &[0; 7])].concat()),
            vec![0; MAX_OPTICAL_PROFILE_BYTES + 1],
            (0..=MAX_OPTICAL_PROFILES)
                .flat_map(|i| optical_entry(1, format!("name{i}").as_bytes(), &[0.; 6], false))
                .collect(),
        ];
        for payload in malformed {
            let metadata = [info(true, 1_000_000), blob(145, &payload)].concat();
            let parsed = parse_info(&metadata).unwrap();
            assert_eq!(parsed.model.as_deref(), Some("Insta360 X5"));
            assert_eq!(parsed.first_frame, Some(1_000_000));
            assert!(parsed.embedded_optical_profiles.is_none());
            assert!(
                parsed
                    .warnings
                    .iter()
                    .any(|warning| warning.contains("field 145) rejected"))
            );
        }
        let wrong_wire = parse_info(&int(145, 1)).unwrap();
        assert!(wrong_wire.embedded_optical_profiles.is_none());
        assert!(!wrong_wire.warnings.is_empty());
    }

    #[test]
    fn float_units_are_milliseconds_and_si_conversion_is_explicit() {
        let data = [
            float_sample(1000, [0., 0., -1.], [0., 1., 0.]),
            float_sample(1001, [0., 0., -1.], [0., 1., 0.]),
        ]
        .concat();
        let telemetry =
            inspect_bytes(fixture(&[(1, 1, info(false, 1000)), (3, 0, data)], false)).unwrap();
        assert!((telemetry.samples[1].timestamp - 0.001).abs() < 1e-12);
        assert_eq!(telemetry.samples[0].gyro, [0., 1., 0.]);
        assert!((telemetry.samples[0].accel[2] + GRAVITY).abs() < 1e-12);
    }

    #[test]
    fn gyro_offset_applies_only_with_camera_measurement_flag() {
        for measured in [false, true] {
            let metadata = [
                info(true, 1_000_000),
                double(28, 1.6),
                int(29, measured as u64),
            ]
            .concat();
            let sample = raw_sample(1_000_000, [32768; 6]);
            let telemetry =
                inspect_bytes(fixture(&[(1, 1, metadata), (3, 0, sample)], true)).unwrap();
            assert!(
                (telemetry.samples[0].timestamp - if measured { -0.0016 } else { 0. }).abs()
                    < 1e-12
            );
            assert_eq!(telemetry.provenance.measured_gyro_offset, measured);
        }
    }

    #[test]
    fn exposure_time_uses_capture_clock_without_gyro_offset() {
        let mut metadata = info(true, 1_000_000);
        metadata.extend(double(28, 2.));
        metadata.extend(int(29, 1));
        let exposure = [
            1_000_000_u64.to_le_bytes().to_vec(),
            0.01_f64.to_le_bytes().to_vec(),
        ]
        .concat();
        let telemetry = inspect_bytes(fixture(
            &[
                (1, 1, metadata),
                (3, 0, raw_sample(1_000_000, [32768; 6])),
                (4, 0, exposure),
            ],
            true,
        ))
        .unwrap();
        assert_eq!(telemetry.exposures[0].timestamp, 0.);
        assert_eq!(telemetry.exposures[0].duration, 0.01);
        assert_eq!(telemetry.samples[0].timestamp, -0.002);
    }

    #[test]
    fn bad_or_missing_footer_never_allocates_based_on_video_bytes() {
        assert!(inspect_bytes(vec![0; 12]).unwrap().samples.is_empty());
        assert!(
            inspect_bytes(vec![0; 200])
                .unwrap()
                .provenance
                .footer_version
                .is_none()
        );
        for declared in [0_u32, 72, 77, u32::MAX] {
            let mut bytes = basic(false);
            let at = bytes.len() - 40;
            bytes[at..at + 4].copy_from_slice(&declared.to_le_bytes());
            assert!(inspect_bytes(bytes).is_err());
        }
    }

    #[test]
    fn unknown_footer_version_is_explicitly_unsupported() {
        let mut bytes = basic(true);
        let at = bytes.len() - 36;
        bytes[at..at + 4].copy_from_slice(&9_u32.to_le_bytes());
        assert!(
            inspect_bytes(bytes)
                .unwrap_err()
                .to_string()
                .contains("version 9")
        );
    }

    #[test]
    fn indexed_offsets_and_sizes_cannot_reach_index_or_video() {
        let original = basic(true);
        let index_start = original.len() - 72 - 6 - 20;
        for relative in [u32::MAX, (index_start - 96) as u32] {
            let mut bytes = original.clone();
            bytes[index_start + 6..index_start + 10].copy_from_slice(&relative.to_le_bytes());
            assert!(inspect_bytes(bytes).is_err());
        }
        let mut bytes = original;
        bytes[index_start + 2..index_start + 6].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(inspect_bytes(bytes).is_err());
    }

    #[test]
    fn malformed_index_size_duplicate_ids_and_overlap_are_rejected() {
        let original = basic(true);
        let header = original.len() - 78;
        let index = header - 20;
        let mut wrong_size = original.clone();
        wrong_size[header + 2..header + 6].copy_from_slice(&19_u32.to_le_bytes());
        assert!(inspect_bytes(wrong_size).is_err());
        let mut duplicate = original.clone();
        duplicate[index + 10] = duplicate[index];
        assert!(
            inspect_bytes(duplicate)
                .unwrap_err()
                .to_string()
                .contains("Duplicate")
        );
        let mut overlap = original;
        let first_offset = overlap[index + 6..index + 10].to_vec();
        overlap[index + 16..index + 20].copy_from_slice(&first_offset);
        assert!(
            inspect_bytes(overlap)
                .unwrap_err()
                .to_string()
                .contains("Overlapping")
        );
    }

    #[test]
    fn contiguous_record_cannot_underflow_trailer_start() {
        let mut bytes = basic(false);
        let at = bytes.len() - 76;
        bytes[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(inspect_bytes(bytes).is_err());
    }

    #[test]
    fn truncated_and_overflowed_protobufs_are_rejected() {
        assert!(parse_info(&[18, 255, 255, 127]).is_err());
        assert!(parse_info(&[0]).is_err());
        assert!(parse_info(&[255; 10]).is_err());
        assert!(parse_info(&int(2, 123)).is_err());
        assert!(parse_info(&blob(2, &[255])).is_err());
        let mut input = &[255, 255, 255, 255, 255, 255, 255, 255, 255, 2][..];
        assert!(varint(&mut input).is_err());
    }

    #[test]
    fn unknown_protobuf_fields_are_skipped_and_invalid_sensor_ranges_fail() {
        let metadata = [
            info(true, 10),
            blob(500, b"unrecognized metadata"),
            int(501, 42),
            double(502, 3.),
        ]
        .concat();
        assert_eq!(
            parse_info(&metadata).unwrap().model.as_deref(),
            Some("Insta360 X5")
        );
        assert!(parse_info(&blob(65, &int(1, 0))).is_err());
        assert!(parse_info(&[int(29, 1), double(28, f64::NAN)].concat()).is_err());
    }

    #[test]
    fn video_track_order_enum_preserves_declared_order_without_model_guesses() {
        for (declared, expected) in [
            (None, None),
            (Some(0), None),
            (Some(1), Some(true)),
            (Some(2), Some(false)),
        ] {
            let mut metadata = info(true, 1000);
            if let Some(value) = declared {
                metadata.extend(int(80, value));
            }
            let parsed = parse_info(&metadata).unwrap();
            assert_eq!(parsed.video_track_rear_first, expected);
            let telemetry = inspect_bytes(fixture(&[(1, 1, metadata)], true)).unwrap();
            assert_eq!(telemetry.camera, CameraModel::X5);
            assert_eq!(telemetry.provenance.video_track_rear_first, expected);
            assert_eq!(
                telemetry.provenance.video_track_order_source,
                expected.map(|_| 80)
            );
        }
    }

    #[test]
    fn video_track_order_unknown_enums_warn_and_stream_type_can_supply_order() {
        for value in [3, 7, 255, u32::MAX as u64] {
            let parsed = parse_info(&int(80, value)).unwrap();
            assert_eq!(parsed.video_track_rear_first, None);
            assert!(
                parsed
                    .warnings
                    .iter()
                    .any(|warning| warning.contains("Unknown track-order"))
            );
        }
        for (order, stream, expected, source) in [
            (None, 3, Some(false), Some(131)),
            (None, 4, Some(true), Some(131)),
            (Some(0), 4, Some(true), Some(131)),
            (Some(7), 3, Some(false), Some(131)),
            (Some(1), 3, Some(true), Some(80)),
            (Some(2), 4, Some(false), Some(80)),
            (None, 0, None, None),
            (None, 2, None, None),
        ] {
            let mut bytes = int(131, stream);
            if let Some(order) = order {
                bytes.extend(int(80, order));
            }
            let parsed = parse_info(&bytes).unwrap();
            assert_eq!(parsed.video_track_rear_first, expected);
            assert_eq!(parsed.video_track_order_source, source);
        }
    }

    #[test]
    fn video_track_order_rejects_overflow_and_wrong_wire_types() {
        assert!(parse_info(&int(80, u64::MAX)).is_err());
        assert!(parse_info(&int(131, u64::MAX)).is_err());
        assert!(parse_info(&blob(80, b"1")).is_err());
        assert!(parse_info(&double(80, 1.)).is_err());
        assert!(parse_info(&blob(131, b"4")).is_err());
        let fixed32 = [encode_varint((80 << 3) | 5), 1_u32.to_le_bytes().to_vec()].concat();
        assert!(parse_info(&fixed32).is_err());
    }

    fn exposure_table(times: &[f64], fps: f64) -> Telemetry {
        let mut telemetry = Telemetry {
            exposures: times
                .iter()
                .map(|time| Exposure {
                    timestamp: *time,
                    duration: 0.01,
                })
                .collect(),
            ..Telemetry::default()
        };
        telemetry.provenance.capture_clock_declared = true;
        telemetry.prepare_exposure_clock(true, Some(fps));
        telemetry
    }

    #[test]
    fn indexed_capture_clock_skips_negative_prefix_and_does_not_extrapolate() {
        let telemetry = exposure_table(&[-0.2, -0.1, 0., 0.1, 0.2, 0.3], 10.);
        assert!(telemetry.provenance.exposure_clock_usable);
        assert_eq!(telemetry.provenance.exposure_first_frame_index, Some(2));
        assert!((telemetry.frame_capture_time_at(0., 10.) - 0.005).abs() < 1e-12);
        assert!((telemetry.frame_capture_time_at(0.1, 10.) - 0.105).abs() < 1e-12);
        assert!((telemetry.frame_capture_time_at(0.15, 10.) - 0.205).abs() < 1e-12);
        assert_eq!(telemetry.frame_capture_time_at(-0.1, 10.), -0.1);
        assert_eq!(telemetry.frame_capture_time_at(1., 10.), 1.);
    }

    #[test]
    fn real_x4_frame_7200_uses_capture_sequence_despite_late_pts_drift() {
        // Measured real X4: capture clock differs from 60000/1001 track PTS by 11.202 ms
        // at encoded frame 7200. The six leading exposure entries are not encoded frames.
        let cadence = 120.108798 / 7200.;
        let times = (-6..7638)
            .map(|index| index as f64 * cadence)
            .collect::<Vec<_>>();
        let mut telemetry = exposure_table(&times, 60.);
        for exposure in &mut telemetry.exposures {
            exposure.duration = 0.009993920102715492;
        }
        let pts = 7200. * 1001. / 60000.;
        let expected = 120.108798 + 0.009993920102715492 * 0.5;
        assert_eq!(telemetry.provenance.exposure_first_frame_index, Some(6));
        assert!((telemetry.frame_capture_time_at(pts, 60000. / 1001.) - expected).abs() < 1e-12);
        assert!(((pts + 0.009993920102715492 * 0.5) - expected - 0.011202).abs() < 1e-12);
        assert!((telemetry.frame_capture_time_at(pts, 60000. / 1001.) - pts).abs() > 0.006);
    }

    #[test]
    fn manual_imu_offset_does_not_change_frame_index_or_exposure_selection() {
        let mut telemetry = exposure_table(&[-0.1, 0., 0.1, 0.2, 0.3, 0.4], 10.);
        telemetry.exposures[2].duration = 0.02;
        telemetry.orientations = vec![(0., DQuat::IDENTITY), (1., DQuat::from_rotation_y(1.))];
        for offset in [-0.05, 0., 0.15] {
            let expected = telemetry.orientation_at(0.1 + 0.02 * 0.5 + offset);
            let actual = telemetry.frame_orientation_at_fps(0.1, 10., offset);
            assert!(actual.angle_between(expected).abs() < 1e-9);
        }
        let wrong = telemetry.orientation_at(telemetry.frame_capture_time_at(0.1 + 0.15, 10.));
        let correct = telemetry.frame_orientation_at_fps(0.1, 10., 0.15);
        assert!(correct.angle_between(wrong).abs() > 0.03);
    }

    #[test]
    fn bad_fps_damaged_variable_or_inconsistent_exposures_use_pts() {
        let valid = exposure_table(&[-0.1, 0., 0.1, 0.2, 0.3], 10.);
        for fps in [0., -1., f64::NAN, f64::INFINITY, 30.] {
            assert_eq!(valid.frame_capture_time_at(0.1, fps), 0.1);
        }
        assert!(valid.frame_capture_time_at(f64::NAN, 10.).is_nan());
        let mut variable = exposure_table(&[-0.1, 0., 0.1, 0.3, 0.4], 10.);
        assert!(!variable.provenance.exposure_clock_usable);
        assert_eq!(variable.frame_capture_time_at(0.1, 10.), 0.1);
        assert!(
            variable
                .warnings
                .iter()
                .any(|warning| warning.contains("variable exposure cadence"))
        );
        variable = exposure_table(&[-0.1, 0., 0.1, 0.2], 30.);
        assert!(!variable.provenance.exposure_clock_usable);
        let mut damaged = exposure_table(&[-0.1, 0., 0.1, 0.2], 10.);
        damaged.prepare_exposure_clock(false, Some(10.));
        assert!(!damaged.provenance.exposure_clock_usable);
        assert_eq!(damaged.frame_capture_time_at(0.1, 10.), 0.1);
        let mut missing = Telemetry::default();
        missing.prepare_exposure_clock(false, None);
        assert!(!missing.provenance.exposure_clock_usable);
        assert_eq!(missing.frame_capture_time_at(0.1, 10.), 0.1);
    }

    #[test]
    fn corruption_is_reported_without_poisoning_other_samples() {
        let data = [
            vec![0; 56],
            float_sample(1000, [0., 0., -1.], [0.; 3]),
            float_sample(1001, [f64::NAN, 0., 0.], [0.; 3]),
            float_sample(999, [0., 0., -1.], [0.; 3]),
            float_sample(1002, [0., 0., -1.], [0.; 3]),
            vec![7],
        ]
        .concat();
        let telemetry =
            inspect_bytes(fixture(&[(1, 1, info(false, 1000)), (3, 0, data)], false)).unwrap();
        assert_eq!(telemetry.samples.len(), 2);
        assert!(telemetry.warnings.iter().any(|w| w.contains("Rejected 2")));
        assert!(telemetry.warnings.iter().any(|w| w.contains("1 unwritten")));
        assert!(
            telemetry
                .warnings
                .iter()
                .any(|w| w.contains("1 incomplete"))
        );
    }

    #[test]
    fn model_names_do_not_accidentally_verify_unknown_variants() {
        let metadata = [info(true, 1000), blob(2, b"Insta360 X5 Pro")].concat();
        let telemetry = inspect_bytes(fixture(
            &[(1, 1, metadata), (3, 0, raw_sample(1000, [32768; 6]))],
            false,
        ))
        .unwrap();
        assert_eq!(telemetry.camera, CameraModel::Unknown);
        assert!(!telemetry.provenance.imu_frame_verified_upstream);
        assert!(!telemetry.provenance.orientation_usable);
    }

    #[test]
    fn layout_inference_requires_unique_plausible_timestamp_evidence() {
        let raw = [
            raw_sample(1_000_000, [32768; 6]),
            raw_sample(1_001_000, [32768; 6]),
            raw_sample(1_002_000, [32768; 6]),
        ]
        .concat();
        assert!(infer_layout(&raw).unwrap());
        assert!(
            !infer_layout(
                &[
                    float_sample(1000, [0.; 3], [0.; 3]),
                    float_sample(1001, [0.; 3], [0.; 3])
                ]
                .concat()
            )
            .unwrap()
        );
        assert!(infer_layout(&[0; 200]).is_err());
    }

    fn motion(rate: [f64; 3], count: usize) -> Telemetry {
        Telemetry {
            camera: CameraModel::Unknown,
            samples: (0..count)
                .map(|index| ImuSample {
                    timestamp: index as f64 / 1000.,
                    gyro: rate,
                    accel: [0., -GRAVITY, 0.],
                })
                .collect(),
            ..Default::default()
        }
    }
    #[test]
    fn integration_uses_interval_start_rate_and_interpolates_rotation() {
        let mut telemetry = motion([0., std::f64::consts::FRAC_PI_2, 0.], 1001);
        telemetry.samples[0].gyro = [0.; 3];
        telemetry.integrate();
        let expected = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2 * 0.999);
        assert!(telemetry.orientation_at(1.).angle_between(expected).abs() < 1e-9);
        assert!(
            (telemetry.orientation_at(0.5005).to_scaled_axis().y
                - std::f64::consts::FRAC_PI_2 * 0.4995)
                .abs()
                < 1e-9
        );
        assert_eq!(telemetry.orientation_at(f64::NAN), DQuat::IDENTITY);
        assert_eq!(telemetry.orientation_at(10.), telemetry.orientation_at(1.));
    }

    #[test]
    fn gravity_levels_initial_pose_and_bias_does_not_remove_real_motion() {
        let mut resting = motion([0.001, 0., 0.], 1001);
        resting
            .samples
            .iter_mut()
            .for_each(|sample| sample.accel = [-GRAVITY, 0., 0.]);
        resting.integrate();
        let down = resting.orientation_at(0.) * DVec3::X;
        assert!((down - DVec3::Y).length() < 1e-9);
        assert!(
            resting
                .orientation_at(0.)
                .angle_between(resting.orientation_at(1.))
                .abs()
                < 1e-9
        );
        let moving = motion([0., 0.1, 0.], 1001);
        assert_eq!(
            estimate_bias(&moving.samples, CameraModel::Unknown),
            DVec3::ZERO
        );
        let mut moving = moving;
        moving.integrate();
        assert!((moving.orientation_at(1.).to_scaled_axis().y - 0.1).abs() < 1e-9);
    }

    #[test]
    fn acceleration_gating_prevents_false_gravity_correction_and_gaps_hold() {
        let mut telemetry = motion([0., 1., 0.], 1001);
        telemetry
            .samples
            .iter_mut()
            .for_each(|sample| sample.accel = [10. * GRAVITY, 0., 0.]);
        telemetry.integrate();
        assert!((telemetry.orientation_at(1.).to_scaled_axis().y - 1.).abs() < 1e-9);
        let mut telemetry = motion([0., 1., 0.], 2);
        telemetry.samples[1].timestamp = 1.;
        telemetry.integrate();
        assert_eq!(telemetry.orientation_at(1.), DQuat::IDENTITY);
        assert!(telemetry.warnings.iter().any(|w| w.contains("gaps exceed")));
    }

    #[test]
    fn initial_gravity_rejects_sustained_linear_force_without_rescaling() {
        let mut telemetry = motion([0.; 3], 2001);
        for sample in &mut telemetry.samples {
            sample.accel = [0.8 * GRAVITY, -GRAVITY, 0.];
        }
        telemetry.integrate();
        assert!(!telemetry.provenance.initial_gravity_usable);
        assert_eq!(telemetry.orientation_at(2.), DQuat::IDENTITY);
        assert!(
            (telemetry.provenance.initial_gravity_magnitude_g.unwrap() - 1.64_f64.sqrt()).abs()
                < 1e-12
        );
    }

    #[test]
    fn rejected_initial_force_requires_fresh_bins_before_tilt_correction() {
        let force = -DVec3::Y * GRAVITY;
        let mut filter = ForceFilter::new(force, false);
        for _ in 0..299 {
            assert!(filter.advance(force, force, DVec3::ZERO, 0.001).is_none());
        }
        let recovered = filter.advance(force, force, DVec3::ZERO, 0.001).unwrap();
        assert!((recovered - force).length() < 1e-10);
    }

    #[test]
    fn gravity_estimation_transports_rotating_camera_vectors_before_averaging() {
        let rate = DVec3::new(0.4, 0.2, -0.3);
        let force = DVec3::new(-0.8, -0.6, 0.) * GRAVITY;
        let mut telemetry = motion(rate.to_array(), 2501);
        for sample in &mut telemetry.samples {
            let q = DQuat::from_scaled_axis(rate * sample.timestamp);
            sample.accel = (q.conjugate() * force).to_array();
        }
        telemetry.integrate();
        assert!(telemetry.provenance.initial_gravity_usable);
        for time in [0., 0.5, 1., 2., 2.5] {
            let q = DQuat::from_scaled_axis(rate * time);
            let measured = q.conjugate() * (-force / GRAVITY);
            let down = telemetry.orientation_at(time) * measured;
            assert!((down - DVec3::Y).length() < 1e-5, "time {time}: {down:?}");
        }
    }

    #[test]
    fn sideways_camera_levels_with_197hz_vibration_and_isolated_impacts() {
        let mut telemetry = motion([0.; 3], 4001);
        let force = DVec3::new(-0.8, -0.6, 0.) * GRAVITY;
        for (index, sample) in telemetry.samples.iter_mut().enumerate() {
            let phase = std::f64::consts::TAU * 197. * sample.timestamp;
            let vibration = DVec3::new(
                phase.sin() * 3.,
                (phase + 0.8).sin() * 2.,
                (phase - 0.3).sin() * 1.5,
            ) * GRAVITY;
            let impact = if index % 433 == 70 {
                DVec3::new(20., -12., 8.) * GRAVITY
            } else {
                DVec3::ZERO
            };
            sample.accel = (force + vibration + impact).to_array();
        }
        let raw_median = {
            let mut norms: Vec<f64> = telemetry
                .samples
                .iter()
                .map(|s| DVec3::from_array(s.accel).length())
                .collect();
            norms.sort_by(f64::total_cmp);
            norms[norms.len() / 2]
        };
        assert!(raw_median > 2. * GRAVITY);
        telemetry.integrate();
        assert!(telemetry.provenance.initial_gravity_usable);
        for time in [0., 1., 2., 4.] {
            let down = telemetry.orientation_at(time) * (-force / GRAVITY);
            let angle = down.angle_between(DVec3::Y).to_degrees();
            assert!(angle < 1., "time {time}: tilt error {angle} degrees");
        }
    }

    #[test]
    fn x5_axis_mapping_is_a_proper_rotation() {
        let x = body_vector(CameraModel::X5, DVec3::X);
        let y = body_vector(CameraModel::X5, DVec3::Y);
        let z = body_vector(CameraModel::X5, DVec3::Z);
        assert_eq!(x, DVec3::X);
        assert_eq!(y, -DVec3::Z);
        assert_eq!(z, DVec3::Y);
        assert_eq!(x.cross(y), z);
    }

    #[test]
    fn legacy_lens_scale_centers_and_body_pose_match_renderer_contract() {
        let calibration = legacy_calibration(
            "2_480_500_500_0_0_90_480_1500_500_0_0_90_2000_1000_66560",
            CameraModel::X5,
            None,
        )
        .unwrap();
        assert!(!calibration.verified);
        assert_eq!(calibration.lens_type, None);
        for lens in &calibration.lenses {
            assert_eq!(lens.center, [0.5, 0.5]);
            assert_eq!(lens.radius, 0.48);
            assert_eq!(lens.fov, 192.);
        }
        let rotation = |lens: &LensCalibration| {
            DQuat::from_euler(
                EulerRot::YXZ,
                lens.rotation[0].to_radians(),
                -lens.rotation[1].to_radians(),
                lens.rotation[2].to_radians(),
            )
        };
        assert!((rotation(&calibration.lenses[0]) * DVec3::Z - DVec3::Z).length() < 1e-9);
        assert!((rotation(&calibration.lenses[1]) * DVec3::Z + DVec3::Z).length() < 1e-9);
        assert!(legacy_calibration("2_NaN_1", CameraModel::X5, None).is_err());
        assert!(legacy_calibration("", CameraModel::X5, None).is_err());
    }

    #[test]
    fn rectangular_x4_calibration_discloses_centered_crop_hypothesis() {
        let text = "2_2901.720_3999.960_2987.180_-0.088_0.247_90.013_2909.430_12008.310_3009.530_0.017_0.176_90.252_16000_6000_1095";
        let window = SensorWindow {
            sensor_width: 8000,
            sensor_height: 6000,
            crop_width: 5760,
            crop_height: 5760,
            offset_x: 0,
            offset_y: 0,
        };
        let calibration = legacy_calibration(text, CameraModel::X4, Some(window)).unwrap();
        assert!(calibration.name.contains("centered crop hypothesis"));
        assert!(!calibration.verified);
        assert_eq!(calibration.lens_type, Some(71));
        assert!((calibration.lenses[0].center[0] - 2879.96 / 5760.).abs() < 1e-12);
        assert!((calibration.lenses[1].center[0] - 2888.31 / 5760.).abs() < 1e-12);
        assert!((calibration.lenses[0].radius - 2901.720 / 5760.).abs() < 1e-12);
        assert!(legacy_calibration(text, CameraModel::X4, None).is_err());
        assert!(legacy_calibration(text, CameraModel::X5, Some(window)).is_err());
    }

    #[test]
    fn legacy_lens_type_preserves_supplier_without_guessing_unknown_words() {
        let prefix = "2_480_500_500_0_0_90_480_1500_500_0_0_90_2000_1000_";
        for (word, expected) in [
            ("1094", Some(70)),
            ("1095", Some(71)),
            ("2887", Some(71)), // Actual X3: 0x0b47, separate flag bits 8–15.
            ("1024", None),
            ("1095.5", None),
            ("-1", None),
            ("4294967296", None),
        ] {
            let profile =
                legacy_calibration(&format!("{prefix}{word}"), CameraModel::X3, None).unwrap();
            assert_eq!(profile.lens_type, expected, "source word {word}");
        }
    }

    fn v3_numbers() -> Vec<f64> {
        let mut numbers = vec![2.];
        for index in 0..2 {
            numbers.extend([
                1.5,
                300.,
                310.,
                500. + index as f64 * 1000.,
                500.,
                0.,
                0.,
                90.,
                0.,
                0.,
                0.,
                0.01,
                -0.02,
                0.03,
                -0.001,
                0.002,
                2000.,
                1000.,
                71.,
            ]);
        }
        numbers.push(((3_u32 << 16) | 1024) as f64);
        numbers
    }

    fn calibration_text(numbers: &[f64]) -> String {
        numbers
            .iter()
            .map(f64::to_string)
            .collect::<Vec<_>>()
            .join("_")
    }

    #[test]
    fn v3_mei_reads_exact_coefficients_focal_and_lens_pose() {
        let candidate =
            v3_calibration(&calibration_text(&v3_numbers()), CameraModel::X5, None).unwrap();
        assert!(!candidate.verified);
        assert_eq!(candidate.lens_type, Some(71));
        for (index, lens) in candidate.lenses.iter().enumerate() {
            assert_eq!(lens.center, [0.5, 0.5]);
            assert_eq!(lens.fov, 200.);
            assert!(lens.radial.is_empty());
            let mei = lens.mei.as_ref().unwrap();
            assert_eq!(mei.xi, 1.5);
            assert_eq!(mei.focal, [0.3, 0.31]);
            assert_eq!(mei.radial, [0.01, -0.02, 0.03]);
            assert_eq!(mei.tangential, [-0.001, 0.002]);
            let quaternion = DQuat::from_euler(
                EulerRot::YXZ,
                lens.rotation[0].to_radians(),
                -lens.rotation[1].to_radians(),
                lens.rotation[2].to_radians(),
            );
            let expected = if index == 0 { DVec3::Z } else { -DVec3::Z };
            assert!((quaternion * DVec3::Z - expected).length() < 1e-9);
        }
    }

    #[test]
    fn v3_invalid_layout_version_intrinsics_and_disagreeing_canvases_fail() {
        for (index, value) in [
            (0, 3.),
            (39, ((2_u32 << 16) | 1024) as f64),
            (39, 197632.5),
            (2, 0.),
            (3, -1.),
            (1, -0.5),
            (1, 20.),
            (2, f64::NAN),
            (21, 0.),
            (36, 3000.),
            (37, 0.),
        ] {
            let mut values = v3_numbers();
            values[index] = value;
            assert!(
                v3_calibration(&calibration_text(&values), CameraModel::X5, None).is_err(),
                "accepted invalid V3 token {index}={value}"
            );
        }
        let mut values = v3_numbers();
        values.pop();
        assert!(v3_calibration(&calibration_text(&values), CameraModel::X5, None).is_err());
        assert!(v3_calibration("", CameraModel::X5, None).is_err());
        assert!(v3_calibration("2_NaN", CameraModel::X5, None).is_err());
        let mut values = v3_numbers();
        values[38] = 70.;
        assert_eq!(
            v3_calibration(&calibration_text(&values), CameraModel::X5, None)
                .unwrap()
                .lens_type,
            None
        );
    }

    #[test]
    fn encoded_guard_baseline_is_preserved_without_double_conversion() {
        let prefix = "2_480_500_500_0_0_90_480_1500_500_0_0_90_2000_1000_";
        for (lens_type, guard) in [
            (71, LensGuard::None),
            (107, LensGuard::Standard),
            (106, LensGuard::Premium),
        ] {
            let legacy = legacy_calibration(
                &format!("{prefix}{}", 1024 + lens_type),
                CameraModel::X4,
                None,
            )
            .unwrap();
            let mut values = v3_numbers();
            values[19] = lens_type as f64;
            values[38] = lens_type as f64;
            let mei = v3_calibration(&calibration_text(&values), CameraModel::X4, None).unwrap();
            for profile in [legacy, mei] {
                assert_eq!(profile.guard, guard);
                assert_eq!(profile.reference_guard, guard);
                assert!(
                    !profile.guard_correction,
                    "Embedded correction must not be applied twice"
                );
                assert!(!profile.verified);
            }
        }
        let metadata = [
            info(true, 1000),
            blob(2, b"Insta360 X3"),
            blob(5, format!("{prefix}1094").as_bytes()),
        ]
        .concat();
        let telemetry = inspect_bytes(fixture(&[(1, 1, metadata)], false)).unwrap();
        let profile = telemetry.calibration.as_ref().unwrap();
        assert_eq!(profile.lens_type, Some(70));
        assert!(profile.name.contains("baseline unknown"));
        assert!(
            telemetry
                .warnings
                .iter()
                .any(|warning| warning.contains("baseline is unknown"))
        );
    }

    #[test]
    fn v3_candidates_do_not_replace_v1_and_identical_original_is_deduplicated() {
        let current = calibration_text(&v3_numbers());
        let legacy = "2_480_500_500_0_0_90_480_1500_500_0_0_90_2000_1000_1095";
        let metadata = [
            info(true, 1000),
            blob(5, legacy.as_bytes()),
            blob(54, current.as_bytes()),
            blob(56, current.as_bytes()),
        ]
        .concat();
        let telemetry = inspect_bytes(fixture(&[(1, 1, metadata)], false)).unwrap();
        assert!(
            telemetry
                .calibration
                .as_ref()
                .unwrap()
                .lenses
                .iter()
                .all(|lens| lens.mei.is_none())
        );
        assert_eq!(telemetry.calibration_alternatives.len(), 1);
        assert!(
            telemetry.calibration_alternatives[0].lenses[0]
                .mei
                .is_some()
        );
        assert!(telemetry.provenance.calibration_strings.contains_key(&56));
        let mut original = v3_numbers();
        original[2] = 320.;
        let metadata = [
            info(true, 1000),
            blob(54, current.as_bytes()),
            blob(56, calibration_text(&original).as_bytes()),
        ]
        .concat();
        let telemetry = inspect_bytes(fixture(&[(1, 1, metadata)], false)).unwrap();
        assert!(telemetry.calibration.is_none());
        assert_eq!(telemetry.calibration_alternatives.len(), 2);
        assert!(
            telemetry.calibration_alternatives[1]
                .name
                .contains("original")
        );
    }

    #[test]
    fn real_x4_v3_coefficients_normalize_into_disclosed_centered_crop() {
        let text = "2_1.948170_4620.240_4618.540_3999.180_2990.780_-0.149_0.415_90.018_0.000000_0.000000_0.000000_0.36836189_1.47434342_-4.33134651_-0.00120346_0.00017914_16000_6000_71_1.948170_4618.180_4617.610_12007.460_3013.470_0.165_0.347_90.244_-0.000802_0.000034_-0.032089_0.37389427_1.47627652_-4.29207802_-0.00123792_0.00010009_16000_6000_71_197632";
        let window = SensorWindow {
            sensor_width: 8000,
            sensor_height: 6000,
            crop_width: 5760,
            crop_height: 5760,
            offset_x: 0,
            offset_y: 0,
        };
        let profile = v3_calibration(text, CameraModel::X4, Some(window)).unwrap();
        assert!(profile.name.contains("centered crop hypothesis"));
        assert!(!profile.verified);
        assert_eq!(profile.lens_type, Some(71));
        let lens = &profile.lenses[0];
        let mei = lens.mei.as_ref().unwrap();
        assert!((lens.center[0] - (3999.180 - 1120.) / 5760.).abs() < 1e-12);
        assert!((lens.center[1] - (2990.780 - 120.) / 5760.).abs() < 1e-12);
        assert!((mei.focal[0] - 4620.240 / 5760.).abs() < 1e-12);
        assert!((mei.focal[1] - 4618.540 / 5760.).abs() < 1e-12);
        assert_eq!(mei.xi, 1.948170);
        assert_eq!(mei.radial, [0.36836189, 1.47434342, -4.33134651]);
        assert_eq!(mei.tangential, [-0.00120346, 0.00017914]);
        assert!((profile.lenses[1].center[0] - (12007.460 - 8000. - 1120.) / 5760.).abs() < 1e-12);
        assert!(v3_calibration(text, CameraModel::X4, None).is_err());
    }

    /// Virtual 64-GiB movie with a small real trailer: any attempt to read the movie is a
    /// regression. Tests the same random-access reader used for actual files without a huge
    /// fixture, sparse file permission or disk allocation.
    struct VirtualMovie {
        prefix: u64,
        trailer: Vec<u8>,
        position: u64,
        read_bytes: usize,
    }
    impl Read for VirtualMovie {
        fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
            assert!(
                self.position >= self.prefix,
                "reader attempted to load movie payload"
            );
            assert!(output.len() <= 65_536, "unbounded read");
            let at = (self.position - self.prefix) as usize;
            let n = output.len().min(self.trailer.len().saturating_sub(at));
            output[..n].copy_from_slice(&self.trailer[at..at + n]);
            self.position += n as u64;
            self.read_bytes += n;
            Ok(n)
        }
    }
    impl Seek for VirtualMovie {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
            self.position = match position {
                SeekFrom::Start(value) => value,
                SeekFrom::End(value) => (self.prefix + self.trailer.len() as u64)
                    .checked_add_signed(value)
                    .unwrap(),
                SeekFrom::Current(value) => self.position.checked_add_signed(value).unwrap(),
            };
            Ok(self.position)
        }
    }
    #[test]
    fn movie_size_does_not_affect_telemetry_read_volume() {
        let mut file = VirtualMovie {
            prefix: 64 * 1024 * 1024 * 1024,
            trailer: basic(true)[96..].to_vec(),
            position: 0,
            read_bytes: 0,
        };
        let size = file.prefix + file.trailer.len() as u64;
        assert_eq!(inspect_reader(&mut file, size).unwrap().samples.len(), 2);
        assert!(file.read_bytes < 1024);
    }

    #[test]
    #[ignore = "requires a local camera file in GYROREFRAME_TEST_INSV"]
    fn real_camera_file_has_finite_timed_motion() {
        let path = std::env::var("GYROREFRAME_TEST_INSV")
            .expect("Set GYROREFRAME_TEST_INSV to a local camera recording");
        let began = std::time::Instant::now();
        let telemetry = inspect(Path::new(&path)).expect("Parse real camera trailer");
        assert!(telemetry.samples.len() > 1);
        assert!(
            telemetry
                .samples
                .windows(2)
                .all(|w| w[1].timestamp > w[0].timestamp)
        );
        assert!(
            telemetry
                .orientations
                .iter()
                .all(|(_, q)| q.is_finite() && (q.length_squared() - 1.).abs() < 1e-9)
        );
        let mut accel_lengths: Vec<f64> = telemetry
            .samples
            .iter()
            .map(|s| DVec3::from_array(s.accel).length() / GRAVITY)
            .collect();
        accel_lengths.sort_by(f64::total_cmp);
        // An opt-in assertion for one local clock reference recording only.
        // Never embed a person's camera file name in the public test suite.
        let is_known_x4 = std::env::var("GYROREFRAME_TEST_X4_REFERENCE").as_deref() == Ok("1");
        let x4_frame7200_midpoint =
            is_known_x4.then(|| telemetry.frame_capture_time_at(120.12, 60000. / 1001.));
        if let Some(midpoint) = x4_frame7200_midpoint {
            assert!(telemetry.provenance.exposure_clock_usable);
            assert_eq!(telemetry.provenance.exposure_first_frame_index, Some(6));
            assert!((midpoint - (120.108798 + 0.009993920102715492 * 0.5)).abs() < 1e-12);
        }
        let report = serde_json::json!({
            "file_name": Path::new(&path).file_name().unwrap().to_string_lossy(),
            "camera": format!("{:?}", telemetry.camera),
            "firmware": telemetry.provenance.firmware,
            "indexed": telemetry.provenance.indexed_trailer,
            "raw_gyro": telemetry.provenance.raw_gyro,
            "video_track_rear_first": telemetry.provenance.video_track_rear_first,
            "video_track_order_source": telemetry.provenance.video_track_order_source,
            "offset_state_raw": telemetry.provenance.offset_state_raw,
            "guard_detected_type_raw": telemetry.provenance.guard_detected_type_raw,
            "embedded_optical_profiles": telemetry.provenance.embedded_optical_profiles,
            "exposure_clock_usable": telemetry.provenance.exposure_clock_usable,
            "exposure_first_frame_index": telemetry.provenance.exposure_first_frame_index,
            "exposure_median_interval_seconds": telemetry.provenance.exposure_median_interval_seconds,
            "x4_encoded_frame_7200_capture_midpoint_seconds": x4_frame7200_midpoint,
            "samples": telemetry.samples.len(),
            "first_imu_time_seconds": telemetry.samples.first().unwrap().timestamp,
            "last_imu_time_seconds": telemetry.samples.last().unwrap().timestamp,
            "median_acceleration_g": accel_lengths[accel_lengths.len() / 2],
            "initial_gravity_usable": telemetry.provenance.initial_gravity_usable,
            "initial_gravity_window_seconds": telemetry.provenance.initial_gravity_window_seconds,
            "initial_gravity_magnitude_g": telemetry.provenance.initial_gravity_magnitude_g,
            "initial_gravity_dispersion_g": telemetry.provenance.initial_gravity_dispersion_g,
            "initial_orientation_xyzw": telemetry.orientations.first().map(|(_, q)| q.to_array()),
            "exposure_entries": telemetry.exposures.len(),
            "first_exposure_seconds": telemetry.exposures.first().map(|s| s.timestamp),
            "last_exposure_seconds": telemetry.exposures.last().map(|s| s.timestamp),
            "quaternions_finite_and_normalized": true,
            "orientation_usable_without_assumptions": telemetry.provenance.orientation_usable,
            "calibration_imported": telemetry.calibration.is_some(),
            "calibration_lens_type": telemetry.calibration.as_ref().and_then(|profile| profile.lens_type),
            "calibration_alternatives": telemetry.calibration_alternatives.iter().map(|profile| serde_json::json!({
                "name": profile.name,
                "lens_type": profile.lens_type,
                "verified": profile.verified,
                "centers": profile.lenses.iter().map(|lens| lens.center).collect::<Vec<_>>(),
                "focal": profile.lenses.iter().map(|lens| lens.mei.as_ref().map(|mei| mei.focal)).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "elapsed_ms": began.elapsed().as_millis() as u64,
            "warnings": telemetry.warnings,
        });
        eprintln!("{}", serde_json::to_string_pretty(&report).unwrap());
        if let Ok(output) = std::env::var("GYROREFRAME_TEST_REPORT") {
            std::fs::write(output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        }
    }
}
