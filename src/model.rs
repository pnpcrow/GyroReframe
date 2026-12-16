use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CameraModel {
    X3,
    X4,
    X5,
    #[default]
    Unknown,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LensGuard {
    #[default]
    None,
    Standard,
    Premium,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SourceLayout {
    #[default]
    Equirectangular,
    DualFisheye,
    DualTracks,
    DualFiles,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Stabilization {
    #[default]
    Off,
    Lock,
    Horizon,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StabilizationKeyframe {
    pub time: f64,
    pub mode: Stabilization,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct View {
    pub yaw: f64,
    pub pitch: f64,
    pub roll: f64,
    pub fov: f64,
}
impl Default for View {
    fn default() -> Self {
        Self {
            yaw: 0.,
            pitch: 0.,
            roll: 0.,
            fov: 90.,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Keyframe {
    pub time: f64,
    pub view: View,
    /// Contiguous filtered tracking samples share angular velocity at knots.
    /// Unmarked manual and legacy keys retain their original easing.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub smooth_follow: bool,
}

impl Keyframe {
    pub fn new(time: f64, view: View) -> Self {
        Self {
            time,
            view,
            smooth_follow: false,
        }
    }
}

/// A monotone cubic tangent for recorded pan/tilt. Do not anticipate a
/// change through a hold, reverse past a turning point or pull a manual key.
fn follow_velocity(left: f64, right: f64) -> f64 {
    if left * right > 0. && left.is_finite() && right.is_finite() {
        2. / (left.recip() + right.recip())
    } else {
        0.
    }
}

fn yaw_delta(from: f64, to: f64) -> f64 {
    (to - from + 180.).rem_euclid(360.) - 180.
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeiProjection {
    pub xi: f64,
    /// Focal lengths normalized to the individual cropped lens image.
    pub focal: [f64; 2],
    pub radial: [f64; 3],
    /// Brown p1/p2 in image coordinates (x right, y down).
    pub tangential: [f64; 2],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LensCalibration {
    /// Pixel coordinates normalized to an individual square lens image.
    pub center: [f64; 2],
    pub radius: f64,
    pub fov: f64,
    /// Radius polynomial in angle (radians); empty means equidistant.
    pub radial: Vec<f64>,
    /// Euler yaw/pitch/roll in degrees, lens local to sphere.
    pub rotation: [f64; 3],
    #[serde(default)]
    pub mei: Option<MeiProjection>,
}
impl Default for LensCalibration {
    fn default() -> Self {
        Self {
            center: [0.5, 0.5],
            radius: 0.5,
            fov: 200.,
            radial: vec![],
            rotation: [0., 0., 0.],
            mei: None,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Calibration {
    pub name: String,
    pub camera: CameraModel,
    pub guard: LensGuard,
    /// Accessory for which the stored per-lens geometry was calibrated.
    #[serde(default)]
    pub reference_guard: LensGuard,
    /// Apply the selected accessory conversion. A disabled pair is retained for A/B comparison.
    #[serde(default)]
    pub guard_correction: bool,
    /// Exact INSV field-145 pair, explicitly selected. Missing means legacy generic conversion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedded_guard: Option<crate::optics::EmbeddedGuard>,
    #[serde(default)]
    pub lens_type: Option<u32>,
    pub verified: bool,
    pub lenses: [LensCalibration; 2],
    pub seam_blend_deg: f64,
    /// Native measured-fit evidence, retained only while this optical geometry matches.
    #[serde(default)]
    pub measurement: Option<std::sync::Arc<crate::calibration::CalibrationReport>>,
}
impl Default for Calibration {
    fn default() -> Self {
        let rear = LensCalibration {
            rotation: [180., 0., 0.],
            ..Default::default()
        };
        Self {
            name: "Generic equidistant — calibration required".into(),
            camera: CameraModel::Unknown,
            guard: LensGuard::None,
            reference_guard: LensGuard::None,
            guard_correction: false,
            embedded_guard: None,
            lens_type: None,
            verified: false,
            lenses: [LensCalibration::default(), rear],
            seam_blend_deg: 10.,
            measurement: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MediaSource {
    /// Encoded dual-track stream 0 is the rear (stream 10) lens.
    #[serde(default)]
    pub rear_first: bool,
    pub path: PathBuf,
    pub second_path: Option<PathBuf>,
    pub layout: SourceLayout,
    pub duration: f64,
    pub fps: f64,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Codec {
    #[default]
    H264,
    H265,
    ProRes,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExportSettings {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub codec: Codec,
    pub crf: u8,
    /// Encoding-only processing; width/height remain the base reframe resolution.
    #[serde(
        default,
        skip_serializing_if = "crate::enhancement::EnhancementSettings::is_disabled"
    )]
    pub enhancement: crate::enhancement::EnhancementSettings,
}
impl Default for ExportSettings {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            fps: 30.,
            codec: Codec::H264,
            crf: 18,
            enhancement: crate::enhancement::EnhancementSettings::default(),
        }
    }
}
impl ExportSettings {
    pub fn output_dimensions(&self) -> Result<(u32, u32)> {
        self.enhancement.output_dimensions(self.width, self.height)
    }
}

/// v4 declares fields that must survive deserialization. This is a file-boundary
/// contract; in-memory edits may legitimately enable effects on a v2 or turn a
/// loaded v4 off before the next save recalculates the stored version.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RequiredFeatures {
    export_enhancement: bool,
    embedded_guard: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Project {
    pub version: u32,
    pub source: Option<MediaSource>,
    pub calibration: Calibration,
    pub stabilization: Stabilization,
    /// Step changes; projects without this field retain the global baseline mode.
    #[serde(default)]
    pub stabilization_keyframes: Vec<StabilizationKeyframe>,
    pub imu_offset_seconds: f64,
    pub trim_start: f64,
    pub trim_end: f64,
    pub keyframes: Vec<Keyframe>,
    pub export: ExportSettings,
}
impl Default for Project {
    fn default() -> Self {
        Self {
            version: 2,
            source: None,
            calibration: Calibration::default(),
            stabilization: Stabilization::Off,
            stabilization_keyframes: Vec::new(),
            imu_offset_seconds: 0.,
            trim_start: 0.,
            trim_end: 10.,
            keyframes: vec![Keyframe {
                smooth_follow: false,
                time: 0.,
                view: View::default(),
            }],
            export: ExportSettings::default(),
        }
    }
}
impl Project {
    pub fn validate(&self) -> Result<()> {
        let profile = &self.calibration;
        if let Some(pair) = &profile.embedded_guard {
            pair.validate_for(profile)?;
        } else if profile.guard_correction
            && profile.guard != profile.reference_guard
            && !crate::optics::supports_calibration(profile)
        {
            if cfg!(feature = "legacy-guard-curves") {
                bail!(
                    "No sourced guard conversion for this camera/lens family and cover pair; select a measured matching-cover profile"
                );
            }
            bail!(
                "Recovered guard curves are disabled in this build; select a matching-cover profile or enable legacy-guard-curves"
            );
        }
        if !matches!(self.version, 1..=4) {
            bail!("Unsupported project version {}", self.version);
        }
        if !self.trim_start.is_finite()
            || !self.trim_end.is_finite()
            || self.trim_start < 0.
            || self.trim_end <= self.trim_start
        {
            bail!("Invalid trim range");
        }
        if let Some(source) = &self.source {
            if source.path.as_os_str().is_empty()
                || (source.layout == SourceLayout::DualFiles && source.second_path.is_none())
            {
                bail!("Select both lens files for the dual-file layout");
            }
            if !source.duration.is_finite()
                || source.duration <= 0.
                || self.trim_end > source.duration + 0.05
                || !source.fps.is_finite()
                || source.fps <= 0.
            {
                bail!("Invalid source timing or trim beyond source");
            }
        }
        self.export.output_dimensions()?;
        if !self.export.fps.is_finite()
            || !(1.0..=240.).contains(&self.export.fps)
            || self.export.crf > 51
        {
            bail!("Invalid export frame rate or quality");
        }
        if !self.imu_offset_seconds.is_finite()
            || !self.calibration.seam_blend_deg.is_finite()
            || !(0.1..=30.).contains(&self.calibration.seam_blend_deg)
        {
            bail!("Invalid stabilization or seam settings");
        }
        for lens in &self.calibration.lenses {
            if let Some(mei) = &lens.mei
                && (!mei.xi.is_finite()
                    || !(0.0..=10.).contains(&mei.xi)
                    || !mei
                        .focal
                        .iter()
                        .all(|v| v.is_finite() && *v > 0. && *v < 20.)
                    || !mei
                        .radial
                        .iter()
                        .chain(mei.tangential.iter())
                        .all(|v| v.is_finite()))
            {
                bail!("Invalid unified lens calibration");
            }
            if !lens
                .center
                .iter()
                .all(|v| v.is_finite() && (-1.0..=2.).contains(v))
                || !lens.radius.is_finite()
                || !(0.01..=2.).contains(&lens.radius)
                || !lens.fov.is_finite()
                || !(180.0..=240.).contains(&lens.fov)
                || !lens
                    .radial
                    .iter()
                    .chain(lens.rotation.iter())
                    .all(|v| v.is_finite())
            {
                bail!("Invalid lens calibration");
            }
            if lens.radial.len() > 16 {
                bail!("Lens polynomial exceeds 16 coefficients");
            }
            if !lens.radial.is_empty() {
                let mut previous = 0.;
                for i in 1..=128 {
                    let theta = lens.fov.to_radians() * 0.5 * i as f64 / 128.;
                    let value = lens
                        .radial
                        .iter()
                        .rev()
                        .fold(0., |sum, c| (sum + c) * theta);
                    if !value.is_finite() || value <= previous {
                        bail!("Lens radial polynomial must be positive and increasing");
                    }
                    previous = value;
                }
            }
        }
        if let Some(measurement) = &self.calibration.measurement {
            measurement
                .validate_for(&self.calibration)
                .context("Validate measured calibration evidence")?;
        }
        let mut previous = -1.;
        for key in &self.stabilization_keyframes {
            if !key.time.is_finite()
                || key.time < 0.
                || key.time <= previous
                || self
                    .source
                    .as_ref()
                    .is_some_and(|source| key.time > source.duration)
            {
                bail!("Invalid or unordered stabilization keyframes");
            }
            previous = key.time;
        }
        let mut previous = -1.;
        for key in &self.keyframes {
            let v = key.view;
            if !key.time.is_finite()
                || key.time < 0.
                || key.time <= previous
                || ![v.yaw, v.pitch, v.roll, v.fov]
                    .iter()
                    .all(|n| n.is_finite())
                || !(10.0..=170.).contains(&v.fov)
                || v.pitch.abs() > 90.
                || self
                    .source
                    .as_ref()
                    .is_some_and(|s| key.time > s.duration + 0.001)
            {
                bail!("Invalid or unordered camera keyframes");
            }
            previous = key.time;
        }
        Ok(())
    }
    /// Right-continuous step semantics: the event applies at its own timestamp.
    /// Before the first event (and for nonfinite queries), use the legacy baseline.
    pub fn stabilization_at(&self, time: f64) -> Stabilization {
        if !time.is_finite() {
            return self.stabilization;
        }
        let index = self
            .stabilization_keyframes
            .partition_point(|key| key.time <= time);
        if index == 0 {
            self.stabilization
        } else {
            self.stabilization_keyframes[index - 1].mode
        }
    }
    pub fn needs_stabilization(&self) -> bool {
        self.stabilization != Stabilization::Off
            || self
                .stabilization_keyframes
                .iter()
                .any(|key| key.mode != Stabilization::Off)
    }
    /// Exact timestamp replacement preserves nearby future/past mode events.
    /// Call validate before persisting externally supplied timestamps.
    pub fn set_stabilization_keyframe(&mut self, time: f64, mode: Stabilization) {
        self.stabilization_keyframes.retain(|key| key.time != time);
        self.stabilization_keyframes
            .push(StabilizationKeyframe { time, mode });
        self.stabilization_keyframes
            .sort_by(|a, b| a.time.total_cmp(&b.time));
    }
    pub fn view_at(&self, time: f64) -> View {
        let Some(first) = self.keyframes.first() else {
            return View::default();
        };
        if time <= first.time {
            return first.view;
        }
        let index = self.keyframes.partition_point(|key| key.time < time);
        let Some(b) = self.keyframes.get(index) else {
            return self.keyframes.last().unwrap().view;
        };
        if index == 0 {
            return first.view;
        }
        let a = &self.keyframes[index - 1];
        let span = b.time - a.time;
        let t = ((time - a.time) / span).clamp(0., 1.);
        let ease = t * t * (3. - 2. * t);
        let interpolate = |delta: fn(View, View) -> f64| {
            let change = delta(a.view, b.view);
            if !a.smooth_follow || !b.smooth_follow || span <= 1e-9 {
                return change * ease;
            }
            let velocity = change / span;
            let start = index
                .checked_sub(2)
                .and_then(|i| self.keyframes.get(i))
                .filter(|p| p.smooth_follow)
                .map_or(0., |p| {
                    follow_velocity(delta(p.view, a.view) / (a.time - p.time), velocity)
                });
            let end = self
                .keyframes
                .get(index + 1)
                .filter(|n| n.smooth_follow)
                .map_or(0., |n| {
                    follow_velocity(velocity, delta(b.view, n.view) / (n.time - b.time))
                });
            change * ease + span * t * (1. - t) * ((1. - t) * start - t * end)
        };
        View {
            yaw: a.view.yaw + interpolate(|a, b| yaw_delta(a.yaw, b.yaw)),
            pitch: a.view.pitch + interpolate(|a, b| b.pitch - a.pitch),
            roll: a.view.roll + yaw_delta(a.view.roll, b.view.roll) * ease,
            fov: a.view.fov + (b.view.fov - a.view.fov) * ease,
        }
    }
    pub fn set_keyframe(&mut self, time: f64, view: View) {
        self.keyframes.retain(|k| (k.time - time).abs() > 0.001);
        self.keyframes.push(Keyframe::new(time, view));
        self.keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let parent = std::fs::canonicalize(
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new(".")),
        )
        .context("Resolve project folder")?;
        let target = parent.join(path.file_name().context("Project filename is missing")?);
        let mut stored = self.clone();
        // Old v1 readers must reject newly saved timed-mode projects instead of
        // silently ignoring their stabilization events and exporting wrong frames.
        // A v2 reader would silently substitute the generic table for a file-specific
        // Standard correction. Reserve v3 for snapshots including a field-145 pair.
        stored.version = if !stored.export.enhancement.is_disabled() {
            4
        } else if stored.calibration.embedded_guard.is_some() {
            3
        } else {
            2
        };
        if let Some(source) = stored.source.as_mut() {
            source.path = resolve_path(&source.path)?;
            if same_path(&source.path, &target) {
                bail!("A project must not overwrite its source video");
            }
            if let Ok(relative) = source.path.strip_prefix(&parent) {
                source.path = relative.to_owned();
            }
            if let Some(second) = source.second_path.as_mut() {
                *second = resolve_path(second)?;
                if same_path(second, &target) {
                    bail!("A project must not overwrite its second source video");
                }
                if let Ok(relative) = second.strip_prefix(&parent) {
                    *second = relative.to_owned();
                }
            }
        }
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let temporary = parent.join(format!(".gyro-project-{}-{nonce}.tmp", std::process::id()));
        let result = (|| -> Result<()> {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)
                .context("Create project temporary file")?;
            let bytes = if stored.version == 4 {
                let mut value = serde_json::to_value(&stored)?;
                value["required_features"] = serde_json::to_value(RequiredFeatures {
                    export_enhancement: true,
                    embedded_guard: stored.calibration.embedded_guard.is_some(),
                })?;
                serde_json::to_vec_pretty(&value)?
            } else {
                serde_json::to_vec_pretty(&stored)?
            };
            file.write_all(&bytes).context("Write project")?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&temporary, &target).context("Replace project")?;
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        result
    }
    pub fn load(path: &Path) -> Result<Self> {
        let path = std::fs::canonicalize(path).context("Resolve project file")?;
        if std::fs::metadata(&path)?.len() > 16 * 1024 * 1024 {
            bail!("Project exceeds the 16 MiB limit");
        }
        let bytes = std::fs::read(&path)?;
        // Preserve duplicate-field rejection in the typed project, rather than
        // normalizing it through a JSON map before validating file contracts.
        let mut project: Self = serde_json::from_slice(&bytes)?;
        let value: serde_json::Value = serde_json::from_slice(&bytes)?;
        if matches!(project.version, 1..=3)
            && (project.version == 3) != project.calibration.embedded_guard.is_some()
        {
            bail!(
                "Project v3 must contain the saved INSV guard pair. Older projects cannot carry this data."
            );
        }
        if project.version == 4 {
            let required: RequiredFeatures = serde_json::from_value(
                value
                    .get("required_features")
                    .cloned()
                    .context("Project v4 is missing required_features")?,
            )
            .context("Invalid project v4 feature declaration")?;
            if !required.export_enhancement
                || project.export.enhancement.is_disabled()
                || required.embedded_guard != project.calibration.embedded_guard.is_some()
            {
                bail!(
                    "Project v4 requires enabled export enhancement and its declared embedded guard data"
                );
            }
        } else if !project.export.enhancement.is_disabled()
            || value.get("required_features").is_some()
        {
            bail!(
                "Export enhancement requires project v4; older versions cannot carry these settings"
            );
        }
        project.validate()?;
        if let Some(source) = project.source.as_mut() {
            let parent = path.parent().unwrap_or(Path::new("."));
            if source.path.is_relative() {
                source.path = parent.join(&source.path);
            }
            if let Some(second) = source.second_path.as_mut()
                && second.is_relative()
            {
                *second = parent.join(&second);
            }
        }
        Ok(project)
    }
}

fn resolve_path(path: &Path) -> Result<PathBuf> {
    Ok(std::fs::canonicalize(path).or_else(|_| std::path::absolute(path))?)
}
fn same_path(a: &Path, b: &Path) -> bool {
    match (resolve_path(a), resolve_path(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn yaw_takes_short_path() {
        let p = Project {
            keyframes: vec![
                Keyframe {
                    smooth_follow: false,
                    time: 0.,
                    view: View {
                        yaw: 179.,
                        ..Default::default()
                    },
                },
                Keyframe {
                    smooth_follow: false,
                    time: 2.,
                    view: View {
                        yaw: -179.,
                        ..Default::default()
                    },
                },
            ],
            ..Default::default()
        };
        assert!((p.view_at(1.).yaw - 180.).abs() < 1e-9);
    }
    #[test]
    fn rejects_invalid_ranges_and_dimensions() {
        let mut p = Project {
            trim_end: f64::NAN,
            ..Default::default()
        };
        assert!(p.validate().is_err());
        p.trim_end = 2.;
        p.export.width = 1919;
        assert!(p.validate().is_err());
    }

    #[test]
    fn stabilization_events_step_at_exact_times_and_default_before_first() {
        let mut project = Project {
            stabilization: Stabilization::Horizon,
            ..Project::default()
        };
        assert!(project.needs_stabilization());
        project.set_stabilization_keyframe(2., Stabilization::Off);
        project.set_stabilization_keyframe(4., Stabilization::Lock);
        assert_eq!(project.stabilization_at(1.999), Stabilization::Horizon);
        assert_eq!(project.stabilization_at(2.), Stabilization::Off);
        assert_eq!(project.stabilization_at(3.999), Stabilization::Off);
        assert_eq!(project.stabilization_at(4.), Stabilization::Lock);
        assert_eq!(project.stabilization_at(f64::NAN), Stabilization::Horizon);
        project.set_stabilization_keyframe(2., Stabilization::Lock);
        assert_eq!(project.stabilization_keyframes.len(), 2);
        assert_eq!(project.stabilization_at(2.), Stabilization::Lock);
        project.validate().unwrap();
        let mut legacy_json = serde_json::to_value(&project).unwrap();
        legacy_json["version"] = serde_json::json!(1);
        legacy_json
            .as_object_mut()
            .unwrap()
            .remove("stabilization_keyframes");
        let legacy: Project = serde_json::from_value(legacy_json).unwrap();
        assert_eq!(legacy.version, 1);
        assert_eq!(Project::default().version, 2);
        assert!(legacy.stabilization_keyframes.is_empty());
        assert_eq!(legacy.stabilization_at(9.), Stabilization::Horizon);
    }

    #[test]
    fn stabilization_events_reject_nonfinite_negative_duplicate_and_unordered_times() {
        for times in [[f64::NAN, 1.], [-1., 1.], [1., 1.], [2., 1.]] {
            let project = Project {
                stabilization_keyframes: times
                    .into_iter()
                    .map(|time| StabilizationKeyframe {
                        time,
                        mode: Stabilization::Lock,
                    })
                    .collect(),
                ..Project::default()
            };
            assert!(project.validate().is_err(), "{times:?}");
        }
        let mut project = Project::default();
        assert!(!project.needs_stabilization());
        project.set_stabilization_keyframe(1., Stabilization::Horizon);
        assert!(project.needs_stabilization());
    }

    struct ProjectFiles(std::path::PathBuf);

    impl ProjectFiles {
        fn new() -> Self {
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let folder = std::env::temp_dir().join(format!(
                "gyro-enhancement-project-{}-{nonce}",
                std::process::id()
            ));
            std::fs::create_dir(&folder).unwrap();
            Self(folder)
        }

        fn write(&self, name: &str, value: &serde_json::Value) -> std::path::PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
            path
        }
    }

    impl Drop for ProjectFiles {
        fn drop(&mut self) {
            if let Ok(entries) = std::fs::read_dir(&self.0) {
                for entry in entries.flatten() {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
            let _ = std::fs::remove_dir(&self.0);
        }
    }

    #[test]
    fn enabled_enhancement_uses_v4_but_in_memory_toggles_and_legacy_off_remain_valid() {
        use crate::enhancement::{Denoise, Upscale};
        let files = ProjectFiles::new();
        let path = files.0.join("enhanced.gyro");
        let mut project = Project::default();
        assert!(
            serde_json::to_value(&project).unwrap()["export"]
                .get("enhancement")
                .is_none()
        );
        project.export.enhancement.denoise = Denoise::Light;
        project.export.enhancement.upscale = Upscale::X15;
        project.validate().unwrap();
        assert_eq!(
            project.version, 2,
            "Editing does not mutate a source file version"
        );
        project.save(&path).unwrap();
        let saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(saved["version"], 4);
        assert_eq!(saved["required_features"]["export_enhancement"], true);
        assert_eq!(saved["required_features"]["embedded_guard"], false);
        let mut restored = Project::load(&path).unwrap();
        assert_eq!(restored.export.enhancement, project.export.enhancement);
        assert_eq!(restored.export.output_dimensions().unwrap(), (2880, 1620));
        restored.export.enhancement = Default::default();
        restored.validate().unwrap();
        restored.save(&path).unwrap();
        let disabled: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(disabled["version"], 2);
        assert!(disabled.get("required_features").is_none());
        assert!(disabled["export"].get("enhancement").is_none());
        for version in [1, 2] {
            let mut value = disabled.clone();
            value["version"] = serde_json::json!(version);
            assert!(Project::load(&files.write(&format!("legacy-{version}.gyro"), &value)).is_ok());
        }
    }

    #[test]
    fn v4_feature_manifest_prevents_silent_effect_or_embedded_curve_loss() {
        use crate::enhancement::Denoise;
        use crate::telemetry::EmbeddedOpticalProfile;
        let files = ProjectFiles::new();
        let mut project = Project::default();
        project.calibration.camera = CameraModel::X5;
        project.calibration.lens_type = Some(113);
        project.calibration.guard = LensGuard::Premium;
        let profiles: Vec<_> = [("bare", 0.03), ("ProtectorS", 0.031)]
            .map(|(name, slope)| EmbeddedOpticalProfile {
                name: name.into(),
                polynomial: Some([0., slope, 0., 0., 0., 0.]),
                full_fov_degrees: Some(200.),
            })
            .into();
        project.calibration.embedded_guard = crate::optics::EmbeddedGuard::from_profiles(
            &project.calibration,
            LensGuard::Premium,
            &profiles,
        );
        assert!(project.calibration.embedded_guard.is_some());
        // A disabled curve pair is still provenance that must survive saving.
        let base_path = files.0.join("embedded-v3.gyro");
        project.save(&base_path).unwrap();
        assert_eq!(Project::load(&base_path).unwrap().version, 3);
        project.export.enhancement.denoise = Denoise::Medium;
        let path = files.0.join("embedded-v4.gyro");
        project.save(&path).unwrap();
        let saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(saved["required_features"]["embedded_guard"], true);
        assert!(
            Project::load(&path)
                .unwrap()
                .calibration
                .embedded_guard
                .is_some()
        );

        for (index, field) in [
            "manifest",
            "flag",
            "curve",
            "effects",
            "off",
            "old-version",
            "unknown-version",
        ]
        .into_iter()
        .enumerate()
        {
            let mut altered = saved.clone();
            match field {
                "manifest" => {
                    altered.as_object_mut().unwrap().remove("required_features");
                }
                "flag" => {
                    altered["required_features"]
                        .as_object_mut()
                        .unwrap()
                        .remove("embedded_guard");
                }
                "curve" => {
                    altered["calibration"]
                        .as_object_mut()
                        .unwrap()
                        .remove("embedded_guard");
                }
                "effects" => {
                    altered["export"]
                        .as_object_mut()
                        .unwrap()
                        .remove("enhancement");
                }
                "off" => {
                    altered["export"]["enhancement"] =
                        serde_json::json!({"denoise":"Off","upscale":"Off","sharpen":false});
                }
                "old-version" => {
                    altered["version"] = serde_json::json!(3);
                }
                "unknown-version" => {
                    altered["version"] = serde_json::json!(5);
                }
                _ => unreachable!(),
            }
            assert!(
                Project::load(&files.write(&format!("invalid-{index}.gyro"), &altered)).is_err(),
                "{field}"
            );
        }
        // Even without the v4 manifest, a legacy file must not ignore effects.
        let mut downgraded = saved;
        downgraded
            .as_object_mut()
            .unwrap()
            .remove("required_features");
        downgraded["version"] = serde_json::json!(3);
        assert!(Project::load(&files.write("downgraded.gyro", &downgraded)).is_err());
    }
}
