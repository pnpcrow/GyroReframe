//! Resolve native stream shapes and paired lens files before creating a project.
use crate::{
    media,
    model::*,
    telemetry::{self, Telemetry},
};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct MissingSecondLens {
    pub first: PathBuf,
}
impl std::fmt::Display for MissingSecondLens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "The square INSV track needs its second lens file: {}",
            self.first.display()
        )
    }
}
impl std::error::Error for MissingSecondLens {}
pub struct Imported {
    pub project: Project,
    pub telemetry: Telemetry,
    pub has_audio: bool,
}

fn slot(path: &Path) -> Option<u8> {
    let stem = path.file_stem()?.to_str()?;
    let mut fields = stem.rsplitn(3, '_');
    let sequence = fields.next()?;
    let stream = fields.next()?;
    let _prefix = fields.next()?;
    if sequence.is_empty() || !sequence.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    match stream {
        "00" => Some(0),
        "10" => Some(1),
        _ => None,
    }
}
fn sibling(path: &Path) -> Option<PathBuf> {
    let index = slot(path)?;
    let stem = path.file_stem()?.to_str()?;
    let (prefix, sequence) = stem.rsplit_once('_')?;
    let (prefix, _) = prefix.rsplit_once('_')?;
    let other = path.with_file_name(format!(
        "{prefix}_{}_{sequence}.{}",
        if index == 0 { "10" } else { "00" },
        path.extension()?.to_str()?
    ));
    other.is_file().then_some(other)
}
fn square(info: &media::MediaInfo) -> bool {
    (info.width as f64 / info.height as f64 - 1.).abs() < 0.02
}
fn inspect(path: &Path) -> Telemetry {
    telemetry::inspect(path).unwrap_or_else(|error| {
        let mut t = Telemetry::default();
        t.warnings.push(format!("INSV metadata: {error:#}"));
        t
    })
}

pub fn open_media(path: &Path, second: Option<&Path>) -> Result<Imported> {
    let mut path = std::fs::canonicalize(path).context("Resolve source file")?;
    let mut info = media::probe(&path)?;
    let is_insv = path
        .extension()
        .is_some_and(|e| e.to_string_lossy().eq_ignore_ascii_case("insv"));
    let mut second_path = None;
    let mut telemetry;
    let layout = if info.video_streams == 2 {
        if !square(&info) {
            bail!("Dual-track 360 sources require two square lens tracks");
        }
        if second.is_some() {
            bail!("This file already contains both lens tracks");
        }
        telemetry = inspect(&path);
        SourceLayout::DualTracks
    } else if info.video_streams != 1 {
        bail!("Expected one packed track or two lens tracks");
    } else if square(&info) && (is_insv || second.is_some()) {
        let mut other = second
            .map(Path::to_owned)
            .or_else(|| sibling(&path))
            .ok_or_else(|| MissingSecondLens {
                first: path.clone(),
            })?;
        other = std::fs::canonicalize(other).context("Resolve second lens file")?;
        if path == other {
            bail!("Select two different lens files");
        }
        let mut other_info = media::probe(&other)?;
        if other_info.video_streams != 1 || !square(&other_info) {
            bail!("The second lens must contain one square video track");
        }
        let mut first_telemetry = inspect(&path);
        let mut other_telemetry = inspect(&other);
        let first_has_trailer = first_telemetry.provenance.footer_version.is_some();
        let other_has_trailer = other_telemetry.provenance.footer_version.is_some();
        // Prefer the unique telemetry carrier, then the camera's explicit stream slot.
        let swap = if first_has_trailer != other_has_trailer {
            other_has_trailer
        } else {
            slot(&path) == Some(1) && slot(&other) == Some(0)
        };
        if swap {
            std::mem::swap(&mut path, &mut other);
            std::mem::swap(&mut info, &mut other_info);
            std::mem::swap(&mut first_telemetry, &mut other_telemetry);
        }
        if slot(&path).is_none() && first_has_trailer == other_has_trailer {
            first_telemetry.warnings.push("Paired files have no unique lens-order evidence; the selected first file is treated as lens 0. Verify the view before export.".into());
        }
        info.duration = info.duration.min(other_info.duration);
        second_path = Some(other);
        telemetry = first_telemetry;
        SourceLayout::DualFiles
    } else {
        if second.is_some() {
            bail!("Select square lens files for a paired source");
        }
        telemetry = inspect(&path);
        if is_insv {
            if (info.width as f64 / info.height as f64 - 2.).abs() > 0.04 {
                bail!("This INSV layout is not a horizontal 2:1 dual-fisheye track");
            }
            SourceLayout::DualFisheye
        } else {
            SourceLayout::Equirectangular
        }
    };
    let rear_first = layout == SourceLayout::DualTracks
        && telemetry.provenance.video_track_rear_first.unwrap_or(false);
    if layout == SourceLayout::DualTracks && telemetry.provenance.video_track_rear_first.is_none() {
        telemetry.warnings.push(
            "Video track lens order is undeclared; verify or swap the input tracks before export."
                .into(),
        );
    }
    let stabilization = if !telemetry.samples.is_empty() && telemetry.camera != CameraModel::Unknown
    {
        Stabilization::Horizon
    } else {
        Stabilization::Off
    };
    let mut project = Project {
        source: Some(MediaSource {
            rear_first,
            path,
            second_path,
            layout,
            duration: info.duration,
            fps: info.fps,
        }),
        trim_end: info.duration,
        stabilization,
        calibration: telemetry.calibration.clone().unwrap_or_default(),
        ..Default::default()
    };
    project.export.fps = info.fps;
    media::validate_layout(
        project
            .source
            .as_ref()
            .context("Imported source is missing")?,
        &info,
        0.,
        Some(project.trim_end),
    )?;
    project.validate()?;
    Ok(Imported {
        project,
        telemetry,
        has_audio: info.has_audio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stream_slot_is_right_anchored_and_excludes_proxies() {
        assert_eq!(
            slot(Path::new("PRO_VID_20251010_111222_10_003.insv")),
            Some(1)
        );
        assert_eq!(
            slot(Path::new("VID_10_20251010_111222_00_003.insv")),
            Some(0)
        );
        assert_eq!(slot(Path::new("VID_20251010_111222_11_003.insv")), None);
        assert_eq!(slot(Path::new("VID_20251010_111222_01_003.insv")), None);
    }

    fn fixture_directory(label: &str) -> Result<PathBuf> {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/test-artifacts/import")
            .join(format!("{label}-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&directory)?;
        Ok(directory)
    }

    fn write_color(path: &Path, size: &str, fps: &str, color: &str) -> Result<()> {
        let filter = format!("color=c={color}:size={size}:rate={fps}:duration=0.6");
        let mut command = std::process::Command::new(media::tool_path("ffmpeg")?);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }
        let result = command
            .args(["-v", "error", "-nostdin", "-n", "-f", "lavfi", "-i"])
            .arg(filter)
            .args([
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "mp4",
            ])
            .arg(path)
            .output()
            .context("Create colored INSV import fixture")?;
        if !result.status.success() {
            bail!(
                "Import fixture FFmpeg: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
        Ok(())
    }

    fn colored_pair(directory: &Path) -> Result<(PathBuf, PathBuf)> {
        // The prefix deliberately contains _10_: only the final stream token
        // before the sequence is allowed to select/swap the pair.
        let primary = directory.join("PRO_VID_10_20251010_111222_00_003.insv");
        let secondary = directory.join("PRO_VID_10_20251010_111222_10_003.insv");
        write_color(&primary, "64x64", "10", "red")?;
        write_color(&secondary, "64x64", "10", "blue")?;
        Ok((primary, secondary))
    }

    fn assert_primary_red_secondary_blue(
        imported: &Imported,
        primary: &Path,
        secondary: &Path,
    ) -> Result<()> {
        let source = imported
            .project
            .source
            .as_ref()
            .context("Imported project source")?;
        assert_eq!(source.layout, SourceLayout::DualFiles);
        assert_eq!(source.path, std::fs::canonicalize(primary)?);
        assert_eq!(
            source.second_path.as_deref(),
            Some(std::fs::canonicalize(secondary)?.as_path())
        );
        assert!(
            !source.rear_first,
            "Track reversal is separate from normalized split-file ordering"
        );
        let frame = media::decode_frame(source, 0., 64)?;
        assert_eq!((frame.width, frame.height), (128, 64));
        let pixel = |x: usize| &frame.data[(32 * 128 + x) * 3..(32 * 128 + x) * 3 + 3];
        assert!(
            pixel(32)[0] > 180 && pixel(32)[2] < 40,
            "Primary/left lens must contain red pixels"
        );
        assert!(
            pixel(96)[2] > 180 && pixel(96)[0] < 40,
            "Secondary/right lens must contain blue pixels"
        );
        Ok(())
    }

    #[test]
    #[ignore = "Requires local FFmpeg/FFprobe with libx264"]
    fn ffmpeg_square_insv_without_sibling_returns_typed_missing_second_lens() -> Result<()> {
        let directory = fixture_directory("missing-second")?;
        let first = directory.join("VID_20251010_111222_00_001.insv");
        write_color(&first, "64x64", "10", "red")?;
        let error = open_media(&first, None)
            .err()
            .context("Single square INSV must request its companion")?;
        let missing = error
            .downcast_ref::<MissingSecondLens>()
            .context("Missing sibling must preserve the typed dialog trigger")?;
        assert_eq!(missing.first, std::fs::canonicalize(first)?);
        Ok(())
    }

    #[test]
    #[ignore = "Requires local FFmpeg/FFprobe with libx264"]
    fn ffmpeg_opening_stream_10_normalizes_right_anchored_pair_and_pixel_order() -> Result<()> {
        let directory = fixture_directory("automatic-order")?;
        let (primary, secondary) = colored_pair(&directory)?;
        let imported = open_media(&secondary, None)?;
        assert_primary_red_secondary_blue(&imported, &primary, &secondary)
    }

    #[test]
    #[ignore = "Requires local FFmpeg/FFprobe with libx264"]
    fn ffmpeg_explicit_second_file_normalizes_either_selection_order() -> Result<()> {
        let directory = fixture_directory("explicit-order")?;
        let (primary, secondary) = colored_pair(&directory)?;
        for (first, second) in [(&secondary, &primary), (&primary, &secondary)] {
            let imported = open_media(first, Some(second))?;
            assert_primary_red_secondary_blue(&imported, &primary, &secondary)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "Requires local FFmpeg/FFprobe with libx264"]
    fn ffmpeg_single_two_to_one_insv_is_packed_dual_fisheye() -> Result<()> {
        let directory = fixture_directory("packed")?;
        let path = directory.join("VID_20251010_111222_00_004.insv");
        write_color(&path, "128x64", "10", "green")?;
        let imported = open_media(&path, None)?;
        let source = imported.project.source.context("Packed source")?;
        assert_eq!(source.layout, SourceLayout::DualFisheye);
        assert!(source.second_path.is_none());
        assert!(!source.rear_first);
        assert_eq!(source.path, std::fs::canonicalize(path)?);
        Ok(())
    }

    #[test]
    #[ignore = "Requires local FFmpeg/FFprobe with libx264"]
    fn ffmpeg_paired_insv_rejects_mismatched_dimensions_and_frame_rates() -> Result<()> {
        let directory = fixture_directory("invalid-pairs")?;
        let first = directory.join("VID_20251010_111222_00_005.insv");
        let large = directory.join("VID_20251010_111222_10_006.insv");
        let fast = directory.join("VID_20251010_111222_10_007.insv");
        write_color(&first, "64x64", "10", "red")?;
        write_color(&large, "96x96", "10", "blue")?;
        write_color(&fast, "64x64", "20", "blue")?;
        for (second, expected) in [(&large, "matching square"), (&fast, "same frame rate")] {
            let error = open_media(&first, Some(second))
                .err()
                .context("Incompatible lens pair must be rejected during import")?;
            assert!(
                error.to_string().contains(expected),
                "Unexpected rejection: {error:#}"
            );
        }
        Ok(())
    }
}
