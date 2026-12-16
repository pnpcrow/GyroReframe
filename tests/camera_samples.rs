//! Optional real-camera smoke tests. No camera files or second-lens paths are baked in.
//!
//! Keep the X3's original sibling filenames together, then set GYROREFRAME_TEST_X3.
//! Set GYROREFRAME_TEST_X5 to a dual-track X5 file. These tests remain ignored in CI.
use anyhow::{Context, Result, ensure};
use gyro_reframe::{
    import::open_media,
    media,
    model::{CameraModel, Codec, Keyframe, Project, SourceLayout, View},
    render,
};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::AtomicBool,
    time::{SystemTime, UNIX_EPOCH},
};

struct Sandbox {
    root: PathBuf,
    parent: PathBuf,
}
impl Sandbox {
    fn new(model: CameraModel) -> Result<Self> {
        let parent = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-artifacts");
        fs::create_dir_all(&parent)?;
        let parent = fs::canonicalize(parent)?;
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let root = parent.join(format!(
            "camera-sample-{model:?}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&root)?;
        Ok(Self { root, parent })
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        // Only remove this test's fresh resolved child, never the source sample directory.
        if let Ok(resolved) = fs::canonicalize(&self.root)
            && resolved.parent() == Some(self.parent.as_path())
            && resolved
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("camera-sample-"))
        {
            let _ = fs::remove_dir_all(resolved);
        }
    }
}

fn probe_export(path: &Path) -> Result<Value> {
    let mut command = Command::new(media::tool_path("ffprobe")?);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    let output=command.args(["-v","error","-count_frames","-show_entries",
        "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration,start_time:format=duration",
        "-of","json"]).arg(path).output().context("Probe the actual encoded camera export")?;
    ensure!(
        output.status.success(),
        "Export FFprobe failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).context("Read actual export stream/frame metadata")
}

fn number(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|text| text.parse().ok()))
}

fn inspect_camera_sample(
    variable: &str,
    expected_model: CameraModel,
    expected_layout: SourceLayout,
) -> Result<()> {
    let path = PathBuf::from(
        std::env::var_os(variable)
            .with_context(|| format!("Set {variable} to a local real-camera INSV sample"))?,
    );
    let imported = open_media(&path, None)
        .with_context(|| format!("Import real {expected_model:?} source"))?;
    let mut project = imported.project;
    let telemetry = imported.telemetry;
    let source = project
        .source
        .as_ref()
        .context("Imported camera source missing")?;
    ensure!(
        telemetry.camera == expected_model,
        "Expected {expected_model:?}, parsed {:?}",
        telemetry.camera
    );
    ensure!(
        source.layout == expected_layout,
        "Expected {expected_layout:?}, resolved {:?}",
        source.layout
    );
    ensure!(
        project.calibration.camera == expected_model,
        "Imported optical profile lost camera identity"
    );
    ensure!(
        source.duration > 1.25,
        "Sample must contain the selected 0.25–1.25 second range"
    );
    match expected_layout {
        SourceLayout::DualFiles => ensure!(
            source
                .second_path
                .as_ref()
                .is_some_and(|path| path.is_file()),
            "X3 original-named second lens was not found"
        ),
        SourceLayout::DualTracks => {
            ensure!(
                source.second_path.is_none(),
                "A dual-track sample should not acquire an unrelated sibling"
            );
            ensure!(
                media::probe(&source.path)?.video_streams == 2,
                "Expected both physical X5 lens tracks"
            );
            if let Some(rear_first) = telemetry.provenance.video_track_rear_first {
                ensure!(
                    source.rear_first == rear_first,
                    "Import lost the recorded physical lens order"
                );
            }
        }
        _ => unreachable!("Only real X3 paired files and X5 dual tracks are requested"),
    }
    ensure!(!telemetry.samples.is_empty(), "No IMU samples parsed");
    ensure!(
        !telemetry.exposures.is_empty(),
        "No exposure samples parsed"
    );
    ensure!(
        telemetry.provenance.orientation_usable,
        "Parsed IMU lacks usable clock/scale/axis evidence: {:?}",
        telemetry.warnings
    );
    ensure!(
        telemetry.provenance.exposure_clock_usable,
        "Exposure table is not usable as a frame clock: {:?}",
        telemetry.warnings
    );
    ensure!(
        telemetry
            .samples
            .iter()
            .all(|sample| sample.timestamp.is_finite()
                && sample
                    .gyro
                    .iter()
                    .chain(sample.accel.iter())
                    .all(|value| value.is_finite())),
        "Nonfinite IMU values"
    );
    ensure!(
        telemetry
            .exposures
            .iter()
            .all(|exposure| exposure.timestamp.is_finite()
                && exposure.duration.is_finite()
                && exposure.duration > 0.),
        "Invalid exposure timing"
    );
    let mut acceleration = telemetry
        .samples
        .iter()
        .map(|sample| {
            sample
                .accel
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt()
        })
        .collect::<Vec<_>>();
    acceleration.sort_by(f64::total_cmp);
    let median_acceleration = acceleration[acceleration.len() / 2];
    // High-frequency vibration contributes positively to |a| even when its VECTOR
    // mean is zero. Motorcycle footage is not a static 1g magnitude fixture.
    // Compare low-frequency 100ms vector means; retain raw magnitudes in evidence.
    let first_time = telemetry.samples[0].timestamp;
    let mut acceleration_windows = Vec::new();
    let mut bucket = 0_i64;
    let mut sum = glam::DVec3::ZERO;
    let mut count = 0;
    for sample in &telemetry.samples {
        let current = ((sample.timestamp - first_time) / 0.1).floor() as i64;
        if current != bucket {
            if count >= 3 {
                acceleration_windows.push((sum / count as f64).length());
            }
            bucket = current;
            sum = glam::DVec3::ZERO;
            count = 0;
        }
        sum += glam::DVec3::from_array(sample.accel);
        count += 1;
    }
    ensure!(
        !acceleration_windows.is_empty(),
        "No complete acceleration windows"
    );
    acceleration_windows.sort_by(f64::total_cmp);
    let median_vector_acceleration = acceleration_windows[acceleration_windows.len() / 2];
    ensure!(
        (4.9..=19.62).contains(&median_vector_acceleration),
        "100ms vector-mean acceleration {median_vector_acceleration} m/s² is outside a broad 0.5–2g sanity band"
    );
    for time in [
        0.,
        0.25,
        0.75,
        1.25,
        source.duration * 0.5,
        (source.duration - 0.01).max(0.),
    ] {
        for quaternion in [
            telemetry.orientation_at(time),
            telemetry.frame_orientation_at_fps(time, source.fps, project.imu_offset_seconds),
        ] {
            ensure!(
                quaternion.is_finite() && (quaternion.length() - 1.).abs() < 1e-8,
                "Invalid orientation at source time {time}"
            );
        }
    }
    let sandbox = Sandbox::new(expected_model)?;
    let protected_paths = std::iter::once(source.path.as_path())
        .chain(source.second_path.as_deref())
        .map(|path| -> Result<_> {
            let path = fs::canonicalize(path)?;
            ensure!(
                !path.starts_with(&sandbox.root),
                "Source must be outside the cleanup fixture"
            );
            let metadata = fs::metadata(&path)?;
            Ok((path, metadata.len(), metadata.modified()?))
        })
        .collect::<Result<Vec<_>>>()?;
    let decoded = media::decode_frame(source, 0.25, 128)?;
    ensure!(decoded.valid(), "Actual dual-lens RGB decode is invalid");
    ensure!(
        decoded.width == decoded.height * 2,
        "Actual square lenses were not packed as front/rear"
    );
    let native_fps = source.fps;
    let orientation =
        telemetry.frame_orientation_at_fps(0.25, native_fps, project.imu_offset_seconds);
    let preview = render::render(&decoded, &project, 0.25, 160, 90, orientation);
    let black_fraction = preview
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|pixel| pixel.iter().all(|value| *value <= 3))
        .count() as f64
        / (preview.width * preview.height) as f64;
    ensure!(
        black_fraction < 0.99,
        "Reduced perspective is almost entirely black ({black_fraction:.3}); this is a decode/projection smoke failure, not a stitching-quality metric"
    );

    project.trim_start = 0.25;
    project.trim_end = 1.25;
    project.export.width = 320;
    project.export.height = 180;
    project.export.fps = 12.;
    project.export.codec = Codec::H264;
    project.export.crf = 28;
    project.keyframes = vec![
        Keyframe {
            smooth_follow: false,
            time: 0.25,
            view: View {
                yaw: 10.,
                pitch: -5.,
                roll: 3.,
                fov: 80.,
            },
        },
        Keyframe {
            smooth_follow: false,
            time: 0.75,
            view: View {
                yaw: 35.,
                pitch: 10.,
                roll: -2.,
                fov: 65.,
            },
        },
        Keyframe {
            smooth_follow: false,
            time: 1.25,
            view: View {
                yaw: 55.,
                pitch: 0.,
                roll: 5.,
                fov: 100.,
            },
        },
    ];
    project.validate()?;
    let saved = sandbox.root.join("real-camera.gyro");
    project.save(&saved)?;
    let restored = Project::load(&saved)?;
    restored.validate()?;
    ensure!(
        restored.calibration.camera == expected_model,
        "Save/load changed camera profile"
    );
    let restored_source = restored
        .source
        .as_ref()
        .context("Reloaded source missing")?;
    ensure!(
        restored_source.layout == expected_layout,
        "Save/load changed source layout"
    );
    ensure!(
        restored_source.rear_first == project.source.as_ref().unwrap().rear_first,
        "Save/load changed lens order"
    );
    ensure!(
        fs::canonicalize(&restored_source.path)? == protected_paths[0].0,
        "Save/load changed primary source path"
    );
    if protected_paths.len() == 2 {
        ensure!(
            fs::canonicalize(
                restored_source
                    .second_path
                    .as_ref()
                    .context("Reloaded second lens missing")?
            )? == protected_paths[1].0,
            "Save/load changed second lens path"
        );
    }
    for time in [0.25, 0.5, 0.75, 1., 1.25] {
        ensure!(
            restored.view_at(time) == project.view_at(time),
            "Save/load changed camera/FOV path at {time}"
        );
    }
    let output = sandbox.root.join("real-camera-export.mp4");
    media::export(
        &restored,
        &output,
        Some(&telemetry),
        |_| {},
        &AtomicBool::new(false),
    )?;
    let export = probe_export(&output)?;
    let streams = export["streams"]
        .as_array()
        .context("Export streams missing")?;
    let video = streams
        .iter()
        .find(|stream| stream["codec_type"] == "video")
        .context("Export video missing")?;
    ensure!(
        video["codec_name"] == "h264",
        "Selected H264 codec was not used"
    );
    ensure!(
        video["width"] == 320 && video["height"] == 180,
        "Export dimensions differ from the selected reframe"
    );
    ensure!(
        number(&video["nb_read_frames"]) == Some(12.),
        "Expected exactly 12 decoded output video frames: {video}"
    );
    let rate = video["avg_frame_rate"]
        .as_str()
        .context("Export video frame rate missing")?;
    let (numerator, denominator) = rate
        .split_once('/')
        .context("Export frame rate is not a rational")?;
    let fps = numerator.parse::<f64>()? / denominator.parse::<f64>()?;
    ensure!(
        fps.is_finite() && (fps - 12.).abs() < 1e-6,
        "Export frame rate is {rate}, expected 12 fps"
    );
    let video_duration = number(&video["duration"]).context("Export video duration missing")?;
    ensure!(
        (video_duration - 1.).abs() < 0.12,
        "Video duration differs from the selected one-second range: {video_duration}"
    );
    let duration = number(&export["format"]["duration"]).context("Export duration missing")?;
    ensure!(
        (duration - 1.).abs() < 0.12,
        "Selected one-second range exported with duration {duration}"
    );
    let audio = streams
        .iter()
        .find(|stream| stream["codec_type"] == "audio");
    ensure!(
        audio.is_some() == imported.has_audio,
        "Source/export audio presence differs"
    );
    if let Some(audio) = audio {
        ensure!(audio["codec_name"] == "aac", "Expected MP4 AAC audio");
        let audio_duration =
            number(&audio["duration"]).context("Export audio duration unavailable")?;
        ensure!(
            (audio_duration - 1.).abs() < 0.12,
            "Trimmed audio duration differs: {audio_duration}"
        );
        ensure!(
            number(&audio["start_time"]).unwrap_or(0.).abs() < 0.05,
            "Trimmed audio did not start near zero"
        );
    }
    for (path, length, modified) in protected_paths {
        let metadata = fs::metadata(path)?;
        ensure!(
            metadata.len() == length && metadata.modified()? == modified,
            "A source sample changed during read/render/save/export"
        );
    }
    eprintln!(
        "{}",
        serde_json::json!({"camera":format!("{expected_model:?}"),"layout":format!("{expected_layout:?}"),
        "imu_samples":telemetry.samples.len(),"exposures":telemetry.exposures.len(),"orientation_usable":telemetry.provenance.orientation_usable,
        "exposure_clock_usable":telemetry.provenance.exposure_clock_usable,"median_raw_acceleration_m_s2":median_acceleration,"median_100ms_vector_acceleration_m_s2":median_vector_acceleration,
        "rear_first":restored_source.rear_first,"track_order_metadata_source":telemetry.provenance.video_track_order_source,
        "reduced_preview_black_fraction":black_fraction,"project_roundtrip":true,"export":export,
        "warnings":telemetry.warnings,"scope":"transport/timing/render smoke; no manufacturer or seam-quality equivalence claimed"})
    );
    Ok(())
}

#[test]
#[ignore = "requires GYROREFRAME_TEST_X3 and the original-named sibling INSV pair"]
fn real_x3_pair_import_imu_render_project_and_h264_audio_export() -> Result<()> {
    inspect_camera_sample(
        "GYROREFRAME_TEST_X3",
        CameraModel::X3,
        SourceLayout::DualFiles,
    )
}

#[test]
#[ignore = "requires GYROREFRAME_TEST_X5 pointing to a local dual-track INSV recording"]
fn real_x5_dual_tracks_import_imu_render_project_and_h264_audio_export() -> Result<()> {
    inspect_camera_sample(
        "GYROREFRAME_TEST_X5",
        CameraModel::X5,
        SourceLayout::DualTracks,
    )
}
