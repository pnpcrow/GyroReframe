//! Public-API tracking regressions through real FFmpeg decode and spherical projection.
//! Run ignored cases explicitly: cargo test --test tracking_pipeline -- --ignored --nocapture
use anyhow::{Context, Result, ensure};
use gyro_reframe::{
    media,
    model::{Keyframe, MediaSource, Project, SourceLayout, View},
    render, tracking,
};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Mutex, atomic::AtomicBool},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

const WIDTH: usize = 720;
const HEIGHT: usize = 360;
const FPS: f64 = 4.;
const CENTERS: [i32; 8] = [706, 710, 715, 718, 722, 727, 730, 734];
const START: f64 = 0.25;
const END: f64 = 1.75;
const PATCH_HALF: i32 = 24;

struct Sandbox {
    root: PathBuf,
    parent: PathBuf,
}
impl Sandbox {
    fn new() -> Result<Self> {
        let parent = std::env::current_dir()?.join("target/test-artifacts");
        fs::create_dir_all(&parent)?;
        let parent = fs::canonicalize(parent)?;
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let root = parent.join(format!("tracking-pipeline-{}-{nonce}", std::process::id()));
        fs::create_dir(&root)?;
        Ok(Self { root, parent })
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        // Verify the resolved absolute cleanup target is our newly-created workspace child.
        if let Ok(resolved) = fs::canonicalize(&self.root)
            && resolved.parent() == Some(self.parent.as_path())
            && resolved
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("tracking-pipeline-"))
        {
            let _ = fs::remove_dir_all(resolved);
        }
    }
}

fn hash(x: i32, y: i32) -> f64 {
    let mut value =
        (x as u32).wrapping_mul(0x9e37_79b9) ^ (y as u32).wrapping_mul(0x85eb_ca6b) ^ 0x42da_7b15;
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    45. + (value % 190) as f64
}

fn texture(dx: i32, dy: i32) -> u8 {
    // Four-pixel coherent cells keep a one-pixel shift correlated, while independent
    // hashed cells make another part of the target distinguishable from the template.
    let x = (dx + PATCH_HALF) as f64 / 4.;
    let y = (dy + PATCH_HALF) as f64 / 4.;
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x.fract(), y.fract());
    let top = hash(ix, iy) * (1. - fx) + hash(ix + 1, iy) * fx;
    let bottom = hash(ix, iy + 1) * (1. - fx) + hash(ix + 1, iy + 1) * fx;
    (top * (1. - fy) + bottom * fy).round() as u8
}

fn fixture_frame(index: usize, flat: bool) -> Vec<u8> {
    let mut pixels = vec![32; WIDTH * HEIGHT * 3];
    if !flat {
        for dy in -PATCH_HALF..=PATCH_HALF {
            for dx in -PATCH_HALF..=PATCH_HALF {
                let x = (CENTERS[index] + dx).rem_euclid(WIDTH as i32) as usize;
                let y = (HEIGHT as i32 / 2 + dy) as usize;
                let at = (y * WIDTH + x) * 3;
                pixels[at..at + 3].fill(texture(dx, dy));
            }
        }
    }
    pixels
}

fn encode_fixture(path: &Path, flat: bool) -> Result<()> {
    encode_fixture_with_disappearance(path, flat, None)
}

fn encode_fixture_with_disappearance(
    path: &Path,
    flat: bool,
    hide_after: Option<usize>,
) -> Result<()> {
    let mut command = Command::new(media::tool_path("ffmpeg")?);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    command
        .args([
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "720x360",
            "-framerate",
            "4",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-pix_fmt",
            "bgr0",
            "-threads",
            "1",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .context("Start synthetic tracking fixture encoder")?;
    let stderr = child
        .stderr
        .take()
        .context("Capture fixture encoder stderr")?;
    let diagnostics = thread::spawn(move || {
        let mut tail = Vec::new();
        let mut reader = stderr;
        let mut buffer = [0; 4096];
        while let Ok(count) = reader.read(&mut buffer) {
            if count == 0 {
                break;
            }
            tail.extend_from_slice(&buffer[..count]);
            if tail.len() > 16_384 {
                tail.drain(..tail.len() - 16_384);
            }
        }
        String::from_utf8_lossy(&tail).into_owned()
    });
    let mut input = child.stdin.take().context("Open fixture raw-frame pipe")?;
    let written = (|| -> Result<()> {
        for index in 0..CENTERS.len() {
            input
                .write_all(&fixture_frame(
                    index,
                    flat || hide_after.is_some_and(|limit| index >= limit),
                ))
                .context("Encode tracking fixture frame")?;
        }
        Ok(())
    })();
    drop(input);
    if written.is_err() {
        let _ = child.kill();
    }
    let status = child.wait().context("Reap fixture encoder")?;
    let stderr = diagnostics
        .join()
        .unwrap_or_else(|_| "Fixture diagnostics reader panicked".into());
    written?;
    ensure!(status.success(), "Fixture encoder failed: {stderr}");
    let probed = media::probe(path)?;
    ensure!(
        (probed.width, probed.height) == (720, 360),
        "Fixture dimensions changed"
    );
    ensure!(
        (probed.duration - 2.).abs() < 1e-6 && (probed.fps - FPS).abs() < 1e-6,
        "Fixture must be exactly two seconds at four frames per second"
    );
    Ok(())
}

fn project(path: PathBuf) -> Project {
    Project {
        source: Some(MediaSource {
            rear_first: false,
            path,
            second_path: None,
            layout: SourceLayout::Equirectangular,
            duration: 2.,
            fps: FPS,
        }),
        trim_start: START,
        trim_end: END,
        keyframes: vec![
            Keyframe {
                smooth_follow: false,
                time: 0.,
                view: View {
                    yaw: -15.,
                    pitch: 12.,
                    roll: 7.,
                    fov: 62.,
                },
            },
            Keyframe {
                smooth_follow: false,
                time: 2.,
                view: View {
                    yaw: 20.,
                    pitch: -4.,
                    roll: -3.,
                    fov: 90.,
                },
            },
        ],
        ..Project::default()
    }
}

fn yaw_of(x: i32) -> f64 {
    (x as f64 / WIDTH as f64 - 0.5) * 360.
}
fn angle_error(a: f64, b: f64) -> f64 {
    ((a - b + 180.).rem_euclid(360.) - 180.).abs()
}
fn signed_turn(from: f64, to: f64) -> f64 {
    (to - from + 180.).rem_euclid(360.) - 180.
}

fn assert_camera_settings_and_times(original: &Project, keys: &[Keyframe]) {
    assert_eq!(
        keys.len(),
        7,
        "Expected every 4 Hz sample plus the selected-range endpoint hold"
    );
    for (index, key) in keys.iter().enumerate() {
        let time = START + index as f64 / FPS;
        assert!(
            (key.time - time).abs() < 1e-12,
            "Keys must use source timeline time"
        );
        assert!(key.time >= original.trim_start && key.time <= original.trim_end);
        let before = original.view_at(time);
        assert!(
            (key.view.fov - before.fov).abs() < 1e-12,
            "Tracking changed animated FOV"
        );
        assert!(
            (key.view.roll - before.roll).abs() < 1e-12,
            "Tracking changed animated roll"
        );
        assert!(
            [key.view.yaw, key.view.pitch, key.view.roll, key.view.fov]
                .iter()
                .all(|v| v.is_finite())
        );
    }
}

#[test]
#[ignore = "requires FFmpeg; opt-in real decode and tracking pipeline"]
fn manual_tracking_crosses_seam_preserves_camera_settings_and_trim_times() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let path = sandbox.root.join("moving target across seam.mkv");
    encode_fixture(&path, false)?;
    let original = project(path);
    original.validate()?;
    let progress = Mutex::new(Vec::new());
    let result = tracking::track(
        &original,
        START,
        END,
        175.,
        0.,
        |value| progress.lock().unwrap().push(value),
        &AtomicBool::new(false),
    )?;
    assert_eq!(result.lost_at, None, "Unique target was lost: {result:?}");
    assert_camera_settings_and_times(&original, &result.keyframes);
    let mut max_error: f64 = 0.;
    for (index, key) in result.keyframes.iter().enumerate() {
        let expected = yaw_of(CENTERS[index.min(5) + 1]);
        let error = angle_error(key.view.yaw, expected);
        max_error = max_error.max(error);
        assert!(
            error <= 1.5,
            "Yaw error {error:.3}° exceeds 3 panorama pixels at t={}: actual={}, expected={expected}",
            key.time,
            key.view.yaw
        );
        assert!(
            key.view.pitch.abs() <= 1.,
            "Horizontal target developed vertical drift"
        );
    }
    assert!(
        result
            .keyframes
            .windows(2)
            .any(|pair| pair[0].view.yaw > 170. && pair[1].view.yaw < -170.),
        "Fixture must actually cross the longitude seam"
    );
    for pair in result.keyframes.windows(2) {
        assert!(
            signed_turn(pair[0].view.yaw, pair[1].view.yaw).abs() <= 4.,
            "Camera path jumped at seam"
        );
    }
    let mut tracked = original.clone();
    tracked.keyframes = result.keyframes.clone();
    tracked.validate()?;
    for pair in result.keyframes.windows(2) {
        let time = (pair[0].time + pair[1].time) * 0.5;
        let halfway = pair[0].view.yaw + signed_turn(pair[0].view.yaw, pair[1].view.yaw) * 0.5;
        assert!(
            angle_error(tracked.view_at(time).yaw, halfway) < 1e-9,
            "Interpolated camera took the long route around the seam"
        );
    }
    assert!(
        result.confidence >= 0.75,
        "Unique lossless target should retain a strong match"
    );
    let progress = progress.into_inner().unwrap();
    assert_eq!(progress.first(), Some(&0.));
    assert_eq!(progress.last(), Some(&1.));
    assert!(progress.windows(2).all(|pair| pair[1] >= pair[0]));
    eprintln!(
        "{}",
        serde_json::json!({"case":"manual_seam", "keys":result.keyframes,
        "max_yaw_error_degrees":max_error, "confidence":result.confidence, "lost_at":result.lost_at})
    );
    Ok(())
}

#[test]
#[ignore = "requires FFmpeg; opt-in saliency and tracking pipeline"]
fn auto_frame_aims_inside_the_visible_target_and_follows_its_motion() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let path = sandbox.root.join("automatic contrast target.mkv");
    encode_fixture(&path, false)?;
    let original = project(path);
    let result = tracking::auto_frame(&original, START, END, |_| {}, &AtomicBool::new(false))?;
    assert_eq!(result.lost_at, None, "Salient target was lost: {result:?}");
    assert_camera_settings_and_times(&original, &result.keyframes);
    let first = &result.keyframes[0];
    assert!(
        angle_error(first.view.yaw, yaw_of(CENTERS[1])) <= (PATCH_HALF as f64 + 1.) * 0.5,
        "Auto frame aimed outside the sole visible contrast target"
    );
    assert!(
        first.view.pitch.abs() <= (PATCH_HALF as f64 + 1.) * 0.5,
        "Auto frame aimed outside the target's vertical extent"
    );
    let mut max_error: f64 = 0.;
    for (index, key) in result.keyframes.iter().enumerate() {
        let expected_turn = (CENTERS[index.min(5) + 1] - CENTERS[1]) as f64 * 0.5;
        let error = (signed_turn(first.view.yaw, key.view.yaw) - expected_turn).abs();
        max_error = max_error.max(error);
        assert!(
            error <= 1.5,
            "Auto camera deviated from target motion by {error}°"
        );
        assert!(
            (key.view.pitch - first.view.pitch).abs() <= 1.,
            "Auto camera drifted vertically"
        );
    }
    let mut tracked = original.clone();
    tracked.keyframes = result.keyframes.clone();
    tracked.validate()?;
    assert!(result.confidence >= 0.75);
    eprintln!(
        "{}",
        serde_json::json!({"case":"auto_contrast", "keys":result.keyframes,
        "max_relative_yaw_error_degrees":max_error, "confidence":result.confidence, "lost_at":result.lost_at})
    );
    Ok(())
}

#[test]
#[ignore = "requires FFmpeg; opt-in featureless video loss regression"]
fn featureless_video_reports_loss_for_manual_and_automatic_tracking() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let path = sandbox.root.join("flat panorama.mkv");
    encode_fixture(&path, true)?;
    let original = project(path);
    let cancel = AtomicBool::new(false);
    let manual = tracking::track(&original, START, END, 175., 0., |_| {}, &cancel)?;
    let automatic = tracking::auto_frame(&original, START, END, |_| {}, &cancel)?;
    for result in [manual, automatic] {
        assert!(
            result.keyframes.is_empty(),
            "Featureless video fabricated a camera path"
        );
        assert_eq!(result.confidence, 0.);
        assert_eq!(result.lost_at, Some(START));
    }
    eprintln!("Flat panorama: both APIs report loss at {START}s with zero keys/confidence");
    Ok(())
}

#[test]
fn preset_cancellation_returns_an_error_before_media_access() {
    // No source or FFmpeg is needed: cancellation must precede any file/device operation.
    let project = Project::default();
    let cancel = AtomicBool::new(true);
    let manual = tracking::track(
        &project,
        START,
        END,
        175.,
        0.,
        |_| panic!("Progress after cancellation"),
        &cancel,
    );
    let automatic = tracking::auto_frame(
        &project,
        START,
        END,
        |_| panic!("Progress after cancellation"),
        &cancel,
    );
    for result in [manual, automatic] {
        assert!(
            result
                .unwrap_err()
                .to_string()
                .to_ascii_lowercase()
                .contains("cancel")
        );
    }
}

#[test]
#[ignore = "requires FFmpeg; verifies displayed zoom/roll through tracking, rendering and project persistence"]
fn edited_display_view_is_preserved_as_manual_and_auto_tracking_anchor() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let path = sandbox.root.join("edited tracking anchor.mkv");
    encode_fixture(&path, false)?;
    let mut original = project(path);
    original.keyframes[0].view.roll = 175.;
    original.keyframes[1].view.roll = -175.;
    let displayed = View {
        yaw: 175.,
        pitch: 0.,
        roll: 178.,
        fov: 43.,
    };
    let source_frame = media::decode_frame(original.source.as_ref().unwrap(), START, 360)?;
    let reference = original.view_at(START);
    let manual = tracking::track_from_view(
        &original,
        START,
        END,
        displayed,
        |_| {},
        &AtomicBool::new(false),
    )?;
    let automatic = tracking::auto_frame_from_view(
        &original,
        START,
        END,
        displayed,
        |_| {},
        &AtomicBool::new(false),
    )?;
    for (name, result) in [("manual", manual), ("automatic", automatic)] {
        assert_eq!(result.lost_at, None, "{name} target was lost");
        let first = result
            .keyframes
            .first()
            .context("Expected an anchor key")?
            .clone();
        assert_eq!(
            first.view.fov, displayed.fov,
            "{name} reset the displayed zoom before tracking"
        );
        assert_eq!(
            first.view.roll, displayed.roll,
            "{name} reset the displayed roll before tracking"
        );
        assert_eq!(result.keyframes.last().unwrap().time, END);
        for key in &result.keyframes {
            let animated = original.view_at(key.time);
            let expected_fov = (displayed.fov + animated.fov - reference.fov).clamp(10., 170.);
            let expected_roll = displayed.roll + signed_turn(reference.roll, animated.roll);
            assert!(
                (key.view.fov - expected_fov).abs() < 1e-10,
                "{name} lost the existing zoom animation"
            );
            assert!(
                angle_error(key.view.roll, expected_roll) < 1e-10,
                "{name} lost the existing roll animation across the seam"
            );
        }
        assert!(
            result
                .keyframes
                .windows(2)
                .any(|pair| pair[0].view.roll > 170. && pair[1].view.roll < -170.),
            "Roll fixture should cross ±180°"
        );
        let mut tracked = original.clone();
        tracked.keyframes = result.keyframes;
        tracked.validate()?;
        let mut expected = original.clone();
        expected.keyframes = vec![Keyframe {
            smooth_follow: false,
            time: START,
            view: View {
                yaw: first.view.yaw,
                pitch: first.view.pitch,
                ..displayed
            },
        }];
        let wanted = render::render(
            &source_frame,
            &expected,
            START,
            96,
            54,
            glam::DQuat::IDENTITY,
        );
        let actual = render::render(
            &source_frame,
            &tracked,
            START,
            96,
            54,
            glam::DQuat::IDENTITY,
        );
        assert_eq!(
            actual.data, wanted.data,
            "{name} initial rendered composition differs from the edited view"
        );
        let saved = sandbox.root.join(format!("{name}.gyro"));
        tracked.save(&saved)?;
        let restored = Project::load(&saved)?;
        for key in &tracked.keyframes {
            let view = restored.view_at(key.time);
            assert!((view.fov - key.view.fov).abs() < 1e-10);
            assert!(angle_error(view.roll, key.view.roll) < 1e-10);
            assert!(angle_error(view.yaw, key.view.yaw) < 1e-10);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires FFmpeg; verifies terminal tracking geometry when merging an old future camera key"]
fn tracked_endpoint_prevents_future_key_from_bending_the_last_trim_interval() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let path = sandbox.root.join("tracking endpoint.mkv");
    encode_fixture(&path, false)?;
    let mut original = project(path);
    original.keyframes[1].view.yaw = -80.;
    original.keyframes[1].view.pitch = 40.;
    let result = tracking::track(
        &original,
        START,
        END,
        175.,
        0.,
        |_| {},
        &AtomicBool::new(false),
    )?;
    assert_eq!(result.lost_at, None);
    let endpoint = result.keyframes.last().context("Expected endpoint key")?;
    assert_eq!(endpoint.time, END);
    let last_sample = &result.keyframes[result.keyframes.len() - 2];
    assert!(angle_error(endpoint.view.yaw, last_sample.view.yaw) < 1e-10);
    assert!((endpoint.view.pitch - last_sample.view.pitch).abs() < 1e-10);
    let mut merged = original.clone();
    merged
        .keyframes
        .retain(|key| key.time < START || key.time > END);
    for key in result.keyframes.clone() {
        merged.set_keyframe(key.time, key.view);
    }
    let tail = (last_sample.time + END) * 0.5;
    assert!(
        angle_error(merged.view_at(tail).yaw, last_sample.view.yaw) < 1e-10,
        "Old future key pulled the tracked camera away before trim end"
    );
    assert!((merged.view_at(tail).pitch - last_sample.view.pitch).abs() < 1e-10);
    assert!((merged.view_at(END).fov - original.view_at(END).fov).abs() < 1e-10);
    merged.validate()?;
    Ok(())
}

#[test]
#[ignore = "requires FFmpeg; verifies a lost target does not produce a false terminal hold through unobserved footage"]
fn target_disappearance_does_not_extend_the_path_beyond_confirmed_loss() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let path = sandbox.root.join("target disappears.mkv");
    encode_fixture_with_disappearance(&path, false, Some(4))?;
    let original = project(path);
    let result = tracking::track_from_view(
        &original,
        START,
        END,
        View {
            yaw: 175.,
            pitch: 0.,
            fov: 43.,
            roll: 15.,
        },
        |_| {},
        &AtomicBool::new(false),
    )?;
    assert_eq!(result.lost_at, Some(1.));
    assert!(result.keyframes.iter().all(|key| key.time < 1.));
    assert_eq!(result.keyframes.last().unwrap().time, 0.75);
    Ok(())
}
