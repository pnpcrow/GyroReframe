//! Independent synthetic calibration regressions. These fixtures are invented
//! optical models, never measurements of an actual camera or lens guard.
use anyhow::{Context, Result, ensure};
use glam::DQuat;
use gyro_reframe::{
    calibration::{CalibrationSession, LensSession, Observation, fit},
    media,
    model::{
        Calibration, CameraModel, Codec, Keyframe, LensGuard, MediaSource, Project, SourceLayout,
        View,
    },
    render::{self, RgbFrame},
};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

const LENS_SIZE: u32 = 512;
const FOV: f64 = 200.;
const RADIAL_FRACTIONS: [f64; 8] = [0.05, 0.18, 0.32, 0.46, 0.60, 0.74, 0.88, 0.99];
static SANDBOX_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
struct Truth {
    center: [f64; 2],
    /// Absolute image-normalized radii, with theta in radians. No renderer helper
    /// computes the observations or the independent expected output pixels.
    odd: [f64; 3],
    rotation: [f64; 3],
}
const TRUTH: [Truth; 2] = [
    Truth {
        center: [0.477, 0.513],
        odd: [0.230, 0.006, 0.001],
        rotation: [3., -1.2, 0.8],
    },
    Truth {
        center: [0.521, 0.488],
        odd: [0.245, -0.004, 0.0012],
        rotation: [182., 2., -1.5],
    },
];

fn rotate_x([x, y, z]: [f64; 3], degrees: f64) -> [f64; 3] {
    let (s, c) = degrees.to_radians().sin_cos();
    [x, c * y - s * z, s * y + c * z]
}
fn rotate_y([x, y, z]: [f64; 3], degrees: f64) -> [f64; 3] {
    let (s, c) = degrees.to_radians().sin_cos();
    [c * x + s * z, y, -s * x + c * z]
}
fn rotate_z([x, y, z]: [f64; 3], degrees: f64) -> [f64; 3] {
    let (s, c) = degrees.to_radians().sin_cos();
    [c * x - s * y, s * x + c * y, z]
}
fn to_body(local: [f64; 3], rotation: [f64; 3]) -> [f64; 3] {
    rotate_y(
        rotate_x(rotate_z(local, rotation[2]), -rotation[1]),
        rotation[0],
    )
}
fn to_local(body: [f64; 3], rotation: [f64; 3]) -> [f64; 3] {
    rotate_z(
        rotate_x(rotate_y(body, -rotation[0]), rotation[1]),
        -rotation[2],
    )
}
fn radius(truth: Truth, theta: f64) -> f64 {
    truth.odd[0] * theta + truth.odd[1] * theta.powi(3) + truth.odd[2] * theta.powi(5)
}
fn unit([x, y, z]: [f64; 3]) -> [f64; 3] {
    let norm = (x * x + y * y + z * z).sqrt();
    [x / norm, y / norm, z / norm]
}

fn session() -> CalibrationSession {
    CalibrationSession {
        version: 1,
        name: "SYNTHETIC independent odd-polynomial test; not a camera measurement".into(),
        camera: CameraModel::X5,
        guard: LensGuard::Premium,
        provenance: "Deterministic invented ray/pixel correspondences. Fixed supplied extrinsics. No vendor coefficients, camera footage, or physical accuracy claim.".into(),
        lenses: TRUTH.map(|truth| {
            let mut observations = Vec::new();
            for validation in [false, true] {
                for fraction in RADIAL_FRACTIONS {
                    let theta = (FOV * 0.5 * fraction).to_radians();
                    for azimuth in 0..16 {
                        let phi = (azimuth as f64 * 22.5 + if validation { 11.25 } else { 0. }).to_radians();
                        let (s, c) = phi.sin_cos();
                        let radial = radius(truth, theta);
                        observations.push(Observation {
                            ray: to_body([theta.sin() * c, theta.sin() * s, theta.cos()], truth.rotation),
                            // Indexed pixel centers: zero is the first center.
                            pixel: [(truth.center[0] + radial * c) * LENS_SIZE as f64 - 0.5,
                                (truth.center[1] - radial * s) * LENS_SIZE as f64 - 0.5],
                            validation,
                        });
                    }
                }
            }
            LensSession { image_size: [LENS_SIZE; 2], rotation: truth.rotation, fov: FOV, observations }
        }),
    }
}

struct Sandbox {
    root: PathBuf,
    parent: PathBuf,
}
impl Sandbox {
    fn new() -> Result<Self> {
        let parent = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-artifacts");
        fs::create_dir_all(&parent)?;
        let parent = fs::canonicalize(parent)?;
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let root = parent.join(format!(
            "calibration-pipeline-{}-{nonce}-{}",
            std::process::id(),
            SANDBOX_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).context("Create unique calibration test sandbox")?;
        Ok(Self { root, parent })
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        // The resolved recursive cleanup target must be this test's own new child.
        if let Ok(resolved) = fs::canonicalize(&self.root)
            && resolved.parent() == Some(self.parent.as_path())
            && resolved
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("calibration-pipeline-"))
        {
            let _ = fs::remove_dir_all(resolved);
        }
    }
}

fn fitted_project(source: PathBuf) -> Result<Project> {
    let mut project = Project {
        source: Some(MediaSource {
            path: source,
            second_path: None,
            rear_first: false,
            layout: SourceLayout::DualFisheye,
            duration: 2.,
            fps: 8.,
        }),
        calibration: fit(&session())?.calibration,
        trim_start: 0.25,
        trim_end: 1.25,
        keyframes: vec![Keyframe {
            smooth_follow: false,
            time: 0.,
            view: View {
                yaw: 90.,
                pitch: 5.,
                roll: 2.,
                fov: 75.,
            },
        }],
        ..Project::default()
    };
    project.export.width = 160;
    project.export.height = 90;
    project.export.fps = 8.;
    project.export.codec = Codec::H264;
    project.export.crf = 10;
    project.validate()?;
    Ok(project)
}

fn equivalent_json(left: &serde_json::Value, right: &serde_json::Value) -> bool {
    use serde_json::Value;
    match (left, right) {
        (Value::Number(left), Value::Number(right)) => {
            let (Some(left), Some(right)) = (left.as_f64(), right.as_f64()) else {
                return false;
            };
            (left - right).abs() <= 1e-12 * (1. + left.abs().max(right.abs()))
        }
        (Value::Array(left), Value::Array(right)) => {
            left.len() == right.len() && left.iter().zip(right).all(|(a, b)| equivalent_json(a, b))
        }
        (Value::Object(left), Value::Object(right)) => {
            left.len() == right.len()
                && left.iter().all(|(key, value)| {
                    right
                        .get(key)
                        .is_some_and(|other| equivalent_json(value, other))
                })
        }
        _ => left == right,
    }
}

#[test]
fn independent_rays_fit_an_unknown_premium_profile_and_survive_project_roundtrip() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let input = session();
    let result = fit(&input)?;
    ensure!(result.calibration.camera == CameraModel::X5);
    ensure!(result.calibration.guard == LensGuard::Premium);
    ensure!(result.calibration.reference_guard == LensGuard::Premium);
    ensure!(!result.calibration.guard_correction && result.calibration.lens_type.is_none());
    ensure!(
        !result.calibration.verified,
        "Synthetic fit must not certify physical optical accuracy"
    );
    for (index, truth) in TRUTH.iter().enumerate() {
        let fitted = &result.calibration.lenses[index];
        let edge = (FOV * 0.5).to_radians();
        ensure!((fitted.radius - radius(*truth, edge)).abs() < 1e-9);
        ensure!((fitted.center[0] - truth.center[0]).abs() < 1e-10);
        ensure!((fitted.center[1] - truth.center[1]).abs() < 1e-10);
        ensure!(fitted.rotation == truth.rotation && fitted.mei.is_none());
        for observation in input.lenses[index]
            .observations
            .iter()
            .filter(|o| o.validation)
        {
            let local = to_local(observation.ray, fitted.rotation);
            let theta = local[2].clamp(-1., 1.).acos();
            let p = fitted
                .radial
                .iter()
                .enumerate()
                .map(|(i, c)| c * theta.powi(i as i32 + 1))
                .sum::<f64>();
            let at_edge = fitted
                .radial
                .iter()
                .enumerate()
                .map(|(i, c)| c * edge.powi(i as i32 + 1))
                .sum::<f64>();
            let radial = fitted.radius * p / at_edge;
            let lateral = local[0].hypot(local[1]);
            let predicted = [
                (fitted.center[0] + radial * local[0] / lateral) * LENS_SIZE as f64 - 0.5,
                (fitted.center[1] - radial * local[1] / lateral) * LENS_SIZE as f64 - 0.5,
            ];
            ensure!(
                (predicted[0] - observation.pixel[0]).hypot(predicted[1] - observation.pixel[1])
                    < 1e-7
            );
        }
        ensure!(result.report.lenses[index].training.count == 128);
        ensure!(result.report.lenses[index].validation.count == 128);
        ensure!(result.report.lenses[index].validation.rms_px < 1e-7);
        eprintln!(
            "Synthetic lens {index}: fit RMS {:.3e}px, independent holdout RMS {:.3e}px",
            result.report.lenses[index].training.rms_px,
            result.report.lenses[index].validation.rms_px
        );
    }
    let profile_path = sandbox.root.join("synthetic-premium-profile.json");
    fs::write(
        &profile_path,
        serde_json::to_vec_pretty(&result.calibration)?,
    )?;
    let calibration: Calibration = serde_json::from_slice(&fs::read(profile_path)?)?;
    let source = sandbox.root.join("protected-source.insv");
    fs::write(&source, b"source sentinel; not a camera recording")?;
    let mut project = fitted_project(source.clone())?;
    project.calibration = calibration;
    project.set_keyframe(
        1.,
        View {
            yaw: -175.,
            pitch: -4.,
            roll: 12.,
            fov: 63.,
        },
    );
    let project_path = sandbox.root.join("fitted.gyro");
    project.save(&project_path)?;
    let restored = Project::load(&project_path)?;
    // JSON's floating-point reader may move a value by an ULP. Compare every
    // retained field while permitting far less than a measurable pixel change.
    ensure!(equivalent_json(
        &serde_json::to_value(&restored.calibration)?,
        &serde_json::to_value(&project.calibration)?
    ));
    ensure!(restored.view_at(0.75) == project.view_at(0.75));
    ensure!(restored.source.as_ref().unwrap().path == fs::canonicalize(&source)?);
    ensure!(fs::read(&source)? == b"source sentinel; not a camera recording");
    Ok(())
}

#[test]
fn heldout_errors_are_measured_without_leaking_into_the_fit() -> Result<()> {
    let clean = fit(&session())?;
    let mut changed = session();
    for lens in &mut changed.lenses {
        for observation in lens.observations.iter_mut().filter(|o| o.validation) {
            observation.pixel[0] += 0.8;
            observation.pixel[1] -= 0.4;
        }
    }
    let evaluated = fit(&changed)?;
    for index in 0..2 {
        ensure!(
            clean.calibration.lenses[index].center == evaluated.calibration.lenses[index].center
        );
        ensure!(
            clean.calibration.lenses[index].radial == evaluated.calibration.lenses[index].radial
        );
        ensure!(
            clean.calibration.lenses[index].radius == evaluated.calibration.lenses[index].radius
        );
        ensure!(evaluated.report.lenses[index].training.rms_px < 1e-7);
        ensure!(
            (evaluated.report.lenses[index].validation.rms_px - 0.8f64.hypot(0.4)).abs() < 1e-7,
            "Heldout residual must retain the independent 0.8/-0.4 pixel offset"
        );
    }
    Ok(())
}

#[test]
fn malformed_degenerate_or_uncovered_measurements_are_rejected() {
    let mut invalid = session();
    invalid.version = 99;
    assert!(fit(&invalid).is_err());
    let mut invalid = session();
    invalid.lenses[0].observations[0].ray = [0.; 3];
    assert!(fit(&invalid).is_err());
    let mut invalid = session();
    invalid.lenses[0].observations[0].pixel[0] = f64::NAN;
    assert!(fit(&invalid).is_err());
    let mut invalid = session();
    invalid.lenses[0].observations[0].pixel[0] = LENS_SIZE as f64;
    assert!(fit(&invalid).is_err());
    let mut invalid = session();
    invalid.lenses[0].observations.retain(|o| !o.validation);
    assert!(
        fit(&invalid).is_err(),
        "A small training error must not replace independent validation"
    );
    let mut invalid = session();
    let repeated_ray = invalid.lenses[0].observations[0].ray;
    let repeated_pixel = invalid.lenses[0].observations[0].pixel;
    for observation in &mut invalid.lenses[0].observations {
        observation.ray = repeated_ray;
        observation.pixel = repeated_pixel;
    }
    assert!(
        fit(&invalid).is_err(),
        "Repeated observations cannot determine an angular model"
    );
    let mut invalid = session();
    for lens in &mut invalid.lenses {
        let rotation = lens.rotation;
        lens.observations
            .retain(|o| to_local(o.ray, rotation)[2].acos() < 70f64.to_radians());
    }
    assert!(
        fit(&invalid).is_err(),
        "Unmeasured edge geometry must not be accepted as full-field evidence"
    );
}

fn gradient_color(index: usize, u: f64, v: f64) -> [f64; 3] {
    if index == 0 {
        [20. + 190. * u, 30. + 170. * v, 32.]
    } else {
        [40. + 150. * u, 30. + 170. * v, 224.]
    }
}
fn gradient_frame() -> RgbFrame {
    let mut frame = RgbFrame {
        width: LENS_SIZE * 2,
        height: LENS_SIZE,
        data: vec![0; (LENS_SIZE * LENS_SIZE * 2 * 3) as usize],
    };
    for y in 0..LENS_SIZE {
        for x in 0..LENS_SIZE * 2 {
            let index = (x / LENS_SIZE) as usize;
            let u = ((x % LENS_SIZE) as f64 + 0.5) / LENS_SIZE as f64;
            let v = (y as f64 + 0.5) / LENS_SIZE as f64;
            let at = ((y * frame.width + x) * 3) as usize;
            for (channel, value) in gradient_color(index, u, v).iter().enumerate() {
                frame.data[at + channel] = value.round() as u8;
            }
        }
    }
    frame
}
fn independent_pixel(
    view: View,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    blend_degrees: f64,
) -> [f64; 3] {
    let tangent = (view.fov * 0.5).to_radians().tan();
    let ray = unit([
        (2. * (x as f64 + 0.5) / width as f64 - 1.) * tangent,
        (1. - 2. * (y as f64 + 0.5) / height as f64) * tangent * height as f64 / width as f64,
        1.,
    ]);
    let body = to_body(ray, [view.yaw, view.pitch, view.roll]);
    let mut color = [0.; 3];
    let mut total = 0.;
    for (index, truth) in TRUTH.iter().enumerate() {
        let local = to_local(body, truth.rotation);
        let theta = local[2].clamp(-1., 1.).acos();
        if theta > (FOV * 0.5).to_radians() {
            continue;
        }
        let lateral = local[0].hypot(local[1]);
        let radial = radius(*truth, theta);
        let u = truth.center[0]
            + if lateral > 1e-12 {
                radial * local[0] / lateral
            } else {
                0.
            };
        let v = truth.center[1]
            - if lateral > 1e-12 {
                radial * local[1] / lateral
            } else {
                0.
            };
        if !(0. ..=1.).contains(&u) || !(0. ..=1.).contains(&v) {
            continue;
        }
        let t = ((theta.to_degrees() - (90. - blend_degrees * 0.5)) / blend_degrees).clamp(0., 1.);
        let weight = 1. - t * t * (3. - 2. * t);
        for (channel, value) in gradient_color(index, u, v).iter().enumerate() {
            color[channel] += value * weight;
        }
        total += weight;
    }
    if total > 1e-12 {
        for channel in &mut color {
            *channel /= total;
        }
    }
    color
}

#[test]
fn fitted_profile_cpu_projection_matches_independent_front_rear_and_seam_rays() -> Result<()> {
    let source = gradient_frame();
    let mut project = fitted_project("synthetic-gradient.mkv".into())?;
    for view in [
        View {
            yaw: 5.,
            pitch: 7.,
            roll: 3.,
            fov: 108.,
        },
        View {
            yaw: 178.,
            pitch: -4.,
            roll: -9.,
            fov: 92.,
        },
        View {
            yaw: 90.,
            pitch: 5.,
            roll: 2.,
            fov: 75.,
        },
    ] {
        project.keyframes[0].view = view;
        let rendered = render::render(&source, &project, 0.35, 97, 53, DQuat::IDENTITY);
        let mut max_error = 0f64;
        for y in 0..rendered.height {
            for x in 0..rendered.width {
                let expected = independent_pixel(
                    view,
                    x,
                    y,
                    rendered.width,
                    rendered.height,
                    project.calibration.seam_blend_deg,
                );
                let at = ((y * rendered.width + x) * 3) as usize;
                for (channel, expected) in expected.iter().enumerate() {
                    max_error =
                        max_error.max((rendered.data[at + channel] as f64 - expected).abs());
                }
            }
        }
        ensure!(
            max_error <= 1.1,
            "Independent projection error {max_error} at yaw {}",
            view.yaw
        );
        eprintln!(
            "Independent CPU projection yaw {}: maximum error {max_error:.6}/255",
            view.yaw
        );
    }
    Ok(())
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "Requires a D3D12/Vulkan compute adapter; compares fitted profile with the CPU reference"]
fn fitted_profile_gpu_matches_the_independently_checked_cpu_projection() -> Result<()> {
    let source = gradient_frame();
    let mut project = fitted_project("synthetic-gradient.mkv".into())?;
    let mut gpu = gyro_reframe::gpu::GpuRenderer::new()?;
    eprintln!("Fitted profile GPU parity adapter: {}", gpu.adapter_name());
    for yaw in [0., 90., 180.] {
        project.keyframes[0].view = View {
            yaw,
            pitch: 5.,
            roll: 2.,
            fov: 100.,
        };
        let expected = render::render(&source, &project, 0.35, 97, 53, DQuat::IDENTITY);
        let actual = gpu.render(&source, &project, 0.35, 97, 53, DQuat::IDENTITY)?;
        let errors = expected
            .data
            .iter()
            .zip(&actual.data)
            .map(|(a, b)| a.abs_diff(*b));
        let (sum, max) = errors.fold((0u64, 0u8), |(sum, max), value| {
            (sum + value as u64, max.max(value))
        });
        let mean = sum as f64 / expected.data.len() as f64;
        ensure!(
            max <= 2 && mean < 0.05,
            "Fitted profile GPU parity yaw{yaw}: max {max}, mean {mean}"
        );
        eprintln!("Fitted profile GPU parity yaw {yaw}: max {max}/255, mean {mean:.6}/255");
    }
    Ok(())
}

fn command(program: PathBuf) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut command = Command::new(program);
        command.creation_flags(0x0800_0000);
        command
    }
    #[cfg(not(windows))]
    {
        Command::new(program)
    }
}
fn encode_gradient(path: &Path, frame: &RgbFrame) -> Result<()> {
    let mut process = command(media::tool_path("ffmpeg")?)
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
        ])
        .arg(format!("{}x{}", frame.width, frame.height))
        .args([
            "-framerate",
            "8",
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
        .stderr(Stdio::piped())
        .spawn()?;
    let mut diagnostic = process.stderr.take().context("Fixture diagnostic pipe")?;
    let reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        diagnostic.read_to_end(&mut bytes).map(|_| bytes)
    });
    let write_result = (|| -> Result<()> {
        let mut input = process.stdin.take().context("Fixture RGB input")?;
        for _ in 0..16 {
            input.write_all(&frame.data)?;
        }
        Ok(())
    })();
    if write_result.is_err() {
        let _ = process.kill();
    }
    let status = process.wait()?;
    let diagnostic = reader
        .join()
        .map_err(|_| anyhow::anyhow!("Fixture diagnostic reader panicked"))??;
    write_result?;
    ensure!(
        status.success(),
        "FFV1 fixture failed: {}",
        String::from_utf8_lossy(&diagnostic)
    );
    Ok(())
}

#[test]
#[ignore = "Requires FFmpeg/FFprobe with FFV1 and H264; exercises saved fitted profile through actual export"]
fn fitted_saved_profile_exports_the_selected_interval_and_calibrated_pixels() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let source = sandbox.root.join("synthetic-raw-lenses.mkv");
    let raw = gradient_frame();
    encode_gradient(&source, &raw)?;
    let before = fs::metadata(&source)?;
    let project = fitted_project(source.clone())?;
    let saved = sandbox.root.join("synthetic-fit.gyro");
    project.save(&saved)?;
    let restored = Project::load(&saved)?;
    let output = sandbox.root.join("reframed.mp4");
    media::export(&restored, &output, None, |_| {}, &AtomicBool::new(false))?;
    let probe = command(media::tool_path("ffprobe")?).args(["-v", "error", "-count_frames", "-show_entries",
        "stream=codec_name,codec_type,width,height,avg_frame_rate,nb_read_frames,duration:format=duration", "-of", "json"])
        .arg(&output).output()?;
    ensure!(
        probe.status.success(),
        "FFprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let info: serde_json::Value = serde_json::from_slice(&probe.stdout)?;
    let stream = info["streams"]
        .as_array()
        .context("Export streams")?
        .iter()
        .find(|s| s["codec_type"] == "video")
        .context("Export video")?;
    ensure!(stream["codec_name"] == "h264" && stream["width"] == 160 && stream["height"] == 90);
    ensure!(stream["nb_read_frames"] == "8" && stream["avg_frame_rate"] == "8/1");
    let duration = info["format"]["duration"]
        .as_str()
        .context("Export duration")?
        .parse::<f64>()?;
    ensure!((duration - 1.).abs() < 0.02);
    let decoded = media::decode_frame(
        &MediaSource {
            path: output,
            second_path: None,
            rear_first: false,
            layout: SourceLayout::Equirectangular,
            duration,
            fps: 8.,
        },
        0.5,
        512,
    )?;
    let expected = render::render(&raw, &restored, 0.75, 160, 90, DQuat::IDENTITY);
    ensure!((decoded.width, decoded.height) == (expected.width, expected.height));
    let mean = decoded
        .data
        .iter()
        .zip(&expected.data)
        .map(|(a, b)| a.abs_diff(*b) as f64)
        .sum::<f64>()
        / expected.data.len() as f64;
    ensure!(
        mean < 4.,
        "Encoded fitted-profile pixels diverged from calibrated reference: mean {mean}"
    );
    eprintln!(
        "Saved fitted profile H264 export: 8 frames, {duration:.6}s, mean pixel error {mean:.6}/255"
    );
    let after = fs::metadata(&source)?;
    ensure!(before.len() == after.len() && before.modified()? == after.modified()?);
    Ok(())
}
