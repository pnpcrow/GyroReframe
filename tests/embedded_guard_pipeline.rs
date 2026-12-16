//! Actual X5 file-local field145 application. This is a coordinate/rendering
//! regression, not evidence of the physically installed cover or optical quality.
//! Intentionally works without the legacy-guard-curves feature.
use anyhow::{Context, Result, ensure};
use glam::{DQuat, DVec3};
use gyro_reframe::{
    import::open_media,
    media::{self, FrameDecoder},
    model::{
        Calibration, CameraModel, Codec, Keyframe, LensCalibration, LensGuard, MediaSource,
        Project, SourceLayout, Stabilization, View,
    },
    optics::EmbeddedGuard,
    render::{self, RgbFrame},
    telemetry::EmbeddedOpticalProfile,
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::{SystemTime, UNIX_EPOCH},
};

fn named<'a>(
    profiles: &'a [EmbeddedOpticalProfile],
    name: &str,
) -> Result<&'a EmbeddedOpticalProfile> {
    profiles
        .iter()
        .find(|p| p.name == name)
        .with_context(|| format!("Actual field145 lacks {name}"))
}

fn polynomial(coefficients: [f64; 6], degrees: f64) -> f64 {
    // Direct powers intentionally differ from a production Horner/LUT path.
    coefficients
        .iter()
        .enumerate()
        .map(|(i, c)| c * degrees.powi(i as i32))
        .sum()
}

fn lens_rotation(lens: &LensCalibration) -> DQuat {
    let [yaw, pitch, roll] = lens.rotation.map(f64::to_radians);
    DQuat::from_rotation_y(yaw) * DQuat::from_rotation_x(-pitch) * DQuat::from_rotation_z(roll)
}

/// Independently project factory geometry, including all distortion, BEFORE
/// multiplying its displacement from the calibrated center by the file ratio.
fn expected_uv(lens: &LensCalibration, theta: f64, azimuth: f64, ratio: f64) -> [f64; 2] {
    let (s, c) = azimuth.sin_cos();
    let displacement = if let Some(mei) = &lens.mei {
        let r = theta.sin() / (theta.cos() + mei.xi);
        let (x, y) = (r * c, -r * s);
        let r2 = x * x + y * y;
        let [k1, k2, k3] = mei.radial;
        let [p1, p2] = mei.tangential;
        let distortion = 1. + k1 * r2 + k2 * r2.powi(2) + k3 * r2.powi(3);
        [
            mei.focal[0] * (x * distortion + 2. * p1 * x * y + p2 * (r2 + 2. * x * x)),
            mei.focal[1] * (y * distortion + p1 * (r2 + 2. * y * y) + 2. * p2 * x * y),
        ]
    } else {
        let edge = lens.fov.to_radians() * 0.5;
        let evaluate = |angle: f64| {
            lens.radial
                .iter()
                .enumerate()
                .map(|(i, c)| c * angle.powi(i as i32 + 1))
                .sum::<f64>()
        };
        let r = lens.radius
            * if lens.radial.is_empty() {
                theta / edge
            } else {
                evaluate(theta) / evaluate(edge)
            };
        [r * c, -r * s]
    };
    [
        lens.center[0] + ratio * displacement[0],
        lens.center[1] + ratio * displacement[1],
    ]
}

fn sampled(raw: &RgbFrame, lens: usize, uv: [f64; 2]) -> Result<[u8; 3]> {
    let width = raw.width / 2;
    let x = uv[0] * f64::from(width) - 0.5;
    let y = uv[1] * f64::from(raw.height) - 0.5;
    ensure!(
        x >= 0. && x < f64::from(width - 1) && y >= 0. && y < f64::from(raw.height - 1),
        "Independent sample outside recorded lens: {uv:?}"
    );
    let (ix, iy) = (x.floor() as u32, y.floor() as u32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let mut rgb = [0.; 3];
    for (dy, wy) in [(0, 1. - fy), (1, fy)] {
        for (dx, wx) in [(0, 1. - fx), (1, fx)] {
            let offset = (((iy + dy) * raw.width + ix + dx + width * lens as u32) * 3) as usize;
            for (channel, value) in rgb.iter_mut().enumerate() {
                *value += f64::from(raw.data[offset + channel]) * wx * wy;
            }
        }
    }
    Ok(rgb.map(|c| c.round().clamp(0., 255.) as u8))
}

fn aim(ray: DVec3) -> View {
    View {
        yaw: ray.x.atan2(ray.z).to_degrees(),
        pitch: ray.y.clamp(-1., 1.).asin().to_degrees(),
        roll: 0.,
        fov: 40.,
    }
}

fn error(a: &RgbFrame, b: &RgbFrame) -> f64 {
    assert_eq!(
        (a.width, a.height, a.data.len()),
        (b.width, b.height, b.data.len())
    );
    a.data
        .iter()
        .zip(&b.data)
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / a.data.len() as f64
}

fn save_image(path: &Path, frame: &RgbFrame) -> Result<()> {
    image::save_buffer(
        path,
        &frame.data,
        frame.width,
        frame.height,
        image::ColorType::Rgb8,
    )?;
    Ok(())
}

#[cfg(feature = "gpu")]
fn gpu_check(raw: &RgbFrame, project: &Project, cpu: &RgbFrame) -> Result<Value> {
    let mut gpu = match gyro_reframe::gpu::GpuRenderer::new() {
        Ok(gpu) => gpu,
        Err(error) => {
            ensure!(
                error
                    .to_string()
                    .starts_with("No D3D12/Vulkan compute adapter")
                    && std::env::var_os("GYRO_REFRAME_REQUIRE_GPU").is_none(),
                "GPU initialization failed: {error:#}"
            );
            return Ok(json!({"skipped":"No D3D12/Vulkan compute adapter"}));
        }
    };
    let frame = gpu.render(
        raw,
        project,
        project.trim_start,
        cpu.width,
        cpu.height,
        DQuat::IDENTITY,
    )?;
    let mut differences: Vec<_> = cpu
        .data
        .iter()
        .zip(&frame.data)
        .map(|(a, b)| a.abs_diff(*b))
        .collect();
    differences.sort_unstable();
    let mean = error(cpu, &frame);
    let p99 = differences[differences.len() * 99 / 100];
    let maximum = *differences.last().unwrap();
    ensure!(
        mean < 0.2 && p99 <= 2 && maximum <= 8,
        "Embedded GPU/CPU mismatch: mean {mean}, p99 {p99}, max {maximum}"
    );
    Ok(
        json!({"adapter":gpu.adapter_name(),"mean_byte_error":mean,"p99_byte_error":p99,"max_byte_error":maximum}),
    )
}

#[cfg(not(feature = "gpu"))]
fn gpu_check(_raw: &RgbFrame, _project: &Project, _cpu: &RgbFrame) -> Result<Value> {
    Ok(json!({"skipped":"Built without gpu feature"}))
}

fn branch(
    mut project: Project,
    profile: Calibration,
    profiles: &[EmbeddedOpticalProfile],
    raw: &RgbFrame,
    folder: &Path,
    label: &str,
) -> Result<Value> {
    ensure!(profile.camera == CameraModel::X5 && profile.lens_type == Some(113));
    ensure!(
        profile.reference_guard == LensGuard::None
            && !profile.guard_correction
            && profile.embedded_guard.is_none(),
        "Import must preserve its uncorrected factory baseline"
    );
    let bare = named(profiles, "bare")?
        .polynomial
        .context("bare polynomial")?;
    project.calibration = profile;
    project.stabilization = Stabilization::Off;
    project.stabilization_keyframes.clear();
    project.trim_end = project.trim_start + 0.5;
    project.export.width = 320;
    project.export.height = 180;
    project.export.fps = 12.;
    project.export.codec = Codec::H264;
    project.export.crf = 10;
    let mut coordinates = Vec::new();
    let mut selections = Vec::new();
    let mut standard = None;
    for (guard, name) in [
        (LensGuard::Standard, "ProtectorA"),
        (LensGuard::Premium, "ProtectorS"),
    ] {
        project.calibration.guard = LensGuard::None;
        project.calibration.guard_correction = false;
        project.calibration.embedded_guard = None;
        let pair = EmbeddedGuard::from_profiles(&project.calibration, guard, profiles)
            .context("Complete actual embedded pair")?;
        project.calibration.guard = guard;
        project.calibration.embedded_guard = Some(pair);
        project.calibration.guard_correction = true;
        project.validate()?;
        let cover = named(profiles, name)?
            .polynomial
            .context("cover polynomial")?;
        for index in 0..2 {
            for (degrees, azimuth) in [(35f64, 25f64), (55., 135.), (70., 245.)] {
                let theta = degrees.to_radians();
                let azimuth = azimuth.to_radians();
                let local = DVec3::new(
                    theta.sin() * azimuth.cos(),
                    theta.sin() * azimuth.sin(),
                    theta.cos(),
                );
                let body = lens_rotation(&project.calibration.lenses[index]) * local;
                let other = lens_rotation(&project.calibration.lenses[1 - index]).inverse() * body;
                ensure!(
                    other.z.clamp(-1., 1.).acos().to_degrees() > 100.,
                    "Chosen ray lies in a lens overlap"
                );
                let ratio = polynomial(cover, degrees) / polynomial(bare, degrees);
                ensure!(ratio.is_finite() && (ratio - 1.).abs() > 1e-4);
                let lens = &project.calibration.lenses[index];
                let uv = expected_uv(lens, theta, azimuth, ratio);
                let expected = sampled(raw, index, uv)?;
                project.keyframes = vec![Keyframe {
                    smooth_follow: false,
                    time: project.trim_start,
                    view: aim(body),
                }];
                let actual =
                    render::render(raw, &project, project.trim_start, 1, 1, DQuat::IDENTITY);
                ensure!(
                    actual
                        .data
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| a.abs_diff(b) <= 1),
                    "{label}/{name}/lens{index}/{degrees}: post-distortion ratio sample differs: {:?} vs {expected:?}, uv{uv:?}",
                    actual.data
                );
                let bare_uv = expected_uv(lens, theta, azimuth, 1.);
                let displacement = ((uv[0] - bare_uv[0]) * f64::from(raw.width / 2))
                    .hypot((uv[1] - bare_uv[1]) * f64::from(raw.height));
                ensure!(displacement > 0.25);
                coordinates.push(json!({"guard":guard,"file_label":name,"lens":index,"scene_angle_deg":degrees,"ratio":ratio,"source_uv_normalized":uv,"pixel_displacement":displacement,"rgb":actual.data}));
            }
        }
        // Interior front-lens crop avoids FOV clipping while making the radius
        // difference clearly distinguishable in real source pixels and encoding.
        let theta = 55f64.to_radians();
        let phi = 30f64.to_radians();
        let body = lens_rotation(&project.calibration.lenses[0])
            * DVec3::new(
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            );
        project.keyframes = vec![Keyframe {
            smooth_follow: false,
            time: project.trim_start,
            view: aim(body),
        }];
        let on = render::render(raw, &project, project.trim_start, 320, 180, DQuat::IDENTITY);
        let mut disabled = project.clone();
        disabled.calibration.guard_correction = false;
        let off = render::render(
            raw,
            &disabled,
            project.trim_start,
            320,
            180,
            DQuat::IDENTITY,
        );
        let difference = error(&off, &on);
        ensure!(
            difference > 0.25,
            "{label}/{name}: no real-image ON/OFF difference ({difference})"
        );
        save_image(&folder.join(format!("{label}-{name}-on.png")), &on)?;
        save_image(&folder.join(format!("{label}-{name}-off.png")), &off)?;
        if guard == LensGuard::Standard {
            standard = Some(on.data.clone());
        } else {
            ensure!(
                standard.as_ref() == Some(&on.data),
                "This actual file records identical A/S pairs, so these explicit experimental choices must render identically"
            );
        }
        let project_path = folder.join(format!("{label}-{name}.gyro"));
        project.save(&project_path)?;
        let disk: Value = serde_json::from_slice(&fs::read(&project_path)?)?;
        ensure!(
            disk["version"] == 3,
            "Embedded correction must use project v3"
        );
        let loaded = Project::load(&project_path)?;
        loaded.validate()?;
        ensure!(
            loaded.calibration.embedded_guard.is_some()
                && loaded.calibration.guard == guard
                && loaded.calibration.guard_correction
        );
        ensure!(
            serde_json::to_value(&loaded.calibration)?
                == serde_json::to_value(&project.calibration)?
        );
        ensure!(
            render::render(raw, &loaded, loaded.trim_start, 320, 180, DQuat::IDENTITY).data
                == on.data,
            "{label}/{name}: roundtrip lost file-local correction"
        );
        let gpu = if guard == LensGuard::Premium {
            gpu_check(raw, &loaded, &on)?
        } else {
            Value::Null
        };
        let mut encoded = Value::Null;
        if guard == LensGuard::Premium {
            let output = folder.join(format!("{label}-{name}.mp4"));
            media::export(&loaded, &output, None, |_| {}, &AtomicBool::new(false))?;
            let info = media::probe(&output)?;
            ensure!(
                info.width == 320
                    && info.height == 180
                    && (info.duration - 0.5).abs() < 0.1
                    && (info.fps - 12.).abs() < 1e-6
            );
            let source = MediaSource {
                path: output.clone(),
                second_path: None,
                rear_first: false,
                layout: SourceLayout::Equirectangular,
                duration: info.duration,
                fps: 12.,
            };
            let mut decoder = FrameDecoder::new(&source, 0., 12., 320)?;
            let decoded = decoder.next_frame()?.context("First exported frame")?;
            let on_error = error(&decoded, &on);
            let off_error = error(&decoded, &off);
            ensure!(
                on_error < 4. && on_error + 0.2 < off_error,
                "{label}: exported frame does not preserve ON ({on_error}) over OFF ({off_error})"
            );
            let mut count = 1;
            while decoder.next_frame()?.is_some() {
                count += 1;
            }
            ensure!(
                count == 6,
                "Expected exactly six exported frames, got {count}"
            );
            encoded = json!({"path":output,"decoded_frames":count,"duration":info.duration,"on_reference_mean_byte_error":on_error,"off_counterfactual_mean_byte_error":off_error});
        }
        selections.push(json!({"guard":guard,"file_label":name,"project":project_path,"off_on_mean_byte_difference":difference,"gpu":gpu,"encoded":encoded}));
    }
    Ok(json!({"factory_branch":label,"coordinates":coordinates,"selections":selections}))
}

#[test]
#[ignore = "Requires GYROREFRAME_TEST_X5 with actual field145, FFmpeg; exports two short clips and optionally checks GPU"]
fn actual_x5_file_local_profiles_reach_both_lenses_factory_projections_save_and_export()
-> Result<()> {
    let path = PathBuf::from(
        std::env::var_os("GYROREFRAME_TEST_X5")
            .context("Set GYROREFRAME_TEST_X5 to the actual public X5 INSV")?,
    );
    let before = fs::metadata(&path)?;
    let modified = before.modified()?;
    let imported = open_media(&path, None)?;
    ensure!(imported.telemetry.camera == CameraModel::X5);
    ensure!(
        imported
            .project
            .calibration
            .lenses
            .iter()
            .all(|lens| lens.mei.is_none()),
        "Expected a distinct V1 default projection"
    );
    let profiles = imported
        .telemetry
        .provenance
        .embedded_optical_profiles
        .as_deref()
        .context("Actual file has no field145 profiles")?;
    let a = named(profiles, "ProtectorA")?;
    let s = named(profiles, "ProtectorS")?;
    ensure!(
        a.polynomial.is_some()
            && a.polynomial == s.polynomial
            && a.full_fov_degrees == s.full_fov_degrees,
        "This regression specifically audits the public sample's equal A/S data"
    );
    let mut unsupported = imported.project.calibration.clone();
    unsupported.lens_type = Some(115);
    ensure!(
        EmbeddedGuard::from_profiles(&unsupported, LensGuard::Premium, profiles).is_none(),
        "A guard-specific baseline must not receive a bare113 file-ratio correction"
    );
    unsupported.lens_type = Some(113);
    unsupported.camera = CameraModel::X4;
    ensure!(
        EmbeddedGuard::from_profiles(&unsupported, LensGuard::Premium, profiles).is_none(),
        "A file label cannot imply cross-camera support"
    );
    let mei = imported
        .telemetry
        .calibration_alternatives
        .iter()
        .find(|c| c.lenses.iter().all(|lens| lens.mei.is_some()))
        .context("Actual X5 V3 Mei factory alternative")?
        .clone();
    let mut project = imported.project;
    project.trim_start = 0.25;
    let source = project.source.as_ref().context("Imported source")?;
    let info = media::probe(&source.path)?;
    let mut decoder =
        FrameDecoder::new(source, project.trim_start, 12., info.width.max(info.height))?;
    let raw = decoder
        .next_frame()?
        .context("Actual packed two-lens RGB")?;
    drop(decoder);
    let parent =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("test-output/embedded-guard-application");
    fs::create_dir_all(&parent)?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let folder = parent.join(format!("X5-{}-{nonce}", std::process::id()));
    fs::create_dir(&folder)?;
    eprintln!("Embedded guard evidence: {}", folder.display());
    let mut results = Vec::new();
    for (label, profile) in [("v1", project.calibration.clone()), ("v3-mei", mei)] {
        results.push(branch(
            project.clone(),
            profile,
            profiles,
            &raw,
            &folder,
            label,
        )?);
    }
    let after = fs::metadata(&path)?;
    ensure!(
        after.len() == before.len() && after.modified()? == modified,
        "Original X5 was modified"
    );
    let report = folder.join("report.json");
    fs::write(
        &report,
        serde_json::to_vec_pretty(
            &json!({"camera":"X5","original_file_name":path.file_name().map(|name|name.to_string_lossy().into_owned()),"original_bytes":before.len(),"input_size_mtime_unchanged":true,"legacy_generic_curves_compiled":cfg!(feature="legacy-guard-curves"),"profiles":profiles,"a_s_equal_in_this_file":true,"branches":results,"claim":"Explicit experimental file-label selection: Standard=ProtectorA, Premium=ProtectorS. These pairs are equal in this sample only. This verifies file-local post-distortion radius-ratio application; it does not establish a physically installed cover, manufacturer equivalence, or physical calibration quality."}),
        )?,
    )?;
    eprintln!(
        "Embedded guard report and reusable .gyro projects: {}",
        report.display()
    );
    Ok(())
}
