//! Opt-in application checks on real camera pixels, not a claim that recovered
//! generic curves reproduce the manufacturer's renderer or a measured guard.
#![cfg(feature = "legacy-guard-curves")]
use anyhow::{Context, Result, ensure};
use glam::{DQuat, DVec3};
use gyro_reframe::{
    import::open_media,
    media::{self, FrameDecoder},
    model::{
        Calibration, CameraModel, Codec, Keyframe, LensCalibration, LensGuard, MediaSource,
        Project, SourceLayout, Stabilization, View,
    },
    optics,
    render::{self, RgbFrame},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

static ID: AtomicU64 = AtomicU64::new(0);

fn evidence_folder(camera: CameraModel) -> Result<PathBuf> {
    let parent =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("test-output/recovered-guard-application");
    fs::create_dir_all(&parent)?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let path = parent.join(format!(
        "{camera:?}-{}-{nonce}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&path)?;
    Ok(path)
}

fn mean_error(a: &RgbFrame, b: &RgbFrame) -> f64 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    a.data
        .iter()
        .zip(&b.data)
        .map(|(x, y)| x.abs_diff(*y) as f64)
        .sum::<f64>()
        / a.data.len() as f64
}

fn image(path: &Path, frame: &RgbFrame) -> Result<()> {
    image::save_buffer(
        path,
        &frame.data,
        frame.width,
        frame.height,
        image::ColorType::Rgb8,
    )
    .context("Save guard application evidence")
}

fn pose(lens: &LensCalibration) -> DQuat {
    let [yaw, pitch, roll] = lens.rotation.map(f64::to_radians);
    DQuat::from_rotation_y(yaw) * DQuat::from_rotation_x(-pitch) * DQuat::from_rotation_z(roll)
}

// Independent source-coordinate calculation. Curve inversion itself has separate
// unit tests; this checks that its result reaches both imported projection models.
fn source_uv(
    lens: &LensCalibration,
    theta: f64,
    azimuth: f64,
    width: u32,
    height: u32,
) -> [f64; 2] {
    let (sin, cos) = azimuth.sin_cos();
    let (x, y) = if let Some(mei) = &lens.mei {
        let radius = theta.sin() / (theta.cos() + mei.xi);
        let (x, y) = (radius * cos, -radius * sin);
        let r2 = x * x + y * y;
        let [k1, k2, k3] = mei.radial;
        let [p1, p2] = mei.tangential;
        let radial = 1. + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
        (
            lens.center[0] + mei.focal[0] * (x * radial + 2. * p1 * x * y + p2 * (r2 + 2. * x * x)),
            lens.center[1] + mei.focal[1] * (y * radial + p1 * (r2 + 2. * y * y) + 2. * p2 * x * y),
        )
    } else {
        let polynomial = |t: f64| {
            lens.radial
                .iter()
                .enumerate()
                .map(|(i, c)| c * t.powi(i as i32 + 1))
                .sum::<f64>()
        };
        let radius = lens.radius
            * if lens.radial.is_empty() {
                theta / (lens.fov.to_radians() * 0.5)
            } else {
                polynomial(theta) / polynomial(lens.fov.to_radians() * 0.5)
            };
        (lens.center[0] + radius * cos, lens.center[1] - radius * sin)
    };
    [x * width as f64 - 0.5, y * height as f64 - 0.5]
}

fn sample_front(frame: &RgbFrame, [x, y]: [f64; 2]) -> [u8; 3] {
    let mut color = [0f64; 3];
    for (px, wx) in [(x.floor(), 1. - x.fract()), (x.floor() + 1., x.fract())] {
        for (py, wy) in [(y.floor(), 1. - y.fract()), (y.floor() + 1., y.fract())] {
            let px = px.clamp(0., (frame.width / 2 - 1) as f64) as u32;
            let py = py.clamp(0., (frame.height - 1) as f64) as u32;
            let at = ((py * frame.width + px) * 3) as usize;
            for (c, value) in color.iter_mut().enumerate() {
                *value += frame.data[at + c] as f64 * wx * wy;
            }
        }
    }
    color.map(|c| c.round().clamp(0., 255.) as u8)
}

fn view_for_ray(ray: DVec3) -> View {
    View {
        yaw: ray.x.atan2(ray.z).to_degrees(),
        pitch: ray.y.asin().to_degrees(),
        roll: 0.,
        fov: 90.,
    }
}

fn command(path: PathBuf) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut command = Command::new(path);
        command.creation_flags(0x0800_0000);
        command
    }
    #[cfg(not(windows))]
    {
        Command::new(path)
    }
}

fn encoded_info(path: &Path) -> Result<Value> {
    let output=command(media::tool_path("ffprobe")?).args(["-v","error","-count_frames","-show_entries",
        "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration:format=duration","-of","json"])
        .arg(path).output()?;
    ensure!(
        output.status.success(),
        "FFprobe: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn check_branch(
    project: &Project,
    calibration: Calibration,
    raw: &RgbFrame,
    folder: &Path,
    label: &str,
    export: bool,
) -> Result<Value> {
    let mut project = project.clone();
    project.calibration = calibration;
    project.stabilization = Stabilization::Off;
    project.stabilization_keyframes.clear();
    project.trim_end = project.trim_start + 0.5;
    project.export.width = 320;
    project.export.height = 180;
    project.export.fps = 12.;
    project.export.codec = Codec::H264;
    project.export.crf = 10;
    let theta = 60f64.to_radians();
    let azimuth = 30f64.to_radians();
    let body = pose(&project.calibration.lenses[0])
        * DVec3::new(
            theta.sin() * azimuth.cos(),
            theta.sin() * azimuth.sin(),
            theta.cos(),
        );
    // This ray lies in the front lens interior, outside the rear lens's blend
    // support, so a single independently calculated source coordinate is enough.
    let rear_local = pose(&project.calibration.lenses[1]).inverse() * body;
    ensure!(
        rear_local.z.acos().to_degrees() > 100.,
        "Chosen coordinate is in a rear-lens overlap"
    );
    project.keyframes = vec![Keyframe {
        smooth_follow: false,
        time: project.trim_start,
        view: view_for_ray(body),
    }];
    project.calibration.reference_guard = LensGuard::None;
    let mut frames = Vec::new();
    let mut coordinates = Vec::new();
    for guard in [LensGuard::None, LensGuard::Standard, LensGuard::Premium] {
        if !optics::supports(project.calibration.camera, guard) {
            continue;
        }
        project.calibration.guard = guard;
        project.calibration.guard_correction = true;
        project.validate()?;
        let source_theta =
            optics::corrected_theta(project.calibration.camera, LensGuard::None, guard, theta)
                .context("Sourced curve conversion")?;
        let uv = source_uv(
            &project.calibration.lenses[0],
            source_theta,
            azimuth,
            raw.width / 2,
            raw.height,
        );
        ensure!(
            uv[0] >= 0.
                && uv[0] < (raw.width / 2 - 1) as f64
                && uv[1] >= 0.
                && uv[1] < (raw.height - 1) as f64
        );
        let expected = sample_front(raw, uv);
        let actual = render::render(raw, &project, project.trim_start, 1, 1, DQuat::IDENTITY);
        ensure!(
            actual
                .data
                .iter()
                .zip(expected)
                .all(|(a, b)| a.abs_diff(b) <= 1),
            "{label}/{guard:?}: source-coordinate sample differs: {:?} vs {expected:?}",
            actual.data
        );
        let frame = render::render(raw, &project, project.trim_start, 320, 180, DQuat::IDENTITY);
        image(&folder.join(format!("{label}-{guard:?}.png")), &frame)?;
        coordinates.push(json!({"guard":guard,"source_angle_deg":source_theta.to_degrees(),"source_uv":uv,"sample_rgb":actual.data}));
        frames.push(frame);
    }
    ensure!(
        frames.len() >= 2,
        "Expected bare and standard curve support"
    );
    let difference = mean_error(&frames[0], &frames[1]);
    ensure!(
        difference > 0.25,
        "{label}: guard selection did not change real source pixels ({difference})"
    );
    if frames.len() == 3 {
        ensure!(
            mean_error(&frames[1], &frames[2]) > 0.01,
            "{label}: Standard/Premium unexpectedly identical"
        );
    }
    let bare_uv = coordinates[0]["source_uv"].as_array().unwrap();
    let standard_uv = coordinates[1]["source_uv"].as_array().unwrap();
    let displacement = (bare_uv[0].as_f64().unwrap() - standard_uv[0].as_f64().unwrap())
        .hypot(bare_uv[1].as_f64().unwrap() - standard_uv[1].as_f64().unwrap());
    ensure!(
        displacement > 0.25,
        "{label}: source sampling coordinate was unchanged"
    );

    // Known bare identity: switching the correction checkbox cannot apply a
    // cover conversion when reference and requested cover are both None.
    project.calibration.guard = LensGuard::None;
    project.calibration.guard_correction = false;
    ensure!(
        render::render(raw, &project, project.trim_start, 320, 180, DQuat::IDENTITY).data
            == frames[0].data
    );
    // A profile declaring its geometry already represents Standard must also
    // remain identity. This metadata override checks double-application behavior;
    // it is not a claim that the original footage used this physical cover.
    let mut matching = project.clone();
    matching.calibration.guard = LensGuard::Standard;
    matching.calibration.reference_guard = LensGuard::Standard;
    matching.calibration.lens_type = match matching.calibration.camera {
        CameraModel::X3 => Some(77),
        CameraModel::X4 => Some(107),
        CameraModel::X5 => Some(115),
        CameraModel::Unknown => None,
    };
    // Deliberately include >95-degree lens rays in the seam. An identity
    // accessory map must not silently trim its generic curve's field of view.
    matching.calibration.seam_blend_deg = 24.;
    let identity = render::render(
        raw,
        &matching,
        matching.trim_start,
        320,
        180,
        DQuat::IDENTITY,
    );
    matching.calibration.guard_correction = true;
    matching.validate()?;
    ensure!(
        render::render(
            raw,
            &matching,
            matching.trim_start,
            320,
            180,
            DQuat::IDENTITY
        )
        .data
            == identity.data,
        "{label}: matching baseline was double corrected or cropped at its generic field edge"
    );

    project.calibration.reference_guard = LensGuard::None;
    project.calibration.guard = LensGuard::Standard;
    project.calibration.guard_correction = true;
    let profile = folder.join(format!("{label}-standard-profile.json"));
    fs::write(&profile, serde_json::to_vec_pretty(&project.calibration)?)?;
    let recovered: Calibration = serde_json::from_slice(&fs::read(profile)?)?;
    project.calibration = recovered;
    let saved = folder.join(format!("{label}-standard.gyro"));
    project.save(&saved)?;
    let restored = Project::load(&saved)?;
    restored.validate()?;
    ensure!(
        restored.calibration.guard == LensGuard::Standard
            && restored.calibration.reference_guard == LensGuard::None
            && restored.calibration.guard_correction
    );
    ensure!(
        serde_json::to_value(&restored.calibration)? == serde_json::to_value(&project.calibration)?
    );
    ensure!(
        render::render(
            raw,
            &restored,
            restored.trim_start,
            320,
            180,
            DQuat::IDENTITY
        )
        .data
            == frames[1].data,
        "{label}: profile/project roundtrip lost the correction"
    );
    let mut encoded = Value::Null;
    if export {
        let output = folder.join(format!("{label}-standard.mp4"));
        media::export(&restored, &output, None, |_| {}, &AtomicBool::new(false))?;
        let info = encoded_info(&output)?;
        let video = info["streams"]
            .as_array()
            .context("Output streams")?
            .iter()
            .find(|v| v["codec_type"] == "video")
            .context("Output video")?;
        ensure!(
            video["codec_name"] == "h264"
                && video["width"] == 320
                && video["height"] == 180
                && video["nb_read_frames"] == "6"
                && video["avg_frame_rate"] == "12/1",
            "{label}: wrong encoded selection {info}"
        );
        let duration = info["format"]["duration"]
            .as_str()
            .context("Output duration")?
            .parse::<f64>()?;
        ensure!(
            (duration - 0.5).abs() < 0.1,
            "{label}: wrong trim duration {duration}"
        );
        let mut decoder = FrameDecoder::new(
            &MediaSource {
                path: output,
                second_path: None,
                rear_first: false,
                layout: SourceLayout::Equirectangular,
                duration,
                fps: 12.,
            },
            0.,
            12.,
            320,
        )?;
        let decoded = decoder.next_frame()?.context("First encoded frame")?;
        let standard_error = mean_error(&decoded, &frames[1]);
        let bare_error = mean_error(&decoded, &frames[0]);
        ensure!(
            standard_error < 4.,
            "{label}: encoded Standard diverges from corrected reference ({standard_error})"
        );
        ensure!(
            standard_error + 0.2 < bare_error,
            "{label}: encoded frame does not distinguish selected Standard from bare counterfactual ({standard_error} vs {bare_error})"
        );
        encoded = json!({"info":info,"corrected_reference_mean_error":standard_error,"bare_counterfactual_mean_error":bare_error});
    }
    eprintln!(
        "{label}: source displacement {displacement:.3}px, real-image None/Standard difference {difference:.6}/255; encoded {encoded}"
    );
    Ok(
        json!({"branch":label,"coordinates":coordinates,"none_standard_mean_difference":difference,"source_displacement_px":displacement,"encoded":encoded}),
    )
}

fn actual_camera(variable: &str, camera: CameraModel, export: bool) -> Result<()> {
    let path = PathBuf::from(
        std::env::var_os(variable)
            .with_context(|| format!("Set {variable} to a local actual-camera INSV"))?,
    );
    let imported = open_media(&path, None)?;
    ensure!(imported.telemetry.camera == camera);
    let mut project = imported.project;
    let source = project.source.as_ref().context("Imported source")?;
    let protected: Vec<_> = [Some(&source.path), source.second_path.as_ref()]
        .into_iter()
        .flatten()
        .map(|path| {
            Ok((
                fs::canonicalize(path)?,
                fs::metadata(path)?.len(),
                fs::metadata(path)?.modified()?,
            ))
        })
        .collect::<Result<_>>()?;
    project.trim_start = if camera == CameraModel::X4 { 79. } else { 0.25 };
    let info = media::probe(&source.path)?;
    let mut decoder =
        FrameDecoder::new(source, project.trim_start, 12., info.width.max(info.height))?;
    let raw = decoder.next_frame()?.context("Actual dual-lens frame")?;
    drop(decoder);
    let folder = evidence_folder(camera)?;
    let mut profiles = vec![("v1".to_owned(), project.calibration.clone())];
    if let Some(alternative) = imported
        .telemetry
        .calibration_alternatives
        .iter()
        .find(|p| p.lenses[0].mei.is_some())
    {
        profiles.push(("mei".to_owned(), alternative.clone()));
    }
    let mut branches = Vec::new();
    for (label, profile) in profiles {
        ensure!(
            profile.reference_guard == LensGuard::None && profile.guard == LensGuard::None,
            "This test needs an actual known-bare baseline, got {:?}/{:?}",
            profile.reference_guard,
            profile.guard
        );
        if optics::recorded_guard(camera, profile.lens_type) != Some(LensGuard::None) {
            let mut unsupported = project.clone();
            unsupported.calibration = profile;
            unsupported.calibration.guard = LensGuard::Standard;
            unsupported.calibration.guard_correction = true;
            ensure!(
                unsupported.validate().is_err(),
                "Unknown lens family silently accepted recovered conversion"
            );
            branches.push(json!({"branch":label,"unsupported_actual_lens_type":unsupported.calibration.lens_type}));
            continue;
        }
        branches.push(check_branch(
            &project, profile, &raw, &folder, &label, export,
        )?);
    }
    if camera == CameraModel::X4 {
        ensure!(
            branches.len() == 2 && branches.iter().all(|b| b["coordinates"].is_array()),
            "Expected independent actual X4 V1 and Mei branches"
        );
    }
    if camera == CameraModel::X5 {
        let mut unsupported = project.clone();
        unsupported.calibration.guard = LensGuard::Premium;
        unsupported.calibration.guard_correction = true;
        ensure!(
            !optics::supports(camera, LensGuard::Premium) && unsupported.validate().is_err(),
            "X5 Premium must remain explicitly unavailable"
        );
    }
    fs::write(
        folder.join("report.json"),
        serde_json::to_vec_pretty(
            &json!({"camera":camera,"branches":branches,"claim":"Application of recovered generic inverse-angle composition; not manufacturer-equivalent or measured-cover quality validation"}),
        )?,
    )?;
    for (path, len, modified) in protected {
        let after = fs::metadata(path)?;
        ensure!(
            after.len() == len && after.modified()? == modified,
            "Actual input was modified"
        );
    }
    eprintln!(
        "Recovered guard actual-camera application evidence: {}",
        folder.display()
    );
    Ok(())
}

#[test]
#[ignore = "Requires GYROREFRAME_TEST_INSV X4; native dual-lens decode, V1+Mei cover selection, roundtrip, actual selected H264 pixels"]
fn actual_x4_v1_and_mei_recovered_guard_selection_reaches_saved_and_encoded_pixels() -> Result<()> {
    actual_camera("GYROREFRAME_TEST_INSV", CameraModel::X4, true)
}

#[test]
#[ignore = "Requires GYROREFRAME_TEST_X3 with original sibling lens file; checks available or explicitly unsupported actual optical family"]
fn actual_x3_recovered_guard_application_preserves_encoded_family_gate() -> Result<()> {
    actual_camera("GYROREFRAME_TEST_X3", CameraModel::X3, false)
}

#[test]
#[ignore = "Requires GYROREFRAME_TEST_X5; checks available or explicitly unsupported actual optical family and absent Premium curve"]
fn actual_x5_recovered_guard_application_never_invents_premium_curve() -> Result<()> {
    actual_camera("GYROREFRAME_TEST_X5", CameraModel::X5, false)
}
