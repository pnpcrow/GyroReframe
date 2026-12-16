//! Real-image, deliberately occluded integration fixture; not a person-accuracy benchmark.
//! Run: cargo run --release --example object_recovery_fixture -- X4.insv NEW.mkv [--clean]
use anyhow::{Context, Result, ensure};
use glam::{DQuat, DVec3};
use gyro_reframe::{import, media, model::*, optics, render, render::RgbFrame};
use rayon::prelude::*;
use std::{
    collections::VecDeque,
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    thread::{self, JoinHandle},
    time::{SystemTime, UNIX_EPOCH},
};

const START: f64 = 79.;
const SECONDS: f64 = 5.;
const FPS: f64 = 12.;
const WIDTH: u32 = 1440;
const HEIGHT: u32 = 720;
const FRAMES: usize = 60;

fn command(path: &Path) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut command = Command::new(path);
        command.creation_flags(0x08000000);
        command
    }
    #[cfg(not(windows))]
    {
        Command::new(path)
    }
}

struct Outputs {
    temporary: Vec<PathBuf>,
    published: Vec<PathBuf>,
    finished: bool,
    nonce: u128,
}
impl Outputs {
    fn new(targets: &[PathBuf]) -> Result<Self> {
        for path in targets {
            ensure!(
                !path.try_exists()?,
                "Output already exists: {}",
                path.display()
            );
        }
        Ok(Self {
            temporary: Vec::new(),
            published: Vec::new(),
            finished: false,
            nonce: SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos(),
        })
    }
    fn temporary(&mut self, target: &Path) -> Result<PathBuf> {
        let path = target
            .parent()
            .context("Output has no parent")?
            .join(format!(
                ".object-recovery-{}-{}-{}.tmp",
                std::process::id(),
                self.nonce,
                self.temporary.len()
            ));
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        self.temporary.push(path.clone());
        Ok(path)
    }
    fn bytes(&mut self, target: &Path, bytes: &[u8]) -> Result<PathBuf> {
        let path = self.temporary(target)?;
        let mut output = fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&path)?;
        output.write_all(bytes)?;
        output.sync_all()?;
        Ok(path)
    }
    fn publish(&mut self, pairs: &[(PathBuf, PathBuf)]) -> Result<()> {
        for (temporary, target) in pairs {
            fs::hard_link(temporary, target)
                .with_context(|| format!("Cannot publish new file {}", target.display()))?;
            self.published.push(target.clone());
        }
        self.finished = true;
        Ok(())
    }
}
impl Drop for Outputs {
    fn drop(&mut self) {
        for path in &self.temporary {
            let _ = fs::remove_file(path);
        }
        if !self.finished {
            for path in &self.published {
                let _ = fs::remove_file(path);
            }
        }
    }
}

struct Encoder {
    child: Child,
    input: Option<ChildStdin>,
    stderr: Option<JoinHandle<String>>,
    finished: bool,
}
impl Encoder {
    fn new(path: &Path, output: &Path) -> Result<Self> {
        let mut child = command(path)
            .args([
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1440x720",
                "-framerate",
                "12",
                "-i",
                "pipe:0",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=660:sample_rate=48000",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-t",
                "5",
                "-c:v",
                "ffv1",
                "-level",
                "3",
                "-pix_fmt",
                "bgr0",
                "-threads",
                "1",
                "-c:a",
                "pcm_s16le",
                "-f",
                "matroska",
            ])
            .arg(output)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .context("Start fixture FFV1 encoder")?;
        let input = child.stdin.take().context("Encoder stdin missing")?;
        let mut stderr = child.stderr.take().context("Encoder stderr missing")?;
        let reader = thread::spawn(move || {
            let mut tail = VecDeque::new();
            let mut chunk = [0u8; 4096];
            loop {
                match stderr.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(size) => {
                        if tail.len() == 16 {
                            tail.pop_front();
                        }
                        tail.push_back(chunk[..size].to_vec());
                    }
                }
            }
            String::from_utf8_lossy(&tail.into_iter().flatten().collect::<Vec<_>>()).into_owned()
        });
        Ok(Self {
            child,
            input: Some(input),
            stderr: Some(reader),
            finished: false,
        })
    }
    fn write(&mut self, frame: &RgbFrame) -> Result<()> {
        self.input
            .as_mut()
            .context("Encoder already closed")?
            .write_all(&frame.data)
            .context("Write fixture RGB frame")
    }
    fn finish(mut self) -> Result<()> {
        self.input.take();
        let status = self.child.wait()?;
        self.finished = true;
        let error = self
            .stderr
            .take()
            .context("Missing encoder reader")?
            .join()
            .map_err(|_| anyhow::anyhow!("Encoder reader panicked"))?;
        ensure!(status.success(), "Fixture encoder failed: {error}");
        Ok(())
    }
}
impl Drop for Encoder {
    fn drop(&mut self) {
        self.input.take();
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        if let Some(reader) = self.stderr.take() {
            let _ = reader.join();
        }
    }
}

fn directions(width: u32, height: u32) -> Vec<DVec3> {
    let longitude: Vec<_> = (0..width)
        .map(|x| (((x as f64 + 0.5) / width as f64 - 0.5) * std::f64::consts::TAU).sin_cos())
        .collect();
    (0..height)
        .flat_map(|y| {
            let (s, c) =
                ((0.5 - (y as f64 + 0.5) / height as f64) * std::f64::consts::PI).sin_cos();
            longitude
                .iter()
                .map(move |&(sin, cos)| DVec3::new(c * sin, s, c * cos))
        })
        .collect()
}

fn panorama_sample(frame: &RgbFrame, ray: DVec3) -> [u8; 3] {
    let x = (ray.x.atan2(ray.z) / std::f64::consts::TAU + 0.5) * frame.width as f64 - 0.5;
    let y = ((0.5 - ray.y.clamp(-1., 1.).asin() / std::f64::consts::PI) * frame.height as f64
        - 0.5)
        .clamp(0., (frame.height - 1) as f64);
    let (ix, iy) = (x.floor() as i32, y.floor() as u32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let at = |dx: i32, dy: u32, c: usize| {
        frame.data[(((iy + dy).min(frame.height - 1) * frame.width
            + (ix + dx).rem_euclid(frame.width as i32) as u32)
            * 3) as usize
            + c] as f64
    };
    std::array::from_fn(|c| {
        ((at(0, 0, c) * (1. - fx) + at(1, 0, c) * fx) * (1. - fy)
            + (at(0, 1, c) * (1. - fx) + at(1, 1, c) * fx) * fy)
            .round()
            .clamp(0., 255.) as u8
    })
}

fn stabilized_panorama(source: &RgbFrame, rotation: DQuat, rays: &[DVec3]) -> RgbFrame {
    let mut result = RgbFrame {
        width: source.width,
        height: source.height,
        data: vec![0; source.data.len()],
    };
    result
        .data
        .par_chunks_mut(3)
        .zip(rays.par_iter())
        .for_each(|(pixel, ray)| pixel.copy_from_slice(&panorama_sample(source, rotation * *ray)));
    result
}
fn occluded(index: usize, clean: bool) -> bool {
    !clean && (0.8..1.6).contains(&(index as f64 / FPS))
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    ensure!(
        (2..=3).contains(&args.len()),
        "object_recovery_fixture <X4.insv> <new-output.mkv> [--clean]"
    );
    let clean = args.get(2).is_some_and(|arg| arg == "--clean");
    ensure!(
        args.len() == 2 || clean,
        "Only optional --clean is supported"
    );
    let source_path = fs::canonicalize(Path::new(&args[0])).context("Resolve original X4 file")?;
    let source_before = fs::metadata(&source_path)?;
    let requested = PathBuf::from(&args[1]);
    ensure!(
        requested
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mkv")),
        "Fixture output must have.mkv extension"
    );
    let parent = requested
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let output =
        fs::canonicalize(parent)?.join(requested.file_name().context("Output filename missing")?);
    ensure!(source_path != output, "Fixture cannot overwrite source");
    let project_path = output.with_extension("gyro");
    let manifest_path = output.with_extension("fixture.json");
    let mut outputs = Outputs::new(&[output.clone(), project_path.clone(), manifest_path.clone()])?;
    let mut imported = import::open_media(&source_path, None)?;
    ensure!(
        imported.telemetry.camera == CameraModel::X4,
        "This fixture specifically requires the user-provided X4 recording"
    );
    ensure!(
        imported.project.trim_end >= START + SECONDS,
        "Original source is shorter than84seconds"
    );
    imported.project.calibration.guard = LensGuard::Standard;
    imported.project.calibration.guard_correction =
        imported.project.calibration.reference_guard != LensGuard::Standard;
    ensure!(
        !imported.project.calibration.guard_correction
            || optics::supports_calibration(&imported.project.calibration),
        "Exact X4 lens family has no available Standard cover correction"
    );
    imported.project.validate()?;
    let source = imported
        .project
        .source
        .as_ref()
        .context("Imported source missing")?;
    let native_fps = source.fps;
    let ffmpeg = media::tool_path("ffmpeg")?;
    let temporary_video = outputs.temporary(&output)?;
    let mut encoder = Encoder::new(&ffmpeg, &temporary_video)?;
    let rays = directions(WIDTH, HEIGHT);
    let mut decoder = media::FrameDecoder::new(source, START, FPS, 768)?;
    let mut queries = Vec::with_capacity(FRAMES);
    for index in 0..FRAMES {
        let frame = decoder
            .next_frame()?
            .with_context(|| format!("Original source ended before fixtureframe{index}"))?;
        let time = START + index as f64 / FPS;
        let orientation = imported.telemetry.frame_orientation_at_fps(
            time,
            native_fps,
            imported.project.imu_offset_seconds,
        );
        let compensation =
            render::stabilization_rotation_for_mode(Stabilization::Horizon, orientation);
        let masked = occluded(index, clean);
        let result = if masked {
            RgbFrame {
                width: WIDTH,
                height: HEIGHT,
                data: vec![128; (WIDTH * HEIGHT * 3) as usize],
            }
        } else {
            let panorama = render::equirectangular(&frame, &imported.project, WIDTH, HEIGHT);
            stabilized_panorama(&panorama, compensation, &rays)
        };
        encoder.write(&result)?;
        queries.push(serde_json::json!({"index":index,"output_seconds":index as f64/FPS,"nominal_original_seconds":time,
            "capture_midpoint_seconds":imported.telemetry.frame_capture_time_at(time,native_fps),"horizon_compensation_xyzw":compensation.to_array(),"fully_gray":masked}));
        if index % 12 == 11 {
            eprintln!("Rendered{}/{FRAMES} fixtureframes", index + 1);
        }
    }
    drop(decoder);
    encoder.finish()?;
    let source_after = fs::metadata(&source_path)?;
    ensure!(
        source_after.len() == source_before.len()
            && source_after.modified()? == source_before.modified()?,
        "Original source changed during read-only fixture generation"
    );
    let project = Project {
        source: Some(MediaSource {
            path: PathBuf::from(output.file_name().unwrap()),
            second_path: None,
            rear_first: false,
            layout: SourceLayout::Equirectangular,
            duration: SECONDS,
            fps: FPS,
        }),
        trim_end: SECONDS,
        stabilization: Stabilization::Off,
        keyframes: vec![Keyframe {
            smooth_follow: false,
            time: 0.,
            view: View {
                pitch: -30.,
                fov: 90.,
                ..View::default()
            },
        }],
        export: ExportSettings {
            fps: FPS,
            ..ExportSettings::default()
        },
        ..Project::default()
    };
    project.validate()?;
    let manifest = serde_json::json!({"purpose":"Real X4 image integration fixture with deliberate complete occlusion; not a person-accuracy benchmark",
        "original_file_name":source_path.file_name().unwrap().to_string_lossy(),"original_bytes":source_before.len(),"source_size_and_mtime_unchanged":true,
        "original_start_seconds":START,"original_end_exclusive_seconds":START+SECONDS,"source_native_fps":native_fps,
        "source_camera":imported.telemetry.camera,"source_firmware":imported.telemetry.provenance.firmware,
        "user_confirmed_cover":"Standard for this recording only; no global X4 inference",
        "factory_calibration":imported.project.calibration,"original_metadata_hints":{"68":imported.telemetry.provenance.offset_state_raw,"104":imported.telemetry.provenance.guard_detected_type_raw},
        "sampling_clock":"nominal79+i/12; FrameDecoder does not expose coded framePTS. Orientation uses originalFPS/exposure mapping at each nominal query.",
        "width":WIDTH,"height":HEIGHT,"fps":FPS,"frames":FRAMES,"seconds":SECONDS,
        "horizon":"baked into output RGB: raw-body sample ray=HorizonCompensation(sourceTime)*output sphere direction",
        "output_stabilization":"Off","initial_view":project.keyframes[0].view,
        "occlusion":{"enabled":!clean,"nominal_interval_seconds":[0.8,1.6],"fully_gray_frame_indices":(0..FRAMES).filter(|i|occluded(*i,clean)).collect::<Vec<_>>(),
            "first_gray_seconds":if clean {None}else{Some(10./FPS)},"last_gray_seconds":if clean {None}else{Some(19./FPS)},"first_restored_seconds":if clean {None}else{Some(20./FPS)},"rgb":[128,128,128]},
        "audio":"Artificial660Hz48kHzmonoPCM; original microphone content is not used",
        "ffmpeg_path":ffmpeg,"queries":queries,"telemetry_warnings":imported.telemetry.warnings});
    let temporary_project = outputs.bytes(&project_path, &serde_json::to_vec_pretty(&project)?)?;
    let temporary_manifest =
        outputs.bytes(&manifest_path, &serde_json::to_vec_pretty(&manifest)?)?;
    outputs.publish(&[
        (temporary_video, output.clone()),
        (temporary_project, project_path.clone()),
        (temporary_manifest, manifest_path.clone()),
    ])?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"video":output,"project":project_path,"manifest":manifest_path})
        )?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pixel_center_identity_and_half_turn_preserve_exact_panorama_samples() {
        let source = RgbFrame {
            width: 8,
            height: 4,
            data: (0..32).flat_map(|i| [i * 7, i * 3, 255 - i * 5]).collect(),
        };
        let rays = directions(8, 4);
        assert_eq!(
            stabilized_panorama(&source, DQuat::IDENTITY, &rays).data,
            source.data
        );
        let turned =
            stabilized_panorama(&source, DQuat::from_rotation_y(std::f64::consts::PI), &rays);
        for y in 0..4 {
            for x in 0..8 {
                assert_eq!(
                    &turned.data[(y * 8 + x) * 3..(y * 8 + x) * 3 + 3],
                    &source.data[(y * 8 + (x + 4) % 8) * 3..(y * 8 + (x + 4) % 8) * 3 + 3]
                );
            }
        }
    }
    #[test]
    fn occlusion_has_ten_exact_source_frames_and_clean_mode_has_none() {
        assert_eq!(
            (0..FRAMES)
                .filter(|i| occluded(*i, false))
                .collect::<Vec<_>>(),
            (10..20).collect::<Vec<_>>()
        );
        assert!((0..FRAMES).all(|i| !occluded(i, true)));
    }
}
