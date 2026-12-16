//! Synthetic, independent export diagnostics. Classical denoising/resampling is
//! checked against known clean pixels; this is not a real-camera quality claim.
use anyhow::{Context, Result, ensure};
use glam::DQuat;
use gyro_reframe::{
    enhancement::{Denoise, EnhancementSettings, Upscale},
    media::{self, FrameDecoder},
    model::{Codec, Keyframe, MediaSource, Project, SourceLayout, Stabilization, View},
    render::{self, RgbFrame},
};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

const WIDTH: u32 = 512;
const HEIGHT: u32 = 256;
const FPS: f64 = 8.;
const FRAME_COUNT: usize = 24;
const FIRST: usize = 4;
const EXPORTED: usize = 12;
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn folder() -> Result<PathBuf> {
    let parent = Path::new(env!("CARGO_MANIFEST_DIR")).join("test-output/export-enhancement");
    fs::create_dir_all(&parent)?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let path = parent.join(format!(
        "{}-{nonce}-{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&path)?;
    eprintln!("Export enhancement evidence: {}", path.display());
    Ok(path)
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

fn sharp_frame(index: usize) -> RgbFrame {
    let (width, height) = (WIDTH * 2, HEIGHT * 2);
    let mut frame = RgbFrame {
        width,
        height,
        data: vec![120; (width * height * 3) as usize],
    };
    for y in 0..height {
        for x in 0..width {
            let (u, v) = (
                (f64::from(x) + 0.5) / f64::from(width),
                (f64::from(y) + 0.5) / f64::from(height),
            );
            let mut rgb = [120; 3];
            if (0.52..0.60).contains(&u) && (0.34..0.66).contains(&v) {
                let level = if (x / 16) % 2 == 0 { 64 } else { 184 };
                rgb = [level; 3];
            }
            if (0.405..0.43).contains(&u) && (0.33..0.42).contains(&v) {
                rgb = [32, 150, 215];
            }
            let center = 0.46 + index as f64 * 0.005;
            if (u - center).abs() < 0.009 && (0.55..0.59).contains(&v) {
                rgb = [225; 3];
            }
            let at = ((y * width + x) * 3) as usize;
            frame.data[at..at + 3].copy_from_slice(&rgb);
        }
    }
    frame
}

fn low_frame(sharp: &RgbFrame) -> RgbFrame {
    let mut result = RgbFrame {
        width: WIDTH,
        height: HEIGHT,
        data: vec![0; (WIDTH * HEIGHT * 3) as usize],
    };
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            for channel in 0..3 {
                let total: u32 = (0..2)
                    .flat_map(|dy| (0..2).map(move |dx| (dx, dy)))
                    .map(|(dx, dy)| {
                        u32::from(
                            sharp.data[(((y * 2 + dy) * sharp.width + x * 2 + dx) * 3) as usize
                                + channel],
                        )
                    })
                    .sum();
                result.data[((y * WIDTH + x) * 3) as usize + channel] = ((total + 2) / 4) as u8;
            }
        }
    }
    result
}

fn noisy_frame(clean: &RgbFrame, index: usize) -> RgbFrame {
    let mut result = clean.clone();
    let mut state = (index as u32 + 1).wrapping_mul(0x9e37_79b9);
    let mut random = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 16) % 17) as i32
    };
    for pixel in result.data.as_chunks_mut::<3>().0 {
        let noise = (random() - random()) / 2;
        for channel in pixel {
            *channel = (i32::from(*channel) + noise).clamp(0, 255) as u8;
        }
    }
    result
}

fn encode_fixture(path: &Path, frames: &[RgbFrame]) -> Result<()> {
    let first = frames.first().context("Fixture frames")?;
    let mut child = command(media::tool_path("ffmpeg")?)
        .args([
            "-v", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
        ])
        .arg(format!("{}x{}", first.width, first.height))
        .args([
            "-framerate",
            "8",
            "-i",
            "pipe:0",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=if(lt(t\\,0.5)\\,0\\,0.2*sin(2*PI*880*t)):s=48000",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-t",
            "3",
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
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut stderr = child.stderr.take().context("Fixture stderr")?;
    let reader = thread::spawn(move || {
        let mut tail = VecDeque::new();
        let mut bytes = [0u8; 4096];
        while let Ok(count) = stderr.read(&mut bytes) {
            if count == 0 {
                break;
            }
            tail.extend(&bytes[..count]);
            while tail.len() > 32_768 {
                tail.pop_front();
            }
        }
        String::from_utf8_lossy(&tail.into_iter().collect::<Vec<_>>()).into_owned()
    });
    let written = (|| -> Result<()> {
        let mut input = child.stdin.take().context("Fixture stdin")?;
        for frame in frames {
            input.write_all(&frame.data)?;
        }
        Ok(())
    })();
    if written.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let errors = reader
        .join()
        .map_err(|_| anyhow::anyhow!("Fixture stderr reader panicked"))?;
    written?;
    ensure!(status.success(), "Fixture encoder: {errors}");
    Ok(())
}

fn project(path: PathBuf) -> Project {
    Project {
        source: Some(MediaSource {
            path,
            second_path: None,
            rear_first: false,
            layout: SourceLayout::Equirectangular,
            duration: 3.,
            fps: FPS,
        }),
        trim_start: 0.5,
        trim_end: 2.,
        stabilization: Stabilization::Off,
        keyframes: vec![Keyframe {
            smooth_follow: false,
            time: 0.,
            view: View {
                yaw: -3.,
                pitch: 6.,
                roll: 17.,
                fov: 82.,
            },
        }],
        export: gyro_reframe::model::ExportSettings {
            width: 192,
            height: 128,
            fps: FPS,
            codec: Codec::H264,
            crf: 8,
            ..Default::default()
        },
        ..Project::default()
    }
}

fn decode(path: &Path) -> Result<Vec<RgbFrame>> {
    let info = media::probe(path)?;
    let source = MediaSource {
        path: path.to_owned(),
        second_path: None,
        rear_first: false,
        layout: SourceLayout::Equirectangular,
        duration: info.duration,
        fps: info.fps,
    };
    let mut decoder = FrameDecoder::new(&source, 0., info.fps, info.width.max(info.height))?;
    let mut frames = Vec::new();
    while let Some(frame) = decoder.next_frame()? {
        ensure!(frames.len() < 64, "Unexpected unbounded output");
        frames.push(frame);
    }
    Ok(frames)
}

fn probe(path: &Path, codec: Codec, dimensions: (u32, u32), enhanced: bool) -> Result<Value> {
    let result = command(media::tool_path("ffprobe")?)
        .args([
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
        ])
        .arg(path)
        .output()?;
    ensure!(
        result.status.success(),
        "FFprobe: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let info: Value = serde_json::from_slice(&result.stdout)?;
    let streams = info["streams"].as_array().context("Output streams")?;
    let video = streams
        .iter()
        .find(|s| s["codec_type"] == "video")
        .context("Video")?;
    let audio = streams
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .context("Audio")?;
    let (video_codec, audio_codec) = match codec {
        Codec::H264 => ("h264", "aac"),
        Codec::H265 => ("hevc", "aac"),
        Codec::ProRes => ("prores", "pcm_s16le"),
    };
    ensure!(video["codec_name"] == video_codec && audio["codec_name"] == audio_codec);
    ensure!(video["width"] == dimensions.0 && video["height"] == dimensions.1);
    // The historical OFF rawvideo path omits SAR metadata. Its square default
    // must remain accepted; active filters explicitly promise setsar=1.
    ensure!(
        video["sample_aspect_ratio"] == "1:1"
            || (!enhanced && video["sample_aspect_ratio"].is_null())
    );
    ensure!(video["avg_frame_rate"] == "8/1");
    ensure!(video["nb_read_frames"] == "12");
    let duration = info["format"]["duration"]
        .as_str()
        .context("Duration")?
        .parse::<f64>()?;
    ensure!(
        (duration - 1.5).abs() < 0.04,
        "Wrong selected range: {duration}"
    );
    let audio_start = audio["start_time"].as_str().unwrap_or("0").parse::<f64>()?;
    ensure!(audio_start.abs() < 0.03 && audio["sample_rate"] == "48000");
    Ok(info)
}

fn audio_check(path: &Path) -> Result<Value> {
    let result = command(media::tool_path("ffmpeg")?)
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-vn", "-t", "0.1", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1",
        ])
        .output()?;
    ensure!(result.status.success());
    let samples: Vec<_> = result
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    ensure!(samples.len() >= 4500 && samples.iter().all(|v| v.is_finite()));
    let rms =
        (samples.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / samples.len() as f64).sqrt();
    let crossing = samples
        .windows(2)
        .filter(|v| v[0] <= 0. && v[1] > 0.)
        .count();
    let frequency = crossing as f64 * 48000. / samples.len() as f64;
    ensure!(
        rms > 0.08 && (frequency - 880.).abs() < 20.,
        "Audio trim/tone changed: rms{rms}, Hz{frequency}"
    );
    Ok(json!({"rms":rms,"positive_zero_crossing_hz":frequency}))
}

fn luma(frame: &RgbFrame, x: u32, y: u32) -> f64 {
    let at = ((y * frame.width + x) * 3) as usize;
    0.2126 * f64::from(frame.data[at])
        + 0.7152 * f64::from(frame.data[at + 1])
        + 0.0722 * f64::from(frame.data[at + 2])
}

fn quality(output: &[RgbFrame], clean: &[RgbFrame]) -> Result<Value> {
    ensure!(output.len() == EXPORTED && clean.len() == EXPORTED);
    let (mut squared, mut flat_count, mut trail_sum, mut trail_count) = (0., 0usize, 0., 0usize);
    let (mut bright, mut bright_count, mut dark, mut dark_count, mut object, mut object_count) =
        (0., 0usize, 0., 0usize, 0., 0usize);
    for index in 2..EXPORTED {
        let reference = &clean[index];
        let frame = &output[index];
        ensure!((frame.width, frame.height) == (reference.width, reference.height));
        for y in 3..frame.height - 3 {
            for x in 3..frame.width - 3 {
                let expected = luma(reference, x, y);
                let actual = luma(frame, x, y);
                let homogeneous = (-2..=2).all(|dy| {
                    (-2..=2).all(|dx| {
                        (luma(reference, (x as i32 + dx) as u32, (y as i32 + dy) as u32) - expected)
                            .abs()
                            < 0.1
                    })
                });
                if homogeneous && (expected - 120.).abs() < 0.1 {
                    squared += (actual - expected).powi(2);
                    flat_count += 1;
                }
                if homogeneous && (expected - 184.).abs() < 0.1 {
                    bright += actual;
                    bright_count += 1;
                }
                if homogeneous && (expected - 64.).abs() < 0.1 {
                    dark += actual;
                    dark_count += 1;
                }
                if homogeneous && expected > 220. {
                    object += actual;
                    object_count += 1;
                }
                if (expected - 120.).abs() < 0.1 && luma(&clean[index - 1], x, y) > 210. {
                    trail_sum += (actual - expected).abs();
                    trail_count += 1;
                }
            }
        }
    }
    ensure!(
        flat_count > 10_000
            && bright_count > 100
            && dark_count > 100
            && object_count > 30
            && trail_count > 30,
        "Fixture masks lack independent signal: {flat_count}/{bright_count}/{dark_count}/{object_count}/{trail_count}"
    );
    Ok(
        json!({"flat_rmse":(squared/flat_count as f64).sqrt(),"flat_samples":flat_count,"detail_bar_contrast":bright/bright_count as f64-dark/dark_count as f64,"moving_target_mean":object/object_count as f64,"trail_absolute_error":trail_sum/trail_count as f64,"trail_samples":trail_count}),
    )
}

fn mean_error(a: &RgbFrame, b: &RgbFrame) -> f64 {
    assert_eq!(a.data.len(), b.data.len());
    a.data
        .iter()
        .zip(&b.data)
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum::<f64>()
        / a.data.len() as f64
}

#[test]
fn settings_default_off_legacy_and_enabled_project_roundtrip() -> Result<()> {
    let root = folder()?;
    let mut project = Project::default();
    let settings = serde_json::to_value(project.export.enhancement)?;
    ensure!(settings == serde_json::to_value(EnhancementSettings::default())?);
    ensure!(project.export.enhancement.video_filter(192, 128)?.is_none());
    ensure!(project.export.enhancement.output_dimensions(192, 128)? == (192, 128));
    let mut legacy = serde_json::to_value(&project)?;
    legacy["export"]
        .as_object_mut()
        .unwrap()
        .remove("enhancement");
    let legacy_path = root.join("legacy-v2.gyro");
    fs::write(&legacy_path, serde_json::to_vec_pretty(&legacy)?)?;
    let restored = Project::load(&legacy_path)?;
    ensure!(serde_json::to_value(restored.export.enhancement)? == settings);
    project.export.width = 192;
    project.export.height = 128;
    project.export.enhancement = EnhancementSettings {
        denoise: Denoise::Strong,
        upscale: Upscale::X15,
        sharpen: true,
    };
    let enabled = root.join("enabled-v4.gyro");
    project.save(&enabled)?;
    let restored = Project::load(&enabled)?;
    ensure!(restored.version == 4 && restored.export.output_dimensions()? == (288, 192));
    ensure!(
        serde_json::to_value(restored.export.enhancement)?
            == serde_json::to_value(project.export.enhancement)?
    );
    ensure!(
        restored
            .export
            .enhancement
            .output_dimensions(190, 126)
            .is_err()
    );
    Ok(())
}

#[test]
fn actual_export_reduces_noise_without_erasing_detail_or_trailing_moving_targets() -> Result<()> {
    let root = folder()?;
    let sharp: Vec<_> = (0..FRAME_COUNT).map(sharp_frame).collect();
    let clean: Vec<_> = sharp.iter().map(low_frame).collect();
    let noisy: Vec<_> = clean
        .iter()
        .enumerate()
        .map(|(i, f)| noisy_frame(f, i))
        .collect();
    let master_path = root.join("known-sharp-master.mkv");
    encode_fixture(&master_path, &sharp)?;
    let clean_path = root.join("known-clean-low.mkv");
    encode_fixture(&clean_path, &clean)?;
    let noisy_path = root.join("noisy-low.mkv");
    encode_fixture(&noisy_path, &noisy)?;
    let before = fs::metadata(&noisy_path)?;
    let mut project = project(noisy_path.clone());
    project.validate()?;
    let truth: Vec<_> = (FIRST..FIRST + EXPORTED)
        .map(|i| {
            render::render(
                &clean[i],
                &project,
                i as f64 / FPS,
                192,
                128,
                DQuat::IDENTITY,
            )
        })
        .collect();
    let mut measured = Vec::new();
    let mut disabled = None;
    for (label, denoise) in [
        ("off", Denoise::Off),
        ("light", Denoise::Light),
        ("medium", Denoise::Medium),
        ("strong", Denoise::Strong),
    ] {
        project.export.enhancement = EnhancementSettings {
            denoise,
            upscale: Upscale::Off,
            sharpen: false,
        };
        let path = root.join(format!("{label}.mp4"));
        media::export(&project, &path, None, |_| {}, &AtomicBool::new(false))?;
        let info = probe(&path, Codec::H264, (192, 128), denoise != Denoise::Off)?;
        let frames = decode(&path)?;
        let metric = quality(&frames, &truth)?;
        if denoise == Denoise::Off {
            let expected = render::render(&noisy[FIRST], &project, 0.5, 192, 128, DQuat::IDENTITY);
            ensure!(
                mean_error(&frames[0], &expected) < 2.,
                "Default OFF altered geometry/rotation or selected the wrong source frame"
            );
            disabled = Some(metric.clone());
        }
        measured
            .push(json!({"label":label,"metric":metric,"probe":info,"audio":audio_check(&path)?}));
    }
    let off = disabled.unwrap();
    let mut previous = off["flat_rmse"].as_f64().unwrap();
    for row in measured.iter().skip(1) {
        let m = &row["metric"];
        let noise = m["flat_rmse"].as_f64().unwrap();
        ensure!(
            noise < previous,
            "Stronger denoising did not reduce known flat noise: {previous} -> {noise}; {row}"
        );
        previous = noise;
        ensure!(
            m["detail_bar_contrast"].as_f64().unwrap() > 100.,
            "Strong known bars were erased: {row}"
        );
        ensure!(
            m["moving_target_mean"].as_f64().unwrap() > 210.,
            "Moving target was erased: {row}"
        );
        ensure!(
            m["trail_absolute_error"].as_f64().unwrap()
                < off["trail_absolute_error"].as_f64().unwrap() + 3.,
            "Temporal filter left a motion trail: {row}"
        );
    }
    let mut scaled = Vec::new();
    for (label, upscale, codec, sharpen, dimensions) in [
        ("x15-hevc", Upscale::X15, Codec::H265, true, (288, 192)),
        ("x2-prores", Upscale::X2, Codec::ProRes, false, (384, 256)),
    ] {
        project.export.codec = codec;
        project.export.enhancement = EnhancementSettings {
            denoise: Denoise::Medium,
            upscale,
            sharpen,
        };
        let saved = root.join(format!("{label}.gyro"));
        project.save(&saved)?;
        let loaded = Project::load(&saved)?;
        ensure!(loaded.version == 4 && loaded.export.output_dimensions()? == dimensions);
        let extension = if codec == Codec::ProRes { "mov" } else { "mp4" };
        let path = root.join(format!("{label}.{extension}"));
        media::export(&loaded, &path, None, |_| {}, &AtomicBool::new(false))?;
        let info = probe(&path, codec, dimensions, true)?;
        let frames = decode(&path)?;
        ensure!(frames.len() == EXPORTED);
        // A changed roll/trim would produce a large image error even when the
        // codec metadata and scale alone looked correct. Master is noise-free
        // and has twice the source sampling density, independently of the filter.
        let expected = render::render(
            &sharp[FIRST],
            &loaded,
            0.5,
            dimensions.0,
            dimensions.1,
            DQuat::IDENTITY,
        );
        let difference = mean_error(&frames[0], &expected);
        ensure!(
            difference < 8.,
            "Upscaled output lost known scene, selected frame or rotation: {difference}"
        );
        scaled.push(json!({"label":label,"dimensions":dimensions,"probe":info,"master_reference_mean_byte_error":difference,"audio":audio_check(&path)?,"project":saved}));
    }
    let after = fs::metadata(&noisy_path)?;
    ensure!(before.len() == after.len() && before.modified()? == after.modified()?);
    let report = root.join("report.json");
    fs::write(
        &report,
        serde_json::to_vec_pretty(
            &json!({"fixture":"Invented high-resolution sharp ERP + exact2x box low-resolution + seeded frame-independent additive noise + moving object; FFV1 with known tone after0.5s silence","input_frames":FRAME_COUNT,"source_fps":FPS,"trim_seconds":[0.5,2.],"expected_frames":EXPORTED,"view":project.keyframes[0].view,"denoise":measured,"upscale":scaled,"noise_free_reference":"Known clean low-resolution pixels rendered without enhancement; upscale compared to independent sharp master","limitations":"Synthetic classical-filter behavior; no real-camera quality, recovered detail, neural superresolution or general perceptual-quality claim"}),
        )?,
    )?;
    eprintln!(
        "Export enhancement metrics: {}",
        serde_json::to_string_pretty(
            &json!({"denoise":measured.iter().map(|r|json!({"label":r["label"],"metric":r["metric"]})).collect::<Vec<_>>(),"upscale":scaled.iter().map(|r|json!({"label":r["label"],"error":r["master_reference_mean_byte_error"]})).collect::<Vec<_>>(),"report":report})
        )?
    );
    Ok(())
}
