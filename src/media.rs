//! FFmpeg transport. No shell commands are built; paths remain individual arguments.
use crate::{
    model::{Codec, MediaSource, Project, SourceLayout},
    render::RgbFrame,
    telemetry::Telemetry,
};
use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use std::{
    env,
    ffi::OsStr,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, ExitStatus, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Debug)]
pub struct VideoTrackInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: f64,
    pub start_time: f64,
}

#[derive(Clone, Debug)]
pub struct MediaInfo {
    pub width: u32,
    pub height: u32,
    pub duration: f64,
    pub fps: f64,
    pub video_streams: usize,
    pub video_tracks: Vec<VideoTrackInfo>,
    pub has_audio: bool,
}

fn command(program: impl AsRef<OsStr>) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = Command::new(program);
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
        cmd
    }
    #[cfg(not(windows))]
    {
        Command::new(program)
    }
}

/// Environment override, local portable bundle, then PATH. Never invokes a shell.
pub fn tool_path(name: &str) -> Result<PathBuf> {
    let variable = format!("GYROREFRAME_{}", name.to_uppercase());
    if let Some(path) = env::var_os(&variable) {
        let path = PathBuf::from(path);
        if !path.is_file() {
            bail!("{variable} does not point to a file: {}", path.display());
        }
        return Ok(path);
    }
    let executable = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_owned()
    };
    let mut directories = vec![env::current_dir()?.join("tools/ffmpeg/bin")];
    if let Ok(app) = env::current_exe()
        && let Some(parent) = app.parent()
    {
        directories.push(parent.join("tools/ffmpeg/bin"));
        directories.push(parent.join("ffmpeg/bin"));
        directories.push(parent.to_owned());
    }
    for dir in directories {
        let candidate = dir.join(&executable);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let candidate = dir.join(&executable);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    bail!("{name} was not found. Place its binary in tools/ffmpeg/bin or set {variable}.")
}

pub fn probe(path: &Path) -> Result<MediaInfo> {
    let output = command(tool_path("ffprobe")?)
        .args([
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .with_context(|| format!("Probe {}", path.display()))?;
    if !output.status.success() {
        bail!("ffprobe: {}", String::from_utf8_lossy(&output.stderr));
    }
    let json: Value = serde_json::from_slice(&output.stdout).context("Read ffprobe JSON")?;
    let streams = json["streams"].as_array().context("No media streams")?;
    let videos: Vec<_> = streams
        .iter()
        .filter(|s| {
            s["codec_type"] == "video"
                && s["disposition"]["attached_pic"].as_u64().unwrap_or(0) == 0
        })
        .collect();
    let video = videos.first().context("No video stream")?;
    let number = |value: &Value| {
        value
            .as_str()
            .and_then(|v| v.parse::<f64>().ok())
            .or_else(|| value.as_f64())
    };
    let duration = number(&json["format"]["duration"])
        .or_else(|| number(&video["duration"]))
        .context("Video duration is unavailable")?;
    let fps = ratio(video["avg_frame_rate"].as_str().unwrap_or("0/1"))
        .filter(|value| *value > 0.)
        .or_else(|| ratio(video["r_frame_rate"].as_str().unwrap_or("0/1")))
        .context("Video frame rate is unavailable")?;
    let info = MediaInfo {
        width: video["width"].as_u64().unwrap_or(0) as u32,
        height: video["height"].as_u64().unwrap_or(0) as u32,
        duration,
        fps,
        video_streams: videos.len(),
        video_tracks: videos
            .iter()
            .map(|stream| VideoTrackInfo {
                width: stream["width"].as_u64().unwrap_or(0) as u32,
                height: stream["height"].as_u64().unwrap_or(0) as u32,
                fps: ratio(stream["avg_frame_rate"].as_str().unwrap_or("0/1"))
                    .filter(|value| *value > 0.)
                    .or_else(|| ratio(stream["r_frame_rate"].as_str().unwrap_or("0/1")))
                    .unwrap_or(0.),
                duration: number(&stream["duration"]).unwrap_or(duration),
                start_time: number(&stream["start_time"]).unwrap_or(0.),
            })
            .collect(),
        has_audio: streams.iter().any(|s| s["codec_type"] == "audio"),
    };
    if info.width == 0
        || info.height == 0
        || !duration.is_finite()
        || duration <= 0.
        || !fps.is_finite()
        || fps <= 0.
    {
        bail!("Invalid source dimensions or timing");
    }
    Ok(info)
}

fn ratio(text: &str) -> Option<f64> {
    if let Some((a, b)) = text.split_once('/') {
        let denominator = b.parse::<f64>().ok()?;
        if denominator == 0. {
            None
        } else {
            Some(a.parse::<f64>().ok()? / denominator)
        }
    } else {
        text.parse().ok()
    }
}

fn validate_pair(
    first: &VideoTrackInfo,
    second: &VideoTrackInfo,
    start: f64,
    end: Option<f64>,
) -> Result<()> {
    if first.width == 0
        || first.height == 0
        || first.width != first.height
        || second.width != second.height
        || first.width != second.width
        || first.height != second.height
    {
        bail!(
            "Both lens videos must be matching square images; select the correct source layout and lens files"
        );
    }
    if !first.fps.is_finite()
        || !second.fps.is_finite()
        || first.fps <= 0.
        || second.fps <= 0.
        || (first.fps - second.fps).abs() > first.fps.max(second.fps) * 0.0001
    {
        bail!("The two lens videos must use the same frame rate");
    }
    let tolerance = (1.5 / first.fps).max(0.05);
    if !first.start_time.is_finite()
        || !second.start_time.is_finite()
        || (first.start_time - second.start_time).abs() > tolerance
    {
        bail!(
            "The two lens videos have different timeline start times and cannot be paired without synchronization"
        );
    }
    let requested_end = end.unwrap_or(start);
    for track in [first, second] {
        if !track.duration.is_finite()
            || track.duration <= start
            || requested_end > track.duration + 0.05
        {
            bail!("A lens video ends before the requested position or trim range");
        }
    }
    Ok(())
}

/// Shared import/preview/export checks for lens shapes, frame rates and timelines.
pub(crate) fn validate_layout(
    source: &MediaSource,
    info: &MediaInfo,
    start: f64,
    end: Option<f64>,
) -> Result<()> {
    match source.layout {
        SourceLayout::Equirectangular => {}
        SourceLayout::DualFisheye => {
            let ratio = info.width as f64 / (info.height as f64 * 2.);
            if (ratio - 1.).abs() > 0.03 {
                bail!(
                    "Packed dual fisheye input must be approximately 2:1. A single square lens image requires its second lens file"
                );
            }
        }
        SourceLayout::DualTracks => {
            if info.video_tracks.len() < 2 {
                bail!("DualTracks requires two square video streams in the source");
            }
            validate_pair(&info.video_tracks[0], &info.video_tracks[1], start, end)?;
        }
        SourceLayout::DualFiles => {
            let second = source
                .second_path
                .as_ref()
                .context("Select the second INSV file for DualFiles")?;
            if same_file(&source.path, second) {
                bail!("Select two different lens files");
            }
            let other = probe(second)?;
            let first_track = info
                .video_tracks
                .first()
                .context("First lens has no video stream")?;
            let second_track = other
                .video_tracks
                .first()
                .context("Second lens has no video stream")?;
            validate_pair(first_track, second_track, start, end)?;
        }
    }
    Ok(())
}

struct Process {
    child: Arc<Mutex<Child>>,
    stderr: Option<JoinHandle<String>>,
}

impl Process {
    fn spawn(mut cmd: Command) -> Result<Self> {
        let mut child = cmd.stderr(Stdio::piped()).spawn().context("Start FFmpeg")?;
        let mut stderr = child.stderr.take().context("Capture FFmpeg stderr")?;
        // Drain the whole pipe while retaining a bounded diagnostic tail.
        let error_reader = thread::spawn(move || {
            let mut tail = Vec::new();
            let mut chunk = [0; 4096];
            loop {
                match stderr.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        tail.extend_from_slice(&chunk[..n]);
                        if tail.len() > 65536 {
                            tail.drain(..tail.len() - 65536);
                        }
                    }
                }
            }
            String::from_utf8_lossy(&tail).into_owned()
        });
        Ok(Self {
            child: Arc::new(Mutex::new(child)),
            stderr: Some(error_reader),
        })
    }
    fn kill(&self) {
        if let Ok(mut child) = self.child.lock() {
            let _ = child.kill();
        }
    }
    fn wait(&mut self) -> Result<(ExitStatus, String)> {
        // Avoid holding the mutex during wait, so export's cancel watchdog can kill a stalled pipe.
        let status = loop {
            if let Some(status) = self
                .child
                .lock()
                .map_err(|_| anyhow!("FFmpeg process lock poisoned"))?
                .try_wait()?
            {
                break status;
            }
            thread::sleep(Duration::from_millis(15));
        };
        let errors = self
            .stderr
            .take()
            .map(|reader| reader.join().unwrap_or_default())
            .unwrap_or_default();
        Ok((status, errors))
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        if let Ok(mut child) = self.child.lock() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(reader) = self.stderr.take() {
            let _ = reader.join();
        }
    }
}

/// A cloneable cancellation capability for an active decoder, without access to its pipe.
/// Calling `cancel` kills the child so a worker blocked in `next_frame` can unwind.
/// The owning `FrameDecoder` still reaps the process and joins its diagnostic reader.
#[derive(Clone)]
pub struct DecoderAbort {
    child: Arc<Mutex<Child>>,
}

impl DecoderAbort {
    pub fn cancel(&self) {
        let mut child = self
            .child
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let _ = child.kill();
    }
}

/// One persistent decoder, shared by playback, tracking and export. Drop cancels and reaps it.
pub struct FrameDecoder {
    process: Process,
    stdout: ChildStdout,
    width: u32,
    height: u32,
    finished: bool,
}

impl FrameDecoder {
    pub fn abort_handle(&self) -> DecoderAbort {
        DecoderAbort {
            child: Arc::clone(&self.process.child),
        }
    }

    pub fn new(source: &MediaSource, start: f64, fps: f64, max_lens_size: u32) -> Result<Self> {
        if !start.is_finite() || start < 0. || !fps.is_finite() || fps <= 0. || max_lens_size < 2 {
            bail!("Invalid decoder timing or resolution");
        }
        let info = probe(&source.path)?;
        validate_layout(source, &info, start, None)?;
        let packed = source.layout != SourceLayout::Equirectangular;
        let max_width = if packed && source.layout != SourceLayout::DualFisheye {
            max_lens_size
        } else {
            max_lens_size.saturating_mul(2)
        };
        let scale = (max_width as f64 / info.width as f64)
            .min(max_lens_size as f64 / info.height as f64)
            .min(1.);
        let input_width = ((info.width as f64 * scale).round() as u32).max(2);
        let lens_width = if source.layout == SourceLayout::DualFisheye {
            (input_width / 2).max(1)
        } else {
            input_width
        };
        let height = ((info.height as f64 * scale).round() as u32).max(2);
        let width = if packed { lens_width * 2 } else { input_width };
        let hwaccel = env::var("GYROREFRAME_HWACCEL").unwrap_or_else(|_| {
            if cfg!(windows) {
                "auto".into()
            } else {
                "none".into()
            }
        });
        let decode_threads = env::var("GYROREFRAME_DECODE_THREADS")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .filter(|count| (1..=64).contains(count))
            .unwrap_or(4)
            .to_string();
        let mut cmd = command(tool_path("ffmpeg")?);
        cmd.args([
            "-v",
            "error",
            "-nostdin",
            "-filter_threads",
            "1",
            "-filter_complex_threads",
            "1",
            "-hwaccel",
            &hwaccel,
            "-threads",
            &decode_threads,
            "-noautorotate",
            "-ss",
        ])
        .arg(format!("{start:.9}"))
        .arg("-i")
        .arg(&source.path);
        if source.layout == SourceLayout::DualFiles {
            cmd.args([
                "-hwaccel",
                &hwaccel,
                "-threads",
                &decode_threads,
                "-noautorotate",
                "-ss",
            ])
            .arg(format!("{start:.9}"))
            .arg("-i")
            .arg(source.second_path.as_ref().unwrap());
        }
        match source.layout {
            SourceLayout::DualTracks | SourceLayout::DualFiles => {
                let (front, rear) = match (source.layout, source.rear_first) {
                    (SourceLayout::DualTracks, true) => ("0:v:1", "0:v:0"),
                    (SourceLayout::DualTracks, false) => ("0:v:0", "0:v:1"),
                    _ => ("0:v:0", "1:v:0"),
                };
                let filter = format!(
                    "[{front}]fps={fps:.9},scale={lens_width}:{height},setsar=1[a];[{rear}]fps={fps:.9},scale={lens_width}:{height},setsar=1[b];[a][b]hstack=inputs=2:shortest=1[out]"
                );
                cmd.arg("-filter_complex")
                    .arg(filter)
                    .args(["-map", "[out]"]);
            }
            _ => {
                cmd.args(["-map", "0:v:0", "-vf"])
                    .arg(format!("fps={fps:.9},scale={width}:{height},setsar=1"));
            }
        }
        cmd.args([
            "-an", "-sn", "-dn", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stdin(Stdio::null());
        let process = Process::spawn(cmd)?;
        let stdout = process
            .child
            .lock()
            .map_err(|_| anyhow!("FFmpeg process lock poisoned"))?
            .stdout
            .take()
            .context("Capture decoded frames")?;
        Ok(Self {
            process,
            stdout,
            width,
            height,
            finished: false,
        })
    }

    pub fn next_frame(&mut self) -> Result<Option<RgbFrame>> {
        if self.finished {
            return Ok(None);
        }
        let mut data = vec![0; self.width as usize * self.height as usize * 3];
        let mut read = 0;
        while read < data.len() {
            match self.stdout.read(&mut data[read..]) {
                Ok(0) => {
                    self.finished = true;
                    let (status, error) = self.process.wait()?;
                    if !status.success() {
                        bail!("FFmpeg decoder: {error}");
                    }
                    if read != 0 {
                        bail!("FFmpeg returned a truncated RGB frame");
                    }
                    return Ok(None);
                }
                Ok(n) => read += n,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error).context("Read decoded frame"),
            }
        }
        Ok(Some(RgbFrame {
            width: self.width,
            height: self.height,
            data,
        }))
    }
}

pub fn decode_frame(source: &MediaSource, time: f64, max_lens_size: u32) -> Result<RgbFrame> {
    let mut decoder = FrameDecoder::new(source, time, source.fps, max_lens_size)?;
    decoder
        .next_frame()?
        .context("No video frame at this timestamp")
}

struct PartialOutput(PathBuf);
impl Drop for PartialOutput {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
struct WatcherDone(Arc<AtomicBool>);
impl Drop for WatcherDone {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

#[cfg(windows)]
fn publish_complete(temporary: &Path, output: &Path) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(existing: *const u16, destination: *const u16, flags: u32) -> i32;
    }
    let existing: Vec<u16> = temporary.as_os_str().encode_wide().chain(Some(0)).collect();
    let destination: Vec<u16> = output.as_os_str().encode_wide().chain(Some(0)).collect();
    // With no MOVEFILE_REPLACE_EXISTING flag Windows refuses an existing destination.
    // A same-directory move also works on removable FAT/exFAT volumes that cannot hard-link.
    let result = unsafe { MoveFileExW(existing.as_ptr(), destination.as_ptr(), 0) };
    if result == 0 {
        return Err(std::io::Error::last_os_error())
            .context("Publish completed export without overwriting an existing file");
    }
    Ok(())
}

#[cfg(not(windows))]
fn publish_complete(temporary: &Path, output: &Path) -> Result<()> {
    fs::hard_link(temporary, output)
        .context("Publish completed export without overwriting an existing file")
}

/// Stream decode → calibrated render → encode with a single decoder/encoder pair.
/// Audio from the first source is trimmed at the same source time and remuxed synchronously.
pub fn export(
    project: &Project,
    output: &Path,
    telemetry: Option<&Telemetry>,
    progress: impl Fn(f32),
    cancel: &AtomicBool,
) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        bail!("Export cancelled");
    }
    project.validate()?;
    let video_filter = project
        .export
        .enhancement
        .video_filter(project.export.width, project.export.height)?;
    let source = project
        .source
        .as_ref()
        .context("Open a source before exporting")?;
    if output.exists() {
        bail!("Output already exists; choose a new filename");
    }
    if same_file(&source.path, output)
        || source
            .second_path
            .as_ref()
            .is_some_and(|path| same_file(path, output))
    {
        bail!("Output must not overwrite a source file");
    }
    let info = probe(&source.path)?;
    validate_layout(source, &info, project.trim_start, Some(project.trim_end))?;
    if project.trim_end > info.duration + 0.05 {
        bail!("The requested trim exceeds the source media duration");
    }
    let duration = project.trim_end - project.trim_start;
    let fps = project.export.fps;
    let frames = (duration * fps).ceil() as usize;
    let extension = match project.export.codec {
        Codec::ProRes => "mov",
        _ => "mp4",
    };
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if !parent.is_dir() {
        bail!("Output folder does not exist");
    }
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let partial = PartialOutput(parent.join(format!(
        ".gyro-reframe-{}-{nonce}.part.{extension}",
        std::process::id()
    )));
    // Export preserves the native lens resolution; no preview downsampling is reused.
    let mut decoder =
        FrameDecoder::new(source, project.trim_start, fps, info.height.max(info.width))?;
    let mut renderer = crate::engine::Renderer::new();
    let mut cmd = command(tool_path("ffmpeg")?);
    cmd.args([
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
    .arg(format!(
        "{}x{}",
        project.export.width, project.export.height
    ))
    .arg("-framerate")
    .arg(format!("{fps:.9}"))
    .args(["-i", "pipe:0"]);
    if info.has_audio {
        cmd.arg("-ss")
            .arg(format!("{:.9}", project.trim_start))
            .arg("-i")
            .arg(&source.path);
    }
    cmd.args(["-map", "0:v:0"]);
    if info.has_audio {
        cmd.args(["-map", "1:a:0", "-af"])
            .arg(format!("atrim=duration={duration:.9},asetpts=PTS-STARTPTS"));
        match project.export.codec {
            Codec::ProRes => {
                cmd.args(["-c:a", "pcm_s16le"]);
            }
            _ => {
                cmd.args(["-c:a", "aac", "-b:a", "192k"]);
            }
        }
    }
    if let Some(filter) = video_filter {
        cmd.args(["-vf", &filter]);
    }
    match project.export.codec {
        Codec::H264 => {
            cmd.args(["-c:v", "libx264", "-preset", "medium", "-crf"])
                .arg(project.export.crf.to_string())
                .args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"]);
        }
        Codec::H265 => {
            cmd.args(["-c:v", "libx265", "-preset", "medium", "-crf"])
                .arg(project.export.crf.to_string())
                .args([
                    "-pix_fmt",
                    "yuv420p",
                    "-tag:v",
                    "hvc1",
                    "-movflags",
                    "+faststart",
                ]);
        }
        Codec::ProRes => {
            cmd.args([
                "-c:v",
                "prores_ks",
                "-profile:v",
                "3",
                "-pix_fmt",
                "yuv422p10le",
            ]);
        }
    }
    cmd.arg("-t")
        .arg(format!("{duration:.9}"))
        .arg("-f")
        .arg(if project.export.codec == Codec::ProRes {
            "mov"
        } else {
            "mp4"
        })
        .arg(&partial.0)
        .stdin(Stdio::piped())
        .stdout(Stdio::null());
    let mut encoder = Process::spawn(cmd)?;
    let mut input = encoder
        .child
        .lock()
        .map_err(|_| anyhow!("FFmpeg process lock poisoned"))?
        .stdin
        .take()
        .context("Open encoder pipe")?;
    let result = thread::scope(|scope| {
        let done = Arc::new(AtomicBool::new(false));
        let _done_guard = WatcherDone(Arc::clone(&done));
        let decoder_child = Arc::clone(&decoder.process.child);
        let encoder_child = Arc::clone(&encoder.child);
        let done_ref = Arc::clone(&done);
        let watcher = scope.spawn(move || {
            while !done_ref.load(Ordering::Acquire) {
                if cancel.load(Ordering::Acquire) {
                    if let Ok(mut process) = decoder_child.lock() {
                        let _ = process.kill();
                    }
                    if let Ok(mut process) = encoder_child.lock() {
                        let _ = process.kill();
                    }
                    break;
                }
                thread::sleep(Duration::from_millis(25));
            }
        });
        let result = (|| -> Result<()> {
            progress(0.);
            let mut rendered = 0;
            for index in 0..frames {
                if cancel.load(Ordering::Acquire) {
                    bail!("Export cancelled");
                }
                let Some(frame) = decoder.next_frame()? else {
                    break;
                };
                let time = project.trim_start + index as f64 / fps;
                let orientation = telemetry
                    .map(|data| {
                        data.frame_orientation_at_fps(time, source.fps, project.imu_offset_seconds)
                    })
                    .unwrap_or(glam::DQuat::IDENTITY);
                let image = renderer.render(
                    &frame,
                    project,
                    time,
                    project.export.width,
                    project.export.height,
                    orientation,
                );
                if cancel.load(Ordering::Acquire) {
                    bail!("Export cancelled");
                }
                input
                    .write_all(&image.data)
                    .context("Write rendered frame to encoder")?;
                rendered += 1;
                progress(((index + 1) as f32 / frames.max(1) as f32 * 0.98).min(0.98));
            }
            if rendered == 0 {
                bail!("No frames decoded in the selected range");
            }
            if rendered < (duration * fps).floor().max(1.) as usize {
                bail!(
                    "Decoder ended before the requested trim range; check both lens files and source timing"
                );
            }
            // The decoder may have more source frames after trim_end. Reap it before waiting on the encoder.
            decoder.process.kill();
            drop(input);
            let (status, errors) = encoder.wait()?;
            if cancel.load(Ordering::Acquire) {
                bail!("Export cancelled");
            }
            if !status.success() {
                bail!("FFmpeg encoder: {errors}");
            }
            Ok(())
        })();
        done.store(true, Ordering::Release);
        let _ = watcher.join();
        if cancel.load(Ordering::Acquire) {
            Err(anyhow!("Export cancelled"))
        } else {
            result
        }
    });
    result?;
    if cancel.load(Ordering::Acquire) {
        bail!("Export cancelled");
    }
    publish_complete(&partial.0, output)?;
    progress(1.);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render;
    #[test]
    fn frame_rates_parse_rational_and_reject_zero_denominator() {
        assert!((ratio("30000/1001").unwrap() - 29.97002997).abs() < 1e-8);
        assert_eq!(ratio("0/0"), None);
    }

    #[test]
    fn paired_lens_validation_checks_shape_clock_and_selected_range() {
        let first = VideoTrackInfo {
            width: 96,
            height: 96,
            fps: 30.,
            duration: 2.,
            start_time: 0.,
        };
        let mut second = first.clone();
        second.duration = 1.8;
        assert!(validate_pair(&first, &second, 0.5, Some(1.5)).is_ok());
        assert!(validate_pair(&first, &second, 0.5, Some(1.9)).is_err());
        second = first.clone();
        second.fps = 29.97;
        assert!(validate_pair(&first, &second, 0., None).is_err());
        second = first.clone();
        second.start_time = 0.2;
        assert!(validate_pair(&first, &second, 0., None).is_err());
        second = first.clone();
        second.height = 80;
        assert!(validate_pair(&first, &second, 0., None).is_err());
    }

    #[test]
    #[ignore = "Requires GYROREFRAME_TEST_INSV and a local FFmpeg bundle"]
    fn actual_insv_decode_render_and_short_audio_export() -> Result<()> {
        let path = PathBuf::from(
            env::var_os("GYROREFRAME_TEST_INSV").context("Set GYROREFRAME_TEST_INSV")?,
        );
        let info = probe(&path)?;
        let motion = crate::telemetry::inspect(&path).ok();
        let rear_first = motion
            .as_ref()
            .and_then(|motion| motion.provenance.video_track_rear_first)
            .unwrap_or(false);
        let source = MediaSource {
            path,
            second_path: None,
            rear_first,
            layout: if info.video_streams >= 2 {
                SourceLayout::DualTracks
            } else {
                SourceLayout::DualFisheye
            },
            duration: info.duration,
            fps: info.fps,
        };
        eprintln!(
            "Actual source: {} square video tracks, rear_first={} (metadata hint {:?})",
            info.video_streams,
            rear_first,
            motion
                .as_ref()
                .and_then(|motion| motion.provenance.video_track_rear_first)
        );
        let mut project = Project {
            source: Some(source.clone()),
            trim_start: 1.,
            trim_end: 2.,
            ..Default::default()
        };
        if let Some(calibration) = motion.as_ref().and_then(|m| m.calibration.clone()) {
            project.calibration = calibration;
        }
        project.export.width = 320;
        project.export.height = 180;
        project.export.fps = 10.;
        let frame = decode_frame(&source, 1., 360)?;
        assert!(frame.valid());
        assert!(frame.data.iter().any(|v| *v > 20));
        let image = render::render(&frame, &project, 1., 320, 180, glam::DQuat::IDENTITY);
        assert!(image.data.iter().any(|v| *v > 20));
        let directory = Path::new("target/test-artifacts");
        fs::create_dir_all(directory)?;
        image::save_buffer(
            directory.join("actual-insv-preview.png"),
            &image.data,
            320,
            180,
            image::ColorType::Rgb8,
        )?;
        let output = directory.join(format!(
            "actual-insv-{}.mp4",
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        export(
            &project,
            &output,
            motion.as_ref(),
            |_| {},
            &AtomicBool::new(false),
        )?;
        let result = probe(&output)?;
        assert_eq!((result.width, result.height), (320, 180));
        assert!((result.duration - 1.).abs() < 0.2);
        assert_eq!(result.has_audio, info.has_audio);
        Ok(())
    }

    fn run_fixture(arguments: &[&str]) -> Result<()> {
        let output = command(tool_path("ffmpeg")?)
            .args(["-v", "error", "-nostdin", "-y"])
            .args(arguments)
            .output()?;
        if !output.status.success() {
            bail!(
                "Fixture FFmpeg: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        Ok(())
    }

    fn write_test_audio(path: &Path) -> Result<()> {
        let sample_rate = 48000u32;
        let samples = sample_rate * 2;
        let size = samples * 2;
        let mut bytes = Vec::with_capacity(size as usize + 44);
        bytes.extend(b"RIFF");
        bytes.extend((size + 36).to_le_bytes());
        bytes.extend(b"WAVEfmt ");
        bytes.extend(16u32.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(sample_rate.to_le_bytes());
        bytes.extend((sample_rate * 2).to_le_bytes());
        bytes.extend(2u16.to_le_bytes());
        bytes.extend(16u16.to_le_bytes());
        bytes.extend(b"data");
        bytes.extend(size.to_le_bytes());
        for index in 0..samples {
            let t = index as f64 / sample_rate as f64;
            let frequency = if t < 1. { 440. } else { 880. };
            let value = (12000. * (std::f64::consts::TAU * frequency * t).sin()) as i16;
            bytes.extend(value.to_le_bytes());
        }
        fs::write(path, bytes)?;
        Ok(())
    }

    fn verify_audio_trim(path: &Path) -> Result<()> {
        let output = command(tool_path("ffmpeg")?)
            .args(["-v", "error", "-i"])
            .arg(path)
            .args([
                "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le", "pipe:1",
            ])
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let audio = output
            .stdout
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| i16::from_le_bytes([p[0], p[1]]))
            .collect::<Vec<_>>();
        assert!(
            audio.len() >= 20000,
            "Expected half a second of synchronized audio"
        );
        let start = 4800usize;
        let end = audio.len().min(19200);
        let crossings = audio[start..end]
            .windows(2)
            .filter(|p| p[0] <= 0 && p[1] > 0)
            .count();
        let frequency = crossings as f64 * 48000. / (end - start) as f64;
        assert!(
            (frequency - 880.).abs() < 15.,
            "Trim should contain the 880Hz second half, got {frequency}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "Requires a local FFmpeg with libx264/libx265/prores_ks encoders"]
    fn synthetic_all_layouts_codecs_audio_and_cancellation() -> Result<()> {
        let directory = env::current_dir()?.join("target/test-artifacts/pipeline");
        fs::create_dir_all(&directory)?;
        let audio = directory.join("clock.wav");
        write_test_audio(&audio)?;
        let audio_text = audio.to_str().context("Fixture path encoding")?;
        let first = directory.join("front.mkv");
        let rear = directory.join("rear.mkv");
        let panorama = directory.join("panorama.mkv");
        let tracks = directory.join("tracks.mkv");
        let packed = directory.join("packed.mkv");
        for (path, filter) in [
            (&first, "testsrc2=size=96x96:rate=10:duration=2"),
            (&rear, "smptebars=size=96x96:rate=10:duration=2"),
            (&panorama, "testsrc2=size=192x96:rate=10:duration=2"),
        ] {
            run_fixture(&[
                "-f",
                "lavfi",
                "-i",
                filter,
                "-i",
                audio_text,
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "pcm_s16le",
                "-t",
                "2",
                path.to_str().unwrap(),
            ])?;
        }
        run_fixture(&[
            "-i",
            first.to_str().unwrap(),
            "-i",
            rear.to_str().unwrap(),
            "-map",
            "0:v:0",
            "-map",
            "1:v:0",
            "-map",
            "0:a:0",
            "-c",
            "copy",
            tracks.to_str().unwrap(),
        ])?;
        run_fixture(&[
            "-i",
            first.to_str().unwrap(),
            "-i",
            rear.to_str().unwrap(),
            "-filter_complex",
            "[0:v:0][1:v:0]hstack=inputs=2[v]",
            "-map",
            "[v]",
            "-map",
            "0:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            packed.to_str().unwrap(),
        ])?;
        let mut base = Project {
            trim_start: 1.,
            trim_end: 1.5,
            ..Default::default()
        };
        base.export.width = 160;
        base.export.height = 90;
        base.export.fps = 10.;
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        for (layout, path, second) in [
            (SourceLayout::Equirectangular, &panorama, None),
            (SourceLayout::DualFisheye, &packed, None),
            (SourceLayout::DualTracks, &tracks, None),
            (SourceLayout::DualFiles, &first, Some(rear.clone())),
        ] {
            let mut project = base.clone();
            project.source = Some(MediaSource {
                path: path.clone(),
                second_path: second,
                rear_first: false,
                layout,
                duration: 2.,
                fps: 10.,
            });
            let frame = decode_frame(project.source.as_ref().unwrap(), 1., 96)?;
            assert!(frame.valid());
            let output = directory.join(format!("{layout:?}-{nonce}.mp4"));
            export(&project, &output, None, |_| {}, &AtomicBool::new(false))?;
            let info = probe(&output)?;
            assert_eq!((info.width, info.height), (160, 90));
            assert!((info.duration - 0.5).abs() < 0.15);
            assert!(info.has_audio);
            verify_audio_trim(&output)?;
            // Existing user content must be preserved even when it is another export.
            let before = fs::metadata(&output)?.len();
            assert!(export(&project, &output, None, |_| {}, &AtomicBool::new(false)).is_err());
            assert_eq!(fs::metadata(&output)?.len(), before);
            base.source = project.source;
        }
        for codec in [Codec::H265, Codec::ProRes] {
            let mut project = base.clone();
            project.export.codec = codec;
            let output = directory.join(format!(
                "{codec:?}-{nonce}.{}",
                if codec == Codec::ProRes { "mov" } else { "mp4" }
            ));
            export(&project, &output, None, |_| {}, &AtomicBool::new(false))?;
            let info = probe(&output)?;
            assert_eq!((info.width, info.height), (160, 90));
            assert!((info.duration - 0.5).abs() < 0.15);
            verify_audio_trim(&output)?;
        }
        let cancel = AtomicBool::new(false);
        let cancelled = directory.join(format!("cancelled-{nonce}.mp4"));
        let result = export(
            &base,
            &cancelled,
            None,
            |progress| {
                if progress > 0.1 {
                    cancel.store(true, Ordering::Release)
                }
            },
            &cancel,
        );
        assert!(result.is_err());
        assert!(!cancelled.exists());
        assert!(
            fs::read_dir(&directory)?.all(|entry| !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".part.")),
            "Cancelled exports must clean their partial output"
        );
        // Publishing must also refuse a destination that appeared after the initial existence check.
        let temp = directory.join(format!("publish-{nonce}.tmp"));
        let destination = directory.join(format!("existing-{nonce}.tmp"));
        fs::write(&temp, b"new")?;
        fs::write(&destination, b"existing")?;
        assert!(publish_complete(&temp, &destination).is_err());
        assert_eq!(fs::read(&destination)?, b"existing");
        fs::remove_file(temp)?;
        fs::remove_file(destination)?;
        Ok(())
    }

    #[test]
    #[ignore = "Requires a local FFmpeg; validates real track packing and calibrated lens assignment"]
    fn rear_first_swaps_only_dual_tracks_before_calibrated_rendering() -> Result<()> {
        let directory = env::current_dir()?.join("target/test-artifacts/track-order");
        fs::create_dir_all(&directory)?;
        let red = directory.join("red.mkv");
        let blue = directory.join("blue.mkv");
        let tracks = directory.join("two-tracks.mkv");
        let packed = directory.join("packed.mkv");
        for (path, color) in [(&red, "red"), (&blue, "blue")] {
            run_fixture(&[
                "-f",
                "lavfi",
                "-i",
                &format!("color=c={color}:s=64x64:r=10:d=1"),
                "-c:v",
                "ffv1",
                path.to_str().unwrap(),
            ])?;
        }
        run_fixture(&[
            "-i",
            red.to_str().unwrap(),
            "-i",
            blue.to_str().unwrap(),
            "-map",
            "0:v:0",
            "-map",
            "1:v:0",
            "-c",
            "copy",
            tracks.to_str().unwrap(),
        ])?;
        run_fixture(&[
            "-i",
            red.to_str().unwrap(),
            "-i",
            blue.to_str().unwrap(),
            "-filter_complex",
            "[0:v:0][1:v:0]hstack=inputs=2[v]",
            "-map",
            "[v]",
            "-c:v",
            "ffv1",
            packed.to_str().unwrap(),
        ])?;
        let check = |source: MediaSource, front_blue: bool| -> Result<()> {
            let frame = decode_frame(&source, 0.1, 64)?;
            let mut project = Project {
                source: Some(source),
                trim_end: 1.,
                ..Default::default()
            };
            for (yaw, blue_expected) in [(0., front_blue), (180., !front_blue)] {
                project.keyframes[0].view.yaw = yaw;
                let view = render::render(&frame, &project, 0.1, 3, 3, glam::DQuat::IDENTITY);
                let pixel = &view.data[12..15];
                if blue_expected {
                    assert!(
                        pixel[2] > 220 && pixel[0] < 40,
                        "Expected blue at yaw {yaw}, got {pixel:?}"
                    );
                } else {
                    assert!(
                        pixel[0] > 220 && pixel[2] < 40,
                        "Expected red at yaw {yaw}, got {pixel:?}"
                    );
                }
            }
            Ok(())
        };
        for rear_first in [false, true] {
            check(
                MediaSource {
                    path: tracks.clone(),
                    second_path: None,
                    layout: SourceLayout::DualTracks,
                    duration: 1.,
                    fps: 10.,
                    rear_first,
                },
                rear_first,
            )?;
        }
        // The packed and explicit-file orders are already physical front/rear;
        // the container's two-track metadata flag must not flip those layouts.
        check(
            MediaSource {
                path: red.clone(),
                second_path: Some(blue),
                layout: SourceLayout::DualFiles,
                duration: 1.,
                fps: 10.,
                rear_first: true,
            },
            false,
        )?;
        check(
            MediaSource {
                path: packed,
                second_path: None,
                layout: SourceLayout::DualFisheye,
                duration: 1.,
                fps: 10.,
                rear_first: true,
            },
            false,
        )?;
        let incomplete = MediaSource {
            path: red,
            second_path: None,
            layout: SourceLayout::DualFisheye,
            duration: 1.,
            fps: 10.,
            rear_first: false,
        };
        assert!(
            FrameDecoder::new(&incomplete, 0., 10., 64).is_err(),
            "One square lens must not masquerade as a packed pair"
        );
        Ok(())
    }

    #[test]
    #[ignore = "Requires a local FFmpeg; exercises a real blocked live-video pipe"]
    fn decoder_abort_unblocks_a_worker_and_reaps_the_live_child() -> Result<()> {
        let mut cmd = command(tool_path("ffmpeg")?);
        cmd.args([
            "-v",
            "error",
            "-nostdin",
            "-re",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=32x32:rate=1",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stdin(Stdio::null());
        let process = Process::spawn(cmd)?;
        let stdout = process
            .child
            .lock()
            .unwrap()
            .stdout
            .take()
            .context("Capture live fixture frames")?;
        let mut decoder = FrameDecoder {
            process,
            stdout,
            width: 32,
            height: 32,
            finished: false,
        };
        assert!(
            decoder.next_frame()?.is_some(),
            "Read one frame before cancelling a live decoder"
        );
        let abort = decoder.abort_handle();
        let proxy = abort.clone();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let worker = thread::spawn(move || {
            let _ = started_tx.send(());
            // Input is paced at one frame/second; this read should be in flight
            // when another thread kills the child through its opaque handle.
            let result = decoder.next_frame();
            drop(decoder);
            let _ = done_tx.send(result.is_err() || matches!(result, Ok(None)));
        });
        started_rx.recv_timeout(Duration::from_secs(2))?;
        thread::sleep(Duration::from_millis(50));
        let began = std::time::Instant::now();
        proxy.cancel();
        let stopped = done_rx.recv_timeout(Duration::from_millis(750));
        // Always cancel before examining the timeout, so a failed assertion
        // cannot leave the infinite fixture process alive.
        abort.cancel();
        assert!(stopped.context("Decoder read remained blocked after cancellation")?);
        worker
            .join()
            .map_err(|_| anyhow!("Decoder lifecycle worker panicked"))?;
        assert!(began.elapsed() < Duration::from_millis(750));
        assert!(
            abort.child.lock().unwrap().try_wait()?.is_some(),
            "The owning decoder must reap the child even while abort handles survive"
        );
        abort.cancel(); // A capability retained after normal teardown is harmless.
        Ok(())
    }
}
