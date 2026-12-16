//! Audio preview: FFmpeg decodes on a worker; rodio only consumes bounded PCM queues.
//! The reported clock counts media frames pulled by the output callback. It does not count
//! decoding ahead or emergency underrun silence, and does not claim hardware-DAC timestamps.

use crate::media;
use anyhow::{Context, Result, bail, ensure};
use rodio::{OutputStream, OutputStreamBuilder, Sink, Source, cpal::traits::HostTrait};
use std::{
    io::Read,
    marker::PhantomData,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

const RATE: u32 = 48_000;
const CHANNELS: u16 = 2;
const CHUNK_FRAMES: usize = 480; // 10 ms of stereo f32.
const CHUNK_SAMPLES: usize = CHUNK_FRAMES * CHANNELS as usize;
const QUEUE_CHUNKS: usize = 200; // Exactly 2 seconds queued, plus one in-flight chunk.
const STDERR_LIMIT: usize = 16_384;

#[derive(Default)]
struct Clock {
    frames: AtomicU64,
    finished: AtomicBool,
    cancelled: AtomicBool,
}

/// Keep this engine on the UI thread. Audio callbacks own only a `PcmSource`; they never
/// touch the FFmpeg pipe, process handle, UI state, or the output-stream owner.
pub struct AudioPreview {
    stream: OutputStream,
    sink: Option<Sink>,
    worker: Option<DecodeWorker>,
    clock: Option<Arc<Clock>>,
    start: f64,
    end: f64,
    paused_position: Option<f64>,
    volume: f32,
    errors: Receiver<String>,
    error_sender: SyncSender<String>,
    device_failed: Arc<AtomicBool>,
    _ui_thread: PhantomData<Rc<()>>,
}

impl AudioPreview {
    /// Opens the default output device, then alternate configurations/devices if necessary.
    /// Failure is returned so callers can keep editing with an explicit audio-unavailable UI.
    pub fn new() -> Result<Self> {
        let (error_sender, errors) = mpsc::sync_channel(16);
        let device_failed = Arc::new(AtomicBool::new(false));
        let host = rodio::cpal::default_host();
        let mut devices = Vec::new();
        if let Some(default) = host.default_output_device() {
            devices.push(default);
        }
        if let Ok(available) = host.output_devices() {
            devices.extend(available);
        }
        let mut first_error = None;
        let mut opened = None;
        for device in devices {
            let sender = error_sender.clone();
            let failed = device_failed.clone();
            let attempt = OutputStreamBuilder::from_device(device)
                .map(|builder| {
                    builder.with_error_callback(move |error| {
                        failed.store(true, Ordering::Release);
                        let _ = sender.try_send(format!("Audio output device: {error}"));
                    })
                })
                .and_then(|builder| builder.open_stream_or_fallback());
            match attempt {
                Ok(stream) => {
                    opened = Some(stream);
                    break;
                }
                Err(error) => {
                    first_error.get_or_insert_with(|| error.to_string());
                }
            }
        }
        let mut stream = opened.with_context(|| {
            format!(
                "Audio output unavailable: {}",
                first_error.unwrap_or_else(|| "no output devices".into())
            )
        })?;
        stream.log_on_drop(false);
        device_failed.store(false, Ordering::Release);
        Ok(Self {
            stream,
            sink: None,
            worker: None,
            clock: None,
            start: 0.,
            end: 0.,
            paused_position: None,
            volume: 1.,
            errors,
            error_sender,
            device_failed,
            _ui_thread: PhantomData,
        })
    }

    /// Seeks and starts a fresh decoder. PCM decoding/queue priming happen asynchronously.
    /// Until samples arrive, `position()` holds at `start`. Resume after `pause` with another
    /// `play(path, paused_position, end)` so a suspended decoder never holds a blocked pipe.
    pub fn play(&mut self, path: &Path, start: f64, end: f64) -> Result<()> {
        ensure!(
            start.is_finite() && end.is_finite() && start >= 0. && end > start && end <= 1e9,
            "Invalid audio preview range"
        );
        ensure!(
            path.is_file(),
            "Audio source does not exist: {}",
            path.display()
        );
        ensure!(
            !self.device_failed.load(Ordering::Acquire),
            "Audio output device failed; recreate the audio preview engine"
        );
        let ffmpeg = media::tool_path("ffmpeg")?;
        self.stop();
        let clock = Arc::new(Clock::default());
        let (sender, receiver) = mpsc::sync_channel(QUEUE_CHUNKS);
        let worker = DecodeWorker::spawn(
            ffmpeg,
            path.to_owned(),
            start,
            end,
            sender,
            self.error_sender.clone(),
            clock.clone(),
        )?;
        let source = PcmSource::new(receiver, clock.clone());
        let sink = Sink::connect_new(self.stream.mixer());
        sink.set_volume(self.volume);
        sink.append(source);
        self.start = start;
        self.end = end;
        self.worker = Some(worker);
        self.sink = Some(sink);
        self.clock = Some(clock);
        Ok(())
    }

    /// Cancels decoding and output, retaining a frozen position for resume.
    pub fn pause(&mut self) {
        let position = self.position();
        self.stop();
        self.paused_position = position;
    }

    /// Kills/reaps FFmpeg and joins its pipe readers. Cancellation unblocks queue backpressure
    /// independently of the audio device: stopping still works if a callback has ceased.
    pub fn stop(&mut self) {
        if let Some(clock) = &self.clock {
            clock.cancelled.store(true, Ordering::Release);
        }
        if let Some(sink) = self.sink.take() {
            sink.stop();
        }
        if let Some(mut worker) = self.worker.take() {
            worker.cancel_and_join();
        }
        self.clock = None;
        self.paused_position = None;
    }

    pub fn set_volume(&mut self, volume: f32) {
        self.volume = if volume.is_finite() {
            volume.clamp(0., 1.)
        } else {
            0.
        };
        if let Some(sink) = &self.sink {
            sink.set_volume(self.volume);
        }
    }
    /// Brief transport buffering keeps the bounded decoder queue and PCM position intact.
    pub fn set_buffering(&mut self, buffering: bool) {
        if let Some(sink) = &self.sink {
            if buffering {
                sink.pause();
            } else {
                sink.play();
            }
        }
    }

    /// Clock of real stereo frames consumed by rodio. Device buffering and resampler lookahead
    /// add platform-dependent latency; queued frames and underrun silence never advance it.
    pub fn position(&self) -> Option<f64> {
        self.clock
            .as_ref()
            .map(|clock| {
                (self.start + clock.frames.load(Ordering::Acquire) as f64 / RATE as f64)
                    .min(self.end)
            })
            .or(self.paused_position)
    }

    /// True after queued PCM reaches EOF (which can precede the video stream's end).
    pub fn is_finished(&self) -> bool {
        self.clock
            .as_ref()
            .is_some_and(|clock| clock.finished.load(Ordering::Acquire))
    }

    /// Poll on the UI thread. Backend/decoder failures retain their diagnostic text; output
    /// failures cancel the decoder so the queue cannot remain stalled behind a dead device.
    pub fn try_error(&mut self) -> Option<String> {
        let error = self.errors.try_recv().ok()?;
        if self.device_failed.load(Ordering::Acquire) {
            self.pause();
        }
        Some(error)
    }
}

impl Drop for AudioPreview {
    fn drop(&mut self) {
        self.stop();
    }
}

struct PcmSource {
    receiver: Receiver<Vec<f32>>,
    current: Vec<f32>,
    offset: usize,
    silence_remaining: u16,
    clock: Arc<Clock>,
}

impl PcmSource {
    fn new(receiver: Receiver<Vec<f32>>, clock: Arc<Clock>) -> Self {
        Self {
            receiver,
            current: Vec::new(),
            offset: 0,
            silence_remaining: 0,
            clock,
        }
    }
}

impl Iterator for PcmSource {
    type Item = f32;
    fn next(&mut self) -> Option<f32> {
        if self.clock.cancelled.load(Ordering::Acquire) {
            self.clock.finished.store(true, Ordering::Release);
            return None;
        }
        if self.silence_remaining > 0 {
            self.silence_remaining -= 1;
            return Some(0.);
        }
        if self.offset == self.current.len() {
            match self.receiver.try_recv() {
                Ok(samples) => {
                    self.current = samples;
                    self.offset = 0;
                }
                Err(TryRecvError::Empty) => {
                    // Always insert a complete stereo frame; chunk arrival between L/R pulls
                    // must not swap channels. This emergency silence is not source-media time.
                    self.silence_remaining = CHANNELS - 1;
                    return Some(0.);
                }
                Err(TryRecvError::Disconnected) => {
                    self.clock.finished.store(true, Ordering::Release);
                    return None;
                }
            }
        }
        let sample = self.current[self.offset];
        self.offset += 1;
        if self.offset.is_multiple_of(CHANNELS as usize) {
            self.clock.frames.fetch_add(1, Ordering::Release);
        }
        Some(sample)
    }
}

impl Source for PcmSource {
    fn current_span_len(&self) -> Option<usize> {
        None
    }
    fn channels(&self) -> u16 {
        CHANNELS
    }
    fn sample_rate(&self) -> u32 {
        RATE
    }
    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

struct DecodeWorker {
    child: Arc<Mutex<Option<Child>>>,
    clock: Arc<Clock>,
    thread: Option<JoinHandle<()>>,
}

impl DecodeWorker {
    fn spawn(
        ffmpeg: PathBuf,
        path: PathBuf,
        start: f64,
        end: f64,
        sender: SyncSender<Vec<f32>>,
        errors: SyncSender<String>,
        clock: Arc<Clock>,
    ) -> Result<Self> {
        let child = Arc::new(Mutex::new(None));
        let worker_child = child.clone();
        let worker_clock = clock.clone();
        let handle = thread::Builder::new()
            .name("gyro-audio-decode".into())
            .spawn(move || {
                let outcome = decode(
                    ffmpeg,
                    path,
                    start,
                    end,
                    sender,
                    &worker_child,
                    &worker_clock,
                );
                if !worker_clock.cancelled.load(Ordering::Acquire)
                    && let Err(error) = outcome
                {
                    let _ = errors.try_send(format!("Audio decode: {error:#}"));
                }
            })
            .context("Start audio decode worker")?;
        Ok(Self {
            child,
            clock,
            thread: Some(handle),
        })
    }
    fn cancel_and_join(&mut self) {
        self.clock.cancelled.store(true, Ordering::Release);
        kill_child(&self.child);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for DecodeWorker {
    fn drop(&mut self) {
        self.cancel_and_join();
    }
}

fn decode_command(ffmpeg: &Path, path: &Path, start: f64, end: f64) -> Command {
    let mut command = Command::new(ffmpeg);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    command
        .args(["-v", "error", "-nostdin", "-ss"])
        .arg(format!("{start:.9}"))
        .arg("-i")
        .arg(path)
        .arg("-t")
        .arg(format!("{:.9}", end - start))
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-af",
            "aresample=async=1:first_pts=0",
            "-c:a",
            "pcm_f32le",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

fn decode(
    ffmpeg: PathBuf,
    path: PathBuf,
    start: f64,
    end: f64,
    sender: SyncSender<Vec<f32>>,
    shared_child: &Arc<Mutex<Option<Child>>>,
    clock: &Arc<Clock>,
) -> Result<()> {
    if clock.cancelled.load(Ordering::Acquire) {
        return Ok(());
    }
    let mut child = decode_command(&ffmpeg, &path, start, end)
        .spawn()
        .context("Start FFmpeg audio decode")?;
    let mut stdout = child.stdout.take().context("Capture FFmpeg audio stdout")?;
    let stderr = child.stderr.take().context("Capture FFmpeg audio stderr")?;
    *shared_child
        .lock()
        .unwrap_or_else(|poison| poison.into_inner()) = Some(child);
    // Covers cancellation racing the OS spawn or child publication above.
    if clock.cancelled.load(Ordering::Acquire) {
        kill_child(shared_child);
    }
    let diagnostics = thread::Builder::new()
        .name("gyro-audio-stderr".into())
        .spawn(move || bounded_stderr(stderr));
    if diagnostics.is_err() {
        kill_child(shared_child);
        reap_child(shared_child, clock)?;
        bail!("Could not start audio stderr reader");
    }
    let frame_limit = ((end - start) * RATE as f64).round() as u64;
    let result = read_pcm(&mut stdout, sender, clock, frame_limit);
    drop(stdout);
    if clock.cancelled.load(Ordering::Acquire) || result.is_err() {
        kill_child(shared_child);
    }
    let status = reap_child(shared_child, clock);
    let diagnostic = diagnostics
        .unwrap()
        .join()
        .unwrap_or_else(|_| "Audio stderr reader panicked".into());
    if clock.cancelled.load(Ordering::Acquire) {
        return Ok(());
    }
    result?;
    if !status?.success() {
        bail!("FFmpeg audio stream failed: {}", diagnostic.trim());
    }
    Ok(())
}

fn read_pcm(
    reader: &mut impl Read,
    sender: SyncSender<Vec<f32>>,
    clock: &Clock,
    frame_limit: u64,
) -> Result<()> {
    let mut bytes = [0_u8; CHUNK_SAMPLES * 4];
    let mut frames = 0;
    while frames < frame_limit && !clock.cancelled.load(Ordering::Acquire) {
        let wanted =
            ((frame_limit - frames).min(CHUNK_FRAMES as u64) as usize) * CHANNELS as usize * 4;
        let mut filled = 0;
        while filled < wanted {
            match reader.read(&mut bytes[filled..wanted]) {
                Ok(0) => break,
                Ok(count) => filled += count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error).context("Read decoded audio PCM"),
            }
            if clock.cancelled.load(Ordering::Acquire) {
                return Ok(());
            }
        }
        if filled == 0 {
            break;
        }
        ensure!(
            filled % (CHANNELS as usize * 4) == 0,
            "Truncated decoded stereo PCM frame"
        );
        let samples = bytes[..filled]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|part| {
                let value = f32::from_le_bytes(*part);
                if value.is_finite() { value } else { 0. }
            })
            .collect::<Vec<_>>();
        frames += (samples.len() / CHANNELS as usize) as u64;
        if !send_cancellable(&sender, samples, &clock.cancelled) {
            return Ok(());
        }
        if filled < wanted {
            break;
        }
    }
    Ok(())
}

fn send_cancellable(
    sender: &SyncSender<Vec<f32>>,
    mut samples: Vec<f32>,
    cancelled: &AtomicBool,
) -> bool {
    loop {
        if cancelled.load(Ordering::Acquire) {
            return false;
        }
        match sender.try_send(samples) {
            Ok(()) => return true,
            Err(TrySendError::Disconnected(_)) => return false,
            Err(TrySendError::Full(returned)) => {
                samples = returned;
                thread::sleep(Duration::from_millis(2));
            }
        }
    }
}

fn kill_child(child: &Arc<Mutex<Option<Child>>>) {
    if let Some(child) = child
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .as_mut()
    {
        let _ = child.kill();
    }
}

fn reap_child(
    child: &Arc<Mutex<Option<Child>>>,
    clock: &Clock,
) -> Result<std::process::ExitStatus> {
    loop {
        if clock.cancelled.load(Ordering::Acquire) {
            kill_child(child);
        }
        let status = {
            let mut locked = child.lock().unwrap_or_else(|poison| poison.into_inner());
            let running = locked
                .as_mut()
                .context("Audio process missing before reap")?;
            running.try_wait().context("Reap FFmpeg audio process")?
        };
        if let Some(status) = status {
            child
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .take();
            return Ok(status);
        }
        thread::sleep(Duration::from_millis(5));
    }
}

fn bounded_stderr(mut reader: impl Read) -> String {
    let mut tail = Vec::new();
    let mut bytes = [0; 4096];
    loop {
        match reader.read(&mut bytes) {
            Ok(0) => break,
            Ok(count) => {
                tail.extend_from_slice(&bytes[..count]);
                if tail.len() > STDERR_LIMIT {
                    tail.drain(..tail.len() - STDERR_LIMIT);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&tail).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    fn source() -> (SyncSender<Vec<f32>>, PcmSource, Arc<Clock>) {
        let (sender, receiver) = mpsc::sync_channel(QUEUE_CHUNKS);
        let clock = Arc::new(Clock::default());
        (sender, PcmSource::new(receiver, clock.clone()), clock)
    }

    #[test]
    fn clock_counts_complete_consumed_frames_never_queued_audio() {
        let (sender, mut source, clock) = source();
        sender.send(vec![0.25, -0.25, 0.5, -0.5]).unwrap();
        assert_eq!(clock.frames.load(Ordering::Acquire), 0);
        assert_eq!(source.next(), Some(0.25));
        assert_eq!(clock.frames.load(Ordering::Acquire), 0);
        assert_eq!(source.next(), Some(-0.25));
        assert_eq!(clock.frames.load(Ordering::Acquire), 1);
        assert_eq!(source.next(), Some(0.5));
        assert_eq!(source.next(), Some(-0.5));
        assert_eq!(clock.frames.load(Ordering::Acquire), 2);
    }

    #[test]
    fn underrun_silence_freezes_clock_and_preserves_left_right_alignment() {
        let (sender, mut source, clock) = source();
        assert_eq!(source.next(), Some(0.)); // Left starvation silence.
        sender.send(vec![0.7, -0.8]).unwrap(); // Arrives between L/R pulls.
        assert_eq!(source.next(), Some(0.)); // Finish silent right before queued left.
        assert_eq!(clock.frames.load(Ordering::Acquire), 0);
        assert_eq!(source.next(), Some(0.7));
        assert_eq!(source.next(), Some(-0.8));
        assert_eq!(clock.frames.load(Ordering::Acquire), 1);
        for _ in 0..1000 {
            assert_eq!(source.next(), Some(0.));
        }
        assert_eq!(clock.frames.load(Ordering::Acquire), 1);
    }

    #[test]
    fn eof_waits_for_queued_pcm_and_cancellation_finishes_immediately() {
        let (sender, mut source, clock) = source();
        sender.send(vec![1., -1.]).unwrap();
        drop(sender);
        assert!(!clock.finished.load(Ordering::Acquire));
        assert_eq!(source.next(), Some(1.));
        assert_eq!(source.next(), Some(-1.));
        assert_eq!(source.next(), None);
        assert!(clock.finished.load(Ordering::Acquire));
        let (sender, mut source, clock) = super::tests::source();
        sender.send(vec![1.; 100]).unwrap();
        clock.cancelled.store(true, Ordering::Release);
        assert_eq!(source.next(), None);
        assert_eq!(clock.frames.load(Ordering::Acquire), 0);
    }

    #[test]
    fn queue_is_bounded_and_backpressure_cancellation_does_not_need_a_consumer() {
        let (sender, _receiver) = mpsc::sync_channel(QUEUE_CHUNKS);
        for _ in 0..QUEUE_CHUNKS {
            sender.try_send(vec![0.; CHUNK_SAMPLES]).unwrap();
        }
        assert!(matches!(
            sender.try_send(vec![0.; CHUNK_SAMPLES]),
            Err(TrySendError::Full(_))
        ));
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = cancelled.clone();
        let began = Instant::now();
        let handle =
            thread::spawn(move || send_cancellable(&sender, vec![0.; CHUNK_SAMPLES], &flag));
        cancelled.store(true, Ordering::Release);
        assert!(!handle.join().unwrap());
        assert!(began.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn dropping_queue_consumer_releases_producer_without_waiting() {
        let (sender, receiver) = mpsc::sync_channel(1);
        drop(receiver);
        assert!(!send_cancellable(
            &sender,
            vec![0.; CHUNK_SAMPLES],
            &AtomicBool::new(false)
        ));
    }

    #[test]
    fn failed_process_launch_is_reported_without_audio_hardware() {
        let (sender, mut source, clock) = source();
        let (errors, received_errors) = mpsc::sync_channel(16);
        let missing = std::env::temp_dir().join("gyro-reframe-nonexistent-audio-decoder.exe");
        let mut worker = DecodeWorker::spawn(
            missing,
            PathBuf::from("unused.wav"),
            0.,
            1.,
            sender,
            errors,
            clock.clone(),
        )
        .unwrap();
        let error = received_errors
            .recv_timeout(Duration::from_secs(2))
            .unwrap();
        assert!(error.contains("Start FFmpeg audio decode"));
        if let Some(thread) = worker.thread.take() {
            thread.join().unwrap();
        }
        assert_eq!(source.next(), None);
        assert!(clock.finished.load(Ordering::Acquire));
        assert_eq!(clock.frames.load(Ordering::Acquire), 0);
        assert!(worker.child.lock().unwrap().is_none());
    }

    #[test]
    fn pcm_reader_handles_fragmented_reads_caps_duration_and_sanitizes_nonfinite() {
        struct OneByte(Cursor<Vec<u8>>);
        impl Read for OneByte {
            fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
                self.0.read(&mut bytes[..1])
            }
        }
        let (sender, mut source, clock) = source();
        let bytes = [0.3_f32, f32::NAN, 0.7, -0.7]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        read_pcm(&mut OneByte(Cursor::new(bytes)), sender, &clock, 1).unwrap();
        assert_eq!(source.next(), Some(0.3));
        assert_eq!(source.next(), Some(0.));
        assert_eq!(source.next(), None);
        assert_eq!(clock.frames.load(Ordering::Acquire), 1);
        let (sender, _receiver) = mpsc::sync_channel(1);
        assert!(read_pcm(&mut Cursor::new(vec![0; 7]), sender, &Clock::default(), 1).is_err());
    }

    #[test]
    fn stderr_tail_is_bounded_while_pipe_is_fully_drained() {
        let mut input = Cursor::new(vec![b'x'; STDERR_LIMIT * 4]);
        let output = bounded_stderr(&mut input);
        assert_eq!(output.len(), STDERR_LIMIT);
        assert_eq!(input.position(), (STDERR_LIMIT * 4) as u64);
    }

    #[test]
    fn ffmpeg_command_preserves_paths_as_arguments() {
        let command = decode_command(
            Path::new("C:/tools with space/ffmpeg.exe"),
            Path::new("C:/my videos/a;name & clip.insv"),
            1.25,
            3.5,
        );
        let args: Vec<_> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert!(
            args.windows(2)
                .any(|pair| pair[0] == "-i" && pair[1] == "C:/my videos/a;name & clip.insv")
        );
        assert!(
            args.windows(2)
                .any(|pair| pair[0] == "-ss" && pair[1] == "1.250000000")
        );
        assert!(
            args.windows(2)
                .any(|pair| pair[0] == "-t" && pair[1] == "2.250000000")
        );
        assert!(!args.iter().any(|arg| arg == "cmd" || arg == "powershell"));
    }

    fn wave_fixture(seconds: u32) -> PathBuf {
        use std::io::Write;
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gyro audio test {} {unique}.wav",
            std::process::id()
        ));
        let samples = 16_000 * seconds;
        let bytes = samples * 2;
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(b"RIFF").unwrap();
        file.write_all(&(36 + bytes).to_le_bytes()).unwrap();
        file.write_all(b"WAVEfmt ").unwrap();
        file.write_all(&16_u32.to_le_bytes()).unwrap();
        file.write_all(&1_u16.to_le_bytes()).unwrap();
        file.write_all(&1_u16.to_le_bytes()).unwrap();
        file.write_all(&16_000_u32.to_le_bytes()).unwrap();
        file.write_all(&32_000_u32.to_le_bytes()).unwrap();
        file.write_all(&2_u16.to_le_bytes()).unwrap();
        file.write_all(&16_u16.to_le_bytes()).unwrap();
        file.write_all(b"data").unwrap();
        file.write_all(&bytes.to_le_bytes()).unwrap();
        for index in 0..samples {
            let value =
                ((index as f32 * 440. * std::f32::consts::TAU / 16_000.).sin() * 4000.) as i16;
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        path
    }

    #[test]
    #[ignore = "requires FFmpeg; decodes PCM without opening audio hardware"]
    fn ffmpeg_seek_and_decode_runs_without_audio_device() {
        let path = wave_fixture(3);
        let (sender, mut source, clock) = source();
        let (errors, received_errors) = mpsc::sync_channel(16);
        let mut worker = DecodeWorker::spawn(
            media::tool_path("ffmpeg").unwrap(),
            path.clone(),
            0.25,
            1.25,
            sender,
            errors,
            clock.clone(),
        )
        .unwrap();
        let began = Instant::now();
        let mut nonzero = false;
        while !clock.finished.load(Ordering::Acquire) {
            let before = clock.frames.load(Ordering::Acquire);
            for _ in 0..CHUNK_SAMPLES {
                match source.next() {
                    Some(value) => nonzero |= value != 0.,
                    None => break,
                }
            }
            if before == clock.frames.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(2));
            }
            assert!(began.elapsed() < Duration::from_secs(10));
        }
        if let Some(thread) = worker.thread.take() {
            thread.join().unwrap();
        }
        assert!(received_errors.try_recv().is_err());
        assert_eq!(clock.frames.load(Ordering::Acquire), RATE as u64);
        assert!(nonzero);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "requires FFmpeg; cancellation test does not open audio hardware"]
    fn ffmpeg_can_be_cancelled_while_queue_is_full_or_spawn_is_racing() {
        let path = wave_fixture(10);
        for wait in [Duration::ZERO, Duration::from_millis(150)] {
            let (sender, _receiver, clock) = source();
            let (errors, _received_errors) = mpsc::sync_channel(16);
            let mut worker = DecodeWorker::spawn(
                media::tool_path("ffmpeg").unwrap(),
                path.clone(),
                0.,
                10.,
                sender,
                errors,
                clock,
            )
            .unwrap();
            thread::sleep(wait);
            let began = Instant::now();
            worker.cancel_and_join();
            assert!(began.elapsed() < Duration::from_secs(2));
            assert!(worker.child.lock().unwrap().is_none());
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "opt-in hardware playback; set GYROREFRAME_TEST_AUDIO_FILE"]
    fn hardware_preview_opens_plays_pauses_and_stops() {
        let path =
            std::env::var("GYROREFRAME_TEST_AUDIO_FILE").expect("Set a media file with audio");
        let mut audio = AudioPreview::new().unwrap();
        audio.set_volume(0.0); // Exercise the real callback without interrupting the desktop.
        audio.play(Path::new(&path), 0., 1.).unwrap();
        // Device startup and the first FFmpeg decode can be delayed under build load.
        let deadline = Instant::now() + Duration::from_secs(5);
        while audio.position().unwrap() <= 0.1 && Instant::now() < deadline {
            if let Some(error) = audio.try_error() {
                panic!("audio preview failed during startup: {error:?}");
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(audio.try_error().is_none());
        assert!(audio.position().unwrap() > 0.1);
        audio.pause();
        let frozen = audio.position();
        thread::sleep(Duration::from_millis(50));
        assert_eq!(audio.position(), frozen);
        audio.stop();
        assert_eq!(audio.position(), None);
    }
}
