//! Local YOLOX-s detection and YouTuReID person appearance inference.
//! Models are loaded on demand; ordinary app startup never loads a runtime DLL
//! or downloads a model. See third_party/object-models for pinned provenance.
use crate::render::RgbFrame;
use anyhow::{Context, Result, bail, ensure};
use ort::{
    ep::ExecutionProvider,
    session::{Session, builder::GraphOptimizationLevel},
    value::{Tensor, TensorElementType, ValueType},
};
use serde::{Deserialize, Serialize};
use std::{
    env,
    path::{Path, PathBuf},
    sync::Mutex,
};

pub const DETECTOR_SIZE: usize = 640;
/// Secondary observations for an existing track only. Never used for selection.
pub const RECOVERY_CONFIDENCE_FLOOR: f32 = 0.12;
pub const PERSON_EMBEDDING_DIM: usize = 768;
const YOLOX_ROWS: usize = 8400;
const YOLOX_COLUMNS: usize = 85;
const MODEL: &str = "object_detection_yolox_2022nov.onnx";
const REID_MODEL: &str = "person_reid_youtu_2021nov.onnx";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    /// Normalized [left,top,right,bottom] in the ORIGINAL infer() input picture.
    pub bbox: [f32; 4],
    pub class_id: u32,
    pub confidence: f32,
}
impl Detection {
    pub fn class_name(&self) -> &'static str {
        COCO_CLASSES
            .get(self.class_id as usize)
            .copied()
            .unwrap_or("object")
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DetectorOptions {
    pub confidence_threshold: f32,
    pub nms_threshold: f32,
    pub maximum_detections: usize,
}
impl Default for DetectorOptions {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.30,
            nms_threshold: 0.45,
            maximum_detections: 100,
        }
    }
}
impl DetectorOptions {
    fn validate(self) -> Result<()> {
        ensure!(
            self.confidence_threshold.is_finite()
                && (0.01..=1.).contains(&self.confidence_threshold),
            "Invalid detector confidence threshold"
        );
        ensure!(
            self.nms_threshold.is_finite() && (0.01..=1.).contains(&self.nms_threshold),
            "Invalid detector NMS threshold"
        );
        ensure!(
            (1..=1000).contains(&self.maximum_detections),
            "Invalid maximum detection count"
        );
        Ok(())
    }
}

struct RuntimeLoaded {
    path: PathBuf,
    _directml: Option<libloading::Library>,
}
static RUNTIME: Mutex<Option<RuntimeLoaded>> = Mutex::new(None);

fn roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(executable) = env::current_exe()
        && let Some(parent) = executable.parent()
    {
        roots.push(parent.to_owned());
    }
    if let Ok(cwd) = env::current_dir()
        && !roots.contains(&cwd)
    {
        roots.push(cwd);
    }
    roots
}
fn artifact(variable: &str, relative: &[&str]) -> Result<PathBuf> {
    if let Some(path) = env::var_os(variable) {
        return std::fs::canonicalize(&path).with_context(|| {
            format!(
                "{variable} does not name an available local file: {}",
                PathBuf::from(path).display()
            )
        });
    }
    for root in roots() {
        for relative in relative {
            let path = root.join(relative);
            if path.is_file() {
                return Ok(std::fs::canonicalize(path)?);
            }
        }
    }
    bail!(
        "Tracking model/runtime is not installed ({variable}). Run scripts/setup-tracking-models.ps1 or set {variable} to a local file"
    )
}
fn model_path(variable: &str, name: &str) -> Result<PathBuf> {
    artifact(variable, &[&format!("tools/tracking/models/{name}")])
}
fn runtime_path() -> Result<PathBuf> {
    #[cfg(windows)]
    let candidates = [
        "tools/tracking/onnxruntime-dml/onnxruntime.dll",
        "tools/tracking/onnxruntime/onnxruntime.dll",
    ];
    #[cfg(target_os = "linux")]
    let candidates = ["tools/tracking/onnxruntime/libonnxruntime.so"];
    #[cfg(target_os = "macos")]
    let candidates = ["tools/tracking/onnxruntime/libonnxruntime.dylib"];
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    let candidates = ["tools/tracking/onnxruntime/libonnxruntime.so"];
    artifact("GYROREFRAME_ONNXRUNTIME_DLL", &candidates)
}
fn initialize_runtime(path: &Path) -> Result<()> {
    let path = std::fs::canonicalize(path).context("Resolve ONNX Runtime library")?;
    let mut runtime = RUNTIME
        .lock()
        .map_err(|_| anyhow::anyhow!("Inference runtime lock poisoned"))?;
    if let Some(loaded) = runtime.as_ref() {
        ensure!(
            loaded.path == path,
            "A different ONNX Runtime is already loaded; restart before changing its library path"
        );
        return Ok(());
    }
    let directml = path.parent().unwrap().join("DirectML.dll");
    let dependency = if cfg!(windows) && directml.is_file() {
        // A local package dependency must stay loaded for all sessions. Loading
        // the verified DLL by absolute path avoids relying on the working PATH.
        Some(
            unsafe { libloading::Library::new(&directml) }
                .context("Load local DirectML dependency")?,
        )
    } else {
        None
    };
    ort::init_from(&path)
        .context("Load ONNX Runtime 1.24+ library")?
        .with_name("GyroReframe")
        .with_telemetry(false)
        .commit();
    *runtime = Some(RuntimeLoaded {
        path,
        _directml: dependency,
    });
    Ok(())
}
fn build_session(model: &Path) -> Result<(Session, String, Option<String>)> {
    initialize_runtime(&runtime_path()?)?;
    let provider = env::var("GYROREFRAME_INFERENCE_EP")
        .or_else(|_| env::var("GYROREFRAME_DETECTOR_EP"))
        .unwrap_or_else(|_| "auto".into())
        .to_ascii_lowercase();
    ensure!(
        ["auto", "cpu", "directml", "dml"].contains(&provider.as_str()),
        "GYROREFRAME_INFERENCE_EP must be auto, cpu, or directml"
    );
    let threads = env::var("GYROREFRAME_INFERENCE_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| (1..=32).contains(v))
        .unwrap_or(4);
    let create = |directml: bool| -> Result<Session> {
        let mut builder = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .with_parallel_execution(false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        if directml {
            builder = builder
                .with_memory_pattern(false)
                .map_err(|e| anyhow::anyhow!(e.to_string()))?
                .with_execution_providers([ort::ep::DirectML::default()
                    .with_device_id(0)
                    .build()
                    .error_on_failure()])
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        }
        Ok(builder.commit_from_file(model)?)
    };
    if provider != "cpu" && cfg!(windows) {
        // Query the published provider list before requesting its extension API.
        // Some CPU-only ORT builds cannot safely service a DirectML API request.
        if !ort::ep::DirectML::default().is_available().unwrap_or(false) {
            ensure!(
                provider == "auto",
                "DirectML was requested but this ONNX Runtime only provides CPU inference"
            );
            return Ok((
                create(false)?,
                "CPU".into(),
                Some("This ONNX Runtime has no DirectML provider".into()),
            ));
        }
        match create(true) {
            Ok(session) => return Ok((session, "DirectML".into(), None)),
            Err(error) if provider != "auto" => {
                return Err(error.context("DirectML inference was explicitly requested"));
            }
            Err(error) => {
                return Ok((
                    create(false)?,
                    "CPU".into(),
                    Some(format!("DirectML unavailable: {error:#}")),
                ));
            }
        }
    }
    Ok((create(false)?, "CPU".into(), None))
}
fn validate_input(session: &Session, width: usize, height: usize) -> Result<()> {
    ensure!(
        session.inputs().len() == 1,
        "Expected one image tensor input"
    );
    let ValueType::Tensor { ty, shape, .. } = session.inputs()[0].dtype() else {
        bail!("Expected an image tensor input");
    };
    ensure!(
        *ty == TensorElementType::Float32
            && shape.len() == 4
            && [1, -1].contains(&shape[0])
            && shape[1..] == [3, height as i64, width as i64],
        "Unsupported model input {:?}; expected float32[1,3,{height},{width}]",
        session.inputs()[0].dtype()
    );
    ensure!(session.outputs().len() == 1, "Expected one model output");
    Ok(())
}

pub struct Detector {
    session: Session,
    options: DetectorOptions,
    backend: String,
    fallback_reason: Option<String>,
    model: PathBuf,
}
impl Detector {
    pub fn discover() -> Result<Self> {
        Self::new(
            model_path("GYROREFRAME_DETECTOR_MODEL", MODEL)?,
            DetectorOptions::default(),
        )
    }
    pub fn new(model: impl AsRef<Path>, options: DetectorOptions) -> Result<Self> {
        options.validate()?;
        let model = std::fs::canonicalize(model.as_ref()).context("Read local YOLOX model")?;
        let (session, backend, fallback_reason) = build_session(&model)?;
        validate_input(&session, DETECTOR_SIZE, DETECTOR_SIZE)?;
        Ok(Self {
            session,
            options,
            backend,
            fallback_reason,
            model,
        })
    }
    pub fn backend(&self) -> &str {
        &self.backend
    }
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }
    pub fn model_path(&self) -> &Path {
        &self.model
    }
    pub fn infer(&mut self, frame: &RgbFrame) -> Result<Vec<Detection>> {
        self.infer_with_options(frame, self.options)
    }

    /// Decode weaker boxes from the same forward pass only while searching.
    /// The tracker requires additional evidence before it can accept these.
    pub fn infer_recovery(&mut self, frame: &RgbFrame) -> Result<Vec<Detection>> {
        self.infer_with_options(
            frame,
            DetectorOptions {
                confidence_threshold: self
                    .options
                    .confidence_threshold
                    .min(RECOVERY_CONFIDENCE_FLOOR),
                ..self.options
            },
        )
    }

    fn infer_with_options(
        &mut self,
        frame: &RgbFrame,
        options: DetectorOptions,
    ) -> Result<Vec<Detection>> {
        let (input, ratio) = detector_input(frame)?;
        let tensor = Tensor::from_array(([1usize, 3, DETECTOR_SIZE, DETECTOR_SIZE], input))?;
        let output = self.session.run(ort::inputs![tensor])?;
        let (shape, values) = output[0].try_extract_tensor::<f32>()?;
        ensure!(
            shape.as_ref() == [1, YOLOX_ROWS as i64, YOLOX_COLUMNS as i64],
            "Unsupported YOLOX output {shape:?}; expected raw [1,8400,85]"
        );
        decode_yolox(values, frame.width, frame.height, ratio, options)
    }
}

pub struct ReIdentifier {
    session: Session,
    backend: String,
    fallback_reason: Option<String>,
    model: PathBuf,
}
impl ReIdentifier {
    pub fn discover() -> Result<Self> {
        Self::new(model_path("GYROREFRAME_REID_MODEL", REID_MODEL)?)
    }
    pub fn new(model: impl AsRef<Path>) -> Result<Self> {
        let model =
            std::fs::canonicalize(model.as_ref()).context("Read local person ReID model")?;
        let (session, backend, fallback_reason) = build_session(&model)?;
        validate_input(&session, 128, 256)?;
        Ok(Self {
            session,
            backend,
            fallback_reason,
            model,
        })
    }
    pub fn backend(&self) -> &str {
        &self.backend
    }
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }
    pub fn model_path(&self) -> &Path {
        &self.model
    }
    /// Return a 768-dimensional unit appearance vector for this image rectangle.
    /// It is evidence for association, not a biometric identity probability.
    pub fn embed(&mut self, frame: &RgbFrame, bbox: [f32; 4]) -> Result<Vec<f32>> {
        let input = reid_input(frame, bbox)?;
        let tensor = Tensor::from_array(([1usize, 3, 256, 128], input))?;
        let output = self.session.run(ort::inputs![tensor])?;
        let (_, values) = output[0].try_extract_tensor::<f32>()?;
        ensure!(
            values.len() == PERSON_EMBEDDING_DIM && values.iter().all(|v| v.is_finite()),
            "Invalid person appearance output (expected 768 finite values)"
        );
        let norm = values
            .iter()
            .map(|v| (*v as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        ensure!(norm > 1e-12, "Person appearance vector has no energy");
        Ok(values.iter().map(|v| (*v as f64 / norm) as f32).collect())
    }
}

fn valid_frame(frame: &RgbFrame) -> Result<()> {
    ensure!(
        frame.width <= 16384 && frame.height <= 16384 && frame.valid(),
        "Invalid inference RGB frame"
    );
    Ok(())
}
fn rgb_at(frame: &RgbFrame, x: f64, y: f64) -> [f32; 3] {
    let x = x.clamp(0., frame.width as f64 - 1.);
    let y = y.clamp(0., frame.height as f64 - 1.);
    let (x0, y0) = (x.floor() as u32, y.floor() as u32);
    let (x1, y1) = (
        (x0 + 1).min(frame.width - 1),
        (y0 + 1).min(frame.height - 1),
    );
    let (tx, ty) = ((x - x.floor()) as f32, (y - y.floor()) as f32);
    let mut result = [0.; 3];
    for (px, wx) in [(x0, 1. - tx), (x1, tx)] {
        for (py, wy) in [(y0, 1. - ty), (y1, ty)] {
            let at = ((py * frame.width + px) * 3) as usize;
            for (c, value) in result.iter_mut().enumerate() {
                *value += frame.data[at + c] as f32 * wx * wy;
            }
        }
    }
    result
}
fn detector_input(frame: &RgbFrame) -> Result<(Vec<f32>, f32)> {
    valid_frame(frame)?;
    let ratio = DETECTOR_SIZE as f64 / frame.width.max(frame.height) as f64;
    let width = (frame.width as f64 * ratio).floor().max(1.) as usize;
    let height = (frame.height as f64 * ratio).floor().max(1.) as usize;
    let plane = DETECTOR_SIZE * DETECTOR_SIZE;
    let mut input = vec![114.; plane * 3];
    for y in 0..height {
        for x in 0..width {
            let rgb = rgb_at(
                frame,
                (x as f64 + 0.5) * frame.width as f64 / width as f64 - 0.5,
                (y as f64 + 0.5) * frame.height as f64 / height as f64 - 0.5,
            );
            for c in 0..3 {
                input[c * plane + y * DETECTOR_SIZE + x] = rgb[c].round();
            }
        }
    }
    Ok((input, ratio as f32))
}
fn reid_input(frame: &RgbFrame, bbox: [f32; 4]) -> Result<Vec<f32>> {
    valid_frame(frame)?;
    ensure!(
        bbox.iter().all(|v| v.is_finite())
            && bbox[0] >= 0.
            && bbox[1] >= 0.
            && bbox[2] <= 1.
            && bbox[3] <= 1.
            && bbox[2] > bbox[0]
            && bbox[3] > bbox[1],
        "Invalid person image rectangle"
    );
    let left = (bbox[0] * frame.width as f32).floor();
    let top = (bbox[1] * frame.height as f32).floor();
    let right = (bbox[2] * frame.width as f32).ceil();
    let bottom = (bbox[3] * frame.height as f32).ceil();
    ensure!(
        right - left >= 2. && bottom - top >= 2.,
        "Person image rectangle is too small"
    );
    let mut input = vec![0.; 3 * 128 * 256];
    for y in 0..256 {
        for x in 0..128 {
            let rgb = rgb_at(
                frame,
                (left as f64 + (x as f64 + 0.5) * (right - left) as f64 / 128. - 0.5)
                    .clamp(left as f64, right as f64 - 1.),
                (top as f64 + (y as f64 + 0.5) * (bottom - top) as f64 / 256. - 0.5)
                    .clamp(top as f64, bottom as f64 - 1.),
            );
            for c in 0..3 {
                input[c * 128 * 256 + y * 128 + x] =
                    (rgb[c].round() / 255. - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
            }
        }
    }
    Ok(input)
}
fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let intersection =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.);
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection;
    if union > 0. { intersection / union } else { 0. }
}
fn decode_yolox(
    values: &[f32],
    width: u32,
    height: u32,
    ratio: f32,
    options: DetectorOptions,
) -> Result<Vec<Detection>> {
    ensure!(
        values.len() == YOLOX_ROWS * YOLOX_COLUMNS,
        "Truncated YOLOX output"
    );
    let mut proposals = Vec::new();
    let mut row = 0;
    for stride in [8usize, 16, 32] {
        let grid = DETECTOR_SIZE / stride;
        for gy in 0..grid {
            for gx in 0..grid {
                let prediction = &values[row * YOLOX_COLUMNS..(row + 1) * YOLOX_COLUMNS];
                row += 1;
                if !prediction.iter().all(|v| v.is_finite())
                    || prediction[4] < options.confidence_threshold
                    || prediction[4] > 1.
                {
                    continue;
                }
                let cx = (prediction[0] + gx as f32) * stride as f32 / ratio;
                let cy = (prediction[1] + gy as f32) * stride as f32 / ratio;
                let w = prediction[2].exp() * stride as f32 / ratio;
                let h = prediction[3].exp() * stride as f32 / ratio;
                if ![cx, cy, w, h].iter().all(|v| v.is_finite()) || w <= 0. || h <= 0. {
                    continue;
                }
                let bbox = [
                    ((cx - w * 0.5) / width as f32).clamp(0., 1.),
                    ((cy - h * 0.5) / height as f32).clamp(0., 1.),
                    ((cx + w * 0.5) / width as f32).clamp(0., 1.),
                    ((cy + h * 0.5) / height as f32).clamp(0., 1.),
                ];
                if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
                    continue;
                }
                for (class, score) in prediction[5..].iter().enumerate() {
                    let confidence = prediction[4] * score;
                    if confidence >= options.confidence_threshold && *score <= 1. {
                        proposals.push(Detection {
                            bbox,
                            class_id: class as u32,
                            confidence,
                        });
                    }
                }
            }
        }
    }
    proposals.sort_unstable_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then(a.class_id.cmp(&b.class_id))
    });
    // Bound adversarial/corrupt outputs before quadratic class-aware NMS.
    proposals.truncate(3000);
    let mut kept: Vec<Detection> = Vec::new();
    for proposal in proposals {
        if !kept.iter().any(|d| {
            d.class_id == proposal.class_id && iou(d.bbox, proposal.bbox) > options.nms_threshold
        }) {
            kept.push(proposal);
            if kept.len() >= options.maximum_detections {
                break;
            }
        }
    }
    Ok(kept)
}

pub const COCO_CLASSES: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_or_oversized_image_is_rejected_before_tensor_allocation() {
        let frame = RgbFrame {
            width: u32::MAX,
            height: u32::MAX,
            data: Vec::new(),
        };
        assert!(detector_input(&frame).is_err());
        assert!(reid_input(&frame, [0., 0., 1., 1.]).is_err());
        assert!(
            DetectorOptions {
                confidence_threshold: f32::NAN,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }
    #[test]
    fn rgb_raw_letterbox_and_person_normalization_have_distinct_contracts() {
        let frame = RgbFrame {
            width: 4,
            height: 2,
            data: [255, 0, 0].repeat(8),
        };
        let (input, ratio) = detector_input(&frame).unwrap();
        assert_eq!(ratio, 160.);
        let plane = 640 * 640;
        assert_eq!([input[0], input[plane], input[2 * plane]], [255., 0., 0.]);
        assert_eq!(
            [
                input[320 * 640],
                input[plane + 320 * 640],
                input[2 * plane + 320 * 640]
            ],
            [114.; 3]
        );
        let reid = reid_input(&frame, [0., 0., 1., 1.]).unwrap();
        assert!((reid[0] - (1. - 0.485) / 0.229).abs() < 1e-5);
        assert!((reid[128 * 256] - (-0.456) / 0.224).abs() < 1e-5);
        assert!(reid_input(&frame, [0.2, 0.2, 0.1, 0.9]).is_err());
    }
    #[test]
    fn reid_resize_does_not_mix_pixels_outside_the_selected_person_crop() {
        let mut frame = RgbFrame {
            width: 4,
            height: 4,
            data: [0, 0, 255].repeat(16),
        };
        for y in 1..3 {
            for x in 1..3 {
                let at = (y * 4 + x) * 3;
                frame.data[at..at + 3].copy_from_slice(&[255, 0, 0]);
            }
        }
        let input = reid_input(&frame, [0.25, 0.25, 0.75, 0.75]).unwrap();
        for pixel in [0, 127, 128 * 255, 128 * 256 - 1] {
            assert!((input[pixel] - (1. - 0.485) / 0.229).abs() < 1e-5);
            assert!((input[2 * 128 * 256 + pixel] - (-0.406) / 0.225).abs() < 1e-5);
        }
    }
    #[test]
    fn weak_returning_box_is_available_only_in_the_secondary_decode() {
        let mut output = vec![0.; YOLOX_ROWS * YOLOX_COLUMNS];
        let at = (35 * 80 + 40) * YOLOX_COLUMNS;
        output[at..at + 6].copy_from_slice(&[0., 0., 2., 2., 0.45, 0.49]);
        assert!(
            decode_yolox(&output, 640, 640, 1., DetectorOptions::default())
                .unwrap()
                .is_empty()
        );
        let recovery = DetectorOptions {
            confidence_threshold: RECOVERY_CONFIDENCE_FLOOR,
            ..Default::default()
        };
        let found = decode_yolox(&output, 640, 640, 1., recovery).unwrap();
        assert_eq!(found.len(), 1);
        assert!((found[0].confidence - 0.2205).abs() < 1e-6);
    }
    #[test]
    fn raw_stride_decode_undoes_letterbox_and_nms_remains_class_aware() {
        let mut output = vec![0.; YOLOX_ROWS * YOLOX_COLUMNS];
        let at = (10 * 80 + 20) * YOLOX_COLUMNS;
        output[at..at + 5].copy_from_slice(&[0., 0., (10f32).ln(), (5f32).ln(), 0.9]);
        output[at + 5] = 0.9;
        output[at + 6] = 0.8;
        let other = (10 * 80 + 21) * YOLOX_COLUMNS;
        output[other..other + 5].copy_from_slice(&[-1., 0., (10f32).ln(), (5f32).ln(), 0.8]);
        output[other + 5] = 0.9;
        let found = decode_yolox(&output, 320, 180, 2., DetectorOptions::default()).unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].class_id, 0);
        assert_eq!(found[1].class_id, 1);
        for (a, b) in found[0]
            .bbox
            .iter()
            .zip([60. / 320., 30. / 180., 100. / 320., 50. / 180.])
        {
            assert!((a - b).abs() < 1e-6);
        }
        assert!(
            (found[0].confidence - 0.81).abs() < 1e-6,
            "Outputs already have sigmoid; do not sigmoid twice"
        );
        assert!(decode_yolox(&output[..10], 320, 180, 2., DetectorOptions::default()).is_err());
    }
    #[test]
    #[ignore = "Requires installed CPU runtime/models and GYROREFRAME_DETECTOR_TEST_IMAGE; verifies fallback in an isolated native process"]
    fn installed_cpu_only_runtime_falls_back_without_calling_missing_provider_api() -> Result<()> {
        let runtime = roots()
            .into_iter()
            .map(|root| root.join("tools/tracking/onnxruntime/onnxruntime.dll"))
            .find(|path| path.is_file())
            .context("Install the CPU runtime with setup-tracking-models.ps1")?;
        let output = std::process::Command::new(env::current_exe()?)
            .args([
                "detection::tests::installed_models_detect_people_and_embed_a_real_picture",
                "--exact",
                "--ignored",
                "--nocapture",
            ])
            .env("GYROREFRAME_INFERENCE_EP", "auto")
            .env("GYROREFRAME_ONNXRUNTIME_DLL", runtime)
            .env("GYROREFRAME_EXPECT_INFERENCE_EP", "CPU")
            .output()?;
        ensure!(
            output.status.success(),
            "Native CPU fallback failed: {} {} {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }
    #[test]
    #[ignore = "Requires setup-tracking-models.ps1 and GYROREFRAME_DETECTOR_TEST_IMAGE containing a person; runs native real-model inference"]
    fn installed_models_detect_people_and_embed_a_real_picture() -> Result<()> {
        let path = env::var_os("GYROREFRAME_DETECTOR_TEST_IMAGE")
            .context("Set GYROREFRAME_DETECTOR_TEST_IMAGE")?;
        let image = image::open(path)?.to_rgb8();
        let frame = RgbFrame {
            width: image.width(),
            height: image.height(),
            data: image.into_raw(),
        };
        let mut detector = Detector::discover()?;
        if let Ok(expected) = env::var("GYROREFRAME_EXPECT_INFERENCE_EP") {
            ensure!(
                detector.backend().eq_ignore_ascii_case(&expected),
                "Expected {expected}, got {}",
                detector.backend()
            );
        }
        let mut timings = Vec::new();
        let mut detections = Vec::new();
        for _ in 0..4 {
            let now = std::time::Instant::now();
            detections = detector.infer(&frame)?;
            timings.push(now.elapsed().as_secs_f64() * 1000.);
        }
        let person = detections
            .iter()
            .find(|d| d.class_id == 0)
            .context("No person was detected in the supplied positive picture")?;
        let mut reid = ReIdentifier::discover()?;
        let mut reid_times = Vec::new();
        let mut embedding = Vec::new();
        for _ in 0..4 {
            let now = std::time::Instant::now();
            embedding = reid.embed(&frame, person.bbox)?;
            reid_times.push(now.elapsed().as_secs_f64() * 1000.);
        }
        let energy = embedding.iter().map(|v| v * v).sum::<f32>();
        ensure!((energy - 1.).abs() < 1e-4);
        eprintln!(
            "Native YOLOX {} {}x{} detections={detections:?}; times_ms={timings:?}; ReID {} dims{} times_ms={reid_times:?}",
            detector.backend(),
            frame.width,
            frame.height,
            reid.backend(),
            embedding.len()
        );
        Ok(())
    }
}
