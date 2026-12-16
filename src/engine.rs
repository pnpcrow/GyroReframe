//! Shared renderer selection for preview, frame export, and video export.
use crate::{
    model::Project,
    render::{self, RgbFrame},
};
use glam::DQuat;

pub struct Renderer {
    #[cfg(feature = "gpu")]
    gpu: Option<crate::gpu::GpuRenderer>,
    label: String,
    fallback_reason: Option<String>,
}
impl Default for Renderer {
    fn default() -> Self {
        Self::new()
    }
}
impl Renderer {
    pub fn new() -> Self {
        #[allow(unused_mut)] // Mutated only when the optional GPU backend is compiled.
        let mut renderer = Self {
            #[cfg(feature = "gpu")]
            gpu: None,
            label: "CPU".into(),
            fallback_reason: None,
        };
        #[cfg(feature = "gpu")]
        if std::env::var("GYROREFRAME_CPU").is_ok_and(|v| v == "1" || v == "true") {
            renderer.label = "CPU (selected)".into();
        } else {
            match crate::gpu::GpuRenderer::new() {
                Ok(gpu) => {
                    renderer.label = "GPU".into();
                    renderer.gpu = Some(gpu);
                }
                Err(error) => {
                    renderer.fallback_reason = Some(format!("{error:#}"));
                }
            }
        }
        renderer
    }
    pub fn label(&self) -> &str {
        &self.label
    }
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }
    pub fn render(
        &mut self,
        source: &RgbFrame,
        project: &Project,
        time: f64,
        width: u32,
        height: u32,
        orientation: DQuat,
    ) -> RgbFrame {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu.as_mut() {
            match gpu.render(source, project, time, width, height, orientation) {
                Ok(frame) => return frame,
                Err(error) => {
                    self.fallback_reason = Some(format!("{error:#}"));
                    self.label = "CPU (GPU fallback)".into();
                    self.gpu = None;
                }
            }
        }
        render::render(source, project, time, width, height, orientation)
    }
}
