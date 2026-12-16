//! Optional output-video processing, after reframe rendering and before encoding.
//! This module never participates in preview or subject tracking.
//!
//! FFmpeg contracts: https://ffmpeg.org/ffmpeg-filters.html#hqdn3d
//! https://ffmpeg.org/ffmpeg-filters.html#unsharp and
//! https://ffmpeg.org/ffmpeg-scaler.html . Presets are application choices,
//! not learned reconstruction or claims that lost detail can be recovered.
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Denoise {
    #[default]
    Off,
    Light,
    Medium,
    Strong,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Upscale {
    #[default]
    Off,
    /// Exact 3/2 scaling. Base dimensions must both be divisible by 4.
    X15,
    X2,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnhancementSettings {
    pub denoise: Denoise,
    pub upscale: Upscale,
    /// Conservative luma-only sharpening after optional denoise/upscaling.
    pub sharpen: bool,
}

impl EnhancementSettings {
    pub fn is_disabled(&self) -> bool {
        self.denoise == Denoise::Off && self.upscale == Upscale::Off && !self.sharpen
    }

    /// Preserve the pixel aspect ratio exactly; do not independently round axes
    /// or silently clamp a requested enlargement to the encoder limit.
    pub fn output_dimensions(&self, width: u32, height: u32) -> Result<(u32, u32)> {
        let even_dimension = |value: u32| (2..=8192).contains(&value) && value.is_multiple_of(2);
        if !even_dimension(width) || !even_dimension(height) {
            bail!("Render dimensions must be even, between 2 and 8192");
        }
        let (numerator, denominator) = match self.upscale {
            Upscale::Off => (1, 1),
            Upscale::X15 => (3, 2),
            Upscale::X2 => (2, 1),
        };
        let scaled = |value: u32| value * numerator / denominator;
        let output = (scaled(width), scaled(height));
        if !even_dimension(output.0) || !even_dimension(output.1) {
            if self.upscale == Upscale::X15
                && (!width.is_multiple_of(4) || !height.is_multiple_of(4))
            {
                bail!(
                    "1.5x upscaling requires render width and height divisible by 4 to preserve aspect ratio and even output dimensions"
                );
            }
            bail!("Enhanced output dimensions must be even, between 2 and 8192");
        }
        Ok(output)
    }

    /// A single safe FFmpeg video-filter argument. Off returns no argument at
    /// all, retaining the old RGB-to-encoder path byte for byte.
    pub fn video_filter(&self, width: u32, height: u32) -> Result<Option<String>> {
        let output = self.output_dimensions(width, height)?;
        if self.is_disabled() {
            return Ok(None);
        }
        // Avoid a premature 4:2:0 chroma loss before denoise or scaling. The final
        // encoder selects its existing codec-specific pixel format afterwards.
        let mut filters = vec!["format=yuv444p".to_owned()];
        let strength = match self.denoise {
            Denoise::Off => None,
            Denoise::Light => Some("1.5:1:2.25:1.5"),
            Denoise::Medium => Some("3:2:4.5:3"),
            // These four strengths match FFmpeg's documented hqdn3d defaults.
            Denoise::Strong => Some("4:3:6:4.5"),
        };
        if let Some(strength) = strength {
            filters.push(format!("hqdn3d={strength}"));
        }
        if self.upscale != Upscale::Off {
            filters.push(format!("scale={}:{}:flags=lanczos", output.0, output.1));
        }
        if self.sharpen {
            filters.push("unsharp=5:5:0.25:5:5:0".into());
        }
        filters.push("setsar=1".into());
        Ok(Some(filters.join(",")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_scale_preserves_aspect_for_landscape_portrait_and_limits() {
        for (upscale, base, expected) in [
            (Upscale::Off, (8192, 2), (8192, 2)),
            (Upscale::X15, (1920, 1080), (2880, 1620)),
            (Upscale::X15, (1080, 1920), (1620, 2880)),
            (Upscale::X15, (5460, 3640), (8190, 5460)),
            (Upscale::X2, (4096, 2048), (8192, 4096)),
        ] {
            let settings = EnhancementSettings {
                upscale,
                ..Default::default()
            };
            let actual = settings.output_dimensions(base.0, base.1).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(
                u64::from(actual.0) * u64::from(base.1),
                u64::from(actual.1) * u64::from(base.0)
            );
        }
        for (upscale, width, height) in [
            (Upscale::Off, 1919, 1080),
            (Upscale::Off, 0, 1080),
            (Upscale::Off, 1920, 8194),
            (Upscale::X15, 1922, 1080),
            (Upscale::X15, 1920, 1082),
            (Upscale::X15, 5464, 3640),
            (Upscale::X2, 4098, 2048),
            (Upscale::X2, u32::MAX, 2),
        ] {
            assert!(
                EnhancementSettings {
                    upscale,
                    ..Default::default()
                }
                .output_dimensions(width, height)
                .is_err()
            );
        }
    }

    #[test]
    fn default_is_exactly_no_filter_and_processing_order_is_output_only() {
        assert!(EnhancementSettings::default().is_disabled());
        assert!(
            EnhancementSettings::default()
                .video_filter(1920, 1080)
                .unwrap()
                .is_none()
        );
        let settings = EnhancementSettings {
            denoise: Denoise::Medium,
            upscale: Upscale::X15,
            sharpen: true,
        };
        let graph = settings.video_filter(1920, 1080).unwrap().unwrap();
        assert_eq!(
            graph,
            "format=yuv444p,hqdn3d=3:2:4.5:3,scale=2880:1620:flags=lanczos,unsharp=5:5:0.25:5:5:0,setsar=1"
        );
        assert!(!settings.is_disabled());
        assert!(!graph.contains("fps"));
        assert!(!graph.contains("trim"));
    }

    #[test]
    fn malformed_or_incomplete_enhancement_json_is_never_silently_ignored() {
        for json in [
            r#"{}"#,
            r#"{"denoise":"Unknown","upscale":"Off","sharpen":false}"#,
            r#"{"denoise":"Off","upscale":1.5,"sharpen":false}"#,
            r#"{"denoise":"Off","upscale":"Off","sharpen":false,"extra":1}"#,
        ] {
            assert!(serde_json::from_str::<EnhancementSettings>(json).is_err());
        }
    }
}
