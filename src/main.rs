mod app;
mod calibration_io;

use anyhow::{Context, Result, bail};
use gyro_reframe::{engine::Renderer, media, model::*, telemetry};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("workspace-smoke") => {
            if !matches!(args.len(), 3 | 5) {
                bail!("workspace-smoke <input.gyro> <NEW-directory> [width height]");
            }
            let input = PathBuf::from(&args[1]);
            let output = PathBuf::from(&args[2]);
            if output.exists() {
                bail!("Workspace screenshot directory already exists");
            }
            let width = if args.len() == 5 {
                args[3].parse::<u32>().context("Invalid viewport width")?
            } else {
                1440
            };
            let height = if args.len() == 5 {
                args[4].parse::<u32>().context("Invalid viewport height")?
            } else {
                900
            };
            if !(920..=3840).contains(&width) || !(600..=2160).contains(&height) {
                bail!("Workspace viewport must be 920..3840 wide and 600..2160 high");
            }
            let options = eframe::NativeOptions {
                viewport: eframe::egui::ViewportBuilder::default()
                    .with_inner_size([width as f32, height as f32])
                    .with_min_inner_size([920., 600.])
                    .with_visible(false),
                ..Default::default()
            };
            let capture_output = output.clone();
            eframe::run_native(
                "GyroReframe workspace smoke",
                options,
                Box::new(move |cc| {
                    let mut editor = app::Editor::new(cc, None);
                    editor.enable_workspace_smoke(input, capture_output)?;
                    Ok(Box::new(editor))
                }),
            )
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            let report: serde_json::Value = serde_json::from_slice(
                &std::fs::read(output.join("report.json"))
                    .context("Workspace native UI did not write its report")?,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if report["ok"] != true {
                bail!("Native workspace smoke failed");
            }
        }
        Some("calibrate") => {
            if args.len() != 4 {
                bail!("calibrate <measured-session.json> <new-profile.json> <new-report.json>");
            }
            let session = calibration_io::load_session(Path::new(&args[1]))?;
            let result = gyro_reframe::calibration::fit(&session)?;
            calibration_io::save_result(&result, Path::new(&args[2]), Path::new(&args[3]))?;
            println!("Saved profile {} and report {}", args[2], args[3]);
            for (index, lens) in result.report.lenses.iter().enumerate() {
                let measured = lens
                    .training_coverage
                    .max_angle_deg
                    .min(lens.validation_coverage.max_angle_deg);
                println!(
                    "Lens {index}: training RMS {:.4}px, holdout RMS {:.4}px, max {:.4}px; measured angle {:.2}°, outer extrapolation {:.2}°",
                    lens.training.rms_px,
                    lens.validation.rms_px,
                    lens.validation.max_px,
                    measured,
                    (lens.geometry.fov * 0.5 - measured).max(0.)
                );
            }
        }
        Some("ui-smoke") => {
            let project = PathBuf::from(
                args.get(1)
                    .context("ui-smoke <project.gyro> <report.json>")?,
            );
            let report = PathBuf::from(args.get(2).context("Missing smoke report path")?);
            run_ui(Some(project), Some(report.clone()), None)?;
            let result: serde_json::Value = serde_json::from_slice(
                &std::fs::read(&report).context("Native UI did not write a smoke report")?,
            )?;
            println!("{}", serde_json::to_string_pretty(&result)?);
            if result["ok"] != true {
                bail!("Native UI smoke failed");
            }
        }
        Some("object-smoke") => {
            let project = PathBuf::from(
                args.get(1)
                    .context("object-smoke <project.gyro> <report.json>")?,
            );
            let report = PathBuf::from(args.get(2).context("Missing object smoke report path")?);
            run_ui(Some(project), None, Some(report.clone()))?;
            let result: serde_json::Value = serde_json::from_slice(
                &std::fs::read(&report).context("Native object UI did not write a report")?,
            )?;
            println!("{}", serde_json::to_string_pretty(&result)?);
            if result["ok"] != true {
                bail!("Native object tracking smoke failed");
            }
        }
        Some("inspect") => {
            let path = Path::new(args.get(1).context("inspect <video.insv>")?);
            if args.get(2).is_some_and(|arg| arg == "--json") {
                let t = telemetry::inspect(path)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &serde_json::json!({"camera":t.camera,"imu_samples":t.samples.len(),"exposure_samples":t.exposures.len(),"calibration":t.calibration,"calibration_alternatives":t.calibration_alternatives,"provenance":t.provenance,"warnings":t.warnings})
                    )?
                );
                return Ok(());
            }
            println!("Media: {:#?}", media::probe(path)?);
            let t = telemetry::inspect(path)?;
            println!(
                "Camera: {:?}\nIMU samples: {}\nCalibration: {:#?}\nWarnings: {:#?}",
                t.camera,
                t.samples.len(),
                t.calibration,
                t.warnings
            );
        }
        Some("export") => {
            let p = Project::load(Path::new(
                args.get(1).context("export <project.gyro> <output.mp4>")?,
            ))?;
            let output = Path::new(args.get(2).context("Missing output path")?);
            let t = p
                .source
                .as_ref()
                .and_then(|s| telemetry::inspect(&s.path).ok());
            media::export(
                &p,
                output,
                t.as_ref(),
                |v| eprint!("\rExport {:3.0}%", v * 100.),
                &AtomicBool::new(false),
            )?;
            println!("\nExported {}", output.display());
        }
        Some("frame") => {
            let p = Project::load(Path::new(
                args.get(1)
                    .context("frame <project.gyro> <output.png> [seconds]")?,
            ))?;
            let source = p.source.as_ref().context("Project has no source")?;
            let time = args
                .get(3)
                .and_then(|v| v.parse().ok())
                .unwrap_or(p.trim_start);
            let f = media::decode_frame(source, time, 1024)?;
            let t = telemetry::inspect(&source.path).ok();
            let q = t
                .as_ref()
                .map(|v| v.frame_orientation_at_fps(time, source.fps, p.imu_offset_seconds))
                .unwrap_or(glam::DQuat::IDENTITY);
            let result = Renderer::new().render(&f, &p, time, p.export.width, p.export.height, q);
            image::save_buffer(
                args.get(2).context("Missing PNG path")?,
                &result.data,
                result.width,
                result.height,
                image::ColorType::Rgb8,
            )?;
        }
        Some("new") => {
            let path = PathBuf::from(
                args.get(1)
                    .context("new <source> <project.gyro> [equirect|dual|tracks|files]")?,
            );
            let second = args.get(4).map(PathBuf::from);
            let mut p = gyro_reframe::import::open_media(&path, second.as_deref())?.project;
            if let Some(layout) = args.get(3) {
                p.source.as_mut().unwrap().layout = match layout.as_str() {
                    "dual" => SourceLayout::DualFisheye,
                    "tracks" => SourceLayout::DualTracks,
                    "files" => SourceLayout::DualFiles,
                    "equirect" => SourceLayout::Equirectangular,
                    _ => bail!("Unknown layout {layout}"),
                };
            }
            p.save(Path::new(args.get(2).context("Missing project path")?))?;
        }
        Some("--help" | "-h") => println!(
            "GyroReframe\n  gyro-reframe [source.insv|project.gyro]\n  gyro-reframe inspect <video.insv> [--json]\n  gyro-reframe new <source> <project.gyro> [equirect|dual|tracks|files] [second-lens]\n  gyro-reframe calibrate <measured-session.json> <new-profile.json> <new-report.json>\n  gyro-reframe frame <project.gyro> <output.png> [seconds]\n  gyro-reframe export <project.gyro> <output.mp4>\n  gyro-reframe ui-smoke <project.gyro> <report.json>\n  gyro-reframe object-smoke <project.gyro> <report.json>\n  gyro-reframe workspace-smoke <input.gyro> <NEW-directory> [width height]"
        ),
        Some(arg) if arg.starts_with('-') => bail!("Unknown option {arg}"),
        _ => run_ui(args.first().map(PathBuf::from), None, None)?,
    }
    Ok(())
}

fn run_ui(
    initial: Option<PathBuf>,
    smoke_report: Option<PathBuf>,
    object_report: Option<PathBuf>,
) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1440., 900.])
            .with_min_inner_size([920., 600.])
            .with_visible(smoke_report.is_none() && object_report.is_none()),
        ..Default::default()
    };
    eframe::run_native(
        "GyroReframe",
        options,
        Box::new(move |cc| {
            let mut editor = app::Editor::new(cc, initial);
            if let Some(report) = smoke_report {
                editor.enable_smoke(report);
            }
            if let Some(report) = object_report {
                editor.enable_object_smoke(report);
            }
            Ok(Box::new(editor))
        }),
    )
    .map_err(|error| anyhow::anyhow!(error.to_string()))
}
