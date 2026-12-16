//! Project persistence regressions: portable media references and safe repeated saves.
use anyhow::{Context, Result};
use gyro_reframe::editing::ManualRecorder;
use gyro_reframe::model::*;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

struct Sandbox {
    root: PathBuf,
    parent: PathBuf,
}

#[test]
fn tracking_samples_keep_continuous_pan_across_the_seam_at_higher_output_fps() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let mut project = sandbox.project()?;
    project.keyframes.clear();
    let mut recorder = ManualRecorder::default();
    for i in 0..=12 {
        let yaw = (174. + i as f64 + 180.).rem_euclid(360.) - 180.;
        let view = View {
            yaw,
            pitch: i as f64 * 0.5,
            roll: 19.,
            fov: 35.,
        };
        assert!(recorder.capture_follow_frame(
            &mut project,
            1. + i as f64 / 12.,
            view,
            Stabilization::Off,
            true
        ));
    }
    let path = sandbox.root.join("smooth.gyro");
    project.save(&path)?;
    let restored = Project::load(&path)?;
    assert!(restored.keyframes.iter().all(|key| key.smooth_follow));
    for i in 5..=55 {
        let time = i as f64 / 60.;
        let sample = restored.view_at(1. + time);
        let error = (sample.yaw - (174. + 12. * time) + 180.).rem_euclid(360.) - 180.;
        assert!(error.abs() < 1e-8 && (sample.pitch - time * 6.).abs() < 1e-8);
        assert_eq!((sample.roll, sample.fov), (19., 35.));
    }
    Ok(())
}

#[test]
fn tracking_interpolation_preserves_holds_reversals_and_legacy_manual_easing() {
    let mut project = Project::default();
    let mut recorder = ManualRecorder::default();
    for (time, yaw, smooth) in [
        (0., 0., false),
        (1., 10., true),
        (1.1, 14., true),
        (1.35, 17., true),
        (1.55, 17., true),
        (1.68, 13., true),
        (1.78, 15., true),
        (2., -15., false),
    ] {
        assert!(recorder.capture_follow_frame(
            &mut project,
            time,
            View {
                yaw,
                ..View::default()
            },
            Stabilization::Off,
            smooth
        ));
    }
    for pair in project.keyframes.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        for j in 0..=100 {
            let view = project.view_at(a.time + (b.time - a.time) * j as f64 / 100.);
            assert!(
                view.yaw >= a.view.yaw.min(b.view.yaw) - 1e-8
                    && view.yaw <= a.view.yaw.max(b.view.yaw) + 1e-8
            );
        }
    }
    assert!((project.view_at(0.25).yaw - 1.5625).abs() < 1e-8);
    assert!((project.view_at(1.835).yaw - 10.3125).abs() < 1e-8);
    let at = project.view_at(1.1).yaw;
    let left = (at - project.view_at(1.1 - 1e-6).yaw) / 1e-6;
    let right = (project.view_at(1.1 + 1e-6).yaw - at) / 1e-6;
    assert!((left - right).abs() < 0.001 && left > 15.);
    project.set_keyframe(
        1.1,
        View {
            yaw: 14.,
            ..View::default()
        },
    );
    assert!(!project.keyframes[2].smooth_follow);
    assert!((project.view_at(1.025).yaw - 10.625).abs() < 1e-8);
}
impl Sandbox {
    fn new() -> Result<Self> {
        static NEXT_SANDBOX: AtomicU64 = AtomicU64::new(0);
        let parent = std::env::current_dir()?.join("target/test-artifacts");
        fs::create_dir_all(&parent)?;
        let parent = fs::canonicalize(parent)?;
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let sequence = NEXT_SANDBOX.fetch_add(1, Ordering::Relaxed);
        let root = parent.join(format!(
            "model-roundtrip-{}-{nonce}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&root)?;
        Ok(Self { root, parent })
    }
    fn project(&self) -> Result<Project> {
        let media = self.root.join("media");
        fs::create_dir_all(&media)?;
        let first = media.join("앞 렌즈 00.insv");
        let second = media.join("뒤 렌즈 10.insv");
        fs::write(&first, b"first fixture, never a real video")?;
        fs::write(&second, b"second fixture, never a real video")?;
        let mut project = Project {
            source: Some(MediaSource {
                rear_first: false,
                path: first,
                second_path: Some(second),
                layout: SourceLayout::DualFiles,
                duration: 10.,
                fps: 29.97002997,
            }),
            trim_start: 0.5,
            trim_end: 4.5,
            ..Default::default()
        };
        project.keyframes = vec![
            Keyframe {
                smooth_follow: false,
                time: 0.,
                view: View {
                    yaw: 178.,
                    roll: -177.,
                    pitch: 12.,
                    fov: 76.,
                },
            },
            Keyframe {
                smooth_follow: false,
                time: 3.,
                view: View {
                    yaw: -178.,
                    roll: 177.,
                    pitch: -5.,
                    fov: 101.,
                },
            },
        ];
        Ok(project)
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        // The only recursive cleanup target is our fresh, resolved fixture child.
        if let Ok(resolved) = fs::canonicalize(&self.root) {
            let owned = resolved.parent() == Some(self.parent.as_path())
                && resolved
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with("model-roundtrip-"));
            if owned {
                let _ = fs::remove_dir_all(resolved);
            }
        }
    }
}

fn canonical_source(project: &Project, second: bool) -> Result<PathBuf> {
    let source = project
        .source
        .as_ref()
        .context("Expected persisted source")?;
    fs::canonicalize(if second {
        source
            .second_path
            .as_deref()
            .context("Expected second lens")?
    } else {
        &source.path
    })
    .context("Resolve persisted media path")
}

#[test]
fn repeated_save_preserves_both_relative_lens_references_and_view_path() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let mut original = sandbox.project()?;
    let path = sandbox.root.join("편집 프로젝트.gyro");
    original.save(&path)?;
    let stored: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
    assert!(Path::new(stored["source"]["path"].as_str().unwrap()).is_relative());
    assert!(Path::new(stored["source"]["second_path"].as_str().unwrap()).is_relative());
    original.trim_end = 5.25;
    original.export.codec = Codec::ProRes;
    original.save(&path)?;
    let loaded = Project::load(&path)?;
    assert_eq!(loaded.trim_end, 5.25);
    assert_eq!(loaded.export.codec, Codec::ProRes);
    assert_eq!(
        canonical_source(&loaded, false)?,
        canonical_source(&original, false)?
    );
    assert_eq!(
        canonical_source(&loaded, true)?,
        canonical_source(&original, true)?
    );
    for time in [0., 0.37, 1.5, 2.9, 4.] {
        let expected = original.view_at(time);
        let actual = loaded.view_at(time);
        for (a, b) in [
            (expected.yaw, actual.yaw),
            (expected.pitch, actual.pitch),
            (expected.roll, actual.roll),
            (expected.fov, actual.fov),
        ] {
            assert!((a - b).abs() < 1e-10);
        }
    }
    assert!(
        fs::read_dir(&sandbox.root)?.all(|entry| !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")),
        "Successful save must not leave temporary project files"
    );
    Ok(())
}

#[test]
fn relative_project_load_then_absolute_save_as_keeps_existing_media_locations() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let project = sandbox.project()?;
    let original = sandbox.root.join("original.gyro");
    project.save(&original)?;
    let cwd = fs::canonicalize(std::env::current_dir()?)?;
    let relative = original
        .strip_prefix(&cwd)
        .context("Fixture project should be below current workspace")?;
    let loaded = Project::load(relative)?;
    fs::create_dir(sandbox.root.join("another folder"))?;
    let copied = sandbox.root.join("another folder/copy.gyro");
    loaded.save(&copied)?;
    let restored = Project::load(&copied)?;
    assert_eq!(
        canonical_source(&restored, false)?,
        canonical_source(&project, false)?
    );
    assert_eq!(
        canonical_source(&restored, true)?,
        canonical_source(&project, true)?
    );
    Ok(())
}

#[test]
fn save_refuses_replacing_either_source_with_project_json() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let project = sandbox.project()?;
    let source = project.source.as_ref().unwrap();
    for path in [&source.path, source.second_path.as_ref().unwrap()] {
        let before = fs::read(path)?;
        assert!(
            project.save(path).is_err(),
            "Saving a project over a source video must fail"
        );
        assert_eq!(
            fs::read(path)?,
            before,
            "Source contents must survive refused project save"
        );
    }
    Ok(())
}

#[test]
fn load_rejects_future_versions_and_unusable_calibration() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let project = sandbox.project()?;
    let path = sandbox.root.join("invalid.gyro");
    let original = serde_json::to_value(project)?;
    let mut future = original.clone();
    future["version"] = serde_json::json!(5);
    fs::write(&path, serde_json::to_vec(&future)?)?;
    assert!(
        Project::load(&path)
            .unwrap_err()
            .to_string()
            .contains("Unsupported project version")
    );
    let mut invalid = original.clone();
    invalid["calibration"]["lenses"][0]["fov"] = serde_json::json!(17.);
    fs::write(&path, serde_json::to_vec(&invalid)?)?;
    assert!(Project::load(&path).is_err());
    let mut unsupported = original;
    unsupported["calibration"]["camera"] = serde_json::json!("X5");
    unsupported["calibration"]["guard"] = serde_json::json!("Premium");
    unsupported["calibration"]["guard_correction"] = serde_json::json!(true);
    fs::write(&path, serde_json::to_vec(&unsupported)?)?;
    assert!(
        Project::load(&path).is_err(),
        "Unsupported generic guard correction must not silently load as valid geometry"
    );
    Ok(())
}

#[test]
fn embedded_correction_keeps_source_and_disabled_state_across_versions() -> Result<()> {
    use gyro_reframe::{optics::EmbeddedGuard, telemetry::EmbeddedOpticalProfile};
    let sandbox = Sandbox::new()?;
    let mut project = sandbox.project()?;
    let path = sandbox.root.join("embedded.gyro");
    let profiles =
        [("bare", 0.03), ("ProtectorA", 0.031)].map(|(label, slope)| EmbeddedOpticalProfile {
            name: label.to_owned(),
            polynomial: Some([0., slope, 0., 0., 0., 0.]),
            full_fov_degrees: Some(195.),
        });
    project.calibration.camera = CameraModel::X5;
    project.calibration.lens_type = Some(113);
    project.calibration.guard = LensGuard::Standard;
    project.calibration.embedded_guard = Some(
        EmbeddedGuard::from_profiles(&project.calibration, LensGuard::Standard, &profiles).unwrap(),
    );
    for enabled in [false, true] {
        project.calibration.guard_correction = enabled;
        project.save(&path)?;
        let restored = Project::load(&path)?;
        assert_eq!(restored.version, 3);
        assert_eq!(restored.calibration.guard_correction, enabled);
        assert_eq!(
            restored.calibration.embedded_guard,
            project.calibration.embedded_guard
        );
        let original = serde_json::to_value(&restored)?;
        for field in [
            "unknown_version",
            "missing_pair",
            "older_version",
            "wrong_label",
            "bad_curve",
        ] {
            let mut data = original.clone();
            match field {
                "unknown_version" => data["version"] = 5.into(),
                "missing_pair" => data["calibration"]["embedded_guard"] = serde_json::Value::Null,
                "older_version" => data["version"] = 2.into(),
                "wrong_label" => {
                    data["calibration"]["embedded_guard"]["cover"]["name"] = "ProtectorS".into()
                }
                _ => data["calibration"]["embedded_guard"]["bare"]["polynomial"][1] = 0.into(),
            }
            fs::write(&path, serde_json::to_vec(&data)?)?;
            assert!(Project::load(&path).is_err(), "{field}");
        }
    }
    project.calibration.guard = LensGuard::None;
    project.calibration.guard_correction = false;
    project.calibration.embedded_guard = None;
    project.save(&path)?;
    assert_eq!(Project::load(&path)?.version, 2);
    Ok(())
}

#[test]
fn recorded_view_tracking_keys_and_timed_stabilization_survive_disk_roundtrip() -> Result<()> {
    use gyro_reframe::editing::ManualRecorder;
    let sandbox = Sandbox::new()?;
    let mut project = sandbox.project()?;
    project.stabilization = Stabilization::Off;
    project.set_stabilization_keyframe(0.5, Stabilization::Off);
    project.set_stabilization_keyframe(1.05, Stabilization::Off);
    project.set_stabilization_keyframe(4., Stabilization::Horizon);
    // Tracking produces the same persisted camera keys, including roll and FOV.
    let tracked = View {
        yaw: -174.,
        pitch: -8.,
        roll: 176.,
        fov: 54.,
    };
    project.set_keyframe(3., tracked);
    project.set_keyframe(
        3.5,
        View {
            yaw: -168.,
            ..tracked
        },
    );
    let held = View {
        yaw: 176.,
        pitch: 12.,
        roll: -178.,
        fov: 72.,
    };
    let mut recorder = ManualRecorder::default();
    assert!(recorder.capture_with_state(&mut project, 1., held, Stabilization::Horizon, true));
    assert!(recorder.capture_with_state(&mut project, 1.1, held, Stabilization::Horizon, true));
    let reframed = View {
        yaw: -176.,
        pitch: 20.,
        roll: 178.,
        fov: 46.,
    };
    assert!(recorder.capture_with_state(&mut project, 1.25, reframed, Stabilization::Lock, true));
    assert!(recorder.capture_with_state(&mut project, 1.3, reframed, Stabilization::Off, false));
    assert_eq!(project.stabilization_at(1.06), Stabilization::Horizon);
    assert_eq!(project.stabilization_at(1.25), Stabilization::Lock);
    assert_eq!(project.stabilization_at(1.3), Stabilization::Off);
    assert_eq!(project.view_at(3.), tracked);
    let path = sandbox.root.join("recorded.gyro");
    project.save(&path)?;
    let first = Project::load(&path)?;
    assert_eq!(first.version, 2);
    first.save(&path)?;
    let restored = Project::load(&path)?;
    assert_eq!(
        restored.stabilization_keyframes,
        project.stabilization_keyframes
    );
    assert_eq!(restored.stabilization, Stabilization::Off);
    for time in [0.4, 0.5, 0.99, 1., 1.06, 1.25, 1.3, 2.5, 3., 3.5, 4., 4.5] {
        assert_eq!(
            restored.stabilization_at(time),
            project.stabilization_at(time)
        );
        let a = project.view_at(time);
        let b = restored.view_at(time);
        for (a, b) in [
            (a.yaw, b.yaw),
            (a.pitch, b.pitch),
            (a.roll, b.roll),
            (a.fov, b.fov),
        ] {
            assert!((a - b).abs() < 1e-10);
        }
    }
    let mut invalid = restored.clone();
    invalid.set_stabilization_keyframe(10.000001, Stabilization::Lock);
    assert!(
        invalid.validate().is_err(),
        "Events must not run beyond source duration"
    );
    let mut legacy = serde_json::to_value(&restored)?;
    legacy["version"] = serde_json::json!(1);
    legacy
        .as_object_mut()
        .unwrap()
        .remove("stabilization_keyframes");
    fs::write(&path, serde_json::to_vec(&legacy)?)?;
    let legacy = Project::load(&path)?;
    assert_eq!(legacy.version, 1);
    assert!(legacy.stabilization_keyframes.is_empty());
    assert_eq!(legacy.stabilization_at(3.), Stabilization::Off);
    let migrated = sandbox.root.join("migrated-v2.gyro");
    legacy.save(&migrated)?;
    assert_eq!(Project::load(&migrated)?.version, 2);
    Ok(())
}
