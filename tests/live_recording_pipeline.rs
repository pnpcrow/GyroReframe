//! Synthetic selected-person-region tracking at preview-frame timestamps.
//! The silhouette and its known motion are invented; no person classifier or
//! real-camera tracking quality is asserted by these deterministic tests.
use anyhow::{Result, ensure};
use glam::{DQuat, DVec3};
use gyro_reframe::{
    editing::ManualRecorder,
    media,
    model::{Codec, MediaSource, Project, SourceLayout, Stabilization, View},
    render::{self, RgbFrame},
    telemetry,
    tracking::{LIVE_PANORAMA_HEIGHT, LIVE_PANORAMA_WIDTH, LiveSelection, LiveTracker},
};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const CENTERS: [(i32, i32); 6] = [
    (710, 180),
    (714, 179),
    (718, 177),
    (722, 178),
    (727, 176),
    (732, 175),
];
static SANDBOX_ID: AtomicU64 = AtomicU64::new(0);

fn direction(x: i32, y: i32) -> DVec3 {
    let yaw = ((x as f64 / 720.) - 0.5) * std::f64::consts::TAU;
    let pitch = (0.5 - y as f64 / 360.) * std::f64::consts::PI;
    DVec3::new(
        pitch.cos() * yaw.sin(),
        pitch.sin(),
        pitch.cos() * yaw.cos(),
    )
}
fn angle_error(a: f64, b: f64) -> f64 {
    ((a - b + 180.).rem_euclid(360.) - 180.).abs()
}
fn coherent_texture(dx: i32, dy: i32) -> u8 {
    let x = (dx + 32) / 3;
    let y = (dy + 40) / 3;
    let mut n = (x as u32).wrapping_mul(0x9e3779b9) ^ (y as u32).wrapping_mul(0x85ebca6b);
    n ^= n >> 16;
    n = n.wrapping_mul(0x7feb352d);
    (70 + n % 165) as u8
}
fn person_frame(center: Option<(i32, i32)>) -> RgbFrame {
    let mut frame = RgbFrame {
        width: LIVE_PANORAMA_WIDTH,
        height: LIVE_PANORAMA_HEIGHT,
        data: [28, 32, 38].repeat((LIVE_PANORAMA_WIDTH * LIVE_PANORAMA_HEIGHT) as usize),
    };
    if let Some((cx, cy)) = center {
        for dy in -28i32..=28 {
            for dx in -16i32..=16 {
                let head = dx * dx + (dy + 20).pow(2) <= 6 * 6;
                let torso = dx.abs() <= 8 && (-12..=11).contains(&dy);
                let arms = dx.abs() <= 15 && (-9..=2).contains(&dy);
                let legs = (3..=9).contains(&dx.abs()) && (12..=27).contains(&dy);
                if !(head || torso || arms || legs) {
                    continue;
                }
                let x = (cx + dx).rem_euclid(LIVE_PANORAMA_WIDTH as i32) as u32;
                let y = cy + dy;
                if !(0..LIVE_PANORAMA_HEIGHT as i32).contains(&y) {
                    continue;
                }
                let offset = ((y as u32 * frame.width + x) * 3) as usize;
                let value = coherent_texture(dx, dy);
                frame.data[offset..offset + 3].copy_from_slice(&[
                    value,
                    value.saturating_sub(20),
                    48,
                ]);
            }
        }
    }
    frame
}
fn initial_view() -> View {
    View {
        yaw: 175.,
        pitch: 0.,
        roll: 12.,
        fov: 60.,
    }
}

fn transformed_person(
    center: (i32, i32),
    scale: f64,
    angle: f64,
    gain: f64,
    offset: f64,
    impostor: bool,
) -> RgbFrame {
    let mut frame = person_frame(None);
    for value in &mut frame.data {
        *value = (*value as f64 * gain + offset).round().clamp(0., 255.) as u8;
    }
    let (s, c) = angle.to_radians().sin_cos();
    for py in -60..=60 {
        for px in -60..=60 {
            let dx = ((c * px as f64 + s * py as f64) / scale).round() as i32;
            let dy = ((-s * px as f64 + c * py as f64) / scale).round() as i32;
            let visible = dx * dx + (dy + 20).pow(2) <= 36
                || dx.abs() <= 8 && (-12..=11).contains(&dy)
                || dx.abs() <= 15 && (-9..=2).contains(&dy)
                || (3..=9).contains(&dx.abs()) && (12..=27).contains(&dy);
            if !visible {
                continue;
            }
            let mut value = coherent_texture(dx, dy);
            if impostor {
                value = 255 - value;
            }
            let x = (center.0 + px).rem_euclid(720);
            let y = center.1 + py;
            if !(0..360).contains(&y) {
                continue;
            }
            let at = ((y * 720 + x) * 3) as usize;
            for (channel, original) in [value, value.saturating_sub(20), 48].iter().enumerate() {
                frame.data[at + channel] =
                    (*original as f64 * gain + offset).round().clamp(0., 255.) as u8;
            }
        }
    }
    frame
}

#[test]
fn scale_rotation_exposure_and_one_bad_frame_continue_only_after_confirmed_recovery() -> Result<()>
{
    let controls = View {
        yaw: 0.,
        pitch: 0.,
        roll: 0.,
        fov: 60.,
    };
    let selection = LiveSelection::from_view_rect(
        controls,
        16. / 9.,
        [0.38, 0.16, 0.62, 0.84],
        DQuat::IDENTITY,
    )?;
    let mut tracker = LiveTracker::new(
        &transformed_person((360, 180), 1., 0., 1., 0., false),
        0.,
        selection,
    )?;
    let mut confirmed = 0;
    let mut uncertain = Vec::new();
    let mut costs = Vec::new();
    for index in 1..72 {
        let progress = index as f64 / 72.;
        let center = (360 + (progress * 60.).round() as i32, 180);
        let frame = if index == 29 {
            person_frame(None)
        } else {
            transformed_person(
                center,
                1. + 0.45 * progress,
                12. * (progress * std::f64::consts::PI).sin(),
                1. - 0.35 * progress,
                28. * progress,
                false,
            )
        };
        let started = Instant::now();
        let update = tracker.update(&frame, index as f64 / 24., controls, DQuat::IDENTITY)?;
        costs.push(started.elapsed().as_secs_f64());
        ensure!(
            update.lost_at.is_none(),
            "Gradual geometry/exposure change caused terminal loss at frame{index}"
        );
        if let Some(view) = update.view {
            confirmed += 1;
            let expected = direction(center.0, center.1);
            ensure!(
                angle_error(view.yaw, expected.x.atan2(expected.z).to_degrees()) <= 1.,
                "Motion drift at frame{index}: {view:?}"
            );
            ensure!(view.pitch.abs() <= 1.);
            ensure!(view.roll == controls.roll && view.fov == controls.fov);
        } else {
            uncertain.push(index);
        }
    }
    ensure!(
        confirmed >= 65,
        "Insufficient confirmed continuity: {confirmed}/71, uncertain {uncertain:?}"
    );
    ensure!(uncertain.contains(&29) && uncertain.contains(&30));
    eprintln!(
        "Scale/rotation/exposure stress: {confirmed}/71 confirmed; uncertain {uncertain:?}; update-only debug={} mean{:.3}ms/max{:.3}ms",
        cfg!(debug_assertions),
        costs.iter().sum::<f64>() / costs.len() as f64 * 1000.,
        costs.iter().copied().fold(0f64, f64::max) * 1000.
    );
    Ok(())
}

#[test]
fn uncertain_hold_rejects_a_distant_lookalike_and_a_nearby_changed_texture() -> Result<()> {
    let controls = View {
        yaw: 0.,
        pitch: 0.,
        roll: 0.,
        fov: 60.,
    };
    let selection = LiveSelection::from_view_rect(
        controls,
        16. / 9.,
        [0.38, 0.16, 0.62, 0.84],
        DQuat::IDENTITY,
    )?;
    let original = transformed_person((360, 180), 1., 0., 1., 0., false);
    for distant in [false, true] {
        let mut tracker = LiveTracker::new(&original, 0., selection)?;
        for index in 1..=12 {
            let other = if distant {
                transformed_person((410, 180), 1., 0., 1., 0., false)
            } else {
                transformed_person((360, 180), 1., 0., 1., 0., true)
            };
            let update = tracker.update(&other, index as f64 / 24., controls, DQuat::IDENTITY)?;
            ensure!(
                update.view.is_none(),
                "A different target was accepted during uncertain hold (distant={distant},frame{index},confidence{})",
                update.confidence
            );
        }
        let returned = tracker.update(&original, 0.6, controls, DQuat::IDENTITY)?;
        ensure!(returned.view.is_none() && returned.lost_at.is_some());
        ensure!(angle_error(tracker.held_view(controls, DQuat::IDENTITY)?.yaw, 0.) < 1e-10);
    }
    Ok(())
}

#[test]
fn gyro_warp_handles_body_roll_without_rotating_the_output_aim() -> Result<()> {
    let controls = View {
        yaw: 0.,
        pitch: 0.,
        roll: 17.,
        fov: 60.,
    };
    let selection = LiveSelection::from_view_rect(
        controls,
        16. / 9.,
        [0.38, 0.16, 0.62, 0.84],
        DQuat::IDENTITY,
    )?;
    let mut tracker = LiveTracker::new(
        &transformed_person((360, 180), 1., 0., 1., 0., false),
        0.,
        selection,
    )?;
    for index in 1..=5 {
        let radians = index as f64 * 0.08;
        let update = tracker.update(
            &transformed_person((360, 180), 1., -radians.to_degrees(), 1., 0., false),
            index as f64 / 24.,
            controls,
            DQuat::from_rotation_z(radians),
        )?;
        let view = update.view.ok_or_else(|| {
            anyhow::anyhow!(
                "Gyro roll was not tracked at step{index}, confidence{}",
                update.confidence
            )
        })?;
        ensure!(angle_error(view.yaw, 0.) < 1. && view.pitch.abs() < 1.);
        ensure!(view.roll == 17. && view.fov == 60.);
    }
    Ok(())
}
fn selected_texture_frame(center: (i32, i32), occluded: bool, different_color: bool) -> RgbFrame {
    let mut frame = person_frame(None);
    for y in -22..=22 {
        for x in -18..=18 {
            let value = coherent_texture(x, y);
            let mut rgb = [value, value.saturating_sub(20), 48];
            if different_color {
                // Preserve Rec.709 luminance to within .03 while changing color.
                // Gray correlation alone has no evidence that identity changed.
                rgb[0] -= 60;
                rgb[2] += 177;
            }
            if occluded && x <= -5 {
                let noise = coherent_texture(y * 7 + center.0 * 3, x * 11 - center.0 * 5);
                rgb = [if noise.is_multiple_of(2) { 0 } else { 255 }; 3];
            }
            let px = (center.0 + x).rem_euclid(720);
            let py = center.1 + y;
            let offset = ((py * 720 + px) * 3) as usize;
            frame.data[offset..offset + 3].copy_from_slice(&rgb);
        }
    }
    frame
}

fn texture_selection(controls: View) -> Result<LiveSelection> {
    LiveSelection::from_view_rect(
        controls,
        16. / 9.,
        [0.37, 0.26, 0.63, 0.74],
        DQuat::IDENTITY,
    )
}

#[test]
fn independent_visible_regions_keep_a_partly_occluded_target_without_learning_the_occluder()
-> Result<()> {
    let controls = View {
        yaw: 0.,
        pitch: 0.,
        roll: 9.,
        fov: 60.,
    };
    let mut tracker = LiveTracker::new(
        &selected_texture_frame((360, 180), false, false),
        0.,
        texture_selection(controls)?,
    )?;
    let mut confirmed = 0;
    let mut costs = Vec::new();
    let mut fallback_costs = Vec::new();
    for index in 1..=72 {
        let center = (360 + index, 180);
        let covered = (16..=50).contains(&index);
        let frame = selected_texture_frame(center, covered, false);
        let started = Instant::now();
        let update = tracker.update(&frame, index as f64 / 24., controls, DQuat::IDENTITY)?;
        let cost = started.elapsed().as_secs_f64();
        costs.push(cost);
        if covered {
            fallback_costs.push(cost);
        }
        ensure!(
            update.lost_at.is_none(),
            "Partial occlusion caused terminal loss at frame{index}: {update:?}"
        );
        if let Some(view) = update.view {
            confirmed += 1;
            ensure!(
                angle_error(view.yaw, (center.0 as f64 - 360.) * 0.5) < 1.1,
                "Occluder/background drift at frame{index}: {view:?}"
            );
            ensure!(
                view.pitch.abs() < 1.1 && view.roll == controls.roll && view.fov == controls.fov
            );
        }
    }
    ensure!(
        confirmed >= 68,
        "Only {confirmed}/72 partly occluded observations confirmed"
    );
    eprintln!(
        "Partial occlusion with independently moving target: {confirmed}/72 confirmed; update-only debug={} mean{:.3}ms/max{:.3}ms; covered mean{:.3}ms/max{:.3}ms",
        cfg!(debug_assertions),
        costs.iter().sum::<f64>() / costs.len() as f64 * 1000.,
        costs.iter().copied().fold(0f64, f64::max) * 1000.,
        fallback_costs.iter().sum::<f64>() / fallback_costs.len() as f64 * 1000.,
        fallback_costs.iter().copied().fold(0f64, f64::max) * 1000.
    );
    // The occluder must not become the learned appearance or survive loss.
    let blank = person_frame(None);
    for index in 73..=86 {
        let update = tracker.update(&blank, index as f64 / 24., controls, DQuat::IDENTITY)?;
        ensure!(update.view.is_none());
    }
    let returned = tracker.update(
        &selected_texture_frame((447, 180), false, false),
        87. / 24.,
        controls,
        DQuat::IDENTITY,
    )?;
    ensure!(returned.lost_at.is_some() && returned.view.is_none());
    Ok(())
}

#[test]
fn a_different_color_target_with_the_same_luminance_cannot_be_confirmed() -> Result<()> {
    let controls = View {
        yaw: 0.,
        pitch: 0.,
        roll: 0.,
        fov: 60.,
    };
    let mut tracker = LiveTracker::new(
        &selected_texture_frame((360, 180), false, false),
        0.,
        texture_selection(controls)?,
    )?;
    let changed = selected_texture_frame((360, 180), false, true);
    for index in 1..=14 {
        let update = tracker.update(&changed, index as f64 / 24., controls, DQuat::IDENTITY)?;
        ensure!(
            update.view.is_none(),
            "Same-luminance different-color appearance accepted at frame{index}: {update:?}"
        );
    }
    let returned = tracker.update(
        &selected_texture_frame((360, 180), false, false),
        0.7,
        controls,
        DQuat::IDENTITY,
    )?;
    ensure!(returned.view.is_none() && returned.lost_at.is_some());
    Ok(())
}

#[test]
fn a_single_surviving_side_cannot_supply_spatial_motion_consensus() -> Result<()> {
    let controls = View {
        yaw: 0.,
        pitch: 0.,
        roll: 0.,
        fov: 60.,
    };
    let mut tracker = LiveTracker::new(
        &selected_texture_frame((360, 180), false, false),
        0.,
        texture_selection(controls)?,
    )?;
    for index in 1..=14 {
        let center = (360 + index, 180);
        let mut frame = selected_texture_frame(center, false, false);
        // Only the right-hand column of anchor parts survives. Three agreeing
        // matches on a strip cannot establish a two-dimensional target extent.
        for y in -22..=22 {
            for x in -18..=5 {
                let value =
                    if coherent_texture(x * 7 + index * 3, y * 5 - index * 11).is_multiple_of(2) {
                        0
                    } else {
                        255
                    };
                let at = (((center.1 + y) * 720 + center.0 + x) * 3) as usize;
                frame.data[at..at + 3].fill(value);
            }
        }
        let update = tracker.update(&frame, index as f64 / 24., controls, DQuat::IDENTITY)?;
        ensure!(
            update.view.is_none(),
            "One surviving side incorrectly confirmed at frame{index}: {update:?}"
        );
    }
    let update = tracker.update(
        &selected_texture_frame((375, 180), false, false),
        0.7,
        controls,
        DQuat::IDENTITY,
    )?;
    ensure!(update.lost_at.is_some() && update.view.is_none());
    Ok(())
}

fn selected_region() -> Result<LiveSelection> {
    LiveSelection::from_view_rect(
        initial_view(),
        16. / 9.,
        [0.41, 0.22, 0.59, 0.78],
        DQuat::IDENTITY,
    )
}

struct Sandbox {
    parent: PathBuf,
    root: PathBuf,
}
impl Sandbox {
    fn new() -> Result<Self> {
        let parent = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-artifacts");
        fs::create_dir_all(&parent)?;
        let parent = fs::canonicalize(parent)?;
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let root = parent.join(format!(
            "live-recording-{}-{nonce}-{}",
            std::process::id(),
            SANDBOX_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root)?;
        Ok(Self { parent, root })
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        if let Ok(resolved) = fs::canonicalize(&self.root)
            && resolved.parent() == Some(self.parent.as_path())
            && resolved
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("live-recording-"))
        {
            let _ = fs::remove_dir_all(resolved);
        }
    }
}

#[test]
#[ignore = "Requires GYROREFRAME_TEST_INSV; records X4 79..84s trajectories/contact sheets for visual review, not an identity-quality assertion"]
fn actual_x4_79s_selected_regions_produce_reviewable_tracking_evidence() -> Result<()> {
    let path = PathBuf::from(std::env::var_os("GYROREFRAME_TEST_INSV").ok_or_else(|| {
        anyhow::anyhow!("Set GYROREFRAME_TEST_INSV to the local actual X4 source")
    })?);
    let imported = gyro_reframe::import::open_media(&path, None)?;
    let mut project = imported.project;
    project.stabilization = Stabilization::Horizon;
    project.stabilization_keyframes.clear();
    if std::env::var("GYROREFRAME_TRACK_STANDARD_COVER").is_ok_and(|value| value == "1") {
        project.calibration.guard = gyro_reframe::model::LensGuard::Standard;
        project.calibration.guard_correction = true;
    }
    project.validate()?;
    let source = project.source.as_ref().unwrap().clone();
    let start = 79.;
    let fps = 12.;
    let mut decoder = media::FrameDecoder::new(&source, start, fps, 720)?;
    let mut panoramas = Vec::new();
    let mut orientations = Vec::new();
    for index in 0..=60 {
        let frame = decoder
            .next_frame()?
            .expect("Actual source covers79..84seconds");
        panoramas.push(render::equirectangular(
            &frame,
            &project,
            LIVE_PANORAMA_WIDTH,
            LIVE_PANORAMA_HEIGHT,
        ));
        orientations.push(imported.telemetry.frame_orientation_at_fps(
            start + index as f64 / fps,
            source.fps,
            project.imu_offset_seconds,
        ));
    }
    drop(decoder);
    let label = std::env::var("GYROREFRAME_TRACK_LABEL").unwrap_or_else(|_| "observed".into());
    ensure!(!label.is_empty() && label.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'));
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("test-output/tracking-robustness");
    fs::create_dir_all(&directory)?;
    let cases = [
        (
            "close-face",
            View {
                pitch: -30.,
                ..View::default()
            },
            [0.40, 0.58, 0.55, 0.80],
        ),
        (
            "close-head",
            View {
                pitch: -30.,
                ..View::default()
            },
            [0.33, 0.34, 0.60, 0.89],
        ),
        ("far-person", View::default(), [0.041, 0.52, 0.071, 0.62]),
    ];
    let mut reports = Vec::new();
    let mut panorama_project = project.clone();
    panorama_project.source.as_mut().unwrap().layout = SourceLayout::Equirectangular;
    for (name, seed_view, rect) in cases {
        let compensation = render::stabilization_rotation_at(&project, start, orientations[0]);
        let selection = LiveSelection::from_view_rect(seed_view, 16. / 9., rect, compensation)?;
        let mut tracker = LiveTracker::new(&panoramas[0], start, selection)?;
        let mut rows = Vec::new();
        let mut contact = image::RgbImage::new(320 * 3, 180 * 2);
        let mut confirmed = 0usize;
        let mut uncertain = 0usize;
        let mut terminal = None;
        let mut last_view = seed_view;
        for (index, panorama) in panoramas.iter().enumerate() {
            let time = start + index as f64 / fps;
            let compensation =
                render::stabilization_rotation_at(&project, time, orientations[index]);
            let update = tracker.update(
                panorama,
                time,
                View {
                    fov: 35.,
                    ..last_view
                },
                compensation,
            )?;
            if let Some(view) = update.view {
                last_view = view;
                confirmed += 1;
            } else {
                last_view = tracker.held_view(
                    View {
                        fov: 35.,
                        ..last_view
                    },
                    compensation,
                )?;
                if update.lost_at.is_none() {
                    uncertain += 1;
                }
            }
            terminal = update.lost_at;
            rows.push(serde_json::json!({"time":time,"confirmed":update.view.is_some(),"confidence":update.confidence,"lost_at":update.lost_at,"view":last_view}));
            if index % 12 == 0 {
                panorama_project.keyframes = vec![gyro_reframe::model::Keyframe {
                    smooth_follow: false,
                    time: 0.,
                    view: last_view,
                }];
                let frame = render::render(
                    panorama,
                    &panorama_project,
                    time,
                    320,
                    180,
                    orientations[index],
                );
                let mut tile = image::RgbImage::from_raw(320, 180, frame.data).unwrap();
                let color = if update.view.is_some() {
                    [80, 230, 120]
                } else if update.lost_at.is_none() {
                    [255, 190, 40]
                } else {
                    [255, 70, 70]
                };
                for x in 0..320 {
                    tile.put_pixel(x, 0, image::Rgb(color));
                    tile.put_pixel(x, 179, image::Rgb(color));
                }
                for y in 0..180 {
                    tile.put_pixel(0, y, image::Rgb(color));
                    tile.put_pixel(319, y, image::Rgb(color));
                }
                for d in -6i32..=6 {
                    tile.put_pixel((160 + d) as u32, 90, image::Rgb([255, 255, 255]));
                    tile.put_pixel(160, (90 + d) as u32, image::Rgb([255, 255, 255]));
                }
                image::imageops::replace(
                    &mut contact,
                    &tile,
                    (index as i64 / 12 % 3) * 320,
                    (index as i64 / 36) * 180,
                );
            }
        }
        let contact_path = directory.join(format!("{label}-{name}-79-84.png"));
        contact.save(&contact_path)?;
        eprintln!(
            "Actual X4 {label} {name}: {confirmed}/61 confirmed, {uncertain} uncertain, terminal={terminal:?}; contact {}",
            contact_path.display()
        );
        reports.push(serde_json::json!({"case":name,"seed_view":seed_view,"rect":rect,"confirmed":confirmed,"uncertain":uncertain,"terminal":terminal,"contact_sheet":contact_path,"rows":rows}));
    }
    let report = directory.join(format!("{label}-x4-79-84.json"));
    fs::write(
        report,
        serde_json::to_vec_pretty(
            &serde_json::json!({"purpose":"actual selected-region trajectories for visual review; survival does not establish identity correctness","start":start,"fps":fps,"contact_tile_order_seconds":[79,80,81,82,83,84],"selected_calibration":project.calibration,"cases":reports}),
        )?,
    )?;
    Ok(())
}

#[test]
fn playback_tracking_records_seam_motion_roll_zoom_and_timed_horizon_then_reloads() -> Result<()> {
    let sandbox = Sandbox::new()?;
    let mut tracker = LiveTracker::new(&person_frame(Some(CENTERS[0])), 1., selected_region()?)?;
    let mut project = Project::default();
    project.set_keyframe(
        4.,
        View {
            yaw: -80.,
            ..View::default()
        },
    );
    project.set_stabilization_keyframe(4., Stabilization::Horizon);
    let mut recorder = ManualRecorder::default();
    let modes = [
        Stabilization::Off,
        Stabilization::Off,
        Stabilization::Horizon,
        Stabilization::Horizon,
        Stabilization::Lock,
        Stabilization::Off,
    ];
    let orientation =
        DQuat::from_rotation_y(0.12) * DQuat::from_rotation_x(-0.18) * DQuat::from_rotation_z(0.23);
    let mut observed = Vec::new();
    let mut update_seconds = Vec::new();
    for (index, &center) in CENTERS.iter().enumerate() {
        let time = 1. + index as f64 / 24.;
        let controls = View {
            fov: 74. - index as f64 * 3.,
            roll: -20. + index as f64 * 7.,
            ..initial_view()
        };
        // This is the exact per-frame state the native worker must provide.
        let mut frame_project = project.clone();
        frame_project.set_stabilization_keyframe(time, modes[index]);
        let compensation = render::stabilization_rotation_at(&frame_project, time, orientation);
        let panorama = person_frame(Some(center));
        let started = Instant::now();
        let update = tracker.update(&panorama, time, controls, compensation)?;
        if index > 0 {
            update_seconds.push(started.elapsed().as_secs_f64());
        }
        ensure!(update.time == time && update.lost_at.is_none());
        let view = update.view.expect("Confirmed selected-region observation");
        let expected = compensation.inverse() * direction(center.0.rem_euclid(720), center.1);
        ensure!(angle_error(view.yaw, expected.x.atan2(expected.z).to_degrees()) <= 0.51);
        ensure!((view.pitch - expected.y.asin().to_degrees()).abs() <= 0.51);
        ensure!(
            view.fov == controls.fov && view.roll == controls.roll,
            "Live aim must not replace contemporaneous manual zoom/roll"
        );
        ensure!(update.confidence > 0.75);
        ensure!(recorder.capture_with_state(&mut project, time, view, modes[index], true));
        observed.push((time, view));
    }
    project.validate()?;
    ensure!(
        project
            .keyframes
            .iter()
            .any(|key| key.time == 4. && key.view.yaw == -80.)
    );
    ensure!(project.stabilization_at(0.9) == Stabilization::Off);
    ensure!(project.stabilization_at(4.) == Stabilization::Horizon);
    let path = sandbox.root.join("tracked-during-playback.gyro");
    project.save(&path)?;
    let restored = Project::load(&path)?;
    for (index, (time, expected)) in observed.iter().enumerate() {
        let actual = restored.view_at(*time);
        ensure!(angle_error(actual.yaw, expected.yaw) < 1e-10);
        ensure!((actual.pitch - expected.pitch).abs() < 1e-10);
        ensure!(actual.fov == expected.fov && actual.roll == expected.roll);
        ensure!(restored.stabilization_at(*time) == modes[index]);
    }
    eprintln!(
        "Live selected-region playback: 6 confirmed 24fps timestamps crossing longitude seam; roll/FOV and Horizon/Lock/Off states saved/reloaded"
    );
    eprintln!(
        "Synthetic live NCC update only (debug={}, excludes decode/stitch/render): mean {:.3}ms, maximum {:.3}ms",
        cfg!(debug_assertions),
        update_seconds.iter().sum::<f64>() / update_seconds.len() as f64 * 1000.,
        update_seconds.iter().copied().fold(0f64, f64::max) * 1000.
    );
    Ok(())
}

#[test]
fn disappearance_is_terminal_without_fabricated_recording_or_identity_reacquisition() -> Result<()>
{
    let mut tracker = LiveTracker::new(&person_frame(Some(CENTERS[0])), 0., selected_region()?)?;
    let mut project = Project::default();
    let mut recorder = ManualRecorder::default();
    let first = tracker.update(
        &person_frame(Some(CENTERS[1])),
        1. / 24.,
        initial_view(),
        DQuat::IDENTITY,
    )?;
    recorder.capture(&mut project, first.time, first.view.unwrap(), true);
    let before = project.keyframes.len();
    let lost = tracker.update(
        &person_frame(None),
        2. / 24.,
        initial_view(),
        DQuat::IDENTITY,
    )?;
    ensure!(lost.view.is_none() && lost.confidence == 0. && lost.lost_at.is_none());
    let terminal = tracker.update(&person_frame(None), 0.5, initial_view(), DQuat::IDENTITY)?;
    ensure!(terminal.view.is_none() && terminal.lost_at == Some(2. / 24.));
    let returned = tracker.update(
        &person_frame(Some(CENTERS[2])),
        0.6,
        initial_view(),
        DQuat::IDENTITY,
    )?;
    ensure!(
        returned.view.is_none() && returned.lost_at == terminal.lost_at,
        "A reappearing texture must not silently claim recovered person identity"
    );
    ensure!(
        project.keyframes.len() == before && project.keyframes.last().unwrap().time == first.time
    );
    Ok(())
}

#[test]
fn queued_loss_holds_the_latest_worker_aim_instead_of_stale_request_angles() -> Result<()> {
    let mut tracker = LiveTracker::new(&person_frame(Some(CENTERS[0])), 0., selected_region()?)?;
    // A has found a new target position, but the UI has not received A when it
    // queues B, so both requests still contain the original camera yaw/pitch.
    let request_a = View {
        roll: 8.,
        fov: 64.,
        ..initial_view()
    };
    let compensation_a = DQuat::from_rotation_z(0.07) * DQuat::from_rotation_y(0.03);
    let confirmed = tracker.update(
        &person_frame(Some(CENTERS[2])),
        1. / 24.,
        request_a,
        compensation_a,
    )?;
    let confirmed_view = confirmed.view.expect("A confirms the moved target");
    let request_b = View {
        roll: -32.,
        fov: 45.,
        ..initial_view()
    };
    let compensation_b = DQuat::from_rotation_z(0.14) * DQuat::from_rotation_y(-0.08);
    let lost = tracker.update(&person_frame(None), 2. / 24., request_b, compensation_b)?;
    ensure!(lost.view.is_none() && lost.confidence == 0. && lost.lost_at.is_none());
    let held = tracker.held_view(request_b, compensation_b)?;
    let expected_body = direction(CENTERS[2].0, CENTERS[2].1);
    let expected = compensation_b.inverse() * expected_body;
    ensure!(angle_error(held.yaw, expected.x.atan2(expected.z).to_degrees()) < 1e-10);
    ensure!((held.pitch - expected.y.asin().to_degrees()).abs() < 1e-10);
    ensure!(held.fov == request_b.fov && held.roll == request_b.roll);
    ensure!(
        angle_error(held.yaw, request_b.yaw) > 1.,
        "Fixture must distinguish the last worker aim from stale request yaw"
    );
    let rendered_body = compensation_b * render::view_rotation(held) * DVec3::Z;
    ensure!(rendered_body.angle_between(expected_body) < 1e-7);
    let same_compensation = tracker.held_view(request_b, compensation_a)?;
    ensure!(angle_error(same_compensation.yaw, confirmed_view.yaw) < 1e-10);
    ensure!((same_compensation.pitch - confirmed_view.pitch).abs() < 1e-10);
    let mut project = Project::default();
    let mut recorder = ManualRecorder::default();
    recorder.capture_frame(
        &mut project,
        confirmed.time,
        confirmed_view,
        Stabilization::Horizon,
    );
    recorder.capture_frame(&mut project, lost.time, held, Stabilization::Lock);
    let recorded = project.view_at(lost.time);
    ensure!(angle_error(recorded.yaw, held.yaw) < 1e-10);
    ensure!((recorded.pitch - held.pitch).abs() < 1e-10);
    ensure!(recorded.fov == held.fov && recorded.roll == held.roll);
    ensure!(project.stabilization_at(lost.time) == Stabilization::Lock);
    // A subsequent matching-looking person remains a loss. A hold can change
    // manual roll/zoom without silently restoring target-confidence or position.
    let returned = tracker.update(
        &person_frame(Some(CENTERS[3])),
        0.5,
        request_b,
        compensation_b,
    )?;
    ensure!(returned.view.is_none() && returned.lost_at == Some(lost.time));
    let controls_c = View {
        fov: 38.,
        roll: 19.,
        ..request_b
    };
    let continued = tracker.held_view(controls_c, compensation_b)?;
    ensure!(continued.yaw == held.yaw && continued.pitch == held.pitch);
    ensure!(continued.fov == 38. && continued.roll == 19.);
    Ok(())
}

#[test]
fn repeated_frame_reprojects_cached_aim_with_new_controls_and_backward_time_requires_reseed()
-> Result<()> {
    let panorama = person_frame(Some(CENTERS[0]));
    let mut tracker = LiveTracker::new(&panorama, 2., selected_region()?)?;
    let controls = View {
        roll: -32.,
        fov: 42.,
        ..initial_view()
    };
    let compensation = DQuat::from_rotation_z(0.2) * DQuat::from_rotation_y(-0.1);
    let repeated = tracker.update(&panorama, 2., controls, compensation)?;
    let expected = compensation.inverse() * direction(CENTERS[0].0, CENTERS[0].1);
    let view = repeated.view.unwrap();
    ensure!(angle_error(view.yaw, expected.x.atan2(expected.z).to_degrees()) < 1e-10);
    ensure!((view.pitch - expected.y.asin().to_degrees()).abs() < 1e-10);
    ensure!(view.fov == 42. && view.roll == -32.);
    ensure!(
        tracker
            .update(&panorama, 1.99, controls, compensation)
            .is_err()
    );
    Ok(())
}

#[test]
fn off_center_rectangle_uses_selected_picture_roll_aspect_and_stabilization() -> Result<()> {
    let view = View {
        yaw: 21.,
        pitch: 9.,
        roll: 26.,
        fov: 80.,
    };
    let aspect = 16. / 9.;
    let compensation = DQuat::from_rotation_y(-0.23) * DQuat::from_rotation_x(0.12);
    let selection =
        LiveSelection::from_view_rect(view, aspect, [0.6, 0.2, 0.8, 0.5], compensation)?;
    let tangent = 40f64.to_radians().tan();
    let mut point = DVec3::new(0.4 * tangent, 0.3 * tangent / aspect, 1.).normalize();
    // Independent scalar rotations, in the documented Z(roll), X(-pitch), Y(yaw) order.
    let (s, c) = view.roll.to_radians().sin_cos();
    point = DVec3::new(
        c * point.x - s * point.y,
        s * point.x + c * point.y,
        point.z,
    );
    let (s, c) = (-view.pitch).to_radians().sin_cos();
    point = DVec3::new(
        point.x,
        c * point.y - s * point.z,
        s * point.y + c * point.z,
    );
    let (s, c) = view.yaw.to_radians().sin_cos();
    point = DVec3::new(
        c * point.x + s * point.z,
        point.y,
        -s * point.x + c * point.z,
    );
    point = compensation * point;
    ensure!(angle_error(selection.yaw, point.x.atan2(point.z).to_degrees()) < 1e-10);
    ensure!((selection.pitch - point.y.asin().to_degrees()).abs() < 1e-10);
    ensure!(selection.half_width_deg > 0.5 && selection.half_height_deg > 0.5);
    Ok(())
}

#[test]
fn invalid_or_featureless_live_selections_fail_before_tracking() -> Result<()> {
    ensure!(
        LiveSelection::from_view_rect(initial_view(), 1., [0.5, 0.2, 0.4, 0.8], DQuat::IDENTITY)
            .is_err()
    );
    ensure!(
        LiveSelection::from_view_rect(
            initial_view(),
            f64::NAN,
            [0.2, 0.2, 0.8, 0.8],
            DQuat::IDENTITY
        )
        .is_err()
    );
    let selection = selected_region()?;
    ensure!(LiveTracker::new(&person_frame(None), 0., selection).is_err());
    ensure!(LiveTracker::new(&person_frame(Some(CENTERS[0])), f64::NAN, selection).is_err());
    let invalid = RgbFrame {
        width: 720,
        height: 360,
        data: vec![0; 4],
    };
    ensure!(LiveTracker::new(&invalid, 0., selection).is_err());
    let pole = LiveSelection {
        pitch: 85.,
        half_height_deg: 10.,
        ..selection
    };
    ensure!(LiveTracker::new(&person_frame(Some(CENTERS[0])), 0., pole).is_err());
    Ok(())
}

fn command(program: PathBuf) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut process = Command::new(program);
        process.creation_flags(0x0800_0000);
        process
    }
    #[cfg(not(windows))]
    {
        Command::new(program)
    }
}

fn encode_person_frames(path: &Path, frames: &[RgbFrame]) -> Result<()> {
    let mut child = command(media::tool_path("ffmpeg")?)
        .args([
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "720x360",
            "-framerate",
            "24",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-pix_fmt",
            "bgr0",
            "-threads",
            "1",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut diagnostic = child.stderr.take().expect("Encoder stderr");
    let reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        diagnostic.read_to_end(&mut bytes).map(|_| bytes)
    });
    let written = (|| -> Result<()> {
        let mut input = child.stdin.take().expect("Encoder RGB input");
        for frame in frames {
            input.write_all(&frame.data)?;
        }
        Ok(())
    })();
    if written.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let diagnostic = reader.join().expect("Encoder diagnostics reader")?;
    written?;
    ensure!(
        status.success(),
        "Synthetic FFV1 encode failed: {}",
        String::from_utf8_lossy(&diagnostic)
    );
    Ok(())
}

fn varint(mut value: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    while value >= 128 {
        bytes.push(value as u8 | 128);
        value >>= 7;
    }
    bytes.push(value as u8);
    bytes
}
fn proto_int(key: u32, value: u64) -> Vec<u8> {
    [varint((key as u64) << 3), varint(value)].concat()
}
fn proto_blob(key: u32, value: &[u8]) -> Vec<u8> {
    [
        varint(((key as u64) << 3) | 2),
        varint(value.len() as u64),
        value.to_vec(),
    ]
    .concat()
}

fn synthetic_motion(path: &Path) -> Result<telemetry::Telemetry> {
    // A rotating body with gravity transported into its sensor frame. This is a
    // deliberately generated parser fixture, not captured Insta360 sensor data.
    let rate = DVec3::new(0.3, 0.4, -0.8);
    let mut samples = Vec::new();
    for index in 0..=1000u64 {
        let orientation = DQuat::from_scaled_axis(rate * (index as f64 / 1000.));
        let force = orientation.inverse() * -DVec3::Y;
        let accel_sensor = [force.x, -force.z, force.y];
        let gyro_sensor = [rate.x, -rate.z, rate.y];
        samples.extend((1000 + index).to_le_bytes());
        for value in accel_sensor.into_iter().chain(gyro_sensor) {
            samples.extend(value.to_le_bytes());
        }
    }
    let metadata = [
        proto_blob(2, b"Insta360 X5"),
        proto_int(24, 1000),
        proto_int(62, 0),
        proto_blob(65, &[proto_int(1, 32), proto_int(2, 2000)].concat()),
    ]
    .concat();
    let mut trailer = Vec::new();
    for (id, format, payload) in [(1u8, 1u8, metadata), (3, 0, samples)] {
        trailer.extend(&payload);
        trailer.extend([format, id]);
        trailer.extend((payload.len() as u32).to_le_bytes());
    }
    let mut footer = [0u8; 72];
    footer[32..36].copy_from_slice(&((trailer.len() + 72) as u32).to_le_bytes());
    footer[36..40].copy_from_slice(&3u32.to_le_bytes());
    footer[40..].copy_from_slice(b"8db42d694ccc418790edff439fe026bf");
    let bytes = [vec![0xaa; 96], trailer, footer.to_vec()].concat();
    fs::write(path, bytes)?;
    let motion = telemetry::inspect(path)?;
    ensure!(motion.samples.len() == 1001);
    ensure!(
        motion.orientation_at(0.2).angle_between(DQuat::IDENTITY) > 0.05,
        "Timed stabilization fixture needs visibly nonidentity motion"
    );
    Ok(motion)
}

fn mean_pixel_error(first: &RgbFrame, second: &RgbFrame) -> f64 {
    first
        .data
        .iter()
        .zip(&second.data)
        .map(|(a, b)| a.abs_diff(*b) as f64)
        .sum::<f64>()
        / first.data.len() as f64
}

#[test]
#[ignore = "Requires FFmpeg/FFprobe with FFV1/H264; checks recorded live path and timed modes in actual encoded frames"]
fn saved_live_recording_exports_each_frame_with_camera_roll_zoom_and_timed_stabilization()
-> Result<()> {
    let sandbox = Sandbox::new()?;
    let source = sandbox.root.join("invented-selected-person.mkv");
    let motion = synthetic_motion(&sandbox.root.join("invented-rotation-trailer.bin"))?;
    let frames: Vec<_> = CENTERS
        .iter()
        .map(|center| person_frame(Some(*center)))
        .collect();
    encode_person_frames(&source, &frames)?;
    let source_before = fs::metadata(&source)?;
    let duration = 6. / 24.;
    let mut project = Project {
        source: Some(MediaSource {
            path: source.clone(),
            second_path: None,
            rear_first: false,
            layout: SourceLayout::Equirectangular,
            duration,
            fps: 24.,
        }),
        trim_end: duration,
        ..Project::default()
    };
    project.export.width = 320;
    project.export.height = 180;
    project.export.fps = 24.;
    project.export.codec = Codec::H264;
    project.export.crf = 10;
    let modes = [
        Stabilization::Off,
        Stabilization::Off,
        Stabilization::Horizon,
        Stabilization::Horizon,
        Stabilization::Lock,
        Stabilization::Off,
    ];
    let mut recorder = ManualRecorder::default();
    let mut tracker = LiveTracker::new(&frames[0], 0., selected_region()?)?;
    for (index, frame) in frames.iter().enumerate() {
        let time = index as f64 / 24.;
        let mut mode_project = project.clone();
        mode_project.set_stabilization_keyframe(time, modes[index]);
        let orientation = motion.frame_orientation_at_fps(time, 24., 0.);
        let compensation = render::stabilization_rotation_at(&mode_project, time, orientation);
        let controls = View {
            roll: -15. + index as f64 * 5.,
            fov: 68. - index as f64 * 3.,
            ..initial_view()
        };
        let update = tracker.update(frame, time, controls, compensation)?;
        let view = update.view.expect("Generated person remains visible");
        recorder.capture_with_state(&mut project, time, view, modes[index], true);
    }
    let last = project.keyframes.last().unwrap().view;
    recorder.capture_with_state(&mut project, duration, last, Stabilization::Off, false);
    let saved = sandbox.root.join("live-recorded.gyro");
    project.save(&saved)?;
    let restored = Project::load(&saved)?;
    let output = sandbox.root.join("live-recorded.mp4");
    media::export(
        &restored,
        &output,
        Some(&motion),
        |_| {},
        &AtomicBool::new(false),
    )?;
    let probe = command(media::tool_path("ffprobe")?).args(["-v", "error", "-count_frames", "-show_entries",
        "stream=codec_type,codec_name,nb_read_frames,width,height,avg_frame_rate:format=duration", "-of", "json"]).arg(&output).output()?;
    ensure!(probe.status.success());
    let info: serde_json::Value = serde_json::from_slice(&probe.stdout)?;
    let video = info["streams"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["codec_type"] == "video")
        .unwrap();
    ensure!(video["codec_name"] == "h264" && video["width"] == 320 && video["height"] == 180);
    ensure!(video["nb_read_frames"] == "6" && video["avg_frame_rate"] == "24/1");
    ensure!(
        (info["format"]["duration"]
            .as_str()
            .unwrap()
            .parse::<f64>()?
            - duration)
            .abs()
            < 0.02
    );
    let output_source = MediaSource {
        path: output,
        second_path: None,
        rear_first: false,
        layout: SourceLayout::Equirectangular,
        duration,
        fps: 24.,
    };
    let mut decoder = media::FrameDecoder::new(&output_source, 0., 24., 512)?;
    let mut worst_error = 0f64;
    let mut largest_mode_difference = 0f64;
    for (index, frame) in frames.iter().enumerate() {
        let time = index as f64 / 24.;
        let actual = decoder
            .next_frame()?
            .expect("Every recorded video frame must export");
        let orientation = motion.frame_orientation_at_fps(time, 24., 0.);
        let expected = render::render(frame, &restored, time, 320, 180, orientation);
        let error = mean_pixel_error(&actual, &expected);
        worst_error = worst_error.max(error);
        ensure!(
            error < 5.,
            "Recorded-frame pixel error {error} at time {time}"
        );
        if modes[index] != Stabilization::Off {
            let mut counterfactual = restored.clone();
            counterfactual.stabilization = Stabilization::Off;
            counterfactual.stabilization_keyframes.clear();
            let off = render::render(frame, &counterfactual, time, 320, 180, orientation);
            largest_mode_difference =
                largest_mode_difference.max(mean_pixel_error(&expected, &off));
        }
        ensure!(restored.stabilization_at(time) == modes[index]);
    }
    ensure!(decoder.next_frame()?.is_none());
    ensure!(
        largest_mode_difference > 0.5,
        "A nonidentity motion fixture must distinguish recorded modes from ignoring the mode events"
    );
    let source_after = fs::metadata(&source)?;
    ensure!(
        source_before.len() == source_after.len()
            && source_before.modified()? == source_after.modified()?
    );
    eprintln!(
        "Live saved-path H264: 6 frames /0.25s; worst frame mean error {worst_error:.6}/255, timed-mode counterfactual difference {largest_mode_difference:.6}/255"
    );
    Ok(())
}
