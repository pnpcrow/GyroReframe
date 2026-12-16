use super::*;

#[test]
fn draft_status_ignores_equivalent_angles_but_sees_roll_and_fov_edits() {
    let view = View::default();
    assert!(!different(
        view,
        View {
            yaw: 360.,
            roll: -360.,
            ..view
        }
    ));
    assert!(different(view, View { pitch: 1., ..view }));
    assert!(different(view, View { fov: 89., ..view }));
    assert!(different(view, View { roll: 1., ..view }));
}

#[test]
fn centered_preview_preserves_aspect_at_both_split_limits() {
    for width in [490., 586., 1086., 1600.] {
        for ratio in [0.30, 0.72, default_split(16. / 9.)] {
            let r = Rect::from_min_size(pos2(7., 9.), vec2(width * (1. - ratio) - 7., 305.));
            for aspect in [16. / 9., 1., 9. / 16.] {
                let result = fit(r, aspect);
                assert!(r.expand(0.01).contains_rect(result));
                assert!((result.aspect_ratio() - aspect).abs() < 1e-5);
            }
        }
    }
}

fn key(key: Key, modifiers: egui::Modifiers, repeat: bool) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: Some(key),
        pressed: true,
        repeat,
        modifiers,
    }
}

#[test]
fn held_shortcuts_only_repeat_frame_steps() {
    let none = egui::Modifiers::NONE;
    for keycode in [
        Key::Space,
        Key::R,
        Key::K,
        Key::I,
        Key::V,
        Key::F,
        Key::Num1,
        Key::G,
    ] {
        assert_eq!(key_action(&key(keycode, none, true)), None);
        assert_eq!(
            key_action(&key(keycode, none, false)),
            Some((keycode, false, false))
        );
    }
    assert_eq!(
        key_action(&key(Key::ArrowRight, none, true)),
        Some((Key::ArrowRight, false, false))
    );
    assert_eq!(
        key_action(&key(
            Key::S,
            egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
            false
        )),
        Some((Key::S, true, true))
    );
    assert_eq!(key_action(&key(Key::R, egui::Modifiers::ALT, false)), None);
}

#[test]
fn pending_open_and_keyboard_focus_protect_edits_then_escape_keeps_draft() {
    let ctx = egui::Context::default();
    let mut editor = Editor::new(&eframe::CreationContext::_new_kittest(ctx.clone()), None);
    editor.project.source = Some(MediaSource {
        rear_first: false,
        path: "demo.mp4".into(),
        second_path: None,
        layout: SourceLayout::Equirectangular,
        duration: 10.,
        fps: 30.,
    });
    editor.scroll_fov(-650.);
    assert_eq!(editor.view.fov, 168.);
    editor.scroll_fov(-1.);
    assert!((editor.view.fov - 168.12).abs() < 1e-8);
    assert!(editor.has_draft());
    editor.open_path("another.gyro".into());
    assert!(editor.pending_open.is_some() && editor.busy.is_none());
    let send = |editor: &mut Editor, k: Key, modifiers: egui::Modifiers, focused: bool| {
        let input = egui::RawInput {
            events: vec![key(k, modifiers, false)],
            ..Default::default()
        };
        let _ = ctx.run(input, |ctx| {
            if focused {
                ctx.memory_mut(|mem| mem.request_focus(egui::Id::new("time_field")));
            }
            editor.shortcuts(ctx);
            editor.dialogs(ctx);
        });
    };
    send(&mut editor, Key::R, egui::Modifiers::NONE, false);
    assert!(!editor.playing && !editor.record_manual);
    send(&mut editor, Key::Escape, egui::Modifiers::NONE, false);
    assert!(!editor.input_blocked() && editor.has_draft());
    let expected = editor.view;
    editor.add_camera_key();
    assert_eq!(editor.project.view_at(0.), expected);
    assert!(editor.dirty && !editor.has_draft());
    send(&mut editor, Key::Z, egui::Modifiers::COMMAND, true);
    assert_eq!(editor.project.view_at(0.), expected);
    editor.busy = Some("test".into());
    ctx.memory_mut(|mem| mem.surrender_focus(egui::Id::new("time_field")));
    send(&mut editor, Key::Z, egui::Modifiers::COMMAND, false);
    assert_eq!(editor.project.view_at(0.), expected);
    editor.busy = None;
    editor.undo();
    assert_eq!(editor.view, View::default());
    editor.redo();
    assert_eq!(editor.view, expected);
}

#[test]
fn save_shortcut_preserves_existing_project_until_the_angle_is_recorded() {
    let ctx = egui::Context::default();
    let mut editor = Editor::new(&eframe::CreationContext::_new_kittest(ctx.clone()), None);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("gyro-save-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let source = dir.join("original.mp4");
    let target = dir.join("edit.gyro");
    std::fs::write(&source, b"original").unwrap();
    editor.project.source = Some(MediaSource {
        rear_first: false,
        path: source.clone(),
        second_path: None,
        layout: SourceLayout::Equirectangular,
        duration: 10.,
        fps: 30.,
    });
    editor.project_path = Some(target.clone());
    editor.project.save(&target).unwrap();
    let initial = std::fs::read(&target).unwrap();
    let tap = |editor: &mut Editor, code, modifiers| {
        let press = key(code, modifiers, false);
        let mut release = press.clone();
        if let egui::Event::Key { pressed, .. } = &mut release {
            *pressed = false;
        }
        let input = egui::RawInput {
            events: vec![press, release],
            ..Default::default()
        };
        let _ = ctx.run(input, |ctx| {
            editor.shortcuts(ctx);
            editor.dialogs(ctx);
        });
    };
    editor.playhead = 1.25;
    editor.scroll_fov(20.);
    let draft = editor.view;
    tap(&mut editor, Key::S, egui::Modifiers::COMMAND);
    assert!(matches!(editor.workspace.intent, Some(Intent::Save(false))));
    assert_eq!(std::fs::read(&target).unwrap(), initial);
    tap(&mut editor, Key::Escape, egui::Modifiers::NONE);
    assert!(editor.has_draft() && !editor.input_blocked());
    tap(&mut editor, Key::K, egui::Modifiers::NONE);
    assert!(editor.dirty);
    tap(&mut editor, Key::S, egui::Modifiers::COMMAND);
    assert!(
        !editor.dirty && !editor.input_blocked(),
        "{:?}",
        editor.error
    );
    let reloaded = Project::load(&target).unwrap();
    assert_eq!(reloaded.view_at(1.25), draft);
    assert_eq!(reloaded.view_at(0.), View::default());
    assert_eq!(std::fs::read(&source).unwrap(), b"original");
    std::fs::remove_file(target).unwrap();
    std::fs::remove_file(source).unwrap();
    std::fs::remove_dir(dir).unwrap();
}
