//! Capture the actual primary press/release positions, independently of egui's
//! delayed click-versus-drag decision. Fast drags can cross the threshold in one
//! frame, or even press and release between two rendered frames.
use super::egui;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum SelectionAction {
    None,
    Preview(egui::Rect),
    Complete(egui::Rect),
    TooSmall,
    Cancelled,
}

/// Start only on the visible canvas, retain that press origin, clamp the endpoint
/// to the picture, and finish on primary release. Cancellation clears the origin
/// but does not decide whether the editor should exit its target-selection mode.
pub(super) fn update(
    response: &egui::Response,
    ctx: &egui::Context,
    bounds: egui::Rect,
    start: &mut Option<egui::Pos2>,
) -> SelectionAction {
    let (events, focused, pointer, primary_down) = ctx.input(|input| {
        (
            input.events.clone(),
            input.focused,
            input.pointer.latest_pos(),
            input.pointer.primary_down(),
        )
    });
    if !focused || !response.enabled() || !response.sense.senses_drag() || !bounds.is_positive() {
        return if start.take().is_some() {
            SelectionAction::Cancelled
        } else {
            SelectionAction::None
        };
    }
    for event in events {
        match event {
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                ..
            } => {
                // Use the event's press position rather than the pointer's final
                // position for this frame. A foreground modal must not click
                // through to the canvas behind it.
                if bounds.contains(pos) && ctx.layer_id_at(pos) == Some(response.layer_id) {
                    *start = Some(pos);
                }
            }
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                ..
            } => {
                if let Some(origin) = start.take() {
                    let rect = egui::Rect::from_two_pos(bounds.clamp(origin), bounds.clamp(pos));
                    return if rect.width() >= 6. && rect.height() >= 6. {
                        SelectionAction::Complete(rect)
                    } else {
                        SelectionAction::TooSmall
                    };
                }
            }
            egui::Event::PointerGone | egui::Event::WindowFocused(false)
                if start.take().is_some() =>
            {
                return SelectionAction::Cancelled;
            }
            _ => {}
        }
    }
    if let Some(origin) = *start {
        if primary_down && let Some(pointer) = pointer {
            SelectionAction::Preview(egui::Rect::from_two_pos(
                bounds.clamp(origin),
                bounds.clamp(pointer),
            ))
        } else {
            // Lost pointer/focus or an input integration that dropped release.
            *start = None;
            SelectionAction::Cancelled
        }
    } else {
        SelectionAction::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, Pos2, Rect, Vec2};

    struct Probe {
        ctx: egui::Context,
        start: Option<Pos2>,
        legacy_start: Option<Pos2>,
        time: f64,
        bounds: Rect,
        legacy_release: Option<Rect>,
        drag_started: bool,
    }
    impl Probe {
        fn new() -> Self {
            let mut probe = Self {
                ctx: egui::Context::default(),
                start: None,
                legacy_start: None,
                time: 0.,
                bounds: Rect::NOTHING,
                legacy_release: None,
                drag_started: false,
            };
            // Register the canvas before egui performs the next frame's hit test.
            probe.frame(vec![]);
            probe
        }
        fn frame(&mut self, events: Vec<Event>) -> SelectionAction {
            self.time += 1. / 60.;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800., 600.))),
                time: Some(self.time),
                events,
                ..Default::default()
            };
            let mut action = SelectionAction::None;
            let _ = self.ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    // Reproduce the canvas's allocation order, including its
                    // surrounding hover allocation and aspect-fitted picture.
                    let available = ui.available_size();
                    let (area, _) = ui.allocate_exact_size(available, egui::Sense::hover());
                    self.bounds = Rect::from_center_size(area.center(), Vec2::new(640., 360.));
                    let response = ui.allocate_rect(self.bounds, egui::Sense::click_and_drag());
                    self.drag_started = response.drag_started();
                    if response.drag_started() {
                        self.legacy_start = response.interact_pointer_pos();
                    }
                    if response.drag_stopped()
                        && let Some(origin) = self.legacy_start
                        && let Some(pointer) = response
                            .interact_pointer_pos()
                            .or_else(|| ctx.input(|i| i.pointer.latest_pos()))
                    {
                        self.legacy_release =
                            Some(Rect::from_two_pos(origin, pointer).intersect(self.bounds));
                    }
                    action = update(&response, ctx, self.bounds, &mut self.start);
                });
            });
            action
        }
    }
    fn button(pos: Pos2, button: PointerButton, pressed: bool) -> Event {
        Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: Modifiers::NONE,
        }
    }

    #[test]
    fn fast_drag_retains_press_while_the_old_handler_collapses_to_zero_area() {
        let mut probe = Probe::new();
        let origin = probe.bounds.min + Vec2::new(70., 80.);
        let endpoint = origin + Vec2::new(180., 130.);
        probe.frame(vec![
            Event::PointerMoved(origin),
            button(origin, PointerButton::Primary, true),
        ]);
        assert!(
            !probe.drag_started,
            "click_and_drag should defer its drag decision on press"
        );
        assert_eq!(probe.start, Some(origin));
        assert_eq!(
            probe.frame(vec![Event::PointerMoved(endpoint)]),
            SelectionAction::Preview(Rect::from_two_pos(origin, endpoint))
        );
        assert!(probe.drag_started);
        assert_eq!(probe.legacy_start, Some(endpoint));
        assert_eq!(
            probe.frame(vec![button(endpoint, PointerButton::Primary, false)]),
            SelectionAction::Complete(Rect::from_two_pos(origin, endpoint))
        );
        assert_eq!(
            probe.legacy_release.unwrap().size(),
            Vec2::ZERO,
            "Reproduce the existing no-request failure"
        );
        assert!(probe.start.is_none());
    }

    #[test]
    fn a_complete_drag_batched_into_one_egui_frame_still_completes() {
        let mut probe = Probe::new();
        let origin = probe.bounds.min + Vec2::new(90., 60.);
        let endpoint = origin + Vec2::new(120., 180.);
        let action = probe.frame(vec![
            Event::PointerMoved(origin),
            button(origin, PointerButton::Primary, true),
            Event::PointerMoved(endpoint),
            button(endpoint, PointerButton::Primary, false),
        ]);
        assert_eq!(
            action,
            SelectionAction::Complete(Rect::from_two_pos(origin, endpoint))
        );
        assert!(
            !probe.drag_started && probe.legacy_release.is_none(),
            "The old drag-only handler misses the entire batched gesture"
        );
        assert!(probe.start.is_none());
    }

    #[test]
    fn reverse_drag_and_outside_release_clamp_to_the_picture() {
        let mut probe = Probe::new();
        let origin = probe.bounds.max - Vec2::new(40., 50.);
        let endpoint = probe.bounds.min - Vec2::new(20., 30.);
        probe.frame(vec![
            Event::PointerMoved(origin),
            button(origin, PointerButton::Primary, true),
        ]);
        assert_eq!(
            probe.frame(vec![Event::PointerMoved(endpoint)]),
            SelectionAction::Preview(Rect::from_min_max(probe.bounds.min, origin))
        );
        assert_eq!(
            probe.frame(vec![button(endpoint, PointerButton::Primary, false)]),
            SelectionAction::Complete(Rect::from_min_max(probe.bounds.min, origin))
        );
    }

    #[test]
    fn too_small_release_clears_origin_and_can_be_retried() {
        let mut probe = Probe::new();
        let origin = probe.bounds.center();
        let endpoint = origin + Vec2::new(5., 40.);
        probe.frame(vec![
            Event::PointerMoved(origin),
            button(origin, PointerButton::Primary, true),
        ]);
        assert_eq!(
            probe.frame(vec![button(endpoint, PointerButton::Primary, false)]),
            SelectionAction::TooSmall
        );
        assert!(probe.start.is_none());
        let endpoint = origin + Vec2::new(30., 40.);
        assert_eq!(
            probe.frame(vec![
                button(origin, PointerButton::Primary, true),
                button(endpoint, PointerButton::Primary, false)
            ]),
            SelectionAction::Complete(Rect::from_two_pos(origin, endpoint))
        );
    }

    #[test]
    fn secondary_or_outside_press_never_selects_and_pointer_loss_cancels() {
        let mut probe = Probe::new();
        let origin = probe.bounds.center();
        assert_eq!(
            probe.frame(vec![
                Event::PointerMoved(origin),
                button(origin, PointerButton::Secondary, true),
                button(
                    origin + Vec2::new(80., 50.),
                    PointerButton::Secondary,
                    false
                )
            ]),
            SelectionAction::None
        );
        let outside = probe.bounds.min - Vec2::new(20., 20.);
        assert_eq!(
            probe.frame(vec![
                Event::PointerMoved(outside),
                button(outside, PointerButton::Primary, true),
                Event::PointerMoved(origin)
            ]),
            SelectionAction::None
        );
        probe.frame(vec![button(origin, PointerButton::Primary, false)]);
        probe.frame(vec![button(origin, PointerButton::Primary, true)]);
        assert_eq!(
            probe.frame(vec![Event::PointerGone]),
            SelectionAction::Cancelled
        );
        assert!(probe.start.is_none());
        probe.frame(vec![button(origin, PointerButton::Primary, false)]);
        probe.frame(vec![
            Event::PointerMoved(origin),
            button(origin, PointerButton::Primary, true),
        ]);
        assert_eq!(
            probe.frame(vec![Event::WindowFocused(false)]),
            SelectionAction::Cancelled
        );
        assert!(probe.start.is_none());
    }
}
