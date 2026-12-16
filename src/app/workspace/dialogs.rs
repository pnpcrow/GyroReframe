use super::*;

fn primary(ui: &mut Ui, caption: &str) -> bool {
    ui.add(egui::Button::new(RichText::new(caption).color(BASE).strong()).fill(ACCENT))
        .clicked()
}
fn escape(ctx: &egui::Context) -> bool {
    ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, Key::Escape))
}
fn modal(ctx: &egui::Context, id: &str, title: &str, content: impl FnOnce(&mut Ui)) {
    egui::Modal::new(egui::Id::new(id)).show(ctx, |ui| {
        ui.set_width(412_f32.min(ctx.content_rect().width() - 55.));
        ui.heading(title);
        ui.add_space(5.);
        content(ui);
    });
}

impl Editor {
    pub(in crate::app) fn input_blocked(&self) -> bool {
        self.busy.is_some()
            || self.pending_calibration.is_some()
            || self.error.is_some()
            || self.pending_close
            || self.pending_open.is_some()
            || self.close_after_cancel
            || self.workspace.intent.is_some()
            || self.workspace.help
            || self.workspace.exported.is_some()
    }
    pub(in crate::app) fn pause_for_dialog(&mut self) {
        if self.playing {
            self.toggle_playback();
        }
        self.sync_audio();
    }
    pub(super) fn open_help(&mut self) {
        self.pause_for_dialog();
        self.workspace.help = true;
    }
    pub(in crate::app) fn suggested_name(&self, export: bool, ext: &str) -> String {
        let stem = self
            .project_path
            .as_ref()
            .or_else(|| self.project.source.as_ref().map(|s| &s.path))
            .and_then(|p| p.file_stem())
            .unwrap_or_else(|| std::ffi::OsStr::new("GyroReframe"))
            .to_string_lossy();
        if export {
            format!("{stem}-reframe.{ext}")
        } else {
            format!("{stem}.{ext}")
        }
    }
    fn save_project(&mut self, save_as: bool) -> bool {
        if self.workspace_smoke.is_some() {
            self.error = Some("The workspace probe cannot save a project".into());
            return false;
        }
        let path = if save_as || self.project_path.is_none() {
            rfd::FileDialog::new()
                .set_title("프로젝트 저장")
                .add_filter("GyroReframe", &["gyro"])
                .set_file_name(self.suggested_name(false, "gyro"))
                .save_file()
        } else {
            self.project_path.clone()
        };
        let Some(path) = path else {
            return false;
        };
        if !path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gyro"))
        {
            self.error = Some("프로젝트 이름 끝에 .gyro를 붙여 주세요.".into());
            return false;
        }
        match self.project.save(&path) {
            Ok(()) => {
                self.status = format!("프로젝트 저장 완료 · {}", path.display());
                self.project_path = Some(path);
                self.dirty = false;
                true
            }
            Err(e) => {
                self.error = Some(format!("{e:#}"));
                false
            }
        }
    }

    pub(in crate::app) fn launch_export(&mut self) {
        self.request_intent(Intent::Export);
    }
    pub(super) fn request_save(&mut self, as_new: bool) {
        self.request_intent(Intent::Save(as_new));
    }
    fn request_intent(&mut self, intent: Intent) {
        if self.input_blocked() || self.project.source.is_none() {
            return;
        }
        self.pause_for_dialog();
        if self.has_draft() {
            self.workspace.intent = Some(intent);
        } else {
            self.finish_intent(intent);
        }
    }
    fn finish_intent(&mut self, intent: Intent) {
        self.workspace.intent = None;
        match intent {
            Intent::Export => self.export_to_file(),
            Intent::Save(as_new) => {
                self.save_project(as_new);
            }
        }
    }

    pub(in crate::app) fn check_close(&mut self, ctx: &egui::Context) {
        if self.close_after_cancel {
            if self.busy.is_none() {
                self.allow_close = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            return;
        }
        if ctx.input(|i| i.viewport().close_requested())
            && !self.allow_close
            && (self.dirty || self.has_draft() || self.record_manual || self.busy.is_some())
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.pending_close = true;
            self.pending_open = None;
            self.workspace.intent = None;
            self.workspace.help = false;
            self.workspace.exported = None;
            self.pause_for_dialog();
        }
    }

    fn dialog_unsaved(&mut self, ctx: &egui::Context) {
        let busy = self.busy.is_some();
        let draft = self.has_draft();
        let title = if busy {
            "진행 중인 작업이 있습니다"
        } else if self.pending_close {
            "프로젝트를 닫을까요?"
        } else {
            "다른 파일을 열까요?"
        };
        modal(ctx, "unsaved", title, |ui| {
            if busy {
                ui.label("작업을 취소하고 닫으면 저장하지 않은 편집 내용도 사라집니다.");
            } else if draft {
                ui.label("현재 앵글이 아직 기록되지 않았습니다. 저장하면 이 위치에 앵글 키프레임을 추가합니다.");
            } else {
                ui.label("저장하지 않은 편집 내용이 있습니다.");
            }
            ui.add_space(8.);
            ui.horizontal_wrapped(|ui| {
                let mut proceed = false;
                if !busy
                    && primary(
                        ui,
                        if draft {
                            "앵글 기록 후 저장"
                        } else {
                            "저장 후 계속"
                        },
                    )
                {
                    if draft {
                        self.add_camera_key();
                    }
                    proceed = self.save_project(false);
                }
                if ui
                    .button(if busy {
                        "작업 취소 후 닫기"
                    } else {
                        "저장하지 않기"
                    })
                    .clicked()
                {
                    proceed = true;
                }
                if ui.button("돌아가기").clicked() || escape(ctx) {
                    self.pending_open = None;
                    self.pending_close = false;
                    return;
                }
                if proceed {
                    if self.pending_close {
                        self.pending_close = false;
                        if busy {
                            self.cancel.store(true, Ordering::Release);
                            self.close_after_cancel = true;
                        } else {
                            self.allow_close = true;
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    } else if let Some(path) = self.pending_open.take() {
                        // Only a successful load replaces the project and clears dirty.
                        self.load_media(path, None);
                    }
                }
            });
        });
    }

    pub(in crate::app) fn dialogs(&mut self, ctx: &egui::Context) {
        if let Some(error) = self.error.clone() {
            modal(
                ctx,
                "job_error",
                "작업을 완료하지 못했습니다",
                |ui| {
                    egui::ScrollArea::vertical()
                        .max_height(ctx.content_rect().height() * 0.45)
                        .show(ui, |ui| {
                            ui.label(&error);
                        });
                    ui.horizontal(|ui| {
                        if primary(ui, "닫기") || escape(ctx) {
                            self.error = None;
                        }
                        if ui.button("오류 복사").clicked() {
                            ctx.copy_text(error);
                        }
                    });
                },
            );
        } else if self.pending_close || self.pending_open.is_some() {
            self.dialog_unsaved(ctx);
        } else if let Some(intent) = self.workspace.intent {
            modal(
                ctx,
                "draft_view",
                "현재 앵글을 기록할까요?",
                |ui| {
                    ui.label(format!(
                        "{}의 구도가 키프레임 경로와 다릅니다.",
                        timecode(self.playhead)
                    ));
                    ui.label("기록하면 현재 위치에 키프레임을 추가하거나 갱신합니다.");
                    ui.add_space(5.);
                    ui.horizontal_wrapped(|ui| {
                        if primary(
                            ui,
                            match intent {
                                Intent::Export => "기록 후 내보내기",
                                Intent::Save(_) => "기록 후 저장",
                            },
                        ) {
                            self.add_camera_key();
                            self.finish_intent(intent);
                        } else if ui.button("기존 경로 사용").clicked() {
                            self.finish_intent(intent);
                        } else if ui.button("취소").clicked() || escape(ctx) {
                            self.workspace.intent = None;
                        }
                    });
                },
            );
        } else if let Some(label) = &self.busy {
            modal(ctx, "progress", label, |ui| {
                let cancelling = self.cancel.load(Ordering::Acquire);
                if self.progress > 0. {
                    ui.add(
                        egui::ProgressBar::new(self.progress.clamp(0., 1.))
                            .fill(ACCENT)
                            .show_percentage(),
                    );
                } else {
                    ui.spinner();
                }
                if ui
                    .add_enabled(
                        !cancelling,
                        egui::Button::new(if cancelling {
                            "취소하는 중"
                        } else {
                            "작업 취소"
                        }),
                    )
                    .clicked()
                {
                    self.cancel.store(true, Ordering::Release);
                }
            });
        } else if let Some(path) = self.workspace.exported.clone() {
            modal(
                ctx,
                "export_done",
                "내보내기를 완료했습니다",
                |ui| {
                    ui.label(path.display().to_string());
                    ui.horizontal(|ui| {
                        if primary(ui, "확인") || escape(ctx) {
                            self.workspace.exported = None;
                        }
                        if ui.button("경로 복사").clicked() {
                            ctx.copy_text(path.display().to_string());
                        }
                        if ui.button("폴더 열기").clicked()
                            && let Some(parent) = path.parent()
                        {
                            let opener = if cfg!(target_os = "windows") {
                                "explorer.exe"
                            } else if cfg!(target_os = "macos") {
                                "open"
                            } else {
                                "xdg-open"
                            };
                            if let Err(error) =
                                std::process::Command::new(opener).arg(parent).spawn()
                            {
                                self.error = Some(format!("폴더를 열 수 없습니다. {error}"));
                            }
                        }
                    });
                },
            );
        } else if self.workspace.help {
            let modal = egui::Modal::new(egui::Id::new("key_reference")).show(ctx, |ui| {
                ui.set_width(460_f32.min(ctx.content_rect().width() - 58.));
                ui.horizontal(|ui| {
                    ui.heading("단축키와 화면 조작");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(IconButton::new(Icon::Close, "닫기  Esc").icon_only())
                            .clicked()
                        {
                            self.workspace.help = false;
                        }
                    });
                });
                ui.separator();
                egui::ScrollArea::vertical()
                    .max_height((ctx.content_rect().height() - 136.).min(565.))
                    .show(ui, |ui| {
                        egui::Grid::new("shortcuts")
                            .spacing([22., 9.])
                            .show(ui, |ui| {
                                for (keys, hint) in [
                                    ("Ctrl + O", "영상 또는 프로젝트 열기"),
                                    (
                                        "Ctrl + S   /   Ctrl + Shift + S",
                                        "저장 / 다른 이름으로 저장",
                                    ),
                                    ("Ctrl + Z   /   Ctrl + Y", "실행 취소 / 다시 실행"),
                                    ("Ctrl + E", "출력 설정 열기"),
                                    ("Space   /   R", "재생·일시 정지 / 녹화 시작·중지"),
                                    ("왼쪽·오른쪽 방향키", "원본 한 프레임씩 이동"),
                                    ("I   /   O", "선택 구간의 시작 / 끝 지정"),
                                    ("K", "현재 위치에 앵글 기록"),
                                    ("1   /   2   /   3   /   4", "구도 / 추적 / 보정 / 출력"),
                                    ("V", "출력 화면과 360° 비교 전환"),
                                    ("F   /   G", "화면 확대·복귀 / 삼분할 격자"),
                                    ("화면 드래그   /   휠", "앵글 이동 / 화각 조절"),
                                    ("추적 중 Shift + 클릭", "출력 화면에서 대상 위치 지정"),
                                    (
                                        "타임라인 휠   /   Shift + 휠",
                                        "시간축 확대·축소 / 좌우 이동",
                                    ),
                                    ("Esc   /   F1", "선택 취소·닫기 / 단축키 보기"),
                                ] {
                                    ui.label(RichText::new(keys).color(ACCENT));
                                    ui.label(hint);
                                    ui.end_row();
                                }
                            });
                    });
            });
            if modal.should_close() || escape(ctx) {
                self.workspace.help = false;
            }
        }
    }
}
