//! The file bar and the dialogs it opens.

use crate::*;

impl App {
    pub(crate) fn default_save_path(&self) -> String {
        match &self.project_path {
            Some(p) => p.display().to_string(),
            None => std::env::current_dir()
                .unwrap_or_default()
                .join(format!("untitled.{}", op_project::EXTENSION))
                .display()
                .to_string(),
        }
    }

    /// Write the 3D view as it is now to a PNG next to the project (or in `export/`).
    pub(crate) fn save_viewport_image(&mut self) {
        let shot = {
            let renderer = self.render_state.renderer.read();
            renderer.callback_resources.get::<ViewportGpu>().and_then(|g| g.screenshot(&self.render_state.device, &self.render_state.queue))
        };
        let Some((w, h, mut rgba)) = shot else {
            self.status = "Nothing to save yet: the 3D view has not been drawn.".into();
            return;
        };
        // The picture is opaque whatever the framebuffer's alpha says.
        for px in rgba.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        let png = match op_image::encode_png(w, h, &rgba) {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("Could not make the image: {e}");
                return;
            }
        };
        let dir = self.default_export_dir();
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let path = dir.join(format!("{}_view_{stamp}.png", self.project_name()));
        match std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&path, png)) {
            Ok(()) => self.status = format!("Saved the view to {}", path.display()),
            Err(e) => self.status = format!("Could not save the view: {e}"),
        }
    }

    pub(crate) fn default_export_dir(&self) -> PathBuf {
        match self.project_path.as_ref().and_then(|p| p.parent()) {
            Some(d) => d.join("export"),
            None => std::env::current_dir().unwrap_or_default().join("export"),
        }
    }

    pub(crate) fn dialogs(&mut self, ctx: &egui::Context) {
        self.render_window(ctx);
        if self.start_window {
            let mut close = false;
            let mut open_dialog = false;
            let mut open_recent = None;
            egui::Window::new("open-painter").collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
                ui.set_min_width(320.0);
                ui.label("Paint PBR textures straight onto a model.");
                ui.add_space(6.0);
                if ui.button("Open a model or project...").clicked() {
                    open_dialog = true;
                }
                if ui.button("Start with the sample sphere").clicked() {
                    close = true;
                }
                let recent: Vec<PathBuf> = self.recent.iter().filter(|p| p.exists()).take(6).cloned().collect();
                if !recent.is_empty() {
                    ui.add_space(6.0);
                    ui.label(egui::RichText::new("RECENT").size(11.0).strong().color(ui::theme::text_dim()));
                    for p in recent {
                        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                        if ui.button(name).on_hover_text(p.display().to_string()).clicked() {
                            open_recent = Some(p);
                        }
                    }
                }
                ui.add_space(6.0);
                ui.checkbox(&mut self.show_start_pref, "Show this when the program starts");
            });
            if open_dialog {
                self.dialog = Some(PathDialog { save: false, path: String::new() });
                close = true;
            }
            if let Some(p) = open_recent {
                self.request(Pending::Open(p), ctx);
                close = true;
            }
            if close {
                self.start_window = false;
            }
        }
        self.shortcuts_window(ctx);
        if let Some(mut d) = self.dialog.take() {
            let mut keep = true;
            let mut accepted = false;
            let mut browse = false;
            let busy = self.picker.is_some();
            egui::Window::new(if d.save { "Save project as" } else { "Open project or model" })
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.label("Path:");
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut d.path).desired_width(360.0));
                        browse = picker::browse_button(ui, busy);
                    });
                    if d.save && Path::new(&d.path).exists() {
                        ui.colored_label(egui::Color32::YELLOW, "This file exists and will be replaced.");
                    }
                    ui.horizontal(|ui| {
                        if ui.button(if d.save { "Save" } else { "Open" }).clicked() {
                            accepted = true;
                        }
                        if ui.button("Cancel").clicked() {
                            keep = false;
                        }
                    });
                });
            if browse {
                let field = if d.save { picker::Field::SavePath } else { picker::Field::OpenPath };
                self.browse(field, &d.path);
            }
            if accepted && !d.path.trim().is_empty() {
                let path = PathBuf::from(d.path.trim());
                if d.save {
                    self.todo.push(Todo::Save(path));
                    ctx.request_repaint();
                } else {
                    self.request(Pending::Open(path), ctx);
                }
            } else if keep && !accepted {
                self.dialog = Some(d);
            } else if !keep {
                self.after_save = None;
            }
        }

        if let Some(mut d) = self.new_project_dialog.take() {
            let (mut create, mut cancel, mut browse) = (false, false, false);
            let busy = self.picker.is_some();
            egui::Window::new("New project").collapsible(false).resizable(false).show(ctx, |ui| {
                ui.set_width(520.0);
                ui.add_space(4.0);
                ui.label(egui::RichText::new("BASIC SETTINGS").strong().size(14.0).color(ui::theme::text_strong()));
                ui.add_space(6.0);
                egui::Grid::new("new_project_basic").num_columns(2).min_col_width(180.0).spacing([16.0, 10.0]).show(ui, |ui| {
                    ui.label("3D mesh");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        browse = picker::browse_button(ui, busy);
                        let name = Path::new(&d.mesh).file_name().map(|n| n.to_string_lossy().into_owned());
                        ui.label(egui::RichText::new(name.as_deref().unwrap_or("No file selected")).italics().strong());
                    });
                    ui.end_row();
                    ui.label("Document resolution (px)");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        egui::ComboBox::from_id_salt("new_project_size").width(150.0).selected_text(format!("{0} x {0}", d.size)).show_ui(ui, |ui| {
                            for s in TEXTURE_SIZES {
                                ui.selectable_value(&mut d.size, s, format!("{s} x {s}"));
                            }
                        });
                    });
                    ui.end_row();
                });
                ui.add_space(12.0);
                egui::CollapsingHeader::new(egui::RichText::new("ADVANCED SETTINGS").strong().size(14.0).color(ui::theme::text_strong()))
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new("UV Tile settings (UDIMs)").strong());
                        ui.checkbox(&mut d.udim, "Use UV Tile workflow");
                    });
                ui.add_space(14.0);
                ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), 28.0), egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let size = egui::vec2(96.0, 28.0);
                    let ready = !d.mesh.trim().is_empty();
                    let button = egui::Button::new(egui::RichText::new("Create").strong()).min_size(size).fill(if ready { ui::theme::accent_dim() } else { ui::theme::control() });
                    create = ui.add_enabled(ready, button).clicked();
                    cancel = ui.add(egui::Button::new("Cancel").min_size(size)).clicked();
                });
                ui.add_space(4.0);
            });
            if browse {
                self.browse(picker::Field::NewMesh, &d.mesh);
            }
            if create {
                let old_udim = std::mem::replace(&mut self.udim, d.udim);
                self.tex_size = d.size;
                if !self.load_mesh_file(Path::new(d.mesh.trim())) {
                    self.udim = old_udim;
                    self.new_project_dialog = Some(d);
                }
            } else if !cancel {
                self.new_project_dialog = Some(d);
            }
        }

        if let Some(action) = self.confirm.clone() {
            let what = match action {
                Pending::Quit => "quit",
                Pending::New => "start a new project",
                Pending::Udim(_) => "change the UV tile setting, which restarts the texture sets",
                _ => "open another file",
            };
            egui::Window::new("Unsaved changes").collapsible(false).resizable(false).show(ctx, |ui| {
                ui.label(format!("The project has unsaved changes. Save before you {what}?"));
                ui.horizontal(|ui| {
                    if ui.button("Save").clicked() {
                        self.confirm = None;
                        self.after_save = Some(action.clone());
                        match self.project_path.clone() {
                            Some(p) => {
                                self.todo.push(Todo::Save(p));
                                ctx.request_repaint();
                            }
                            None => self.dialog = Some(PathDialog { save: true, path: self.default_save_path() }),
                        }
                    }
                    if ui.button("Discard changes").clicked() {
                        self.confirm = None;
                        self.modified = false;
                        self.perform(action.clone(), ctx);
                    }
                    if ui.button("Cancel").clicked() {
                        self.confirm = None;
                    }
                });
            });
        }

        self.export_window(ctx);
    }
}
