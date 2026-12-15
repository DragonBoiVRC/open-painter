//! The "Keyboard shortcuts" window: see and change the keys.

use crate::{files, keys, App};

impl App {
    pub(crate) fn shortcuts_window(&mut self, ctx: &egui::Context) {
        if !self.show_shortcuts {
            self.rebinding = None;
            return;
        }
        if let Some(action) = self.rebinding {
            let pressed = ctx.input(|i| {
                i.events.iter().find_map(|e| match e {
                    egui::Event::Key { key, pressed: true, modifiers, .. } => Some((*modifiers, *key)),
                    _ => None,
                })
            });
            if let Some((mods, key)) = pressed {
                self.rebinding = None;
                if key != egui::Key::Escape {
                    let taken = self.bindings.set(action, &keys::format(mods, key));
                    if !taken.is_empty() {
                        self.status = format!("That key was taken from: {}.", taken.join(", "));
                    }
                    self.save_shortcuts();
                }
            }
        }
        let mut open = true;
        egui::Window::new("Keyboard shortcuts").open(&mut open).collapsible(false).show(ctx, |ui| {
            ui.label("Click a key to change it, then press the new one (Esc keeps the old one).");
            egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                egui::Grid::new("shortcut_grid").num_columns(2).spacing([24.0, 2.0]).show(ui, |ui| {
                    for &(action, label, defaults) in keys::ACTIONS {
                        let keys = self.bindings.keys(label, defaults);
                        let text = if self.rebinding == Some(action) {
                            "press a key...".to_string()
                        } else if keys.is_empty() {
                            "none".to_string()
                        } else {
                            keys.join("  or  ")
                        };
                        ui.label(label);
                        if ui.button(text).clicked() {
                            self.rebinding = Some(action);
                        }
                        ui.end_row();
                    }
                });
                ui.separator();
                egui::Grid::new("mouse_grid").num_columns(2).spacing([24.0, 4.0]).show(ui, |ui| {
                    for (keys, what) in [
                        ("Alt + left drag", "orbit"),
                        ("Middle drag", "pan"),
                        ("Alt + right drag, scroll", "zoom"),
                        ("Ctrl + right drag", "brush size and hardness"),
                        ("Shift + click", "paint a straight line from the last stroke"),
                        ("Ctrl + click", "pick the texture set under the cursor, or set the clone source"),
                        ("I / Shift+I", "pick the colour / every channel under the cursor"),
                        ("Ctrl+C / Ctrl+V", "copy / paste layers"),
                        ("Ctrl / Shift + click a layer", "pick several layers"),
                        ("Alt + click a layer's eye", "show that layer alone"),
                    ] {
                        ui.label(egui::RichText::new(keys).strong());
                        ui.label(what);
                        ui.end_row();
                    }
                });
            });
            if ui.button("Reset all keys").clicked() {
                self.bindings.reset();
                self.save_shortcuts();
            }
        });
        self.show_shortcuts = open;
    }

    fn save_shortcuts(&mut self) {
        let path = files::shortcuts_path();
        let saved = std::fs::create_dir_all(files::data_dir()).and_then(|()| std::fs::write(path, self.bindings.to_json()));
        if let Err(e) = saved {
            self.status = format!("Could not save the shortcuts: {e}");
        }
    }
}
