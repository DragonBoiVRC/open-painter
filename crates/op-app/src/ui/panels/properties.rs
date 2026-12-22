//! "Properties - Layer": name, blending, fill values, mask and generator of the selected layer.

use crate::{builtin_kinds, App, GenAction, Target};
use op_core::{AnchorChannel, AnchorSource, BlendMode, Filter, Generator, Mask, NodeKind};

impl App {
    pub(crate) fn properties_panel(&mut self, ui: &mut egui::Ui) {
        let Some(id) = self.selected.filter(|id| self.doc.find(*id).is_some()) else {
            ui.label(egui::RichText::new("Select a layer to edit its properties.").color(crate::ui::theme::text_dim()));
            return;
        };
        // Property widgets edit the document in place; the gesture is committed to
        // history once the pointer is released so a slider drag is a single undo step.
        let snapshot = self.doc.clone();
        let anchors = self.doc.anchor_names();
        let mut changed = false;
        let mut mask_action = None;
        let mut gen_action: Option<GenAction> = None;
        let mut pick_id = false;
        if let Some(node) = self.doc.find_mut(id) {
            changed |= ui.text_edit_singleline(&mut node.name).changed();
            egui::ComboBox::from_id_salt("blend").selected_text(node.blend.name()).show_ui(ui, |ui| {
                for m in BlendMode::ALL {
                    changed |= ui.selectable_value(&mut node.blend, m, m.name()).changed();
                }
            });
            changed |= ui.add(egui::Slider::new(&mut node.opacity, 0.0..=1.0).text("Opacity")).changed();
            changed |= ui
                .add(egui::Slider::new(&mut node.pattern_scale, 0.1..=10.0).logarithmic(true).text("Pattern scale"))
                .on_hover_text("Density of generated patterns (weave, noise) in this layer's mask and everything inside it. Higher is finer.")
                .changed();

            egui::CollapsingHeader::new("Colour adjustment").id_salt("colour_adjust").default_open(!node.adjust.is_identity()).show(ui, |ui| {
                changed |= super::slider_row(ui, "Hue", &mut node.adjust.hue, -180.0..=180.0).changed();
                changed |= super::slider_row(ui, "Saturation", &mut node.adjust.saturation, 0.0..=2.0).changed();
                changed |= super::slider_row(ui, "Brightness", &mut node.adjust.brightness, -1.0..=1.0).changed();
                changed |= super::slider_row(ui, "Contrast", &mut node.adjust.contrast, 0.0..=2.0).changed();
                if ui.add_enabled(!node.adjust.is_identity(), egui::Button::new("Reset")).clicked() {
                    node.adjust = Default::default();
                    changed = true;
                }
            });

            let is_fill = matches!(node.kind, NodeKind::Fill(_));
            egui::CollapsingHeader::new("Channels").id_salt("layer_channels").default_open(!node.channels.is_default()).show(ui, |ui| {
                let layer_blend = node.blend;
                let rows: [(&str, &mut op_core::ChannelMix, bool); 7] = [
                    ("Base color", &mut node.channels.base, true),
                    ("Metallic", &mut node.channels.metallic, true),
                    ("Roughness", &mut node.channels.roughness, true),
                    ("Height", &mut node.channels.height, true),
                    ("Emissive", &mut node.channels.emissive, true),
                    ("Opacity", &mut node.channels.opacity, true),
                    ("Normal", &mut node.channels.normal, false),
                ];
                for (i, (label, mix, has_blend)) in rows.into_iter().enumerate() {
                    if i == 6 && !is_fill {
                        break;
                    }
                    ui.push_id(i, |ui| {
                        ui.horizontal(|ui| {
                            changed |= ui.checkbox(&mut mix.enabled, label).changed();
                            if has_blend {
                                let shown = mix.blend.map(|b| b.name()).unwrap_or("Layer");
                                egui::ComboBox::from_id_salt("chan_blend").selected_text(shown).width(90.0).show_ui(ui, |ui| {
                                    changed |= ui.selectable_value(&mut mix.blend, None, format!("Layer ({})", layer_blend.name())).changed();
                                    for m in BlendMode::ALL {
                                        changed |= ui.selectable_value(&mut mix.blend, Some(m), m.name()).changed();
                                    }
                                });
                            }
                            changed |= ui.add(egui::Slider::new(&mut mix.opacity, 0.0..=1.0).show_value(true)).changed();
                        });
                    });
                }
                if ui.add_enabled(!node.channels.is_default(), egui::Button::new("Reset")).clicked() {
                    node.channels = Default::default();
                    changed = true;
                }
                super::hint(ui, "Each channel can be switched off, blended differently from the layer, or made more transparent.");
            });

            ui.horizontal(|ui| {
                ui.label("Anchor");
                let mut name = node.anchor.clone().unwrap_or_default();
                let edit = ui.add(egui::TextEdit::singleline(&mut name).hint_text("name to record the stack as").desired_width(150.0));
                if edit.on_hover_text("Records the stack up to and including this layer, so masks on layers above it can react to it (Mask > Follows anchor).").changed() {
                    node.anchor = Some(name.chars().take(op_core::MAX_ANCHOR_NAME).collect()).filter(|n: &String| !n.trim().is_empty());
                    changed = true;
                }
            });
            if !is_fill {
                egui::CollapsingHeader::new("Filters").id_salt("layer_filters").default_open(!node.filters.is_empty()).show(ui, |ui| {
                    changed |= filters_ui(ui, &mut node.filters);
                });
            }

            if let NodeKind::Fill(f) = &mut node.kind {
                ui.add_space(4.0);
                changed |= super::fill::fill_controls(ui, f, &self.assets, &self.tex_thumbs);
                if f.projection == op_core::Projection::Decal {
                    ui.add_space(2.0);
                    ui.label(egui::RichText::new("DECAL").size(11.0).strong().color(crate::ui::theme::text_dim()));
                    changed |= crate::decal::decal_controls(ui, &mut f.decal);
                    let armed = self.decal_place == Some(node.id);
                    if ui.selectable_label(armed, "Place on model: click the surface").clicked() {
                        self.decal_place = (!armed).then_some(node.id);
                    }
                    super::hint(ui, "Click the model to put the picture there, facing out of the surface; Width, Height and Turn size it. It shows on surfaces facing the frame within Depth, and needs the Position and World space normal maps baked.");
                }
            }

            ui.separator();
            match &mut node.mask {
                None => {
                    ui.horizontal(|ui| {
                        if ui.button("Add mask (reveal all)").clicked() {
                            mask_action = Some(Some(true));
                        }
                        if ui.button("Add mask (hide all)").clicked() {
                            mask_action = Some(Some(false));
                        }
                    });
                    egui::ComboBox::from_id_salt("gen_new").selected_text("Add generated mask...").show_ui(ui, |ui| {
                        for k in builtin_kinds() {
                            if ui.selectable_label(false, op_proc::label(&k)).clicked() {
                                gen_action = Some(GenAction::NewMask(Generator::new(k)));
                            }
                        }
                        for c in &self.custom_generators {
                            if ui.selectable_label(false, op_proc::label(&c.kind)).clicked() {
                                gen_action = Some(GenAction::NewMask(c.clone()));
                            }
                        }
                    });
                }
                Some(m) => {
                    ui.horizontal(|ui| {
                        changed |= ui.checkbox(&mut m.enabled, "Mask enabled").changed();
                        if ui.button("Delete mask").clicked() {
                            mask_action = Some(None);
                        }
                    });
                    egui::CollapsingHeader::new("Mask levels").id_salt("mask_levels").default_open(!m.adjust.is_identity()).show(ui, |ui| {
                        changed |= super::slider_row(ui, "Black", &mut m.adjust.black, 0.0..=1.0).changed();
                        changed |= super::slider_row(ui, "White", &mut m.adjust.white, 0.0..=1.0).changed();
                        changed |= super::slider_row(ui, "Gamma", &mut m.adjust.gamma, 0.2..=5.0).changed();
                        ui.horizontal(|ui| {
                            changed |= ui.checkbox(&mut m.adjust.invert, "Invert").changed();
                            if ui.add_enabled(!m.adjust.is_identity(), egui::Button::new("Reset")).clicked() {
                                m.adjust = Default::default();
                                changed = true;
                            }
                        });
                    });
                    if m.generator.is_none() {
                        let current = m.anchor.as_ref().map(|a| a.name.clone());
                        ui.horizontal(|ui| {
                            ui.label("Follows anchor");
                            egui::ComboBox::from_id_salt("mask_anchor").selected_text(current.clone().unwrap_or_else(|| "None (painted)".into())).show_ui(ui, |ui| {
                                if ui.selectable_label(current.is_none(), "None (painted)").clicked() && current.is_some() {
                                    m.anchor = None;
                                    changed = true;
                                }
                                for n in &anchors {
                                    if ui.selectable_label(current.as_deref() == Some(n.as_str()), n).clicked() && current.as_deref() != Some(n.as_str()) {
                                        let channel = m.anchor.as_ref().map_or(AnchorChannel::default(), |a| a.channel);
                                        m.anchor = Some(AnchorSource { name: n.clone(), channel });
                                        changed = true;
                                    }
                                }
                            });
                        });
                        if let Some(a) = &mut m.anchor {
                            ui.horizontal(|ui| {
                                ui.label("Channel");
                                egui::ComboBox::from_id_salt("mask_anchor_channel").selected_text(a.channel.label()).show_ui(ui, |ui| {
                                    for c in AnchorChannel::ALL {
                                        changed |= ui.selectable_value(&mut a.channel, c, c.label()).changed();
                                    }
                                });
                            });
                            if !anchors.contains(&a.name) || m.anchor.as_ref().is_some_and(|a| !anchors.contains(&a.name)) {
                                super::hint(ui, "No layer below records this anchor (the mask is fully white until one does).");
                            }
                            super::hint(ui, "The mask follows the anchored layers' result and is not painted. Switching back to Painted keeps what it last showed.");
                        }
                    }
                    match &mut m.generator {
                        Some(gen) => {
                            ui.label("Generated from the baked maps:");
                            egui::ComboBox::from_id_salt("gen_kind").selected_text(op_proc::label(&gen.kind)).show_ui(ui, |ui| {
                                for k in builtin_kinds() {
                                    if ui.selectable_label(gen.kind == k, op_proc::label(&k)).clicked() && gen.kind != k {
                                        gen.kind = k;
                                        gen.params.clear();
                                        changed = true;
                                    }
                                }
                                for c in &self.custom_generators {
                                    if ui.selectable_label(gen.kind == c.kind, op_proc::label(&c.kind)).clicked() && gen.kind != c.kind {
                                        gen.kind = c.kind.clone();
                                        gen.params.clear();
                                        changed = true;
                                    }
                                }
                            });
                            for spec in op_proc::param_specs(&gen.kind) {
                                let mut v = op_proc::value(gen, spec.key);
                                let mut slider = egui::Slider::new(&mut v, spec.min..=spec.max).text(spec.label);
                                if spec.integer {
                                    slider = slider.step_by(1.0);
                                }
                                if ui.add(slider).changed() {
                                    gen.params.insert(spec.key.to_string(), v);
                                    changed = true;
                                }
                            }
                            if gen.kind == op_core::GeneratorKind::ColorSelect {
                                if ui.button("Pick the piece from the model").on_hover_text("Then click the model: its ID colour is used").clicked() {
                                    pick_id = true;
                                }
                            }
                            changed |= ui.checkbox(&mut gen.invert, "Invert").changed();
                            let missing: Vec<&str> = op_proc::required_maps(&gen.kind)
                                .into_iter()
                                .filter(|m| !self.baked0().contains_key(m))
                                .map(|m| m.label())
                                .collect();
                            if !missing.is_empty() {
                                ui.colored_label(
                                    egui::Color32::YELLOW,
                                    format!("Not baked yet: {}. Use Bake... to create them.", missing.join(", ")),
                                );
                            }
                            if self.procs.iter().any(|p| p.scheduler.is_busy(id)) {
                                ui.label("Generating...");
                            }
                            if let Some(info) = self.procs.iter().find_map(|p| p.info.get(&id)) {
                                for w in &info.warnings {
                                    ui.small(w);
                                }
                                if let Some(e) = &info.error {
                                    ui.colored_label(egui::Color32::LIGHT_RED, format!("Generation failed: {e}"));
                                }
                            }
                            if ui.button("Freeze (make paintable)").clicked() {
                                gen_action = Some(GenAction::Freeze);
                            }
                        }
                        None => {
                            egui::ComboBox::from_id_salt("gen_replace").selected_text("Replace with generated...").show_ui(ui, |ui| {
                                for k in builtin_kinds() {
                                    if ui.selectable_label(false, op_proc::label(&k)).clicked() {
                                        gen_action = Some(GenAction::Replace(Generator::new(k)));
                                    }
                                }
                                for c in &self.custom_generators {
                                    if ui.selectable_label(false, op_proc::label(&c.kind)).clicked() {
                                        gen_action = Some(GenAction::Replace(c.clone()));
                                    }
                                }
                            });
                            ui.small("Replacing is undoable: Ctrl+Z restores the painted mask.");
                        }
                    }
                }
            }
        }
        if changed && self.gesture_before.is_none() {
            self.gesture_before = Some(snapshot.clone());
        }
        if pick_id {
            self.pick_id_for = Some(id);
            self.status = "Click the model to choose the piece (Esc to cancel).".into();
        }
        if let Some(action) = gen_action {
            self.apply_gen_action(id, action);
        }
        if let Some(action) = mask_action {
            self.edit(|d| {
                if let Some(n) = d.find_mut(id) {
                    n.mask = action.map(Mask::new);
                }
            });
            if action.is_none() && self.target == Target::Mask {
                self.target = Target::Content;
            }
        }

        ui.separator();
        ui.label("Paint on:");
        ui.horizontal(|ui| {
            let mut t = self.effective_target();
            // A masked group or fill layer has no paint: only its mask can be painted.
            let no_paint = self.target == Target::Content && t == Target::Mask;
            let content = ui.add_enabled(!no_paint, egui::RadioButton::new(t == Target::Content, "Layer content")).on_disabled_hover_text("Groups and fill layers hold no paint: paint their mask");
            if content.clicked() {
                t = Target::Content;
            }
            if ui.radio_value(&mut t, Target::Mask, "Mask").changed() | content.clicked() {
                self.target = t;
            }
        });
        if self.effective_target() == Target::Mask {
            let mut v = self.mask_paint_value(false);
            ui.horizontal(|ui| {
                if ui
                    .add(egui::Slider::new(&mut v, 0.0..=1.0).text("Mask value"))
                    .on_hover_text("What mask strokes write: 1 reveals the layer, 0 hides it. The Erase tool puts the mask back to how it started.")
                    .changed()
                {
                    self.mask_value = Some(v);
                }
                if ui.add_enabled(self.mask_value.is_some(), egui::Button::new("Auto")).on_hover_text("Hide on a white mask, reveal on a black one").clicked() {
                    self.mask_value = None;
                }
            });
        }
        if let Err(msg) = self.paint_target() {
            ui.small(msg);
        }
    }
}

/// The filter list of a paint layer or group: each filter's settings, with reorder and remove buttons,
/// and a menu to add more. Returns true if anything changed.
fn filters_ui(ui: &mut egui::Ui, filters: &mut Vec<Filter>) -> bool {
    let mut changed = false;
    let mut remove = None;
    let mut swap = None;
    let count = filters.len();
    for (i, f) in filters.iter_mut().enumerate() {
        ui.push_id(i, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(f.name()).strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("x").on_hover_text("Remove this filter").clicked() {
                        remove = Some(i);
                    }
                    if ui.add_enabled(i + 1 < count, egui::Button::new("v").small()).on_hover_text("Run later").clicked() {
                        swap = Some((i, i + 1));
                    }
                    if ui.add_enabled(i > 0, egui::Button::new("^").small()).on_hover_text("Run earlier").clicked() {
                        swap = Some((i - 1, i));
                    }
                });
            });
            match f {
                Filter::Blur { radius } => changed |= super::slider_row(ui, "Radius", radius, 0.0..=64.0).changed(),
                Filter::Sharpen { amount, radius } => {
                    changed |= super::slider_row(ui, "Amount", amount, 0.0..=4.0).changed();
                    changed |= super::slider_row(ui, "Radius", radius, 0.5..=32.0).changed();
                }
                Filter::Invert => {
                    super::hint(ui, "Flips colours and values (1 - x) where the layer has paint.");
                }
                Filter::Levels { black, white, gamma } => {
                    changed |= super::slider_row(ui, "Black", black, 0.0..=1.0).changed();
                    changed |= super::slider_row(ui, "White", white, 0.0..=1.0).changed();
                    changed |= super::slider_row(ui, "Gamma", gamma, 0.2..=5.0).changed();
                }
                Filter::DirectionalBlur { radius, angle } => {
                    changed |= super::slider_row(ui, "Radius", radius, 0.0..=64.0).changed();
                    changed |= super::slider_row(ui, "Angle", angle, -180.0..=180.0).changed();
                }
                Filter::Warp { amount, scale } => {
                    changed |= super::slider_row(ui, "Amount", amount, 0.0..=64.0).changed();
                    changed |= super::slider_row(ui, "Scale", scale, 0.5..=32.0).changed();
                }
                Filter::Threshold { position, softness } => {
                    changed |= super::slider_row(ui, "Position", position, 0.0..=1.0).changed();
                    changed |= super::slider_row(ui, "Softness", softness, 0.0..=1.0).changed();
                }
                Filter::Pixelate { size } => changed |= super::slider_row(ui, "Block size", size, 1.0..=128.0).changed(),
                Filter::HueSaturation { hue, saturation, brightness } => {
                    changed |= super::slider_row(ui, "Hue", hue, -180.0..=180.0).changed();
                    changed |= super::slider_row(ui, "Saturation", saturation, 0.0..=2.0).changed();
                    changed |= super::slider_row(ui, "Brightness", brightness, 0.0..=2.0).changed();
                }
                Filter::Posterize { steps } => changed |= super::slider_row(ui, "Levels", steps, 2.0..=32.0).changed(),
                Filter::BrightnessContrast { brightness, contrast } => {
                    changed |= super::slider_row(ui, "Brightness", brightness, -1.0..=1.0).changed();
                    changed |= super::slider_row(ui, "Contrast", contrast, 0.0..=3.0).changed();
                }
                Filter::Grayscale { amount } => changed |= super::slider_row(ui, "Amount", amount, 0.0..=1.0).changed(),
                Filter::EdgeDetect { strength } => changed |= super::slider_row(ui, "Strength", strength, 0.0..=8.0).changed(),
                Filter::GradientMap { low, mid, high } => {
                    ui.horizontal(|ui| {
                        ui.label("Dark, middle, light");
                        for c in [low, mid, high] {
                            changed |= ui.color_edit_button_rgb(c).changed();
                        }
                    });
                }
                Filter::ColorBalance { red, green, blue } => {
                    changed |= super::slider_row(ui, "Red", red, -1.0..=1.0).changed();
                    changed |= super::slider_row(ui, "Green", green, -1.0..=1.0).changed();
                    changed |= super::slider_row(ui, "Blue", blue, -1.0..=1.0).changed();
                }
                Filter::Clamp { min, max } => {
                    changed |= super::slider_row(ui, "Min", min, 0.0..=1.0).changed();
                    changed |= super::slider_row(ui, "Max", max, 0.0..=1.0).changed();
                }
                Filter::ReplaceColor { from, to, tolerance } => {
                    ui.horizontal(|ui| {
                        ui.label("From");
                        changed |= ui.color_edit_button_rgb(from).changed();
                        ui.label("to");
                        changed |= ui.color_edit_button_rgb(to).changed();
                    });
                    changed |= super::slider_row(ui, "Tolerance", tolerance, 0.0..=1.5).changed();
                }
                Filter::HighPass { radius } => changed |= super::slider_row(ui, "Radius", radius, 0.5..=64.0).changed(),
                Filter::Glow { radius, intensity } => {
                    changed |= super::slider_row(ui, "Radius", radius, 0.0..=64.0).changed();
                    changed |= super::slider_row(ui, "Intensity", intensity, 0.0..=4.0).changed();
                }
                Filter::Bevel { radius } => changed |= super::slider_row(ui, "Width", radius, 0.0..=64.0).changed(),
                Filter::SlopeBlur { radius, scale } => {
                    changed |= super::slider_row(ui, "Radius", radius, 0.0..=64.0).changed();
                    changed |= super::slider_row(ui, "Scale", scale, 0.5..=32.0).changed();
                }
                Filter::DirectionalWarp { amount, angle, scale } => {
                    changed |= super::slider_row(ui, "Amount", amount, 0.0..=64.0).changed();
                    changed |= super::slider_row(ui, "Angle", angle, -180.0..=180.0).changed();
                    changed |= super::slider_row(ui, "Scale", scale, 0.5..=32.0).changed();
                }
            }
            ui.separator();
        });
    }
    if let Some(i) = remove {
        filters.remove(i);
        changed = true;
    }
    if let Some((a, b)) = swap {
        filters.swap(a, b);
        changed = true;
    }
    egui::ComboBox::from_id_salt("filter_add").selected_text("Add filter...").show_ui(ui, |ui| {
        for f in Filter::defaults() {
            if ui.selectable_label(false, f.name()).clicked() {
                filters.push(f);
                changed = true;
            }
        }
    });
    if filters.is_empty() {
        super::hint(ui, "Filters reshape what this layer puts down before it is blended. They never change the paint itself.");
    }
    changed
}
