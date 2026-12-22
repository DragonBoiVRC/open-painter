//! "Layers": the layer stack as rows with visibility, thumbnails, name and blend summary, plus the
//! toolbar, context menu, in-place rename and drag-and-drop reordering.

use super::layer_dnd::{self, Drop, Indicator, Row};
use super::shelf::Asset;
use crate::ui::theme;
use crate::{App, PaintOp};
use egui_phosphor::regular as ph;
use op_core::{Document, FillParams, Mask, Node, NodeId, NodeKind};

const ROW_HEIGHT: f32 = 38.0;
const INDENT: f32 = 14.0;
const THUMB: f32 = 28.0;

/// Everything a row can ask for; applied after the list is drawn so drawing never edits the document.
enum LayerAct {
    Select(NodeId),
    /// Select a layer and choose whether the brush paints its content or its mask.
    SelectTarget(NodeId, crate::Target),
    Toggle(NodeId),
    Range(NodeId),
    Solo(NodeId),
    Copy(NodeId),
    Paste,
    CopyMask(NodeId),
    PasteMask(NodeId),
    Tag(NodeId, u8),
    Visible(NodeId, bool),
    ToggleFold(NodeId),
    BeginRename(NodeId),
    CommitRename(NodeId, String),
    CancelRename,
    Duplicate(NodeId),
    Delete(NodeId),
    Wrap(NodeId),
    MoveUp(NodeId),
    MoveDown(NodeId),
    AddMask(NodeId, bool),
    RemoveMask(NodeId),
    Drop(NodeId, Drop),
}

/// Keyboard commands that act on the selected layer.
#[derive(Clone, Copy)]
pub enum LayerCmd {
    Duplicate,
    Group,
    Delete,
    Rename,
}

impl App {
    pub(crate) fn layer_command(&mut self, cmd: LayerCmd) {
        let Some(id) = self.selected.filter(|id| self.doc.find(*id).is_some()) else { return };
        self.apply_layer_act(match cmd {
            LayerCmd::Duplicate => LayerAct::Duplicate(id),
            LayerCmd::Group => LayerAct::Wrap(id),
            LayerCmd::Delete => LayerAct::Delete(id),
            LayerCmd::Rename => LayerAct::BeginRename(id),
        });
    }

    pub(crate) fn layers_panel(&mut self, ui: &mut egui::Ui) {
        self.layer_toolbar(ui);
        ui.add_space(2.0);

        let mut acts = Vec::new();
        let rows = layer_dnd::rows(&self.doc.nodes, &|id| self.collapsed.contains(&id));
        let dragging: Option<NodeId> = egui::DragAndDrop::payload::<NodeId>(ui.ctx()).map(|p| *p);
        let mut hover_drop: Option<(NodeId, Drop)> = None;
        let mut rects: Vec<(NodeId, egui::Rect)> = Vec::new();
        let asset: Option<Asset> = egui::DragAndDrop::payload::<Asset>(ui.ctx()).map(|a| (*a).clone());

        egui::Frame::NONE
            .fill(theme::list())
            .stroke(egui::Stroke::new(1.0, theme::border()))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                egui::ScrollArea::vertical()
                    .id_salt("layer_list")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if rows.is_empty() {
                            ui.add_space(12.0);
                            ui.vertical_centered(|ui| {
                                super::hint(ui, "No layers yet.");
                                super::hint(ui, "Use the buttons above to add one.");
                            });
                        }
                        for row in &rows {
                            let Some(node) = self.doc.find(row.id) else { continue };
                            let drop = layer_row(
                                ui,
                                &self.doc,
                                self.selected,
                                &self.marked,
                                self.solo,
                                &mut self.renaming,
                                &self.thumbs,
                                &self.tex_thumbs,
                                node,
                                row,
                                dragging,
                                &mut acts,
                                &mut rects,
                            );
                            if let Some(d) = drop {
                                hover_drop = Some((row.id, d));
                            }
                        }
                        // Room below the last row to drop at the very bottom is the "below" half of that row.
                        ui.add_space(24.0);
                    });
            });

        // Draw the drop indicator and resolve the drop when the pointer is released.
        if let (Some(dragged), Some((_, d))) = (dragging, hover_drop) {
            if ui.ctx().input(|i| i.pointer.any_released()) {
                acts.push(LayerAct::Drop(dragged, d));
            }
        }
        if dragging.is_some() && ui.ctx().input(|i| i.pointer.any_released()) {
            egui::DragAndDrop::clear_payload(ui.ctx());
        }

        // A shelf asset dropped on the stack: masks go to the layer under the pointer, materials on top
        // of it.
        if let Some(asset) = asset {
            let pointer = ui.ctx().pointer_hover_pos();
            let over = pointer.and_then(|p| rects.iter().find(|(_, r)| r.contains(p)).map(|(id, r)| (*id, *r)));
            if let Some((_, r)) = over {
                ui.painter()
                    .rect_stroke(r.shrink(1.0), 2.0, egui::Stroke::new(2.0, theme::accent()), egui::StrokeKind::Inside);
            }
            if ui.ctx().input(|i| i.pointer.any_released()) {
                let in_list = pointer.is_some_and(|p| ui.min_rect().contains(p));
                if in_list && !matches!(asset, Asset::Brush(_)) {
                    match (&asset, over) {
                        // A texture dropped on empty space becomes a new fill layer of its own.
                        (Asset::Texture(id), None) => self.use_texture_on_new_layer(id),
                        (_, Some((id, _))) => {
                            self.selected = Some(id);
                            self.use_asset(asset);
                        }
                        (_, None) => self.use_asset(asset),
                    }
                }
                if in_list {
                    egui::DragAndDrop::clear_payload(ui.ctx());
                }
            }
        }

        for a in acts {
            if let LayerAct::Copy(id) = a {
                if !self.marked.contains(&id) {
                    self.marked.clear();
                    self.selected = Some(id);
                }
                self.copy_layers(ui.ctx());
            } else {
                self.apply_layer_act(a);
            }
        }
    }

    /// The layers a command on `id` acts on: all the picked ones if it is among several.
    fn targets(&self, id: NodeId) -> Vec<NodeId> {
        let mut ids: Vec<NodeId> = self.marked.iter().copied().chain(self.selected).collect();
        if !ids.contains(&id) {
            ids = vec![id];
        }
        self.doc.top_level(&ids)
    }

    pub(crate) fn copy_layers(&mut self, ctx: &egui::Context) {
        let Some(id) = self.selected else { return };
        let nodes: Vec<Node> = self.targets(id).into_iter().filter_map(|i| self.doc.extract(i)).collect();
        if nodes.is_empty() {
            return;
        }
        // The system clipboard only reports a paste when it holds text.
        ctx.copy_text(nodes.iter().map(|n| n.name.as_str()).collect::<Vec<_>>().join(", "));
        self.status = format!("Copied {} layer(s).", nodes.len());
        // Read the painted pixels now, while this set's textures are the live ones, so the layers can
        // be pasted into another set.
        self.flush_pending();
        self.flush_gpu();
        let mut picked = self.doc.clone();
        picked.nodes = nodes.clone();
        let blobs = {
            let renderer = self.render_state.renderer.read();
            renderer
                .callback_resources
                .get::<crate::viewport::ViewportGpu>()
                .and_then(|g| g.sets.get(self.active))
                .and_then(|u| u.tiles.first())
                .map(|p| p.capture_blobs(&self.render_state.device, &self.render_state.queue, &picked))
                .unwrap_or_default()
        };
        self.clipboard = Some((self.active, nodes, blobs, self.tex_size));
    }

    pub(crate) fn paste_layers(&mut self) {
        let Some((from, nodes, blobs, size)) = self.clipboard.clone() else { return };
        let before = self.doc.clone();
        let (parent, at) = match self.selected.and_then(|id| self.doc.locate(id)) {
            Some((parent, i)) => (parent, Some(i + 1)),
            None => (None, None),
        };
        let subtree = |d: &Document, ids: &[NodeId]| {
            let mut all = Vec::new();
            for n in ids.iter().filter_map(|i| d.find(*i)) {
                op_core::collect_preorder(n, &mut all);
            }
            all
        };
        let mut old = Vec::new();
        for n in &nodes {
            op_core::collect_preorder(n, &mut old);
        }
        let ids = self.doc.insert_nodes(parent, at, nodes);
        // Paint is laid out on its set's UVs: across sets it lands as-is, which fits sets sharing a UV layout.
        let pairs: Vec<(NodeId, NodeId)> = old.into_iter().zip(subtree(&self.doc, &ids)).collect();
        if from == self.active {
            self.pending.push(PaintOp::CopyLayers(pairs));
        } else if size == self.tex_size {
            let map: std::collections::HashMap<NodeId, NodeId> = pairs.into_iter().collect();
            let moved = blobs.into_iter().filter_map(|b| Some(op_project::TextureBlob { node: *map.get(&b.node)?, ..b })).collect();
            self.pending.push(PaintOp::LoadLayers(moved));
        } else if !blobs.is_empty() {
            self.status = "Pasted the layers, but not their paint: the sets have different resolutions.".into();
        }
        self.selected = ids.last().copied();
        self.marked = ids.into_iter().collect();
        self.record(before);
    }

    fn layer_toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            let sel = self.selected.filter(|id| self.doc.find(*id).is_some());
            if icon_button(ui, ph::PAINT_BRUSH, "Add paint layer", true).clicked() {
                self.add_node("Paint layer", NodeKind::Paint);
            }
            if icon_button(ui, ph::PAINT_BUCKET, "Add fill layer", true).clicked() {
                let fill = FillParams {
                    base: Some([0.5, 0.5, 0.5]),
                    ..Default::default()
                };
                self.add_node("Fill layer", NodeKind::Fill(fill));
            }
            if icon_button(ui, ph::FOLDER_SIMPLE_PLUS, "Add group", true).clicked() {
                self.add_node("Group", NodeKind::Group { children: Vec::new() });
            }
            ui.add_space(6.0);
            let has_mask = sel.and_then(|id| self.doc.find(id)).is_some_and(|n| n.mask.is_some());
            if icon_button(
                ui,
                ph::CIRCLE_HALF,
                "Add white mask (reveals everything)",
                sel.is_some() && !has_mask,
            )
            .clicked()
            {
                if let Some(id) = sel {
                    self.apply_layer_act(LayerAct::AddMask(id, true));
                }
            }
            if icon_button(ui, ph::COPY, "Duplicate layer", sel.is_some()).clicked() {
                if let Some(id) = sel {
                    self.apply_layer_act(LayerAct::Duplicate(id));
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if icon_button(ui, ph::TRASH, "Delete layer", sel.is_some()).clicked() {
                    if let Some(id) = sel {
                        self.apply_layer_act(LayerAct::Delete(id));
                    }
                }
            });
        });
    }
    fn apply_layer_act(&mut self, act: LayerAct) {
        match act {
            LayerAct::Select(id) => {
                self.selected = Some(id);
                self.marked.clear();
                // Don't carry a Mask choice onto a layer that has none.
                if self.target == crate::Target::Mask && self.doc.find(id).is_some_and(|n| n.mask.is_none()) {
                    self.target = crate::Target::Content;
                }
            }
            LayerAct::SelectTarget(id, target) => {
                self.selected = Some(id);
                self.marked.clear();
                self.target = target;
            }
            LayerAct::Toggle(id) => {
                if self.marked.remove(&id) || self.selected == Some(id) {
                    if self.selected == Some(id) {
                        self.selected = self.marked.iter().next().copied();
                    }
                } else {
                    self.marked.extend(self.selected.replace(id));
                }
            }
            LayerAct::Range(id) => {
                let rows = layer_dnd::rows(&self.doc.nodes, &|i| self.collapsed.contains(&i));
                let at = |x: NodeId| rows.iter().position(|r| r.id == x);
                if let (Some(a), Some(b)) = (self.selected.and_then(at), at(id)) {
                    self.marked = rows[a.min(b)..=a.max(b)].iter().map(|r| r.id).collect();
                } else {
                    self.selected = Some(id);
                }
            }
            LayerAct::Solo(id) => {
                self.solo = (self.solo != Some(id)).then_some(id);
                self.status = if self.solo.is_some() { "Showing one layer alone (Alt+click its eye to go back).".into() } else { String::new() };
            }
            // Needs the UI context for the system clipboard, so `layers_panel` handles it.
            LayerAct::Copy(_) => {}
            LayerAct::Paste => self.paste_layers(),
            LayerAct::CopyMask(id) => self.mask_clip = self.doc.find(id).and_then(|n| n.mask.clone()).map(|m| (self.active, id, m)),
            LayerAct::PasteMask(id) => {
                if let Some((set, from, mask)) = self.mask_clip.clone() {
                    if set == self.active {
                        self.pending.push(PaintOp::CopyMask { from, to: id });
                    }
                    self.edit(|d| {
                        if let Some(n) = d.find_mut(id) {
                            n.mask = Some(mask);
                        }
                    });
                }
            }
            LayerAct::Tag(id, tag) => {
                let ids = self.targets(id);
                self.edit(|d| {
                    for id in ids {
                        if let Some(n) = d.find_mut(id) {
                            n.tag = tag;
                        }
                    }
                });
            }
            LayerAct::Visible(id, v) => self.edit(|d| {
                if let Some(n) = d.find_mut(id) {
                    n.visible = v;
                }
            }),
            LayerAct::ToggleFold(id) => {
                if !self.collapsed.remove(&id) {
                    self.collapsed.insert(id);
                }
            }
            LayerAct::BeginRename(id) => {
                if let Some(n) = self.doc.find(id) {
                    self.renaming = Some((id, n.name.clone()));
                    self.selected = Some(id);
                }
            }
            LayerAct::CancelRename => self.renaming = None,
            LayerAct::CommitRename(id, name) => {
                self.renaming = None;
                let name = name.trim().to_string();
                if !name.is_empty() {
                    self.edit(|d| {
                        if let Some(n) = d.find_mut(id) {
                            n.name = name;
                        }
                    });
                }
            }
            LayerAct::Duplicate(id) => {
                let before = self.doc.clone();
                for id in self.targets(id) {
                    if let Some((copy, pairs)) = self.doc.duplicate(id) {
                        self.pending.push(PaintOp::CopyLayers(pairs));
                        self.selected = Some(copy);
                    }
                }
                self.marked.clear();
                self.record(before);
            }
            LayerAct::Delete(id) => {
                let ids = self.targets(id);
                self.edit(|d| {
                    for id in ids {
                        d.remove(id);
                    }
                });
                self.marked.clear();
                self.fix_selection();
            }
            LayerAct::Wrap(id) => {
                let before = self.doc.clone();
                let ids = self.targets(id);
                if let Some(g) = self.doc.group_nodes(&ids) {
                    self.selected = Some(g);
                    self.marked.clear();
                    self.record(before);
                }
            }
            LayerAct::MoveUp(id) => self.edit(|d| {
                d.move_up(id);
            }),
            LayerAct::MoveDown(id) => self.edit(|d| {
                d.move_down(id);
            }),
            LayerAct::AddMask(id, white) => self.edit(|d| {
                if let Some(n) = d.find_mut(id) {
                    if n.mask.is_none() {
                        n.mask = Some(Mask::new(white));
                    }
                }
            }),
            LayerAct::RemoveMask(id) => self.edit(|d| {
                if let Some(n) = d.find_mut(id) {
                    n.mask = None;
                }
            }),
            LayerAct::Drop(id, d) => {
                self.edit(|doc| {
                    doc.move_to(id, d.parent, d.index);
                });
                if let Some(p) = d.parent {
                    self.collapsed.remove(&p);
                }
            }
        }
    }
}

/// Draw one row; returns the drop slot if a layer is being dragged over it.
#[allow(clippy::too_many_arguments)]
fn layer_row(
    ui: &mut egui::Ui,
    doc: &Document,
    selected: Option<NodeId>,
    marked: &std::collections::HashSet<NodeId>,
    solo: Option<NodeId>,
    renaming: &mut Option<(NodeId, String)>,
    thumbs: &std::collections::HashMap<(NodeId, bool), egui::TextureHandle>,
    tex_thumbs: &std::collections::HashMap<String, egui::TextureHandle>,
    node: &Node,
    row: &Row,
    dragging: Option<NodeId>,
    acts: &mut Vec<LayerAct>,
    rects: &mut Vec<(NodeId, egui::Rect)>,
) -> Option<Drop> {
    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, ROW_HEIGHT), egui::Sense::click_and_drag());
    let selected = selected == Some(node.id) || marked.contains(&node.id);
    rects.push((node.id, rect));
    let p = ui.painter_at(rect);

    let fill = if selected {
        theme::accent_dim()
    } else if resp.hovered() {
        theme::control()
    } else {
        theme::panel()
    };
    p.rect_filled(rect.shrink2(egui::vec2(0.0, 0.5)), 0.0, fill);
    if selected {
        p.rect_stroke(
            rect.shrink(0.5),
            0.0,
            egui::Stroke::new(1.0, theme::accent()),
            egui::StrokeKind::Inside,
        );
    }
    if node.tag > 0 {
        let stripe = egui::Rect::from_min_size(rect.left_top() + egui::vec2(0.0, 1.0), egui::vec2(4.0, rect.height() - 2.0));
        p.rect_filled(stripe, 0.0, tag_color(node.tag));
    }
    let dim = !node.visible || solo.is_some_and(|s| !doc.is_within(s, node.id) && !doc.is_within(node.id, s));
    let text = if dim { theme::text_dim() } else { theme::text_strong() };

    // Visibility eye.
    let eye = egui::Rect::from_center_size(egui::pos2(rect.left() + 14.0, rect.center().y), egui::vec2(22.0, 22.0));
    let eye_resp = ui.interact(eye, resp.id.with("eye"), egui::Sense::click());
    p.text(
        eye.center(),
        egui::Align2::CENTER_CENTER,
        if solo == Some(node.id) { ph::EYEGLASSES } else if node.visible { ph::EYE } else { ph::EYE_SLASH },
        egui::FontId::proportional(15.0),
        if node.visible { theme::text() } else { theme::text_dim() },
    );
    if eye_resp.on_hover_text("Show or hide (Alt+click: show this layer alone)").clicked() {
        acts.push(if ui.input(|i| i.modifiers.alt) { LayerAct::Solo(node.id) } else { LayerAct::Visible(node.id, !node.visible) });
    }

    // Fold caret for groups, then the indent.
    let mut x = rect.left() + 30.0 + row.depth as f32 * INDENT;
    if row.is_group {
        let caret = egui::Rect::from_center_size(egui::pos2(x + 6.0, rect.center().y), egui::vec2(16.0, 22.0));
        let caret_resp = ui.interact(caret, resp.id.with("fold"), egui::Sense::click());
        p.text(
            caret.center(),
            egui::Align2::CENTER_CENTER,
            if row.expanded { ph::CARET_DOWN } else { ph::CARET_RIGHT },
            egui::FontId::proportional(12.0),
            theme::text(),
        );
        if caret_resp.clicked() {
            acts.push(LayerAct::ToggleFold(node.id));
        }
    }
    x += 14.0;

    // Thumbnails.
    let thumb = egui::Rect::from_min_size(egui::pos2(x, rect.center().y - THUMB / 2.0), egui::vec2(THUMB, THUMB));
    paint_thumb(&p, thumb, node, dim, thumbs.get(&(node.id, false)), tex_thumbs);
    thumb_clicked(ui, thumb, resp.id.with("content"), "Paint on this layer's content", node, crate::Target::Content, acts);
    x += THUMB + 4.0;
    if let Some(mask) = &node.mask {
        let m = egui::Rect::from_min_size(egui::pos2(x, rect.center().y - THUMB / 2.0), egui::vec2(THUMB, THUMB));
        paint_mask_thumb(&p, m, mask, dim, thumbs.get(&(node.id, true)));
        thumb_clicked(ui, m, resp.id.with("mask"), "Paint on this layer's mask", node, crate::Target::Mask, acts);
        x += THUMB + 4.0;
    }
    x += 4.0;

    // Name (or the rename editor) with the blend summary beneath.
    let right = rect.right() - 8.0 - channel_bars_width(node);
    let text_rect = egui::Rect::from_min_max(
        egui::pos2(x, rect.top() + 3.0),
        egui::pos2(right.max(x + 20.0), rect.bottom() - 3.0),
    );
    let is_renaming = renaming.as_ref().is_some_and(|(id, _)| *id == node.id);
    if is_renaming {
        if let Some((_, draft)) = renaming.as_mut() {
            let edit_rect = egui::Rect::from_min_size(text_rect.min, egui::vec2(text_rect.width(), 20.0));
            let r = ui.put(edit_rect, egui::TextEdit::singleline(draft).desired_width(edit_rect.width()));
            if !r.has_focus() && !r.lost_focus() {
                r.request_focus();
            }
            if r.lost_focus() {
                let escape = ui.ctx().input(|i| i.key_pressed(egui::Key::Escape));
                acts.push(if escape {
                    LayerAct::CancelRename
                } else {
                    LayerAct::CommitRename(node.id, draft.clone())
                });
            }
        }
    } else {
        p.with_clip_rect(text_rect).text(
            text_rect.left_top() + egui::vec2(0.0, 2.0),
            egui::Align2::LEFT_TOP,
            &node.name,
            egui::FontId::proportional(12.5),
            text,
        );
        let summary = format!("{}  {}%", node.blend.name(), (node.opacity * 100.0).round() as i32);
        p.with_clip_rect(text_rect).text(
            text_rect.left_bottom() - egui::vec2(0.0, 2.0),
            egui::Align2::LEFT_BOTTOM,
            summary,
            egui::FontId::proportional(10.5),
            theme::text_dim(),
        );
    }
    paint_channel_bars(&p, rect, node);

    // Interaction.
    if resp.clicked() {
        let m = ui.input(|i| i.modifiers);
        acts.push(if m.command {
            LayerAct::Toggle(node.id)
        } else if m.shift {
            LayerAct::Range(node.id)
        } else {
            LayerAct::Select(node.id)
        });
    }
    if resp.double_clicked() {
        acts.push(LayerAct::BeginRename(node.id));
    }
    if resp.drag_started() {
        egui::DragAndDrop::set_payload(ui.ctx(), node.id);
        acts.push(LayerAct::Select(node.id));
    }
    resp.context_menu(|ui| layer_menu(ui, node, acts));

    // Drag feedback.
    let dragged = dragging?;
    let pos = ui.ctx().pointer_hover_pos()?;
    if !rect.contains(pos) {
        return None;
    }
    let frac = ((pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0);
    let target = layer_dnd::drop_target(&doc, dragged, row, frac);
    let overlay = ui.painter();
    match target {
        Some(t) => {
            let inset = |depth: usize| rect.left() + 8.0 + depth as f32 * INDENT;
            let stroke = egui::Stroke::new(2.0, theme::accent());
            match t.indicator {
                Indicator::Above(d) => {
                    overlay.hline(inset(d)..=rect.right() - 4.0, rect.top() + 1.0, stroke);
                }
                Indicator::Below(d) => {
                    overlay.hline(inset(d)..=rect.right() - 4.0, rect.bottom() - 1.0, stroke);
                }
                Indicator::Into => {
                    overlay.rect_stroke(rect.shrink(1.0), 2.0, stroke, egui::StrokeKind::Inside);
                }
            }
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        }
        None => ui.ctx().set_cursor_icon(egui::CursorIcon::NoDrop),
    }
    target
}

fn layer_menu(ui: &mut egui::Ui, node: &Node, acts: &mut Vec<LayerAct>) {
    let id = node.id;
    let mut item = |ui: &mut egui::Ui, label: &str, act: LayerAct| {
        if ui.button(label).clicked() {
            acts.push(act);
            ui.close();
        }
    };
    item(ui, "Rename", LayerAct::BeginRename(id));
    item(ui, "Duplicate", LayerAct::Duplicate(id));
    item(ui, "Group", LayerAct::Wrap(id));
    item(ui, "Copy", LayerAct::Copy(id));
    item(ui, "Paste above", LayerAct::Paste);
    item(ui, "Show alone / show all", LayerAct::Solo(id));
    ui.separator();
    item(ui, "Move up", LayerAct::MoveUp(id));
    item(ui, "Move down", LayerAct::MoveDown(id));
    ui.separator();
    if node.mask.is_some() {
        item(ui, "Copy mask", LayerAct::CopyMask(id));
        item(ui, "Paste mask", LayerAct::PasteMask(id));
        item(ui, "Remove mask", LayerAct::RemoveMask(id));
    } else {
        item(ui, "Paste mask", LayerAct::PasteMask(id));
        item(ui, "Add white mask", LayerAct::AddMask(id, true));
        item(ui, "Add black mask", LayerAct::AddMask(id, false));
    }
    ui.separator();
    item(ui, "Delete", LayerAct::Delete(id));
    ui.separator();
    ui.horizontal(|ui| {
        for tag in 0..=op_core::COLOR_TAGS {
            let (icon, color) = if tag == 0 { (ph::PROHIBIT, theme::text_dim()) } else { (ph::SQUARE, tag_color(tag)) };
            if ui.button(egui::RichText::new(icon).color(color).background_color(if tag == 0 { egui::Color32::TRANSPARENT } else { color })).on_hover_text("Color tag").clicked() {
                acts.push(LayerAct::Tag(id, tag));
                ui.close();
            }
        }
    });
}

fn tag_color(tag: u8) -> egui::Color32 {
    let [r, g, b] = [[0xd9, 0x4a, 0x4a], [0xe0, 0x8c, 0x3a], [0xd9, 0xc4, 0x3f], [0x58, 0xb3, 0x5c], [0x45, 0x8c, 0xd9], [0x9a, 0x63, 0xd1]][usize::from(tag.clamp(1, op_core::COLOR_TAGS)) - 1];
    egui::Color32::from_rgb(r, g, b)
}

/// A small flat toolbar button.
fn icon_button(ui: &mut egui::Ui, icon: &str, tip: &str, enabled: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(24.0, 22.0), egui::Sense::click());
    let hot = enabled && resp.hovered();
    if hot {
        ui.painter().rect_filled(rect, 3.0, theme::control_hover());
    }
    let color = if !enabled {
        egui::Color32::from_gray(0x6e)
    } else if hot {
        theme::text_strong()
    } else {
        theme::text()
    };
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        icon,
        egui::FontId::proportional(16.0),
        color,
    );
    let resp = resp.on_hover_text(tip);
    if enabled {
        resp
    } else {
        resp.on_hover_cursor(egui::CursorIcon::Default).with_new_rect(egui::Rect::NOTHING)
    }
}

/// Which channels a layer writes, as (label, active): colour, metallic, roughness, then height,
/// emissive, opacity.
fn channels(node: &Node) -> Option<[(&'static str, bool); 6]> {
    match &node.kind {
        NodeKind::Paint => Some([("C", true), ("M", true), ("R", true), ("H", true), ("E", true), ("O", true)]),
        NodeKind::Fill(f) => Some([
            ("C", f.base.is_some() || f.maps.base.is_some()),
            ("M", f.metallic.is_some() || f.maps.metallic.is_some()),
            ("R", f.roughness.is_some() || f.maps.roughness.is_some()),
            ("H", f.height.is_some() || f.maps.height.is_some()),
            ("E", f.emissive.is_some() || f.maps.emissive.is_some()),
            ("O", f.opacity.is_some() || f.maps.opacity.is_some()),
        ]),
        NodeKind::Group { .. } => None,
    }
}

fn channel_bars_width(node: &Node) -> f32 {
    if channels(node).is_some() { 40.0 } else { 0.0 }
}

/// Orange ticks at the right edge: one per channel the layer touches, as in a channel indicator.
fn paint_channel_bars(p: &egui::Painter, rect: egui::Rect, node: &Node) {
    let Some(ch) = channels(node) else { return };
    // Two columns of three: C M R down the left, H E O down the right.
    for (i, (label, on)) in ch.into_iter().enumerate() {
        let (col, row) = (i / 3, i % 3);
        let x = rect.right() - 36.0 + col as f32 * 17.0;
        let y = rect.top() + 5.0 + row as f32 * 9.5;
        let bar = egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(5.0, 7.0));
        p.rect_filled(bar, 1.0, if on { theme::orange() } else { egui::Color32::from_gray(0x44) });
        p.text(
            egui::pos2(x + 8.0, y + 3.5),
            egui::Align2::LEFT_CENTER,
            label,
            egui::FontId::proportional(8.5),
            if on { theme::text() } else { egui::Color32::from_gray(0x7a) },
        );
    }
}

fn checker(p: &egui::Painter, rect: egui::Rect) {
    p.rect_filled(rect, 2.0, egui::Color32::from_gray(0x50));
    let cell = rect.width() / 4.0;
    for ix in 0..4 {
        for iy in 0..4 {
            if (ix + iy) % 2 == 0 {
                let r = egui::Rect::from_min_size(rect.min + egui::vec2(ix as f32 * cell, iy as f32 * cell), egui::vec2(cell, cell));
                p.rect_filled(r, 0.0, egui::Color32::from_gray(0x3a));
            }
        }
    }
}

/// A stand-in preview of what the layer holds: a swatch for fills, a folder for groups, a checker
/// with a brush for paint layers.
fn paint_thumb(
    p: &egui::Painter,
    rect: egui::Rect,
    node: &Node,
    dim: bool,
    image: Option<&egui::TextureHandle>,
    tex_thumbs: &std::collections::HashMap<String, egui::TextureHandle>,
) {
    let fade = |c: egui::Color32| if dim { c.gamma_multiply(0.45) } else { c };
    match &node.kind {
        NodeKind::Fill(f) => {
            // Fill colors are stored as sRGB, so they can be shown as they are.
            let [r, g, b] = f
                .base
                .unwrap_or(op_core::FALLBACK_BASE)
                .map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            p.rect_filled(rect, 2.0, fade(egui::Color32::from_rgb(r, g, b)));
            // A fill with a base colour texture shows that picture.
            if let Some(h) = f.maps.base.as_ref().and_then(|t| tex_thumbs.get(&t.id)) {
                let tint = if dim { egui::Color32::WHITE.gamma_multiply(0.45) } else { egui::Color32::WHITE };
                p.image(h.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), tint);
            } else if f.maps.base.is_none() && !f.maps.is_empty() {
                // Textured, but not the colour: a small mark says there are textures.
                p.text(rect.center(), egui::Align2::CENTER_CENTER, ph::IMAGE, egui::FontId::proportional(14.0), fade(theme::text()));
            }
        }
        NodeKind::Group { .. } => {
            p.rect_filled(rect, 2.0, fade(theme::control()));
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                ph::FOLDER_SIMPLE,
                egui::FontId::proportional(18.0),
                fade(theme::text()),
            );
        }
        NodeKind::Paint if image.is_some() => {
            checker(p, rect);
            let tint = if dim { egui::Color32::WHITE.gamma_multiply(0.45) } else { egui::Color32::WHITE };
            p.image(image.expect("checked").id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), tint);
        }
        NodeKind::Paint => {
            checker(p, rect);
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                ph::PAINT_BRUSH,
                egui::FontId::proportional(16.0),
                fade(theme::text()),
            );
        }
    }
    p.rect_stroke(rect, 2.0, egui::Stroke::new(1.0, theme::border()), egui::StrokeKind::Outside);
}

fn paint_mask_thumb(p: &egui::Painter, rect: egui::Rect, mask: &Mask, dim: bool, image: Option<&egui::TextureHandle>) {
    let fade = |c: egui::Color32| if dim { c.gamma_multiply(0.45) } else { c };
    if let Some(img) = image {
        let tint = if dim { egui::Color32::WHITE.gamma_multiply(0.45) } else { egui::Color32::WHITE };
        p.image(img.id(), rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), tint);
        p.rect_stroke(rect, 2.0, egui::Stroke::new(1.0, if mask.enabled { theme::border() } else { theme::danger() }), egui::StrokeKind::Outside);
        return;
    }
    let base = if mask.init_white {
        egui::Color32::WHITE
    } else {
        egui::Color32::BLACK
    };
    p.rect_filled(rect, 2.0, fade(base));
    if mask.generator.is_some() {
        // Generated masks show a soft diagonal ramp to say "computed".
        let n = 6;
        for i in 0..n {
            let v = (i * 255 / (n - 1)) as u8;
            let w = rect.width() / n as f32;
            let r = egui::Rect::from_min_size(rect.min + egui::vec2(i as f32 * w, 0.0), egui::vec2(w, rect.height()));
            p.rect_filled(r, 0.0, fade(egui::Color32::from_gray(v)));
        }
        p.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            ph::SPARKLE,
            egui::FontId::proportional(13.0),
            fade(theme::orange()),
        );
    }
    p.rect_stroke(
        rect,
        2.0,
        egui::Stroke::new(1.0, if mask.enabled { theme::border() } else { theme::danger() }),
        egui::StrokeKind::Outside,
    );
}

/// A thumbnail click picks what the brush paints; Ctrl/Shift keep their row meaning (mark, range)
/// and a right-click still opens the row's menu, since the thumbnail sits on top of the row.
fn thumb_clicked(ui: &mut egui::Ui, rect: egui::Rect, id: egui::Id, tip: &str, node: &Node, target: crate::Target, acts: &mut Vec<LayerAct>) {
    let r = ui.interact(rect, id, egui::Sense::click()).on_hover_text(tip);
    r.context_menu(|ui| layer_menu(ui, node, acts));
    if r.double_clicked() {
        acts.push(LayerAct::BeginRename(node.id));
    } else if r.clicked() {
        let m = ui.input(|i| i.modifiers);
        acts.push(if m.command { LayerAct::Toggle(node.id) } else if m.shift { LayerAct::Range(node.id) } else { LayerAct::SelectTarget(node.id, target) });
    }
}
