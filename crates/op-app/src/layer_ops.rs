//! Layer-panel actions on the document: adding, grouping, importing and moving layers.

use crate::*;

impl App {
    pub(crate) fn add_node(&mut self, prefix: &str, kind: NodeKind) {
        let before = self.doc.clone();
        let (parent, index) = match self.selected.and_then(|id| self.doc.locate(id)) {
            Some((parent, i)) => (parent, Some(i + 1)),
            None => (None, None),
        };
        let name = format!("{prefix} {}", self.doc.ids().len() + 1);
        let id = self.doc.add(parent, index, &name, kind);
        self.selected = Some(id);
        self.record(before);
    }

    pub(crate) fn apply_gen_action(&mut self, id: NodeId, action: GenAction) {
        let set = |d: &mut Document, g: Option<Generator>, keep_mask: bool| {
            if let Some(n) = d.find_mut(id) {
                match (&mut n.mask, g) {
                    (Some(m), g) if keep_mask => m.generator = g,
                    (slot, Some(g)) => *slot = Some(Mask::generated(g)),
                    _ => {}
                }
            }
        };
        match action {
            GenAction::Freeze => self.edit(|d| set(d, None, true)),
            GenAction::NewMask(g) => self.edit(|d| set(d, Some(g), false)),
            GenAction::Replace(g) => {
                // The generated content overwrites the painted mask, so snapshot it first: the
                // document edit undoes first, then this snapshot restores the pixels.
                self.pending.push(PaintOp::BeginStroke { layer: id, target: Target::Mask });
                self.push_hist(Hist::Stroke);
                self.edit(|d| set(d, Some(g), true));
            }
        }
    }

    /// Start, collect and apply background mask generation, separately for every UV tile (a generated
    /// mask is a function of the tile's baked maps).
    pub(crate) fn drive_procgen(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        let live = self.doc.ids();
        let mut busy = false;
        let mut wake: Option<Duration> = None;
        for t in 0..self.procs.len().min(self.bakes.len()) {
            let rev = self.bakes[t].rev;
            for req in self.procs[t].scheduler.plan(&self.doc, rev, self.tex_size, now) {
                let (baked, generator, size) = (self.bakes[t].baked.clone(), req.key.generator.clone(), req.key.size);
                let cancel = Arc::new(AtomicBool::new(false));
                let flag = cancel.clone();
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || {
                    let _ = tx.send(op_proc::generate(&generator, size, &baked, &flag).map_err(|e| e.to_string()));
                });
                self.procs[t].jobs.push(ProcJob { layer: req.layer, key: req.key, rx, cancel });
            }

            let mut finished = Vec::new();
            self.procs[t].jobs.retain(|job| match job.rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => true,
                Ok(result) => {
                    finished.push((job.layer, job.key.clone(), result));
                    false
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    finished.push((job.layer, job.key.clone(), Err("the worker stopped unexpectedly".into())));
                    false
                }
            });
            for (layer, key, result) in finished {
                match result {
                    Ok(eval) => {
                        if self.procs[t].scheduler.finish(layer, &key) {
                            self.pending_tiles.push((t, PaintOp::SetMask { layer, size: key.size, bytes: op_proc::to_mask_bytes(&eval.values) }));
                            self.procs[t].info.insert(layer, ProcInfo { warnings: eval.warnings, error: None });
                        }
                    }
                    Err(e) => {
                        self.procs[t].scheduler.failed(layer, &key);
                        self.procs[t].info.insert(layer, ProcInfo { warnings: Vec::new(), error: Some(e) });
                    }
                }
            }
            self.procs[t].info.retain(|id, _| live.contains(id));
            busy |= !self.procs[t].jobs.is_empty();
            if let Some(w) = self.procs[t].scheduler.next_wakeup(now) {
                wake = Some(wake.map_or(w, |x| x.min(w)));
            }
        }
        if busy {
            ctx.request_repaint_after(Duration::from_millis(60));
        } else if let Some(wait) = wake {
            ctx.request_repaint_after(wait + Duration::from_millis(5));
        }
    }

    /// The operations to send with this frame: those for the whole set, then those for single tiles.
    pub(crate) fn take_batches(&mut self, mut ops: Vec<PaintOp>) -> Vec<viewport::SetBatch> {
        self.ensure_doc_images(&self.doc);
        if self.stroke_was_active && !self.stroke.active {
            ops.push(PaintOp::EndStroke);
        }
        self.stroke_was_active = self.stroke.active;
        ops.splice(0..0, std::mem::take(&mut self.pending));
        if self.quick_sent != Some((self.active, self.quick_on)) {
            ops.insert(0, PaintOp::QuickMask { on: self.quick_on });
            self.quick_sent = Some((self.active, self.quick_on));
        }
        self.solo = self.solo.filter(|id| self.doc.find(*id).is_some());
        let doc = self.solo.map_or_else(|| self.doc.clone(), |id| self.doc.solo(id));
        let mut batches = vec![viewport::SetBatch { tile: None, set: self.active, doc: doc.clone(), ops }];
        for (tile, op) in std::mem::take(&mut self.pending_tiles) {
            batches.push(viewport::SetBatch { tile: Some(tile), set: self.active, doc: doc.clone(), ops: vec![op] });
        }
        batches
    }

    pub(crate) fn add_smart_material(&mut self, index: usize) {
        let Some(material) = self.smart_materials.get(index).cloned() else { return };
        let before = self.doc.clone();
        let (parent, at) = match self.selected.and_then(|id| self.doc.locate(id)) {
            Some((parent, i)) => (parent, Some(i + 1)),
            None => (None, None),
        };
        let ids = self.doc.insert_nodes(parent, at, material.nodes);
        self.selected = ids.last().copied();
        self.record(before);
        let needs_bakes = !self.bakes[0].baked.contains_key(&MeshMap::Curvature);
        self.smart_ui.message = if needs_bakes {
            format!("Added '{}'. Its generated masks need baked maps: use Bake...", material.name)
        } else {
            format!("Added '{}'.", material.name)
        };
    }

    pub(crate) fn save_smart_material(&mut self) {
        let name = self.smart_ui.save_name.trim().to_string();
        let Some(node) = self.selected.and_then(|id| self.doc.extract(id)) else {
            self.smart_ui.message = "Select a layer or group to save.".into();
            return;
        };
        let material = SmartMaterial { name: name.clone(), nodes: vec![node] };
        let json = match material.to_json() {
            Ok(j) => j,
            Err(e) => {
                self.smart_ui.message = format!("Cannot save: {e}");
                return;
            }
        };
        let stem: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || "-_ ".contains(c) { c } else { '_' }).collect();
        let dir = files::smart_materials_dir();
        let file = dir.join(format!("{}.json", stem.trim()));
        match std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&file, json)) {
            Ok(()) => {
                match self.smart_materials.iter().position(|m| m.name == name) {
                    Some(i) => self.smart_materials[i] = material,
                    None => self.smart_materials.push(material),
                }
                self.smart_ui.message = format!("Saved '{name}' to {} (paint layers are saved empty).", file.display());
            }
            Err(e) => self.smart_ui.message = format!("Could not save: {e}"),
        }
    }

    pub(crate) fn save_smart_mask(&mut self, name: String) {
        let Some(mut node) = self.selected.and_then(|id| self.doc.extract(id)).filter(|n| n.mask.is_some()) else {
            self.status = "Select a layer with a mask to save.".into();
            return;
        };
        node.kind = op_core::NodeKind::Paint;
        let material = SmartMaterial { name: name.clone(), nodes: vec![node] };
        let stem: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || "-_ ".contains(c) { c } else { '_' }).collect();
        let dir = files::smart_masks_dir();
        let saved = material.to_json().map_err(|e| e.to_string()).and_then(|json| {
            std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(dir.join(format!("{}.json", stem.trim())), json)).map_err(|e| e.to_string())
        });
        self.status = match saved {
            Ok(()) => {
                self.smart_masks.retain(|m| m.name != name);
                self.smart_masks.push(material);
                self.shelf.save_name.clear();
                format!("Saved the mask '{name}'.")
            }
            Err(e) => format!("Could not save: {e}"),
        };
    }

    pub(crate) fn commit_gesture(&mut self, ui: &egui::Ui) {
        if self.gesture_before.is_some() && !ui.input(|i| i.pointer.any_down()) {
            if let Some(before) = self.gesture_before.take() {
                self.record(before);
            }
        }
    }
}
