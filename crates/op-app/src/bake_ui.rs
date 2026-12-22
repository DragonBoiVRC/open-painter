//! Baking: starting mesh-map bakes, polling their progress and installing the results.

use crate::*;

impl App {
    pub(crate) fn clear_baked(&mut self) {
        self.pending.push(PaintOp::SetBakedNormal { size: self.tex_size, rgba8: None, projection: None });
        for b in &mut self.bakes {
            if !b.baked.is_empty() {
                b.baked = Arc::new(HashMap::new());
                b.rev += 1;
            }
        }
        self.set_view(View::Shaded);
    }

    /// Switch what the viewport shows, uploading the baked maps it needs (one per UV tile).
    pub(crate) fn set_view(&mut self, view: View) {
        let wanted = |b: &sets::TileBake| match view {
            View::Shaded | View::PaintedNormal | View::Channel(_) => None,
            View::ShadedAo => b.baked.get(&MeshMap::AmbientOcclusion).cloned(),
            View::Map(m) => b.baked.get(&m).cloned(),
        };
        let sources: Vec<Option<BakedMap>> = self.bakes.iter().map(wanted).collect();
        // A view none of whose maps are baked falls back to the normal shaded view.
        let view = if sources.iter().all(Option::is_none) && view != View::PaintedNormal && !matches!(view, View::Channel(_)) { View::Shaded } else { view };
        let images: Vec<Option<(u32, Vec<u8>)>> = sources
            .iter()
            .map(|src| {
                src.as_ref().map(|b| {
                    let mut rgba = Vec::with_capacity(b.texels() * 4);
                    for i in 0..b.texels() {
                        let t = b.texel(i);
                        rgba.extend([t[0], t[1], t[2]].map(|v| (v * 255.0 + 0.5) as u8));
                        rgba.push(255);
                    }
                    (b.size, rgba)
                })
            })
            .collect();
        if let Some(gpu) = self.render_state.renderer.write().callback_resources.get_mut::<ViewportGpu>() {
            let refs: Vec<Option<(u32, &[u8])>> = images.iter().map(|i| i.as_ref().map(|(size, px)| (*size, px.as_slice()))).collect();
            gpu.set_previews(&self.render_state.device, &self.render_state.queue, &refs);
        }
        self.view = view;
    }

    pub(crate) fn load_high_poly(&mut self) {
        let path = PathBuf::from(self.bake.high_path.trim());
        match Mesh::load_gltf(&path) {
            Ok(mesh) => {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                self.status = format!("High-poly '{name}' loaded ({} tris).", mesh.indices.len() / 3);
                self.bake.high = Some((Arc::new(mesh), name));
            }
            Err(e) => self.status = format!("Could not load the high-poly mesh: {e}"),
        }
    }

    pub(crate) fn start_bake(&mut self) {
        if self.bake.job.is_some() {
            return;
        }
        if self.bake.maps.is_empty() {
            self.status = "Select at least one map to bake.".into();
            return;
        }
        let b = &self.bake;
        let settings = BakeSettings {
            size: self.tex_size,
            maps: b.maps.clone(),
            samples: b.samples,
            ao_distance: b.ao_distance_pct / 100.0,
            thickness_distance: b.thickness_pct / 100.0,
            curvature_strength: b.curvature_strength,
            cage_front: b.cage_front_pct / 100.0,
            cage_rear: b.cage_rear_pct / 100.0,
            padding: 16,
        };
        // Bake this texture set's triangles, tile by tile; the rest of the model still shades them.
        let set = self.active;
        let lows: Vec<Mesh> = if self.udim {
            self.mesh.set_tiles(set).into_iter().filter_map(|t| self.mesh.extract_tile(set, t)).collect()
        } else {
            self.mesh.extract_set(set).into_iter().collect()
        };
        if lows.is_empty() {
            return;
        }
        let tiles = lows.len();
        let occluders = (self.set_ranges_len() > 1).then(|| self.mesh.clone());
        let high = b.high.as_ref().map(|(m, _)| m.clone());
        let progress = BakeProgress::new();
        let worker_progress = progress.clone();
        let tiles_done = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let worker_done = tiles_done.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let result = (|| {
                let mut results = Vec::with_capacity(lows.len());
                for low in &lows {
                    results.push(
                        op_bake::bake_with_occluders(low, high.as_deref(), occluders.as_ref(), &settings, &worker_progress).map_err(|e| e.to_string())?,
                    );
                    worker_done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(results)
            })();
            let _ = tx.send(result);
        });
        self.bake.job = Some(BakeJob { set, rx, progress, tiles, tiles_done, started: Instant::now() });
        let (n, size) = (self.bake.maps.len(), self.tex_size);
        let of_tiles = if tiles > 1 { format!(" ({tiles} UV tiles)") } else { String::new() };
        self.status = format!("Baking {n} map(s) for '{}'{of_tiles} at {size}x{size}...", self.set_name(set));
    }

    pub(crate) fn poll_bake(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.bake.job else { return };
        let (set, started) = (job.set, job.started);
        match job.rx.try_recv() {
            Ok(Ok(results)) => {
                let secs = started.elapsed().as_secs_f32();
                let n = results.first().map_or(0, |r| r.maps.len());
                let covered: usize = results.iter().map(|r| r.covered).sum();
                // The bake belongs to the set it was started for, which may no longer be the active one.
                let extents: Vec<sets::BakeFrame> = (0..results.len()).map(|t| self.bake_extent(set, t)).collect();
                let normals = self.with_set(set, |st| {
                    let mut ops = Vec::new();
                    for (t, result) in results.into_iter().enumerate() {
                        let Some(slot) = st.bakes.get_mut(t) else { continue };
                        let mut maps = (*slot.baked).clone();
                        maps.retain(|_, b| b.size == result.size); // older bakes at another resolution are stale
                        maps.extend(result.maps);
                        ops.push((t, sets::baked_normal_op(&maps, result.size, extents[t])));
                        slot.baked = Arc::new(maps);
                        slot.rev += 1;
                    }
                    (ops, st.doc.clone(), st.materialized)
                });
                // The normal map the viewport uses changes with the bake.
                if let Some((ops, doc, materialized)) = normals {
                    for (t, op) in ops {
                        if set == self.active {
                            self.pending_tiles.push((t, op));
                        } else if materialized {
                            self.enqueue_batch(viewport::SetBatch { tile: Some(t), set, doc: doc.clone(), ops: vec![op] });
                        }
                    }
                }
                self.bake.job = None;
                self.modified = true;
                if set == self.active {
                    let view = self.view;
                    self.set_view(view);
                }
                self.status = format!("Baked {n} map(s) for '{}' in {secs:.1} s ({covered} texels shaded).", self.set_name(set));
            }
            Ok(Err(e)) => {
                self.bake.job = None;
                self.status = format!("Bake stopped: {e}");
            }
            Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(100)),
            Err(mpsc::TryRecvError::Disconnected) => {
                self.bake.job = None;
                self.status = "The bake ended unexpectedly.".into();
            }
        }
    }

    pub(crate) fn import_preset(&mut self) {
        let path = PathBuf::from(self.export.import_path.trim());
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                self.export.report = vec![format!("Could not read {}: {e}", path.display())];
                return;
            }
        };
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "preset".into());
        match op_export::import_spexp(&bytes, &stem) {
            Err(e) => self.export.report = vec![format!("Import failed: {e}")],
            Ok(mut imp) => {
                // Never shadow a built-in preset.
                let builtin: Vec<String> = op_export::builtin_presets().into_iter().map(|p| p.name).collect();
                if builtin.contains(&imp.preset.name) {
                    imp.preset.name.push_str(" (imported)");
                }
                let mut report = vec![format!("Imported '{}' with {} map(s).", imp.preset.name, imp.preset.maps.len())];
                report.extend(imp.warnings.iter().cloned());
                let file_stem: String = imp
                    .preset
                    .name
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || "-_ ".contains(c) { c } else { '_' })
                    .collect();
                let dir = files::presets_dir();
                let file = dir.join(format!("{}.json", file_stem.trim()));
                let saved = std::fs::create_dir_all(&dir)
                    .and_then(|()| std::fs::write(&file, serde_json::to_vec_pretty(&imp.preset).unwrap_or_default()));
                report.push(match saved {
                    Ok(()) => format!("Saved a copy to {} so it is available next time.", file.display()),
                    Err(e) => format!("Could not save a copy ({e}); the preset stays available until you close the app."),
                });
                match self.presets.iter().position(|p| p.name == imp.preset.name) {
                    Some(i) => {
                        self.presets[i] = imp.preset;
                        self.export.preset = i;
                    }
                    None => {
                        self.presets.push(imp.preset);
                        self.export.preset = self.presets.len() - 1;
                    }
                }
                self.export.report = report;
            }
        }
    }

    /// Runs at the start of every frame: queued GPU reads, autosave timer, background results.
    pub(crate) fn housekeeping(&mut self, ctx: &egui::Context) {
        if GPU_OUT_OF_MEMORY.swap(false, std::sync::atomic::Ordering::Relaxed) {
            self.status = "The GPU ran out of memory. Save your work (Ctrl+S) and restart Open Painter; some parts may look wrong until then.".into();
        } else if let Some(n) = self.gpu_notices.borrow_mut().pop() {
            self.status = n;
        }
        for t in std::mem::take(&mut self.todo) {
            match t {
                Todo::Save(p) => self.do_save(p, ctx),
                Todo::Export => self.start_export(),
            }
        }
        if self.modified
            && !self.stroke.active
            && self.autosave_rx.is_none()
            && self.last_autosave.elapsed() >= self.autosave_every
        {
            self.start_autosave();
        }
        if let Some(rx) = &self.autosave_rx {
            match rx.try_recv() {
                Ok(Ok(())) => {
                    self.status = format!("Autosaved to {}", self.recover_path().display());
                    self.autosave_rx = None;
                }
                Ok(Err(e)) => {
                    self.status = format!("Autosave failed: {e}");
                    self.autosave_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(250)),
                Err(mpsc::TryRecvError::Disconnected) => self.autosave_rx = None,
            }
        }
        if self.cache_step() {
            ctx.request_repaint();
        }
        self.poll_picker(ctx);
        self.poll_texture_import(ctx);
        self.poll_hdri(ctx);
        let used = self.doc.texture_ids();
        self.ensure_tex_thumbs(ctx, &used);
        self.refresh_thumbs(ctx);
        self.poll_bake(ctx);
        self.drive_procgen(ctx);
        if let Some(rx) = &self.export.running {
            match rx.try_recv() {
                Ok(result) => {
                    self.status = match result {
                        Ok(out) => {
                            let extra = if out.notes.is_empty() { String::new() } else { format!(" ({} note(s): see Export window)", out.notes.len()) };
                            self.export.last_notes = out.notes;
                            format!("Exported {} file(s) to {}{extra}", out.files.len(), self.export.dir)
                        }
                        Err(e) => format!("Export failed: {e}"),
                    };
                    self.export.running = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(250)),
                Err(mpsc::TryRecvError::Disconnected) => self.export.running = None,
            }
        }
        self.save_layout_if_changed();
        // Keep the autosave timer ticking even when the user is idle.
        if self.modified {
            ctx.request_repaint_after(Duration::from_secs(1));
        }

        let title = format!("{}{} - open-painter", self.project_name(), if self.modified { " *" } else { "" });
        if title != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
        if ctx.input(|i| i.viewport().close_requested()) && self.modified && !self.allow_close {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.confirm = Some(Pending::Quit);
        }
    }

    /// Remember the panel arrangement between sessions (checked every couple of seconds).
    pub(crate) fn save_layout_if_changed(&mut self) {
        if self.layout_check.elapsed() < Duration::from_secs(2) {
            return;
        }
        self.layout_check = Instant::now();
        self.save_display_if_changed();
        let Some(json) = self.dock.as_ref().and_then(dock::to_json) else { return };
        if json != self.layout_json {
            let path = files::layout_path();
            let written = path.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(&path, &json));
            if written.is_ok() {
                self.layout_json = json;
            }
        }
    }

    /// Remember the lighting and display choices between sessions (together with the panel layout).
    pub(crate) fn save_display_if_changed(&mut self) {
        // While the remembered HDRI is still loading its name is not known yet: keep what is saved.
        if self.hdri_rx.is_some() {
            return;
        }
        let now = DisplaySettings { env: self.env.clone(), hdri: self.hdri_name.clone(), ortho: self.camera.ortho, fov_degrees: self.camera.fov_y.to_degrees(), cameras: self.saved_cameras.clone(), brightness: ui::theme::brightness(), accent: ui::theme::accent_index(), show_start: self.show_start_pref };
        if self.display_saved.as_ref() == Some(&now) {
            return;
        }
        let path = files::display_path();
        let json = serde_json::to_string_pretty(&now).unwrap_or_default();
        let written = path.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(&path, json));
        if written.is_ok() {
            self.display_saved = Some(now);
        }
    }
}
