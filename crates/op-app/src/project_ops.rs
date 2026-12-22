//! Project lifecycle: new, open, save, autosave, the unsaved-work prompt and mesh loading.

use crate::*;

impl App {
    pub(crate) fn set_mesh(&mut self, mut mesh: Mesh, name: String) {
        let (lo, hi) = mesh.bounds();
        self.camera.frame(lo, hi);
        if self.udim {
            mesh.partition_tiles();
        }
        if let Some(gpu) = self.render_state.renderer.write().callback_resources.get_mut::<ViewportGpu>() {
            gpu.set_mesh_tiles(&self.render_state.device, &mesh, self.udim);
        }
        self.mesh = mesh;
        self.mesh_name = name;
        self.hidden_tris.clear();
    }

    pub(crate) fn project_name(&self) -> String {
        self.project_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "untitled".into())
    }

    /// Switch between one texture per set and one texture per UDIM tile. Paint and bakes are cleared,
    /// because the textures they belong to are replaced.
    pub(crate) fn set_udim(&mut self, on: bool) {
        if self.udim == on {
            return;
        }
        self.udim = on;
        let (mesh, name) = (self.mesh.clone(), self.mesh_name.clone());
        self.set_mesh(mesh, name);
        self.init_sets();
        self.set_view(View::Shaded);
        self.modified = true;
        let tiles: usize = (0..self.set_ranges_len()).map(|s| self.tile_count(s)).sum();
        self.status = if on {
            format!("UV tiles are on: {tiles} texture(s) across {} set(s).", self.set_ranges_len())
        } else {
            "UV tiles are off: one texture per set.".to_string()
        };
    }

    pub(crate) fn new_project(&mut self) {
        (self.quick_on, self.quick_edit, self.quick_sent) = (false, false, None);
        self.drop_project_textures();
        self.init_sets();
        self.set_view(View::Shaded);
        self.project_path = None;
        self.modified = false;
        self.status = "New project.".into();
    }

    /// Read a model file; true in the second place if its UVs had to be generated.
    pub(crate) fn read_mesh_file(path: &Path) -> Result<(Mesh, bool), String> {
        let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let mut mesh = match ext.as_str() {
            "fbx" => Mesh::load_fbx(path),
            "obj" => Mesh::load_obj(path),
            "ply" => Mesh::load_ply(path),
            "stl" => Mesh::load_stl(path),
            _ => Mesh::load_gltf(path),
        }
        .map_err(|e| format!("Failed to load {}: {e}", path.display()))?;
        let generated = !mesh.has_uvs();
        if generated {
            mesh.generate_uvs();
        }
        Ok((mesh, generated))
    }

    pub(crate) fn load_mesh_file(&mut self, path: &Path) -> bool {
        match Self::read_mesh_file(path) {
            Ok((mesh, generated)) => {
                let tris = mesh.indices.len() / 3;
                let sets = mesh.set_ranges().len();
                let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "mesh".into());
                self.set_mesh(mesh, name);
                // Paint belongs to the old mesh's UVs: start a fresh project.
                self.new_project();
                self.mesh_source = Some(path.to_path_buf());
                self.status = if sets > 1 {
                    format!("Loaded {} ({tris} tris, {sets} texture sets)", path.display())
                } else {
                    format!("Loaded {} ({tris} tris)", path.display())
                };
                if generated {
                    self.status += ". It had no UVs, so a rough box layout was generated: unwrap it in a modelling tool for a better one.";
                }
                true
            }
            Err(e) => {
                self.status = e;
                false
            }
        }
    }

    /// Swap in a changed version of the model and keep all the paint, layers and settings. Paint
    /// lives in UV space, so this is right when the UVs and texture sets did not change; it refuses
    /// when the sets differ, and the baked maps (made from the old surface) need baking again.
    pub(crate) fn reimport_mesh(&mut self, path: &Path) -> Result<String, String> {
        let (mesh, generated) = Self::read_mesh_file(path)?;
        let (old, new): (Vec<String>, Vec<String>) = (self.mesh.set_ranges().iter().map(|s| s.name.clone()).collect(), mesh.set_ranges().iter().map(|s| s.name.clone()).collect());
        if old != new {
            return Err(format!("The texture sets differ ({} before, {} now), so the paint cannot follow: open it as a new project instead.", old.len(), new.len()));
        }
        let name = self.mesh_name.clone();
        self.set_mesh(mesh, name);
        self.mesh_source = Some(path.to_path_buf());
        self.modified = true;
        let note = if generated { " Its UVs were generated for it." } else { "" };
        self.status = format!("Reimported {}: paint kept. If the UVs changed the paint will not line up; baked maps need baking again.{note}", path.display());
        Ok(self.status.clone())
    }

    pub(crate) fn apply_project(&mut self, p: Project, path: Option<PathBuf>, modified: bool) {
        (self.quick_on, self.quick_edit, self.quick_sent) = (false, false, None);
        self.drop_project_textures();
        self.udim = p.udim;
        // The project's textures join the library (the id is the content hash, so a mismatch is ignored).
        for img in p.images {
            if op_image::content_id(&img.bytes) == img.id {
                let _ = self.add_texture(&img.name, img.bytes);
            }
        }
        self.set_mesh(p.mesh, p.mesh_name);
        let mut states = Vec::new();
        let mut loads = Vec::new();
        for s in p.sets {
            let (mut blobs, mut baked) = (Vec::new(), Vec::new());
            for t in s.tiles {
                blobs.push(t.blobs);
                baked.push(t.baked);
            }
            loads.push((s.texture_size, blobs));
            states.push(sets::SetState::restored(s.document, s.texture_size, baked));
        }
        self.install_sets(states, loads, p.active);
        self.hidden_sets = p.hidden_sets.into_iter().collect();
        self.set_view(View::Shaded);
        if let (Some(p), false) = (&path, modified) {
            self.remember_project(p);
        }
        self.project_path = path;
        self.modified = modified;
    }

    pub(crate) fn remember_project(&mut self, path: &Path) {
        files::push_recent(&mut self.recent, path);
        files::save_recent(&self.recent);
    }

    pub(crate) fn open_path(&mut self, path: &Path) {
        match op_project::load(path) {
            Ok(p) => {
                self.apply_project(p, Some(path.to_path_buf()), false);
                self.status = format!("Opened {}", path.display());
            }
            Err(e) => self.status = format!("Could not open {}: {e}", path.display()),
        }
    }

    pub(crate) fn recover_path(&self) -> PathBuf {
        op_project::autosave_path(self.project_path.as_deref(), &files::data_dir())
    }

    pub(crate) fn recover(&mut self) {
        let path = self.recover_path();
        match op_project::load(&path) {
            Ok(p) => {
                let original = self.project_path.clone();
                self.apply_project(p, original, true);
                self.status = format!("Recovered autosave {}. Save to keep it.", path.display());
            }
            Err(e) => self.status = format!("Could not recover {}: {e}", path.display()),
        }
    }

    pub(crate) fn request(&mut self, action: Pending, ctx: &egui::Context) {
        if self.modified {
            self.confirm = Some(action);
        } else {
            self.perform(action, ctx);
        }
    }

    pub(crate) fn perform(&mut self, action: Pending, ctx: &egui::Context) {
        match action {
            Pending::New => self.new_project_dialog = Some(NewProject { mesh: String::new(), size: self.tex_size, udim: self.udim }),
            Pending::Open(p) if is_project(&p) => self.open_path(&p),
            Pending::Open(p) => drop(self.load_mesh_file(&p)),
            Pending::Mesh(p) => drop(self.load_mesh_file(&p)),
            Pending::Udim(on) => self.set_udim(on),
            Pending::Quit => {
                self.allow_close = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    pub(crate) fn capture_project(&self) -> Result<Project, String> {
        let renderer = self.render_state.renderer.read();
        let gpu = renderer.callback_resources.get::<ViewportGpu>().ok_or("viewport not ready")?;
        let mut sets = Vec::new();
        for (i, unit) in gpu.sets.iter().enumerate() {
            let (doc, bakes) = if i == self.active {
                (&self.doc, &self.bakes)
            } else {
                let st = self.parked.get(i).and_then(Option::as_ref).ok_or("a texture set is missing")?;
                (&st.doc, &st.bakes)
            };
            let untouched = i != self.active && self.parked.get(i).and_then(Option::as_ref).is_some_and(|s| !s.materialized);
            let saved = if untouched { self.parked[i].as_ref().and_then(|s| s.saved.as_ref()).map(|s| s.blobs().map_err(|e| format!("a texture set's paint could not be read back: {e}"))).transpose()?.unwrap_or_default() } else { Vec::new() };
            let texture_size = if untouched { self.parked[i].as_ref().map_or(unit.size(), |s| s.tex_size) } else { unit.size() };
            let tiles = unit
                .tiles
                .iter()
                .enumerate()
                .map(|(t, paint)| op_project::TileData {
                    blobs: if untouched { saved.get(t).cloned().unwrap_or_default() } else { paint.capture_blobs(&self.render_state.device, &self.render_state.queue, doc) },
                    baked: bakes.get(t).map(|b| (*b.baked).clone()).unwrap_or_default(),
                })
                .collect();
            sets.push(op_project::SetData { texture_size, document: doc.clone(), tiles });
        }
        let mut hidden_sets: Vec<usize> = self.hidden_sets.iter().copied().collect();
        hidden_sets.sort_unstable();
        // Embed the textures any layer uses, so the project does not depend on this machine's library.
        let mut used: Vec<String> = self.doc.texture_ids();
        for st in self.parked.iter().flatten() {
            for id in st.doc.texture_ids() {
                if !used.contains(&id) {
                    used.push(id);
                }
            }
        }
        // ...and every texture imported into this project, used or not.
        let images = self
            .assets
            .iter()
            .filter(|a| !a.global || used.contains(&a.id))
            .map(|a| op_project::ImageData { id: a.id.clone(), name: a.name.clone(), bytes: (*a.bytes).clone() })
            .collect();
        Ok(Project { mesh_name: self.mesh_name.clone(), mesh: self.mesh.clone(), sets, active: self.active, udim: self.udim, hidden_sets, images })
    }

    pub(crate) fn do_save(&mut self, mut path: PathBuf, ctx: &egui::Context) {
        if path.extension().is_none() {
            path.set_extension(op_project::EXTENSION);
        }
        let result = self.capture_project().and_then(|p| op_project::save(&path, &p).map_err(|e| e.to_string()));
        match result {
            Ok(()) => {
                // The explicit save supersedes any autosave of this project (or of the untitled one).
                let _ = std::fs::remove_file(self.recover_path());
                self.project_path = Some(path.clone());
                self.remember_project(&path);
                let _ = std::fs::remove_file(self.recover_path());
                self.modified = false;
                self.status = format!("Saved {}", path.display());
                if let Some(next) = self.after_save.take() {
                    self.perform(next, ctx);
                }
            }
            Err(e) => {
                self.after_save = None;
                self.status = format!("Save failed: {e}");
            }
        }
    }

    pub(crate) fn start_autosave(&mut self) {
        self.last_autosave = Instant::now();
        let path = self.recover_path();
        let project = match self.capture_project() {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("Autosave failed: {e}");
                return;
            }
        };
        let (tx, rx) = mpsc::channel();
        self.autosave_rx = Some(rx);
        std::thread::spawn(move || {
            let result = path
                .parent()
                .map_or(Ok(()), std::fs::create_dir_all)
                .map_err(|e| e.to_string())
                .and_then(|()| op_project::save(&path, &project).map_err(|e| e.to_string()));
            let _ = tx.send(result);
        });
    }

    pub(crate) fn start_export(&mut self) {
        if self.export.running.is_some() {
            return;
        }
        // Export reads the composite back, so it must be the whole stack.
        if self.solo.take().is_some() {
            self.todo.push(Todo::Export);
            return;
        }
        let Some(preset) = self.presets.get(self.export.preset).cloned() else { return };
        let preset = export_ui::with_overrides(preset, self.export.file_type, self.export.bit_depth);
        let ranges = self.mesh.set_ranges();
        let chosen: Vec<usize> = (0..ranges.len()).filter(|i| !self.export.skip_sets.contains(i)).collect();
        if chosen.is_empty() {
            self.status = "Select at least one texture set to export.".into();
            return;
        }
        if self.udim && !preset.separates_udim_tiles() && chosen.iter().any(|&i| self.tile_count(i) > 1) {
            self.status = "This preset's file names lack $udim, so the UV tiles would overwrite each other.".into();
            return;
        }
        if chosen.len() > 1 && !preset.separates_texture_sets() {
            self.status = "This preset's file names lack $textureSet, so the sets would overwrite each other.".into();
            return;
        }
        // Read every chosen set's textures back now; the CPU work happens off the UI thread.
        let mut jobs = Vec::new();
        for &i in &chosen {
            // A set nobody opened is held tiny; bring it to full size just long enough to read it.
            let was_open = i == self.active || self.parked.get(i).and_then(Option::as_ref).is_some_and(|s| s.materialized);
            self.ensure_materialized(i);
            {
                let renderer = self.render_state.renderer.read();
                let Some(gpu) = renderer.callback_resources.get::<ViewportGpu>() else { return };
                let Some(unit) = gpu.sets.get(i) else { continue };
                let bakes = if i == self.active { self.bakes.clone() } else { self.parked[i].as_ref().map_or_else(Default::default, |s| s.bakes.clone()) };
                let name = if ranges.len() > 1 { ranges[i].name.clone() } else { self.export.set_name.clone() };
                let height_strength = if i == self.active { self.doc.height_strength } else { self.parked[i].as_ref().map_or(1.0, |s| s.doc.height_strength) };
                for (t, paint) in unit.tiles.iter().enumerate() {
                    let mesh = if self.udim { self.mesh.extract_tile(i, paint.tile) } else { self.mesh.extract_set(i) };
                    let Some(mesh) = mesh else { continue };
                    jobs.push(ExportJob {
                        set: i,
                        name: name.clone(),
                        udim: self.udim.then(|| paint.tile.udim()),
                        size: paint.size(),
                        planes: paint.capture_output(&self.render_state.device, &self.render_state.queue),
                        height_strength,
                        mesh,
                        baked: bakes.get(t).map(|b| b.baked.clone()).unwrap_or_default(),
                    });
                }
            }
            if !was_open {
                self.release_if_untouched(i);
            }
        }
        let dir = PathBuf::from(&self.export.dir);
        // The model needs its own preset's textures, whatever preset was picked.
        let model = self.export.model.then(|| {
            let preset = op_export::builtin_presets().into_iter().find(|p| p.name == "glTF Metallic-Roughness").expect("built in");
            let mut mesh = self.mesh.clone();
            mesh.sets = mesh.set_ranges();
            // Sets left out of the export are left out of the model.
            for (i, range) in mesh.sets.iter_mut().enumerate() {
                if !chosen.contains(&i) {
                    range.index_count = 0;
                }
            }
            (preset, mesh, self.udim)
        });
        let (project, padding) = (self.project_name(), self.export.padding);
        let mesh_name = self.mesh_name.clone();
        let (tx, rx) = mpsc::channel();
        self.export.running = Some(rx);
        let what = if jobs.len() > 1 { format!("{} texture sets", jobs.len()) } else { "textures".to_string() };
        self.status = format!("Exporting {what} with '{}' to {} ...", preset.name, dir.display());
        // Padding and encoding are CPU-heavy; keep them off the UI thread.
        std::thread::spawn(move || {
            let result = (|| -> Result<ExportOutcome, String> {
                let mut total = ExportOutcome::default();
                let mut model_sets = Vec::new();
                for job in jobs {
                    let [base, metal, rough, height, layer_normal, emissive, opacity] = &job.planes;
                    let size = job.size;
                    let mut data = TextureSetData::from_composite(size, base, metal, rough).map_err(|e| e.to_string())?;
                    let mut notes = Vec::new();
                    for (map, b) in job.baked.iter() {
                        if b.size == size {
                            data.set_baked(*map, b.clone()).map_err(|e| e.to_string())?;
                        } else {
                            notes.push(format!(
                                "{} was baked at {}x{}, not {size}x{size}: bake it again to use it.",
                                map.label(),
                                b.size,
                                b.size
                            ));
                        }
                    }
                    data.set_height(height).map_err(|e| e.to_string())?;
                    data.set_emissive(emissive).map_err(|e| e.to_string())?;
                    data.set_opacity(opacity).map_err(|e| e.to_string())?;
                    data.set_layer_normal(layer_normal).map_err(|e| e.to_string())?;
                    data.compute_normal(job.height_strength);
                    if padding > 0 {
                        data.dilate(&op_export::uv_coverage(&job.mesh, size), padding);
                    }
                    let set_dir = dir.join(op_export::set_folder(&job.name));
                    let ctx = ExportContext { project: &project, texture_set: &job.name, mesh: &mesh_name, out_dir: &set_dir, udim: job.udim };
                    let label = match job.udim {
                        Some(n) => format!("{} ({n})", job.name),
                        None => job.name.clone(),
                    };
                    let outcome = op_export::export(&preset, &data, &ctx).map_err(|e| format!("{label}: {e}"))?;
                    if let Some((gltf, _, false)) = &model {
                        let wrote = if *gltf == preset { outcome.files.clone() } else {
                            let written = op_export::export(gltf, &data, &ctx).map_err(|e| format!("{label}: {e}"))?.files;
                            total.files.extend(written.clone());
                            written
                        };
                        model_sets.push(op_export::GltfSet { set: job.set, files: wrote });
                    }
                    total.files.extend(outcome.files);
                    total.notes.extend(outcome.notes.into_iter().chain(notes).map(|n| format!("{label}: {n}")));
                }
                match &model {
                    Some((_, mesh, false)) => total.files.extend(op_export::write_gltf(&dir, &project, mesh, &model_sets).map_err(|e| e.to_string())?),
                    Some(_) => total.notes.push("No glTF model: it cannot use UV tiles.".into()),
                    None => {}
                }
                Ok(total)
            })();
            let _ = tx.send(result);
        });
    }
}
