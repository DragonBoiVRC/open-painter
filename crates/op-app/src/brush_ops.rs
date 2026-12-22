//! Painting from the app side: what the brush targets, stamps and strokes, fills and the ops they queue for the GPU.

use crate::*;

impl App {
    /// The "Paint on" setting as the brush sees it (see [`effective_target_for`]).
    pub(crate) fn effective_target(&self) -> Target {
        effective_target_for(self.target, self.selected.and_then(|id| self.doc.find(id)))
    }

    /// The layer and channel set the brush would write to right now.
    pub(crate) fn paint_target(&self) -> Result<(NodeId, Target), &'static str> {
        if self.quick_edit {
            return Ok((paint::QUICK_ID, Target::Mask));
        }
        let node = self.selected.and_then(|id| self.doc.find(id)).ok_or("Select a layer to paint on")?;
        match self.effective_target() {
            Target::Mask if node.mask.as_ref().is_some_and(|m| m.generator.is_some()) => {
                Err("This mask is generated from baked maps: use 'Freeze' to make it paintable")
            }
            Target::Mask if node.mask.as_ref().is_some_and(|m| m.anchor.is_some()) => {
                Err("This mask follows an anchor: set 'Follows anchor' to None to paint it (it keeps what it last showed)")
            }
            Target::Mask if node.mask.is_some() => Ok((node.id, Target::Mask)),
            Target::Mask => Err("This layer has no mask: add one in the layer panel"),
            Target::Content if matches!(node.kind, NodeKind::Paint) => Ok((node.id, Target::Content)),
            Target::Content => Err("Only paint layers hold paint: switch 'Paint on' to Mask, or add a paint layer"),
        }
    }

    /// Painting changes a mask away from how it started: a white mask is painted black to hide
    /// parts of the layer, a black one white to reveal them.
    pub(crate) fn auto_mask_value(&self) -> f32 {
        1.0 - self.mask_start_value()
    }

    /// What the selected layer's mask held before any painting (white if there is none).
    pub(crate) fn mask_start_value(&self) -> f32 {
        if self.quick_edit {
            return 1.0; // the quick mask starts free: strokes protect, the eraser frees again
        }
        let white = self.selected.and_then(|id| self.doc.find(id)).and_then(|n| n.mask.as_ref()).is_none_or(|m| m.init_white);
        if white { 1.0 } else { 0.0 }
    }

    /// The value a mask stroke writes: the mask value setting, or with the Erase tool the mask's
    /// starting value, which undoes painting.
    pub(crate) fn mask_paint_value(&self, erase: bool) -> f32 {
        if erase { self.mask_start_value() } else { self.mask_value.unwrap_or_else(|| self.auto_mask_value()).clamp(0.0, 1.0) }
    }

    /// The stamps for one dab position: one stamp, or with the Spray tool a few small dots scattered
    /// over the brush's disc.
    pub(crate) fn push_dabs(&self, brush: [f32; 4], target: Target, dir: [f32; 2], out: &mut Vec<Stamp>) {
        if self.tool != Tool::Spray {
            out.push(self.make_stamp_raw(brush, target, dir));
            return;
        }
        for _ in 0..3 {
            let (a, d, s) = (next_random(&self.rng) * std::f32::consts::TAU, next_random(&self.rng).sqrt() * brush[2], 0.5 + next_random(&self.rng));
            out.push(self.make_stamp_raw([brush[0] + a.cos() * d, brush[1] + a.sin() * d, brush[2] * 0.1 * s, 1.0], target, dir));
        }
    }

    pub(crate) fn make_stamp_raw(&self, brush: [f32; 4], target: Target, dir: [f32; 2]) -> Stamp {
        let mut s = self.mirrored_stamp(brush, target, dir);
        // As in mirroring: smudge and clone read from a point on screen, which a copy would get wrong.
        if self.radial > 1 && !matches!(self.tool, Tool::Smudge | Tool::Clone) {
            let (lo, hi) = self.mesh.bounds();
            radial_stamp(&mut s, self.radial, self.symmetry, (lo.into(), hi.into()));
        }
        s
    }

    /// A stamp with the current tool and channels at an explicit `brush` (position, radius, hardness),
    /// with the brush's shape, rotation and jitter applied. `dir` is the stroke direction.
    pub(crate) fn mirrored_stamp(&self, mut brush: [f32; 4], target: Target, dir: [f32; 2]) -> Stamp {
        let b = &self.brush;
        let rnd = || next_random(&self.rng) * 2.0 - 1.0;
        let mut angle = b.angle.to_radians();
        if b.follow_path && (dir[0] != 0.0 || dir[1] != 0.0) {
            angle += dir[1].atan2(dir[0]);
        }
        let mut opacity_scale = 1.0;
        if b.pressure_size {
            brush[2] *= self.pressure.max(0.05);
        }
        if b.pressure_opacity {
            opacity_scale *= self.pressure;
        }
        if b.angle_jitter > 0.0 {
            angle += rnd() * b.angle_jitter * std::f32::consts::PI;
        }
        if b.size_jitter > 0.0 {
            brush[2] *= (1.0 - b.size_jitter * (rnd() * 0.5 + 0.5)).max(0.05);
        }
        if b.position_jitter > 0.0 {
            brush[0] += rnd() * b.position_jitter * brush[2];
            brush[1] += rnd() * b.position_jitter * brush[2];
        }
        if b.opacity_jitter > 0.0 {
            opacity_scale *= 1.0 - b.opacity_jitter * (rnd() * 0.5 + 0.5);
        }
        let copies = matches!(self.tool, Tool::Smudge | Tool::Clone);
        // Smudge and clone read from a point on screen, which a mirrored stroke would get wrong.
        let symmetry = if copies { 0 } else { self.symmetry };
        // Shape 5 draws the picked picture; without one it is a round brush.
        let kind = if b.shape == 5 && self.brush_pics.alpha.is_none() { 0 } else { b.shape };
        let shape = [angle, kind as f32, next_random(&self.rng) * 100.0, symmetry as f32];
        // Where the symmetry plane sits on its axis: the middle of the model.
        let plane = match symmetry {
            0 => 0.0,
            axis => {
                let (lo, hi) = self.mesh.bounds();
                (lo[axis as usize - 1] + hi[axis as usize - 1]) * 0.5
            }
        };
        let opacity = b.opacity * opacity_scale;
        let c = &self.channels;
        let erase = self.tool == Tool::Erase;
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        if copies && target == Target::Content {
            let offset = match self.tool {
                Tool::Clone => self.clone_offset.unwrap_or([0.0; 2]),
                _ => [-dir[0] * brush[2] * b.smudge_distance, -dir[1] * brush[2] * b.smudge_distance],
            };
            return Stamp {
                brush,
                color: [offset[0], offset[1], 0.0, plane],
                values: [0.0, 0.0, opacity, 0.0],
                enables: [flag(c.base), flag(c.metal), flag(c.rough), flag(c.height)],
                shape,
                emissive: [0.0, 0.0, 0.0, flag(c.emissive)],
                opacity: [0.0, flag(c.opacity), 0.0, 0.0],
            };
        }
        match target {
            // Masks: the mask value setting is what gets written (1 reveals, 0 hides); erase hides.
            Target::Mask => Stamp {
                brush,
                color: [0.0, 0.0, 0.0, plane],
                // A capped stroke records coverage by painting 1; the real value goes with the cap.
                values: [if self.stroke_limited { 1.0 } else { self.mask_paint_value(erase) }, 0.0, opacity, 0.0],
                enables: [0.0; 4],
                shape,
                emissive: [0.0; 4],
                opacity: [0.0; 4],
            },
            Target::Content if erase => Stamp {
                brush,
                color: [0.0, 0.0, 0.0, plane],
                values: [0.0, 0.0, opacity, 0.0],
                enables: [1.0, 1.0, 1.0, 1.0],
                shape,
                emissive: [0.0, 0.0, 0.0, 1.0],
                opacity: [0.0, 1.0, 0.0, 0.0],
            },
            Target::Content if self.tool == Tool::Project => Stamp {
                brush,
                color: [0.0, 0.0, 0.0, plane],
                values: [0.0, 0.0, opacity, 0.0],
                // 2 asks the shader for the stencil picture's colour.
                enables: [2.0, 0.0, 0.0, 0.0],
                shape,
                emissive: [0.0; 4],
                opacity: [0.0; 4],
            },
            Target::Content => {
                let lin = c.base_color.map(srgb_to_linear);
                Stamp {
                    brush,
                    color: [lin[0], lin[1], lin[2], plane],
                    values: [c.metallic, c.roughness, opacity, c.height_value],
                    enables: [flag(c.base), flag(c.metal), flag(c.rough), flag(c.height)],
                    shape,
                    emissive: {
                        let e = c.emissive_color.map(srgb_to_linear);
                        [e[0], e[1], e[2], flag(c.emissive)]
                    },
                    opacity: [c.opacity_value, flag(c.opacity), 0.0, 0.0],
                }
            }
        }
    }

    /// Advance the stroke to `to`, emitting evenly spaced stamps along the path.
    /// Start a stroke at `from` without stamping there, so the next `stroke_to` draws a line out of it.
    /// Cap the stroke that just began at the brush's stroke opacity, where that makes sense.
    pub(crate) fn push_stroke_limit(&mut self, layer: NodeId, target: Target) {
        let k = self.brush.stroke_opacity;
        let tool_ok = matches!(self.tool, Tool::Paint | Tool::Project | Tool::Spray) || (self.tool == Tool::Erase && target == Target::Mask);
        self.stroke_limited = k < 0.999 && tool_ok;
        if self.stroke_limited {
            let mask_value = self.mask_paint_value(self.tool == Tool::Erase);
            self.pending.push(PaintOp::StrokeOpacity { layer, target, opacity: k, mask_value });
        }
    }

    /// Remember the colour being painted with, for the swatch strip.
    pub(crate) fn note_color(&mut self) {
        if self.channels.base {
            push_recent(&mut self.recent_colors, self.channels.base_color);
        }
    }

    pub(crate) fn begin_line(&mut self, from: [f32; 2], ppp: f32, layer: NodeId, target: Target) {
        let spacing = (self.brush.radius_pts * ppp * self.brush.spacing).max(1.0);
        self.stroke = Stroke { active: true, last_px: from, next_in: spacing };
        self.pending.push(PaintOp::BeginStroke { layer, target });
        self.push_hist(Hist::Stroke);
        self.push_stroke_limit(layer, target);
    }

    /// Lazy mouse: where the brush goes when the cursor is at `cursor`. The brush only moves once
    /// the cursor pulls the string taut, so the stroke smooths out hand wobble.
    pub(crate) fn lazy_follow(&mut self, cursor: [f32; 2], ppp: f32) -> [f32; 2] {
        let string = self.brush.lazy_radius * ppp;
        if string <= 0.0 || !self.stroke.active {
            self.lazy_pos = Some(cursor);
            return cursor;
        }
        let p = lazy_step(self.lazy_pos.unwrap_or(cursor), cursor, string);
        self.lazy_pos = Some(p);
        p
    }

    pub(crate) fn stroke_to(&mut self, to: [f32; 2], ppp: f32, layer: NodeId, target: Target, out: &mut Vec<Stamp>) {
        let spacing = (self.brush.radius_pts * ppp * self.brush.spacing).max(1.0);
        if !self.stroke.active {
            self.stroke = Stroke { active: true, last_px: to, next_in: spacing };
            self.pending.push(PaintOp::BeginStroke { layer, target });
            self.push_hist(Hist::Stroke);
            self.push_stroke_limit(layer, target);
            if self.tool == Tool::Paint && target == Target::Content {
                self.note_color();
            }
            self.push_dabs([to[0], to[1], self.brush.radius_pts * ppp, self.brush.hardness], target, [0.0; 2], out);
            return;
        }
        let from = self.stroke.last_px;
        let delta = [to[0] - from[0], to[1] - from[1]];
        let dist = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
        if dist <= f32::EPSILON {
            return;
        }
        let dir = [delta[0] / dist, delta[1] / dist];
        let mut t = self.stroke.next_in;
        while t <= dist && out.len() < MAX_STAMPS {
            self.push_dabs([from[0] + dir[0] * t, from[1] + dir[1] * t, self.brush.radius_pts * ppp, self.brush.hardness], target, dir, out);
            t += spacing;
        }
        self.stroke.next_in = t - dist;
        self.stroke.last_px = to;
    }

    /// Like [`App::stroke_to`] in UV space: `to` is a UV position and `radius` is in UV units.
    pub(crate) fn stroke_to_uv(&mut self, to: [f32; 2], radius: f32, layer: NodeId, target: Target, out: &mut Vec<Stamp>) {
        let spacing = (radius * self.brush.spacing).max(1e-5);
        let hardness = self.brush.hardness;
        let at = move |p: [f32; 2]| [p[0], p[1], radius, hardness];
        if !self.stroke.active {
            self.stroke = Stroke { active: true, last_px: to, next_in: spacing };
            self.pending.push(PaintOp::BeginStroke { layer, target });
            self.push_hist(Hist::Stroke);
            self.push_stroke_limit(layer, target);
            self.push_dabs(at(to), target, [0.0; 2], out);
            return;
        }
        let from = self.stroke.last_px;
        let delta = [to[0] - from[0], to[1] - from[1]];
        let dist = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
        if dist <= f32::EPSILON {
            return;
        }
        let dir = [delta[0] / dist, delta[1] / dist];
        let mut t = self.stroke.next_in;
        while t <= dist && out.len() < MAX_STAMPS {
            self.push_dabs(at([from[0] + dir[0] * t, from[1] + dir[1] * t]), target, dir, out);
            t += spacing;
        }
        self.stroke.next_in = t - dist;
        self.stroke.last_px = to;
    }

    /// The UV positions of the triangles (three per triangle) the click along a ray selects, by the
    /// fill scope, in the active texture set.
    pub(crate) fn picked_triangles(&mut self, origin: glam::Vec3, dir: glam::Vec3) -> Option<(Vec<usize>, Vec<[f32; 2]>)> {
        let active = self.active;
        let hit = self.mesh.raycast_triangle_with(origin, dir, |s| s == active, self.ray_accept());
        let Some((set, first)) = hit else {
            self.status = "No model under the cursor.".into();
            return None;
        };
        self.region_of(set, first)
    }

    /// Like [`App::picked_triangles`] for a point in UV space (the UV view), in the active set.
    pub(crate) fn picked_triangles_uv(&mut self, uv: [f32; 2]) -> Option<(Vec<usize>, Vec<[f32; 2]>)> {
        let r = self.mesh.set_ranges().get(self.active).cloned()?;
        let corner = |i: usize| self.mesh.vertices[self.mesh.indices[i] as usize].uv;
        let inside = |t: usize| uv_in_triangle(uv, corner(t), corner(t + 1), corner(t + 2));
        let first = (r.first_index as usize..(r.first_index + r.index_count) as usize).step_by(3).find(|&t| inside(t));
        let Some(first) = first else {
            self.status = "No polygon under the cursor.".into();
            return None;
        };
        self.region_of(self.active, first)
    }

    /// The triangles of the fill scope around the triangle at `first`, with their UVs.
    pub(crate) fn region_of(&mut self, set: usize, first: usize) -> Option<(Vec<usize>, Vec<[f32; 2]>)> {
        let firsts: Vec<usize> = match self.fill_scope {
            FillScope::Triangle => vec![first],
            FillScope::Face => self.mesh.connected_triangles(first, op_mesh::Connect::FlatFace(8.0)),
            FillScope::UvIsland => self.mesh.connected_triangles(first, op_mesh::Connect::UvIsland),
            FillScope::MeshPart => self.mesh.connected_triangles(first, op_mesh::Connect::MeshPart),
            FillScope::TextureSet => {
                let r = &self.mesh.set_ranges()[set];
                (r.first_index as usize..(r.first_index + r.index_count) as usize).step_by(3).collect()
            }
        };
        if firsts.is_empty() {
            return None;
        }
        let uvs = firsts.iter().flat_map(|&t| (0..3).map(move |c| t + c)).map(|i| self.mesh.vertices[self.mesh.indices[i] as usize].uv).collect();
        Some((firsts, uvs))
    }

    /// The test a ray hit has to pass to count as the surface the user sees: not a part they hid and
    /// not cut away by the section plane.
    pub(crate) fn ray_accept(&self) -> impl Fn(usize, glam::Vec3) -> bool + '_ {
        let plane = self.section_plane();
        move |first, hit| hit_is_visible(&self.hidden_tris, plane, first, hit)
    }

    /// Show every part of the model again.
    pub(crate) fn show_all_parts(&mut self) {
        self.pending.push(PaintOp::ShowAll);
        let ranges = self.mesh.set_ranges();
        if let Some(r) = ranges.get(self.active) {
            self.hidden_tris.retain(|t| !(r.first_index as usize..(r.first_index + r.index_count) as usize).contains(t));
        }
    }

    /// Hide (or, with `show`, reveal again) the part of the model a click along a ray lands on.
    pub(crate) fn hide_at(&mut self, origin: glam::Vec3, dir: glam::Vec3, show: bool) {
        let Some((firsts, uvs)) = self.picked_triangles(origin, dir) else { return };
        self.status = format!("{} {} triangle(s). Show all parts in Properties - Brush.", if show { "Showed" } else { "Hid" }, firsts.len());
        for t in firsts {
            if show {
                self.hidden_tris.remove(&t);
            } else {
                self.hidden_tris.insert(t);
            }
        }
        self.pending.push(PaintOp::Hide { uvs, hidden: !show });
    }

    /// A fill of `uvs` (three per triangle) with the paint colour and channels, or on a mask with
    /// white (black if `hide`).
    pub(crate) fn fill_op(&self, layer: NodeId, target: Target, uvs: Vec<[f32; 2]>, hide: bool) -> PaintOp {
        let c = &self.channels;
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        match target {
            Target::Mask => {
                // The same value as a mask stroke would write; shift writes the opposite.
                let v = self.mask_paint_value(false);
                PaintOp::Fill { layer, target, uvs, color: [0.0; 3], values: [if hide { 1.0 - v } else { v }, 0.0, self.brush.opacity, 0.0], enables: [0.0; 4], emissive: [0.0; 4], opacity: [0.0; 2] }
            }
            Target::Content => PaintOp::Fill {
                layer,
                target,
                uvs,
                color: c.base_color.map(srgb_to_linear),
                values: [c.metallic, c.roughness, self.brush.opacity, c.height_value],
                enables: [flag(c.base), flag(c.metal), flag(c.rough), flag(c.height)],
                emissive: {
                    let e = c.emissive_color.map(srgb_to_linear);
                    [e[0], e[1], e[2], flag(c.emissive)]
                },
                opacity: [c.opacity_value, flag(c.opacity)],
            },
        }
    }

    /// Dragging the Fill tool: fill what the pointer passes over, each region once, as one undo step.
    /// `hide` makes mask fills black.
    pub(crate) fn fill_drag_at(&mut self, origin: glam::Vec3, dir: glam::Vec3, hide: bool) {
        let picked = self.picked_triangles(origin, dir);
        self.fill_drag_picked(picked, hide);
    }

    /// One step of a Fill drag: fill what the pointer picked, unless it is already done.
    pub(crate) fn fill_drag_picked(&mut self, picked: Option<(Vec<usize>, Vec<[f32; 2]>)>, hide: bool) {
        let (layer, target) = match self.paint_target() {
            Ok(t) => t,
            Err(msg) => {
                self.status = msg.to_string();
                return;
            }
        };
        let Some((firsts, uvs)) = picked else { return };
        let Some(key) = firsts.iter().min().copied() else { return };
        let Some(drag) = self.fill_drag.as_mut() else { return };
        if drag.layer != layer || drag.target != target || !drag.done.insert(key) {
            return;
        }
        let op = self.fill_op(layer, target, uvs, hide);
        self.pending.push(op);
        self.thumbs_dirty();
    }

    /// Start a Fill drag at `at`: one undo step for everything it fills.
    pub(crate) fn begin_fill_drag(&mut self, at: egui::Pos2, in_uv: bool) -> bool {
        let (layer, target) = match self.paint_target() {
            Ok(t) => t,
            Err(msg) => {
                self.status = msg.to_string();
                return false;
            }
        };
        self.pending.push(PaintOp::BeginStroke { layer, target });
        self.push_hist(Hist::Stroke);
        self.fill_drag = Some(FillDrag { layer, target, done: Default::default(), last: at, in_uv });
        true
    }

    /// Fill what the click at `ray` (origin, direction) lands on with the paint colour and channels
    /// (or, on a mask, with white; `hide` makes it black).
    pub(crate) fn fill_at(&mut self, origin: glam::Vec3, dir: glam::Vec3, hide: bool) {
        let picked = self.picked_triangles(origin, dir);
        self.fill_picked(picked, hide);
    }

    /// Fill what a click picked (see [`App::fill_at`]).
    pub(crate) fn fill_picked(&mut self, picked: Option<(Vec<usize>, Vec<[f32; 2]>)>, hide: bool) {
        let (layer, target) = match self.paint_target() {
            Ok(t) => t,
            Err(msg) => {
                self.status = msg.to_string();
                return;
            }
        };
        let Some((_, uvs)) = picked else { return };
        let triangles = uvs.len() / 3;
        let op = self.fill_op(layer, target, uvs, hide);
        self.stroke.active = false;
        self.pending.push(PaintOp::BeginStroke { layer, target });
        self.pending.push(op);
        self.push_hist(Hist::Stroke);
        self.thumbs_dirty();
        self.status = format!("Filled {triangles} triangle(s).");
    }

    /// The section plane for the shaders: the model is cut away where `dot(position, xyz) > w`.
    pub(crate) fn section_plane(&self) -> [f32; 4] {
        let (axis, at, flip) = self.section;
        if axis == 0 {
            return [0.0; 4];
        }
        let (lo, hi) = self.mesh.bounds();
        let i = axis as usize - 1;
        let position = lo[i] + (hi[i] - lo[i]) * at.clamp(0.0, 1.0);
        let mut n = [0.0f32; 3];
        n[i] = 1.0;
        if flip {
            n[i] = -1.0;
            return [n[0], n[1], n[2], -position];
        }
        [n[0], n[1], n[2], position]
    }

    /// The Fill tool on the selected layer's mask, over mesh parts: the layer shows only where the
    /// user clicks. A layer without a mask gets a black one, so it starts hidden everywhere.
    pub(crate) fn use_geometry_mask(&mut self) {
        let Some(id) = self.selected.filter(|id| self.doc.find(*id).is_some()) else {
            self.status = "Select a layer to give it a geometry mask.".into();
            return;
        };
        if self.doc.find(id).is_some_and(|n| n.mask.is_none()) {
            self.edit(|d| {
                if let Some(n) = d.find_mut(id) {
                    n.mask = Some(Mask::new(false));
                }
            });
        }
        self.quick_edit = false;
        (self.tool, self.target, self.fill_scope, self.mask_value) = (Tool::Fill, Target::Mask, FillScope::MeshPart, None);
        self.status = "Geometry mask: click a part of the model to show the layer there (Shift hides it); G goes back to the Fill tool.".into();
    }

    pub(crate) fn clear_target(&mut self) {
        match self.paint_target() {
            Ok((layer, target)) => {
                self.pending.push(PaintOp::BeginStroke { layer, target });
                self.pending.push(PaintOp::Clear { layer, target });
                self.push_hist(Hist::Stroke);
            }
            Err(msg) => self.status = msg.to_string(),
        }
    }
}
