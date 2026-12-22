//! Mesh-map baking: ambient occlusion, curvature, thickness, position, world and
//! tangent-space normals, bent normals, height and piece ids, rendered into UV space.
//!
//! Every texel covered by the low-poly UV layout is shaded by casting rays against the
//! "target" geometry: the optional high-poly mesh, or the low-poly mesh itself. Sampling
//! patterns are seeded per texel, so a bake is reproducible regardless of thread scheduling.

mod bvh;
mod geom;
pub mod render;

use bvh::{Bvh, Ray};
use geom::Geometry;
use glam::Vec3;
use op_core::{BakedMap, MeshMap};
use op_mesh::Mesh;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

pub const MAX_SIZE: u32 = 8192;

#[derive(Debug, Clone)]
pub struct BakeSettings {
    /// Output resolution (square).
    pub size: u32,
    pub maps: Vec<MeshMap>,
    /// Rays per texel for ambient occlusion, bent normals and thickness.
    pub samples: u32,
    /// Occluders farther than this (fraction of the mesh's bounding-box diagonal) are ignored.
    pub ao_distance: f32,
    /// Rays longer than this (fraction of the diagonal) count as maximally thick.
    pub thickness_distance: f32,
    /// Multiplier for the curvature map contrast.
    pub curvature_strength: f32,
    /// How far in front of / behind the low-poly surface the high-poly mesh is searched
    /// (fractions of the diagonal). Also sets the height range.
    pub cage_front: f32,
    pub cage_rear: f32,
    /// Texels of padding added around UV islands: the nearest shaded values are copied
    /// outward so filtering, blurring and mip-mapping never pull in empty space.
    pub padding: u32,
}

impl Default for BakeSettings {
    fn default() -> Self {
        Self {
            size: 1024,
            maps: MeshMap::ALL.to_vec(),
            samples: 32,
            ao_distance: 0.1,
            thickness_distance: 0.25,
            curvature_strength: 1.0,
            cage_front: 0.05,
            cage_rear: 0.05,
            padding: 16,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum BakeError {
    #[error("{0}")]
    Invalid(String),
    #[error("the bake was cancelled")]
    Cancelled,
}

/// Shared between the baking thread and the UI.
#[derive(Debug, Default)]
pub struct Progress {
    rows_done: AtomicU32,
    rows_total: AtomicU32,
    cancel: AtomicBool,
}

impl Progress {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// 0.0 ..= 1.0
    pub fn fraction(&self) -> f32 {
        let total = self.rows_total.load(Ordering::Relaxed);
        if total == 0 { 0.0 } else { self.rows_done.load(Ordering::Relaxed) as f32 / total as f32 }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

pub struct BakeResult {
    pub size: u32,
    pub maps: HashMap<MeshMap, BakedMap>,
    /// Texels that were shaded (covered by some triangle's UV footprint).
    pub covered: usize,
}

/// One UV texel's owner triangle and barycentric weights of its vertices 1 and 2.
#[derive(Clone, Copy)]
struct Sample {
    tri: u32,
    w1: f32,
    w2: f32,
}

const NONE: u32 = u32::MAX;

/// Rasterise every triangle's UV footprint. When footprints overlap the last triangle wins.
fn rasterize(geo: &Geometry, size: u32) -> Vec<Sample> {
    let s = size as usize;
    let sf = size as f32;
    let mut out = vec![Sample { tri: NONE, w1: 0.0, w2: 0.0 }; s * s];
    for (ti, tri) in geo.tris.iter().enumerate() {
        let p: [[f32; 2]; 3] = tri.map(|i| {
            let uv = geo.uvs[i as usize];
            [uv.x * sf, uv.y * sf]
        });
        if p.iter().flatten().any(|v| !v.is_finite()) {
            continue;
        }
        let edge = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        let area = edge(p[0], p[1], p[2]);
        if area.abs() < 1e-9 {
            continue;
        }
        let lo = |k: usize| p.iter().map(|q| q[k]).fold(f32::INFINITY, f32::min).floor().max(0.0) as usize;
        let hi = |k: usize| (p.iter().map(|q| q[k]).fold(f32::NEG_INFINITY, f32::max).ceil().max(0.0) as usize).min(s - 1);
        let eps = -1e-4;
        for y in lo(1)..=hi(1) {
            for x in lo(0)..=hi(0) {
                let c = [x as f32 + 0.5, y as f32 + 0.5];
                let w0 = edge(p[1], p[2], c) / area;
                let w1 = edge(p[2], p[0], c) / area;
                let w2 = edge(p[0], p[1], c) / area;
                if w0 >= eps && w1 >= eps && w2 >= eps {
                    out[y * s + x] = Sample { tri: ti as u32, w1, w2 };
                }
            }
        }
    }
    out
}

/// Copy shaded values outward into uncovered texels, `iterations` texels deep. All maps are
/// filled together; each new texel is the average of the already-filled texels around it.
/// Work is proportional to the padded area, not to `iterations * size * size`.
fn pad_edges(bufs: &mut [Vec<u16>], channels: &[usize], covered: &[bool], size: usize, iterations: u32) {
    if iterations == 0 || bufs.is_empty() {
        return;
    }
    let mut filled = covered.to_vec();
    let neighbours = |i: usize| {
        let (x, y) = ((i % size) as i64, (i / size) as i64);
        (-1i64..=1).flat_map(move |dy| (-1i64..=1).map(move |dx| (dx, dy))).filter_map(move |(dx, dy)| {
            let (nx, ny) = (x + dx, y + dy);
            ((dx, dy) != (0, 0) && nx >= 0 && ny >= 0 && nx < size as i64 && ny < size as i64).then(|| ny as usize * size + nx as usize)
        })
    };
    // First frontier: empty texels that touch a filled one.
    let mut queued = vec![false; filled.len()];
    let mut frontier: Vec<usize> = Vec::new();
    for i in 0..filled.len() {
        if !filled[i] && neighbours(i).any(|n| filled[n]) {
            queued[i] = true;
            frontier.push(i);
        }
    }
    for _ in 0..iterations {
        if frontier.is_empty() {
            break;
        }
        // Compute the whole wave from the previous state, then write it.
        let wave: Vec<(usize, Vec<u16>)> = frontier
            .iter()
            .map(|&i| {
                let src: Vec<usize> = neighbours(i).filter(|&n| filled[n]).collect();
                let mut vals = Vec::new();
                for (buf, &c) in bufs.iter().zip(channels) {
                    for k in 0..c {
                        let sum: u32 = src.iter().map(|&n| buf[n * c + k] as u32).sum();
                        vals.push(((sum + src.len() as u32 / 2) / src.len() as u32) as u16);
                    }
                }
                (i, vals)
            })
            .collect();
        let mut next = Vec::new();
        for (i, vals) in wave {
            let mut at = 0;
            for (buf, &c) in bufs.iter_mut().zip(channels) {
                buf[i * c..(i + 1) * c].copy_from_slice(&vals[at..at + c]);
                at += c;
            }
            filled[i] = true;
            for n in neighbours(i) {
                if !filled[n] && !queued[n] {
                    queued[n] = true;
                    next.push(n);
                }
            }
        }
        frontier = next;
    }
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn unit_float(x: u64) -> f32 {
    ((x >> 40) as f32) / (1u64 << 24) as f32
}

fn radical_inverse(mut i: u32) -> f32 {
    i = i.rotate_right(16);
    i = ((i & 0x5555_5555) << 1) | ((i & 0xaaaa_aaaa) >> 1);
    i = ((i & 0x3333_3333) << 2) | ((i & 0xcccc_cccc) >> 2);
    i = ((i & 0x0f0f_0f0f) << 4) | ((i & 0xf0f0_f0f0) >> 4);
    i = ((i & 0x00ff_00ff) << 8) | ((i & 0xff00_ff00) >> 8);
    i as f32 * 2.328_306_4e-10
}

/// Cosine-weighted direction in the local frame (z = along the normal).
fn cosine_dir(u1: f32, u2: f32) -> Vec3 {
    let r = u1.sqrt();
    let phi = std::f32::consts::TAU * u2;
    Vec3::new(r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt())
}

fn hue_color(h: f32) -> [f32; 3] {
    let (s, v) = (0.55, 0.95);
    let k = |n: f32| {
        let kk = (n + h * 6.0) % 6.0;
        v - v * s * kk.min(4.0 - kk).clamp(0.0, 1.0)
    };
    [k(5.0), k(3.0), k(1.0)]
}

/// Surface point and orthonormal frame at a texel.
struct Surface {
    p: Vec3,
    n: Vec3,
    t: Vec3,
    b: Vec3,
}

struct Context<'a> {
    geo: &'a Geometry,
    high: Option<&'a Geometry>,
    target: Bvh,
    settings: &'a BakeSettings,
    diag: f32,
    bias: f32,
    extent: Vec3,
    wants_rays: bool,
    wants_thickness: bool,
    wants_high: bool,
}

impl Context<'_> {
    fn surface(&self, s: Sample) -> Surface {
        let tri = self.geo.tris[s.tri as usize].map(|i| i as usize);
        let w = [1.0 - s.w1 - s.w2, s.w1, s.w2];
        let mix = |v: &[Vec3]| v[tri[0]] * w[0] + v[tri[1]] * w[1] + v[tri[2]] * w[2];
        let p = mix(&self.geo.positions);
        let face = self.geo.face_normal(s.tri as usize);
        let mut n = mix(&self.geo.normals).normalize_or_zero();
        if n == Vec3::ZERO {
            n = if face == Vec3::ZERO { Vec3::Z } else { face };
        }
        let tangent = mix(&self.geo.tangents);
        let mut t = (tangent - n * n.dot(tangent)).normalize_or_zero();
        if t == Vec3::ZERO {
            let helper = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            t = (helper - n * n.dot(helper)).normalize_or_zero();
        }
        let hand: f32 = tri.iter().map(|&i| self.geo.handedness[i]).sum();
        let b = n.cross(t) * if hand < 0.0 { -1.0 } else { 1.0 };
        Surface { p, n, t, b }
    }

    fn shade(&self, x: u32, y: u32, s: Sample, maps: &[MeshMap], out: &mut Vec<u16>) {
        let sf = self.surface(s);
        let seed = splitmix(((y as u64) << 32) | x as u64);
        let (rx, ry) = (unit_float(splitmix(seed ^ 1)), unit_float(splitmix(seed ^ 2)));
        let n_samples = self.settings.samples.max(1);

        // Hemisphere visibility: used by AO and bent normals.
        let (mut ao, mut bent) = (1.0, sf.n);
        if self.wants_rays {
            let max_d = self.settings.ao_distance * self.diag;
            let (mut free, mut acc) = (0u32, Vec3::ZERO);
            for i in 0..n_samples {
                let u1 = (((i as f32 + 0.5) / n_samples as f32) + rx).fract();
                let u2 = (radical_inverse(i) + ry).fract();
                let l = cosine_dir(u1, u2);
                let dir = sf.t * l.x + sf.b * l.y + sf.n * l.z;
                let ray = Ray { origin: sf.p + sf.n * self.bias, dir, tmin: 0.0, tmax: max_d };
                if !self.target.any_hit(&ray) {
                    free += 1;
                    acc += dir;
                }
            }
            ao = free as f32 / n_samples as f32;
            if acc.length_squared() > 1e-12 {
                bent = acc.normalize();
            }
        }

        let thickness = if self.wants_thickness {
            let max_d = self.settings.thickness_distance * self.diag;
            let mut sum = 0.0;
            for i in 0..n_samples {
                let u1 = (((i as f32 + 0.5) / n_samples as f32) + ry).fract();
                let u2 = (radical_inverse(i) + rx).fract();
                let l = cosine_dir(u1, u2);
                let dir = sf.t * l.x + sf.b * l.y - sf.n * l.z;
                let ray = Ray { origin: sf.p - sf.n * self.bias, dir, tmin: 0.0, tmax: max_d };
                sum += self.target.closest_hit(&ray).map_or(max_d, |h| h.t.min(max_d));
            }
            sum / n_samples as f32 / max_d
        } else {
            0.0
        };

        // High-poly projection: detail normal, height and coverage.
        let (mut detail_n, mut height, mut opacity) = (Vec3::Z, 0.5, 1.0);
        if self.wants_high {
            if let Some(high) = self.high {
                let front = self.settings.cage_front * self.diag;
                let rear = self.settings.cage_rear * self.diag;
                let ray = Ray { origin: sf.p + sf.n * front, dir: -sf.n, tmin: 0.0, tmax: front + rear };
                match self.target.closest_hit(&ray) {
                    Some(h) => {
                        let tri = high.tris[h.tri as usize].map(|i| i as usize);
                        let w = [1.0 - h.u - h.v, h.u, h.v];
                        let mut nh = (high.normals[tri[0]] * w[0] + high.normals[tri[1]] * w[1] + high.normals[tri[2]] * w[2])
                            .normalize_or_zero();
                        if nh == Vec3::ZERO {
                            nh = high.face_normal(h.tri as usize);
                        }
                        detail_n = Vec3::new(nh.dot(sf.t), nh.dot(sf.b), nh.dot(sf.n)).normalize_or_zero();
                        let range = front.max(rear).max(1e-9);
                        height = 0.5 + 0.5 * ((front - h.t) / range).clamp(-1.0, 1.0);
                    }
                    None => opacity = 0.0,
                }
            }
        }

        for map in maps {
            let v: [f32; 3] = match map {
                MeshMap::Position => {
                    let q = (sf.p - self.geo.min) / self.extent;
                    [q.x, q.y, q.z]
                }
                MeshMap::WorldSpaceNormal => [sf.n.x * 0.5 + 0.5, sf.n.y * 0.5 + 0.5, sf.n.z * 0.5 + 0.5],
                MeshMap::AmbientOcclusion => [ao; 3],
                MeshMap::Thickness => [thickness; 3],
                MeshMap::Curvature => {
                    let tri = self.geo.tris[s.tri as usize].map(|i| i as usize);
                    let w = [1.0 - s.w1 - s.w2, s.w1, s.w2];
                    let k: f32 = (0..3).map(|c| self.geo.curvature[tri[c]] * w[c]).sum();
                    let c = k * self.diag * 0.1 * self.settings.curvature_strength;
                    [0.5 + 0.5 * c.clamp(-1.0, 1.0); 3]
                }
                MeshMap::NormalBase => [detail_n.x * 0.5 + 0.5, detail_n.y * 0.5 + 0.5, detail_n.z * 0.5 + 0.5],
                MeshMap::HeightBase => [height; 3],
                MeshMap::OpacityBase => [opacity; 3],
                MeshMap::BentNormals => {
                    let l = Vec3::new(bent.dot(sf.t), bent.dot(sf.b), bent.dot(sf.n));
                    [l.x * 0.5 + 0.5, l.y * 0.5 + 0.5, l.z * 0.5 + 0.5]
                }
                MeshMap::Id => {
                    let h = unit_float(splitmix(self.geo.piece[s.tri as usize] as u64 ^ 0x1d));
                    hue_color(h)
                }
            };
            for c in 0..map.channels() as usize {
                out.push(BakedMap::quantize(v[c]));
            }
        }
    }
}

fn validate(low: &Mesh, high: Option<&Mesh>, settings: &BakeSettings) -> Result<(), BakeError> {
    let bad = |m: String| Err(BakeError::Invalid(m));
    if settings.size == 0 || settings.size > MAX_SIZE {
        return bad(format!("size must be between 1 and {MAX_SIZE}"));
    }
    if settings.maps.is_empty() {
        return bad("no maps selected".into());
    }
    if low.indices.len() < 3 || !low.indices.len().is_multiple_of(3) {
        return bad("the mesh has no triangles".into());
    }
    if low.indices.iter().any(|&i| i as usize >= low.vertices.len()) {
        return bad("the mesh has out-of-range indices".into());
    }
    if let Some(h) = high {
        if h.indices.len() < 3 || h.indices.len() % 3 != 0 || h.indices.iter().any(|&i| i as usize >= h.vertices.len()) {
            return bad("the high-poly mesh is empty or invalid".into());
        }
    }
    let frac = |v: f32, name: &str| {
        if v.is_finite() && v > 0.0 { Ok(()) } else { Err(BakeError::Invalid(format!("{name} must be a positive number"))) }
    };
    frac(settings.ao_distance, "AO distance")?;
    frac(settings.thickness_distance, "thickness distance")?;
    frac(settings.cage_front, "front distance")?;
    frac(settings.cage_rear, "rear distance")?;
    if !settings.curvature_strength.is_finite() {
        return bad("curvature strength must be a number".into());
    }
    let rays = settings.maps.iter().any(|m| matches!(m, MeshMap::AmbientOcclusion | MeshMap::BentNormals | MeshMap::Thickness));
    if rays && settings.samples == 0 {
        return bad("at least one ray sample is needed".into());
    }
    Ok(())
}

/// Bake `settings.maps` for `low`. When `high` is given, normals, height and opacity are
/// projected from it, and rays for AO / thickness are cast against it.
pub fn bake(low: &Mesh, high: Option<&Mesh>, settings: &BakeSettings, progress: &Progress) -> Result<BakeResult, BakeError> {
    bake_with_occluders(low, high, None, settings, progress)
}

/// Like [`bake`], for one part of a larger model. `low` is the part being baked and `occluders` the
/// whole model it sits in: ambient occlusion and thickness rays are cast against the whole model
/// (so one material is shadowed by its neighbours) and distances are relative to its size.
/// Ignored when a high-poly mesh is given.
pub fn bake_with_occluders(
    low: &Mesh,
    high: Option<&Mesh>,
    occluders: Option<&Mesh>,
    settings: &BakeSettings,
    progress: &Progress,
) -> Result<BakeResult, BakeError> {
    validate(low, high, settings)?;
    let mut geo = Geometry::new(low);
    let high_geo = high.map(Geometry::new);
    let occluder_geo = occluders.map(Geometry::new);
    if let Some(whole) = &occluder_geo {
        geo.adopt_curvature(whole);
    }
    // Rays only go to the whole model when there is no high-poly mesh to take precedence.
    let occluder_geo = occluder_geo.filter(|_| high.is_none());
    let target_geo = high_geo.as_ref().or(occluder_geo.as_ref()).unwrap_or(&geo);
    let diag = occluder_geo.as_ref().map_or_else(|| geo.diagonal(), |g| g.diagonal());
    let ctx = Context {
        geo: &geo,
        high: high_geo.as_ref(),
        target: Bvh::build(&target_geo.triangles()),
        settings,
        diag,
        bias: (diag * 1e-4).max(1e-7),
        extent: (geo.max - geo.min).max(Vec3::splat(1e-9)),
        wants_rays: settings.maps.iter().any(|m| matches!(m, MeshMap::AmbientOcclusion | MeshMap::BentNormals)),
        wants_thickness: settings.maps.contains(&MeshMap::Thickness),
        wants_high: settings
            .maps
            .iter()
            .any(|m| matches!(m, MeshMap::NormalBase | MeshMap::HeightBase | MeshMap::OpacityBase)),
    };

    let size = settings.size;
    let samples = rasterize(&geo, size);
    progress.rows_done.store(0, Ordering::Relaxed);
    progress.rows_total.store(size, Ordering::Relaxed);

    let maps = &settings.maps;
    let per_texel: usize = maps.iter().map(|m| m.channels() as usize).sum();
    let rows: Vec<Option<Vec<u16>>> = (0..size)
        .into_par_iter()
        .map(|y| {
            if progress.is_cancelled() {
                return None;
            }
            // Uncovered texels stay zero; the exporter pads them from their neighbours.
            let mut row = Vec::with_capacity(size as usize * per_texel);
            for x in 0..size {
                let s = samples[(y * size + x) as usize];
                if s.tri == NONE {
                    row.extend(std::iter::repeat_n(0u16, per_texel));
                } else {
                    ctx.shade(x, y, s, maps, &mut row);
                }
            }
            progress.rows_done.fetch_add(1, Ordering::Relaxed);
            Some(row)
        })
        .collect();
    if rows.iter().any(Option::is_none) || progress.is_cancelled() {
        return Err(BakeError::Cancelled);
    }

    // De-interleave into one buffer per map.
    let n = size as usize * size as usize;
    let mut bufs: Vec<Vec<u16>> = maps.iter().map(|m| Vec::with_capacity(n * m.channels() as usize)).collect();
    for row in rows.into_iter().flatten() {
        for texel in row.chunks_exact(per_texel) {
            let mut at = 0;
            for (buf, map) in bufs.iter_mut().zip(maps) {
                let c = map.channels() as usize;
                buf.extend_from_slice(&texel[at..at + c]);
                at += c;
            }
        }
    }
    let covered_mask: Vec<bool> = samples.iter().map(|s| s.tri != NONE).collect();
    let channels: Vec<usize> = maps.iter().map(|m| m.channels() as usize).collect();
    pad_edges(&mut bufs, &channels, &covered_mask, size as usize, settings.padding);
    let mut result = HashMap::new();
    for (map, data) in maps.iter().zip(bufs) {
        let baked = BakedMap::new(size, map.channels(), data).map_err(BakeError::Invalid)?;
        result.insert(*map, baked);
    }
    let covered = covered_mask.iter().filter(|c| **c).count();
    Ok(BakeResult { size, maps: result, covered })
}

#[cfg(test)]
mod tests;
