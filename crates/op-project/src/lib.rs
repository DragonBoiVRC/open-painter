//! Project files (`.opproj`): a zip container holding the mesh and, for each texture set, its layer
//! document and raw paint textures. Lossless: textures are the GPU texel bytes, unchanged.
//!
//! Layout (version 4):
//!   manifest.json                          format id, version, mesh name, one entry per texture set
//!   mesh.bin                               `op_mesh::Mesh::to_bytes` (carries the set names and ranges)
//!   sets/<set>/tiles/<tile>/textures/<node>_<kind>.raw  one entry per paint channel / mask of that tile
//!   sets/<set>/tiles/<tile>/bakes/<map>.raw             one entry per baked mesh map (u16 little endian)
//!
//! Version 3 had one tile per set (`sets/<set>/textures/`); versions 1 and 2 held a single set at the top
//! level (`textures/`, `bakes/`). All still load.
//!
//! Saving is atomic (temp file + rename) so a crash or full disk while saving, or
//! autosaving, never destroys the previous good file. Loading treats the file as
//! untrusted: every size is checked against what the manifest implies before any
//! allocation, and entry names are derived by us, never taken from the file.

use op_core::{BakedMap, Document, MeshMap, Node, NodeId, NodeKind};
use op_mesh::Mesh;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const FORMAT_ID: &str = "open-painter-project";
/// Version 4 stores each texture set's paint per UV tile; versions 1 (no baked maps), 2 (one set) and 3
/// (several sets, one tile each) remain readable.
pub const FORMAT_VERSION: u32 = 4;
pub const EXTENSION: &str = "opproj";
const MAX_TEXTURE_SIZE: u32 = 8192;
const MAX_BAKE_BYTES: usize = 8192 * 8192 * 3 * 2;
const MAX_MANIFEST_BYTES: u64 = 64 << 20;
const MAX_MESH_BYTES: u64 = 1 << 30;
const MAX_SETS: usize = 4096;
const MAX_IMAGES: usize = 4096;
const MAX_IMAGE_BYTES: u64 = 256 << 20;

#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a valid project file: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("invalid manifest: {0}")]
    Manifest(#[from] serde_json::Error),
    #[error("invalid mesh: {0}")]
    Mesh(#[from] op_mesh::MeshError),
    #[error("{0}")]
    Invalid(String),
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, ProjectError> {
    Err(ProjectError::Invalid(msg.into()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlobKind {
    /// RGBA16F, premultiplied.
    Base,
    /// RG8: (value * coverage, coverage).
    Metal,
    Rough,
    /// RG8 like the others: (height * coverage, coverage); 0.5 is flat.
    Height,
    /// RGBA16F, premultiplied, like `Base`: light the surface gives off.
    Emissive,
    /// RG8: (opacity * coverage, coverage).
    Opacity,
    /// R8 mask.
    Mask,
}

impl BlobKind {
    pub fn bytes_per_texel(self) -> usize {
        match self {
            BlobKind::Base | BlobKind::Emissive => 8,
            BlobKind::Metal | BlobKind::Rough | BlobKind::Height | BlobKind::Opacity => 2,
            BlobKind::Mask => 1,
        }
    }

    fn name(self) -> &'static str {
        match self {
            BlobKind::Base => "base",
            BlobKind::Metal => "metal",
            BlobKind::Rough => "rough",
            BlobKind::Height => "height",
            BlobKind::Emissive => "emissive",
            BlobKind::Opacity => "opacity",
            BlobKind::Mask => "mask",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextureBlob {
    pub node: NodeId,
    pub kind: BlobKind,
    pub bytes: Vec<u8>,
}

/// The paint and baked maps of one UV tile of a texture set.
#[derive(Clone, Debug, Default)]
pub struct TileData {
    pub blobs: Vec<TextureBlob>,
    /// Baked mesh maps; each carries its own resolution.
    pub baked: HashMap<MeshMap, BakedMap>,
}

/// One texture set: its layer stack and, for each UV tile, the paint inside it. Without UV tiles a
/// set has exactly one tile.
#[derive(Clone, Debug)]
pub struct SetData {
    pub texture_size: u32,
    pub document: Document,
    pub tiles: Vec<TileData>,
}

#[derive(Clone, Debug)]
pub struct Project {
    pub mesh_name: String,
    pub mesh: Mesh,
    /// One entry per texture set of the mesh, in set order.
    pub sets: Vec<SetData>,
    /// The set that was being edited.
    pub active: usize,
    /// Whether UV tiles are in use: then each set has a tile for every UDIM tile its UVs occupy.
    pub udim: bool,
    /// Texture sets hidden in the 3D view (a view setting, remembered with the project).
    pub hidden_sets: Vec<usize>,
    /// The texture images the layers use, as the original files, so the project is self-contained.
    pub images: Vec<ImageData>,
}

/// One embedded texture image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageData {
    /// The library id: the content hash of `bytes`.
    pub id: String,
    /// The original file name, shown in the shelf.
    pub name: String,
    /// The file as it was imported (PNG, JPEG, ...).
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ImageEntry {
    id: String,
    name: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct BlobEntry {
    node: NodeId,
    kind: BlobKind,
}

#[derive(Serialize, Deserialize)]
struct BakeEntry {
    map: MeshMap,
    size: u32,
    channels: u8,
}

#[derive(Serialize, Deserialize)]
struct TileEntry {
    blobs: Vec<BlobEntry>,
    #[serde(default)]
    bakes: Vec<BakeEntry>,
}

#[derive(Serialize, Deserialize)]
struct SetEntry {
    texture_size: u32,
    document: Document,
    tiles: Vec<TileEntry>,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    format: String,
    version: u32,
    mesh_name: String,
    #[serde(default)]
    active: usize,
    #[serde(default)]
    udim: bool,
    #[serde(default)]
    hidden: Vec<usize>,
    #[serde(default)]
    images: Vec<ImageEntry>,
    sets: Vec<SetEntry>,
}

/// Version 3: one tile per set, stored at the set level.
#[derive(Serialize, Deserialize)]
struct SetEntryV3 {
    texture_size: u32,
    document: Document,
    blobs: Vec<BlobEntry>,
    #[serde(default)]
    bakes: Vec<BakeEntry>,
}

#[derive(Serialize, Deserialize)]
struct ManifestV3 {
    format: String,
    version: u32,
    mesh_name: String,
    #[serde(default)]
    active: usize,
    sets: Vec<SetEntryV3>,
}

/// Versions 1 and 2: a single set at the top level.
#[derive(Serialize, Deserialize)]
struct LegacyManifest {
    format: String,
    version: u32,
    texture_size: u32,
    mesh_name: String,
    document: Document,
    blobs: Vec<BlobEntry>,
    /// Absent in version 1 files.
    #[serde(default)]
    bakes: Vec<BakeEntry>,
}

#[derive(Deserialize)]
struct Header {
    format: String,
    version: u32,
}

/// Where a tile's entries live in the zip.
#[derive(Clone, Copy, Debug)]
enum Place {
    /// Versions 1 and 2: the top level.
    Legacy,
    /// Version 3: `sets/<set>/`.
    Set(usize),
    /// Version 4: `sets/<set>/tiles/<tile>/`.
    Tile(usize, usize),
}

impl Place {
    fn dir(self) -> String {
        match self {
            Place::Legacy => String::new(),
            Place::Set(s) => format!("sets/{s}/"),
            Place::Tile(s, t) => format!("sets/{s}/tiles/{t}/"),
        }
    }
}

fn blob_path(at: Place, node: NodeId, kind: BlobKind) -> String {
    format!("{}textures/{node}_{}.raw", at.dir(), kind.name())
}

fn image_path(id: &str) -> String {
    format!("images/{id}.bin")
}

fn bake_path(at: Place, map: MeshMap) -> String {
    format!("{}bakes/{map:?}.raw", at.dir())
}

fn expected_len(size: u32, kind: BlobKind) -> usize {
    size as usize * size as usize * kind.bytes_per_texel()
}

fn find_node(doc: &Document, id: NodeId) -> Option<&Node> {
    doc.find(id)
}

/// Check that a (node, kind) pair makes sense for this document.
fn check_blob_target(doc: &Document, node: NodeId, kind: BlobKind) -> Result<(), ProjectError> {
    let Some(n) = find_node(doc, node) else {
        return invalid(format!("texture refers to unknown layer {node}"));
    };
    let ok = match kind {
        BlobKind::Mask => n.mask.is_some(),
        _ => matches!(n.kind, NodeKind::Paint),
    };
    if ok { Ok(()) } else { invalid(format!("layer {node} cannot have a {} texture", kind.name())) }
}

fn check_size(size: u32) -> Result<(), ProjectError> {
    if (1..=MAX_TEXTURE_SIZE).contains(&size) { Ok(()) } else { invalid(format!("unsupported texture size {size}")) }
}

impl SetData {
    fn validate(&self) -> Result<(), ProjectError> {
        check_size(self.texture_size)?;
        if self.tiles.is_empty() {
            return invalid("a texture set has no tiles");
        }
        for (t, tile) in self.tiles.iter().enumerate() {
            let mut seen = HashSet::new();
            for b in &tile.blobs {
                check_blob_target(&self.document, b.node, b.kind)?;
                if !seen.insert((b.node, b.kind)) {
                    return invalid(format!("duplicate {} texture for layer {}", b.kind.name(), b.node));
                }
                let want = expected_len(self.texture_size, b.kind);
                if b.bytes.len() != want {
                    return invalid(format!("{} texture of layer {} has {} bytes, expected {want}", b.kind.name(), b.node, b.bytes.len()));
                }
            }
            for (map, b) in &tile.baked {
                check_size(b.size)?;
                if b.channels != map.channels() {
                    return invalid(format!("{} must have {} channel(s), not {}", map.label(), map.channels(), b.channels));
                }
                if b.data.len() != b.texels() * b.channels as usize {
                    return invalid(format!("baked {} has {} values, expected {}", map.label(), b.data.len(), b.texels() * b.channels as usize));
                }
            }
            let _ = t;
        }
        Ok(())
    }
}

/// How many tiles set `set` of `mesh` has: one per UDIM tile its UVs occupy with UV tiles, else one.
fn expected_tiles(mesh: &Mesh, set: usize, udim: bool) -> usize {
    if udim { mesh.set_tiles(set).len() } else { 1 }
}

impl Project {
    /// Everything `save` relies on; also usable before attempting an expensive readback.
    pub fn validate(&self) -> Result<(), ProjectError> {
        if !self.mesh.sets_are_valid() {
            return invalid("the mesh's texture sets are inconsistent");
        }
        let want = self.mesh.set_ranges().len();
        if self.sets.len() != want || self.sets.len() > MAX_SETS {
            return invalid(format!("the mesh has {want} texture set(s) but the project holds {}", self.sets.len()));
        }
        if self.active >= self.sets.len() {
            return invalid("the active texture set does not exist");
        }
        if self.images.len() > MAX_IMAGES {
            return invalid("too many texture images");
        }
        let mut seen = HashSet::new();
        for img in &self.images {
            if !op_core::is_valid_texture_id(&img.id) || !seen.insert(img.id.as_str()) {
                return invalid(format!("texture image '{}' has an unusable or repeated id", img.name));
            }
        }
        for (i, s) in self.sets.iter().enumerate() {
            s.validate().map_err(|e| ProjectError::Invalid(format!("texture set {i}: {e}")))?;
            let tiles = expected_tiles(&self.mesh, i, self.udim);
            if s.tiles.len() != tiles {
                return invalid(format!("texture set {i} has {} tile(s) but its UVs occupy {tiles}", s.tiles.len()));
            }
        }
        Ok(())
    }
}

fn temp_sibling(path: &Path) -> PathBuf {
    let mut name = path.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(format!(".tmp{}", std::process::id()));
    path.with_file_name(name)
}

/// Write `project` to `path` atomically.
pub fn save(path: &Path, project: &Project) -> Result<(), ProjectError> {
    project.validate()?;
    let tmp = temp_sibling(path);
    let result = write_zip(&tmp, project).and_then(|()| std::fs::rename(&tmp, path).map_err(Into::into));
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

fn write_zip(path: &Path, project: &Project) -> Result<(), ProjectError> {
    use zip::{write::SimpleFileOptions, CompressionMethod, ZipWriter};
    let file = File::create(path)?;
    let mut zip = ZipWriter::new(file);
    // Fast deflate: paint textures are mostly empty and compress well even at level 1.
    let deflate = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated).compression_level(Some(1));

    let manifest = Manifest {
        format: FORMAT_ID.into(),
        version: FORMAT_VERSION,
        mesh_name: project.mesh_name.clone(),
        active: project.active,
        udim: project.udim,
        hidden: project.hidden_sets.clone(),
        images: project.images.iter().map(|i| ImageEntry { id: i.id.clone(), name: i.name.clone() }).collect(),
        sets: project
            .sets
            .iter()
            .map(|s| SetEntry {
                texture_size: s.texture_size,
                document: s.document.clone(),
                tiles: s
                    .tiles
                    .iter()
                    .map(|t| TileEntry {
                        blobs: t.blobs.iter().map(|b| BlobEntry { node: b.node, kind: b.kind }).collect(),
                        bakes: baked_sorted(&t.baked).iter().map(|(m, b)| BakeEntry { map: *m, size: b.size, channels: b.channels }).collect(),
                    })
                    .collect(),
            })
            .collect(),
    };
    zip.start_file("manifest.json", deflate)?;
    zip.write_all(&serde_json::to_vec_pretty(&manifest)?)?;
    zip.start_file("mesh.bin", deflate)?;
    zip.write_all(&project.mesh.to_bytes())?;
    for img in &project.images {
        zip.start_file(image_path(&img.id), deflate)?;
        zip.write_all(&img.bytes)?;
    }
    for (i, set) in project.sets.iter().enumerate() {
        for (t, tile) in set.tiles.iter().enumerate() {
            let at = Place::Tile(i, t);
            for b in &tile.blobs {
                zip.start_file(blob_path(at, b.node, b.kind), deflate)?;
                zip.write_all(&b.bytes)?;
            }
            for (map, b) in baked_sorted(&tile.baked) {
                zip.start_file(bake_path(at, map), deflate)?;
                let bytes: Vec<u8> = b.data.iter().flat_map(|v| v.to_le_bytes()).collect();
                zip.write_all(&bytes)?;
            }
        }
    }
    let file = zip.finish()?;
    file.sync_all()?;
    Ok(())
}

/// Baked maps in a stable order so identical projects produce identical files.
fn baked_sorted(baked: &HashMap<MeshMap, BakedMap>) -> Vec<(MeshMap, &BakedMap)> {
    let mut v: Vec<_> = baked.iter().map(|(m, b)| (*m, b)).collect();
    v.sort_by_key(|(m, _)| *m);
    v
}

/// Read up to `limit` bytes from an entry; error if the entry is larger.
fn read_limited(entry: &mut impl Read, limit: u64, what: &str) -> Result<Vec<u8>, ProjectError> {
    let mut buf = Vec::new();
    entry.take(limit + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > limit {
        return invalid(format!("{what} is larger than the allowed {limit} bytes"));
    }
    Ok(buf)
}

/// Read one tile's textures and baked maps, checking everything against the manifest.
fn load_tile(zip: &mut zip::ZipArchive<File>, at: Place, doc: &Document, size: u32, blobs: &[BlobEntry], bakes: &[BakeEntry]) -> Result<TileData, ProjectError> {
    let mut out_blobs = Vec::with_capacity(blobs.len());
    let mut seen = HashSet::new();
    for b in blobs {
        check_blob_target(doc, b.node, b.kind)?;
        if !seen.insert((b.node, b.kind)) {
            return invalid(format!("duplicate {} texture for layer {}", b.kind.name(), b.node));
        }
        let want = expected_len(size, b.kind);
        let mut entry = zip.by_name(&blob_path(at, b.node, b.kind))?;
        let bytes = read_limited(&mut entry, want as u64, "texture")?;
        if bytes.len() != want {
            return invalid(format!("{} texture of layer {} is truncated ({} of {want} bytes)", b.kind.name(), b.node, bytes.len()));
        }
        out_blobs.push(TextureBlob { node: b.node, kind: b.kind, bytes });
    }

    let mut baked = HashMap::new();
    for be in bakes {
        check_size(be.size)?;
        if be.channels != be.map.channels() {
            return invalid(format!("{} must have {} channel(s)", be.map.label(), be.map.channels()));
        }
        if baked.contains_key(&be.map) {
            return invalid(format!("duplicate baked {}", be.map.label()));
        }
        let want = be.size as usize * be.size as usize * be.channels as usize * 2;
        if want > MAX_BAKE_BYTES {
            return invalid("baked map is implausibly large");
        }
        let mut entry = zip.by_name(&bake_path(at, be.map))?;
        let bytes = read_limited(&mut entry, want as u64, "baked map")?;
        if bytes.len() != want {
            return invalid(format!("baked {} is truncated ({} of {want} bytes)", be.map.label(), bytes.len()));
        }
        let data: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        baked.insert(be.map, BakedMap::new(be.size, be.channels, data).map_err(ProjectError::Invalid)?);
    }
    Ok(TileData { blobs: out_blobs, baked })
}

pub fn load(path: &Path) -> Result<Project, ProjectError> {
    let mut zip = zip::ZipArchive::new(File::open(path)?)?;

    let manifest_bytes = {
        let mut entry = zip.by_name("manifest.json")?;
        read_limited(&mut entry, MAX_MANIFEST_BYTES, "manifest")?
    };
    let header: Header = serde_json::from_slice(&manifest_bytes)?;
    if header.format != FORMAT_ID {
        return invalid("this is not an open-painter project");
    }
    if header.version > FORMAT_VERSION {
        return invalid(format!(
            "project was saved by a newer version (format {}, this build reads up to {FORMAT_VERSION})",
            header.version
        ));
    }

    let mesh = {
        let mut entry = zip.by_name("mesh.bin")?;
        Mesh::from_bytes(&read_limited(&mut entry, MAX_MESH_BYTES, "mesh")?)?
    };

    /// A set as the manifest describes it, before its entries are read.
    struct Pending {
        texture_size: u32,
        document: Document,
        tiles: Vec<(Place, Vec<BlobEntry>, Vec<BakeEntry>)>,
    }
    let mut hidden_sets = Vec::new();
    let mut image_entries = Vec::new();
    let (mesh_name, entries, active, udim): (String, Vec<Pending>, usize, bool) = if header.version >= 4 {
        let m: Manifest = serde_json::from_slice(&manifest_bytes)?;
        let sets = m
            .sets
            .into_iter()
            .enumerate()
            .map(|(i, s)| Pending {
                texture_size: s.texture_size,
                document: s.document,
                tiles: s.tiles.into_iter().enumerate().map(|(t, e)| (Place::Tile(i, t), e.blobs, e.bakes)).collect(),
            })
            .collect();
        hidden_sets = m.hidden;
        image_entries = m.images;
        (m.mesh_name, sets, m.active, m.udim)
    } else if header.version == 3 {
        let m: ManifestV3 = serde_json::from_slice(&manifest_bytes)?;
        let sets = m
            .sets
            .into_iter()
            .enumerate()
            .map(|(i, s)| Pending { texture_size: s.texture_size, document: s.document, tiles: vec![(Place::Set(i), s.blobs, s.bakes)] })
            .collect();
        (m.mesh_name, sets, m.active, false)
    } else {
        let m: LegacyManifest = serde_json::from_slice(&manifest_bytes)?;
        let one = Pending { texture_size: m.texture_size, document: m.document, tiles: vec![(Place::Legacy, m.blobs, m.bakes)] };
        (m.mesh_name, vec![one], 0, false)
    };
    let want = mesh.set_ranges().len();
    if entries.len() != want || entries.len() > MAX_SETS {
        return invalid(format!("the mesh has {want} texture set(s) but the manifest lists {}", entries.len()));
    }
    if active >= entries.len() {
        return invalid("the active texture set does not exist");
    }
    let mut sets = Vec::with_capacity(entries.len());
    for (i, e) in entries.into_iter().enumerate() {
        check_size(e.texture_size)?;
        let tiles = expected_tiles(&mesh, i, udim);
        if e.tiles.len() != tiles {
            return invalid(format!("texture set {i} lists {} tile(s) but its UVs occupy {tiles}", e.tiles.len()));
        }
        let mut data = Vec::with_capacity(tiles);
        for (at, blobs, bakes) in &e.tiles {
            data.push(load_tile(&mut zip, *at, &e.document, e.texture_size, blobs, bakes)?);
        }
        sets.push(SetData { texture_size: e.texture_size, document: e.document, tiles: data });
    }
    let mut images = Vec::with_capacity(image_entries.len());
    if image_entries.len() > MAX_IMAGES {
        return invalid("too many texture images");
    }
    for e in image_entries {
        if !op_core::is_valid_texture_id(&e.id) {
            return invalid("a texture image has an unusable id");
        }
        let mut entry = zip.by_name(&image_path(&e.id))?;
        let bytes = read_limited(&mut entry, MAX_IMAGE_BYTES, "texture image")?;
        images.push(ImageData { id: e.id, name: e.name.chars().take(200).collect(), bytes });
    }
    hidden_sets.retain(|s| *s < sets.len());
    hidden_sets.sort_unstable();
    hidden_sets.dedup();
    Ok(Project { mesh_name, mesh, sets, active, udim, hidden_sets, images })
}

/// Where to autosave: next to a saved project, or in `fallback_dir` for an untitled one.
/// Never the project file itself, so autosave cannot overwrite the user's last explicit save.
pub fn autosave_path(project: Option<&Path>, fallback_dir: &Path) -> PathBuf {
    match project {
        Some(p) => {
            let mut name = p.file_name().map(|n| n.to_os_string()).unwrap_or_else(|| "untitled".into());
            name.push(".autosave");
            p.with_file_name(name)
        }
        None => fallback_dir.join(format!("untitled.{EXTENSION}.autosave")),
    }
}

#[cfg(test)]
mod tests;
