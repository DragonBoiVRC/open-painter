#![cfg_attr(all(windows, not(debug_assertions), not(feature = "console")), windows_subsystem = "windows")]

mod camera;
mod composite;
mod decal;
mod control;
mod history;
mod undo;
mod layer_ops;
mod brush_ops;
mod bake_ui;
pub(crate) use undo::Hist;
mod keys;
mod envmap;
mod export_ui;
mod files;
mod gpu_io;
mod images;
mod lasso;
mod paint;
mod normal_gpu;
mod picker;
mod preview;
mod procgen;
mod sets;
mod spill;
mod text;
mod textures;
mod thumbs;
mod uvview;
mod ui;
mod viewport;

use camera::OrbitCamera;
use egui_dock::DockState;
use ui::dock::{self, Tab};
use ui::panels::layers;
use eframe::{egui, egui_wgpu};
use op_bake::{BakeSettings, Progress as BakeProgress};
use op_core::smart::{builtin_smart_materials, SmartMaterial};
use op_core::{
    srgb_to_linear, BakedMap, Document, Generator, GeneratorKind, Mask, MeshMap, NodeId, NodeKind,
};
use op_export::{ExportContext, ExportOutcome, ExportPreset, TextureSetData};
use op_mesh::Mesh;
use op_project::Project;
use paint::{PaintOp, Stamp, Target, DEFAULT_TEXTURE_SIZE, MAX_STAMPS};
use keys::Action;
use std::collections::HashSet;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};
use viewport::ViewportGpu;

const TEXTURE_SIZES: [u32; 6] = [128, 256, 512, 1024, 2048, 4096];
const MAX_HISTORY: usize = 300;
const DEFAULT_AUTOSAVE_SECS: u64 = 120;
const DEFAULT_PADDING: u32 = 8;

/// Set by the GPU error handler when the card ran out of memory somewhere other than a picture upload.
static GPU_OUT_OF_MEMORY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct Brush {
    radius_pts: f32,
    hardness: f32,
    /// Opacity of each dab, so overlapping dabs build up ("flow").
    opacity: f32,
    /// Cap on the opacity of a whole stroke, however many dabs overlap; 1 is no cap.
    stroke_opacity: f32,
    /// Stamp spacing as a fraction of the brush radius.
    spacing: f32,
    /// The stamp shape: 0 round, 1 square, 2 diamond, 3 chalk, 4 streaks, 5 image, 6 triangle, 7 star, 8 cross, 9 ring, 10 hexagon, 11 blot.
    shape: u32,
    /// Rotation of the stamp in degrees.
    angle: f32,
    /// The stamp turns to follow the direction of the stroke.
    follow_path: bool,
    /// Random variation per stamp, 0..1: rotation (1 = a full turn), size, position (in radii), opacity.
    angle_jitter: f32,
    size_jitter: f32,
    position_jitter: f32,
    opacity_jitter: f32,
    /// Pen pressure scales the size and/or the opacity of each stamp.
    pressure_size: bool,
    pressure_opacity: bool,
    /// Lazy mouse: the brush trails the cursor on a string this long (screen points); 0 is off.
    lazy_radius: f32,
    /// How far back along the stroke the smudge picks paint up from, in brush radii.
    smudge_distance: f32,
}

impl Default for Brush {
    fn default() -> Self {
        Self {
            radius_pts: 24.0,
            hardness: 0.6,
            opacity: 1.0,
            stroke_opacity: 1.0,
            spacing: 0.15,
            shape: 0,
            angle: 0.0,
            follow_path: false,
            angle_jitter: 0.0,
            size_jitter: 0.0,
            position_jitter: 0.0,
            opacity_jitter: 0.0,
            pressure_size: true,
            pressure_opacity: false,
            smudge_distance: 0.4,
            lazy_radius: 0.0,
        }
    }
}

/// How the viewport is lit.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Environment {
    /// Which procedural environment: studio, outdoor, sunset, neutral.
    preset: u32,
    /// Turns the environment and the key light around the model, in degrees.
    rotation: f32,
    /// Exposure in stops.
    exposure: f32,
    /// Strength of the key light.
    light: f32,
    /// Draw the HDR environment behind the model, and how blurred it is (0..1).
    show_background: bool,
    background_blur: f32,
    /// Tone mapping: 0 filmic, 1 Reinhard, 2 none.
    tonemap: u32,
    /// Show see-through (low opacity) paint as dithered holes.
    show_transparency: bool,
    /// Draw both sides of every surface, lighting the side that faces the camera, so parts with
    /// inverted normals (mirrored copies, inside-out shells) look right instead of showing their inside.
    two_sided: bool,
    /// Smooth jagged edges in the 3D view (FXAA).
    fxaa: bool,
    /// Screen-space ambient occlusion: darkens creases and where parts meet.
    ssao: bool,
    ssao_strength: f32,
    /// Its reach in screen points.
    ssao_radius: f32,
    /// Final-picture effects (0 is off): darker rim, film grain, glow around bright areas, sharpening.
    vignette: f32,
    grain: f32,
    bloom: f32,
    sharpen: f32,
}

/// The display settings that are kept between sessions: the lighting and the HDRI in use.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct DisplaySettings {
    env: Environment,
    /// The file name (in the environments folder) of the HDRI that was loaded.
    hdri: Option<String>,
    /// Orthographic camera, and the field of view in degrees (0 means the default).
    ortho: bool,
    fov_degrees: f32,
    /// Camera positions kept per model name.
    cameras: HashMap<String, Vec<camera::SavedCamera>>,
    /// Interface look: brightness level and accent colour (indexes into `ui::theme`'s lists).
    brightness: u8,
    accent: u8,
    /// Offer the start window (new, open, recent) when the program opens without a file.
    show_start: bool,
}

impl Default for DisplaySettings {
    fn default() -> Self {
        Self { env: Environment::default(), hdri: None, ortho: false, fov_degrees: 45.0, cameras: HashMap::new(), brightness: 0, accent: 0, show_start: true }
    }
}

impl DisplaySettings {
    /// Read the settings file; anything unreadable gives the defaults. Values are clamped to what the
    /// controls allow, so a hand-edited file cannot do harm.
    fn load(path: &std::path::Path) -> Self {
        let text = std::fs::metadata(path).ok().filter(|m| m.len() < 64 * 1024).and_then(|_| std::fs::read_to_string(path).ok());
        let mut me: Self = text.and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        let e = &mut me.env;
        let fin = |v: f32, d: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { d };
        e.preset = e.preset.min(4);
        e.rotation = fin(e.rotation, 0.0, 0.0, 360.0);
        e.exposure = fin(e.exposure, 0.0, -3.0, 3.0);
        e.light = fin(e.light, 1.0, 0.0, 3.0);
        e.background_blur = fin(e.background_blur, 0.3, 0.0, 1.0);
        e.tonemap = e.tonemap.min(2);
        e.ssao_strength = fin(e.ssao_strength, 0.8, 0.0, 1.0);
        e.ssao_radius = fin(e.ssao_radius, 12.0, 2.0, 40.0);
        for v in [&mut e.vignette, &mut e.grain, &mut e.bloom, &mut e.sharpen] {
            *v = fin(*v, 0.0, 0.0, 1.0);
        }
        me.brightness = if (me.brightness as usize) < ui::theme::BRIGHTNESS_NAMES.len() { me.brightness } else { 0 };
        me.accent = if (me.accent as usize) < ui::theme::ACCENTS.len() { me.accent } else { 0 };
        me.fov_degrees = if me.fov_degrees.is_finite() && me.fov_degrees > 0.0 { me.fov_degrees.clamp(10.0, 110.0) } else { 45.0 };
        me
    }
}

impl Default for Environment {
    fn default() -> Self {
        Self { preset: 0, rotation: 0.0, exposure: 0.0, light: 1.0, show_background: false, background_blur: 0.3, tonemap: 0, show_transparency: true, two_sided: true, fxaa: true, ssao: false, ssao_strength: 0.8, ssao_radius: 12.0, vignette: 0.0, grain: 0.0, bloom: 0.0, sharpen: 0.0 }
    }
}

/// Whether a ray hit on the triangle starting at index `first`, at point `hit`, is a surface the user can
/// see: not hidden, and not on the cut-away side of the section plane (`plane` is `[nx, ny, nz, w]`,
/// all zero for no plane; the cut side is where `dot(hit, n) > w`).
fn hit_is_visible(hidden: &std::collections::HashSet<usize>, plane: [f32; 4], first: usize, hit: glam::Vec3) -> bool {
    let cut = glam::Vec3::new(plane[0], plane[1], plane[2]);
    !hidden.contains(&first) && !(cut.length_squared() > 0.5 && hit.dot(cut) > plane[3])
}

/// Put `c` first in the list of recent colours (once, at most twelve).
fn push_recent(list: &mut Vec<[f32; 3]>, c: [f32; 3]) {
    if list.first() == Some(&c) {
        return;
    }
    list.retain(|r| *r != c);
    list.insert(0, c);
    list.truncate(12);
}

/// One step of the lazy mouse: the brush at `pos` is pulled toward `cursor` by a string of length
/// `string`, and only moves once the string is taut.
fn lazy_step(pos: [f32; 2], cursor: [f32; 2], string: f32) -> [f32; 2] {
    let d = [cursor[0] - pos[0], cursor[1] - pos[1]];
    let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
    if len <= string || len <= f32::EPSILON {
        return pos;
    }
    let k = (len - string) / len;
    [pos[0] + d[0] * k, pos[1] + d[1] * k]
}

/// A cheap deterministic generator for brush jitter: the same stroke jitters the same way.
fn next_random(state: &std::cell::Cell<u32>) -> f32 {
    let mut x = state.get();
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.set(x);
    (x >> 8) as f32 / (1u32 << 24) as f32
}

/// What the brush writes into a paint layer. Each channel can be toggled independently.
struct PaintChannels {
    base: bool,
    metal: bool,
    rough: bool,
    base_color: [f32; 3],
    metallic: f32,
    roughness: f32,
    /// Paint height (which becomes the normal map)?
    height: bool,
    /// 0 digs, 0.5 is flat, 1 raises.
    height_value: f32,
    /// Paint emissive light?
    emissive: bool,
    /// sRGB colour of the light.
    emissive_color: [f32; 3],
    /// Paint opacity (0 transparent, 1 solid)?
    opacity: bool,
    opacity_value: f32,
}

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Paint,
    Erase,
    /// Drags paint along the stroke.
    Smudge,
    /// Copies paint from another place on the surface.
    Clone,
    /// Paints the stencil picture onto the surface through the brush, as a projector would.
    Project,
    /// Click to fill a UV island, a piece of the mesh or the whole texture set.
    Fill,
    /// Click to hide a face, island or part of the model (Shift+click shows it again).
    Hide,
    /// Drag a freehand outline and fill everything inside it.
    Lasso,
    /// Click the corners of an outline (Enter or double-click closes it) and fill everything inside.
    Path,
    /// A spray of small dots around the brush instead of a solid stamp.
    Spray,
}

/// What a click with the fill tool covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FillScope {
    /// A single triangle of the mesh (half of a quad). The finest scope: drag to fill polygon by polygon.
    Triangle,
    /// One flat face of the mesh (a quad, or a run of coplanar triangles).
    Face,
    UvIsland,
    MeshPart,
    TextureSet,
}

impl FillScope {
    const ALL: [FillScope; 5] = [FillScope::Triangle, FillScope::Face, FillScope::UvIsland, FillScope::MeshPart, FillScope::TextureSet];

    fn label(self) -> &'static str {
        match self {
            FillScope::Triangle => "Triangle",
            FillScope::Face => "Face",
            FillScope::UvIsland => "UV island",
            FillScope::MeshPart => "Mesh part",
            FillScope::TextureSet => "Texture set",
        }
    }
}

/// Whether `p` lies inside (or on the edge of) the triangle `a`, `b`, `c`, whichever way it winds.
fn uv_in_triangle(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let side = |s: [f32; 2], e: [f32; 2]| (e[0] - s[0]) * (p[1] - s[1]) - (e[1] - s[1]) * (p[0] - s[0]);
    let (d1, d2, d3) = (side(a, b), side(b, c), side(c, a));
    !((d1 < 0.0 || d2 < 0.0 || d3 < 0.0) && (d1 > 0.0 || d2 > 0.0 || d3 > 0.0))
}

struct FillDrag {
    layer: NodeId,
    target: Target,
    /// The lowest triangle of every region already filled, so a region is filled once per drag.
    done: std::collections::HashSet<usize>,
    last: egui::Pos2,
    /// Started in the UV view: only that view ends it.
    in_uv: bool,
}

#[derive(Default)]
struct Stroke {
    active: bool,
    last_px: [f32; 2],
    /// Distance still to travel before the next stamp.
    next_in: f32,
}

/// The end of the last viewport stroke, valid only while the camera has not moved.
#[derive(Clone, Copy, PartialEq)]
struct LineAnchor {
    px: [f32; 2],
    layer: NodeId,
    target: Target,
    camera: [f32; 6],
}

/// Actions that would discard unsaved work, held until the user confirms.
#[derive(Clone)]
enum Pending {
    New,
    Open(PathBuf),
    Mesh(PathBuf),
    /// Turn UV tiles (UDIM) on or off; this restarts the texture sets.
    Udim(bool),
    Quit,
}

/// Work that reads GPU state. Runs at the start of the next frame, when every op queued
/// so far has been applied, so it never sees a half-updated scene.
enum Todo {
    Save(PathBuf),
    Export,
}

struct PathDialog {
    save: bool,
    path: String,
}

/// The "New project" window: pick a mesh, a resolution and the UV tile workflow, then create.
struct NewProject {
    mesh: String,
    size: u32,
    udim: bool,
}

/// One texture set's pixels, read back and ready for the export thread.
struct ExportJob {
    set: usize,
    name: String,
    /// UDIM number of the tile, when the set has UV tiles.
    udim: Option<u32>,
    size: u32,
    planes: [Vec<u8>; 7],
    /// The set's height strength, for deriving its normal map.
    height_strength: f32,
    mesh: Mesh,
    baked: Arc<HashMap<MeshMap, op_core::BakedMap>>,
}

struct ExportUi {
    /// Also write a glTF model that uses the textures.
    model: bool,
    open: bool,
    tab: export_ui::ExportTab,
    /// Sidebar selection: None is "Global settings", Some(i) is texture set i.
    sel: Option<usize>,
    /// File type and bit depth that replace the template's (None keeps the template's own).
    file_type: Option<op_export::FileFormat>,
    bit_depth: Option<op_export::BitDepth>,
    preset: usize,
    dir: String,
    padding: u32,
    /// Name used for a model that has a single texture set; several sets use their material names.
    set_name: String,
    /// Texture sets left out of the export (all are exported by default).
    skip_sets: std::collections::HashSet<usize>,
    running: Option<Receiver<Result<ExportOutcome, String>>>,
    /// Path typed into the "import a Painter preset" field, and what the last import did.
    import_path: String,
    report: Vec<String>,
    /// Notes from the last export (for example maps that were not baked).
    last_notes: Vec<String>,
}

/// What the viewport shows.
#[derive(Clone, Copy, PartialEq)]
enum View {
    Shaded,
    /// Shaded, with the baked ambient occlusion darkening the ambient light.
    ShadedAo,
    /// The normal map made from painted height and the baked normal, shown as colour.
    PaintedNormal,
    /// One painted channel on its own: 0 base color, 1 roughness, 2 metallic.
    Channel(u32),
    /// A baked map, shown as-is.
    Map(MeshMap),
}

/// A mask generation running on a worker thread.
struct ProcJob {
    layer: NodeId,
    key: procgen::Key,
    rx: Receiver<Result<op_proc::Evaluation, String>>,
    #[allow(dead_code)]
    cancel: Arc<AtomicBool>,
}

/// What the layer panel shows about a generated mask.
#[derive(Default)]
struct ProcInfo {
    warnings: Vec<String>,
    error: Option<String>,
}

/// Changes to a mask's generator that need more than editing a field in place.
enum GenAction {
    /// Remove the generator but keep the generated pixels, so the mask can be painted.
    Freeze,
    /// Replace a painted mask's content by a generator (the old content is snapshotted for undo).
    Replace(Generator),
    /// Give a layer a brand-new generated mask.
    NewMask(Generator),
}

#[derive(Default)]
struct SmartUi {
    save_name: String,
    message: String,
}

fn builtin_kinds() -> [GeneratorKind; 6] {
    [GeneratorKind::EdgeWear, GeneratorKind::CreviceDirt, GeneratorKind::TopDust, GeneratorKind::HeightGradient, GeneratorKind::Noise, GeneratorKind::ColorSelect]
}

/// Make `s` paint `copies` turned round the middle of the model, about axis 1..3 (0 means Y). The
/// stamp shader reads `shape.w` as 10 * copies + axis and `opacity.zw` as the centre.
fn radial_stamp(s: &mut Stamp, copies: u32, axis: u32, (lo, hi): ([f32; 3], [f32; 3])) {
    let axis = if axis == 0 { 2 } else { axis };
    let mid = [0, 1, 2].map(|i| (lo[i] + hi[i]) * 0.5);
    // The centre on the two other axes, in the order the shader rotates them.
    let (u, v) = (axis as usize % 3, (axis as usize + 1) % 3);
    s.shape[3] = (10 * copies.min(32) + axis) as f32;
    [s.opacity[2], s.opacity[3]] = [mid[u], mid[v]];
}

struct BakeJob {
    /// The texture set being baked.
    set: usize,
    /// One result per UV tile of the set, in tile order.
    rx: Receiver<Result<Vec<op_bake::BakeResult>, String>>,
    /// Progress of the tile being baked now.
    progress: Arc<BakeProgress>,
    tiles: usize,
    tiles_done: Arc<std::sync::atomic::AtomicUsize>,
    started: Instant,
}

impl BakeJob {
    /// Overall progress across the tiles, 0..1.
    fn fraction(&self) -> f32 {
        let done = self.tiles_done.load(std::sync::atomic::Ordering::Relaxed) as f32;
        ((done + self.progress.fraction()) / self.tiles.max(1) as f32).min(1.0)
    }
}

struct BakeUi {
    maps: Vec<MeshMap>,
    samples: u32,
    ao_distance_pct: f32,
    thickness_pct: f32,
    curvature_strength: f32,
    cage_front_pct: f32,
    cage_rear_pct: f32,
    high_path: String,
    high: Option<(Arc<Mesh>, String)>,
    job: Option<BakeJob>,
}

struct App {
    camera: OrbitCamera,
    doc: Document,
    mesh: Mesh,
    mesh_name: String,
    selected: Option<NodeId>,
    /// Further layers picked with Ctrl or Shift click; commands act on these and `selected`.
    marked: HashSet<NodeId>,
    /// Show only this layer on screen (never saved or exported).
    solo: Option<NodeId>,
    /// Copied layers, and the texture set they came from (paint follows only within it).
    /// (set, layers, their painted pixels and the resolution those were read at)
    clipboard: Option<(usize, Vec<op_core::Node>, Vec<op_project::TextureBlob>, u32)>,
    mask_clip: Option<(usize, NodeId, Mask)>,
    /// Texture sets other than the active one (the active set's slot is `None`; its state is in the fields above).
    parked: Vec<Option<sets::SetState>>,
    active: usize,
    shelf: ui::panels::ShelfState,
    /// The texture library: images imported into the shelf.
    assets: Vec<textures::TextureAsset>,
    tex_thumbs: HashMap<String, egui::TextureHandle>,
    /// The stamp picture and stencil picked in the Brush panel, and the last state sent to the GPU.
    brush_pics: images::BrushPictures,
    brush_pics_sent: Option<images::BrushPictures>,
    /// Show the stencil over the viewport; while placing, dragging moves it and scrolling resizes it.
    show_stencil: bool,
    place_stencil: bool,
    import_rx: Option<Receiver<Vec<PathBuf>>>,
    /// An HDRI being read in the background, and the one in use.
    hdri_rx: Option<Receiver<Result<(String, op_image::hdr::HdrImage), String>>>,
    hdri_name: Option<String>,
    /// The environments folder as last listed, and when.
    hdri_files: Option<(Instant, Vec<String>)>,
    /// Groups folded shut in the layers panel.
    collapsed: std::collections::HashSet<NodeId>,
    /// Layer being renamed in place, with its draft name.
    renaming: Option<(NodeId, String)>,
    target: Target,
    /// What mask strokes write (1 reveals, 0 hides), when set by hand; otherwise see `auto_mask_value`.
    mask_value: Option<f32>,
    tool: Tool,
    brush: Brush,
    rng: std::cell::Cell<u32>,
    /// Pen pressure 0..1 as last reported by the input device; 1 for a mouse.
    pressure: f32,
    /// Clone tool: the screen position (pixels) to copy from, waiting for the next stroke to anchor to.
    clone_source: Option<[f32; 2]>,
    /// Clone tool: where the source lies relative to the brush, in screen pixels.
    clone_offset: Option<[f32; 2]>,
    /// Lazy mouse: where the brush is, while a stroke is under way.
    lazy_pos: Option<[f32; 2]>,
    /// The stroke under way is capped by `brush.stroke_opacity`; mask stamps then record coverage.
    stroke_limited: bool,
    fill_scope: FillScope,
    env: Environment,
    /// Recently used projects, newest first.
    recent: Vec<PathBuf>,
    /// Mirror painting across a plane through the model's centre: 0 off, 1 x, 2 y, 3 z.
    symmetry: u32,
    /// Copies painted around the middle of the model (1 is off), about the symmetry axis or else Y.
    radial: u32,
    channels: PaintChannels,
    stroke: Stroke,
    /// Where the last viewport stroke ended, so Shift+click can continue it in a straight line.
    line_anchor: Option<LineAnchor>,
    /// The panel layout while Tab has hidden everything but the views.
    stashed_dock: Option<DockState<Tab>>,
    tex_size: u32,
    pending: Vec<PaintOp>,
    /// Whether a stroke was in progress at the last frame, to notice when it ends.
    stroke_was_active: bool,
    /// The stroke in progress started in the UV view, so only that view may end it (the 3D view
    /// sees no pointer button down while you paint in the UV view, and must not cancel the stroke).
    stroke_in_uv: bool,
    /// A drag with the Fill tool in progress: what it fills into, which regions it has done, and
    /// where the pointer was last.
    fill_drag: Option<FillDrag>,
    undo: Vec<Hist>,
    redo: Vec<Hist>,
    /// Which texture set each undo entry belongs to, oldest first, so undo follows the order edits were made in.
    hist_order: Vec<usize>,
    redo_order: Vec<usize>,
    /// Document as it was before the widget gesture currently in progress.
    gesture_before: Option<Document>,
    status: String,
    render_state: egui_wgpu::RenderState,

    project_path: Option<PathBuf>,
    modified: bool,
    todo: Vec<Todo>,
    dialog: Option<PathDialog>,
    new_project_dialog: Option<NewProject>,
    picker: Option<picker::Picker>,
    /// A Browse click waiting for the next frame, which has the window to parent the dialog to.
    browse_req: Option<(picker::Field, String)>,
    /// Previews of the active set's paint and masks, keyed by (layer, is_mask).
    thumbs: HashMap<(NodeId, bool), egui::TextureHandle>,
    paint_rev: u64,
    thumb_rev: u64,
    thumb_at: Instant,
    /// The 2D UV view's camera; `None` until the view is first drawn, then it frames the unit square.
    uv_cam: Option<uvview::UvCamera>,
    uv_channel: uvview::Channel,
    uv_wire: bool,
    /// Colours painted with lately, newest first (sRGB), for the swatch strip.
    recent_colors: Vec<[f32; 3]>,
    /// Show the selected layer's mask on the model (toggled with the backslash key).
    mask_view: bool,
    /// The render preview window, while open.
    render_ui: Option<preview::RenderUi>,
    /// Saved camera positions by model name (kept between sessions with the display settings).
    saved_cameras: HashMap<String, Vec<camera::SavedCamera>>,
    /// The model file the mesh was loaded from, for Reimport.
    mesh_source: Option<PathBuf>,
    text_ui: text::TextUi,
    /// Installed fonts, listed the first time the Text section is opened.
    fonts: Option<Vec<text::FontFile>>,
    /// A decal layer waiting for the next click on the model to be placed.
    decal_place: Option<NodeId>,
    /// The Lasso/Path outline being drawn, in screen points of the view it started in.
    outline: Vec<egui::Pos2>,
    outline_uv: bool,
    /// Quick mask: paint only lands where it is free (`quick_on`), and strokes edit it instead of a layer (`quick_edit`).
    quick_on: bool,
    quick_edit: bool,
    /// The (set, state) last sent to the GPU, so the state is sent again only when it changes.
    quick_sent: Option<(usize, bool)>,
    /// The triangles (by the index of their first corner) the user has hidden, mirroring the GPU's
    /// hidden-parts mask so clicks do not land on them.
    hidden_tris: std::collections::HashSet<usize>,
    /// A colour-selection mask waiting for the user to click the piece of the model it should select.
    pick_id_for: Option<NodeId>,
    /// Section plane: axis (0 off, 1 x, 2 y, 3 z), position as a fraction of the model's size, flipped.
    section: (u32, f32, bool),
    /// Draw the mesh edges over the 3D model.
    show_wireframe: bool,
    /// Paint reaches surfaces hidden behind others, and surfaces turned away from the camera.
    paint_through: bool,
    paint_backfaces: bool,
    /// The set last scrolled into view in the Texture Sets list.
    sets_scrolled: usize,
    confirm: Option<Pending>,
    after_save: Option<Pending>,
    allow_close: bool,
    title: String,
    last_autosave: Instant,
    autosave_every: Duration,
    autosave_rx: Option<Receiver<Result<(), String>>>,
    presets: Vec<ExportPreset>,
    preset_warnings: Vec<String>,
    export: ExportUi,
    /// Baked maps of each UV tile of the active set (one entry unless UV tiles are in use).
    bakes: Vec<sets::TileBake>,
    /// Background mask generation, one state per tile.
    procs: Vec<sets::TileProc>,
    /// Texture sets hidden in the 3D view; a view setting, saved with the project.
    hidden_sets: std::collections::HashSet<usize>,
    /// Whether UV tiles (UDIM) are in use: each set then has a paint store per tile its UVs occupy.
    udim: bool,
    /// Paint operations meant for one tile only, as (tile, op); sent with the next frame.
    pending_tiles: Vec<(usize, PaintOp)>,
    bake: BakeUi,
    view: View,
    custom_generators: Vec<Generator>,
    /// Brush presets the user saved, by name.
    user_brushes: Vec<(String, ui::panels::BrushPreset)>,
    smart_materials: Vec<SmartMaterial>,
    /// The user's saved masks, each as a one-layer smart material.
    smart_masks: Vec<SmartMaterial>,
    /// Problems found while loading the user's smart materials and generator files.
    definition_warnings: Vec<String>,
    smart_ui: SmartUi,
    /// Panel arrangement; `None` only while a frame is being drawn.
    dock: Option<DockState<Tab>>,
    /// The layout as last written to disk, to avoid rewriting an unchanged file.
    layout_json: String,
    /// The display settings last written to disk.
    display_saved: Option<DisplaySettings>,
    layout_check: Instant,
    show_shortcuts: bool,
    bindings: keys::Bindings,
    /// The action the shortcuts window is waiting for a new key for.
    rebinding: Option<Action>,
    /// The "frame" key went down this frame (the UV view frames itself too when hovered).
    frame_asked: bool,
    /// The window offering new / open / recent projects at launch.
    start_window: bool,
    show_start_pref: bool,
    texture_import: Option<textures::TextureImport>,
    /// Where the last texture import went: the shared library (true) or just the project.
    import_global: bool,
    /// Estimated GPU memory of the texture sets, refreshed twice a second.
    gpu_bytes: (Instant, u64),
    /// Memory budgets and which texture sets were used when.
    memory: sets::Memory,
    /// Messages about the GPU running short of memory, raised while uploading pictures (which only
    /// has `&self`) and shown in the status bar by `housekeeping`.
    gpu_notices: std::cell::RefCell<Vec<String>>,
    /// Commands from the `--control` channel, when it is on.
    control: Option<Receiver<control::Request>>,
    control_wait: u8,
}

fn is_project(p: &Path) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case(op_project::EXTENSION))
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, initial: Option<PathBuf>, control_port: Option<u16>) -> Self {
        let initial_is_none = initial.is_none() && control_port.is_none();
        let rs = cc.wgpu_render_state.clone().expect("wgpu backend required");
        // A GPU error should not close the app (and lose the session): note it and carry on. The
        // default handler panics.
        rs.device.on_uncaptured_error(std::sync::Arc::new(|e: eframe::egui_wgpu::wgpu::Error| {
            if matches!(e, eframe::egui_wgpu::wgpu::Error::OutOfMemory { .. }) {
                GPU_OUT_OF_MEMORY.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            // Once an error starts it tends to repeat every frame; log only the first few.
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                eprintln!("wgpu error: {e}");
            }
        }));
        let gpu = ViewportGpu::new(&rs.device, &rs.queue, rs.target_format);
        rs.renderer.write().callback_resources.insert(gpu);

        let display = DisplaySettings::load(&files::display_path());
        let (user_presets, preset_warnings) = files::load_user_presets(&files::presets_dir());
        let mut presets = op_export::builtin_presets();
        presets.extend(user_presets);
        let autosave_every = std::env::var("OPEN_PAINTER_AUTOSAVE_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|s| *s > 0)
            .unwrap_or(DEFAULT_AUTOSAVE_SECS);

        ui::theme::install_fonts(&cc.egui_ctx);
        let display_early = DisplaySettings::load(&files::display_path());
        ui::theme::set_look(display_early.brightness, display_early.accent);
        ui::theme::apply(&cc.egui_ctx);
        let dock_state = dock::load(&files::layout_path()).unwrap_or_else(dock::default_layout);

        let (user_smart, mut definition_warnings) = files::load_smart_materials(&files::smart_materials_dir());
        let (custom_generators, generator_warnings) = files::load_custom_generators(&files::generators_dir());
        definition_warnings.extend(generator_warnings);
        let (mut user_brushes, brush_warnings) = files::load_user_brushes(&files::brushes_dir());
        definition_warnings.extend(brush_warnings);
        // A saved brush never hides a built-in one of the same name.
        let builtin = ui::panels::builtin_brush_names();
        user_brushes.retain(|(n, _)| {
            let clash = builtin.contains(&n.as_str());
            if clash {
                definition_warnings.push(format!("brush '{n}' has the name of a built-in brush; rename its file's \"name\" to use it"));
            }
            !clash
        });
        let mut smart_materials = builtin_smart_materials();
        for mut m in user_smart {
            // A user file never replaces a built-in one silently.
            while smart_materials.iter().any(|b| b.name == m.name) {
                m.name.push_str(" (user)");
            }
            smart_materials.push(m);
        }

        let doc = Document::with_default_material();
        let selected = doc.nodes.last().map(|n| n.id);
        let mut app = Self {
            camera: OrbitCamera { ortho: display.ortho, fov_y: display.fov_degrees.to_radians(), ..OrbitCamera::default() },
            doc,
            mesh: Mesh::default(),
            mesh_name: "sphere".into(),
            selected,
            marked: HashSet::new(),
            solo: None,
            clipboard: None,
            mask_clip: None,
            parked: Vec::new(),
            active: 0,
            shelf: Default::default(),
            assets: Vec::new(),
            tex_thumbs: HashMap::new(),
            brush_pics: images::BrushPictures { stencil_place: [0.5, 0.5, 0.6, 0.0], ..Default::default() },
            brush_pics_sent: None,
            show_stencil: true,
            place_stencil: false,
            import_rx: None,
            hdri_rx: None,
            hdri_name: None,
            hdri_files: None,
            collapsed: Default::default(),
            renaming: None,
            target: Target::Content,
            mask_value: None,
            tool: Tool::Paint,
            brush: Brush::default(),
            rng: std::cell::Cell::new(0x9e37_79b9),
            pressure: 1.0,
            clone_source: None,
            clone_offset: None,
            lazy_pos: None,
            stroke_limited: false,
            fill_scope: FillScope::Face,
            env: display.env.clone(),
            display_saved: Some(display.clone()),
            recent: files::load_recent(),
            symmetry: 0,
            radial: 1,
            channels: PaintChannels {
                base: true,
                metal: false,
                rough: false,
                base_color: [0.15, 0.35, 0.85],
                metallic: 1.0,
                roughness: 0.2,
                height: false,
                height_value: 0.8,
                emissive: false,
                emissive_color: [1.0, 0.6, 0.2],
                opacity: false,
                opacity_value: 0.0,
            },
            stroke: Stroke::default(),
            line_anchor: None,
            stashed_dock: None,
            tex_size: DEFAULT_TEXTURE_SIZE,
            pending: Vec::new(),
            stroke_was_active: false,
            stroke_in_uv: false,
            fill_drag: None,
            undo: Vec::new(),
            redo: Vec::new(),
            hist_order: Vec::new(),
            redo_order: Vec::new(),
            gesture_before: None,
            status: String::from("Select a layer and paint. Orbit: Alt+left or middle. Drop a .fbx, .obj, .glb/.gltf or .opproj to open."),
            render_state: rs,
            project_path: None,
            modified: false,
            todo: Vec::new(),
            dialog: None,
            new_project_dialog: None,
            picker: None,
            browse_req: None,
            thumbs: HashMap::new(),
            paint_rev: 1,
            thumb_rev: 0,
            thumb_at: Instant::now() - Duration::from_secs(10),
            uv_cam: None,
            uv_channel: uvview::Channel::Base,
            uv_wire: true,
            show_wireframe: false,
            section: (0, 0.5, false),
            pick_id_for: None,
            hidden_tris: std::collections::HashSet::new(),
            mask_view: false,
            render_ui: None,
            saved_cameras: display.cameras.clone(),
            mesh_source: None,
            text_ui: Default::default(),
            fonts: None,
            decal_place: None,
            outline: Vec::new(),
            outline_uv: false,
            quick_on: false,
            quick_edit: false,
            quick_sent: None,
            recent_colors: Vec::new(),
            paint_through: false,
            paint_backfaces: false,
            sets_scrolled: usize::MAX,
            confirm: None,
            after_save: None,
            allow_close: false,
            title: String::new(),
            last_autosave: Instant::now(),
            autosave_every: Duration::from_secs(autosave_every),
            autosave_rx: None,
            presets,
            preset_warnings,
            export: ExportUi {
                model: false,
                open: false,
                tab: Default::default(),
                sel: None,
                file_type: None,
                bit_depth: None,
                preset: 0,
                dir: String::new(),
                padding: DEFAULT_PADDING,
                set_name: "default".into(),
                skip_sets: Default::default(),
                running: None,
                import_path: String::new(),
                report: Vec::new(),
                last_notes: Vec::new(),
            },
            bakes: vec![sets::TileBake::default()],
            bake: BakeUi {
                maps: MeshMap::ALL.to_vec(),
                samples: 32,
                ao_distance_pct: 10.0,
                thickness_pct: 25.0,
                curvature_strength: 1.0,
                cage_front_pct: 5.0,
                cage_rear_pct: 5.0,
                high_path: String::new(),
                high: None,
                job: None,
            },
            view: View::Shaded,
            procs: vec![sets::TileProc::new()],
            udim: false,
            hidden_sets: Default::default(),
            pending_tiles: Vec::new(),
            custom_generators,
            user_brushes,
            smart_materials,
            smart_masks: files::load_smart_materials(&files::smart_masks_dir()).0,
            definition_warnings,
            smart_ui: SmartUi::default(),
            dock: Some(dock_state),
            layout_json: String::new(),
            layout_check: Instant::now(),
            show_shortcuts: false,
            bindings: keys::Bindings::from_json(&std::fs::read_to_string(files::shortcuts_path()).unwrap_or_default()),
            rebinding: None,
            frame_asked: false,
            start_window: initial_is_none && display.show_start,
            show_start_pref: display.show_start,
            texture_import: None,
            import_global: false,
            gpu_notices: Default::default(),
            gpu_bytes: (Instant::now(), 0),
            memory: sets::Memory::detect(),
            control: None,
            control_wait: 0,
        };
        let saved_export = export_ui::SavedExport::load();
        app.export.apply_saved(saved_export, &app.presets);
        app.load_texture_library();
        // The HDRI that was in use last time comes back with the rest of the lighting.
        if let (4, Some(name)) = (display.env.preset, display.hdri.clone()) {
            app.use_hdri_from_library(&name);
        }
        app.set_mesh(Mesh::uv_sphere(1.0, 96, 48), "sphere".into());
        app.init_sets();
        if let Some(port) = control_port {
            match control::serve(port, cc.egui_ctx.clone()) {
                Ok(rx) => {
                    app.control = Some(rx);
                    eprintln!("control channel listening on 127.0.0.1:{port}");
                }
                Err(e) => app.status = format!("Could not open the control channel on port {port}: {e}"),
            }
        }
        if let Some(p) = initial {
            if is_project(&p) {
                app.open_path(&p);
            } else {
                app.load_mesh_file(&p);
            }
        } else if files::data_dir().join(op_project::autosave_path(None, Path::new("")).file_name().unwrap()).exists() {
            app.status = "An autosave from a previous session exists: use 'Recover autosave'.".into();
        }
        app
    }

    // ---- project lifecycle -----------------------------------------------------------

    fn set_mesh(&mut self, mut mesh: Mesh, name: String) {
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

    fn project_name(&self) -> String {
        self.project_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "untitled".into())
    }

    /// Switch between one texture per set and one texture per UDIM tile. Paint and bakes are cleared,
    /// because the textures they belong to are replaced.
    fn set_udim(&mut self, on: bool) {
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

    fn new_project(&mut self) {
        (self.quick_on, self.quick_edit, self.quick_sent) = (false, false, None);
        self.drop_project_textures();
        self.init_sets();
        self.set_view(View::Shaded);
        self.project_path = None;
        self.modified = false;
        self.status = "New project.".into();
    }

    /// Read a model file; true in the second place if its UVs had to be generated.
    fn read_mesh_file(path: &Path) -> Result<(Mesh, bool), String> {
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

    fn load_mesh_file(&mut self, path: &Path) -> bool {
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

    fn apply_project(&mut self, p: Project, path: Option<PathBuf>, modified: bool) {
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

    fn remember_project(&mut self, path: &Path) {
        files::push_recent(&mut self.recent, path);
        files::save_recent(&self.recent);
    }

    fn open_path(&mut self, path: &Path) {
        match op_project::load(path) {
            Ok(p) => {
                self.apply_project(p, Some(path.to_path_buf()), false);
                self.status = format!("Opened {}", path.display());
            }
            Err(e) => self.status = format!("Could not open {}: {e}", path.display()),
        }
    }

    fn recover_path(&self) -> PathBuf {
        op_project::autosave_path(self.project_path.as_deref(), &files::data_dir())
    }

    fn recover(&mut self) {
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

    fn request(&mut self, action: Pending, ctx: &egui::Context) {
        if self.modified {
            self.confirm = Some(action);
        } else {
            self.perform(action, ctx);
        }
    }

    fn perform(&mut self, action: Pending, ctx: &egui::Context) {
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

    fn capture_project(&self) -> Result<Project, String> {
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

    fn do_save(&mut self, mut path: PathBuf, ctx: &egui::Context) {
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

    fn start_autosave(&mut self) {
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

    fn start_export(&mut self) {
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

    // ---- file bar and dialogs -----------------------------------------------------------

    fn default_save_path(&self) -> String {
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
    fn save_viewport_image(&mut self) {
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

    fn default_export_dir(&self) -> PathBuf {
        match self.project_path.as_ref().and_then(|p| p.parent()) {
            Some(d) => d.join("export"),
            None => std::env::current_dir().unwrap_or_default().join("export"),
        }
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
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

fn srgb_for_display(c: [f32; 3]) -> [f32; 4] {
    [c[0], c[1], c[2], 1.0]
}

impl App {
    /// Tab: hide every panel but the 3D and 2D views, or bring them all back.
    fn toggle_panels(&mut self) {
        if let Some(saved) = self.stashed_dock.take() {
            self.dock = Some(saved);
            return;
        }
        let Some(current) = self.dock.take() else { return };
        let mut bare = DockState::new(vec![Tab::Viewport]);
        if dock::is_open(&current, Tab::Uv2d) {
            bare.main_surface_mut().split_right(egui_dock::NodeIndex::root(), 0.5, vec![Tab::Uv2d]);
        }
        self.stashed_dock = Some(current);
        self.dock = Some(bare);
    }

    fn handle_shortcuts(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        self.frame_asked = false;
        let typing = ctx.egui_wants_keyboard_input();
        if !typing {
            let (copy, paste) = ui.input(|i| {
                (i.events.iter().any(|e| matches!(e, egui::Event::Copy)), i.events.iter().any(|e| matches!(e, egui::Event::Paste(_))))
            });
            if copy {
                self.copy_layers(ctx);
            }
            if paste {
                self.paste_layers();
            }
        }
        // While the shortcuts window waits for a key, that key is for it alone.
        if self.rebinding.is_some() {
            return;
        }
        // The keys are consumed, so for example Tab does not also move focus around the menu bar.
        for action in ui.input_mut(|i| self.bindings.pressed(i, typing)) {
            self.run_action(action, ctx);
        }
    }

    fn run_action(&mut self, action: Action, ctx: &egui::Context) {
        let sets = self.set_ranges_len();
        match action {
            Action::Undo => self.do_undo(),
            Action::Redo => self.do_redo(),
            Action::New => self.request(Pending::New, ctx),
            Action::Open => {
                let start = self.project_path.clone().map(|p| p.display().to_string()).unwrap_or_default();
                self.dialog = Some(PathDialog { save: false, path: start });
            }
            Action::Save => match self.project_path.clone() {
                Some(p) => self.todo.push(Todo::Save(p)),
                None => self.dialog = Some(PathDialog { save: true, path: self.default_save_path() }),
            },
            Action::SaveAs => self.dialog = Some(PathDialog { save: true, path: self.default_save_path() }),
            Action::Export => {
                if self.export.dir.is_empty() {
                    self.export.dir = self.default_export_dir().display().to_string();
                }
                self.export.open = true;
            }
            Action::Quit => self.request(Pending::Quit, ctx),
            Action::Duplicate => self.layer_command(layers::LayerCmd::Duplicate),
            Action::Group => self.layer_command(layers::LayerCmd::Group),
            Action::Delete => self.layer_command(layers::LayerCmd::Delete),
            Action::Rename => self.layer_command(layers::LayerCmd::Rename),
            Action::NextSet if sets > 1 => self.switch_set((self.active + 1) % sets),
            Action::PrevSet if sets > 1 => self.switch_set((self.active + sets - 1) % sets),
            Action::HideSet if sets > 1 => self.toggle_set_visible(self.active),
            Action::NextSet | Action::PrevSet | Action::HideSet => {}
            Action::ShowAll => self.show_all_sets(),
            Action::Panels => self.toggle_panels(),
            Action::ViewBoth | Action::View3d | Action::View2d => {
                if let Some(mut dock) = self.dock.take() {
                    if action == Action::View3d {
                        dock::close(&mut dock, Tab::Uv2d);
                    } else {
                        dock::open(&mut dock, Tab::Uv2d);
                    }
                    self.dock = Some(dock);
                }
            }
            Action::Paint => self.tool = Tool::Paint,
            Action::Erase => self.tool = Tool::Erase,
            Action::Smudge => self.tool = Tool::Smudge,
            Action::Clone => self.tool = Tool::Clone,
            Action::Project => self.tool = Tool::Project,
            Action::Fill => self.tool = Tool::Fill,
            Action::HideTool => self.tool = Tool::Hide,
            Action::GeometryMask => self.use_geometry_mask(),
            Action::Smaller => self.brush.radius_pts = (self.brush.radius_pts * 0.85).max(2.0),
            Action::Larger => self.brush.radius_pts = (self.brush.radius_pts / 0.85).min(300.0),
            Action::Symmetry => {
                self.symmetry = if self.symmetry == 0 { 1 } else { 0 };
                self.status = if self.symmetry == 0 { "Symmetry off".into() } else { "Symmetry on: strokes are mirrored across X".into() };
            }
            Action::QuickMask => {
                self.quick_on = !self.quick_on;
                self.quick_edit = self.quick_on;
                self.status = if self.quick_on { "Quick mask on: paint to protect areas (the eraser frees them). Press its key again to leave.".into() } else { "Quick mask off.".into() };
            }
            Action::QuickEdit if self.quick_on => self.quick_edit = !self.quick_edit,
            Action::QuickEdit => {}
            Action::CycleView => {
                // Steps through the painted channels and back to the lit view.
                let next = match self.view {
                    View::Shaded => View::Channel(0),
                    View::Channel(n) if n < 4 => View::Channel(n + 1),
                    _ => View::Shaded,
                };
                self.set_view(next);
                self.status = format!("Viewport: {}", crate::ui::viewport::view_label(next));
            }
            Action::MaskView => {
                self.mask_view = !self.mask_view;
                self.status = if self.mask_view { "Showing the selected layer's mask on the model (press the key again to go back).".into() } else { String::new() };
            }
            Action::Wireframe => self.show_wireframe = !self.show_wireframe,
            Action::Frame => {
                self.frame_asked = true;
                self.frame_model();
            }
            Action::Render => self.start_render(),
            Action::SaveImage => self.save_viewport_image(),
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.housekeeping(&ctx);
        self.poll_control(&ctx);

        let raw_drops: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        let mut dropped = Vec::new();
        for p in raw_drops {
            match files::resolve_dropped(&p) {
                Ok(p) => dropped.push(p),
                Err(e) => self.status = format!("Drop failed: {e}"),
            }
        }
        // Image files go to the texture library; the first other file is a model or project to open.
        let (images, others): (Vec<PathBuf>, Vec<PathBuf>) = dropped.into_iter().partition(|p| textures::is_image_path(p));
        if !images.is_empty() {
            self.begin_texture_drop(&images, true);
        }
        if let Some(p) = others.into_iter().next() {
            let action = if is_project(&p) { Pending::Open(p) } else { Pending::Mesh(p) };
            self.request(action, &ctx);
        }

        self.handle_shortcuts(ui, &ctx);
        self.ui_frame(ui);
        self.start_browse(frame);
        self.texture_import_window(&ctx);
        self.drop_hint(&ctx);
        // A drag that ended anywhere that did not take it is over.
        if ctx.input(|i| !i.pointer.any_down()) {
            egui::DragAndDrop::clear_payload(&ctx);
        }
    }
}

fn main() -> eframe::Result {
    // winit's Wayland backend cannot accept files dragged in from a file manager, so prefer
    // XWayland when there is one. Set OPEN_PAINTER_WAYLAND=1 to stay on native Wayland.
    #[cfg(target_os = "linux")]
    if std::env::var_os("WAYLAND_DISPLAY").is_some() && std::env::var_os("DISPLAY").is_some() && std::env::var_os("OPEN_PAINTER_WAYLAND").is_none() {
        std::env::remove_var("WAYLAND_DISPLAY");
    }
    let mut initial = None;
    let mut control_port = None;
    let mut args = std::env::args_os().skip(1);
    while let Some(a) = args.next() {
        if a == "--control" {
            control_port = args.next().and_then(|p| p.to_str().and_then(|s| s.parse::<u16>().ok()));
            if control_port.is_none() {
                eprintln!("--control needs a port number");
                std::process::exit(2);
            }
        } else if initial.is_none() {
            initial = Some(PathBuf::from(a));
        }
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 850.0])
            .with_title("open-painter")
            // Lets the desktop match the window to the launcher entry (taskbar icon, grouping).
            .with_app_id("open-painter")
            .with_icon(egui::IconData { rgba: include_bytes!("icon.rgba").to_vec(), width: 64, height: 64 }),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native("open-painter", options, Box::new(|cc| Ok(Box::new(App::new(cc, initial, control_port)))))
}

/// Groups and fill layers hold no paint, so with a mask on them "layer content" means the mask.
pub(crate) fn effective_target_for(target: Target, node: Option<&op_core::Node>) -> Target {
    match node {
        Some(n) if target == Target::Content && !matches!(n.kind, NodeKind::Paint) && n.mask.is_some() => Target::Mask,
        _ => target,
    }
}

#[cfg(test)]
mod target_tests {
    use super::{effective_target_for, Target};
    use op_core::{Document, Mask, NodeKind};

    #[test]
    fn content_means_the_mask_only_on_masked_layers_without_paint() {
        let mut d = Document::default();
        let group = d.add(None, None, "g", NodeKind::Group { children: vec![] });
        let paint = d.add(None, None, "p", NodeKind::Paint);
        for id in [group, paint] {
            d.find_mut(id).unwrap().mask = None;
        }
        assert_eq!(effective_target_for(Target::Content, d.find(group)), Target::Content, "no mask: unchanged");
        d.find_mut(group).unwrap().mask = Some(Mask::new(false));
        d.find_mut(paint).unwrap().mask = Some(Mask::new(false));
        assert_eq!(effective_target_for(Target::Content, d.find(group)), Target::Mask);
        assert_eq!(effective_target_for(Target::Content, d.find(paint)), Target::Content, "paint layers keep their content");
        assert_eq!(effective_target_for(Target::Mask, d.find(paint)), Target::Mask);
        assert_eq!(effective_target_for(Target::Content, None), Target::Content);
    }
}

#[cfg(test)]
mod lazy_tests {
    use super::{hit_is_visible, lazy_step, push_recent, uv_in_triangle, DisplaySettings};

    #[test]
    fn a_point_is_in_a_triangle_whichever_way_it_winds() {
        let (a, b, c) = ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]);
        for (p, q, r) in [(a, b, c), (a, c, b)] {
            assert!(uv_in_triangle([0.25, 0.25], p, q, r));
            assert!(uv_in_triangle([0.5, 0.5], p, q, r), "on the edge counts");
            assert!(!uv_in_triangle([0.6, 0.6], p, q, r));
            assert!(!uv_in_triangle([-0.1, 0.2], p, q, r));
        }
    }

    #[test]
    fn display_settings_survive_a_round_trip_and_bad_files_give_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("display.json");
        assert_eq!(DisplaySettings::load(&path), DisplaySettings::default(), "no file: defaults");
        let mut s = DisplaySettings::default();
        s.env.preset = 4;
        s.env.exposure = 1.5;
        s.env.fxaa = false;
        s.hdri = Some("studio.hdr".into());
        std::fs::write(&path, serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(DisplaySettings::load(&path), s);
        // A file from an older version (missing keys) and hand-edited nonsense are both harmless.
        std::fs::write(&path, r#"{"env":{"exposure":1e9,"preset":77,"tonemap":9,"rotation":-5}}"#).unwrap();
        let odd = DisplaySettings::load(&path);
        assert_eq!((odd.env.exposure, odd.env.preset, odd.env.tonemap, odd.env.rotation), (3.0, 4, 2, 0.0));
        assert!(odd.env.show_transparency, "missing keys take their defaults");
        std::fs::write(&path, "not json at all").unwrap();
        assert_eq!(DisplaySettings::load(&path), DisplaySettings::default());
    }

    #[test]
    fn clicks_pass_through_hidden_parts_and_cut_away_surfaces() {
        let hidden = std::collections::HashSet::from([3usize]);
        let point = glam::Vec3::new(0.5, 0.0, 0.0);
        assert!(hit_is_visible(&hidden, [0.0; 4], 0, point));
        assert!(!hit_is_visible(&hidden, [0.0; 4], 3, point), "a hidden triangle");
        // A plane cutting everything with x > 0.2: the point at x = 0.5 is cut away, x = -0.5 is not.
        let plane = [1.0, 0.0, 0.0, 0.2];
        assert!(!hit_is_visible(&hidden, plane, 0, point));
        assert!(hit_is_visible(&hidden, plane, 0, glam::Vec3::new(-0.5, 0.0, 0.0)));
    }

    #[test]
    fn recent_colours_are_newest_first_unique_and_capped() {
        let mut list = Vec::new();
        for i in 0..20 {
            push_recent(&mut list, [i as f32 / 20.0, 0.0, 0.0]);
        }
        assert_eq!(list.len(), 12);
        assert_eq!(list[0], [19.0 / 20.0, 0.0, 0.0]);
        // Using an older colour again moves it to the front instead of duplicating it.
        let old = list[5];
        push_recent(&mut list, old);
        assert_eq!(list[0], old);
        assert_eq!(list.iter().filter(|c| **c == old).count(), 1);
        push_recent(&mut list, old);
        assert_eq!(list.len(), 12);
    }

    #[test]
    fn the_brush_stays_put_while_the_string_is_slack() {
        assert_eq!(lazy_step([10.0, 10.0], [14.0, 13.0], 6.0), [10.0, 10.0]);
    }

    #[test]
    fn a_taut_string_drags_the_brush_to_exactly_the_string_length() {
        let p = lazy_step([0.0, 0.0], [30.0, 40.0], 20.0);
        // The cursor is 50 away, so the brush ends up 20 from it, along the line between them.
        assert!((p[0] - 18.0).abs() < 1e-4 && (p[1] - 24.0).abs() < 1e-4, "{p:?}");
        let rest = ((30.0 - p[0]).powi(2) + (40.0 - p[1]).powi(2)).sqrt();
        assert!((rest - 20.0).abs() < 1e-4);
    }
}
