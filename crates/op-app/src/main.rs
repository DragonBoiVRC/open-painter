#![cfg_attr(all(windows, not(debug_assertions), not(feature = "console")), windows_subsystem = "windows")]

mod camera;
mod composite;
mod decal;
mod control;
mod history;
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

/// One undoable step. Structure edits store both document states; stroke steps are
/// kept on the GPU (texture snapshots) and only counted here, in order.
enum Hist {
    Doc { before: Document, after: Document },
    Stroke,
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
    clipboard: Option<(usize, Vec<op_core::Node>)>,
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
                    let ctx = ExportContext { project: &project, texture_set: &job.name, mesh: &mesh_name, out_dir: &dir, udim: job.udim };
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

    // ---- baking -----------------------------------------------------------------------

    fn clear_baked(&mut self) {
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
    fn set_view(&mut self, view: View) {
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

    fn load_high_poly(&mut self) {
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

    fn start_bake(&mut self) {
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

    fn poll_bake(&mut self, ctx: &egui::Context) {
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

    fn import_preset(&mut self) {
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
    fn housekeeping(&mut self, ctx: &egui::Context) {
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
    fn save_layout_if_changed(&mut self) {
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
    fn save_display_if_changed(&mut self) {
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

    // ---- history -------------------------------------------------------------------

    fn clear_redo(&mut self) {
        if !self.redo.is_empty() {
            self.redo.clear();
            self.pending.push(PaintOp::DropRedo);
        }
        self.drop_other_redo();
    }

    fn push_hist(&mut self, h: Hist) {
        self.undo.push(h);
        self.hist_order.push(self.active);
        if self.undo.len() > MAX_HISTORY {
            self.undo.remove(0);
            // The oldest entry of this set is the first one in the order list that names it.
            if let Some(at) = self.hist_order.iter().position(|s| *s == self.active) {
                self.hist_order.remove(at);
            }
        }
        self.clear_redo();
        self.modified = true;
    }

    /// Tell the GPU which node ids history may still resurrect, so it can free the rest.
    fn send_gc(&mut self) {
        let mut keep = self.doc.ids();
        for h in self.undo.iter().chain(&self.redo) {
            if let Hist::Doc { before, after } = h {
                keep.extend(before.ids());
                keep.extend(after.ids());
            }
        }
        keep.sort_unstable();
        keep.dedup();
        self.pending.push(PaintOp::Gc(keep));
    }

    /// Record a structural edit that already happened (`before` is the state prior to it).
    fn record(&mut self, before: Document) {
        if self.doc != before {
            self.thumbs_dirty();
            let after = self.doc.clone();
            self.push_hist(Hist::Doc { before, after });
            self.send_gc();
        }
    }

    fn edit(&mut self, f: impl FnOnce(&mut Document)) {
        let before = self.doc.clone();
        f(&mut self.doc);
        self.record(before);
    }

    fn fix_selection(&mut self) {
        if self.selected.is_some_and(|id| self.doc.find(id).is_none()) {
            self.selected = None;
        }
    }

    /// Undo the most recent edit in any texture set, switching to its set first.
    fn do_undo(&mut self) {
        eprintln!("[undo] requested: hist_order={:?} undo={} active={}", self.hist_order, self.undo.len(), self.active);
        let Some(&set) = self.hist_order.last() else { return };
        if set != self.active {
            self.switch_set(set);
        }
        self.hist_order.pop();
        self.redo_order.push(set);
        self.undo_here();
    }

    fn do_redo(&mut self) {
        let Some(&set) = self.redo_order.last() else { return };
        if set != self.active {
            self.switch_set(set);
        }
        self.redo_order.pop();
        self.hist_order.push(set);
        self.redo_here();
    }

    fn can_undo(&self) -> bool {
        !self.hist_order.is_empty()
    }

    fn can_redo(&self) -> bool {
        !self.redo_order.is_empty()
    }

    fn undo_here(&mut self) {
        match self.undo.pop() {
            Some(Hist::Doc { before, after }) => {
                self.doc = before.clone();
                self.redo.push(Hist::Doc { before, after });
                self.fix_selection();
                self.send_gc();
                self.modified = true;
            }
            Some(Hist::Stroke) => {
                eprintln!("[undo] queued stroke undo");
                self.pending.push(PaintOp::UndoStroke);
                self.redo.push(Hist::Stroke);
                self.modified = true;
            }
            None => {}
        }
    }

    fn redo_here(&mut self) {
        match self.redo.pop() {
            Some(Hist::Doc { before, after }) => {
                self.doc = after.clone();
                self.undo.push(Hist::Doc { before, after });
                self.fix_selection();
                self.send_gc();
                self.modified = true;
            }
            Some(Hist::Stroke) => {
                self.pending.push(PaintOp::RedoStroke);
                self.undo.push(Hist::Stroke);
                self.modified = true;
            }
            None => {}
        }
    }

    // ---- painting ------------------------------------------------------------------

    /// The layer and channel set the brush would write to right now.
    fn paint_target(&self) -> Result<(NodeId, Target), &'static str> {
        if self.quick_edit {
            return Ok((paint::QUICK_ID, Target::Mask));
        }
        let node = self.selected.and_then(|id| self.doc.find(id)).ok_or("Select a layer to paint on")?;
        match self.target {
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
    fn auto_mask_value(&self) -> f32 {
        1.0 - self.mask_start_value()
    }

    /// What the selected layer's mask held before any painting (white if there is none).
    fn mask_start_value(&self) -> f32 {
        if self.quick_edit {
            return 1.0; // the quick mask starts free: strokes protect, the eraser frees again
        }
        let white = self.selected.and_then(|id| self.doc.find(id)).and_then(|n| n.mask.as_ref()).is_none_or(|m| m.init_white);
        if white { 1.0 } else { 0.0 }
    }

    /// The value a mask stroke writes: the mask value setting, or with the Erase tool the mask's
    /// starting value, which undoes painting.
    fn mask_paint_value(&self, erase: bool) -> f32 {
        if erase { self.mask_start_value() } else { self.mask_value.unwrap_or_else(|| self.auto_mask_value()).clamp(0.0, 1.0) }
    }

    /// The stamps for one dab position: one stamp, or with the Spray tool a few small dots scattered
    /// over the brush's disc.
    fn push_dabs(&self, brush: [f32; 4], target: Target, dir: [f32; 2], out: &mut Vec<Stamp>) {
        if self.tool != Tool::Spray {
            out.push(self.make_stamp_raw(brush, target, dir));
            return;
        }
        for _ in 0..3 {
            let (a, d, s) = (next_random(&self.rng) * std::f32::consts::TAU, next_random(&self.rng).sqrt() * brush[2], 0.5 + next_random(&self.rng));
            out.push(self.make_stamp_raw([brush[0] + a.cos() * d, brush[1] + a.sin() * d, brush[2] * 0.1 * s, 1.0], target, dir));
        }
    }

    fn make_stamp(&self, px: [f32; 2], ppp: f32, target: Target, dir: [f32; 2]) -> Stamp {
        let mut s = self.mirrored_stamp(px, ppp, target, dir);
        // As in mirroring: smudge and clone read from a point on screen, which a copy would get wrong.
        if self.radial > 1 && !matches!(self.tool, Tool::Smudge | Tool::Clone) {
            let axis = if self.symmetry == 0 { 2 } else { self.symmetry };
            let (lo, hi) = self.mesh.bounds();
            let mid = [0, 1, 2].map(|i| (lo[i] + hi[i]) * 0.5);
            // The centre on the two other axes, in the order the shader rotates them.
            let (u, v) = (axis as usize % 3, (axis as usize + 1) % 3);
            s.shape[3] = (10 * self.radial.min(32) + axis) as f32;
            [s.opacity[2], s.opacity[3]] = [mid[u], mid[v]];
        }
        s
    }

    fn mirrored_stamp(&self, px: [f32; 2], ppp: f32, target: Target, dir: [f32; 2]) -> Stamp {
        self.make_stamp_raw([px[0], px[1], self.brush.radius_pts * ppp, self.brush.hardness], target, dir)
    }

    /// A stamp with the current tool and channels at an explicit `brush` (position, radius, hardness),
    /// with the brush's shape, rotation and jitter applied. `dir` is the stroke direction.
    fn make_stamp_raw(&self, mut brush: [f32; 4], target: Target, dir: [f32; 2]) -> Stamp {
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
    fn push_stroke_limit(&mut self, layer: NodeId, target: Target) {
        let k = self.brush.stroke_opacity;
        let tool_ok = matches!(self.tool, Tool::Paint | Tool::Project | Tool::Spray) || (self.tool == Tool::Erase && target == Target::Mask);
        self.stroke_limited = k < 0.999 && tool_ok;
        if self.stroke_limited {
            let mask_value = self.mask_paint_value(self.tool == Tool::Erase);
            self.pending.push(PaintOp::StrokeOpacity { layer, target, opacity: k, mask_value });
        }
    }

    /// Remember the colour being painted with, for the swatch strip.
    fn note_color(&mut self) {
        if self.channels.base {
            push_recent(&mut self.recent_colors, self.channels.base_color);
        }
    }

    fn begin_line(&mut self, from: [f32; 2], ppp: f32, layer: NodeId, target: Target) {
        let spacing = (self.brush.radius_pts * ppp * self.brush.spacing).max(1.0);
        self.stroke = Stroke { active: true, last_px: from, next_in: spacing };
        self.pending.push(PaintOp::BeginStroke { layer, target });
        self.push_hist(Hist::Stroke);
        self.push_stroke_limit(layer, target);
    }

    /// Lazy mouse: where the brush goes when the cursor is at `cursor`. The brush only moves once
    /// the cursor pulls the string taut, so the stroke smooths out hand wobble.
    fn lazy_follow(&mut self, cursor: [f32; 2], ppp: f32) -> [f32; 2] {
        let string = self.brush.lazy_radius * ppp;
        if string <= 0.0 || !self.stroke.active {
            self.lazy_pos = Some(cursor);
            return cursor;
        }
        let p = lazy_step(self.lazy_pos.unwrap_or(cursor), cursor, string);
        self.lazy_pos = Some(p);
        p
    }

    fn stroke_to(&mut self, to: [f32; 2], ppp: f32, layer: NodeId, target: Target, out: &mut Vec<Stamp>) {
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
    fn stroke_to_uv(&mut self, to: [f32; 2], radius: f32, layer: NodeId, target: Target, out: &mut Vec<Stamp>) {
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
    fn picked_triangles(&mut self, origin: glam::Vec3, dir: glam::Vec3) -> Option<(Vec<usize>, Vec<[f32; 2]>)> {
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
    fn region_of(&mut self, set: usize, first: usize) -> Option<(Vec<usize>, Vec<[f32; 2]>)> {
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
    fn hide_at(&mut self, origin: glam::Vec3, dir: glam::Vec3, show: bool) {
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
    fn fill_op(&self, layer: NodeId, target: Target, uvs: Vec<[f32; 2]>, hide: bool) -> PaintOp {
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
    fn fill_drag_at(&mut self, origin: glam::Vec3, dir: glam::Vec3, hide: bool) {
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
    fn fill_at(&mut self, origin: glam::Vec3, dir: glam::Vec3, hide: bool) {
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
    fn section_plane(&self) -> [f32; 4] {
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
    fn use_geometry_mask(&mut self) {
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

    fn clear_target(&mut self) {
        match self.paint_target() {
            Ok((layer, target)) => {
                self.pending.push(PaintOp::BeginStroke { layer, target });
                self.pending.push(PaintOp::Clear { layer, target });
                self.push_hist(Hist::Stroke);
            }
            Err(msg) => self.status = msg.to_string(),
        }
    }

    // ---- layer panel -----------------------------------------------------------------

    fn add_node(&mut self, prefix: &str, kind: NodeKind) {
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

    fn apply_gen_action(&mut self, id: NodeId, action: GenAction) {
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
    fn drive_procgen(&mut self, ctx: &egui::Context) {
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
    fn take_batches(&mut self, mut ops: Vec<PaintOp>) -> Vec<viewport::SetBatch> {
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

    fn add_smart_material(&mut self, index: usize) {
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

    fn save_smart_material(&mut self) {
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

    fn save_smart_mask(&mut self, name: String) {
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

    fn commit_gesture(&mut self, ui: &egui::Ui) {
        if self.gesture_before.is_some() && !ui.input(|i| i.pointer.any_down()) {
            if let Some(before) = self.gesture_before.take() {
                self.record(before);
            }
        }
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
        for px in rgba.chunks_exact_mut(4) {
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
        if self.show_shortcuts {
            let mut open = true;
            egui::Window::new("Keyboard shortcuts").open(&mut open).collapsible(false).resizable(false).show(ctx, |ui| {
                egui::Grid::new("shortcut_grid").num_columns(2).spacing([24.0, 4.0]).show(ui, |ui| {
                    for (keys, what) in [
                        ("Ctrl+N / Ctrl+O / Ctrl+S", "new / open / save"),
                        ("Ctrl+Shift+S / Ctrl+E", "save as / export textures"),
                        ("Tab", "hide or show all panels"),
                        ("F1 / F3 / F4", "3D and 2D views / 3D only / show the 2D view"),
                        ("Shift + click", "paint a straight line from the last stroke"),
                        ("Ctrl+Z / Ctrl+Y", "undo / redo"),
                        ("Ctrl+D / Ctrl+G", "duplicate / group the selected layer"),
                        ("Delete / F2", "delete / rename the selected layer"),
                        ("Ctrl+PageUp / PageDown", "previous / next texture set"),
                        ("Ctrl + click", "pick the texture set under the cursor"),
                        ("H / Shift+H", "hide or show the active material / show all"),
                        ("P / E  or  1 / 2", "paint / erase"),
                        ("S / K / J / G  or  3 / 4 / 5 / 6", "smudge / clone / projection / fill"),
                        ("7", "hide parts of the model"),
                        ("8", "geometry mask: show the layer only on the parts you click"),
                        ("Y / U", "quick mask on or off / edit it"),
                        ("Ctrl + click (clone)", "set the clone source"),
                        ("I / Shift+I", "pick the colour / every channel under the cursor"),
                        ("L", "toggle symmetry"),
                        ("W", "show or hide the mesh edges"),
                        ("F12", "save the 3D view as a PNG"),
                        ("\\", "show the selected layer's mask on the model"),
                        ("C", "cycle base color / roughness / metallic / emissive / opacity views"),
                        ("[  ]", "smaller / larger brush"),
                        ("F", "frame the model"),
                        ("Alt + left drag", "orbit"),
                        ("Middle drag", "pan"),
                        ("Alt + right drag, scroll", "zoom"),
                        ("Ctrl + right drag", "brush size and hardness"),
                    ] {
                        ui.label(egui::RichText::new(keys).strong());
                        ui.label(what);
                        ui.end_row();
                    }
                });
            });
            self.show_shortcuts = open;
        }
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
        use egui::{Key, Modifiers};
        let (undo, redo, save, save_as, export, new, open, quit, dup, group, next_set, prev_set) = ui.input_mut(|i| {
            let redo = i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z) || i.consume_key(Modifiers::COMMAND, Key::Y);
            let undo = i.consume_key(Modifiers::COMMAND, Key::Z);
            let save_as = i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::S);
            let save = i.consume_key(Modifiers::COMMAND, Key::S);
            let export = i.consume_key(Modifiers::COMMAND, Key::E);
            let new = i.consume_key(Modifiers::COMMAND, Key::N);
            let open = i.consume_key(Modifiers::COMMAND, Key::O);
            let quit = i.consume_key(Modifiers::COMMAND, Key::Q);
            let dup = i.consume_key(Modifiers::COMMAND, Key::D);
            let group = i.consume_key(Modifiers::COMMAND, Key::G);
            let next_set = i.consume_key(Modifiers::COMMAND, Key::PageDown);
            let prev_set = i.consume_key(Modifiers::COMMAND, Key::PageUp);
            (undo, redo, save, save_as, export, new, open, quit, dup, group, next_set, prev_set)
        });
        if dup {
            self.layer_command(layers::LayerCmd::Duplicate);
        }
        if group {
            self.layer_command(layers::LayerCmd::Group);
        }
        if !ctx.egui_wants_keyboard_input() {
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
        let sets = self.set_ranges_len();
        if next_set && sets > 1 {
            self.switch_set((self.active + 1) % sets);
        }
        if prev_set && sets > 1 {
            self.switch_set((self.active + sets - 1) % sets);
        }
        if undo {
            self.do_undo();
        }
        if redo {
            self.do_redo();
        }
        if save {
            match self.project_path.clone() {
                Some(p) => self.todo.push(Todo::Save(p)),
                None => self.dialog = Some(PathDialog { save: true, path: self.default_save_path() }),
            }
        }
        if save_as {
            self.dialog = Some(PathDialog { save: true, path: self.default_save_path() });
        }
        if export {
            if self.export.dir.is_empty() {
                self.export.dir = self.default_export_dir().display().to_string();
            }
            self.export.open = true;
        }
        if new {
            self.request(Pending::New, ctx);
        }
        if open {
            let start = self.project_path.clone().map(|p| p.display().to_string()).unwrap_or_default();
            self.dialog = Some(PathDialog { save: false, path: start });
        }
        if quit {
            self.request(Pending::Quit, ctx);
        }

        // Single-key shortcuts must not fire while a text field has focus.
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (hide, show_all) = ui.input(|i| (i.key_pressed(Key::H) && !i.modifiers.any(), i.key_pressed(Key::H) && i.modifiers.shift && !i.modifiers.command));
        if show_all {
            self.show_all_sets();
        } else if hide && self.set_ranges_len() > 1 {
            self.toggle_set_visible(self.active);
        }
        // Tab is consumed so egui does not also move keyboard focus around the menu bar.
        let tab = ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Tab));
        let (f1, f3, f4) = ui.input(|i| {
            let plain = !i.modifiers.any();
            (i.key_pressed(Key::F1) && plain, i.key_pressed(Key::F3) && plain, i.key_pressed(Key::F4) && plain)
        });
        if tab {
            self.toggle_panels();
        }
        if f1 || f3 || f4 {
            if let Some(mut dock) = self.dock.take() {
                // F1: 3D and 2D together. F3: the 3D view alone. F4: bring the 2D view to the front.
                if f3 {
                    dock::close(&mut dock, Tab::Uv2d);
                } else {
                    dock::open(&mut dock, Tab::Uv2d);
                }
                self.dock = Some(dock);
            }
        }
        let (delete, rename) = ui.input(|i| (i.key_pressed(Key::Delete), i.key_pressed(Key::F2)));
        if delete {
            self.layer_command(layers::LayerCmd::Delete);
        }
        if rename {
            self.layer_command(layers::LayerCmd::Rename);
        }
        if ui.input(|i| i.key_pressed(Key::C) && !i.modifiers.any()) {
            // C steps through the painted channels and back to the lit view.
            let next = match self.view {
                View::Shaded => View::Channel(0),
                View::Channel(n) if n < 4 => View::Channel(n + 1),
                _ => View::Shaded,
            };
            self.set_view(next);
            self.status = format!("Viewport: {}", crate::ui::viewport::view_label(next));
        }
        if ui.input(|i| i.key_pressed(Key::Backslash) && !i.modifiers.any()) {
            self.mask_view = !self.mask_view;
            self.status = if self.mask_view { "Showing the selected layer's mask on the model (\\ to go back).".into() } else { String::new() };
        }
        if ui.input(|i| i.key_pressed(Key::F10)) {
            self.start_render();
        }
        if ui.input(|i| i.key_pressed(Key::F12)) {
            self.save_viewport_image();
        }
        if ui.input(|i| i.key_pressed(Key::Y) && !i.modifiers.any()) {
            self.quick_on = !self.quick_on;
            self.quick_edit = self.quick_on;
            self.status = if self.quick_on { "Quick mask on: paint to protect areas (the eraser frees them). Y leaves it, U toggles editing.".into() } else { "Quick mask off.".into() };
        }
        if ui.input(|i| i.key_pressed(Key::U) && !i.modifiers.any()) && self.quick_on {
            self.quick_edit = !self.quick_edit;
        }
        if ui.input(|i| i.key_pressed(Key::W) && !i.modifiers.any()) {
            self.show_wireframe = !self.show_wireframe;
        }
        if ui.input(|i| i.key_pressed(Key::L) && !i.modifiers.any()) {
            self.symmetry = if self.symmetry == 0 { 1 } else { 0 };
            self.status = if self.symmetry == 0 { "Symmetry off".into() } else { "Symmetry on: strokes are mirrored across X".into() };
        }
        let (smaller, larger, paint, erase, smudge, clone, project, fill, frame) = ui.input(|i| {
            (
                i.key_pressed(Key::OpenBracket),
                i.key_pressed(Key::CloseBracket),
                i.key_pressed(Key::P) || i.key_pressed(Key::Num1),
                i.key_pressed(Key::E) || i.key_pressed(Key::Num2),
                i.key_pressed(Key::S) && !i.modifiers.any() || i.key_pressed(Key::Num3),
                i.key_pressed(Key::K) && !i.modifiers.any() || i.key_pressed(Key::Num4),
                i.key_pressed(Key::J) && !i.modifiers.any() || i.key_pressed(Key::Num5),
                i.key_pressed(Key::G) && !i.modifiers.any() || i.key_pressed(Key::Num6),
                i.key_pressed(Key::F) && !i.modifiers.any(),
            )
        });
        if smaller {
            self.brush.radius_pts = (self.brush.radius_pts * 0.85).max(2.0);
        }
        if larger {
            self.brush.radius_pts = (self.brush.radius_pts / 0.85).min(300.0);
        }
        if paint {
            self.tool = Tool::Paint;
        }
        if erase {
            self.tool = Tool::Erase;
        }
        if smudge {
            self.tool = Tool::Smudge;
        }
        if clone {
            self.tool = Tool::Clone;
        }
        if project {
            self.tool = Tool::Project;
        }
        if fill {
            self.tool = Tool::Fill;
        }
        if ui.input(|i| i.key_pressed(Key::Num7)) {
            self.tool = Tool::Hide;
        }
        if ui.input(|i| i.key_pressed(Key::Num8)) {
            self.use_geometry_mask();
        }
        if frame {
            self.frame_model();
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
