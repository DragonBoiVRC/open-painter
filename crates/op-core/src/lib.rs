//! Document model for open-painter: the layer stack. No GPU, no UI.
//!
//! `nodes` lists are ordered **bottom to top** (index 0 is composited first).

pub mod blend;
pub mod graph;
pub mod normal;
pub mod smart;

use graph::Graph;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type NodeId = u64;

/// One baked map: 16-bit normalised texels, either 1 channel (scalar) or 3 (vector/color).
/// Compact on purpose: baked maps are the largest data in a project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BakedMap {
    pub size: u32,
    pub channels: u8,
    pub data: Vec<u16>,
}

impl BakedMap {
    pub fn new(size: u32, channels: u8, data: Vec<u16>) -> Result<Self, String> {
        if !matches!(channels, 1 | 3) {
            return Err(format!("a baked map has 1 or 3 channels, not {channels}"));
        }
        let want = size as usize * size as usize * channels as usize;
        if size == 0 || data.len() != want {
            return Err(format!("{size}x{size}x{channels} needs {want} values, got {}", data.len()));
        }
        Ok(Self { size, channels, data })
    }

    /// A map filled with one value, for tests and neutral defaults.
    pub fn filled(size: u32, channels: u8, value: [f32; 3]) -> Self {
        let n = size as usize * size as usize;
        let mut data = Vec::with_capacity(n * channels as usize);
        for _ in 0..n {
            for c in 0..channels as usize {
                data.push(Self::quantize(value[c]));
            }
        }
        Self { size, channels, data }
    }

    pub fn quantize(v: f32) -> u16 {
        (v.clamp(0.0, 1.0) * 65535.0).round() as u16
    }

    pub fn texels(&self) -> usize {
        self.size as usize * self.size as usize
    }

    /// Texel `i` as RGB; scalar maps repeat their value.
    pub fn texel(&self, i: usize) -> [f32; 3] {
        let f = |v: u16| v as f32 / 65535.0;
        match self.channels {
            1 => {
                let v = f(self.data[i]);
                [v, v, v]
            }
            _ => [f(self.data[i * 3]), f(self.data[i * 3 + 1]), f(self.data[i * 3 + 2])],
        }
    }

    pub fn set_texel(&mut self, i: usize, v: [f32; 3]) {
        match self.channels {
            1 => self.data[i] = Self::quantize(v[0]),
            _ => {
                for c in 0..3 {
                    self.data[i * 3 + c] = Self::quantize(v[c]);
                }
            }
        }
    }
}

/// Maps that are baked from the mesh (and optionally a high-poly source) rather than painted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MeshMap {
    Id,
    AmbientOcclusion,
    Curvature,
    WorldSpaceNormal,
    Position,
    Thickness,
    /// Tangent-space normal map (OpenGL convention, +Y up), encoded 0..1.
    NormalBase,
    HeightBase,
    BentNormals,
    OpacityBase,
}

impl MeshMap {
    pub const ALL: [MeshMap; 10] = [
        MeshMap::Id,
        MeshMap::AmbientOcclusion,
        MeshMap::Curvature,
        MeshMap::WorldSpaceNormal,
        MeshMap::Position,
        MeshMap::Thickness,
        MeshMap::NormalBase,
        MeshMap::HeightBase,
        MeshMap::BentNormals,
        MeshMap::OpacityBase,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MeshMap::Id => "ID",
            MeshMap::AmbientOcclusion => "Ambient occlusion",
            MeshMap::Curvature => "Curvature",
            MeshMap::WorldSpaceNormal => "World space normal",
            MeshMap::Position => "Position",
            MeshMap::Thickness => "Thickness",
            MeshMap::NormalBase => "Normal (tangent space)",
            MeshMap::HeightBase => "Height",
            MeshMap::BentNormals => "Bent normals",
            MeshMap::OpacityBase => "Opacity",
        }
    }

    /// Value used where nothing has been baked: a neutral, "no detail" result.
    pub fn default_value(self) -> [f32; 3] {
        match self {
            MeshMap::Id | MeshMap::Position | MeshMap::Thickness => [0.0; 3],
            MeshMap::AmbientOcclusion | MeshMap::OpacityBase => [1.0; 3],
            MeshMap::Curvature | MeshMap::HeightBase | MeshMap::WorldSpaceNormal => [0.5; 3],
            MeshMap::NormalBase | MeshMap::BentNormals => [0.5, 0.5, 1.0],
        }
    }

    /// Channel count of the baked map.
    pub fn channels(self) -> u8 {
        if self.is_scalar() { 1 } else { 3 }
    }

    /// True for maps that are a single value per texel.
    pub fn is_scalar(self) -> bool {
        matches!(
            self,
            MeshMap::AmbientOcclusion | MeshMap::Curvature | MeshMap::Thickness | MeshMap::HeightBase | MeshMap::OpacityBase
        )
    }
}

/// What the viewport and exporters show where the layer stack leaves a texel uncovered.
pub const FALLBACK_BASE: [f32; 3] = [0.18, 0.18, 0.18];
pub const FALLBACK_METALLIC: f32 = 0.0;
pub const FALLBACK_ROUGHNESS: f32 = 0.5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    Add,
    Subtract,
    Darken,
    Lighten,
    Difference,
    SoftLight,
    HardLight,
    ColorDodge,
    ColorBurn,
    LinearBurn,
    Exclusion,
    Divide,
    Hue,
    Saturation,
    Color,
    Luminosity,
    LinearLight,
    VividLight,
    PinLight,
    HardMix,
    SignedAdd,
    InverseSubtract,
    InverseDivide,
    InverseDifference,
    Value,
}

impl BlendMode {
    pub const ALL: [BlendMode; 29] = [
        BlendMode::Normal,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::Add,
        BlendMode::Subtract,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::Difference,
        BlendMode::SoftLight,
        BlendMode::HardLight,
        BlendMode::ColorDodge,
        BlendMode::ColorBurn,
        BlendMode::LinearBurn,
        BlendMode::Exclusion,
        BlendMode::Divide,
        BlendMode::Hue,
        BlendMode::Saturation,
        BlendMode::Color,
        BlendMode::Luminosity,
        BlendMode::LinearLight,
        BlendMode::VividLight,
        BlendMode::PinLight,
        BlendMode::HardMix,
        BlendMode::SignedAdd,
        BlendMode::InverseSubtract,
        BlendMode::InverseDivide,
        BlendMode::InverseDifference,
        BlendMode::Value,
    ];

    pub fn name(self) -> &'static str {
        match self {
            BlendMode::Normal => "Normal",
            BlendMode::Multiply => "Multiply",
            BlendMode::Screen => "Screen",
            BlendMode::Overlay => "Overlay",
            BlendMode::Add => "Add",
            BlendMode::Subtract => "Subtract",
            BlendMode::Darken => "Darken",
            BlendMode::Lighten => "Lighten",
            BlendMode::Difference => "Difference",
            BlendMode::SoftLight => "Soft light",
            BlendMode::HardLight => "Hard light",
            BlendMode::ColorDodge => "Color dodge",
            BlendMode::ColorBurn => "Color burn",
            BlendMode::LinearBurn => "Linear burn",
            BlendMode::Exclusion => "Exclusion",
            BlendMode::Divide => "Divide",
            BlendMode::Hue => "Hue",
            BlendMode::Saturation => "Saturation",
            BlendMode::Color => "Color",
            BlendMode::Luminosity => "Luminosity",
            BlendMode::LinearLight => "Linear light",
            BlendMode::VividLight => "Vivid light",
            BlendMode::PinLight => "Pin light",
            BlendMode::HardMix => "Hard mix",
            BlendMode::SignedAdd => "Signed add",
            BlendMode::InverseSubtract => "Inverse subtract",
            BlendMode::InverseDivide => "Inverse divide",
            BlendMode::InverseDifference => "Inverse difference",
            BlendMode::Value => "Value",
        }
    }

    /// Index shared with the compositor shader.
    pub fn index(self) -> u32 {
        Self::ALL.iter().position(|m| *m == self).unwrap() as u32
    }
}

/// A texture used as the source of one channel of a fill layer. `id` names an image in the
/// project's texture library (a content hash); the flags adjust how its pixels are read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TexRef {
    pub id: String,
    /// Use `1 - value` (for scalar channels).
    #[serde(default)]
    pub invert: bool,
    /// The normal map's green channel points down (DirectX convention) and must be flipped.
    #[serde(default)]
    pub flip_green: bool,
}

/// True for ids of the form the texture library makes (32 lowercase hex digits). A project file may
/// only name textures like this, so it can never smuggle in a path.
pub fn is_valid_texture_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl TexRef {
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into(), invert: false, flip_green: false }
    }
}

/// The channels of a fill layer that read a texture instead of a constant. A channel with a texture
/// is active; the texture's pixels replace the constant.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FillMaps {
    #[serde(default)]
    pub base: Option<TexRef>,
    #[serde(default)]
    pub metallic: Option<TexRef>,
    #[serde(default)]
    pub roughness: Option<TexRef>,
    #[serde(default)]
    pub height: Option<TexRef>,
    /// Tangent-space normal map; combined with painted height and the baked normal map.
    #[serde(default)]
    pub normal: Option<TexRef>,
    #[serde(default)]
    pub emissive: Option<TexRef>,
    #[serde(default)]
    pub opacity: Option<TexRef>,
}

/// The channels a texture can feed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slot {
    BaseColor,
    Metallic,
    Roughness,
    Height,
    Normal,
    Emissive,
    Opacity,
}

impl Slot {
    pub const ALL: [Slot; 7] = [Slot::BaseColor, Slot::Metallic, Slot::Roughness, Slot::Height, Slot::Normal, Slot::Emissive, Slot::Opacity];

    pub fn label(self) -> &'static str {
        match self {
            Slot::BaseColor => "Base color",
            Slot::Metallic => "Metallic",
            Slot::Roughness => "Roughness",
            Slot::Height => "Height",
            Slot::Normal => "Normal",
            Slot::Emissive => "Emissive",
            Slot::Opacity => "Opacity",
        }
    }
}

impl FillMaps {
    pub fn get(&self, slot: Slot) -> Option<&TexRef> {
        match slot {
            Slot::BaseColor => self.base.as_ref(),
            Slot::Metallic => self.metallic.as_ref(),
            Slot::Roughness => self.roughness.as_ref(),
            Slot::Height => self.height.as_ref(),
            Slot::Normal => self.normal.as_ref(),
            Slot::Emissive => self.emissive.as_ref(),
            Slot::Opacity => self.opacity.as_ref(),
        }
    }

    pub fn set(&mut self, slot: Slot, tex: Option<TexRef>) {
        match slot {
            Slot::BaseColor => self.base = tex,
            Slot::Metallic => self.metallic = tex,
            Slot::Roughness => self.roughness = tex,
            Slot::Height => self.height = tex,
            Slot::Normal => self.normal = tex,
            Slot::Emissive => self.emissive = tex,
            Slot::Opacity => self.opacity = tex,
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (Slot, &TexRef)> {
        Slot::ALL.into_iter().filter_map(|s| self.get(s).map(|t| (s, t)))
    }

    pub fn is_empty(&self) -> bool {
        self.iter().next().is_none()
    }
}

/// How a fill layer's textures are laid over the UV layout: scaled, shifted and turned.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UvTransform {
    /// How many times the texture repeats across the UV square.
    pub tiling: [f32; 2],
    pub offset: [f32; 2],
    /// Counter-clockwise, in degrees, around the middle of the texture.
    pub rotation: f32,
}

impl Default for UvTransform {
    fn default() -> Self {
        Self { tiling: [1.0, 1.0], offset: [0.0, 0.0], rotation: 0.0 }
    }
}

impl UvTransform {
    /// Tiling between 1/1000 and 1000 times, finite offset and rotation.
    pub fn is_sane(&self) -> bool {
        let ok = |v: f32, lo: f32, hi: f32| v.is_finite() && (lo..=hi).contains(&v);
        self.tiling.iter().all(|t| ok(t.abs(), 0.001, 1000.0)) && self.offset.iter().all(|o| ok(*o, -1000.0, 1000.0)) && ok(self.rotation, -3600.0, 3600.0)
    }

    pub fn is_identity(&self) -> bool {
        *self == Self::default()
    }

    /// The texture coordinate for a UV position: turn around the centre, scale, then shift.
    pub fn apply(&self, uv: [f32; 2]) -> [f32; 2] {
        let (s, c) = self.rotation.to_radians().sin_cos();
        let (x, y) = (uv[0] - 0.5, uv[1] - 0.5);
        let (rx, ry) = (x * c - y * s, x * s + y * c);
        [(rx + 0.5) * self.tiling[0] + self.offset[0], (ry + 0.5) * self.tiling[1] + self.offset[1]]
    }
}

/// How a fill layer's textures are projected onto the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Projection {
    /// Over the UV layout (the default).
    #[default]
    Uv,
    /// Straight along each of the three axes, blended where surfaces turn between them. Needs the
    /// Position and World space normal maps to be baked.
    Triplanar,
    /// Straight along one axis, stretching on surfaces that run parallel to it. Needs the Position map.
    PlanarX,
    PlanarY,
    PlanarZ,
    /// Straight along the normal of a placed frame (a decal): the picture covers only the part of the
    /// surface that faces the frame and lies inside it. Needs the Position and World space normal maps.
    Decal,
}

impl Projection {
    pub const ALL: [Projection; 6] = [Projection::Uv, Projection::Triplanar, Projection::PlanarX, Projection::PlanarY, Projection::PlanarZ, Projection::Decal];

    pub fn label(self) -> &'static str {
        match self {
            Projection::Uv => "UV",
            Projection::Triplanar => "Triplanar",
            Projection::PlanarX => "Planar X",
            Projection::PlanarY => "Planar Y",
            Projection::PlanarZ => "Planar Z",
            Projection::Decal => "Decal",
        }
    }

    /// The code the compositor's projection pass uses (0 is UV, which it does not handle).
    pub fn code(self) -> u32 {
        match self {
            Projection::Uv => 0,
            Projection::Triplanar => 1,
            Projection::PlanarX => 2,
            Projection::PlanarY => 3,
            Projection::PlanarZ => 4,
            Projection::Decal => 5,
        }
    }
}

/// Where a decal sits: a rectangle in space (the model's longest side is 1, measured from its minimum
/// corner, as the baked Position map is) seen from the side `cross(u, v)` points to.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Decal {
    pub center: [f32; 3],
    /// The rectangle's width and height as vectors: their lengths are its size, their directions its axes.
    pub u: [f32; 3],
    pub v: [f32; 3],
    /// How far in front of and behind the rectangle the surface still takes the picture.
    pub depth: f32,
}

impl Default for Decal {
    fn default() -> Self {
        Self { center: [0.5; 3], u: [0.25, 0.0, 0.0], v: [0.0, 0.25, 0.0], depth: 0.15 }
    }
}

impl Decal {
    pub fn is_sane(&self) -> bool {
        let ok = |v: &[f32; 3]| v.iter().all(|c| c.is_finite() && c.abs() < 1e4);
        let len = |v: &[f32; 3]| v.iter().map(|c| c * c).sum::<f32>().sqrt();
        ok(&self.center) && ok(&self.u) && ok(&self.v) && len(&self.u) > 1e-4 && len(&self.v) > 1e-4 && self.depth.is_finite() && self.depth > 0.0
    }
}

fn default_sharpness() -> f32 {
    4.0
}

/// A fill layer writes constants or textures. `None` leaves that channel untouched.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FillParams {
    /// Textures that replace the constants below, channel by channel.
    #[serde(default)]
    pub maps: FillMaps,
    /// Placement of those textures.
    #[serde(default)]
    pub uv: UvTransform,
    /// sRGB color.
    pub base: Option<[f32; 3]>,
    pub metallic: Option<f32>,
    pub roughness: Option<f32>,
    /// Height in 0..1 where 0.5 is flat; the normal map is derived from the composited height.
    #[serde(default)]
    pub height: Option<f32>,
    /// sRGB colour of light the surface gives off.
    #[serde(default)]
    pub emissive: Option<[f32; 3]>,
    /// How opaque the surface is, 0..1 (1 where nothing sets it).
    #[serde(default)]
    pub opacity: Option<f32>,
    /// How the textures meet the model.
    #[serde(default)]
    pub projection: Projection,
    /// Triplanar only: how quickly the three projections hand over to each other (higher is sharper).
    #[serde(default = "default_sharpness")]
    pub sharpness: f32,
    /// Where the picture sits, for the Decal projection.
    #[serde(default)]
    pub decal: Decal,
}

impl Default for FillParams {
    fn default() -> Self {
        Self {
            maps: FillMaps::default(),
            uv: UvTransform::default(),
            base: None,
            metallic: None,
            roughness: None,
            height: None,
            emissive: None,
            opacity: None,
            projection: Projection::Uv,
            sharpness: default_sharpness(),
            decal: Decal::default(),
        }
    }
}

/// A procedural source for a mask. The template's parameters live in `params` by name;
/// anything missing takes the template's default (see `op-proc`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GeneratorKind {
    /// Convex edges, from the baked curvature, broken up with noise.
    EdgeWear,
    /// Occluded crevices, from baked AO and concave curvature, broken up with noise.
    CreviceDirt,
    /// Up-facing surfaces, from the baked world normal.
    TopDust,
    /// A gradient along the object's up axis, from the baked position.
    HeightGradient,
    /// Plain fractal noise.
    Noise,
    /// One piece of the model, chosen by its colour in the baked ID map.
    ColorSelect,
    /// An arbitrary graph, usually loaded from a file.
    Custom { name: String, graph: Graph },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Generator {
    pub kind: GeneratorKind,
    pub params: BTreeMap<String, f32>,
    pub invert: bool,
    /// Multiplies the density of the pattern (weave count, noise scale). Not edited on the mask:
    /// it is filled in when the mask is generated, from the pattern scale of the layer and its groups.
    #[serde(default = "one")]
    pub density: f32,
}

fn one() -> f32 {
    1.0
}

impl Generator {
    pub fn new(kind: GeneratorKind) -> Self {
        Self { kind, params: BTreeMap::new(), invert: false, density: 1.0 }
    }

    pub fn with(mut self, key: &str, value: f32) -> Self {
        self.params.insert(key.to_string(), value);
        self
    }

    pub fn inverted(mut self) -> Self {
        self.invert = true;
        self
    }

    /// Reject anything that did not come from our own code before it is evaluated.
    pub fn validate(&self) -> Result<(), String> {
        if self.params.len() > 32 {
            return Err("too many generator parameters".into());
        }
        if !(self.density.is_finite() && (MIN_PATTERN_SCALE..=MAX_PATTERN_SCALE * MAX_PATTERN_SCALE).contains(&self.density)) {
            return Err("generator density is out of range".into());
        }
        for (k, v) in &self.params {
            if k.is_empty() || k.len() > 32 {
                return Err(format!("parameter name '{k}' has an unusable length"));
            }
            if !v.is_finite() {
                return Err(format!("parameter '{k}' is not a finite number"));
            }
        }
        if let GeneratorKind::Custom { name, graph } = &self.kind {
            if name.len() > 128 {
                return Err("generator name is too long".into());
            }
            graph.validate()?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mask {
    pub enabled: bool,
    /// Initial content: white reveals everything, black hides everything.
    pub init_white: bool,
    /// When set the mask content is computed from the generator and cannot be painted
    /// until it is frozen (the generator removed).
    #[serde(default)]
    pub generator: Option<Generator>,
    /// Levels applied to the mask's value where it is used (painting still edits the raw mask).
    #[serde(default)]
    pub adjust: MaskAdjust,
    /// When set the mask follows a channel of a recorded anchor (see [`Node::anchor`]) instead of
    /// being painted: paint made on it is overwritten while the source is set.
    #[serde(default)]
    pub anchor: Option<AnchorSource>,
}

/// A channel of the stack as it was at an anchor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnchorChannel {
    /// The colour's brightness.
    #[default]
    Base,
    Metallic,
    Roughness,
    Height,
    /// 1 wherever anything has been laid down, 0 on bare surface.
    Coverage,
}

impl AnchorChannel {
    pub const ALL: [AnchorChannel; 5] = [AnchorChannel::Base, AnchorChannel::Metallic, AnchorChannel::Roughness, AnchorChannel::Height, AnchorChannel::Coverage];

    pub fn label(self) -> &'static str {
        match self {
            AnchorChannel::Base => "Colour brightness",
            AnchorChannel::Metallic => "Metallic",
            AnchorChannel::Roughness => "Roughness",
            AnchorChannel::Height => "Height",
            AnchorChannel::Coverage => "Coverage",
        }
    }

    pub fn code(self) -> u32 {
        self as u32
    }
}

/// Which anchor, and which of its channels, drives a mask.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnchorSource {
    pub name: String,
    pub channel: AnchorChannel,
}

pub const MAX_ANCHOR_NAME: usize = 64;

impl Mask {
    pub fn new(init_white: bool) -> Self {
        Self { enabled: true, init_white, generator: None, adjust: MaskAdjust::default(), anchor: None }
    }

    pub fn generated(generator: Generator) -> Self {
        Self { enabled: true, init_white: true, generator: Some(generator), adjust: MaskAdjust::default(), anchor: None }
    }
}

/// Hue, saturation, brightness and contrast of a layer's base colour, applied in sRGB space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorAdjust {
    /// Degrees around the colour wheel, -180..180.
    pub hue: f32,
    /// Multiplier: 0 is grey, 1 unchanged, 2 doubles the colourfulness.
    pub saturation: f32,
    /// Added to every channel, -1..1.
    pub brightness: f32,
    /// Multiplier around mid grey: 1 unchanged.
    pub contrast: f32,
}

impl Default for ColorAdjust {
    fn default() -> Self {
        Self { hue: 0.0, saturation: 1.0, brightness: 0.0, contrast: 1.0 }
    }
}

pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

impl ColorAdjust {
    pub fn is_identity(&self) -> bool {
        *self == Self::default()
    }

    /// The same value with anything non-finite replaced and everything clamped to its range.
    pub fn sanitized(self) -> Self {
        let f = |v: f32, d: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { d };
        Self { hue: f(self.hue, 0.0, -360.0, 360.0), saturation: f(self.saturation, 1.0, 0.0, 4.0), brightness: f(self.brightness, 0.0, -1.0, 1.0), contrast: f(self.contrast, 1.0, 0.0, 4.0) }
    }

    /// Adjust a linear RGB colour. The CPU twin of the compositor's `adjust_color`.
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let a = self.sanitized();
        let s = rgb.map(|c| linear_to_srgb(c.clamp(0.0, 1.0)));
        let (max, min) = (s[0].max(s[1]).max(s[2]), s[0].min(s[1]).min(s[2]));
        let d = max - min;
        let mut h = if d <= 1e-6 {
            0.0
        } else if max == s[0] {
            ((s[1] - s[2]) / d).rem_euclid(6.0)
        } else if max == s[1] {
            (s[2] - s[0]) / d + 2.0
        } else {
            (s[0] - s[1]) / d + 4.0
        };
        let sat = if max <= 1e-6 { 0.0 } else { d / max };
        h = (h + a.hue / 60.0).rem_euclid(6.0);
        let sat = (sat * a.saturation).clamp(0.0, 1.0);
        let k = |n: f32| {
            let k = (n + h).rem_euclid(6.0);
            max - max * sat * k.min(4.0 - k).clamp(0.0, 1.0)
        };
        let hsv = [k(5.0), k(3.0), k(1.0)];
        hsv.map(|c| srgb_to_linear(((c - 0.5) * a.contrast + 0.5 + a.brightness).clamp(0.0, 1.0)))
    }
}

/// Levels and invert for a mask: the input range `black..white` is stretched to 0..1, `gamma` > 1
/// brightens the midtones, and `invert` flips the result.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaskAdjust {
    pub black: f32,
    pub white: f32,
    pub gamma: f32,
    pub invert: bool,
}

impl Default for MaskAdjust {
    fn default() -> Self {
        Self { black: 0.0, white: 1.0, gamma: 1.0, invert: false }
    }
}

impl MaskAdjust {
    pub fn is_identity(&self) -> bool {
        *self == Self::default()
    }

    /// The adjusted value of a mask sample in 0..1. Nonsense settings (NaN, an empty range) fall
    /// back to something harmless instead of poisoning the render.
    pub fn apply(&self, v: f32) -> f32 {
        let black = if self.black.is_finite() { self.black.clamp(0.0, 1.0) } else { 0.0 };
        let white = if self.white.is_finite() { self.white.clamp(0.0, 1.0) } else { 1.0 };
        let gamma = if self.gamma.is_finite() { self.gamma.clamp(0.1, 10.0) } else { 1.0 };
        let span = (white - black).max(1e-4);
        let stretched = ((v - black) / span).clamp(0.0, 1.0);
        let out = stretched.powf(1.0 / gamma);
        if self.invert { 1.0 - out } else { out }
    }
}

/// How one channel of a layer is mixed into the stack, on top of the layer's own blend mode and
/// opacity: it can be switched off, blended differently or made more transparent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelMix {
    pub enabled: bool,
    /// `None` follows the layer's blend mode.
    pub blend: Option<BlendMode>,
    /// Multiplies the layer's opacity, 0..1.
    pub opacity: f32,
}

impl Default for ChannelMix {
    fn default() -> Self {
        Self { enabled: true, blend: None, opacity: 1.0 }
    }
}

impl ChannelMix {
    /// The blend mode this channel uses given the layer's.
    pub fn mode(&self, layer: BlendMode) -> BlendMode {
        self.blend.unwrap_or(layer)
    }

    /// The opacity multiplier: 0 when the channel is off.
    pub fn factor(&self) -> f32 {
        if !self.enabled {
            0.0
        } else if self.opacity.is_finite() {
            self.opacity.clamp(0.0, 1.0)
        } else {
            1.0
        }
    }
}

/// Per-channel mixing for a layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChannelMixes {
    pub base: ChannelMix,
    pub metallic: ChannelMix,
    pub roughness: ChannelMix,
    pub height: ChannelMix,
    pub emissive: ChannelMix,
    pub opacity: ChannelMix,
    /// The normal map a fill layer brings along; its blend mode does not matter (normals replace).
    pub normal: ChannelMix,
}

impl ChannelMixes {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// The blended channels in the order the compositor uses: base, metallic, roughness, height,
    /// emissive, opacity.
    pub fn blended(&self) -> [&ChannelMix; 6] {
        [&self.base, &self.metallic, &self.roughness, &self.height, &self.emissive, &self.opacity]
    }
}

/// A filter applied to what a paint layer or group puts down, before it is blended. Filters run in
/// the order they are listed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Filter {
    /// Soften everything the layer puts down; `radius` is in texels.
    Blur { radius: f32 },
    /// Unsharp mask: adds `amount` times the difference from a blur of `radius` texels.
    Sharpen { amount: f32, radius: f32 },
    /// Flip every colour and value the layer puts down (1 - x).
    Invert,
    /// Stretch the input range `black..white` to 0..1 with `gamma`, on colours and values alike.
    Levels { black: f32, white: f32, gamma: f32 },
    /// Blur along one direction; `angle` is in degrees (0 is left-right).
    DirectionalBlur { radius: f32, angle: f32 },
    /// Push the paint around with smooth noise: `amount` texels at most, `scale` noise cells across
    /// the texture.
    Warp { amount: f32, scale: f32 },
    /// Turn values into black and white around `position`, with `softness` of ramp (0 is a hard edge).
    Threshold { position: f32, softness: f32 },
    /// Blocky mosaic: every `size` x `size` texels take one value.
    Pixelate { size: f32 },
    /// Shift colours: `hue` in degrees, `saturation` and `brightness` as multipliers (1 is unchanged).
    /// Only colours (base, emissive) change; values such as roughness are left alone.
    HueSaturation { hue: f32, saturation: f32, brightness: f32 },
    /// Cut colours and values to `steps` levels each.
    Posterize { steps: f32 },
    /// Add `brightness` (-1..1) and scale the distance from mid-grey by `contrast`, on colours and values.
    BrightnessContrast { brightness: f32, contrast: f32 },
    /// Fade colours toward grey: 1 is fully grey. Values such as roughness are left alone.
    Grayscale { amount: f32 },
    /// Replace colours and values with how fast they change (a Sobel gradient) times `strength`.
    EdgeDetect { strength: f32 },
    /// Recolour by lightness: black becomes `low`, mid grey `mid`, white `high` (sRGB). Colours only.
    GradientMap { low: [f32; 3], mid: [f32; 3], high: [f32; 3] },
    /// Add to (or take from) each of red, green and blue, -1..1. Colours only.
    ColorBalance { red: f32, green: f32, blue: f32 },
    /// Keep colours and values inside `min..max`.
    Clamp { min: f32, max: f32 },
    /// Swap colours near `from` for `to` (both sRGB); `tolerance` is how near. Colours only.
    ReplaceColor { from: [f32; 3], to: [f32; 3], tolerance: f32 },
    /// Keep only detail finer than `radius` texels, around mid grey.
    HighPass { radius: f32 },
    /// Spread the paint outwards as a soft halo.
    Glow { radius: f32, intensity: f32 },
    /// Round off the edges of painted height.
    Bevel { radius: f32 },
    /// Smear along the slopes of a noise field, `radius` texels at most: ragged, eroded edges.
    SlopeBlur { radius: f32, scale: f32 },
    /// Push the paint one way, by noise: `amount` texels at most, `angle` in degrees.
    DirectionalWarp { amount: f32, angle: f32, scale: f32 },
}

impl Filter {
    pub fn name(&self) -> &'static str {
        match self {
            Filter::Blur { .. } => "Blur",
            Filter::Sharpen { .. } => "Sharpen",
            Filter::Invert => "Invert",
            Filter::Levels { .. } => "Levels",
            Filter::DirectionalBlur { .. } => "Directional blur",
            Filter::Warp { .. } => "Warp",
            Filter::Threshold { .. } => "Threshold",
            Filter::Pixelate { .. } => "Pixelate",
            Filter::HueSaturation { .. } => "Hue / saturation",
            Filter::Posterize { .. } => "Posterize",
            Filter::BrightnessContrast { .. } => "Brightness / contrast",
            Filter::Grayscale { .. } => "Grayscale",
            Filter::EdgeDetect { .. } => "Edge detect",
            Filter::GradientMap { .. } => "Gradient map",
            Filter::ColorBalance { .. } => "Color balance",
            Filter::Clamp { .. } => "Clamp",
            Filter::ReplaceColor { .. } => "Replace color",
            Filter::HighPass { .. } => "High pass",
            Filter::Glow { .. } => "Glow",
            Filter::Bevel { .. } => "Bevel",
            Filter::SlopeBlur { .. } => "Slope blur",
            Filter::DirectionalWarp { .. } => "Directional warp",
        }
    }

    /// A new filter of each kind with its default settings.
    pub fn defaults() -> [Filter; 22] {
        [
            Filter::Blur { radius: 4.0 },
            Filter::Sharpen { amount: 1.0, radius: 3.0 },
            Filter::Invert,
            Filter::Levels { black: 0.0, white: 1.0, gamma: 1.0 },
            Filter::DirectionalBlur { radius: 12.0, angle: 0.0 },
            Filter::Warp { amount: 8.0, scale: 6.0 },
            Filter::Threshold { position: 0.5, softness: 0.05 },
            Filter::Pixelate { size: 8.0 },
            Filter::HueSaturation { hue: 0.0, saturation: 1.0, brightness: 1.0 },
            Filter::Posterize { steps: 4.0 },
            Filter::BrightnessContrast { brightness: 0.0, contrast: 1.0 },
            Filter::Grayscale { amount: 1.0 },
            Filter::EdgeDetect { strength: 1.0 },
            Filter::GradientMap { low: [0.08, 0.05, 0.04], mid: [0.55, 0.27, 0.1], high: [0.95, 0.85, 0.65] },
            Filter::ColorBalance { red: 0.0, green: 0.0, blue: 0.0 },
            Filter::Clamp { min: 0.0, max: 1.0 },
            Filter::ReplaceColor { from: [1.0, 0.0, 0.0], to: [0.0, 0.0, 1.0], tolerance: 0.3 },
            Filter::HighPass { radius: 6.0 },
            Filter::Glow { radius: 12.0, intensity: 1.5 },
            Filter::Bevel { radius: 8.0 },
            Filter::SlopeBlur { radius: 16.0, scale: 12.0 },
            Filter::DirectionalWarp { amount: 16.0, angle: 90.0, scale: 8.0 },
        ]
    }

    /// The same filter with anything non-finite replaced and every setting clamped to its range.
    pub fn sanitized(self) -> Self {
        let f = |v: f32, d: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { d };
        let c = |v: [f32; 3]| v.map(|x| f(x, 0.0, 0.0, 1.0));
        match self {
            Filter::Blur { radius } => Filter::Blur { radius: f(radius, 0.0, 0.0, 64.0) },
            Filter::Sharpen { amount, radius } => Filter::Sharpen { amount: f(amount, 0.0, 0.0, 8.0), radius: f(radius, 2.0, 0.5, 64.0) },
            Filter::Invert => Filter::Invert,
            Filter::Levels { black, white, gamma } => Filter::Levels { black: f(black, 0.0, 0.0, 1.0), white: f(white, 1.0, 0.0, 1.0), gamma: f(gamma, 1.0, 0.1, 10.0) },
            Filter::DirectionalBlur { radius, angle } => Filter::DirectionalBlur { radius: f(radius, 0.0, 0.0, 64.0), angle: f(angle, 0.0, -3600.0, 3600.0) },
            Filter::Warp { amount, scale } => Filter::Warp { amount: f(amount, 0.0, 0.0, 128.0), scale: f(scale, 4.0, 0.5, 64.0) },
            Filter::Threshold { position, softness } => Filter::Threshold { position: f(position, 0.5, 0.0, 1.0), softness: f(softness, 0.0, 0.0, 1.0) },
            Filter::Pixelate { size } => Filter::Pixelate { size: f(size, 1.0, 1.0, 256.0) },
            Filter::HueSaturation { hue, saturation, brightness } => Filter::HueSaturation { hue: f(hue, 0.0, -360.0, 360.0), saturation: f(saturation, 1.0, 0.0, 4.0), brightness: f(brightness, 1.0, 0.0, 4.0) },
            Filter::Posterize { steps } => Filter::Posterize { steps: f(steps, 4.0, 2.0, 64.0) },
            Filter::BrightnessContrast { brightness, contrast } => Filter::BrightnessContrast { brightness: f(brightness, 0.0, -1.0, 1.0), contrast: f(contrast, 1.0, 0.0, 4.0) },
            Filter::Grayscale { amount } => Filter::Grayscale { amount: f(amount, 1.0, 0.0, 1.0) },
            Filter::EdgeDetect { strength } => Filter::EdgeDetect { strength: f(strength, 1.0, 0.0, 16.0) },
            Filter::GradientMap { low, mid, high } => Filter::GradientMap { low: c(low), mid: c(mid), high: c(high) },
            Filter::ColorBalance { red, green, blue } => Filter::ColorBalance { red: f(red, 0.0, -1.0, 1.0), green: f(green, 0.0, -1.0, 1.0), blue: f(blue, 0.0, -1.0, 1.0) },
            Filter::Clamp { min, max } => Filter::Clamp { min: f(min, 0.0, 0.0, 1.0), max: f(max, 1.0, 0.0, 1.0) },
            Filter::ReplaceColor { from, to, tolerance } => Filter::ReplaceColor { from: c(from), to: c(to), tolerance: f(tolerance, 0.3, 0.0, 2.0) },
            Filter::HighPass { radius } => Filter::HighPass { radius: f(radius, 6.0, 0.5, 64.0) },
            Filter::Glow { radius, intensity } => Filter::Glow { radius: f(radius, 0.0, 0.0, 64.0), intensity: f(intensity, 1.0, 0.0, 8.0) },
            Filter::Bevel { radius } => Filter::Bevel { radius: f(radius, 0.0, 0.0, 64.0) },
            Filter::SlopeBlur { radius, scale } => Filter::SlopeBlur { radius: f(radius, 0.0, 0.0, 128.0), scale: f(scale, 8.0, 0.5, 64.0) },
            Filter::DirectionalWarp { amount, angle, scale } => Filter::DirectionalWarp { amount: f(amount, 0.0, 0.0, 128.0), angle: f(angle, 0.0, -3600.0, 3600.0), scale: f(scale, 8.0, 0.5, 64.0) },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum NodeKind {
    /// Owns paintable base/metal/rough textures.
    Paint,
    Fill(FillParams),
    /// Children are composited in isolation, then blended as one layer.
    Group { children: Vec<Node> },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub id: NodeId,
    pub name: String,
    pub visible: bool,
    pub opacity: f32,
    pub blend: BlendMode,
    pub mask: Option<Mask>,
    pub kind: NodeKind,
    /// Colour correction of what this layer (or group) puts down.
    #[serde(default)]
    pub adjust: ColorAdjust,
    /// Filters on paint layers and groups (fill layers are constants, so there is nothing to filter).
    #[serde(default)]
    pub filters: Vec<Filter>,
    /// Per-channel blend mode, opacity and on/off.
    #[serde(default)]
    pub channels: ChannelMixes,
    /// Multiplies the density of generated patterns (weave, noise) in this layer's mask and in
    /// everything inside it, if it is a group.
    #[serde(default = "one")]
    pub pattern_scale: f32,
    /// Records the stack as it stands just above this layer (this layer included) under this name, so
    /// masks higher up can react to it (see [`Mask::anchor`]). Names are looked up by the layers above.
    #[serde(default)]
    pub anchor: Option<String>,
    /// Color label shown in the layer list: 0 is none, 1..=COLOR_TAGS picks a color.
    #[serde(default)]
    pub tag: u8,
}

pub const COLOR_TAGS: u8 = 6;
pub const MIN_PATTERN_SCALE: f32 = 0.01;
pub const MAX_PATTERN_SCALE: f32 = 100.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Document {
    pub nodes: Vec<Node>,
    next_id: NodeId,
    /// How strongly painted height bends the normal map (1.0 is the default look).
    #[serde(default = "default_height_strength")]
    pub height_strength: f32,
}

fn default_height_strength() -> f32 {
    1.0
}

impl Default for Document {
    fn default() -> Self {
        Self { nodes: Vec::new(), next_id: 1, height_strength: 1.0 }
    }
}

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn find_in(nodes: &[Node], id: NodeId) -> Option<&Node> {
    for n in nodes {
        if n.id == id {
            return Some(n);
        }
        if let NodeKind::Group { children } = &n.kind {
            if let Some(f) = find_in(children, id) {
                return Some(f);
            }
        }
    }
    None
}

fn find_in_mut(nodes: &mut [Node], id: NodeId) -> Option<&mut Node> {
    for n in nodes {
        if n.id == id {
            return Some(n);
        }
        if let NodeKind::Group { children } = &mut n.kind {
            if let Some(f) = find_in_mut(children, id) {
                return Some(f);
            }
        }
    }
    None
}

/// The sibling list that contains `id`, plus its index in it.
fn list_of_mut(nodes: &mut Vec<Node>, id: NodeId) -> Option<(&mut Vec<Node>, usize)> {
    if let Some(i) = nodes.iter().position(|n| n.id == id) {
        return Some((nodes, i));
    }
    for n in nodes.iter_mut() {
        if let NodeKind::Group { children } = &mut n.kind {
            if let Some(r) = list_of_mut(children, id) {
                return Some(r);
            }
        }
    }
    None
}

fn find_in_node(node: &Node, id: NodeId) -> bool {
    match &node.kind {
        NodeKind::Group { children } => children.iter().any(|c| c.id == id || find_in_node(c, id)),
        _ => false,
    }
}

pub fn collect_preorder(node: &Node, out: &mut Vec<NodeId>) {
    out.push(node.id);
    if let NodeKind::Group { children } = &node.kind {
        for c in children {
            collect_preorder(c, out);
        }
    }
}

fn collect_ids(nodes: &[Node], out: &mut Vec<NodeId>) {
    for n in nodes {
        out.push(n.id);
        if let NodeKind::Group { children } = &n.kind {
            collect_ids(children, out);
        }
    }
}

impl Document {
    /// A fresh document: one orange fill layer, like a default material.
    pub fn with_default_material() -> Self {
        let mut d = Self::default();
        d.add(
            None,
            None,
            "Base material",
            NodeKind::Fill(FillParams { base: Some([0.80, 0.55, 0.30]), metallic: Some(0.0), roughness: Some(0.45), ..Default::default() }),
        );
        d
    }

    pub fn find(&self, id: NodeId) -> Option<&Node> {
        find_in(&self.nodes, id)
    }

    pub fn find_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        find_in_mut(&mut self.nodes, id)
    }

    /// Ids of every texture any fill layer uses, without repeats, in layer order.
    pub fn texture_ids(&self) -> Vec<String> {
        fn walk(nodes: &[Node], out: &mut Vec<String>) {
            for n in nodes {
                match &n.kind {
                    NodeKind::Fill(f) => {
                        for (_, t) in f.maps.iter() {
                            if !out.contains(&t.id) {
                                out.push(t.id.clone());
                            }
                        }
                    }
                    NodeKind::Group { children } => walk(children, out),
                    NodeKind::Paint => {}
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.nodes, &mut out);
        out
    }

    pub fn ids(&self) -> Vec<NodeId> {
        let mut v = Vec::new();
        collect_ids(&self.nodes, &mut v);
        v
    }

    /// Parent group (None = top level) and index within its sibling list.
    pub fn locate(&self, id: NodeId) -> Option<(Option<NodeId>, usize)> {
        fn go(nodes: &[Node], parent: Option<NodeId>, id: NodeId) -> Option<(Option<NodeId>, usize)> {
            for (i, n) in nodes.iter().enumerate() {
                if n.id == id {
                    return Some((parent, i));
                }
                if let NodeKind::Group { children } = &n.kind {
                    if let Some(r) = go(children, Some(n.id), id) {
                        return Some(r);
                    }
                }
            }
            None
        }
        go(&self.nodes, None, id)
    }

    /// The names of every anchor in the stack, in stack order, each once.
    pub fn anchor_names(&self) -> Vec<String> {
        fn walk(nodes: &[Node], out: &mut Vec<String>) {
            for n in nodes {
                if let Some(a) = n.anchor.as_ref().filter(|a| !out.contains(a)) {
                    out.push(a.clone());
                }
                if let NodeKind::Group { children } = &n.kind {
                    walk(children, out);
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.nodes, &mut out);
        out
    }

    /// Add a node into `parent` (None = top level) at `index` (None = on top).
    pub fn add(&mut self, parent: Option<NodeId>, index: Option<usize>, name: &str, kind: NodeKind) -> NodeId {
        let id = self.next_id;
        self.next_id += 1;
        let node = Node {
            id,
            name: name.to_string(),
            visible: true,
            opacity: 1.0,
            blend: BlendMode::Normal,
            mask: None,
            kind,
            adjust: ColorAdjust::default(),
            filters: Vec::new(),
            channels: ChannelMixes::default(),
            pattern_scale: 1.0,
            anchor: None,
            tag: 0,
        };
        let list = match parent.and_then(|p| self.find_mut(p)) {
            Some(Node { kind: NodeKind::Group { children }, .. }) => children,
            _ => &mut self.nodes,
        };
        let at = index.unwrap_or(list.len()).min(list.len());
        list.insert(at, node);
        id
    }

    /// A copy of the node and everything under it.
    /// This document with only `id` showing: itself, what is in it and the groups around it.
    /// A view for the screen; never saved or exported.
    pub fn solo(&self, id: NodeId) -> Document {
        fn hide(nodes: &mut [Node], id: NodeId) {
            for n in nodes {
                if n.id == id {
                    n.visible = true;
                } else if find_in_node(n, id) {
                    n.visible = true;
                    if let NodeKind::Group { children } = &mut n.kind {
                        hide(children, id);
                    }
                } else {
                    n.visible = false;
                }
            }
        }
        let mut d = self.clone();
        if d.find(id).is_some() {
            hide(&mut d.nodes, id);
        }
        d
    }

    /// Of `ids`, the ones that exist and are not inside another of them, bottom to top.
    pub fn top_level(&self, ids: &[NodeId]) -> Vec<NodeId> {
        let mut order = Vec::new();
        for n in &self.nodes {
            collect_preorder(n, &mut order);
        }
        order.retain(|id| ids.contains(id) && !ids.iter().any(|a| a != id && self.is_within(*a, *id)));
        order
    }

    /// Move several layers into one new group, where the topmost of them was.
    pub fn group_nodes(&mut self, ids: &[NodeId]) -> Option<NodeId> {
        let ids = self.top_level(ids);
        let group = self.wrap_in_group(*ids.last()?)?;
        for (at, id) in ids[..ids.len() - 1].iter().enumerate() {
            self.move_to(*id, Some(group), at);
        }
        Some(group)
    }

    pub fn extract(&self, id: NodeId) -> Option<Node> {
        self.find(id).cloned()
    }

    fn reassign_ids(&mut self, node: &mut Node) {
        node.id = self.next_id;
        self.next_id += 1;
        if let NodeKind::Group { children } = &mut node.kind {
            for c in children {
                self.reassign_ids(c);
            }
        }
    }

    /// Insert copies of `nodes` (bottom to top) with fresh ids, as `add` would. Returns the ids
    /// of the inserted top-level nodes.
    pub fn insert_nodes(&mut self, parent: Option<NodeId>, index: Option<usize>, mut nodes: Vec<Node>) -> Vec<NodeId> {
        for n in &mut nodes {
            self.reassign_ids(n);
        }
        let ids: Vec<NodeId> = nodes.iter().map(|n| n.id).collect();
        let list = match parent.and_then(|p| self.find_mut(p)) {
            Some(Node { kind: NodeKind::Group { children }, .. }) => children,
            _ => &mut self.nodes,
        };
        let at = index.unwrap_or(list.len()).min(list.len());
        list.splice(at..at, nodes);
        ids
    }

    pub fn remove(&mut self, id: NodeId) -> Option<Node> {
        let (list, i) = list_of_mut(&mut self.nodes, id)?;
        Some(list.remove(i))
    }

    /// True if `id` is `ancestor` itself or lies anywhere beneath it.
    pub fn is_within(&self, ancestor: NodeId, id: NodeId) -> bool {
        match self.find(ancestor) {
            Some(n) => ancestor == id || find_in_node(n, id),
            None => false,
        }
    }

    /// Move a node (with everything under it) to a drop slot: into `parent`'s children (`None` = top
    /// level), *before the element currently at `index`* (`index == len` appends, i.e. the top of
    /// the stack). Returns false, changing nothing, if the move is impossible: unknown ids, a
    /// parent that is not a group, or a parent inside the moved node.
    pub fn move_to(&mut self, id: NodeId, parent: Option<NodeId>, index: usize) -> bool {
        if self.find(id).is_none() {
            return false;
        }
        if let Some(p) = parent {
            match self.find(p) {
                Some(Node { kind: NodeKind::Group { .. }, .. }) => {}
                _ => return false,
            }
            if self.is_within(id, p) {
                return false; // would put a group inside itself
            }
        }
        let Some((old_parent, old_index)) = self.locate(id) else { return false };
        let mut at = index;
        if old_parent == parent && old_index < index {
            at -= 1; // removing the node first shifts everything after it down by one
        }
        let node = self.remove(id).expect("located above");
        let list = match parent.and_then(|p| self.find_mut(p)) {
            Some(Node { kind: NodeKind::Group { children }, .. }) => children,
            _ => &mut self.nodes,
        };
        list.insert(at.min(list.len()), node);
        true
    }

    /// Copy a node and everything under it, placed just above the original. Returns the copy's id
    /// and the (original, copy) id pairs of every node in the subtree, in pre-order, so callers can
    /// copy per-node data (such as paint) too.
    pub fn duplicate(&mut self, id: NodeId) -> Option<(NodeId, Vec<(NodeId, NodeId)>)> {
        let (parent, index) = self.locate(id)?;
        let mut copy = self.find(id)?.clone();
        let mut old_ids = Vec::new();
        collect_preorder(&copy, &mut old_ids);
        self.reassign_ids(&mut copy);
        let mut new_ids = Vec::new();
        collect_preorder(&copy, &mut new_ids);
        copy.name = format!("{} copy", copy.name);
        let top = copy.id;
        self.insert_nodes_raw(parent, index + 1, copy);
        Some((top, old_ids.into_iter().zip(new_ids).collect()))
    }

    /// Replace a node by a new group containing it, in the same position.
    pub fn wrap_in_group(&mut self, id: NodeId) -> Option<NodeId> {
        let (parent, index) = self.locate(id)?;
        let node = self.remove(id)?;
        let group = self.add(parent, Some(index), "Group", NodeKind::Group { children: vec![node] });
        Some(group)
    }

    fn insert_nodes_raw(&mut self, parent: Option<NodeId>, index: usize, node: Node) {
        let list = match parent.and_then(|p| self.find_mut(p)) {
            Some(Node { kind: NodeKind::Group { children }, .. }) => children,
            _ => &mut self.nodes,
        };
        list.insert(index.min(list.len()), node);
    }

    /// Move one step toward the top of its sibling list.
    pub fn move_up(&mut self, id: NodeId) -> bool {
        match list_of_mut(&mut self.nodes, id) {
            Some((list, i)) if i + 1 < list.len() => {
                list.swap(i, i + 1);
                true
            }
            _ => false,
        }
    }

    pub fn move_down(&mut self, id: NodeId) -> bool {
        match list_of_mut(&mut self.nodes, id) {
            Some((list, i)) if i > 0 => {
                list.swap(i, i - 1);
                true
            }
            _ => false,
        }
    }

    /// Move into the group directly above it in the sibling list (as that group's bottom child).
    pub fn indent(&mut self, id: NodeId) -> bool {
        let Some((list, i)) = list_of_mut(&mut self.nodes, id) else { return false };
        if i + 1 >= list.len() || !matches!(list[i + 1].kind, NodeKind::Group { .. }) {
            return false;
        }
        let node = list.remove(i);
        if let NodeKind::Group { children } = &mut list[i].kind {
            children.insert(0, node);
        }
        true
    }

    /// Move out of its parent group, to just below that group.
    pub fn outdent(&mut self, id: NodeId) -> bool {
        let Some((Some(parent), _)) = self.locate(id) else { return false };
        let Some(node) = self.remove(id) else { return false };
        let (list, pi) = list_of_mut(&mut self.nodes, parent).expect("parent exists");
        list.insert(pi, node);
        true
    }
}

#[cfg(test)]
mod tests;
