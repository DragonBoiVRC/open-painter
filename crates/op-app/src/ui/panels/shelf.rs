//! "Shelf": a searchable browser of reusable assets — smart materials, smart masks, brush presets and
//! imported textures. Double-click a tile to use it; drag smart materials, masks and textures onto the
//! layer stack (textures also onto a channel slot in the layer's properties).

use crate::ui::theme;
use crate::{App, GenAction, builtin_kinds};
use egui_phosphor::regular as ph;
use op_core::smart::SmartMaterial;
use op_core::{Generator, NodeKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Category {
    Materials,
    Masks,
    Brushes,
    Textures,
}

impl Category {
    const ALL: [Category; 4] = [Category::Materials, Category::Masks, Category::Brushes, Category::Textures];

    fn label(self) -> &'static str {
        match self {
            Category::Materials => "Smart materials",
            Category::Masks => "Smart masks",
            Category::Brushes => "Brushes",
            Category::Textures => "Textures",
        }
    }

    fn icon(self) -> &'static str {
        match self {
            Category::Materials => ph::CUBE,
            Category::Masks => ph::CIRCLE_HALF,
            Category::Brushes => ph::PAINT_BRUSH,
            Category::Textures => ph::IMAGE,
        }
    }
}

fn one() -> f32 {
    1.0
}

fn yes() -> bool {
    true
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BrushPreset {
    pub radius_pts: f32,
    pub hardness: f32,
    /// The flow of each dab.
    pub opacity: f32,
    pub spacing: f32,
    pub shape: u32,
    pub angle: f32,
    pub follow_path: bool,
    pub angle_jitter: f32,
    pub size_jitter: f32,
    pub position_jitter: f32,
    pub opacity_jitter: f32,
    /// Cap on the opacity of a whole stroke (added later: older files have none).
    #[serde(default = "one")]
    pub stroke_opacity: f32,
    #[serde(default)]
    pub lazy_radius: f32,
    #[serde(default = "yes")]
    pub pressure_size: bool,
    #[serde(default)]
    pub pressure_opacity: bool,
}

impl BrushPreset {
    /// A plain round brush; presets override what makes them different.
    pub(crate) const BASE: BrushPreset = BrushPreset {
        radius_pts: 24.0,
        hardness: 0.6,
        opacity: 1.0,
        spacing: 0.15,
        shape: 0,
        angle: 0.0,
        follow_path: false,
        angle_jitter: 0.0,
        size_jitter: 0.0,
        position_jitter: 0.0,
        opacity_jitter: 0.0,
        stroke_opacity: 1.0,
        lazy_radius: 0.0,
        pressure_size: true,
        pressure_opacity: false,
    };

    /// The preset that reproduces `b`.
    pub(crate) fn of(b: &crate::Brush) -> Self {
        Self {
            radius_pts: b.radius_pts,
            hardness: b.hardness,
            opacity: b.opacity,
            spacing: b.spacing,
            shape: b.shape,
            angle: b.angle,
            follow_path: b.follow_path,
            angle_jitter: b.angle_jitter,
            size_jitter: b.size_jitter,
            position_jitter: b.position_jitter,
            opacity_jitter: b.opacity_jitter,
            stroke_opacity: b.stroke_opacity,
            lazy_radius: b.lazy_radius,
            pressure_size: b.pressure_size,
            pressure_opacity: b.pressure_opacity,
        }
    }

    /// Whether the numbers a file gave are usable (finite and in range).
    pub fn is_sane(&self) -> bool {
        let ok = |v: f32, lo: f32, hi: f32| v.is_finite() && (lo..=hi).contains(&v);
        ok(self.radius_pts, 1.0, 1000.0)
            && ok(self.hardness, 0.0, 1.0)
            && ok(self.opacity, 0.0, 1.0)
            && ok(self.spacing, 0.005, 5.0)
            && self.shape <= 11
            && ok(self.angle, -3600.0, 3600.0)
            && ok(self.angle_jitter, 0.0, 1.0)
            && ok(self.size_jitter, 0.0, 1.0)
            && ok(self.position_jitter, 0.0, 10.0)
            && ok(self.opacity_jitter, 0.0, 1.0)
            && ok(self.stroke_opacity, 0.0, 1.0)
            && ok(self.lazy_radius, 0.0, 1000.0)
    }
}

/// What a tile stands for.
#[derive(Clone, Debug)]
pub enum Asset {
    /// Index into the app's smart material list.
    Material(usize),
    Mask(Generator),
    /// A saved mask of the user's: generator, levels and all.
    UserMask(Box<op_core::Mask>),
    Brush(BrushPreset),
    /// An imported texture, by library id.
    Texture(String),
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub category: Category,
    pub name: String,
    pub asset: Asset,
    /// sRGB color for the tile, when the asset has an obvious one.
    pub swatch: Option<[u8; 3]>,
}

pub struct ShelfState {
    pub category: Category,
    pub query: String,
    pub tile: f32,
    pub selected: Option<(Category, String)>,
    pub save_name: String,
}

impl Default for ShelfState {
    fn default() -> Self {
        Self {
            category: Category::Materials,
            query: String::new(),
            tile: 76.0,
            selected: None,
            save_name: String::new(),
        }
    }
}

const BRUSHES: [(&str, BrushPreset); 22] = [
    (
        "Soft round",
        BrushPreset {
            radius_pts: 40.0,
            hardness: 0.1,
            opacity: 1.0,
            spacing: 0.15,
            ..BrushPreset::BASE
        },
    ),
    (
        "Hard round",
        BrushPreset {
            radius_pts: 24.0,
            hardness: 1.0,
            opacity: 1.0,
            spacing: 0.1,
            ..BrushPreset::BASE
        },
    ),
    (
        "Airbrush",
        BrushPreset {
            radius_pts: 70.0,
            hardness: 0.0,
            opacity: 0.25,
            spacing: 0.08,
            ..BrushPreset::BASE
        },
    ),
    (
        "Detail",
        BrushPreset {
            radius_pts: 6.0,
            hardness: 0.9,
            opacity: 1.0,
            spacing: 0.1,
            ..BrushPreset::BASE
        },
    ),
    (
        "Wash",
        BrushPreset {
            radius_pts: 120.0,
            hardness: 0.3,
            opacity: 0.4,
            spacing: 0.2,
            ..BrushPreset::BASE
        },
    ),
    (
        "Chalk",
        BrushPreset { radius_pts: 36.0, hardness: 0.7, opacity: 0.9, spacing: 0.12, shape: 3, angle_jitter: 1.0, ..BrushPreset::BASE },
    ),
    (
        "Charcoal",
        BrushPreset { radius_pts: 30.0, hardness: 0.8, opacity: 0.8, spacing: 0.1, shape: 4, follow_path: true, angle_jitter: 0.05, ..BrushPreset::BASE },
    ),
    (
        "Square",
        BrushPreset { radius_pts: 24.0, hardness: 1.0, shape: 1, follow_path: true, spacing: 0.1, ..BrushPreset::BASE },
    ),
    (
        "Scatter",
        BrushPreset { radius_pts: 14.0, hardness: 0.9, opacity: 0.9, spacing: 0.9, size_jitter: 0.6, position_jitter: 4.0, angle_jitter: 1.0, ..BrushPreset::BASE },
    ),
    (
        "Dry brush",
        BrushPreset { radius_pts: 44.0, hardness: 0.5, opacity: 0.7, spacing: 0.08, shape: 4, follow_path: true, opacity_jitter: 0.5, ..BrushPreset::BASE },
    ),
    (
        "Diamond",
        BrushPreset { radius_pts: 20.0, hardness: 1.0, shape: 2, spacing: 0.1, ..BrushPreset::BASE },
    ),
    (
        "Fine liner",
        BrushPreset { radius_pts: 3.0, hardness: 1.0, spacing: 0.05, lazy_radius: 24.0, ..BrushPreset::BASE },
    ),
    (
        "Pencil",
        BrushPreset { radius_pts: 5.0, hardness: 0.85, opacity: 0.6, spacing: 0.06, shape: 3, pressure_opacity: true, ..BrushPreset::BASE },
    ),
    (
        "Marker",
        BrushPreset { radius_pts: 18.0, hardness: 0.95, stroke_opacity: 0.7, spacing: 0.05, ..BrushPreset::BASE },
    ),
    (
        "Splatter",
        BrushPreset { radius_pts: 40.0, hardness: 1.0, spacing: 1.5, size_jitter: 0.9, position_jitter: 8.0, angle_jitter: 1.0, ..BrushPreset::BASE },
    ),
    (
        "Stipple",
        BrushPreset { radius_pts: 6.0, hardness: 1.0, opacity: 0.9, spacing: 1.2, size_jitter: 0.3, position_jitter: 6.0, ..BrushPreset::BASE },
    ),
    (
        "Dust",
        BrushPreset { radius_pts: 90.0, hardness: 0.0, opacity: 0.12, spacing: 0.4, size_jitter: 0.4, position_jitter: 3.0, opacity_jitter: 0.6, ..BrushPreset::BASE },
    ),
    (
        "Rake",
        BrushPreset { radius_pts: 60.0, hardness: 0.7, opacity: 0.8, spacing: 0.05, shape: 4, follow_path: true, ..BrushPreset::BASE },
    ),
    (
        "Scratch",
        BrushPreset { radius_pts: 4.0, hardness: 1.0, opacity: 0.9, spacing: 0.04, shape: 4, follow_path: true, opacity_jitter: 0.4, ..BrushPreset::BASE },
    ),
    (
        "Smooth wash",
        BrushPreset { radius_pts: 160.0, hardness: 0.1, opacity: 0.3, stroke_opacity: 0.6, spacing: 0.15, lazy_radius: 30.0, ..BrushPreset::BASE },
    ),
    (
        "Sponge",
        BrushPreset { radius_pts: 38.0, hardness: 0.6, opacity: 0.6, spacing: 0.7, shape: 3, size_jitter: 0.4, angle_jitter: 1.0, position_jitter: 2.0, ..BrushPreset::BASE },
    ),
    (
        "Dot",
        BrushPreset { radius_pts: 14.0, hardness: 1.0, spacing: 3.0, ..BrushPreset::BASE },
    ),
];

/// The names of the built-in brushes.
pub fn builtin_brush_names() -> Vec<&'static str> {
    BRUSHES.iter().map(|(n, _)| *n).collect()
}

/// The first fill color in a tree, as an sRGB byte triple.
fn first_fill_color(nodes: &[op_core::Node]) -> Option<[u8; 3]> {
    for n in nodes {
        match &n.kind {
            NodeKind::Fill(f) => {
                if let Some(c) = f.base {
                    return Some(c.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8));
                }
            }
            NodeKind::Group { children } => {
                if let Some(c) = first_fill_color(children) {
                    return Some(c);
                }
            }
            NodeKind::Paint => {}
        }
    }
    None
}

/// Every asset the shelf can show, in display order.
/// The textures to list: (library id, file name).
pub type TextureList = [(String, String)];

pub fn catalog(materials: &[SmartMaterial], custom: &[Generator], textures: &TextureList, user_brushes: &[(String, BrushPreset)]) -> Vec<Entry> {
    let mut out = Vec::new();
    for (id, name) in textures {
        out.push(Entry { category: Category::Textures, name: name.clone(), asset: Asset::Texture(id.clone()), swatch: None });
    }
    for (i, m) in materials.iter().enumerate() {
        out.push(Entry {
            category: Category::Materials,
            name: m.name.clone(),
            asset: Asset::Material(i),
            swatch: first_fill_color(&m.nodes),
        });
    }
    for k in builtin_kinds() {
        out.push(Entry {
            category: Category::Masks,
            name: op_proc::label(&k),
            asset: Asset::Mask(Generator::new(k)),
            swatch: None,
        });
    }
    for c in custom {
        out.push(Entry {
            category: Category::Masks,
            name: op_proc::label(&c.kind),
            asset: Asset::Mask(c.clone()),
            swatch: None,
        });
    }
    for (name, p) in BRUSHES {
        out.push(Entry {
            category: Category::Brushes,
            name: name.into(),
            asset: Asset::Brush(p),
            swatch: None,
        });
    }
    for (name, p) in user_brushes {
        out.push(Entry { category: Category::Brushes, name: name.clone(), asset: Asset::Brush(*p), swatch: None });
    }
    out
}

/// Case-insensitive match: every word of the query must occur in the name.
pub fn matches(query: &str, name: &str) -> bool {
    let name = name.to_lowercase();
    query.split_whitespace().all(|w| name.contains(&w.to_lowercase()))
}

/// The entries to show for a category and search text. A non-empty search looks in every category.
pub fn visible<'a>(entries: &'a [Entry], category: Category, query: &str) -> Vec<&'a Entry> {
    let searching = !query.trim().is_empty();
    entries
        .iter()
        .filter(|e| (searching || e.category == category) && matches(query, &e.name))
        .collect()
}

impl App {
    pub(crate) fn shelf_panel(&mut self, ui: &mut egui::Ui) {
        let texture_list: Vec<(String, String)> = self.assets.iter().map(|a| (a.id.clone(), a.name.clone())).collect();
        let mut entries = catalog(&self.smart_materials, &self.custom_generators, &texture_list, &self.user_brushes);
        entries.extend(self.smart_masks.iter().filter_map(|m| {
            let mask = m.nodes.first()?.mask.clone()?;
            Some(Entry { category: Category::Masks, name: m.name.clone(), asset: Asset::UserMask(Box::new(mask)), swatch: None })
        }));
        let mut chosen: Option<Asset> = None;

        ui.horizontal_top(|ui| {
            // Category list.
            ui.allocate_ui_with_layout(
                egui::vec2(148.0, ui.available_height()),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    for c in Category::ALL {
                        let on = self.shelf.category == c && self.shelf.query.trim().is_empty();
                        let count = entries.iter().filter(|e| e.category == c).count();
                        let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 24.0), egui::Sense::click());
                        let p = ui.painter();
                        if on {
                            p.rect_filled(rect, 2.0, theme::accent_dim());
                        } else if resp.hovered() {
                            p.rect_filled(rect, 2.0, theme::control());
                        }
                        let col = if on { theme::text_strong() } else { theme::text() };
                        p.text(
                            rect.left_center() + egui::vec2(8.0, 0.0),
                            egui::Align2::LEFT_CENTER,
                            c.icon(),
                            egui::FontId::proportional(14.0),
                            col,
                        );
                        p.text(
                            rect.left_center() + egui::vec2(28.0, 0.0),
                            egui::Align2::LEFT_CENTER,
                            c.label(),
                            egui::FontId::proportional(12.5),
                            col,
                        );
                        p.text(
                            rect.right_center() - egui::vec2(8.0, 0.0),
                            egui::Align2::RIGHT_CENTER,
                            count.to_string(),
                            egui::FontId::proportional(10.5),
                            theme::text_dim(),
                        );
                        if resp.clicked() {
                            self.shelf.category = c;
                            self.shelf.query.clear();
                        }
                    }
                },
            );
            ui.separator();

            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(ph::MAGNIFYING_GLASS).color(theme::text_dim()));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.shelf.query)
                            .hint_text("Search all assets")
                            .desired_width(200.0),
                    );
                    if !self.shelf.query.is_empty() && ui.small_button(ph::X).on_hover_text("Clear search").clicked() {
                        self.shelf.query.clear();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().slider_width = 80.0;
                        ui.add(egui::Slider::new(&mut self.shelf.tile, 56.0..=120.0).show_value(false))
                            .on_hover_text("Tile size");
                    });
                });
                if self.shelf.category == Category::Textures && self.shelf.query.trim().is_empty() {
                    ui.horizontal(|ui| {
                        if ui.add_enabled(self.import_rx.is_none(), egui::Button::new(format!("{}  Import textures...", ph::DOWNLOAD_SIMPLE))).clicked() {
                            self.start_texture_import();
                        }
                        super::hint(ui, "Or drop image files on the window. Drag a texture onto a layer or a channel slot.");
                    });
                }
                let shown = visible(&entries, self.shelf.category, &self.shelf.query);
                let wanted: Vec<String> = shown.iter().filter_map(|e| if let Asset::Texture(id) = &e.asset { Some(id.clone()) } else { None }).collect();
                self.ensure_tex_thumbs(ui.ctx(), &wanted);
                let tile = self.shelf.tile;
                let footer = if matches!(self.shelf.category, Category::Materials | Category::Masks | Category::Brushes) && self.shelf.query.trim().is_empty() {
                    30.0
                } else {
                    0.0
                };
                egui::Frame::NONE
                    .fill(theme::list())
                    .stroke(egui::Stroke::new(1.0, theme::border()))
                    .inner_margin(6.0)
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("shelf_grid")
                            .auto_shrink([false, false])
                            .max_height((ui.available_height() - footer - 14.0).max(40.0))
                            .show(ui, |ui| {
                                if shown.is_empty() {
                                    super::hint(ui, "Nothing matches.");
                                }
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
                                    for e in &shown {
                                        if self.shelf_tile(ui, e, tile) {
                                            chosen = Some(e.asset.clone());
                                        }
                                    }
                                });
                            });
                    });
                for w in &self.definition_warnings {
                    ui.colored_label(theme::warn(), format!("Skipped: {w}"));
                }
                if footer > 0.0 && self.shelf.category == Category::Brushes {
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut self.shelf.save_name).hint_text("name").desired_width(140.0));
                        let ok = !self.shelf.save_name.trim().is_empty();
                        if ui.add_enabled(ok, egui::Button::new("Save the current brush")).clicked() {
                            self.save_user_brush(self.shelf.save_name.trim().to_string());
                            self.shelf.save_name.clear();
                        }
                    });
                } else if footer > 0.0 && self.shelf.category == Category::Masks {
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut self.shelf.save_name).hint_text("name").desired_width(140.0));
                        let ok = !self.shelf.save_name.trim().is_empty();
                        if ui.add_enabled(ok, egui::Button::new("Save the selected layer's mask")).on_hover_text("Saves how the mask is made; painted strokes are not included").clicked() {
                            self.save_smart_mask(self.shelf.save_name.trim().to_string());
                        }
                    });
                } else if footer > 0.0 {
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.shelf.save_name)
                                .hint_text("name")
                                .desired_width(140.0),
                        );
                        let ok = !self.shelf.save_name.trim().is_empty();
                        if ui
                            .add_enabled(ok, egui::Button::new("Save selected layer as smart material"))
                            .clicked()
                        {
                            self.smart_ui.save_name = self.shelf.save_name.clone();
                            self.save_smart_material();
                            if self.smart_ui.message.starts_with("Saved") {
                                self.shelf.save_name.clear();
                            }
                            self.status = self.smart_ui.message.clone();
                        }
                    });
                }
            });
        });

        if let Some(asset) = chosen {
            self.use_asset(asset);
        }
    }

    /// Draw one tile; true when it was double-clicked.
    fn shelf_tile(&mut self, ui: &mut egui::Ui, e: &Entry, size: f32) -> bool {
        let label_h = 30.0;
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(size, size + label_h), egui::Sense::click_and_drag());
        let key = (e.category, e.name.clone());
        let selected = self.shelf.selected.as_ref() == Some(&key);
        let art = egui::Rect::from_min_size(rect.min, egui::vec2(size, size));
        let p = ui.painter();
        if selected || resp.hovered() {
            p.rect_filled(rect.expand(2.0), 3.0, if selected { theme::accent_dim() } else { theme::control() });
        }
        let base = match e.swatch {
            Some([r, g, b]) => egui::Color32::from_rgb(r, g, b),
            None => match e.category {
                Category::Materials => egui::Color32::from_gray(0x55),
                Category::Masks => egui::Color32::from_gray(0x20),
                Category::Brushes => egui::Color32::from_gray(0x3a),
                Category::Textures => egui::Color32::from_gray(0x2a),
            },
        };
        p.rect_filled(art, 2.0, base);
        if let Asset::Brush(b) = &e.asset {
            // A dab with the preset's softness, so brushes can be told apart at a glance.
            let r = size * 0.18 + size * 0.22 * (b.radius_pts / 120.0).clamp(0.0, 1.0);
            for i in (1..=8).rev() {
                let f = i as f32 / 8.0;
                let edge = 1.0 - b.hardness;
                let a = if f < 1.0 - edge {
                    1.0
                } else {
                    ((1.0 - f) / edge.max(1e-3)).clamp(0.0, 1.0)
                };
                let alpha = (255.0 * (0.15 + 0.85 * a) * b.opacity.max(0.3)) as u8;
                p.circle_filled(art.center(), r * f.max(0.2) + 2.0, egui::Color32::from_white_alpha(alpha / 6));
            }
            p.circle_filled(
                art.center(),
                r * 0.35,
                egui::Color32::from_white_alpha((200.0 * b.opacity.max(0.4)) as u8),
            );
        } else if let Asset::Texture(id) = &e.asset {
            match self.tex_thumbs.get(id) {
                Some(h) => {
                    // Keep the picture's proportions inside the square.
                    let (w, hgt) = (h.size()[0] as f32, h.size()[1] as f32);
                    let s = (size / w.max(hgt)).min(f32::MAX);
                    let img = egui::Rect::from_center_size(art.center(), egui::vec2(w * s, hgt * s));
                    p.image(h.id(), img, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                }
                None => {
                    p.text(art.center(), egui::Align2::CENTER_CENTER, ph::IMAGE, egui::FontId::proportional(size * 0.4), theme::text_dim());
                }
            }
            // Textures that live only in this project.
            if self.texture(id).is_some_and(|a| !a.global) {
                let badge = egui::Rect::from_min_size(art.right_bottom() + egui::vec2(-24.0, -17.0), egui::vec2(21.0, 14.0));
                p.rect_filled(badge, 3.0, egui::Color32::from_black_alpha(190));
                p.text(badge.center(), egui::Align2::CENTER_CENTER, "PRJ", egui::FontId::proportional(9.5), theme::accent());
            }
            // The channel its name suggests.
            if let Some(g) = self.texture(id).and_then(|a| a.guess()) {
                let badge = egui::Rect::from_min_size(art.left_bottom() + egui::vec2(3.0, -17.0), egui::vec2(18.0, 14.0));
                p.rect_filled(badge, 3.0, egui::Color32::from_black_alpha(190));
                p.text(badge.center(), egui::Align2::CENTER_CENTER, slot_badge(g.slot), egui::FontId::proportional(9.5), theme::orange());
            }
        } else {
            let tint = if e.swatch.is_some() {
                egui::Color32::from_white_alpha(120)
            } else {
                theme::text_dim()
            };
            p.text(
                art.center(),
                egui::Align2::CENTER_CENTER,
                e.category.icon(),
                egui::FontId::proportional(size * 0.4),
                tint,
            );
        }
        p.rect_stroke(art, 2.0, egui::Stroke::new(1.0, theme::border()), egui::StrokeKind::Outside);
        let text_rect = egui::Rect::from_min_size(rect.min + egui::vec2(0.0, size + 3.0), egui::vec2(size, label_h - 3.0));
        let galley = ui.painter().layout(
            e.name.clone(),
            egui::FontId::proportional(11.0),
            if selected { theme::text_strong() } else { theme::text() },
            size,
        );
        ui.painter().with_clip_rect(text_rect).galley(text_rect.min, galley, theme::text());

        if resp.clicked() {
            self.shelf.selected = Some(key);
        }
        if resp.drag_started() && !matches!(e.asset, Asset::Brush(_)) {
            egui::DragAndDrop::set_payload(ui.ctx(), e.asset.clone());
        }
        if let (Asset::Brush(_), true) = (&e.asset, self.user_brushes.iter().any(|(n, _)| *n == e.name)) {
            resp.context_menu(|ui| {
                if ui.button("Delete this brush").clicked() {
                    self.delete_user_brush(&e.name);
                    ui.close();
                }
            });
        }
        if let Asset::Texture(id) = &e.asset {
            resp.context_menu(|ui| {
                for slot in op_core::Slot::ALL {
                    if ui.button(format!("Use as {}", slot.label().to_lowercase())).clicked() {
                        self.use_texture_as(id, slot);
                        ui.close();
                    }
                }
                ui.separator();
                let global = self.texture(id).is_some_and(|a| a.global);
                if global {
                    if ui.button("Move to this project only").clicked() {
                        self.make_local(id);
                        ui.close();
                    }
                } else if ui.button("Move to the shared library").clicked() {
                    self.make_global(id);
                    ui.close();
                }
                if ui.button(if global { "Remove from the library" } else { "Remove from the project" }).clicked() {
                    self.remove_texture(id);
                    ui.close();
                }
            });
        }
        let tip = match &e.asset {
            Asset::Material(_) => "Double-click to add to the layer stack, or drag it there",
            Asset::Mask(_) | Asset::UserMask(_) => "Double-click to give the selected layer this mask, or drag it onto a layer",
            Asset::Brush(_) => "Double-click to use this brush",
            Asset::Texture(_) => "Double-click to use it on the selected fill layer (or a new one); drag it onto a layer or a slot. Right-click for more.",
        };
        resp.on_hover_text(format!("{}\n{tip}", e.name)).double_clicked()
    }

    /// Apply an asset to the current selection.
    pub(crate) fn use_asset(&mut self, asset: Asset) {
        match asset {
            Asset::Material(i) => {
                self.add_smart_material(i);
                self.status = self.smart_ui.message.clone();
            }
            Asset::UserMask(mask) => match self.selected.filter(|id| self.doc.find(*id).is_some()) {
                Some(id) => self.edit(|d| {
                    if let Some(n) = d.find_mut(id) {
                        n.mask = Some(*mask);
                    }
                }),
                None => self.status = "Select a layer first, then use the mask.".into(),
            },
            Asset::Mask(g) => match self.selected.filter(|id| self.doc.find(*id).is_some()) {
                Some(id) => {
                    self.apply_gen_action(id, GenAction::NewMask(g));
                    self.status = "Added a generated mask. It needs baked maps: use Bake to compute them.".into();
                }
                None => self.status = "Select a layer first, then use the mask.".into(),
            },
            Asset::Texture(id) => self.use_texture(&id),
            Asset::Brush(b) => {
                self.brush.radius_pts = b.radius_pts;
                self.brush.hardness = b.hardness;
                self.brush.opacity = b.opacity;
                self.brush.spacing = b.spacing;
                self.brush.shape = b.shape;
                self.brush.angle = b.angle;
                self.brush.follow_path = b.follow_path;
                self.brush.angle_jitter = b.angle_jitter;
                self.brush.size_jitter = b.size_jitter;
                self.brush.position_jitter = b.position_jitter;
                self.brush.opacity_jitter = b.opacity_jitter;
                self.brush.stroke_opacity = b.stroke_opacity;
                self.brush.lazy_radius = b.lazy_radius;
                self.brush.pressure_size = b.pressure_size;
                self.brush.pressure_opacity = b.pressure_opacity;
            }
        }
    }

    pub(crate) fn delete_user_brush(&mut self, name: &str) {
        if let Some(i) = self.user_brushes.iter().position(|(n, _)| n == name) {
            self.user_brushes.remove(i);
            self.status = match crate::files::delete_user_brush(&crate::files::brushes_dir(), name) {
                Ok(()) => format!("Deleted the brush '{name}'."),
                Err(e) => format!("Removed '{name}' from the shelf but could not delete its file ({e}); it will come back next time."),
            };
        }
    }

    /// Keep the current brush as a preset on the shelf and in the data folder.
    pub(crate) fn save_user_brush(&mut self, name: String) {
        if builtin_brush_names().contains(&name.as_str()) {
            self.status = format!("'{name}' is the name of a built-in brush: pick another name.");
            return;
        }
        let preset = BrushPreset::of(&self.brush);
        match crate::files::save_user_brush(&crate::files::brushes_dir(), &name, &preset) {
            Ok(path) => {
                match self.user_brushes.iter().position(|(n, _)| *n == name) {
                    Some(i) => self.user_brushes[i].1 = preset,
                    None => self.user_brushes.push((name.clone(), preset)),
                }
                self.status = format!("Saved the brush '{name}' to {}", path.display());
            }
            Err(e) => self.status = format!("Could not save the brush: {e}"),
        }
    }
}

/// Two or three letters for a channel, drawn on a texture tile.
fn slot_badge(slot: op_core::Slot) -> &'static str {
    match slot {
        op_core::Slot::BaseColor => "BC",
        op_core::Slot::Metallic => "M",
        op_core::Slot::Roughness => "R",
        op_core::Slot::Height => "H",
        op_core::Slot::Normal => "N",
        op_core::Slot::Emissive => "E",
        op_core::Slot::Opacity => "O",
    }
}

pub fn textures_category() -> Category {
    Category::Textures
}

#[cfg(test)]
mod tests {
    use super::*;
    use op_core::{FillParams, Node};

    fn material(name: &str, color: Option<[f32; 3]>) -> SmartMaterial {
        let mut d = op_core::Document::default();
        let kind = NodeKind::Fill(FillParams {
            base: color,
            ..Default::default()
        });
        let id = d.add(None, None, name, kind);
        let node: Node = d.find(id).unwrap().clone();
        SmartMaterial {
            name: name.into(),
            nodes: vec![node],
        }
    }

    #[test]
    fn search_requires_every_word_in_any_case() {
        assert!(matches("", "Anything"));
        assert!(matches("worn METAL", "Worn painted metal"));
        assert!(!matches("worn rust", "Worn painted metal"));
        assert!(matches("  edge  ", "Edge wear"));
    }

    #[test]
    fn the_catalog_lists_materials_masks_and_brushes() {
        let c = catalog(&[material("Steel", Some([0.5, 0.5, 0.6]))], &[], &[], &[]);
        let count = |cat| c.iter().filter(|e| e.category == cat).count();
        assert_eq!(count(Category::Materials), 1);
        assert_eq!(count(Category::Masks), builtin_kinds().len());
        assert_eq!(count(Category::Brushes), BRUSHES.len());
        assert_eq!(c[0].swatch, Some([128, 128, 153]));
    }

    #[test]
    fn a_swatch_is_found_inside_groups_and_absent_without_a_fill() {
        let mut d = op_core::Document::default();
        let g = d.add(None, None, "g", NodeKind::Group { children: vec![] });
        d.add(Some(g), None, "p", NodeKind::Paint);
        d.add(
            Some(g),
            None,
            "f",
            NodeKind::Fill(FillParams {
                base: Some([1.0, 0.0, 0.0]),
                ..Default::default()
            }),
        );
        assert_eq!(first_fill_color(&d.nodes), Some([255, 0, 0]));
        let none = material("x", None);
        assert_eq!(first_fill_color(&none.nodes), None);
    }

    #[test]
    fn a_category_filters_but_a_search_looks_everywhere() {
        let c = catalog(&[material("Edge steel", None)], &[], &[], &[]);
        let names = |v: Vec<&Entry>| v.iter().map(|e| e.name.clone()).collect::<Vec<_>>();
        assert_eq!(names(visible(&c, Category::Materials, "")), ["Edge steel"]);
        let found = names(visible(&c, Category::Brushes, "edge"));
        assert!(found.contains(&"Edge steel".to_string()) && found.contains(&"Edge wear".to_string()));
        assert!(!found.contains(&"Soft round".to_string()));
        assert!(visible(&c, Category::Masks, "zzz").is_empty());
    }

    #[test]
    fn brush_presets_are_sane() {
        for (name, b) in BRUSHES {
            assert!(!name.is_empty());
            assert!((1.0..=500.0).contains(&b.radius_pts), "{name}");
            assert!((0.0..=1.0).contains(&b.hardness) && (0.0..=1.0).contains(&b.opacity), "{name}");
            assert!(b.spacing > 0.0, "{name} needs positive spacing");
        }
    }
}
