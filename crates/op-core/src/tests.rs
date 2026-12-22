#[test]
fn solo_and_grouping_several_layers() {
    use super::*;
    let mut d = Document::default();
    let a = d.add(None, None, "a", NodeKind::Paint);
    let b = d.add(None, None, "b", NodeKind::Paint);
    let c = d.add(None, None, "c", NodeKind::Paint);
    let s = d.solo(b);
    assert_eq!([a, b, c].map(|i| s.find(i).unwrap().visible), [false, true, false]);
    let g = d.group_nodes(&[c, a]).unwrap();
    assert_eq!(d.nodes.iter().map(|n| n.id).collect::<Vec<_>>(), [b, g]);
    assert_eq!(d.top_level(&[g, a, c]), [g]);
    assert!(d.solo(a).find(g).unwrap().visible);
}

#[test]
fn colour_adjust_leaves_identity_alone_and_moves_hue_saturation_and_brightness() {
    use super::{linear_to_srgb, ColorAdjust};
    let near = |a: [f32; 3], b: [f32; 3]| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-3);
    let c = [0.6, 0.2, 0.1];
    assert!(near(ColorAdjust::default().apply(c), c), "identity round-trips");
    let red = [1.0, 0.0, 0.0];
    assert!(near(ColorAdjust { hue: 120.0, ..Default::default() }.apply(red), [0.0, 1.0, 0.0]), "red turned a third of the wheel is green");
    assert!(near(ColorAdjust { hue: 360.0, ..Default::default() }.apply(c), c), "a full turn is no change");
    let grey = ColorAdjust { saturation: 0.0, ..Default::default() }.apply(c);
    assert!((grey[0] - grey[1]).abs() < 1e-4 && (grey[1] - grey[2]).abs() < 1e-4, "no saturation is grey: {grey:?}");
    let up = ColorAdjust { brightness: 0.2, ..Default::default() }.apply([0.2, 0.2, 0.2]);
    assert!(linear_to_srgb(up[0]) > linear_to_srgb(0.2) + 0.19, "brightness lifts in sRGB: {up:?}");
    let flat = ColorAdjust { contrast: 0.0, ..Default::default() }.apply(c);
    assert!(near(flat.map(linear_to_srgb), [0.5; 3]), "no contrast is mid grey");
    let junk = ColorAdjust { hue: f32::NAN, saturation: f32::INFINITY, brightness: f32::NAN, contrast: -3.0 };
    assert!(junk.apply(c).iter().all(|v| v.is_finite()), "nonsense settings stay finite");
}

use super::*;

#[test]
fn baked_map_validates_and_roundtrips_values() {
    assert!(BakedMap::new(2, 2, vec![0; 8]).is_err(), "channel count");
    assert!(BakedMap::new(2, 1, vec![0; 3]).is_err(), "length");
    assert!(BakedMap::new(0, 1, vec![]).is_err(), "size");
    let mut m = BakedMap::filled(2, 3, [0.25, 0.5, 1.0]);
    let t = m.texel(3);
    assert!((t[0] - 0.25).abs() < 1e-4 && (t[1] - 0.5).abs() < 1e-4 && t[2] == 1.0);
    m.set_texel(1, [2.0, -1.0, 0.5]); // out of range values clamp
    assert_eq!(m.texel(1)[..2], [1.0, 0.0]);
    let s = BakedMap::filled(2, 1, [0.5; 3]);
    assert_eq!(s.texel(2)[0], s.texel(2)[2], "scalar maps replicate");
    assert_eq!(MeshMap::AmbientOcclusion.channels(), 1);
    assert_eq!(MeshMap::NormalBase.channels(), 3);
}

fn names(nodes: &[Node]) -> Vec<&str> {
    nodes.iter().map(|n| n.name.as_str()).collect()
}

fn doc_abc() -> (Document, NodeId, NodeId, NodeId) {
    let mut d = Document::default();
    let a = d.add(None, None, "a", NodeKind::Paint);
    let b = d.add(None, None, "b", NodeKind::Paint);
    let c = d.add(None, None, "c", NodeKind::Group { children: vec![] });
    (d, a, b, c)
}

#[test]
fn add_orders_bottom_to_top_and_ids_are_unique() {
    let (d, a, b, c) = doc_abc();
    assert_eq!(names(&d.nodes), ["a", "b", "c"]);
    assert!(a != b && b != c && a != c);
    assert_eq!(d.ids().len(), 3);
}

#[test]
fn move_up_down_stay_within_bounds() {
    let (mut d, a, _b, c) = doc_abc();
    assert!(d.move_up(a));
    assert_eq!(names(&d.nodes), ["b", "a", "c"]);
    assert!(!d.move_up(c), "already on top");
    assert!(d.move_down(c));
    assert_eq!(names(&d.nodes), ["b", "c", "a"]);
    assert!(d.move_down(a) && !d.move_down(d.nodes[0].id));
}

#[test]
fn indent_requires_group_above_and_outdent_reverses_it() {
    let (mut d, a, b, c) = doc_abc();
    assert!(!d.indent(a), "b is not a group");
    assert!(d.indent(b), "c (group) is directly above b");
    assert_eq!(names(&d.nodes), ["a", "c"]);
    assert_eq!(d.locate(b), Some((Some(c), 0)));
    assert!(d.outdent(b));
    assert_eq!(names(&d.nodes), ["a", "b", "c"]);
    assert!(!d.outdent(b), "already top level");
}

#[test]
fn nested_find_remove_and_locate() {
    let (mut d, _a, b, c) = doc_abc();
    d.indent(b);
    let inner = d.add(Some(c), None, "inner", NodeKind::Paint);
    assert_eq!(d.find(inner).unwrap().name, "inner");
    assert_eq!(d.locate(inner), Some((Some(c), 1)));
    assert_eq!(d.remove(inner).unwrap().id, inner);
    assert!(d.find(inner).is_none());
    assert_eq!(d.ids().len(), 3);
}

fn order(d: &Document) -> Vec<String> {
    d.nodes.iter().map(|n| n.name.clone()).collect()
}

fn four() -> (Document, [NodeId; 4]) {
    let mut d = Document::default();
    let ids = ["a", "b", "c", "d"].map(|n| d.add(None, None, n, NodeKind::Paint));
    (d, ids)
}

#[test]
fn move_to_a_slot_within_one_list_uses_pre_removal_indices() {
    // slot k means "before the element currently at k"
    let (mut d, [a, _b, _c, dd]) = four();
    assert!(d.move_to(a, None, 3)); // before d
    assert_eq!(order(&d), ["b", "c", "a", "d"]);
    assert!(d.move_to(dd, None, 0)); // to the very bottom
    assert_eq!(order(&d), ["d", "b", "c", "a"]);
    assert!(d.move_to(dd, None, 4)); // append: the very top
    assert_eq!(order(&d), ["b", "c", "a", "d"]);
    // Dropping where it already is changes nothing, whichever side of itself the slot is on.
    let before = order(&d);
    let c = d.nodes[1].id;
    assert!(d.move_to(c, None, 1) && d.move_to(c, None, 2));
    assert_eq!(order(&d), before);
}

#[test]
fn move_to_into_and_out_of_groups() {
    let (mut d, [a, b, c, _d]) = four();
    let g = d.add(None, None, "g", NodeKind::Group { children: vec![] });
    assert!(d.move_to(a, Some(g), 0));
    assert!(d.move_to(b, Some(g), 1)); // append above a
    assert_eq!(d.locate(a), Some((Some(g), 0)));
    assert_eq!(d.locate(b), Some((Some(g), 1)));
    assert!(d.move_to(a, Some(g), 2)); // within the group, to the top
    assert_eq!(d.locate(b), Some((Some(g), 0)));
    assert_eq!(d.locate(a), Some((Some(g), 1)));
    assert!(d.move_to(b, None, 0)); // out of the group, to the very bottom
    assert_eq!(d.locate(b), Some((None, 0)));
    assert_eq!(d.find(c).unwrap().name, "c");
    assert_eq!(d.ids().len(), 5, "no node was lost or duplicated");
}

#[test]
fn impossible_moves_change_nothing() {
    let (mut d, [a, b, ..]) = four();
    let g = d.add(None, None, "g", NodeKind::Group { children: vec![] });
    let inner = d.add(Some(g), None, "inner", NodeKind::Group { children: vec![] });
    let before = d.clone();
    assert!(!d.move_to(g, Some(g), 0), "a group into itself");
    assert!(!d.move_to(g, Some(inner), 0), "a group into its own descendant");
    assert!(!d.move_to(a, Some(b), 0), "a paint layer is not a container");
    assert!(!d.move_to(999, None, 0), "unknown node");
    assert!(!d.move_to(a, Some(999), 0), "unknown parent");
    assert_eq!(d, before);
    assert!(d.move_to(inner, None, 0), "but a child may leave its group");
}

#[test]
fn move_to_clamps_absurd_indices_and_keeps_ids_and_contents() {
    let (mut d, [a, ..]) = four();
    d.find_mut(a).unwrap().opacity = 0.25;
    assert!(d.move_to(a, None, usize::MAX / 2));
    assert_eq!(d.nodes.last().unwrap().id, a);
    assert_eq!(d.find(a).unwrap().opacity, 0.25);
}

#[test]
fn is_within_follows_the_tree() {
    let mut d = Document::default();
    let g = d.add(None, None, "g", NodeKind::Group { children: vec![] });
    let h = d.add(Some(g), None, "h", NodeKind::Group { children: vec![] });
    let leaf = d.add(Some(h), None, "leaf", NodeKind::Paint);
    let other = d.add(None, None, "other", NodeKind::Paint);
    assert!(d.is_within(g, leaf) && d.is_within(g, h) && d.is_within(g, g));
    assert!(!d.is_within(leaf, g) && !d.is_within(g, other) && !d.is_within(h, other));
    assert!(!d.is_within(999, leaf));
}

#[test]
fn duplicate_copies_a_subtree_above_the_original_with_fresh_ids() {
    let mut d = Document::default();
    let base = d.add(None, None, "base", NodeKind::Paint);
    let g = d.add(None, None, "grp", NodeKind::Group { children: vec![] });
    let x = d.add(Some(g), None, "x", NodeKind::Paint);
    let y = d.add(Some(g), None, "y", NodeKind::Fill(FillParams { base: Some([0.1, 0.2, 0.3]), ..Default::default() }));
    d.find_mut(y).unwrap().mask = Some(Mask::generated(Generator::new(GeneratorKind::EdgeWear).with("amount", 0.9)));
    let (copy, pairs) = d.duplicate(g).unwrap();
    assert_eq!(d.locate(copy), Some((None, 2)), "directly above the original");
    assert_eq!(d.find(copy).unwrap().name, "grp copy");
    assert_eq!(pairs.len(), 3, "group and both children");
    assert_eq!(pairs[0].0, g);
    let ids = d.ids();
    assert_eq!(ids.len(), 7);
    assert_eq!(ids.iter().collect::<std::collections::HashSet<_>>().len(), 7, "ids are unique");
    // children are copied in order with their settings, masks and generators
    let NodeKind::Group { children } = &d.find(copy).unwrap().kind else { panic!() };
    assert_eq!(children.len(), 2);
    assert_eq!((pairs[1].0, pairs[2].0), (x, y));
    assert_eq!((children[0].id, children[1].id), (pairs[1].1, pairs[2].1));
    assert_eq!(children[1].mask, d.find(y).unwrap().mask);
    assert!(d.duplicate(999).is_none());
    let _ = base;
}

#[test]
fn duplicating_inside_a_group_stays_in_the_group() {
    let mut d = Document::default();
    let g = d.add(None, None, "g", NodeKind::Group { children: vec![] });
    let a = d.add(Some(g), None, "a", NodeKind::Paint);
    let top = d.add(Some(g), None, "top", NodeKind::Paint);
    let (copy, _) = d.duplicate(a).unwrap();
    assert_eq!(d.locate(copy), Some((Some(g), 1)));
    assert_eq!(d.locate(top), Some((Some(g), 2)), "the layer above is pushed up, not overwritten");
}

#[test]
fn wrap_in_group_keeps_the_position() {
    let (mut d, [_a, b, ..]) = four();
    let g = d.wrap_in_group(b).unwrap();
    assert_eq!(d.locate(g), Some((None, 1)));
    assert_eq!(d.locate(b), Some((Some(g), 0)));
    assert_eq!(order(&d), ["a", "Group", "c", "d"]);
    assert!(d.wrap_in_group(999).is_none());
}

#[test]
fn uv_transforms_scale_shift_and_turn_around_the_middle() {
    let id = UvTransform::default();
    assert!(id.is_identity() && id.is_sane());
    assert_eq!(id.apply([0.25, 0.75]), [0.25, 0.75]);
    let tiled = UvTransform { tiling: [4.0, 2.0], offset: [0.5, 0.0], rotation: 0.0 };
    assert_eq!(tiled.apply([0.5, 0.5]), [2.5, 1.0]);
    // A quarter turn about the centre sends the point right of centre to above it.
    let quarter = UvTransform { rotation: 90.0, ..Default::default() };
    let p = quarter.apply([1.0, 0.5]);
    assert!((p[0] - 0.5).abs() < 1e-5 && (p[1] - 1.0).abs() < 1e-5, "{p:?}");
    // The centre never moves under rotation alone.
    assert!({ let c = quarter.apply([0.5, 0.5]); (c[0] - 0.5).abs() < 1e-6 && (c[1] - 0.5).abs() < 1e-6 });
    for bad in [
        UvTransform { tiling: [0.0, 1.0], ..Default::default() },
        UvTransform { tiling: [f32::NAN, 1.0], ..Default::default() },
        UvTransform { offset: [1e9, 0.0], ..Default::default() },
        UvTransform { rotation: f32::INFINITY, ..Default::default() },
    ] {
        assert!(!bad.is_sane(), "{bad:?}");
    }
    assert!(UvTransform { tiling: [-2.0, 3.0], ..Default::default() }.is_sane(), "negative tiling mirrors");
}

#[test]
fn documents_without_textures_still_load_and_texture_ids_are_listed_once() {
    // A fill layer written before textures existed has no `maps` or `uv`.
    let old = r#"{"base":[0.5,0.5,0.5],"metallic":null,"roughness":0.4}"#;
    let f: FillParams = serde_json::from_str(old).unwrap();
    assert!(f.maps.is_empty() && f.uv.is_identity());
    let mut d = Document::default();
    let id = "0123456789abcdef0123456789abcdef";
    let mut a = FillParams::default();
    a.maps.base = Some(TexRef::new(id));
    a.maps.normal = Some(TexRef { flip_green: true, ..TexRef::new("ffffffffffffffffffffffffffffffff") });
    d.add(None, None, "a", NodeKind::Fill(a.clone()));
    let g = d.add(None, None, "g", NodeKind::Group { children: vec![] });
    d.add(Some(g), None, "b", NodeKind::Fill(a));
    d.add(None, None, "p", NodeKind::Paint);
    assert_eq!(d.texture_ids(), [id, "ffffffffffffffffffffffffffffffff"]);
    assert!(is_valid_texture_id(id) && !is_valid_texture_id("../x") && !is_valid_texture_id(&id.to_uppercase()));
    // The whole thing survives a round trip.
    let back: Document = serde_json::from_str(&serde_json::to_string(&d).unwrap()).unwrap();
    assert_eq!(back, d);
}

#[test]
fn slots_map_to_their_texture() {
    let mut m = FillMaps::default();
    for (i, slot) in Slot::ALL.into_iter().enumerate() {
        assert!(m.get(slot).is_none());
        m.set(slot, Some(TexRef::new(format!("{i:032x}"))));
    }
    assert_eq!(m.iter().count(), 7);
    assert_eq!(m.get(Slot::Height).unwrap().id, format!("{:032x}", 3));
    m.set(Slot::Height, None);
    assert_eq!(m.iter().count(), 6);
    assert!(!m.is_empty());
}

#[test]
fn clone_equality_detects_edits() {
    let (mut d, a, ..) = doc_abc();
    let before = d.clone();
    assert_eq!(d, before);
    d.find_mut(a).unwrap().opacity = 0.5;
    assert_ne!(d, before);
}

#[test]
fn filters_round_trip_and_old_projects_load_without_them() {
    let (mut d, a, ..) = doc_abc();
    d.find_mut(a).unwrap().filters = vec![Filter::Blur { radius: 3.0 }, Filter::Invert, Filter::Levels { black: 0.1, white: 0.9, gamma: 1.2 }];
    let json = serde_json::to_string(&d).unwrap();
    let back: Document = serde_json::from_str(&json).unwrap();
    assert_eq!(back, d);
    // A project written before filters existed has no "filters" key.
    let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
    for n in v["nodes"].as_array_mut().unwrap() {
        n.as_object_mut().unwrap().remove("filters");
    }
    let old: Document = serde_json::from_value(v).unwrap();
    assert!(old.find(a).unwrap().filters.is_empty());
}

#[test]
fn filter_settings_are_clamped_and_nan_is_harmless() {
    assert_eq!(Filter::Blur { radius: f32::NAN }.sanitized(), Filter::Blur { radius: 0.0 });
    assert_eq!(Filter::Blur { radius: 1e9 }.sanitized(), Filter::Blur { radius: 64.0 });
    assert_eq!(Filter::Sharpen { amount: -3.0, radius: 0.0 }.sanitized(), Filter::Sharpen { amount: 0.0, radius: 0.5 });
    assert_eq!(Filter::Levels { black: f32::INFINITY, white: 2.0, gamma: 0.0 }.sanitized(), Filter::Levels { black: 0.0, white: 1.0, gamma: 0.1 });
    assert_eq!(Filter::Warp { amount: 1e9, scale: f32::NAN }.sanitized(), Filter::Warp { amount: 128.0, scale: 4.0 });
    assert_eq!(Filter::Pixelate { size: f32::NAN }.sanitized(), Filter::Pixelate { size: 1.0 });
    assert_eq!(Filter::HueSaturation { hue: 1e9, saturation: -1.0, brightness: f32::NAN }.sanitized(), Filter::HueSaturation { hue: 360.0, saturation: 0.0, brightness: 1.0 });
    assert_eq!(Filter::Threshold { position: -1.0, softness: 5.0 }.sanitized(), Filter::Threshold { position: 0.0, softness: 1.0 });
    assert_eq!(Filter::DirectionalBlur { radius: f32::NAN, angle: 1e9 }.sanitized(), Filter::DirectionalBlur { radius: 0.0, angle: 3600.0 });
}

#[test]
fn channel_mixes_round_trip_and_default_when_missing() {
    let (mut d, a, ..) = doc_abc();
    assert!(d.find(a).unwrap().channels.is_default());
    d.find_mut(a).unwrap().channels.roughness = ChannelMix { enabled: false, blend: Some(BlendMode::Screen), opacity: 0.25 };
    let json = serde_json::to_string(&d).unwrap();
    assert_eq!(serde_json::from_str::<Document>(&json).unwrap(), d);
    let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
    for n in v["nodes"].as_array_mut().unwrap() {
        n.as_object_mut().unwrap().remove("channels");
    }
    let old: Document = serde_json::from_value(v).unwrap();
    assert!(old.find(a).unwrap().channels.is_default());
    assert_eq!(ChannelMix { opacity: f32::NAN, ..Default::default() }.factor(), 1.0);
    assert_eq!(ChannelMix { enabled: false, ..Default::default() }.factor(), 0.0);
    assert_eq!(ChannelMix { blend: None, ..Default::default() }.mode(BlendMode::Multiply), BlendMode::Multiply);
}

#[test]
fn fill_projection_defaults_to_uv_and_round_trips() {
    let mut f = FillParams { base: Some([0.1, 0.2, 0.3]), ..Default::default() };
    assert_eq!(f.projection, Projection::Uv);
    f.projection = Projection::Triplanar;
    f.sharpness = 7.0;
    let json = serde_json::to_string(&f).unwrap();
    assert_eq!(serde_json::from_str::<FillParams>(&json).unwrap(), f);
    // A fill saved before projections existed has neither key.
    let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
    v.as_object_mut().unwrap().remove("projection");
    v.as_object_mut().unwrap().remove("sharpness");
    let old: FillParams = serde_json::from_value(v).unwrap();
    assert_eq!((old.projection, old.sharpness), (Projection::Uv, 4.0));
    let codes: Vec<u32> = Projection::ALL.iter().map(|p| p.code()).collect();
    assert_eq!(codes, [0, 1, 2, 3, 4, 5]);
}
