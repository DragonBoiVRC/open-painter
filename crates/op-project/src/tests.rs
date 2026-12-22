use super::*;
use op_core::{FillParams, Mask};

const SIZE: u32 = 8;

fn sample() -> Project {
    let mut doc = Document::with_default_material();
    let paint = doc.add(None, None, "Paint", NodeKind::Paint);
    doc.find_mut(paint).unwrap().mask = Some(Mask::new(false));
    let g = doc.add(None, None, "Group", NodeKind::Group { children: vec![] });
    doc.add(Some(g), None, "inner", NodeKind::Fill(FillParams { metallic: Some(0.5), ..Default::default() }));
    let pattern = |len: usize, seed: u8| (0..len).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed)).collect::<Vec<u8>>();
    let blobs = vec![
        TextureBlob { node: paint, kind: BlobKind::Base, bytes: pattern(expected_len(SIZE, BlobKind::Base), 1) },
        TextureBlob { node: paint, kind: BlobKind::Metal, bytes: pattern(expected_len(SIZE, BlobKind::Metal), 2) },
        TextureBlob { node: paint, kind: BlobKind::Rough, bytes: pattern(expected_len(SIZE, BlobKind::Rough), 3) },
        TextureBlob { node: paint, kind: BlobKind::Mask, bytes: pattern(expected_len(SIZE, BlobKind::Mask), 4) },
    ];
    let mut baked = HashMap::new();
    baked.insert(MeshMap::AmbientOcclusion, BakedMap::new(4, 1, (0..16).map(|i| i * 4000).collect()).unwrap());
    baked.insert(MeshMap::NormalBase, BakedMap::new(2, 3, (0..12).map(|i| 65535 - i * 5000).collect()).unwrap());
    Project {
        mesh_name: "sphere".into(),
        mesh: Mesh::uv_sphere(1.0, 12, 6),
        sets: vec![SetData { texture_size: SIZE, document: doc, tiles: vec![TileData { blobs, baked }] }],
        active: 0,
        udim: false,
        hidden_sets: Vec::new(),
        images: Vec::new(),
    }
}

/// Two texture sets with different documents, sizes, paint and bakes.
fn two_sets() -> Project {
    let mut p = sample();
    let mut m = Mesh::uv_sphere(1.0, 12, 6);
    let half = (m.indices.len() / 6 * 3) as u32;
    let total = m.indices.len() as u32;
    m.sets = vec![
        op_mesh::SetRange { name: "Body".into(), first_index: 0, index_count: half },
        op_mesh::SetRange { name: "Trim".into(), first_index: half, index_count: total - half },
    ];
    p.mesh = m;
    let mut doc = Document::with_default_material();
    let paint = doc.add(None, None, "Dents", NodeKind::Paint);
    let size = 4;
    let blobs = vec![
        TextureBlob { node: paint, kind: BlobKind::Base, bytes: vec![9; expected_len(size, BlobKind::Base)] },
        TextureBlob { node: paint, kind: BlobKind::Metal, bytes: vec![8; expected_len(size, BlobKind::Metal)] },
        TextureBlob { node: paint, kind: BlobKind::Rough, bytes: vec![7; expected_len(size, BlobKind::Rough)] },
    ];
    let mut baked = HashMap::new();
    baked.insert(MeshMap::Thickness, BakedMap::new(2, 1, vec![1, 2, 3, 4]).unwrap());
    p.sets.push(SetData { texture_size: size, document: doc, tiles: vec![TileData { blobs, baked }] });
    p.active = 1;
    p
}

#[test]
fn save_then_load_reproduces_everything_exactly() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.opproj");
    let p = sample();
    save(&path, &p).unwrap();
    let q = load(&path).unwrap();
    let (qs, ps) = (&q.sets[0], &p.sets[0]);
    assert_eq!(qs.document, ps.document);
    assert_eq!((qs.texture_size, q.mesh_name.as_str()), (SIZE, "sphere"));
    assert_eq!(q.mesh.to_bytes(), p.mesh.to_bytes());
    assert_eq!(qs.tiles[0].blobs, ps.tiles[0].blobs);
    assert_eq!(qs.tiles[0].baked, ps.tiles[0].baked, "baked maps come back bit for bit, each at its own size");
    let leftovers: Vec<_> = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(leftovers.len(), 1, "temp file left behind: {leftovers:?}");
}

#[test]
fn invalid_projects_are_refused_without_touching_an_existing_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("keep.opproj");
    save(&path, &sample()).unwrap();
    let before = std::fs::read(&path).unwrap();

    let mut short = sample();
    short.sets[0].tiles[0].blobs[0].bytes.pop();
    assert!(save(&path, &short).is_err(), "wrong blob length");
    let mut unknown = sample();
    unknown.sets[0].tiles[0].blobs[0].node = 9999;
    assert!(save(&path, &unknown).is_err(), "unknown layer");
    let mut wrong_kind = sample();
    let fill = wrong_kind.sets[0].document.nodes[0].id; // fill layer cannot own paint textures
    wrong_kind.sets[0].tiles[0].blobs[0].node = fill;
    assert!(save(&path, &wrong_kind).is_err(), "texture on fill layer");
    let mut dup = sample();
    let first = dup.sets[0].tiles[0].blobs[0].clone();
    dup.sets[0].tiles[0].blobs.push(first);
    assert!(save(&path, &dup).is_err(), "duplicate blob");
    let mut huge = sample();
    huge.sets[0].texture_size = 1 << 20;
    assert!(save(&path, &huge).is_err(), "absurd size");
    let mut wrong = sample();
    wrong.sets[0].tiles[0].baked.insert(MeshMap::Curvature, BakedMap::new(2, 3, vec![0; 12]).unwrap()); // curvature is scalar
    assert!(save(&path, &wrong).is_err(), "channel count must match the map kind");

    assert_eq!(std::fs::read(&path).unwrap(), before, "previous file was modified");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[test]
fn failed_write_cleans_up_and_keeps_the_old_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("keep.opproj");
    save(&path, &sample()).unwrap();
    let before = std::fs::read(&path).unwrap();
    // Saving into a directory that does not exist fails at File::create.
    assert!(save(&dir.path().join("missing").join("x.opproj"), &sample()).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[test]
fn corrupt_and_foreign_files_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let good = dir.path().join("good.opproj");
    save(&good, &sample()).unwrap();
    let bytes = std::fs::read(&good).unwrap();

    let truncated = dir.path().join("t.opproj");
    std::fs::write(&truncated, &bytes[..bytes.len() / 2]).unwrap();
    assert!(load(&truncated).is_err(), "truncated zip");

    let garbage = dir.path().join("g.opproj");
    std::fs::write(&garbage, b"definitely not a zip file").unwrap();
    assert!(load(&garbage).is_err());
    assert!(load(&dir.path().join("nope.opproj")).is_err(), "missing file");
}

/// Build a version 2 (single set) zip by hand to exercise the loader's checks.
fn handmade(path: &Path, edit: impl FnOnce(&mut LegacyManifest, &mut Vec<(String, Vec<u8>)>)) {
    let p = sample();
    let s = &p.sets[0];
    let mut manifest = LegacyManifest {
        format: FORMAT_ID.into(),
        version: 2,
        texture_size: s.texture_size,
        mesh_name: "m".into(),
        document: s.document.clone(),
        blobs: s.tiles[0].blobs.iter().map(|b| BlobEntry { node: b.node, kind: b.kind }).collect(),
        bakes: Vec::new(),
    };
    let mut entries: Vec<(String, Vec<u8>)> = vec![("mesh.bin".into(), p.mesh.to_bytes())];
    for b in &s.tiles[0].blobs {
        entries.push((blob_path(Place::Legacy, b.node, b.kind), b.bytes.clone()));
    }
    edit(&mut manifest, &mut entries);
    let mut zip = zip::ZipWriter::new(File::create(path).unwrap());
    let opts = zip::write::SimpleFileOptions::default();
    zip.start_file("manifest.json", opts).unwrap();
    zip.write_all(&serde_json::to_vec(&manifest).unwrap()).unwrap();
    for (name, data) in entries {
        zip.start_file(name, opts).unwrap();
        zip.write_all(&data).unwrap();
    }
    zip.finish().unwrap();
}

#[test]
fn loader_enforces_manifest_invariants() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("h.opproj");

    handmade(&path, |_, _| {});
    assert!(load(&path).is_ok(), "control: handmade file should load");

    handmade(&path, |m, _| m.version = FORMAT_VERSION + 1);
    let e = load(&path).unwrap_err().to_string();
    assert!(e.contains("newer version"), "{e}");

    handmade(&path, |m, _| m.format = "something-else".into());
    assert!(load(&path).is_err());

    handmade(&path, |m, _| m.texture_size = 0);
    assert!(load(&path).is_err(), "zero size");
    handmade(&path, |m, _| m.texture_size = 1 << 20);
    assert!(load(&path).is_err(), "absurd size must fail before allocating");

    // A blob entry bigger than the manifest implies must be rejected (zip-bomb guard).
    handmade(&path, |_, e| e[1].1.extend(std::iter::repeat_n(0u8, 1 << 20)));
    assert!(load(&path).unwrap_err().to_string().contains("larger"), "oversize blob");

    // Truncated blob.
    handmade(&path, |_, e| {
        e[1].1.pop();
    });
    assert!(load(&path).unwrap_err().to_string().contains("truncated"));

    // Missing blob entry.
    handmade(&path, |_, e| {
        e.remove(1);
    });
    assert!(load(&path).is_err());

    // Manifest names a layer that does not exist.
    handmade(&path, |m, _| m.blobs[0].node = 4242);
    assert!(load(&path).is_err());

    // Corrupt mesh.
    handmade(&path, |_, e| e[0].1.truncate(20));
    assert!(load(&path).is_err());
}

#[test]
fn version_1_files_without_bakes_still_load() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("old.opproj");
    handmade(&path, |m, _| m.version = 1);
    let p = load(&path).unwrap();
    assert!(p.sets[0].tiles[0].baked.is_empty());
}

#[test]
fn loader_validates_baked_maps() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("b.opproj");
    let entry = |map, size, channels| BakeEntry { map, size, channels };
    let ao_bytes = |n: usize| vec![7u8; n * 2];

    handmade(&path, |m, e| {
        m.bakes.push(entry(MeshMap::AmbientOcclusion, 4, 1));
        e.push((bake_path(Place::Legacy, MeshMap::AmbientOcclusion), ao_bytes(16)));
    });
    assert_eq!(load(&path).unwrap().sets[0].tiles[0].baked[&MeshMap::AmbientOcclusion].texels(), 16);

    handmade(&path, |m, e| {
        m.bakes.push(entry(MeshMap::AmbientOcclusion, 4, 3)); // AO is scalar
        e.push((bake_path(Place::Legacy, MeshMap::AmbientOcclusion), ao_bytes(48)));
    });
    assert!(load(&path).is_err(), "wrong channel count");

    handmade(&path, |m, e| {
        m.bakes.push(entry(MeshMap::AmbientOcclusion, 4, 1));
        e.push((bake_path(Place::Legacy, MeshMap::AmbientOcclusion), ao_bytes(15)));
    });
    assert!(load(&path).unwrap_err().to_string().contains("truncated"));

    handmade(&path, |m, e| {
        m.bakes.push(entry(MeshMap::AmbientOcclusion, 4, 1));
        e.push((bake_path(Place::Legacy, MeshMap::AmbientOcclusion), ao_bytes(1 << 20))); // far larger than declared
    });
    assert!(load(&path).unwrap_err().to_string().contains("larger"), "zip-bomb guard");

    handmade(&path, |m, _| m.bakes.push(entry(MeshMap::AmbientOcclusion, 4, 1)));
    assert!(load(&path).is_err(), "declared but missing entry");

    handmade(&path, |m, e| {
        for _ in 0..2 {
            m.bakes.push(entry(MeshMap::AmbientOcclusion, 2, 1));
        }
        e.push((bake_path(Place::Legacy, MeshMap::AmbientOcclusion), ao_bytes(4)));
    });
    assert!(load(&path).is_err(), "duplicate bake");

    handmade(&path, |m, _| m.bakes.push(entry(MeshMap::AmbientOcclusion, 1 << 20, 1)));
    assert!(load(&path).is_err(), "absurd size must fail before allocating");
}

#[test]
fn several_sets_round_trip_and_keep_their_own_data() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("two.opproj");
    let p = two_sets();
    save(&path, &p).unwrap();
    let q = load(&path).unwrap();
    assert_eq!(q.active, 1);
    assert_eq!(q.mesh.sets, p.mesh.sets, "set names and ranges are stored with the mesh");
    assert_eq!(q.sets.len(), 2);
    for (a, b) in q.sets.iter().zip(&p.sets) {
        assert_eq!((a.texture_size, &a.document, &a.tiles[0].blobs, &a.tiles[0].baked), (b.texture_size, &b.document, &b.tiles[0].blobs, &b.tiles[0].baked));
    }
    // The two sets really are different (not both reading the first set's entries).
    assert_ne!(q.sets[0].texture_size, q.sets[1].texture_size);
    assert!(q.sets[0].tiles[0].baked.contains_key(&MeshMap::AmbientOcclusion) && q.sets[1].tiles[0].baked.contains_key(&MeshMap::Thickness));
}

#[test]
fn set_count_and_active_set_must_match_the_mesh() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.opproj");
    let mut missing = two_sets();
    missing.sets.pop();
    assert!(save(&path, &missing).is_err(), "a set per material is required");
    let mut extra = sample();
    extra.sets.push(extra.sets[0].clone());
    assert!(save(&path, &extra).is_err(), "no extra sets");
    let mut bad_active = two_sets();
    bad_active.active = 2;
    assert!(save(&path, &bad_active).is_err());
    let mut bad_inner = two_sets();
    bad_inner.sets[1].tiles[0].blobs[0].bytes.pop();
    let e = save(&path, &bad_inner).unwrap_err().to_string();
    assert!(e.contains("texture set 1"), "the error names the set: {e}");
    assert!(!path.exists());
}

#[test]
fn a_v3_file_with_a_mismatched_manifest_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let (good, bad) = (dir.path().join("g.opproj"), dir.path().join("b.opproj"));
    save(&good, &two_sets()).unwrap();
    // Rewrite the zip with the second set's entry dropped from the manifest.
    let mut zin = zip::ZipArchive::new(File::open(&good).unwrap()).unwrap();
    let mut manifest: Manifest = serde_json::from_slice(&read_limited(&mut zin.by_name("manifest.json").unwrap(), 1 << 20, "m").unwrap()).unwrap();
    manifest.sets.pop();
    let mut zout = zip::ZipWriter::new(File::create(&bad).unwrap());
    let opts = zip::write::SimpleFileOptions::default();
    zout.start_file("manifest.json", opts).unwrap();
    zout.write_all(&serde_json::to_vec(&manifest).unwrap()).unwrap();
    zout.start_file("mesh.bin", opts).unwrap();
    zout.write_all(&two_sets().mesh.to_bytes()).unwrap();
    zout.finish().unwrap();
    assert!(load(&bad).unwrap_err().to_string().contains("texture set"));
}

#[test]
fn single_set_files_of_version_2_load_as_one_set() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v2.opproj");
    handmade(&path, |_, _| {});
    let p = load(&path).unwrap();
    assert_eq!((p.sets.len(), p.active), (1, 0));
    assert_eq!(p.sets[0].tiles[0].blobs.len(), 4);
}

/// A mesh with one set whose UVs fill tiles 1001 and 1002.
fn two_tile_project() -> Project {
    let mut mesh = Mesh::uv_sphere(1.0, 12, 6);
    let half = mesh.indices.len() / 6 * 3;
    let mut moved = HashMap::new();
    for k in half..mesh.indices.len() {
        let old = mesh.indices[k];
        let new = *moved.entry(old).or_insert_with(|| {
            let mut v = mesh.vertices[old as usize];
            v.uv[0] += 1.0;
            mesh.vertices.push(v);
            (mesh.vertices.len() - 1) as u32
        });
        mesh.indices[k] = new;
    }
    mesh.partition_tiles();
    let mut doc = Document::with_default_material();
    let paint = doc.add(None, None, "Paint", NodeKind::Paint);
    let tile = |seed: u8| {
        let blobs = [BlobKind::Base, BlobKind::Metal, BlobKind::Rough, BlobKind::Height, BlobKind::Emissive, BlobKind::Opacity]
            .map(|kind| TextureBlob { node: paint, kind, bytes: vec![seed; expected_len(SIZE, kind)] })
            .to_vec();
        let mut baked = HashMap::new();
        baked.insert(MeshMap::Thickness, BakedMap::new(2, 1, vec![seed as u16; 4]).unwrap());
        TileData { blobs, baked }
    };
    Project {
        mesh_name: "tiled".into(),
        mesh,
        sets: vec![SetData { texture_size: SIZE, document: doc, tiles: vec![tile(10), tile(20)] }],
        active: 0,
        udim: true,
        hidden_sets: Vec::new(),
        images: Vec::new(),
    }
}

#[test]
fn uv_tiles_round_trip_each_with_its_own_paint_and_bakes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("udim.opproj");
    let p = two_tile_project();
    assert_eq!(p.mesh.set_tiles(0).len(), 2);
    save(&path, &p).unwrap();
    let q = load(&path).unwrap();
    assert!(q.udim);
    assert_eq!(q.sets[0].tiles.len(), 2);
    for t in 0..2 {
        assert_eq!(q.sets[0].tiles[t].blobs, p.sets[0].tiles[t].blobs, "tile {t}");
        assert_eq!(q.sets[0].tiles[t].baked, p.sets[0].tiles[t].baked, "tile {t}");
    }
    assert_ne!(q.sets[0].tiles[0].blobs[0].bytes, q.sets[0].tiles[1].blobs[0].bytes, "the tiles hold different paint");
}

#[test]
fn embedded_texture_images_round_trip_and_hostile_ids_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("img.opproj");
    let mut p = sample();
    let id = "0123456789abcdef0123456789abcdef".to_string();
    p.images = vec![ImageData { id: id.clone(), name: "wood_BaseColor.png".into(), bytes: (0..=255u8).cycle().take(5000).collect() }];
    save(&path, &p).unwrap();
    let q = load(&path).unwrap();
    assert_eq!(q.images, p.images);
    // Ids that are not hashes could name paths: refused when saving...
    for bad in ["../../etc/passwd", "short", "0123456789ABCDEF0123456789ABCDEF"] {
        let mut evil = sample();
        evil.images = vec![ImageData { id: bad.into(), name: "x".into(), bytes: vec![1] }];
        assert!(save(&path, &evil).is_err(), "{bad}");
    }
    let mut twice = sample();
    twice.images = vec![p.images[0].clone(), p.images[0].clone()];
    assert!(save(&path, &twice).is_err(), "the same id twice");
    // ...and when loading a manifest that was edited by hand.
    save(&path, &p).unwrap();
    let mut zin = zip::ZipArchive::new(File::open(&path).unwrap()).unwrap();
    let mut value: serde_json::Value = serde_json::from_slice(&read_limited(&mut zin.by_name("manifest.json").unwrap(), 1 << 22, "m").unwrap()).unwrap();
    value["images"][0]["id"] = "../../x".into();
    let out = dir.path().join("evil.opproj");
    let mut zout = zip::ZipWriter::new(File::create(&out).unwrap());
    let opts = zip::write::SimpleFileOptions::default();
    zout.start_file("manifest.json", opts).unwrap();
    zout.write_all(&serde_json::to_vec(&value).unwrap()).unwrap();
    zout.start_file("mesh.bin", opts).unwrap();
    zout.write_all(&p.mesh.to_bytes()).unwrap();
    zout.finish().unwrap();
    assert!(load(&out).is_err(), "a manifest naming a path as an image id");
    // A project from before textures has none.
    assert!(load_without_hidden_field(&path).images.len() == 1, "images are kept when only `hidden` is absent");
}

#[test]
fn hidden_sets_are_remembered_and_stale_entries_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("h.opproj");
    let mut p = two_sets();
    p.hidden_sets = vec![1];
    save(&path, &p).unwrap();
    assert_eq!(load(&path).unwrap().hidden_sets, [1]);
    // A hand-edited list pointing at sets that do not exist is cleaned up on load.
    p.hidden_sets = vec![1, 7, 1, 0];
    save(&path, &p).unwrap();
    assert_eq!(load(&path).unwrap().hidden_sets, [0, 1]);
    assert!(load_without_hidden_field(&path).hidden_sets.is_empty(), "older files have no such field");
}

/// Rewrite a saved project's manifest without the `hidden` field, as an older build wrote it.
fn load_without_hidden_field(path: &Path) -> Project {
    let mut zin = zip::ZipArchive::new(File::open(path).unwrap()).unwrap();
    let mut value: serde_json::Value = serde_json::from_slice(&read_limited(&mut zin.by_name("manifest.json").unwrap(), 1 << 22, "m").unwrap()).unwrap();
    value.as_object_mut().unwrap().remove("hidden");
    let out = path.with_extension("old");
    let mut zout = zip::ZipWriter::new(File::create(&out).unwrap());
    let opts = zip::write::SimpleFileOptions::default();
    zout.start_file("manifest.json", opts).unwrap();
    zout.write_all(&serde_json::to_vec(&value).unwrap()).unwrap();
    for i in 0..zin.len() {
        let mut f = zin.by_index(i).unwrap();
        let name = f.name().unwrap().to_string();
        if name == "manifest.json" {
            continue;
        }
        let mut data = Vec::new();
        f.read_to_end(&mut data).unwrap();
        zout.start_file(name, opts).unwrap();
        zout.write_all(&data).unwrap();
    }
    zout.finish().unwrap();
    load(&out).unwrap()
}

#[test]
fn the_tile_count_must_match_the_uvs() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.opproj");
    let mut one = two_tile_project();
    one.sets[0].tiles.pop();
    assert!(save(&path, &one).unwrap_err().to_string().contains("tile"), "a missing tile");
    let mut extra = sample();
    let copy = extra.sets[0].tiles[0].clone();
    extra.sets[0].tiles.push(copy);
    assert!(save(&path, &extra).is_err(), "no extra tiles without UV tiles");
    let mut none = sample();
    none.sets[0].tiles.clear();
    assert!(save(&path, &none).is_err());
    let mut off = two_tile_project();
    off.udim = false; // two tiles stored but UV tiles not in use
    assert!(save(&path, &off).is_err());
}

/// A version 3 file keeps its paint at the set level; it loads as a single tile.
#[test]
fn version_3_files_load_as_one_tile_per_set() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v3.opproj");
    let p = sample();
    let s = &p.sets[0];
    let manifest = ManifestV3 {
        format: FORMAT_ID.into(),
        version: 3,
        mesh_name: "m".into(),
        active: 0,
        sets: vec![SetEntryV3 {
            texture_size: s.texture_size,
            document: s.document.clone(),
            blobs: s.tiles[0].blobs.iter().map(|b| BlobEntry { node: b.node, kind: b.kind }).collect(),
            bakes: Vec::new(),
        }],
    };
    let mut zip = zip::ZipWriter::new(File::create(&path).unwrap());
    let opts = zip::write::SimpleFileOptions::default();
    zip.start_file("manifest.json", opts).unwrap();
    zip.write_all(&serde_json::to_vec(&manifest).unwrap()).unwrap();
    zip.start_file("mesh.bin", opts).unwrap();
    zip.write_all(&p.mesh.to_bytes()).unwrap();
    for b in &s.tiles[0].blobs {
        zip.start_file(blob_path(Place::Set(0), b.node, b.kind), opts).unwrap();
        zip.write_all(&b.bytes).unwrap();
    }
    zip.finish().unwrap();
    let q = load(&path).unwrap();
    assert!(!q.udim);
    assert_eq!(q.sets[0].tiles.len(), 1);
    assert_eq!(q.sets[0].tiles[0].blobs, s.tiles[0].blobs);
}

#[test]
fn autosave_never_targets_the_project_itself() {
    let dir = Path::new("/data");
    let saved = autosave_path(Some(Path::new("/work/foo.opproj")), dir);
    assert_eq!(saved, Path::new("/work/foo.opproj.autosave"));
    assert_eq!(autosave_path(None, dir), Path::new("/data/untitled.opproj.autosave"));
}
