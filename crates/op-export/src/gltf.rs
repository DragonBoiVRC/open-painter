//! A textured glTF 2.0 model beside the exported textures: `<name>.gltf` and `<name>.bin`, one
//! material per texture set. It refers to the texture files rather than embedding them.

use crate::ExportError;
use op_mesh::Mesh;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The files the glTF preset wrote for one texture set (an index into `mesh.set_ranges()`).
pub struct GltfSet {
    pub set: usize,
    pub files: Vec<PathBuf>,
}

/// A file name as a relative URI.
fn uri(name: &str) -> String {
    name.bytes()
        .map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect()
}

pub fn write_gltf(dir: &Path, name: &str, mesh: &Mesh, sets: &[GltfSet]) -> Result<[PathBuf; 2], ExportError> {
    let n = mesh.vertices.len();
    let mut bin: Vec<u8> = Vec::new();
    for v in &mesh.vertices {
        v.position.iter().for_each(|x| bin.extend(x.to_le_bytes()));
    }
    for v in &mesh.vertices {
        v.normal.iter().for_each(|x| bin.extend(x.to_le_bytes()));
    }
    for v in &mesh.vertices {
        v.uv.iter().for_each(|x| bin.extend(x.to_le_bytes()));
    }
    let index_start = bin.len();
    mesh.indices.iter().for_each(|i| bin.extend(i.to_le_bytes()));

    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for v in &mesh.vertices {
        for k in 0..3 {
            (lo[k], hi[k]) = (lo[k].min(v.position[k]), hi[k].max(v.position[k]));
        }
    }
    if n == 0 {
        return Err(ExportError::Data("the model has no vertices".into()));
    }
    let view = |offset: usize, length: usize, target: u32| json!({"buffer": 0, "byteOffset": offset, "byteLength": length, "target": target});
    let mut views = vec![view(0, n * 12, 34962), view(n * 12, n * 12, 34962), view(n * 24, n * 8, 34962)];
    let mut accessors = vec![
        json!({"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3", "min": lo, "max": hi}),
        json!({"bufferView": 1, "componentType": 5126, "count": n, "type": "VEC3"}),
        json!({"bufferView": 2, "componentType": 5126, "count": n, "type": "VEC2"}),
    ];

    let ranges = mesh.set_ranges();
    let (mut primitives, mut materials, mut images) = (Vec::new(), Vec::new(), Vec::new());
    for (i, range) in ranges.iter().enumerate().filter(|(_, r)| r.index_count > 0) {
        views.push(view(index_start + range.first_index as usize * 4, range.index_count as usize * 4, 34963));
        accessors.push(json!({"bufferView": views.len() - 1, "componentType": 5125, "count": range.index_count, "type": "SCALAR"}));
        let mut material = json!({"name": range.name, "pbrMetallicRoughness": {}});
        for file in sets.iter().filter(|s| s.set == i).flat_map(|s| &s.files) {
            let Some(rel) = file.strip_prefix(dir).unwrap_or(file).to_str().map(|r| r.replace('\\', "/")) else { continue };
            let Some(file) = file.file_name().and_then(|f| f.to_str()) else { continue };
            let mut texture = |m: &mut Value| {
                images.push(json!({"uri": rel.split('/').map(uri).collect::<Vec<_>>().join("/")}));
                *m = json!({"index": images.len() - 1});
            };
            if file.contains("_BaseColor") {
                texture(&mut material["pbrMetallicRoughness"]["baseColorTexture"]);
            } else if file.contains("_MetallicRoughness") {
                texture(&mut material["pbrMetallicRoughness"]["metallicRoughnessTexture"]);
                // Red of the same picture is ambient occlusion.
                material["occlusionTexture"] = material["pbrMetallicRoughness"]["metallicRoughnessTexture"].clone();
            } else if file.contains("_Normal") {
                texture(&mut material["normalTexture"]);
            } else if file.contains("_Emissive") {
                texture(&mut material["emissiveTexture"]);
                material["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
            }
        }
        materials.push(material);
        primitives.push(json!({"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": accessors.len() - 1, "material": materials.len() - 1}));
    }

    let stem: String = name.chars().map(|c| if c.is_alphanumeric() || "-_ .".contains(c) { c } else { '_' }).collect();
    let stem = stem.trim().trim_start_matches('.');
    let stem = if stem.is_empty() { "model" } else { stem };
    let (gltf_path, bin_path) = (dir.join(format!("{stem}.gltf")), dir.join(format!("{stem}.bin")));
    let textures: Vec<Value> = (0..images.len()).map(|i| json!({"source": i})).collect();
    let mut doc = json!({
        "asset": {"version": "2.0", "generator": "open-painter"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": stem}],
        "meshes": [{"primitives": primitives}],
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"uri": uri(&format!("{stem}.bin")), "byteLength": bin.len()}],
    });
    // glTF does not allow empty arrays.
    if !images.is_empty() {
        doc["images"] = json!(images);
        doc["textures"] = json!(textures);
    }
    let write = |path: &Path, bytes: &[u8]| std::fs::write(path, bytes).map_err(|e| ExportError::Data(format!("{}: {e}", path.display())));
    write(&bin_path, &bin)?;
    write(&gltf_path, serde_json::to_string_pretty(&doc).map_err(|e| ExportError::Data(e.to_string()))?.as_bytes())?;
    Ok([gltf_path, bin_path])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_written_model_loads_back_with_its_textures_named() {
        let dir = tempfile::tempdir().unwrap();
        let mesh = Mesh::uv_sphere(1.0, 16, 8);
        std::fs::create_dir(dir.path().join("mat")).unwrap();
        image::RgbImage::new(2, 2).save(dir.path().join("mat/my model_BaseColor.png")).unwrap();
        let sets = [GltfSet { set: 0, files: vec![dir.path().join("mat/my model_BaseColor.png")] }];
        let [gltf, _] = write_gltf(dir.path(), "my model", &mesh, &sets).unwrap();
        let text = std::fs::read_to_string(&gltf).unwrap();
        assert!(text.contains("mat/my%20model_BaseColor.png") && text.contains("baseColorTexture"));
        let back = Mesh::load_gltf(&gltf).unwrap();
        assert_eq!(back.indices.len(), mesh.indices.len());
        assert_eq!(back.set_ranges().len(), 1);
    }
}
