//! 3D viewport: renders the model into an offscreen target, then blits it into
//! the egui panel. egui's own pass has no depth buffer, hence the offscreen step.

use eframe::egui_wgpu::{self, wgpu, wgpu::util::DeviceExt};
use crate::paint::{MeshBuffers, PaintGpu, PaintOp, StampView};
use op_core::Document;
use op_mesh::{Mesh, Vertex};

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const UV_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Globals {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub light_dir: [f32; 4],
    pub base_color: [f32; 4],
    pub params: [f32; 4],
    /// Environment: rotation (radians), exposure scale, direct light intensity, preset.
    pub env: [f32; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    /// x: draw the HDR environment behind the model, y: how blurred it is (0..1), z: tone mapping
    /// (0 filmic, 1 Reinhard, 2 none), w: show see-through paint.
    pub bg: [f32; 4],
    /// Section plane: surfaces where `dot(position, xyz) > w` are cut away; all zero for no plane.
    pub clip: [f32; 4],
    /// The direction the camera looks along (matters for an orthographic camera, whose rays are parallel).
    pub forward: [f32; 4],
    /// Screen-space ambient occlusion: x strength (0 is off), y radius in pixels.
    pub ssao: [f32; 4],
}

/// How putting a picture on the GPU went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadOutcome {
    Full,
    /// The GPU was nearly full: the picture is kept at half its width and height.
    Reduced,
    /// There was no room for it.
    Failed,
}

struct Offscreen {
    size: [u32; 2],
    color: wgpu::Texture,
    depth_view: wgpu::TextureView,
    /// UV of the surface at each pixel, for smudge and clone (see `uvbuf.wgsl`).
    uv_view: wgpu::TextureView,
    uv_depth_view: wgpu::TextureView,
    blit_bind: wgpu::BindGroup,
}

fn preview_texture_desc(size: u32) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some("preview"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    }
}

fn make_preview_bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("preview_bind"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

/// GPU objects shared between frames; lives in egui's callback resources.
/// The paint stores of one texture set: one per UV tile (a single one unless UV tiles are in use).
/// Dereferences to the first tile, so code that only knows single-tile sets keeps working.
pub struct SetGpu {
    pub tiles: Vec<PaintGpu>,
    /// The index-buffer run (first index, count) of each tile's triangles.
    pub tile_ranges: Vec<(u32, u32)>,
}

impl std::ops::Deref for SetGpu {
    type Target = PaintGpu;
    fn deref(&self) -> &PaintGpu {
        &self.tiles[0]
    }
}

impl std::ops::DerefMut for SetGpu {
    fn deref_mut(&mut self) -> &mut PaintGpu {
        &mut self.tiles[0]
    }
}

/// 2D stamps are given in global UV space; a tile's store works in tile-local UVs.
fn ops_for_tile(ops: &[PaintOp], tile: op_mesh::Tile) -> std::borrow::Cow<'_, [PaintOp]> {
    if (tile.u == 0 && tile.v == 0) || !ops.iter().any(|o| matches!(o, PaintOp::Stamps2d { .. } | PaintOp::Erase { uv: true, .. })) {
        return std::borrow::Cow::Borrowed(ops);
    }
    let shifted = ops
        .iter()
        .map(|op| match op {
            PaintOp::Stamps2d { layer, target, stamps } => {
                let moved = stamps
                    .iter()
                    .map(|s| {
                        let mut s = *s;
                        s.brush[0] -= tile.u as f32;
                        s.brush[1] -= tile.v as f32;
                        s
                    })
                    .collect();
                PaintOp::Stamps2d { layer: *layer, target: *target, stamps: moved }
            }
            PaintOp::Erase { layer, stamps, uv: true } => {
                let moved = stamps
                    .iter()
                    .map(|s| {
                        let mut s = *s;
                        s.brush[0] -= tile.u as f32;
                        s.brush[1] -= tile.v as f32;
                        s
                    })
                    .collect();
                PaintOp::Erase { layer: *layer, stamps: moved, uv: true }
            }
            other => other.clone(),
        })
        .collect();
    std::borrow::Cow::Owned(shifted)
}

/// Apply one batch to the tiles of its set. `view` is the 3D camera state (a dummy when only the
/// 2D view is drawn, in which case `mesh_bufs` is `None` and 3D strokes are skipped).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_batch(
    sets: &mut [SetGpu],
    mesh_bufs: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    b: &SetBatch,
    view: &StampView<'_>,
) {
    let Some(set) = sets.get_mut(b.set) else { return };
    let ranges = set.tile_ranges.clone();
    for (ti, paint) in set.tiles.iter_mut().enumerate() {
        if b.tile.is_some_and(|t| t != ti) {
            continue;
        }
        let (first_index, index_count) = ranges.get(ti).copied().unwrap_or((0, 0));
        let mesh = mesh_bufs.map(|(vertices, indices)| MeshBuffers { vertices, indices, first_index, index_count });
        let ops = ops_for_tile(&b.ops, paint.tile);
        paint.apply(device, queue, encoder, &b.doc, &ops, mesh, view);
    }
}

pub struct ViewportGpu {
    pbr: wgpu::RenderPipeline,
    wire_pipeline: wgpu::RenderPipeline,
    ssao_pipeline: wgpu::RenderPipeline,
    ssao_depth_layout: wgpu::BindGroupLayout,
    bg_pipeline: wgpu::RenderPipeline,
    /// An HDR environment is loaded (so there is something to draw behind the model).
    env_loaded: bool,
    /// Every edge of the mesh once, as a line list over the vertex buffer, and its index count.
    /// The edges of each tile of each set as line lists over the vertex buffer, built when first wanted.
    wire_edges: Vec<Vec<Option<(wgpu::Buffer, u32)>>>,
    /// The mesh changed since the edge lists were built.
    wire_dirty: bool,
    /// Draw the edges over the model.
    pub show_wire: bool,
    /// Show this layer's mask on the model instead of the shaded surface (light_dir.w = 20).
    pub mask_view: Option<u64>,
    /// Draw the UV buffer each frame (only smudge and clone read it).
    pub uv_buffer: bool,
    /// Paint reaches hidden surfaces / back faces.
    pub paint_through: [bool; 2],
    /// The HDR environment the shader reflects when the lighting preset asks for it.
    env: crate::envmap::EnvGpu,
    uv_pipeline: wgpu::RenderPipeline,
    /// A 1x1 "nothing drawn" UV buffer for when the 3D view is not drawn.
    pub(crate) dummy_uv: wgpu::Texture,
    blit: wgpu::RenderPipeline,
    blit_fxaa: wgpu::RenderPipeline,
    /// The format the final picture is drawn in (the window's).
    target_format: wgpu::TextureFormat,
    /// Smooth the edges of the finished picture (FXAA).
    pub fxaa: bool,
    blit_layout: wgpu::BindGroupLayout,
    /// Final-picture effects: vignette, grain, bloom, sharpen (each 0..1).
    pub post: [f32; 4],
    post_buf: wgpu::Buffer,
    sampler: wgpu::Sampler,
    globals_buf: wgpu::Buffer,
    globals_bind: wgpu::BindGroup,
    pub(crate) vbuf: Option<wgpu::Buffer>,
    ibuf: Option<wgpu::Buffer>,
    index_count: u32,
    /// Draw ranges (first index, index count) of each texture set, in set order.
    pub(crate) ranges: Vec<(u32, u32)>,
    /// A copy of the globals with the baked-map preview switched off, for sets that are not being viewed.
    plain_buf: wgpu::Buffer,
    plain_bind: wgpu::BindGroup,
    offscreen: Option<Offscreen>,
    /// One paint store per texture set.
    pub sets: Vec<SetGpu>,
    /// The set being edited and previewed.
    pub active: usize,
    /// Texture sets left out of the 3D view (indexed by set; missing entries are shown).
    pub hidden: Vec<bool>,
    /// Batches waiting for the next rendered frame (set up by the app outside of frames).
    pub(crate) queued: Vec<SetBatch>,
    thumbnailer: crate::thumbs::Thumbnailer,
    pub(crate) uv: crate::uvview::UvGpu,
    /// Textures that fill layers read, shared by every paint store.
    pub(crate) images: crate::images::SharedImages,
    /// CPU copy of the mesh indices, for building the UV wireframe of a set.
    pub(crate) cpu_indices: Vec<u32>,
    /// A 1x1 depth texture for applying paint when the 3D view is not drawn.
    pub(crate) dummy_depth: wgpu::Texture,
    preview_layout: wgpu::BindGroupLayout,
    preview_sampler: wgpu::Sampler,
    /// The neutral preview (a white texel), shown for everything that has no baked map to show.
    preview_bind: wgpu::BindGroup,
    /// Baked-map previews of the active set, one per tile.
    preview_tiles: Vec<wgpu::BindGroup>,
}

impl ViewportGpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let globals_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals_bind"),
            layout: &globals_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals_buf.as_entire_binding() }],
        });

        let images = crate::images::SharedImages::default();
        let mut paint = PaintGpu::new(device, crate::paint::DEFAULT_TEXTURE_SIZE);
        paint.set_images(images.clone());
        let paint_layout = paint.material_layout.clone();
        let plain_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals_plain"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let plain_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals_plain_bind"),
            layout: &globals_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: plain_buf.as_entire_binding() }],
        });
        let preview_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("preview_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let preview_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            ..Default::default()
        });
        // Until a map is chosen the preview is a 1x1 white texel (also what AO mode multiplies by).
        let white_view = device
            .create_texture_with_data(
                queue,
                &preview_texture_desc(1),
                wgpu::util::TextureDataOrder::LayerMajor,
                &[255, 255, 255, 255],
            )
            .create_view(&Default::default());
        let preview_bind = make_preview_bind(device, &preview_layout, &white_view, &preview_sampler);
        let env = crate::envmap::EnvGpu::new(device, queue);
        let pbr_shader = device.create_shader_module(wgpu::include_wgsl!("shaders/pbr.wgsl"));
        let pbr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pbr_pl"),
            bind_group_layouts: &[Some(&globals_layout), Some(&paint.material_layout), Some(&preview_layout), Some(&env.layout)],
            immediate_size: 0,
        });
        let attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
        let pbr = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pbr"),
            layout: Some(&pbr_pl),
            vertex: wgpu::VertexState {
                module: &pbr_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attrs,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &pbr_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(COLOR_FORMAT.into())],
            }),
            // Back faces are dropped in the shader so a section plane can show the inside.
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let bg_shader = device.create_shader_module(wgpu::include_wgsl!("shaders/envbg.wgsl"));
        let bg_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("envbg_pl"),
            bind_group_layouts: &[Some(&globals_layout), Some(&env.layout)],
            immediate_size: 0,
        });
        let bg_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("envbg"),
            layout: Some(&bg_pl),
            vertex: wgpu::VertexState { module: &bg_shader, entry_point: Some("vs_main"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &bg_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(COLOR_FORMAT.into())],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao_depth_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let ssao_shader = device.create_shader_module(wgpu::include_wgsl!("shaders/ssao.wgsl"));
        let ssao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ssao_pl"),
            bind_group_layouts: &[Some(&globals_layout), Some(&depth_layout)],
            immediate_size: 0,
        });
        // Multiply the finished picture by the occlusion: dst = src * dst.
        let multiply = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Dst, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add };
        let ssao_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ssao"),
            layout: Some(&ssao_pl),
            vertex: wgpu::VertexState { module: &ssao_shader, entry_point: Some("vs_main"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &ssao_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: Some(wgpu::BlendState { color: multiply, alpha: wgpu::BlendComponent::REPLACE }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let wire_shader = device.create_shader_module(wgpu::include_wgsl!("shaders/wire3d.wgsl"));
        let wire_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wire3d_pl"),
            bind_group_layouts: &[Some(&globals_layout), Some(&paint.material_layout)],
            immediate_size: 0,
        });
        let wire_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wire3d"),
            layout: Some(&wire_pl),
            vertex: wgpu::VertexState {
                module: &wire_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attrs,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &wire_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::LineList, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let uv_shader = device.create_shader_module(wgpu::include_wgsl!("shaders/uvbuf.wgsl"));
        let uv_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("uvbuf_pl"),
            bind_group_layouts: &[Some(&globals_layout), Some(&paint.material_layout)],
            immediate_size: 0,
        });
        let uv_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("uvbuf"),
            layout: Some(&uv_pl),
            vertex: wgpu::VertexState {
                module: &uv_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attrs,
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &uv_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(UV_FORMAT.into())],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let dummy_uv = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dummy_uv"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: UV_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let post_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("post_params"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let blit_shader = device.create_shader_module(wgpu::include_wgsl!("shaders/blit.wgsl"));
        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit_pl"),
            bind_group_layouts: &[Some(&blit_layout)],
            immediate_size: 0,
        });
        let blit = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(target_format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let blit_fxaa = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit_fxaa"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState { module: &blit_shader, entry_point: Some("vs_main"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_fxaa"),
                compilation_options: Default::default(),
                targets: &[Some(target_format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            pbr,
            wire_pipeline,
            ssao_pipeline,
            ssao_depth_layout: depth_layout,
            bg_pipeline,
            env_loaded: false,
            wire_edges: Vec::new(),
            wire_dirty: true,
            show_wire: false,
            mask_view: None,
            uv_buffer: true,
            paint_through: [false; 2],
            env,
            uv_pipeline,
            dummy_uv,
            blit,
            blit_fxaa,
            target_format,
            fxaa: false,
            blit_layout,
            post: [0.0; 4],
            post_buf,
            sampler,
            globals_buf,
            globals_bind,
            vbuf: None,
            ibuf: None,
            index_count: 0,
            ranges: Vec::new(),
            plain_buf,
            plain_bind,
            offscreen: None,
            sets: vec![SetGpu { tiles: vec![paint], tile_ranges: vec![(0, 0)] }],
            active: 0,
            hidden: Vec::new(),
            queued: Vec::new(),
            thumbnailer: crate::thumbs::Thumbnailer::new(device),
            uv: crate::uvview::UvGpu::new(device, target_format, &paint_layout),
            images,
            cpu_indices: Vec::new(),
            dummy_depth: device.create_texture(&wgpu::TextureDescriptor {
                label: Some("dummy_depth"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            }),
            preview_layout,
            preview_sampler,
            preview_bind,
            preview_tiles: Vec::new(),
        }
    }

    fn preview_bind_for(&self, device: &wgpu::Device, queue: &wgpu::Queue, image: Option<(u32, &[u8])>) -> wgpu::BindGroup {
        let tex = match image {
            Some((size, rgba8)) if rgba8.len() == (size * size * 4) as usize => device.create_texture_with_data(
                queue,
                &preview_texture_desc(size),
                wgpu::util::TextureDataOrder::LayerMajor,
                rgba8,
            ),
            _ => device.create_texture_with_data(
                queue,
                &preview_texture_desc(1),
                wgpu::util::TextureDataOrder::LayerMajor,
                &[255, 255, 255, 255],
            ),
        };
        make_preview_bind(device, &self.preview_layout, &tex.create_view(&Default::default()), &self.preview_sampler)
    }

    /// Show `rgba8` (a `size` x `size` image) on the model, or go back to the neutral preview.
    #[cfg(test)]
    pub fn set_preview(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, image: Option<(u32, &[u8])>) {
        self.set_previews(device, queue, &[image]);
    }

    /// Baked-map previews of the active set, one per tile (tiles beyond the list show nothing).
    pub fn set_previews(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, images: &[Option<(u32, &[u8])>]) {
        let binds: Vec<_> = images.iter().map(|img| self.preview_bind_for(device, queue, *img)).collect();
        self.preview_bind = self.preview_bind_for(device, queue, None);
        self.preview_tiles = binds;
    }

    #[cfg(test)]
    pub fn set_mesh(&mut self, device: &wgpu::Device, mesh: &Mesh) {
        self.set_mesh_tiles(device, mesh, false);
    }

    /// Upload a mesh. With `udim` each texture set gets one paint store per UV tile it occupies and
    /// `mesh` must have been through `partition_tiles`; without it each set is a single tile.
    pub fn set_mesh_tiles(&mut self, device: &wgpu::Device, mesh: &Mesh, udim: bool) {
        self.vbuf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh_vertices"),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        }));
        self.ibuf = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh_indices"),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        }));
        self.index_count = mesh.indices.len() as u32;
        self.cpu_indices = mesh.indices.clone();
        self.wire_dirty = true;
        self.uv.generation += 1;
        self.ranges = mesh.set_ranges().iter().map(|s| (s.first_index, s.index_count)).collect();
        let layout = mesh.unit_ranges(udim);
        // Keep the stores that are still wanted (a store is identified by its position), add the
        // missing ones at the placeholder size (a `Reset`/`Load` op gives the real size; starting small keeps a many-set model
        // from exhausting VRAM first) and drop the rest.
        let mut old: Vec<Vec<PaintGpu>> = std::mem::take(&mut self.sets).into_iter().map(|s| s.tiles).collect();
        old.reverse();
        for set in 0..self.ranges.len() {
            let wanted: Vec<_> = layout.iter().filter(|r| r.set == set).collect();
            let mut have = old.pop().unwrap_or_default();
            have.reverse();
            let mut tiles = Vec::new();
            for r in &wanted {
                let mut paint = have.pop().unwrap_or_else(|| PaintGpu::new(device, crate::sets::PLACEHOLDER_SIZE));
                paint.set_images(self.images.clone());
                paint.set_tile(device, r.tile);
                tiles.push(paint);
            }
            self.sets.push(SetGpu { tile_ranges: wanted.iter().map(|r| (r.first_index, r.index_count)).collect(), tiles });
        }
        self.active = self.active.min(self.sets.len().saturating_sub(1));
        self.preview_tiles.clear();
    }

    /// 32x32 previews of the wanted layer textures of `set`: `(node, is_mask)` -> RGBA8 bytes.
    pub fn thumbnails(&self, device: &wgpu::Device, queue: &wgpu::Queue, set: usize, wanted: &[(u64, bool)]) -> Vec<((u64, bool), Vec<u8>)> {
        let Some(paint) = self.sets.get(set) else { return Vec::new() };
        wanted
            .iter()
            .filter_map(|&(node, mask)| {
                let g = paint.store.get(&node)?;
                let tex = if mask { g.mask.as_ref()? } else { &g.content.as_ref()?.base };
                Some(((node, mask), self.thumbnailer.render(device, queue, tex, mask)))
            })
            .collect()
    }

    /// Reallocate one set's paint store at `size` and composite `doc` immediately.
    pub fn rebuild_set(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, set: usize, doc: &Document, size: u32) {
        if let Some(s) = self.sets.get_mut(set) {
            for p in &mut s.tiles {
                p.rebuild(device, queue, doc, size);
            }
        }
    }

    /// Shrink a set to a `preview`-sized picture of its composited look (see `PaintGpu::freeze`).
    pub fn freeze_set(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, set: usize, doc: &Document, preview: u32) {
        if let Some(s) = self.sets.get_mut(set) {
            for p in &mut s.tiles {
                p.freeze(device, queue, doc, preview);
            }
        }
    }

    /// Build the edge lists the wireframe overlay draws: every edge once per tile of each set.
    fn build_wire_edges(&mut self, device: &wgpu::Device) {
        self.wire_edges = self
            .sets
            .iter()
            .map(|unit| {
                unit.tile_ranges
                    .iter()
                    .map(|&(first, count)| {
                        let end = ((first + count) as usize).min(self.cpu_indices.len());
                        let tris = &self.cpu_indices[(first as usize).min(end)..end];
                        let mut seen = std::collections::HashSet::new();
                        let mut edges: Vec<u32> = Vec::new();
                        for t in tris.as_chunks::<3>().0 {
                            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                                if seen.insert((a.min(b), a.max(b))) {
                                    edges.extend([a, b]);
                                }
                            }
                        }
                        (!edges.is_empty()).then(|| {
                            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("mesh_edges"),
                                contents: bytemuck::cast_slice(&edges),
                                usage: wgpu::BufferUsages::INDEX,
                            });
                            (buf, edges.len() as u32)
                        })
                    })
                    .collect()
            })
            .collect();
        self.wire_dirty = false;
    }

    /// Make `image` available to fill layers under `id`. Uploading the same id again keeps the first.
    /// A GPU that is out of memory gets a half-size copy, or none (see [`UploadOutcome`]).
    pub fn upload_image(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, id: &str, image: &op_image::Decoded) -> UploadOutcome {
        let mut lib = self.images.lock().expect("image library lock");
        if lib.contains(id) {
            return UploadOutcome::Full;
        }
        let (gpu, outcome) = match crate::images::upload_image(device, queue, image) {
            crate::images::Upload::Full(g) => (Some(g), UploadOutcome::Full),
            crate::images::Upload::Reduced(g) => (Some(g), UploadOutcome::Reduced),
            crate::images::Upload::Failed => (None, UploadOutcome::Failed),
        };
        match gpu {
            Some(g) => lib.insert(id, g),
            None => lib.mark_failed(id),
        }
        drop(lib);
        // Layers that were composited without it must be composited again.
        for set in &mut self.sets {
            for tile in &mut set.tiles {
                tile.invalidate();
            }
        }
        outcome
    }

    /// Use `image` as the HDR environment (or drop it with `None`).
    pub fn set_environment(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, image: Option<&op_image::hdr::HdrImage>) {
        self.env.set(device, queue, image);
        self.env_loaded = image.is_some();
    }

    /// Set the pictures brush strokes read (stamp alpha and stencil).
    pub fn set_brush_pictures(&mut self, pictures: crate::images::BrushPictures) {
        self.images.lock().expect("image library lock").brush = pictures;
    }

    pub fn keep_images(&self, keep: &std::collections::HashSet<String>) {
        self.images.lock().expect("image library lock").retain(keep);
    }

    pub fn has_image(&self, id: &str) -> bool {
        self.images.lock().expect("image library lock").contains(id)
    }

    /// True if the GPU had no room for this picture when it was last tried.
    pub fn image_failed(&self, id: &str) -> bool {
        self.images.lock().expect("image library lock").has_failed(id)
    }

    /// Hold `batch` until the next frame is rendered; queued batches run before that frame's own.
    pub fn enqueue(&mut self, batch: SetBatch) {
        self.queued.push(batch);
    }

    /// Roughly how much GPU memory the texture sets hold (see `PaintGpu::memory_bytes`).
    pub fn memory_bytes(&self) -> u64 {
        self.sets.iter().flat_map(|s| s.tiles.iter()).map(PaintGpu::memory_bytes).sum()
    }

    /// Run the queued batches now, outside a frame, for a read-back that must see them.
    pub fn flush_queue(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let Some(off) = self.offscreen.as_ref().filter(|_| !self.queued.is_empty()) else { return };
        let view = StampView {
            view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0; 4],
            forward: [0.0, 0.0, 1.0, 0.0],
            size_px: off.size,
            near_far: [0.1, 100.0],
            depth: &off.depth_view,
            uv: &off.uv_view,
            through: [false; 2],
            clip: [0.0; 4],
        };
        let bufs = match (&self.vbuf, &self.ibuf) {
            (Some(v), Some(i)) => Some((v, i)),
            _ => None,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        for b in &self.queued {
            apply_batch(&mut self.sets, bufs, device, queue, &mut encoder, b, &view);
        }
        queue.submit([encoder.finish()]);
        self.queued.clear();
    }

    /// Forget queued batches (they belong to a mesh that was replaced).
    pub fn clear_queue(&mut self) {
        self.queued.clear();
    }

    /// The paint store of the set being edited.
    #[cfg(test)]
    pub fn paint(&self) -> &PaintGpu {
        &self.sets[self.active]
    }

    fn ensure_offscreen(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        if self.offscreen.as_ref().is_some_and(|o| o.size == size) {
            return;
        }
        let extent = wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 };
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_color"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            // COPY_SRC lets tests and screenshots read the rendered frame back.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let uv = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_uv"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: UV_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let uv_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_uv_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color.create_view(&Default::default());
        let blit_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit_bind"),
            layout: &self.blit_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&color_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: self.post_buf.as_entire_binding() },
            ],
        });
        self.offscreen =
            Some(Offscreen {
                size,
                color,
                depth_view: depth.create_view(&Default::default()),
                uv_view: uv.create_view(&Default::default()),
                uv_depth_view: uv_depth.create_view(&Default::default()),
                blit_bind,
            });
    }


    /// Single-set convenience used by tests: apply `ops` to set 0 and draw.
    #[cfg(test)]
    pub fn render(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, globals: &Globals, size: [u32; 2], doc: &Document, ops: &[PaintOp]) {
        let batch = [SetBatch { tile: None, set: 0, doc: doc.clone(), ops: ops.to_vec() }];
        self.render_sets(device, queue, encoder, globals, size, &batch);
    }

    /// Apply each batch to its set's paint store, then draw every set with its own material.
    pub fn render_sets(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, globals: &Globals, size: [u32; 2], batches: &[SetBatch]) {
        self.ensure_offscreen(device, size);
        if self.show_wire && self.wire_dirty {
            self.build_wire_edges(device);
        }
        queue.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(globals));
        let mut plain = *globals;
        plain.light_dir[3] = 0.0;
        queue.write_buffer(&self.plain_buf, 0, bytemuck::bytes_of(&plain));
        let off = self.offscreen.as_ref().unwrap();

        // Paint first, using last frame's depth (the camera is static while painting),
        // so this frame's scene pass already shows the new strokes.
        let depth = off.depth_view.clone();
        let queued = std::mem::take(&mut self.queued);
        let view = StampView {
            view_proj: globals.view_proj,
            camera_pos: globals.camera_pos,
            forward: globals.forward,
            size_px: size,
            near_far: [globals.params[2], globals.params[3]],
            depth: &depth,
            uv: &off.uv_view,
            through: self.paint_through,
            clip: globals.clip,
        };
        let bufs = match (&self.vbuf, &self.ibuf) {
            (Some(v), Some(i)) => Some((v, i)),
            _ => None,
        };
        for set in &mut self.sets {
            for tile in &mut set.tiles {
                tile.pump_history(device, encoder);
            }
        }
        for b in queued.iter().chain(batches) {
            apply_batch(&mut self.sets, bufs, device, queue, encoder, b, &view);
        }

        for set in &mut self.sets {
            for tile in &mut set.tiles {
                tile.release_idle();
            }
        }
        let off = self.offscreen.as_ref().unwrap();
        let color_view = off.color.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("viewport_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.09, g: 0.09, b: 0.10, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &off.depth_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        // The environment behind the model, when asked for and when it is the lighting in use.
        if self.env_loaded && globals.bg[0] > 0.5 && globals.env[3] as u32 == 4 {
            pass.set_pipeline(&self.bg_pipeline);
            pass.set_bind_group(0, &self.globals_bind, &[]);
            pass.set_bind_group(1, &self.env.bind, &[]);
            pass.draw(0..3, 0..1);
        }
        // The mask being viewed, as the "preview" picture of each tile of the active set.
        let mask_binds: Vec<Option<wgpu::BindGroup>> = match (self.mask_view, self.sets.get(self.active)) {
            (Some(node), Some(unit)) => unit
                .tiles
                .iter()
                .map(|paint| {
                    let mask = paint.store.get(&node)?.mask.as_ref()?;
                    Some(make_preview_bind(device, &self.preview_layout, &mask.create_view(&Default::default()), &self.preview_sampler))
                })
                .collect(),
            _ => Vec::new(),
        };
        if let (Some(v), Some(i)) = (&self.vbuf, &self.ibuf) {
            pass.set_pipeline(&self.pbr);
            pass.set_vertex_buffer(0, v.slice(..));
            pass.set_index_buffer(i.slice(..), wgpu::IndexFormat::Uint32);
            for (set, unit) in self.sets.iter().enumerate() {
                if self.hidden.get(set).copied().unwrap_or(false) {
                    continue;
                }
                // The baked-map preview belongs to the set being edited; the others are shaded normally.
                let globals = if set == self.active { &self.globals_bind } else { &self.plain_bind };
                pass.set_bind_group(0, globals, &[]);
                for (ti, paint) in unit.tiles.iter().enumerate() {
                    let Some(&(first, count)) = unit.tile_ranges.get(ti) else { continue };
                    if count == 0 {
                        continue;
                    }
                    let preview = if set == self.active {
                        mask_binds.get(ti).and_then(Option::as_ref).or_else(|| self.preview_tiles.get(ti)).unwrap_or(&self.preview_bind)
                    } else {
                        &self.preview_bind
                    };
                    pass.set_bind_group(1, paint.material_bind(), &[]);
                    pass.set_bind_group(2, preview, &[]);
                    pass.set_bind_group(3, &self.env.bind, &[]);
                    pass.draw_indexed(first..first + count, 0, 0..1);
                }
            }
        }
        if let (true, Some(v)) = (self.show_wire, &self.vbuf) {
            pass.set_pipeline(&self.wire_pipeline);
            pass.set_bind_group(0, &self.globals_bind, &[]);
            pass.set_vertex_buffer(0, v.slice(..));
            for (set, unit) in self.sets.iter().enumerate() {
                if self.hidden.get(set).copied().unwrap_or(false) {
                    continue;
                }
                for (ti, paint) in unit.tiles.iter().enumerate() {
                    let Some(Some((edges, count))) = self.wire_edges.get(set).and_then(|t| t.get(ti)) else { continue };
                    pass.set_bind_group(1, paint.material_bind(), &[]);
                    pass.set_index_buffer(edges.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..*count, 0, 0..1);
                }
            }
        }
        drop(pass);

        // Screen-space ambient occlusion multiplies the finished picture.
        if globals.ssao[0] > 0.0 {
            let depth_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssao_depth_bind"),
                layout: &self.ssao_depth_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&off.depth_view) }],
            });
            let mut ao_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssao_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            ao_pass.set_pipeline(&self.ssao_pipeline);
            ao_pass.set_bind_group(0, &self.globals_bind, &[]);
            ao_pass.set_bind_group(1, &depth_bind, &[]);
            ao_pass.draw(0..3, 0..1);
        }

        // The UV buffer, for the next frame's smudge and clone stamps.
        if !self.uv_buffer {
            return;
        }
        let mut uv_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("uvbuf_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &off.uv_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: -1.0, g: -1.0, b: 0.0, a: 0.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &off.uv_depth_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let (Some(v), Some(i)) = (&self.vbuf, &self.ibuf) {
            uv_pass.set_pipeline(&self.uv_pipeline);
            uv_pass.set_bind_group(0, &self.globals_bind, &[]);
            uv_pass.set_vertex_buffer(0, v.slice(..));
            uv_pass.set_index_buffer(i.slice(..), wgpu::IndexFormat::Uint32);
            for (set, unit) in self.sets.iter().enumerate() {
                if self.hidden.get(set).copied().unwrap_or(false) {
                    continue;
                }
                for (ti, paint) in unit.tiles.iter().enumerate() {
                    let Some(&(first, count)) = unit.tile_ranges.get(ti) else { continue };
                    if count > 0 {
                        uv_pass.set_bind_group(1, paint.material_bind(), &[]);
                        uv_pass.draw_indexed(first..first + count, 0, 0..1);
                    }
                }
            }
        }
    }
}

/// Paint operations for one texture set, with that set's document as of when they were issued.
#[derive(Clone)]
pub struct SetBatch {
    pub set: usize,
    /// Only this tile of the set (`None`: every tile).
    pub tile: Option<usize>,
    pub doc: Document,
    pub ops: Vec<PaintOp>,
}

/// Per-frame paint callback handed to egui.
pub struct ViewportCallback {
    pub globals: Globals,
    pub size_px: [u32; 2],
    pub batches: Vec<SetBatch>,
    /// The set shown with the baked-map preview.
    pub active: usize,
    pub hidden: Vec<bool>,
    /// Draw the mesh edges over the model.
    pub wireframe: bool,
    /// Smooth the edges of the picture.
    pub fxaa: bool,
    /// Vignette, grain, bloom and sharpen amounts.
    pub post: [f32; 4],
    /// Show this layer's mask on the model.
    pub mask_view: Option<u64>,
    /// Keep the UV buffer up to date (smudge and clone need it).
    pub uv_buffer: bool,
    /// Paint reaches hidden surfaces / back faces.
    pub paint_through: [bool; 2],
}

impl egui_wgpu::CallbackTrait for ViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(gpu) = resources.get_mut::<ViewportGpu>() {
            gpu.active = self.active.min(gpu.sets.len().saturating_sub(1));
            gpu.hidden = self.hidden.clone();
            gpu.show_wire = self.wireframe;
            gpu.mask_view = self.mask_view;
            gpu.uv_buffer = self.uv_buffer;
            gpu.fxaa = self.fxaa;
            gpu.post = self.post;
            queue.write_buffer(&gpu.post_buf, 0, bytemuck::cast_slice(&self.post));
            gpu.paint_through = self.paint_through;
            gpu.render_sets(device, queue, encoder, &self.globals, self.size_px, &self.batches);
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(gpu) = resources.get::<ViewportGpu>() else { return };
        gpu.blit_into(pass);
    }
}

impl ViewportGpu {
    /// The last 3D frame as RGBA8 pixels (top row first) with its size, or `None` before the first frame.
    pub fn screenshot(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<(u32, u32, Vec<u8>)> {
        let off = self.offscreen.as_ref()?;
        let [w, h] = off.size;
        // With anti-aliasing on, run the same final pass the screen gets, so the file matches what is seen.
        let plain_rgba = matches!(self.target_format, wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm);
        if (self.fxaa || self.post.iter().any(|p| *p > 0.0)) && plain_rgba {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("screenshot"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("screenshot_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                self.blit_into(&mut pass);
            }
            queue.submit([enc.finish()]);
            let mut px = crate::gpu_io::read_texture_rect(device, queue, &tex, w, h, 4);
            if self.target_format == wgpu::TextureFormat::Bgra8Unorm {
                for p in px.as_chunks_mut::<4>().0 {
                    p.swap(0, 2);
                }
            }
            return Some((w, h, px));
        }
        Some((w, h, crate::gpu_io::read_texture_rect(device, queue, &off.color, w, h, 4)))
    }

    /// Copy the finished frame into `pass`, smoothed if FXAA is on.
    fn blit_into(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(off) = &self.offscreen else { return };
        pass.set_pipeline(if self.fxaa || self.post.iter().any(|p| *p > 0.0) { &self.blit_fxaa } else { &self.blit });
        pass.set_bind_group(0, &off.blit_bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests;
