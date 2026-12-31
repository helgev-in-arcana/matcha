//! Ordered mesh and mask composition. This module sees resolved GPU resources,
//! not content IDs, source callbacks, cache policies or submission ownership.
pub(crate) mod plan;

use render_interface::*;
use std::{collections::HashMap, ops::Range};

use plan::DrawPlan;

use crate::PlainRendererConfig;
use crate::resources::{Image, Mesh, extent, make_image};
use wgpu::util::DeviceExt;
pub(crate) const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub(crate) const COVERAGE: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
pub(crate) const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
// Draw flag shared with compositor.wgsl. Bits 0 and 1 select screen and local masks.
pub(crate) const INITIAL_IMAGE: u32 = 1 << 2;
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Params {
    pub(crate) transform: Matrix4<f32>,
    pub(crate) opacity: f32,
    pub(crate) flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuParams {
    pub(crate) base: Params,
    padding: [u32; 2],
    pub(crate) source_uv: [f32; 4],
    pub(crate) local_uv: [f32; 4],
}

pub(crate) const PARAMETER_BYTES: u64 = std::mem::size_of::<GpuParams>() as u64;

pub(crate) struct ImageRef<'a> {
    pub(crate) view: &'a wgpu::TextureView,
    pub(crate) uv: [f32; 4],
}
impl<'a> From<&'a Image> for ImageRef<'a> {
    fn from(image: &'a Image) -> Self {
        Self {
            view: &image.view,
            uv: image.uv,
        }
    }
}
impl<'a> From<TextureRegion<'a>> for ImageRef<'a> {
    fn from(region: TextureRegion<'a>) -> Self {
        let [scale_x, scale_y, bias_x, bias_y] = region.uv_scale_bias();
        Self {
            view: region.view(),
            // The compositor's atlas sampler clamps this rectangle to
            // texel centers, so initial images cannot sample adjacent regions.
            uv: [bias_x, bias_y, scale_x, scale_y],
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum DepthAccess {
    Off,
    Write,
    ReadOnly,
}

pub(crate) struct ColorPipelines {
    pub plain: wgpu::RenderPipeline,
    pub masked: wgpu::RenderPipeline,
}

pub(crate) struct Compositor {
    pub(crate) device: wgpu::Device,
    pub(crate) config: PlainRendererConfig,
    layout: wgpu::BindGroupLayout,
    pub(crate) pipeline_layout: wgpu::PipelineLayout,
    pub(crate) shader: wgpu::ShaderModule,
    sampler: wgpu::Sampler,
    unused_coverage: wgpu::TextureView,
    pub color: ColorPipelines,
    pub transparent: Option<ColorPipelines>,
    pub(crate) mask_pipeline: wgpu::RenderPipeline,
    pub(crate) clear_pipeline: wgpu::RenderPipeline,
    pub(crate) outputs: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    pub(crate) quad: Mesh,
    pub(crate) white: Image,
    pub(crate) parameter_buffer: Option<wgpu::Buffer>,
    pub(crate) draw_plan: DrawPlan,
    workspace: FrameWorkspace,
}
impl Compositor {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, config: PlainRendererConfig) -> Self {
        let sample_count = config.sample_count;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("plain renderer resources"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(PARAMETER_BYTES),
                    },
                    count: None,
                },
                texture_binding(1, true, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture_binding(3, false, sample_count > 1),
                texture_binding(4, true, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("plain renderer layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        // Keep sample-rate shading out of modules used by single-sample devices.
        let source = if sample_count == 1 {
            concat!(
                include_str!("compositor.wgsl"),
                include_str!("compositor_single.wgsl")
            )
        } else {
            concat!(
                include_str!("compositor.wgsl"),
                include_str!("compositor_multisample.wgsl")
            )
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plain renderer compositor"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let working_pipeline = |format, fragment, blend, depth_test| {
            pipeline(
                device,
                &pipeline_layout,
                &shader,
                wgpu::ColorTargetState {
                    format,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                },
                fragment,
                sample_count,
                depth_test,
            )
        };
        let source_over = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        let colors = |depth| {
            let masked = working_pipeline(COLOR, "masked_color", source_over, depth);
            // Only masked MSAA draws require sample-rate shading.
            let plain = if sample_count == 1 {
                masked.clone()
            } else {
                working_pipeline(COLOR, "color", source_over, depth)
            };
            ColorPipelines { plain, masked }
        };
        let color = colors(if config.depth_test {
            DepthAccess::Write
        } else {
            DepthAccess::Off
        });
        let transparent = config.depth_test.then(|| colors(DepthAccess::ReadOnly));
        let maximum = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Max,
        };
        let mask_pipeline = working_pipeline(
            COVERAGE,
            "mask",
            Some(wgpu::BlendState {
                color: maximum,
                alpha: maximum,
            }),
            DepthAccess::Off,
        );
        let clear_pipeline = working_pipeline(COVERAGE, "color", None, DepthAccess::Off);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("plain renderer clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let vertices = [
            Vertex {
                position: [0., 0., 0.],
                uv: [0., 0.],
            },
            Vertex {
                position: [0., 1., 0.],
                uv: [0., 1.],
            },
            Vertex {
                position: [1., 1., 0.],
                uv: [1., 1.],
            },
            Vertex {
                position: [0., 0., 0.],
                uv: [0., 0.],
            },
            Vertex {
                position: [1., 1., 0.],
                uv: [1., 1.],
            },
            Vertex {
                position: [1., 0., 0.],
                uv: [1., 0.],
            },
        ];
        let quad = Mesh {
            desc: MeshDescriptor::triangles(6, 0),
            vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("compositor quad"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            indices: None,
            vertex_range: 0..120,
            index_range: 0..0,
            vertex_lease: None,
            index_lease: None,
        };
        let white = make_image(device, TextureDescriptor::fixed([1, 1], COVERAGE));
        queue.write_texture(
            white.texture.as_image_copy(),
            &[255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(1),
                rows_per_image: Some(1),
            },
            extent([1, 1]),
        );
        // Even draws without screen coverage use this layout. Its binding must
        // have the declared sample type and must not alias the draw attachment.
        let unused_coverage = if sample_count == 1 {
            white.view.clone()
        } else {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("plain renderer unused multisampled coverage binding"),
                    size: extent([1, 1]),
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format: COVERAGE,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        Self {
            device: device.clone(),
            config,
            layout,
            pipeline_layout,
            shader,
            sampler,
            unused_coverage,
            color,
            transparent,
            mask_pipeline,
            clear_pipeline,
            outputs: HashMap::new(),
            quad,
            white,
            parameter_buffer: None,
            draw_plan: DrawPlan::default(),
            workspace: FrameWorkspace::default(),
        }
    }

    /// Invalidate when the uniform arena or resident placement changes. Entries
    /// own GPU views, so cache reset/relocation must not leave them pinning pages.
    pub(crate) fn clear_bind_groups(&mut self) {
        self.workspace.groups.clear();
    }

    pub(crate) fn take_workspace(&mut self) -> FrameWorkspace {
        let mut workspace = std::mem::take(&mut self.workspace);
        workspace.begin();
        workspace
    }

    /// Called only after upload/submission has consumed this frame's records.
    /// Keep map capacity and bindings used in this frame; forget views no longer
    /// referenced, allowing retired pages to disappear after their GPU use.
    pub(crate) fn restore_workspace(&mut self, mut workspace: FrameWorkspace) {
        workspace.bytes.clear();
        workspace.pending.clear();
        let generation = workspace.generation;
        workspace
            .groups
            .retain(|_, entry| entry.generation == generation);
        self.workspace = workspace;
    }

    pub(crate) fn abort_workspace(&mut self, mut workspace: FrameWorkspace) {
        workspace.groups.clear();
        workspace.bytes.clear();
        workspace.pending.clear();
        self.workspace = workspace;
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw(
        &self,
        frame: &mut DrawFrame,
        destination: &PassTarget,
        pipeline: &wgpu::RenderPipeline,
        mesh: &Mesh,
        image: ImageRef<'_>,
        mask: Option<&wgpu::TextureView>,
        params: Params,
        scissor: Option<[u32; 4]>,
        local: Option<ImageRef<'_>>,
    ) {
        let offset = frame.storage.bytes.len();
        let local = local.unwrap_or_else(|| ImageRef::from(&self.white));
        let gpu_params = GpuParams {
            base: params,
            padding: [0; 2],
            source_uv: image.uv,
            local_uv: local.uv,
        };
        frame
            .storage
            .bytes
            .extend_from_slice(bytemuck::bytes_of(&gpu_params));
        frame.storage.bytes.resize(offset + frame.stride, 0);
        let mask = mask.unwrap_or(&self.unused_coverage);
        let key = (image.view.clone(), mask.clone(), local.view.clone());
        let generation = frame.storage.generation;
        let created = &mut frame.storage.bind_groups_created;
        let entry = frame.storage.groups.entry(key).or_insert_with(|| {
            *created += 1;
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("plain renderer resident pages"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &frame.uniforms,
                            offset: 0,
                            size: wgpu::BufferSize::new(PARAMETER_BYTES),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(image.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(mask),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(local.view),
                    },
                ],
            });
            CachedGroup { group, generation }
        });
        entry.generation = generation;
        let group = entry.group.clone();
        if frame.destination.as_ref() != Some(destination) {
            flush(frame);
            frame.destination = Some(destination.clone());
        }
        frame.storage.pending.push(DrawCall {
            pipeline: pipeline.clone(),
            group,
            vertices: mesh.vertices.clone(),
            indices: mesh.indices.clone(),
            vertex_range: mesh.vertex_range.clone(),
            index_range: mesh.index_range.clone(),
            desc: mesh.desc,
            offset: offset as u32,
            scissor,
        });
    }
}
pub(crate) struct DrawFrame {
    pub(crate) encoder: wgpu::CommandEncoder,
    pub(crate) uniforms: wgpu::Buffer,
    pub(crate) storage: FrameWorkspace,
    pub(crate) stride: usize,
    pub(crate) destination: Option<PassTarget>,
    pub(crate) batches: usize,
}

/// Owned attachment metadata for a pending batch. Work surfaces use origin zero;
/// the final output uses the caller's region. Changing either view or rectangle
/// starts a new pass, keeping viewport and scissor state coherent for the batch.
#[derive(Clone, PartialEq)]
pub(crate) struct PassTarget {
    view: wgpu::TextureView,
    depth: Option<wgpu::TextureView>,
    rect: [u32; 4],
}
impl PassTarget {
    pub(crate) fn whole(
        view: &wgpu::TextureView,
        [width, height]: [u32; 2],
        depth: Option<&wgpu::TextureView>,
    ) -> Self {
        Self {
            view: view.clone(),
            depth: depth.cloned(),
            rect: [0, 0, width, height],
        }
    }

    fn depth_attachment(
        &self,
        load: wgpu::LoadOp<f32>,
    ) -> Option<wgpu::RenderPassDepthStencilAttachment<'_>> {
        self.depth
            .as_ref()
            .map(|view| wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            })
    }
}
impl From<TextureRegion<'_>> for PassTarget {
    fn from(region: TextureRegion<'_>) -> Self {
        let [x, y] = region.origin();
        let [width, height] = region.size();
        Self {
            view: region.view().clone(),
            depth: None,
            rect: [x, y, width, height],
        }
    }
}

struct CachedGroup {
    group: wgpu::BindGroup,
    generation: u64,
}

#[derive(Default)]
pub(crate) struct FrameWorkspace {
    pub(crate) bytes: Vec<u8>,
    pending: Vec<DrawCall>,
    groups: HashMap<(wgpu::TextureView, wgpu::TextureView, wgpu::TextureView), CachedGroup>,
    generation: u64,
    pub(crate) bind_groups_created: usize,
}

impl FrameWorkspace {
    fn begin(&mut self) {
        self.bytes.clear();
        self.pending.clear();
        self.bind_groups_created = 0;
        if let Some(next) = self.generation.checked_add(1) {
            self.generation = next;
        } else {
            self.groups.clear();
            self.generation = 1;
        }
    }
}
pub(crate) struct DrawCall {
    pub(crate) vertex_range: Range<u64>,
    pub(crate) index_range: Range<u64>,
    pub(crate) pipeline: wgpu::RenderPipeline,
    pub(crate) group: wgpu::BindGroup,
    pub(crate) vertices: wgpu::Buffer,
    pub(crate) indices: Option<wgpu::Buffer>,
    pub(crate) desc: MeshDescriptor,
    pub(crate) offset: u32,
    pub(crate) scissor: Option<[u32; 4]>,
}
pub(crate) fn flush(frame: &mut DrawFrame) {
    flush_resolving(frame, None);
}
pub(crate) fn flush_resolving(frame: &mut DrawFrame, resolve: Option<&wgpu::TextureView>) {
    let Some(destination) = frame.destination.take() else {
        return;
    };
    frame.batches += 1;
    let attachments = [Some(wgpu::RenderPassColorAttachment {
        view: &destination.view,
        depth_slice: None,
        resolve_target: resolve,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Load,
            store: wgpu::StoreOp::Store,
        },
    })];
    {
        let mut pass = frame
            .encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("plain renderer ordered batch"),
                color_attachments: &attachments,
                depth_stencil_attachment: destination.depth_attachment(wgpu::LoadOp::Load),
                ..Default::default()
            });
        let [x, y, width, height] = destination.rect;
        pass.set_viewport(x as f32, y as f32, width as f32, height as f32, 0., 1.);
        for draw in &frame.storage.pending {
            // Scissors are attachment-pixel coordinates; always constrain them
            // to this pass's destination, including the final unmasked blit.
            let [x, y, w, h] = draw.scissor.map_or(destination.rect, |rect| {
                intersection(rect, destination.rect)
            });
            if w == 0 || h == 0 {
                continue;
            }
            pass.set_scissor_rect(x, y, w, h);
            pass.set_pipeline(&draw.pipeline);
            pass.set_bind_group(0, &draw.group, &[draw.offset]);
            pass.set_vertex_buffer(0, draw.vertices.slice(draw.vertex_range.clone()));
            if let Some(indices) = &draw.indices {
                pass.set_index_buffer(
                    indices.slice(draw.index_range.clone()),
                    wgpu::IndexFormat::Uint32,
                );
                pass.draw_indexed(0..draw.desc.index_count, 0, 0..1);
            } else {
                pass.draw(0..draw.desc.vertex_count, 0..1);
            }
        }
    }
    frame.storage.pending.clear();
}
pub(crate) fn clear_depth(encoder: &mut wgpu::CommandEncoder, target: &PassTarget) {
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("plain renderer depth clear"),
        depth_stencil_attachment: target.depth_attachment(wgpu::LoadOp::Clear(1.0)),
        ..Default::default()
    });
}

pub(crate) fn clear(
    encoder: &mut wgpu::CommandEncoder,
    target: &PassTarget,
    resolve: Option<&wgpu::TextureView>,
    color: wgpu::Color,
) {
    let attachments = [Some(wgpu::RenderPassColorAttachment {
        view: &target.view,
        depth_slice: None,
        resolve_target: resolve,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(color),
            store: wgpu::StoreOp::Store,
        },
    })];
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("plain renderer clear"),
        color_attachments: &attachments,
        depth_stencil_attachment: target.depth_attachment(wgpu::LoadOp::Clear(1.0)),
        ..Default::default()
    });
}
fn texture_binding(
    binding: u32,
    filterable: bool,
    multisampled: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        },
        count: None,
    }
}
pub(crate) fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target: wgpu::ColorTargetState,
    fragment: &str,
    sample_count: u32,
    depth: DepthAccess,
) -> wgpu::RenderPipeline {
    let depth_test = !matches!(depth, DepthAccess::Off);
    let compilation_options = wgpu::PipelineCompilationOptions {
        constants: if depth_test {
            &[("depth_test", 1.0)]
        } else {
            &[]
        },
        ..Default::default()
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("plain renderer pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vertex"),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: 20,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x2],
            }],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment),
            targets: &[Some(target)],
            compilation_options,
        }),
        primitive: Default::default(),
        depth_stencil: depth_test.then_some(wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(matches!(depth, DepthAccess::Write)),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: sample_count,
            ..Default::default()
        },
        multiview_mask: None,
        cache: None,
    })
}
pub(crate) fn mask_slot(depth: usize) -> usize {
    if depth < 4 { depth } else { 4 + depth % 2 }
}
pub(crate) fn intersection(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let x = a[0].max(b[0]);
    let y = a[1].max(b[1]);
    [
        x,
        y,
        (a[0] + a[2]).min(b[0] + b[2]).saturating_sub(x),
        (a[1] + a[3]).min(b[1] + b[3]).saturating_sub(y),
    ]
}
pub(crate) fn pixel_bounds(
    bounds: Option<[[f32; 3]; 2]>,
    transform: &Matrix4<f32>,
    size: [u32; 2],
) -> [u32; 4] {
    let full = [0, 0, size[0], size[1]];
    let Some([min, max]) = bounds else {
        return full;
    };
    let mut low = [f32::INFINITY; 2];
    let mut high = [f32::NEG_INFINITY; 2];
    for x in [min[0], max[0]] {
        for y in [min[1], max[1]] {
            for z in [min[2], max[2]] {
                let p = transform * nalgebra::Vector4::new(x, y, z, 1.);
                if p.w <= 0. || p.iter().any(|v| !v.is_finite()) {
                    return full;
                }
                for (i, v) in [(p.x / p.w + 1.) * 0.5, (1. - p.y / p.w) * 0.5]
                    .into_iter()
                    .enumerate()
                {
                    let v = v * size[i] as f32;
                    low[i] = low[i].min(v);
                    high[i] = high[i].max(v);
                }
            }
        }
    }
    let left = low[0].floor().clamp(0., size[0] as f32) as u32;
    let top = low[1].floor().clamp(0., size[1] as f32) as u32;
    let right = high[0].ceil().clamp(0., size[0] as f32) as u32;
    let bottom = high[1].ceil().clamp(0., size[1] as f32) as u32;
    [
        left,
        top,
        right.saturating_sub(left),
        bottom.saturating_sub(top),
    ]
}
