//! Small native-contract fixtures shared by the GPU examples/tests.
use render_interface::*;
pub fn unit_quad() -> MeshSource {
    let mut desc = MeshDescriptor::triangles(6, 0);
    desc.bounds = Some([[0., 0., 0.], [1., 1., 0.]]);
    desc.non_overlapping = true;
    MeshSource::new(desc, |mut c| {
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
        upload_buffer(
            &mut c.gpu,
            c.target.vertices,
            bytemuck::cast_slice(&vertices),
        )
    })
}
pub fn rgba(size: [u32; 2], bytes: Vec<u8>) -> TextureSource {
    TextureSource::new(
        TextureDescriptor::fixed(size, wgpu::TextureFormat::Rgba8UnormSrgb),
        move |mut c| upload_texture(&mut c.gpu, &c.target, &bytes),
    )
}
pub fn coverage(size: [u32; 2], bytes: Vec<u8>) -> MaskSource {
    MaskSource::new(
        MaskDescriptor::fixed(size, wgpu::TextureFormat::R8Unorm),
        move |mut c| upload_texture(&mut c.gpu, &c.target, &bytes),
    )
}

/// Nearest sampling for the copy and compute examples. Resolve just the
/// requested texel when the renderer supplies raw MSAA samples.
pub fn snapshot_shader(snapshot: RenderSnapshot<'_>) -> &'static str {
    if snapshot.color().sample_count() == 1 {
        r#"
@group(0) @binding(0) var snap: texture_2d<f32>;
fn read_snapshot(uv: vec2<f32>) -> vec4<f32> {
    return textureLoad(snap, vec2<i32>(uv * vec2<f32>(textureDimensions(snap))), 0);
}
"#
    } else {
        r#"
@group(0) @binding(0) var snap: texture_multisampled_2d<f32>;
fn read_snapshot(uv: vec2<f32>) -> vec4<f32> {
    let pixel = vec2<i32>(uv * vec2<f32>(textureDimensions(snap)));
    let count = textureNumSamples(snap);
    var color = vec4<f32>(0.);
    for (var i = 0u; i < count; i++) {
        color += textureLoad(snap, pixel, i);
    }
    return color / f32(count);
}
"#
    }
}

#[allow(dead_code)]
pub fn copy_snapshot(gpu: &mut GpuPrepareContext<'_>, target: &TextureTarget<'_>) -> PrepareResult {
    let [sx, sy, bx, by] = gpu.snapshot.uv_scale_bias();
    let [cx0, cy0, cx1, cy1] = gpu.snapshot.uv_clamp();
    let snapshot = snapshot_shader(gpu.snapshot);
    let source = format!(
        r#"
{snapshot}
struct VsOut {{
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}}
@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {{
    let p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    let pos = p[i];
    let uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return VsOut(vec4(pos, 0.0, 1.0), uv);
}}
@fragment fn fs(in: VsOut) -> @location(0) vec4<f32> {{
    let phys = clamp(
        in.uv * vec2<f32>({sx:?}, {sy:?}) + vec2<f32>({bx:?}, {by:?}),
        vec2<f32>({cx0:?}, {cy0:?}),
        vec2<f32>({cx1:?}, {cy1:?}),
    );
    return read_snapshot(phys);
}}
"#
    );
    let shader = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("copy snapshot"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("copy snapshot"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target.region.view_format(),
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("copy snapshot"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(gpu.snapshot.view()),
        }],
    });
    let mut pass = target.region.begin_render_pass(
        gpu,
        RegionRenderPassDescriptor {
            load: wgpu::LoadOp::Load,
            store: wgpu::StoreOp::Store,
            ..Default::default()
        },
    )?;
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.draw(0..3, 0..1);
    Ok(())
}
