use super::*;

#[test]
fn native_sample_counts_follow_device_and_format_support() {
    let _serial = gpu_test_lock();
    let gpu = match futures::executor::block_on(Gpu::new(GpuDescriptor {
        required_features: wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
        ..gpu_descriptor()
    })) {
        Ok(gpu) => gpu,
        Err(gpu_utils::gpu::GpuError::AdapterFeatureUnsupported) => return,
        Err(error) => panic!("real GPU required: {error}"),
    };
    let adapter = gpu.adapter();
    let (device, queue) = gpu.context().expect("GPU ready");
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let target = output(&device);
    let mut scene = Scene::default();
    let triangle = scene
        .resources
        .insert_mesh(effects::compute_triangle())
        .expect("triangle");
    let white = color(&mut scene, [255; 4]);
    scene.phases.push(Phase {
        objects: vec![Object::new(triangle, white, rect(0., 0., 64., 64.))],
    });
    let color_flags = adapter
        .get_texture_format_features(wgpu::TextureFormat::Rgba16Float)
        .flags;
    let mask_flags = adapter
        .get_texture_format_features(wgpu::TextureFormat::R8Unorm)
        .flags;
    for count in [2, 8, 16] {
        let configured = PlainRendererConfig {
            sample_count: count,
            ..Default::default()
        }
        .bind(adapter, &device, &queue);
        if !color_flags.sample_count_supported(count)
            || !mask_flags.sample_count_supported(count)
            || !color_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
            || !adapter
                .get_downlevel_capabilities()
                .flags
                .contains(wgpu::DownlevelFlags::MULTISAMPLED_SHADING)
        {
            assert!(configured.is_err(), "unsupported {count}× must be rejected");
            continue;
        }
        let mut renderer = configured
            .expect("supported native count")
            .create_renderer();
        render(&mut renderer, &scene, &target, [64.; 2]);
        assert_eq!(
            renderer.stats().working_bytes,
            64 * 64 * (8 + 14 * u64::from(count))
        );
        let image = pixels(&device, &queue, &target);
        assert!(
            image.chunks_exact(4).any(|p| (1..255).contains(&p[0])),
            "{count}× edge"
        );
    }
    assert!(futures::executor::block_on(validation.pop()).is_none());
}

#[test]
fn source_resolves_raw_snapshot_edges_and_later_drawing_preserves_their_samples() {
    let _serial = gpu_test_lock();
    let gpu = futures::executor::block_on(Gpu::new(gpu_descriptor())).expect("real GPU required");
    let (device, queue) = gpu.context().expect("GPU ready");
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut renderer = PlainRendererConfig {
        sample_count: 4,
        ..Default::default()
    }
    .bind(gpu.adapter(), &device, &queue)
    .expect("portable 4x MSAA")
    .create_renderer();
    let mut scene = Scene::default();
    let triangle = scene
        .resources
        .insert_mesh(MeshSource::new(MeshDescriptor::triangles(3, 0), |mut c| {
            let vertices = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].map(|position| Vertex {
                position,
                uv: [0.; 2],
            });
            upload_buffer(
                &mut c.gpu,
                c.target.vertices,
                bytemuck::cast_slice(&vertices),
            )
        }))
        .expect("triangle");
    let white = color(&mut scene, [255; 4]);
    let quad = scene
        .resources
        .insert_mesh(sources::unit_quad())
        .expect("quad");
    let mut desc = TextureDescriptor::fixed([64, 64], wgpu::TextureFormat::Rgba16Float);
    desc.usages = wgpu::TextureUsages::RENDER_ATTACHMENT;
    let snapshot = scene
        .resources
        .insert_texture(TextureSource::new(desc, |mut c| {
            assert_eq!(c.gpu.snapshot.color().sample_count(), 4);
            assert!(c.gpu.snapshot.depth().is_none());
            sources::copy_snapshot(&mut c.gpu, &c.target)
        }))
        .expect("snapshot copy");
    scene.phases = vec![
        Phase {
            objects: vec![Object::new(triangle, white, rect(0., 0., 32., 32.))],
        },
        Phase {
            objects: vec![
                Object::new(triangle, white, rect(32., 32., -32., -32.)),
                // Display the left half of the phase-start snapshot in the right half of the output.
                Object::new(quad, snapshot, rect(32., 0., 64., 64.)),
            ],
        },
    ];
    let target = output(&device);
    render(&mut renderer, &scene, &target, [64.; 2]);
    let actual = pixels(&device, &queue, &target);
    for y in 0..32 {
        for x in 0..32 {
            assert_eq!(pixel(&actual, x, y), [255; 4], "seam at ({x}, {y})");
        }
    }
    assert_eq!(pixel(&actual, 32, 0), [255; 4]);
    assert_eq!(pixel(&actual, 63, 31), [0, 0, 0, 255]);
    assert!(
        (0..32).any(|y| (1..255).contains(&pixel(&actual, 63 - y, y)[0])),
        "the phase-start snapshot must contain intermediate coverage along the diagonal"
    );

    // A clear-only frame must replace the preceding result. A sharp explicit
    // initial image must also survive an empty scene pixel-for-pixel.
    let empty = output(&device);
    let empty_view = empty.create_view(&Default::default());
    let previous_view = target.create_view(&Default::default());
    let make_target = |initial| PlainTarget {
        region: TextureRegion::whole(&empty_view, empty.format()).expect("output region"),
        logical_size: [64.; 2],
        clear: wgpu::Color::RED,
        initial,
    };
    renderer
        .render(&Scene::default(), make_target(None))
        .expect("clear only");
    assert!(
        pixels(&device, &queue, &empty)
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255])
    );
    let previous = TextureRegion::whole(&previous_view, target.format()).expect("initial region");
    renderer
        .render(&Scene::default(), make_target(Some(previous)))
        .expect("copy initial image");
    assert_eq!(pixels(&device, &queue, &empty), actual);
    assert!(
        futures::executor::block_on(validation.pop()).is_none(),
        "wgpu validation"
    );
}
