use super::*;
use plain_renderer::RenderHistory;

#[test]
fn moving_history_to_a_new_renderer_recreates_the_image() {
    let mut history = RenderHistory::default();
    for _ in 0..2 {
        // Independent instances may assign their first devices identical IDs.
        let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop())).expect("noop GPU");
        let (device, queue) = gpu.context().expect("noop device");
        let target = output(&device);
        let view = target.create_view(&Default::default());
        let region = TextureRegion::whole(&view, target.format()).expect("target region");
        let mut renderer = PlainRenderer::new(&device, &queue);
        for first in [true, false] {
            renderer
                .render_incremental(
                    &Scene::default(),
                    PlainTarget {
                        region,
                        logical_size: [64.; 2],
                        clear: wgpu::Color::BLACK,
                        initial: None,
                    },
                    &mut history,
                )
                .expect("empty scene");
            assert_eq!(history.redrawn_regions().is_none(), first);
        }
    }
}

#[test]
fn transient_sources_and_initial_images_are_never_reused() {
    let _serial = gpu_test_lock();
    let gpu = futures::executor::block_on(Gpu::new(gpu_descriptor())).unwrap();
    let (device, queue) = gpu.context().unwrap();
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut renderer = PlainRenderer::new(&device, &queue);
    let mut history = RenderHistory::default();
    let mut scene = Scene::default();
    let mesh = scene.resources.insert_mesh(sources::unit_quad()).unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let calls = count.clone();
    let tex = scene
        .resources
        .insert_texture(TextureSource::per_object(
            TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
            move |mut c| {
                let value = calls.fetch_add(1, Ordering::Relaxed) as u8;
                upload_texture(&mut c.gpu, &c.target, &[value, 0, 0, 255])
            },
        ))
        .unwrap();
    scene.phases.push(Phase {
        objects: vec![Object::new(mesh, tex, rect(0., 0., 64., 64.))],
    });
    let target = output(&device);
    let view = target.create_view(&Default::default());
    let region = TextureRegion::whole(&view, target.format()).unwrap();
    let dst = PlainTarget {
        region,
        logical_size: [64.; 2],
        clear: wgpu::Color::BLACK,
        initial: None,
    };
    for _ in 0..2 {
        renderer
            .render_incremental(&scene, PlainTarget { ..dst }, &mut history)
            .unwrap();
        assert!(history.redrawn_regions().is_none());
    }
    assert_eq!(count.load(Ordering::Relaxed), 2);
    let image = output(&device);
    let input = image.create_view(&Default::default());
    let initial = TextureRegion::whole(&input, image.format()).unwrap();
    for c in [wgpu::Color::RED, wgpu::Color::BLUE] {
        renderer
            .render(
                &Scene::default(),
                PlainTarget {
                    region: initial,
                    clear: c,
                    ..dst
                },
            )
            .unwrap();
        renderer
            .render_incremental(
                &Scene::default(),
                PlainTarget {
                    initial: Some(initial),
                    ..dst
                },
                &mut history,
            )
            .unwrap();
        assert_eq!(
            pixels(&device, &queue, &target),
            pixels(&device, &queue, &image)
        );
        assert!(history.redrawn_regions().is_none());
    }
    assert!(futures::executor::block_on(validation.pop()).is_none());
}

#[test]
fn retained_pixels_match_full_composition() {
    let _serial = gpu_test_lock();
    let gpu = futures::executor::block_on(Gpu::new(gpu_descriptor())).unwrap();
    let (device, queue) = gpu.context().unwrap();
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut renderer = PlainRenderer::new(&device, &queue);
    let target = output(&device);
    let view = target.create_view(&Default::default());
    let region = TextureRegion::whole(&view, target.format()).unwrap();
    let destination = || PlainTarget {
        region,
        logical_size: [64.; 2],
        clear: wgpu::Color::BLACK,
        initial: None,
    };
    let reference = output(&device);
    let mut history = RenderHistory::default();
    let mut other = RenderHistory::default();
    for (sample_count, depth_test) in [(1, false), (4, true), (1, true), (4, false)] {
        renderer
            .set_config(
                gpu.adapter(),
                PlainRendererConfig {
                    sample_count,
                    depth_test,
                },
            )
            .unwrap();
        let mut scene = Scene::default();
        let mesh = scene.resources.insert_mesh(sources::unit_quad()).unwrap();
        let red = color(&mut scene, [255, 0, 0, 255]);
        let blue = color(&mut scene, [0, 0, 255, 255]);
        let half = coverage(&mut scene, 128);
        let opaque = coverage(&mut scene, 255);
        let mut moving = Object::new(mesh, red, rect(4., 4., 8., 8.));
        moving.mask = Some(PixelMaskIndex(1));
        scene.pixel_masks = vec![
            PixelMask {
                mesh,
                texture: half,
                transform: rect(0., 0., 64., 64.),
                parent: None,
            },
            PixelMask {
                mesh,
                texture: opaque,
                transform: rect(0., 0., 56., 56.),
                parent: Some(PixelMaskIndex(0)),
            },
        ];
        let mut overlay = Object::new(mesh, red, rect(0., 0., 64., 64.));
        overlay.opacity = 0.25;
        overlay.render_mode = RenderMode::Transparent;
        scene.phases.push(Phase {
            objects: vec![
                Object::new(mesh, blue, rect(0., 0., 64., 64.)),
                moving,
                overlay,
            ],
        });
        let mut check = |scene: &Scene, history: &mut RenderHistory| {
            // Both histories overwrite the same output. No reliance on the swapchain.
            renderer
                .render_incremental(scene, destination(), history)
                .unwrap();
            let stats = renderer.stats();
            render(&mut renderer, scene, &reference, [64.; 2]);
            let actual = pixels(&device, &queue, &target);
            let expected = pixels(&device, &queue, &reference);
            assert_eq!(
                actual.iter().zip(&expected).position(|(a, b)| a != b),
                None,
                "first different byte with {sample_count}x, depth={depth_test}, damage={:?}",
                history.redrawn_regions()
            );
            stats
        };
        check(&scene, &mut history);
        assert_eq!(history.redrawn_regions(), None);
        check(&Scene::default(), &mut other);
        let stats = check(&scene, &mut history);
        assert_eq!(history.redrawn_regions(), Some(&[][..]));
        assert_eq!(
            (stats.draw_calls, stats.mask_passes, stats.draw_batches),
            (0, 0, 1)
        );

        scene.phases[0].objects[1].transform = rect(40., 38., 8., 8.);
        check(&scene, &mut history);
        let rects = history.redrawn_regions().unwrap();
        assert_eq!(rects.len(), 2);
        assert_eq!(rects.iter().map(|r| r[2] * r[3]).sum::<u32>(), 128);
        scene.pixel_masks[0].texture = opaque;
        check(&scene, &mut history);
        assert_eq!(history.redrawn_regions().unwrap().len(), 1);
        scene.pixel_masks[0].transform = rect(44.25, 0., 19., 64.);
        check(&scene, &mut history);
        scene.phases[0].objects[1].opacity = 0.3;
        check(&scene, &mut history);
        let item = scene.phases[0].objects.remove(1);
        check(&scene, &mut history);
        assert_eq!(history.redrawn_regions().unwrap().len(), 1);
        scene.phases[0].objects.insert(1, item);
        check(&scene, &mut history);
        assert_eq!(history.redrawn_regions().unwrap().len(), 1);
        scene.phases[0].objects[1].transform[(2, 3)] = 0.4;
        check(&scene, &mut history);
        // A moving transparent plane can cross another plane in the sorted
        // stream. Crossing a camera boundary also matters with depth disabled.
        let mut glass = Object::new(mesh, blue, rect(42., 40., 9., 9.));
        glass.opacity = 0.5;
        glass.render_mode = RenderMode::Transparent;
        glass.transform[(2, 3)] = 0.2;
        scene.phases[0].objects[1].render_mode = RenderMode::Transparent;
        scene.phases[0].objects.insert(2, glass);
        check(&scene, &mut history);
        scene.phases[0].objects[1].transform[(2, 3)] = 0.1;
        check(&scene, &mut history);
        scene.camera_changes.push(CameraChange {
            before: 1,
            camera: Camera {
                view: Matrix4::new_translation(&nalgebra::Vector3::new(2., 0., 0.)),
                ..Camera::default()
            },
            depth_range: None,
        });
        check(&scene, &mut history);
        scene.camera_changes[0].before = 2;
        check(&scene, &mut history);
        scene.camera_changes.clear();
        scene.phases[0].objects.remove(2);
        scene.phases[0].objects[1].render_mode = RenderMode::Ordered;
        check(&scene, &mut history);
        scene.depth_clear_before.push(1);
        check(&scene, &mut history);
        scene.camera = Camera::perspective_ui([64.; 2], 100.);
        scene.depth_range = Some(DepthRange::new(1., 200.));
        check(&scene, &mut history);
        assert!(history.redrawn_regions().is_none());
        scene.phases[0].objects[1].transform[(0, 3)] += 2.5;
        check(&scene, &mut history);
        assert!(history.redrawn_regions().is_some());
        scene.phases.push(Phase::default());
        check(&scene, &mut history);
        check(&scene, &mut history);
        assert_eq!(history.redrawn_regions(), None);
        scene.phases.pop();
        check(&scene, &mut history);
        assert_eq!(history.redrawn_regions(), None);

        let bad = scene
            .resources
            .insert_texture(TextureSource::new(
                TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
                |_| Err("intentional preparation failure".into()),
            ))
            .unwrap();
        scene.phases[0].objects[1].texture = bad;
        assert!(
            renderer
                .render_incremental(&scene, destination(), &mut history)
                .is_err()
        );
        scene.phases[0].objects[1].texture = red;
        renderer
            .render_incremental(&scene, destination(), &mut history)
            .unwrap();
        assert_eq!(history.redrawn_regions(), Some(&[][..]));
        assert_eq!(
            pixels(&device, &queue, &target),
            pixels(&device, &queue, &reference)
        );
    }
    assert!(futures::executor::block_on(validation.pop()).is_none());
}
