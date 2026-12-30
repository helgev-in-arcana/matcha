use super::*;

const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

fn plane(z: f32) -> Matrix4<f32> {
    let mut transform = rect(0., 0., 64., 64.);
    transform[(2, 3)] = z;
    transform
}

#[test]
fn explicit_world_range_clips_without_requiring_a_depth_test() {
    let _serial = gpu_test_lock();
    let gpu = futures::executor::block_on(Gpu::new(gpu_descriptor())).expect("real GPU required");
    let (device, queue) = gpu.context().expect("GPU ready");
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let target = output(&device);
    let mut scene = Scene {
        depth_range: Some(DepthRange::new(-12., 8.)),
        ..Default::default()
    };
    let quad = scene.resources.insert_mesh(sources::unit_quad()).unwrap();
    let red = color(&mut scene, RED);
    let blue = scene
        .resources
        .insert_texture(TextureSource::per_object(
            TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
            |mut c| {
                assert_eq!(c.object_to_clip[(2, 3)], 2.);
                assert_eq!(c.object_to_clip[(3, 3)], 2.);
                upload_texture(&mut c.gpu, &c.target, &BLUE)
            },
        ))
        .unwrap();
    let mask = coverage(&mut scene, 255);
    scene.pixel_masks.push(PixelMask {
        mesh: quad,
        texture: mask,
        transform: plane(100.),
        parent: None,
    });
    let mut near = Object::new(quad, red, plane(-12.));
    near.transform[(0, 0)] = 32.;
    near.mask = Some(PixelMaskIndex(0));
    scene.phases.push(Phase {
        objects: vec![
            near,
            Object::new(quad, blue, plane(8.) * 2.),
            Object::new(quad, red, plane(-13.)),
            Object::new(quad, red, plane(9.)),
        ],
    });
    for depth_test in [false, true] {
        let mut renderer = PlainRendererConfig {
            sample_count: 1,
            depth_test,
        }
        .bind(gpu.adapter(), &device, &queue)
        .unwrap()
        .create_renderer();
        render(&mut renderer, &scene, &target, [64.; 2]);
        let image = pixels(&device, &queue, &target);
        assert_eq!(pixel(&image, 16, 32), if depth_test { RED } else { BLUE });
        assert_eq!(pixel(&image, 48, 32), BLUE);
    }
    assert!(futures::executor::block_on(validation.pop()).is_none());
}

#[test]
fn depth_clears_preserve_color_and_survive_culled_objects_across_phases() {
    let _serial = gpu_test_lock();
    let gpu = futures::executor::block_on(Gpu::new(gpu_descriptor())).expect("real GPU required");
    let (device, queue) = gpu.context().expect("GPU ready");
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let target = output(&device);
    let mut scene = Scene::default();
    let quad = scene.resources.insert_mesh(sources::unit_quad()).unwrap();
    let red = color(&mut scene, RED);
    let blue = color(&mut scene, BLUE);
    let mut right = plane(0.75);
    right[(0, 3)] = 32.;
    scene.phases = vec![
        Phase {
            objects: vec![Object::new(quad, red, plane(0.25))],
        },
        Phase::default(),
        Phase {
            objects: vec![
                Object::new(quad, red, plane(0.5)),
                Object::new(quad, blue, rect(100., 0., 64., 64.)),
                Object::new(quad, blue, right),
            ],
        },
    ];
    for sample_count in [1, 4] {
        let mut renderer = PlainRendererConfig {
            sample_count,
            depth_test: true,
        }
        .bind(gpu.adapter(), &device, &queue)
        .unwrap()
        .create_renderer();
        for (clears, expected) in [
            (vec![], RED),
            (vec![1], RED),
            (vec![2], BLUE),
            (vec![3], BLUE),
        ] {
            scene.depth_clear_before = clears;
            render(&mut renderer, &scene, &target, [64.; 2]);
            let image = pixels(&device, &queue, &target);
            assert_eq!(pixel(&image, 16, 32), RED);
            assert_eq!(pixel(&image, 48, 32), expected);
        }
    }
    assert!(futures::executor::block_on(validation.pop()).is_none());
}

#[test]
fn crossing_planes_use_per_sample_depth_across_phases_only_when_enabled() {
    let _serial = gpu_test_lock();
    let gpu = futures::executor::block_on(Gpu::new(gpu_descriptor())).expect("real GPU required");
    let (device, queue) = gpu.context().expect("GPU ready");
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let target = output(&device);
    for sample_count in [1, 4] {
        for depth_test in [false, true] {
            let mut renderer = PlainRendererConfig {
                sample_count,
                depth_test,
            }
            .bind(gpu.adapter(), &device, &queue)
            .expect("portable sample count")
            .create_renderer();
            let mut scene = Scene::default();
            let quad = scene
                .resources
                .insert_mesh(sources::unit_quad())
                .expect("quad");
            let red = color(&mut scene, RED);
            let blue = scene
                .resources
                .insert_texture(TextureSource::per_object(
                    TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
                    move |mut c| {
                        assert_eq!(c.object_to_clip[(2, 3)], if depth_test { 1. } else { 0. });
                        assert_eq!(c.object_to_clip[(3, 3)], 2.);
                        upload_texture(&mut c.gpu, &c.target, &BLUE)
                    },
                ))
                .expect("blue");
            // Cross at the center of pixel 32 so MSAA resolves both surfaces.
            let mut slope = plane(-0.5 / 64.);
            slope[(2, 0)] = 1.;
            scene.phases = vec![
                Phase {
                    objects: vec![Object::new(quad, red, slope)],
                },
                Phase {
                    objects: vec![Object::new(quad, blue, plane(0.5) * 2.)],
                },
            ];
            render(&mut renderer, &scene, &target, [64.; 2]);
            let image = pixels(&device, &queue, &target);
            assert_eq!(pixel(&image, 8, 32), if depth_test { RED } else { BLUE });
            assert_eq!(pixel(&image, 56, 32), BLUE);
            if depth_test && sample_count == 4 {
                close(pixel(&image, 32, 32), [128, 0, 128, 255]);
            }
            let base = if sample_count == 1 { 14 } else { 64 };
            let depth = if depth_test {
                4 * u64::from(sample_count)
            } else {
                0
            };
            assert_eq!(renderer.stats().working_bytes, 64 * 64 * (base + depth));

            // A new frame clears depth. Equal depths retain order, and clipping
            // outside [0, w] is opt-in just like depth testing.
            let solid_blue = color(&mut scene, BLUE);
            scene.phases = vec![Phase {
                objects: vec![
                    Object::new(quad, red, plane(1.)),
                    Object::new(quad, solid_blue, plane(1.)),
                    Object::new(quad, red, plane(2.)),
                ],
            }];
            let initial = target.create_view(&Default::default());
            let next = output(&device);
            renderer
                .render(
                    &scene,
                    PlainTarget {
                        region: TextureRegion::whole(
                            &next.create_view(&Default::default()),
                            next.format(),
                        )
                        .expect("target"),
                        logical_size: [64.; 2],
                        clear: wgpu::Color::BLACK,
                        initial: Some(
                            TextureRegion::whole(&initial, target.format()).expect("initial"),
                        ),
                    },
                )
                .expect("initial image");
            let image = pixels(&device, &queue, &next);
            assert_eq!(pixel(&image, 8, 32), if depth_test { BLUE } else { RED });
        }
    }
    assert!(futures::executor::block_on(validation.pop()).is_none());
}

#[test]
fn transparent_fragments_and_mask_holes_leave_depth_untouched() {
    let _serial = gpu_test_lock();
    let gpu = futures::executor::block_on(Gpu::new(gpu_descriptor())).expect("real GPU required");
    let (device, queue) = gpu.context().expect("GPU ready");
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let target = output(&device);
    let mut scene = Scene::default();
    let quad = scene
        .resources
        .insert_mesh(sources::unit_quad())
        .expect("quad");
    let red = color(&mut scene, RED);
    let blue = color(&mut scene, BLUE);
    let transparent = color(&mut scene, [0; 4]);
    let left = scene
        .resources
        .insert_mask(MaskSource::new(
            TextureDescriptor::fixed([2, 1], wgpu::TextureFormat::R8Unorm),
            |mut c| upload_texture(&mut c.gpu, &c.target, &[255, 0]),
        ))
        .expect("mask");
    // The left half covers the screen at an arbitrary mask Z. A near red
    // object must block blue only where its screen mask has coverage.
    scene.pixel_masks.push(PixelMask {
        mesh: quad,
        texture: left,
        transform: plane(5.),
        parent: None,
    });
    let mut masked = Object::new(quad, red, plane(0.25));
    masked.mask = Some(PixelMaskIndex(0));
    scene.phases.push(Phase {
        objects: vec![
            Object::new(quad, transparent, plane(0.)),
            masked,
            Object::new(quad, blue, plane(0.75)),
        ],
    });
    for sample_count in [1, 4] {
        let mut renderer = PlainRendererConfig {
            sample_count,
            depth_test: true,
        }
        .bind(gpu.adapter(), &device, &queue)
        .expect("portable sample count")
        .create_renderer();
        render(&mut renderer, &scene, &target, [64.; 2]);
        let image = pixels(&device, &queue, &target);
        assert_eq!(pixel(&image, 8, 32), RED);
        assert_eq!(pixel(&image, 56, 32), BLUE);
    }
    assert!(futures::executor::block_on(validation.pop()).is_none());
}
