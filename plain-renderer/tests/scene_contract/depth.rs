use super::*;

const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

fn plane(z: f32) -> Matrix4<f32> {
    let mut transform = rect(0., 0., 64., 64.);
    transform[(2, 3)] = z;
    transform
}

#[test]
fn switching_settings_preserves_residency_and_rejects_invalid_changes_atomically() {
    let _serial = gpu_test_lock();
    let gpu = futures::executor::block_on(Gpu::new(gpu_descriptor())).expect("real GPU required");
    let (device, queue) = gpu.context().unwrap();
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let target = output(&device);
    let mut scene = Scene::default();
    let mesh = scene.resources.insert_mesh(sources::unit_quad()).unwrap();
    let red = color(&mut scene, RED);
    let blue = color(&mut scene, BLUE);
    scene.phases.push(Phase {
        objects: vec![
            Object::new(mesh, red, plane(0.25)),
            Object::new(mesh, blue, plane(0.75)),
        ],
    });
    let mut renderer = PlainRenderer::new(&device, &queue);
    for (i, (sample_count, depth_test)) in [
        (1, false),
        (4, true),
        (1, false),
        (4, true),
        (4, false),
        (1, true),
    ]
    .into_iter()
    .enumerate()
    {
        let config = PlainRendererConfig {
            sample_count,
            depth_test,
        };
        renderer.set_config(gpu.adapter(), config).unwrap();
        assert!(
            renderer
                .set_config(
                    gpu.adapter(),
                    PlainRendererConfig {
                        sample_count: 3,
                        depth_test: !depth_test,
                    }
                )
                .is_err()
        );
        render(&mut renderer, &scene, &target, [64.; 2]);
        let image = pixels(&device, &queue, &target);
        assert_eq!(pixel(&image, 32, 32), if depth_test { RED } else { BLUE });
        // Resolved RGBA16F, optional MSAA colour, six R8 masks and optional
        // Depth32Float. After the first frame the previous set is retained.
        let bytes_per_pixel = [14, 80 + 14, 14 + 80, 80 + 14, 64 + 80, 18 + 64];
        assert_eq!(renderer.stats().working_bytes, 64 * 64 * bytes_per_pixel[i]);
        if i > 0 {
            assert_eq!(renderer.stats().prepared, 0);
            assert!(renderer.stats().cache_hits >= 3);
        }
    }
    assert!(futures::executor::block_on(validation.pop()).is_none());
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
fn backdrop_reads_matching_color_and_depth_samples_before_phase_start_clear() {
    let _serial = gpu_test_lock();
    let gpu = futures::executor::block_on(Gpu::new(gpu_descriptor())).expect("real GPU required");
    let (device, queue) = gpu.context().expect("GPU ready");
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let target = output(&device);
    for sample_count in [1, 4] {
        let mut renderer = PlainRendererConfig {
            sample_count,
            depth_test: true,
        }
        .bind(gpu.adapter(), &device, &queue)
        .unwrap()
        .create_renderer();
        let mut scene = Scene {
            depth_range: Some(DepthRange::new(-10., 10.)),
            depth_clear_before: vec![1, 2],
            ..Default::default()
        };
        let quad = scene.resources.insert_mesh(sources::unit_quad()).unwrap();
        let triangle = scene
            .resources
            .insert_mesh(effects::compute_triangle())
            .unwrap();
        let red = color(&mut scene, RED);
        let mut desc = TextureDescriptor::fixed([64, 64], wgpu::TextureFormat::Rgba8Unorm);
        desc.usages = wgpu::TextureUsages::STORAGE_BINDING;
        let probe = scene
            .resources
            .insert_texture(TextureSource::new(desc, move |c| {
                let snapshot = c.gpu.snapshot;
                let depth = snapshot.depth().expect("depth testing enabled");
                assert_eq!(snapshot.color().sample_count(), sample_count);
                assert_eq!(depth.sample_count(), sample_count);
                let ms = if sample_count == 1 {
                    ""
                } else {
                    "multisampled_"
                };
                // Red samples have normalized Z = 0.25. Uncovered samples are
                // black at Z = 1. Report mismatches in blue and coverage in green.
                let source = format!(
                    r#"
@group(0) @binding(0) var color: texture_{ms}2d<f32>;
@group(0) @binding(1) var depth: texture_depth_{ms}2d;
@group(0) @binding(2) var result: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let p = vec2<i32>(id.xy);
    var covered = 0.;
    var error = 0.;
    for (var i = 0; i < {sample_count}; i++) {{
        let r = textureLoad(color, p, i).r;
        let z = textureLoad(depth, p, i);
        if z != 1. - r * 0.75 {{ error = 1.; }}
        covered += r;
    }}
    textureStore(result, p, vec4<f32>(0., covered / {sample_count}., error, 1.));
}}
"#
                );
                let module = c
                    .gpu
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: None,
                        source: wgpu::ShaderSource::Wgsl(source.into()),
                    });
                let pipeline =
                    c.gpu
                        .device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: None,
                            layout: None,
                            module: &module,
                            entry_point: Some("main"),
                            compilation_options: Default::default(),
                            cache: None,
                        });
                let views = [
                    snapshot.color().view(),
                    depth.view(),
                    c.target.region.view(),
                ];
                let group = c.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[0, 1, 2].map(|binding| wgpu::BindGroupEntry {
                        binding,
                        resource: wgpu::BindingResource::TextureView(views[binding as usize]),
                    }),
                });
                let mut pass = c.gpu.encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(8, 8, 1);
                Ok(())
            }))
            .unwrap();
        scene.phases = vec![
            Phase {
                objects: vec![Object::new(triangle, red, plane(-5.))],
            },
            Phase {
                objects: vec![
                    Object::new(quad, probe, plane(5.)),
                    // A trailing depth-only clear must not lose the final resolve.
                    Object::new(quad, red, rect(100., 0., 64., 64.)),
                ],
            },
            Phase::default(),
        ];
        render(&mut renderer, &scene, &target, [64.; 2]);
        let image = pixels(&device, &queue, &target);
        assert_eq!(pixel(&image, 8, 8), [0, 255, 0, 255]);
        assert_eq!(pixel(&image, 48, 48), [0, 0, 0, 255]);
        assert!(image.chunks_exact(4).all(|p| p[2] == 0));
        if sample_count == 4 {
            assert!((1..255).contains(&pixel(&image, 31, 32)[1]));
        }
        assert_eq!(renderer.stats().snapshot_copies, 0);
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

#[test]
fn transparent_objects_sort_without_occluding_later_draws() {
    let _serial = gpu_test_lock();
    let gpu = futures::executor::block_on(Gpu::new(gpu_descriptor())).unwrap();
    let (device, queue) = gpu.context().unwrap();
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let target = output(&device);
    let mut scene = Scene::default();
    let quad = scene.resources.insert_mesh(sources::unit_quad()).unwrap();
    let red = color(&mut scene, RED);
    let blue = color(&mut scene, BLUE);
    let green = color(&mut scene, [0, 255, 0, 255]);
    let mask = coverage(&mut scene, 255);
    scene.pixel_masks.push(PixelMask {
        mesh: quad,
        texture: mask,
        transform: plane(0.),
        parent: None,
    });
    let mut near = Object::new(quad, red, plane(0.2));
    near.render_mode = RenderMode::Transparent;
    near.opacity = 0.5;
    near.mask = Some(PixelMaskIndex(0));
    let mut far = Object::new(quad, blue, plane(0.6));
    far.render_mode = RenderMode::Transparent;
    far.opacity = 0.5;
    let mut background = Object::new(quad, green, plane(0.8));
    background.render_mode = RenderMode::Opaque;
    let mut occluder = Object::new(quad, green, plane(0.1));
    occluder.render_mode = RenderMode::Opaque;
    occluder.transform[(0, 0)] = 16.;
    let mut later = Object::new(quad, blue, plane(0.7));
    later.transform[(0, 3)] = 48.;
    scene.phases = vec![
        Phase {
            objects: vec![near, far, background, occluder],
        },
        Phase {
            objects: vec![later],
        },
    ];
    for sample_count in [1, 4] {
        for depth_test in [true, false] {
            let mut renderer = PlainRendererConfig {
                sample_count,
                depth_test,
            }
            .bind(gpu.adapter(), &device, &queue)
            .unwrap()
            .create_renderer();
            render(&mut renderer, &scene, &target, [64.; 2]);
            let image = pixels(&device, &queue, &target);
            assert_eq!(pixel(&image, 8, 32), [0, 255, 0, 255]);
            close(
                pixel(&image, 32, 32),
                if depth_test {
                    [128, 64, 64, 255]
                } else {
                    [0, 255, 0, 255]
                },
            );
            assert_eq!(pixel(&image, 56, 32), BLUE);
        }
    }
    assert!(futures::executor::block_on(validation.pop()).is_none());
}

#[test]
fn camera_switch_reprojects_masks_and_sources_even_without_depth_testing() {
    let _serial = gpu_test_lock();
    let gpu = futures::executor::block_on(Gpu::new(gpu_descriptor())).expect("real GPU required");
    let (device, queue) = gpu.context().unwrap();
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let target = output(&device);
    let mut scene = Scene {
        camera: Camera::perspective_ui([64.; 2], 32.),
        depth_range: Some(DepthRange::new(1., 100.)),
        camera_changes: vec![CameraChange {
            before: 1,
            camera: Camera::default(),
            depth_range: Some(DepthRange::new(-50., 50.)),
        }],
        ..Default::default()
    };
    let quad = scene.resources.insert_mesh(sources::unit_quad()).unwrap();
    let mask = coverage(&mut scene, 255);
    let red = color(&mut scene, RED);
    let blue = scene
        .resources
        .insert_texture(TextureSource::per_object(
            TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
            |mut c| {
                assert_eq!(c.object_to_clip[(3, 3)], 1.);
                assert_eq!(
                    c.gpu.snapshot.camera().unwrap().world_to_clip()[(3, 3)],
                    32.
                );
                upload_texture(&mut c.gpu, &c.target, &BLUE)
            },
        ))
        .unwrap();
    let mut left = plane(32.);
    left[(0, 0)] = 32.;
    scene.pixel_masks.push(PixelMask {
        mesh: quad,
        texture: mask,
        transform: left,
        parent: None,
    });
    let mut first = Object::new(quad, red, plane(32.));
    first.mask = Some(PixelMaskIndex(0));
    let mut second = Object::new(quad, blue, plane(32.));
    second.mask = first.mask;
    second.transform[(0, 0)] = 12.;
    scene.phases.push(Phase {
        objects: vec![first, second],
    });
    for depth_test in [false, true] {
        let mut renderer = PlainRendererConfig {
            sample_count: 4,
            depth_test,
        }
        .bind(gpu.adapter(), &device, &queue)
        .unwrap()
        .create_renderer();
        render(&mut renderer, &scene, &target, [64.; 2]);
        let image = pixels(&device, &queue, &target);
        assert_eq!(pixel(&image, 6, 32), BLUE);
        assert_eq!(pixel(&image, 14, 32), [0, 0, 0, 255]);
        assert_eq!(pixel(&image, 20, 32), RED);
        assert_eq!(pixel(&image, 36, 32), [0, 0, 0, 255]);
    }
    assert!(futures::executor::block_on(validation.pop()).is_none());
}
