//! Records one frame without submitting it. The facade submits only after all
//! CPU callbacks succeed; resource publication follows the same boundary.
use crate::RenderHistory;
use crate::compositor::plan::{DrawOp, DrawPlan};
use crate::{
    PlainError, PlainRendererConfig, PlainTarget, RenderStats, compositor::*, plan::FramePlan,
    resources::*,
};
use render_interface::*;

/// An unwind is transported to the submission owner only after the encoder is
/// discarded and compositor workspace is recovered. It is resumed there, never
/// changed into a successful render or a provider's ordinary PrepareError.
pub(crate) enum FrameFailure {
    Recording(PlainError),
    Unwind(Box<dyn std::any::Any + Send>),
}
impl From<PlainError> for FrameFailure {
    fn from(error: PlainError) -> Self {
        Self::Recording(error)
    }
}
pub(crate) struct Surfaces {
    pub(crate) size: [u32; 2],
    pub(crate) working_bytes: u64,
    resolved_color: wgpu::TextureView,
    multisampled_color: Option<wgpu::TextureView>,
    depth: Option<wgpu::TextureView>,
    masks: [wgpu::TextureView; 6],
}
impl Surfaces {
    fn snapshot<'a>(
        &'a self,
        logical_size: [f32; 2],
        resolved: &'a wgpu::TextureView,
    ) -> Result<RenderSnapshot<'a>, PrepareError> {
        let color = self.multisampled_color.as_ref().unwrap_or(resolved);
        let depth = self
            .depth
            .as_ref()
            .map(|view| SnapshotTexture::whole(view, DEPTH))
            .transpose()?;
        RenderSnapshot::from_textures(SnapshotTexture::whole(color, COLOR)?, depth, logical_size)
    }

    pub(crate) fn new(device: &wgpu::Device, size: [u32; 2], config: PlainRendererConfig) -> Self {
        use wgpu::TextureUsages as Usage;
        let sample_count = config.sample_count;
        let pixels = u64::from(size[0]) * u64::from(size[1]);
        let mut working_bytes = 0;
        let mut attachment = |label, format: wgpu::TextureFormat, sample_count, usage| {
            let bytes = format
                .block_copy_size(None)
                .expect("uncompressed attachment format");
            working_bytes += pixels * u64::from(sample_count) * u64::from(bytes);
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: extent(size),
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: Usage::RENDER_ATTACHMENT | usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        Self {
            size,
            resolved_color: attachment(
                "plain renderer resolved color",
                COLOR,
                1,
                Usage::TEXTURE_BINDING | Usage::COPY_SRC,
            ),
            multisampled_color: (sample_count > 1).then(|| {
                attachment(
                    "plain renderer MSAA color",
                    COLOR,
                    sample_count,
                    Usage::TEXTURE_BINDING,
                )
            }),
            depth: config.depth_test.then(|| {
                attachment(
                    "plain renderer depth",
                    DEPTH,
                    sample_count,
                    Usage::TEXTURE_BINDING,
                )
            }),
            masks: std::array::from_fn(|_| {
                attachment(
                    "plain renderer screen mask",
                    COVERAGE,
                    sample_count,
                    Usage::TEXTURE_BINDING,
                )
            }),
            working_bytes,
        }
    }
}
#[allow(clippy::too_many_arguments)] // Explicitly borrowed, separately owned subsystems.
pub(crate) fn encode(
    device: &std::sync::Arc<wgpu::Device>,
    compositor: &mut Compositor,
    resources: &mut ResourceStore,
    scene: &Scene,
    plan: &FramePlan,
    target: PlainTarget<'_>,
    s: &Surfaces,
    stats: &mut RenderStats,
    history: Option<&RenderHistory>,
) -> Result<(DrawFrame, RenderHistory), FrameFailure> {
    // Taking only the reusable CPU plan avoids borrowing the compositor through
    // its own draw calls. Both success and every ordinary error restore it.
    let mut draw_plan = std::mem::take(&mut compositor.draw_plan);
    let result = match draw_plan.rebuild(
        scene,
        target.logical_size,
        s.size,
        compositor.config.depth_test,
    ) {
        Ok(()) => {
            let staged = history
                .map(|h| {
                    h.stage(
                        device,
                        compositor.config,
                        scene,
                        &target,
                        plan,
                        &mut draw_plan,
                    )
                })
                .unwrap_or_default();
            encode_planned(
                device, compositor, resources, scene, plan, &draw_plan, target, s, stats, &staged,
            )
            .map(|frame| (frame, staged))
        }
        Err(error) => Err(error.into()),
    };
    compositor.draw_plan = draw_plan;
    if result.is_err() {
        compositor.clear_bind_groups();
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn encode_planned(
    device: &wgpu::Device,
    compositor: &mut Compositor,
    resources: &mut ResourceStore,
    scene: &Scene,
    plan: &FramePlan,
    draw_plan: &DrawPlan,
    target: PlainTarget<'_>,
    s: &Surfaces,
    stats: &mut RenderStats,
    history: &RenderHistory,
) -> Result<DrawFrame, FrameFailure> {
    let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment);
    let stride = PARAMETER_BYTES
        .checked_add(alignment.saturating_sub(1))
        .and_then(|size| size.checked_div(alignment))
        .and_then(|units| units.checked_mul(alignment))
        .ok_or_else(|| PlainError::Invalid("draw parameter alignment overflow".into()))?;
    let uniform_count = draw_plan
        .uniform_count
        .checked_add(usize::from(target.initial.is_some()))
        .and_then(|count| count.checked_add(1))
        .and_then(|count| u64::try_from(count).ok())
        .ok_or_else(|| PlainError::Invalid("draw operation count overflow".into()))?;
    let uniform_size = stride
        .checked_mul(uniform_count)
        .ok_or_else(|| PlainError::Invalid("draw parameter capacity overflow".into()))?;
    if uniform_size > device.limits().max_buffer_size || uniform_size > u64::from(u32::MAX) {
        return Err(PlainError::Invalid("too many draw parameters".into()).into());
    }
    if compositor
        .parameter_buffer
        .as_ref()
        .is_none_or(|buffer| buffer.size() < uniform_size)
    {
        // Bind groups include the uniform arena even though their view key
        // does not. Replacing that arena invalidates every cached binding.
        compositor.clear_bind_groups();
        compositor.parameter_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reusable frame parameter arena"),
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
    let mut frame = DrawFrame {
        encoder: device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("plain renderer frame"),
        }),
        uniforms: compositor
            .parameter_buffer
            .as_ref()
            .expect("arena was allocated")
            .clone(),
        storage: compositor.take_workspace(),
        stride: stride as usize,
        destination: None,
        batches: 0,
    };
    // record_operations invokes source callbacks. AssertUnwindSafe is justified
    // by discarding the encoder, rolling back provisional residents, and restoring
    // the taken workspace before the panic leaves the renderer.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        record_operations(
            device, compositor, resources, scene, plan, draw_plan, target, s, stats, &mut frame,
            history,
        )
    }));
    let result = match result {
        Ok(result) => result.map_err(FrameFailure::Recording),
        Err(payload) => Err(FrameFailure::Unwind(payload)),
    };
    // These counters describe recording work, including work later discarded on
    // a CPU preparation error. They are not a receipt of GPU execution.
    stats.draw_batches = frame.batches;
    stats.bind_groups = frame.storage.bind_groups_created;
    if let Err(error) = result {
        // Discard recorded GPU work before making its CPU workspace available
        // again. Source-generated resident leases are rolled back by the facade.
        drop(frame.encoder);
        compositor.abort_workspace(frame.storage);
        return Err(error);
    }
    if frame.storage.bytes.len() as u64 != uniform_size {
        drop(frame.encoder);
        compositor.abort_workspace(frame.storage);
        return Err(
            PlainError::Invalid("draw plan and recorded uniform count differ".into()).into(),
        );
    }
    Ok(frame)
}

#[allow(clippy::too_many_arguments)]
fn record_operations(
    device: &wgpu::Device,
    compositor: &mut Compositor,
    resources: &mut ResourceStore,
    scene: &Scene,
    plan: &FramePlan,
    draw_plan: &DrawPlan,
    target: PlainTarget<'_>,
    s: &Surfaces,
    stats: &mut RenderStats,
    frame: &mut DrawFrame,
    history: &RenderHistory,
) -> Result<(), PlainError> {
    let resolved = history.resolved_target(&s.resolved_color);
    let surfaces = s
        .snapshot(target.logical_size, resolved)
        .map_err(|e| PlainError::Invalid(e.to_string()))?;

    // Resolve exactly once on the last pass writing color. Trailing empty
    // phases, culled objects and depth-only clears do not write color.
    let unchanged = history.redrawn_regions() == Some(&[]);
    let resolve = s
        .multisampled_color
        .as_ref()
        .filter(|_| !unchanged)
        .map(|_| resolved);
    let last_object = resolve.and_then(|_| {
        draw_plan
            .phases
            .iter()
            .enumerate()
            .rev()
            .find_map(|(phase, ops)| {
                ops.iter()
                    .rposition(|op| matches!(op, DrawOp::Object { .. }))
                    .map(|op| (phase, op))
            })
    });
    let color_target = PassTarget::whole(surfaces.color().view(), s.size, s.depth.as_ref());
    let mask_targets = s
        .masks
        .each_ref()
        .map(|view| PassTarget::whole(view, s.size, None));
    // Even with no damage a cold shared source may read the phase-zero
    // snapshot. On a warm replay only the final output pass is needed.
    if !unchanged
        || plan.phases.iter().any(|p| {
            p.meshes.iter().any(|id| !resources.meshes.contains_key(id))
                || p.textures
                    .iter()
                    .any(|id| !resources.textures.contains_key(id))
                || p.masks.iter().any(|id| !resources.masks.contains_key(id))
        })
    {
        clear(
            &mut frame.encoder,
            &color_target,
            if target.initial.is_none() && last_object.is_none() {
                resolve
            } else {
                None
            },
            target.clear,
        );
    }
    let mut camera_index = 0;
    let mut offset = 0;
    let full = Matrix4::new(
        2., 0., 0., -1., 0., -2., 0., 1., 0., 0., 0., 0., 0., 0., 0., 1.,
    );
    if let Some(initial) = target.initial {
        // Draw at the depth clear value so even far-plane objects can cover it.
        let mut background = full;
        background[(2, 3)] = 1.0;
        compositor.draw(
            frame,
            &color_target,
            &compositor.color.plain,
            &compositor.quad,
            initial.into(),
            None,
            Params {
                transform: background,
                opacity: 1.,
                flags: INITIAL_IMAGE,
            },
            None,
            None,
        );
        flush_resolving(frame, resolve.filter(|_| last_object.is_none()));
    }
    for (phase_index, ((phase, preparation), operations)) in scene
        .phases
        .iter()
        .zip(&plan.phases)
        .zip(&draw_plan.phases)
        .enumerate()
    {
        let snapshot = surfaces.with_camera(&draw_plan.cameras[camera_index]);
        // Every generator records its reads before any draw in this phase.
        // Therefore queue/encoder order freezes the accumulated image for
        // those reads; no full-image snapshot copy is necessary. Source
        // output textures are separate from this input and cannot mutate it.
        // Prepare all resources before drawing any object of this phase.
        for id in &preparation.meshes {
            resources.prepare_mesh(scene, *id, &mut frame.encoder, snapshot)?;
        }
        for id in &preparation.textures {
            resources.prepare_texture(scene, *id, &mut frame.encoder, snapshot)?;
        }
        for id in &preparation.masks {
            resources.prepare_mask(scene, *id, &mut frame.encoder, snapshot)?;
        }
        let mut object_textures: Vec<Option<Image>> = if preparation.object_textures.is_empty() {
            Vec::new()
        } else {
            std::iter::repeat_with(|| None)
                .take(phase.objects.len())
                .collect()
        };
        for &object_index in &preparation.object_textures {
            let object = &phase.objects[object_index];
            let object_camera = scene
                .camera_changes
                .partition_point(|change| change.before <= offset + object_index);
            let image = resources.prepare_object_texture(
                scene,
                object.texture,
                draw_plan.cameras[object_camera].object_to_clip(object.transform),
                &mut frame.encoder,
                snapshot,
            )?;
            object_textures[object_index] = Some(image);
        }
        for (op_index, operation) in operations.iter().enumerate() {
            match *operation {
                DrawOp::Camera(index) => camera_index = index,
                DrawOp::ClearDepth => {
                    flush(frame);
                    clear_depth(&mut frame.encoder, &color_target);
                }
                DrawOp::ClearMask { slot, scissor } => {
                    compositor.draw(
                        frame,
                        &mask_targets[slot],
                        &compositor.clear_pipeline,
                        &compositor.quad,
                        (&compositor.white).into(),
                        None,
                        Params {
                            transform: full,
                            opacity: 0.,
                            flags: 0,
                        },
                        Some(scissor),
                        None,
                    );
                }
                DrawOp::Mask {
                    index,
                    slot,
                    parent,
                    scissor,
                } => {
                    let node = &scene.pixel_masks[index];
                    compositor.draw(
                        frame,
                        &mask_targets[slot],
                        &compositor.mask_pipeline,
                        &resources.meshes[&node.mesh].value,
                        (&resources.masks[&node.texture].value).into(),
                        parent.map(|slot| &s.masks[slot]),
                        Params {
                            transform: {
                                let mut m =
                                    draw_plan.cameras[camera_index].object_to_clip(node.transform);
                                m.row_mut(2).fill(0.);
                                m
                            },
                            opacity: 1.,
                            flags: u32::from(parent.is_some()),
                        },
                        Some(scissor),
                        None,
                    );
                    stats.mask_passes += 1;
                }
                DrawOp::Object {
                    index,
                    screen_mask,
                    local_mask,
                    scissor,
                } => {
                    let object = &phase.objects[index];
                    let local_mask = local_mask.map(|index| {
                        ImageRef::from(&resources.masks[&scene.pixel_masks[index].texture].value)
                    });
                    let image_ref: ImageRef<'_> = object_textures
                        .get(index)
                        .and_then(Option::as_ref)
                        .unwrap_or_else(|| &resources.textures[&object.texture].value)
                        .into();
                    let colors = if object.render_mode == RenderMode::Transparent {
                        compositor.transparent.as_ref().unwrap_or(&compositor.color)
                    } else {
                        &compositor.color
                    };
                    let pipeline = if screen_mask.is_some() {
                        &colors.masked
                    } else {
                        &colors.plain
                    };
                    compositor.draw(
                        frame,
                        &color_target,
                        pipeline,
                        &resources.meshes[&object.mesh].value,
                        image_ref,
                        screen_mask.map(|slot| &s.masks[slot]),
                        Params {
                            transform: draw_plan.cameras[camera_index]
                                .object_to_clip(object.transform),
                            opacity: object.opacity,
                            flags: u32::from(screen_mask.is_some())
                                | if local_mask.is_some() { 2 } else { 0 },
                        },
                        Some(scissor),
                        local_mask,
                    );
                    stats.draw_calls += 1;
                    if last_object == Some((phase_index, op_index)) {
                        flush_resolving(frame, resolve);
                    }
                }
            }
        }
        flush(frame);
        offset += phase.objects.len();
        for image in object_textures.into_iter().flatten() {
            resources.return_transient_texture(image);
        }
    }
    let color_region = TextureRegion::whole(history.output(&mut frame.encoder, resolved), COLOR)
        .expect("the resolved accumulation image is single-sampled");
    let format = target.region.view_format();
    let output = compositor
        .outputs
        .entry(format)
        .or_insert_with(|| {
            pipeline(
                device,
                &compositor.pipeline_layout,
                &compositor.shader,
                format.into(),
                "color",
                1,
                DepthAccess::Off,
            )
        })
        .clone();
    // The cleared accumulation image defines every pixel, even for an empty
    // scene. Replace exactly the destination region and Load the attachment to
    // preserve its other pixels; an attachment-wide clear would destroy them.
    compositor.draw(
        frame,
        &PassTarget::from(target.region),
        &output,
        &compositor.quad,
        color_region.into(),
        None,
        Params {
            transform: full,
            opacity: 1.,
            flags: 0,
        },
        None,
        None,
    );
    flush(frame);
    stats.draw_batches = frame.batches;
    stats.bind_groups = frame.storage.bind_groups_created;
    Ok(())
}
