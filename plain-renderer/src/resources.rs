//! GPU residency keyed by immutable content IDs. Definitions remain in the borrowed Scene.
//! New entries are provisional until submission. A CPU recording failure discards every
//! entry produced by that recording, leaving previously submitted content intact.
use render_interface::*;
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
};

use crate::PlainError;
mod cache;
pub(crate) mod placement;
pub(crate) mod relocation;
mod scratch;
use cache::{CachePolicy, Candidate, Lru, ResourceKey};
use placement::{AtlasConfig, BufferClass, BufferLease, Placement, PlacementStats, TextureLease};
use scratch::ScratchPool;

#[cfg(test)]
mod accounting_tests;

#[derive(Default)]
pub(crate) struct ResourceStats {
    pub(crate) prepared: usize,
    pub(crate) cache_hits: usize,
    pub(crate) evicted: usize,
    pub(crate) output_texture_allocations: usize,
    pub(crate) output_buffer_allocations: usize,
    pub(crate) preparation_texture_copies: usize,
    pub(crate) preparation_buffer_copies: usize,
}

/// Reused CPU validation sets, cleared for each Scene validation. Membership is
/// not persistent validation: the same immutable ID is checked again next frame.
#[derive(Default)]
pub(crate) struct ValidationScratch {
    pub(crate) meshes: HashSet<MeshId>,
    pub(crate) textures: HashSet<TextureId>,
    pub(crate) masks: HashSet<MaskId>,
}

impl ValidationScratch {
    pub(crate) fn clear(&mut self) {
        self.meshes.clear();
        self.textures.clear();
        self.masks.clear();
    }
}

/// Updating the resident maps also updates these totals. Provisional entries
/// count while recording and are subtracted by abort; relocation changes only
/// dedicated placement contributions, never the logical-content total.
#[derive(Default)]
struct ResidentAccounting {
    bytes: u64,
    dedicated: PlacementStats,
}

impl ResidentAccounting {
    fn insert(&mut self, bytes: u64, dedicated: PlacementStats) {
        self.bytes += bytes;
        self.add_placement(dedicated);
    }

    fn remove(&mut self, bytes: u64, dedicated: PlacementStats) {
        self.bytes -= bytes;
        self.remove_placement(dedicated);
    }

    fn add_placement(&mut self, stats: PlacementStats) {
        self.dedicated.texture_pages += stats.texture_pages;
        self.dedicated.mesh_pages += stats.mesh_pages;
        self.dedicated.reserved_texture_bytes += stats.reserved_texture_bytes;
        self.dedicated.reserved_mesh_bytes += stats.reserved_mesh_bytes;
        self.dedicated.live_texture_bytes += stats.live_texture_bytes;
        self.dedicated.live_mesh_bytes += stats.live_mesh_bytes;
    }

    fn remove_placement(&mut self, stats: PlacementStats) {
        self.dedicated.texture_pages -= stats.texture_pages;
        self.dedicated.mesh_pages -= stats.mesh_pages;
        self.dedicated.reserved_texture_bytes -= stats.reserved_texture_bytes;
        self.dedicated.reserved_mesh_bytes -= stats.reserved_mesh_bytes;
        self.dedicated.live_texture_bytes -= stats.live_texture_bytes;
        self.dedicated.live_mesh_bytes -= stats.live_mesh_bytes;
    }
}

fn dedicated_image(image: &Image) -> PlacementStats {
    if image.texture_lease.is_some() {
        return PlacementStats::default();
    }
    let bytes = image.bytes();
    PlacementStats {
        texture_pages: 1,
        reserved_texture_bytes: bytes,
        live_texture_bytes: bytes,
        ..Default::default()
    }
}

fn dedicated_mesh(mesh: &Mesh) -> PlacementStats {
    let mut stats = PlacementStats::default();
    if mesh.vertex_lease.is_none() {
        stats.mesh_pages += 1;
        stats.reserved_mesh_bytes += mesh.vertices.size();
        stats.live_mesh_bytes += mesh.vertex_range.end - mesh.vertex_range.start;
    }
    if let Some(indices) = &mesh.indices
        && mesh.index_lease.is_none()
    {
        stats.mesh_pages += 1;
        stats.reserved_mesh_bytes += indices.size();
        stats.live_mesh_bytes += mesh.index_range.end - mesh.index_range.start;
    }
    stats
}

/// Dedicated storage is a correctness/reference path and a fallback for callers
/// whose workload does not benefit from atlas packing. Neither mode changes IDs.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum PlacementMode {
    Dedicated,
    #[default]
    Atlas,
}
pub(crate) struct Entry<T> {
    pub(crate) value: T,
    pub(crate) bytes: u64,
    pub(crate) last_used: u64,
    pub(crate) created_frame: u64,
}
pub(crate) struct Mesh {
    pub(crate) desc: MeshDescriptor,
    pub(crate) vertices: wgpu::Buffer,
    pub(crate) indices: Option<wgpu::Buffer>,
    pub(crate) vertex_range: Range<u64>,
    pub(crate) index_range: Range<u64>,
    pub(crate) vertex_lease: Option<BufferLease>,
    pub(crate) index_lease: Option<BufferLease>,
}
pub(crate) fn resolved_texture_size(extent: TextureExtent) -> Option<[u32; 2]> {
    match extent {
        TextureExtent::Fixed([w, h]) => (w > 0 && h > 0).then_some([w, h]),
        TextureExtent::Scalable([w, h]) => {
            if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
                return None;
            }
            let pw = f64::from(w).ceil();
            let ph = f64::from(h).ceil();
            if pw > f64::from(u32::MAX) || ph > f64::from(u32::MAX) {
                return None;
            }
            Some([(pw as u32).max(1), (ph as u32).max(1)])
        }
    }
}

pub(crate) struct Image {
    pub(crate) desc: TextureDescriptor,
    pub(crate) texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) uv: [f32; 4],
    pub(crate) texture_lease: Option<TextureLease>,
}
impl Image {
    pub(crate) fn physical_size(&self) -> [u32; 2] {
        resolved_texture_size(self.desc.size)
            .expect("validated image descriptor has nonzero physical size")
    }
    pub(crate) fn target(&self) -> TextureTarget<'_> {
        let origin = self
            .texture_lease
            .as_ref()
            .map_or([0, 0], |lease| lease.origin);
        TextureTarget {
            desc: &self.desc,
            region: TextureRegion::new(
                &self.view,
                self.desc.format,
                origin,
                self.physical_size(),
            )
            .expect("resident and logical images own a validated colour region"),
        }
    }
    pub(crate) fn bytes(&self) -> u64 {
        let [w, h] = self.physical_size();
        u64::from(w)
            * u64::from(h)
            * match self.desc.format {
                wgpu::TextureFormat::R8Unorm => 1,
                wgpu::TextureFormat::Rgba16Float => 8,
                _ => 4,
            }
    }
}
pub(crate) fn extent([width, height]: [u32; 2]) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}
pub(crate) fn make_image(device: &wgpu::Device, desc: TextureDescriptor) -> Image {
    let size = resolved_texture_size(desc.size)
        .expect("validated image descriptor has nonzero physical size");
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("plain renderer image"),
        size: extent(size),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: desc.format,
        usage: desc.usages
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    Image {
        desc,
        texture,
        view,
        uv: [0., 0., 1., 1.],
        texture_lease: None,
    }
}
pub(crate) struct ResourceStore {
    pub(crate) meshes: HashMap<MeshId, Entry<Mesh>>,
    pub(crate) textures: HashMap<TextureId, Entry<Image>>,
    pub(crate) masks: HashMap<MaskId, Entry<Image>>,
    device: wgpu::Device,
    frame: u64,
    pub(crate) stats: ResourceStats,
    placement: Placement,
    config: AtlasConfig,
    mode: PlacementMode,
    scratch: ScratchPool,
    cache_policy: Lru,
    budget: u64,
    accounting: ResidentAccounting,
    pub(crate) validation: ValidationScratch,
    render_pass_cache: RegionRenderPassCache,
    // Reservations are owned before a provider can return Err or unwind. They
    // become normal residents only after preparation succeeds; abort explicitly
    // returns their leases, including a vertex reservation preceding index failure.
    pending_images: Vec<Image>,
    pending_meshes: Vec<Mesh>,
}
impl ResourceStore {
    pub(crate) fn plan_relocation(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        max_copy_bytes: u64,
    ) -> Result<relocation::RelocationPlan, PlainError> {
        relocation::RelocationPlan::build(
            &self.device,
            &self.meshes,
            &self.textures,
            &self.masks,
            self.config,
            self.mode,
            max_copy_bytes,
            encoder,
        )
    }
    pub(crate) fn commit_relocation(&mut self, plan: relocation::RelocationPlan) {
        // Source leases stay owned until the facade has submitted every copy.
        // Replace values and the complete registry together. Last-use metadata,
        // content IDs and source definitions are unaffected by physical movement.
        for (id, mesh) in plan.meshes {
            let entry = self
                .meshes
                .get_mut(&id)
                .expect("relocation retains resident mesh IDs");
            self.accounting
                .remove_placement(dedicated_mesh(&entry.value));
            self.accounting.add_placement(dedicated_mesh(&mesh));
            entry.value = mesh;
        }
        for (id, image) in plan.textures {
            let entry = self
                .textures
                .get_mut(&id)
                .expect("relocation retains resident texture IDs");
            self.accounting
                .remove_placement(dedicated_image(&entry.value));
            self.accounting.add_placement(dedicated_image(&image));
            entry.value = image;
        }
        for (id, image) in plan.masks {
            let entry = self
                .masks
                .get_mut(&id)
                .expect("relocation retains resident mask IDs");
            self.accounting
                .remove_placement(dedicated_image(&entry.value));
            self.accounting.add_placement(dedicated_image(&image));
            entry.value = image;
        }
        self.placement = plan.placement;
    }
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let config = AtlasConfig {
            texture_edge: 1024.min(device.limits().max_texture_dimension_2d),
            mesh_page_bytes: (256 * 1024).min(device.limits().max_buffer_size) & !3,
        };
        Self {
            meshes: HashMap::new(),
            textures: HashMap::new(),
            masks: HashMap::new(),
            device: device.clone(),
            frame: 0,
            stats: ResourceStats::default(),
            placement: Placement::new(config),
            config,
            mode: PlacementMode::Atlas,
            scratch: ScratchPool::new(),
            cache_policy: Lru,
            budget: 128 * 1024 * 1024,
            accounting: ResidentAccounting::default(),
            validation: ValidationScratch::default(),
            render_pass_cache: RegionRenderPassCache::new(device),
            pending_images: Vec::new(),
            pending_meshes: Vec::new(),
        }
    }
    pub(crate) fn begin(&mut self) -> Result<(), PlainError> {
        self.frame = self
            .frame
            .checked_add(1)
            .expect("renderer frame sequence exhausted");
        self.stats = ResourceStats::default();
        self.scratch.begin_frame()?;
        Ok(())
    }
    pub(crate) fn abort(&mut self) {
        let frame = self.frame;
        let meshes: Vec<_> = self
            .meshes
            .extract_if(|_, e| e.created_frame == frame)
            .map(|(_, e)| e)
            .collect();
        for mesh in meshes {
            self.release_mesh(mesh);
        }
        let images: Vec<_> = self
            .textures
            .extract_if(|_, e| e.created_frame == frame)
            .map(|(_, e)| e)
            .chain(
                self.masks
                    .extract_if(|_, e| e.created_frame == frame)
                    .map(|(_, e)| e),
            )
            .collect();
        for image in images {
            self.release_image(image);
        }
        while let Some(image) = self.pending_images.pop() {
            if let Some(lease) = image.texture_lease {
                self.placement
                    .release_texture(lease)
                    .expect("pending image owns a live reservation");
            }
        }
        while let Some(mesh) = self.pending_meshes.pop() {
            for lease in [mesh.vertex_lease, mesh.index_lease].into_iter().flatten() {
                self.placement
                    .release_buffer(lease)
                    .expect("pending mesh owns a live reservation");
            }
        }
        self.scratch.abort_checkouts();
    }
    pub(crate) fn clear(&mut self) {
        self.meshes.clear();
        self.textures.clear();
        self.masks.clear();
        self.pending_images.clear();
        self.pending_meshes.clear();
        self.accounting = ResidentAccounting::default();
        // Clearing all resident owners permits dropping the complete registry.
        // Submitted command buffers still retain their own GPU handles.
        self.placement = Placement::new(self.config);
        self.scratch.reset();
    }
    pub(crate) fn set_mode(&mut self, mode: PlacementMode) {
        if mode != self.mode {
            self.clear();
            self.mode = mode;
        }
    }
    pub(crate) fn placement_mode(&self) -> PlacementMode {
        self.mode
    }
    pub(crate) fn set_config(&mut self, config: AtlasConfig) -> Result<(), PlainError> {
        placement::validate_config(&self.device, config)?;
        self.config = config;
        self.clear();
        Ok(())
    }
    pub(crate) fn placement_stats(&self) -> PlacementStats {
        let mut stats = self.placement.stats();
        let dedicated = self.accounting.dedicated;
        stats.texture_pages += dedicated.texture_pages;
        stats.mesh_pages += dedicated.mesh_pages;
        stats.reserved_texture_bytes += dedicated.reserved_texture_bytes;
        stats.reserved_mesh_bytes += dedicated.reserved_mesh_bytes;
        stats.live_texture_bytes += dedicated.live_texture_bytes;
        stats.live_mesh_bytes += dedicated.live_mesh_bytes;
        stats
    }
    fn release_image(&mut self, entry: Entry<Image>) {
        self.accounting
            .remove(entry.bytes, dedicated_image(&entry.value));
        let image = entry.value;
        if let Some(lease) = image.texture_lease {
            self.placement
                .release_texture(lease)
                .expect("resident image owns a live placement lease");
        }
    }
    fn release_mesh(&mut self, entry: Entry<Mesh>) {
        self.accounting
            .remove(entry.bytes, dedicated_mesh(&entry.value));
        let mesh = entry.value;
        for lease in [mesh.vertex_lease, mesh.index_lease].into_iter().flatten() {
            self.placement
                .release_buffer(lease)
                .expect("resident mesh owns a live placement lease");
        }
    }
    pub(crate) fn cache_bytes(&self) -> u64 {
        self.accounting.bytes
    }
    pub(crate) fn set_budget(&mut self, bytes: u64) {
        self.budget = bytes;
    }
    pub(crate) fn set_scratch_budget(&mut self, bytes: u64) {
        self.scratch.set_budget(bytes);
    }
    pub(crate) fn scratch_stats(&self) -> scratch::ScratchStats {
        self.scratch.stats()
    }
    pub(crate) fn over_budget_bytes(&self) -> u64 {
        self.cache_bytes().saturating_sub(self.budget)
    }

    /// Called only after submission. Every resource referenced in any phase was
    /// marked used during preparation; no eviction can change its first snapshot.
    pub(crate) fn finish(&mut self, scene: &Scene) {
        let mut bytes = self.cache_bytes();
        if bytes <= self.budget {
            return;
        }
        let mut candidates = Vec::new();
        for (id, entry) in &self.meshes {
            if entry.last_used != self.frame {
                candidates.push(Candidate {
                    key: ResourceKey::Mesh(*id),
                    last_used: entry.last_used,
                    retention_hint: scene.resources.mesh(*id).is_some(),
                });
            }
        }
        for (id, entry) in &self.textures {
            if entry.last_used != self.frame {
                candidates.push(Candidate {
                    key: ResourceKey::Texture(*id),
                    last_used: entry.last_used,
                    retention_hint: scene.resources.texture(*id).is_some(),
                });
            }
        }
        for (id, entry) in &self.masks {
            if entry.last_used != self.frame {
                candidates.push(Candidate {
                    key: ResourceKey::Mask(*id),
                    last_used: entry.last_used,
                    retention_hint: scene.resources.mask(*id).is_some(),
                });
            }
        }
        self.cache_policy.order(&mut candidates);
        for candidate in candidates {
            if bytes <= self.budget {
                break;
            }
            let removed = match candidate.key {
                ResourceKey::Mesh(id) => self.meshes.remove(&id).map(|entry| {
                    let bytes = entry.bytes;
                    self.release_mesh(entry);
                    bytes
                }),
                ResourceKey::Texture(id) => self.textures.remove(&id).map(|entry| {
                    let bytes = entry.bytes;
                    self.release_image(entry);
                    bytes
                }),
                ResourceKey::Mask(id) => self.masks.remove(&id).map(|entry| {
                    let bytes = entry.bytes;
                    self.release_image(entry);
                    bytes
                }),
            };
            if let Some(removed) = removed {
                bytes -= removed;
                self.stats.evicted += 1;
            }
        }
    }
}
impl ResourceStore {
    fn reserve_image(
        &mut self,
        desc: TextureDescriptor,
        usages: wgpu::TextureUsages,
    ) -> Result<(), PlainError> {
        let size = resolved_texture_size(desc.size)
            .ok_or_else(|| PlainError::Invalid("texture size is invalid or zero".into()))?;
        let lease = if usages.is_empty() {
            self.placement.texture(&self.device, desc.format, size)?
        } else {
            self.placement
                .texture_with_usage(&self.device, desc.format, size, usages)?
        };
        self.pending_images.push(Image {
            desc,
            texture: lease.texture.clone(),
            view: lease.view.clone(),
            uv: lease.uv(),
            texture_lease: Some(lease),
        });
        Ok(())
    }

    fn reserve_mesh(&mut self, desc: MeshDescriptor, direct: bool) -> Result<(), PlainError> {
        let vertex_bytes = u64::from(desc.vertex_count) * std::mem::size_of::<Vertex>() as u64;
        let vertex_lease = if direct {
            self.placement.buffer_with_usage(
                &self.device,
                vertex_bytes,
                desc.usages | wgpu::BufferUsages::VERTEX,
                BufferClass::VertexOutput,
            )?
        } else {
            self.placement.buffer(&self.device, vertex_bytes)?
        };
        // Publish ownership before the next fallible reservation. If index
        // allocation fails or unwinds, abort can still return this vertex lease.
        self.pending_meshes.push(Mesh {
            desc,
            vertices: vertex_lease.buffer.clone(),
            indices: None,
            vertex_range: vertex_lease.range.clone(),
            index_range: 0..0,
            vertex_lease: Some(vertex_lease),
            index_lease: None,
        });
        if desc.index_count != 0 {
            let index_bytes = u64::from(desc.index_count) * 4;
            let lease = if direct {
                self.placement.buffer_with_usage(
                    &self.device,
                    index_bytes,
                    desc.usages | wgpu::BufferUsages::INDEX,
                    BufferClass::IndexOutput,
                )?
            } else {
                self.placement.buffer(&self.device, index_bytes)?
            };
            let mesh = self
                .pending_meshes
                .last_mut()
                .expect("vertex reservation was registered");
            mesh.indices = Some(lease.buffer.clone());
            mesh.index_range = lease.range.clone();
            mesh.index_lease = Some(lease);
        }
        Ok(())
    }

    fn pack_image(
        &mut self,
        image: Image,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<Image, PlainError> {
        debug_assert!(
            image.texture_lease.is_none(),
            "packing accepts logical outputs; relocation owns old leases separately"
        );
        if self.mode == PlacementMode::Dedicated {
            return Ok(image);
        }
        // WholeResource generation keeps resident usage minimal. AnyRegion
        // reserves its preparation-compatible pages before invoking the source.
        self.reserve_image(image.desc, wgpu::TextureUsages::empty())?;
        let resident = self
            .pending_images
            .last()
            .expect("image reservation registered");
        let region = resident.target().region;
        let mut destination = resident.texture.as_image_copy();
        destination.origin = wgpu::Origin3d {
            x: region.origin()[0],
            y: region.origin()[1],
            z: 0,
        };
        encoder.copy_texture_to_texture(
            image.texture.as_image_copy(),
            destination,
            extent(image.physical_size()),
        );
        self.stats.preparation_texture_copies += 1;
        let resident = self
            .pending_images
            .pop()
            .expect("image preparation reservation remains owned");
        self.scratch.return_image(image);
        Ok(resident)
    }

    fn pack_mesh(
        &mut self,
        mesh: Mesh,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<Mesh, PlainError> {
        debug_assert!(
            mesh.vertex_lease.is_none() && mesh.index_lease.is_none(),
            "packing accepts logical outputs; relocation owns old leases separately"
        );
        if self.mode == PlacementMode::Dedicated {
            return Ok(mesh);
        }
        self.reserve_mesh(mesh.desc, false)?;
        let resident = self
            .pending_meshes
            .last()
            .expect("mesh reservation registered");
        encoder.copy_buffer_to_buffer(
            &mesh.vertices,
            mesh.vertex_range.start,
            &resident.vertices,
            resident.vertex_range.start,
            mesh.vertex_range.end - mesh.vertex_range.start,
        );
        self.stats.preparation_buffer_copies += 1;
        if let (Some(source), Some(destination)) = (&mesh.indices, &resident.indices) {
            encoder.copy_buffer_to_buffer(
                source,
                mesh.index_range.start,
                destination,
                resident.index_range.start,
                mesh.index_range.end - mesh.index_range.start,
            );
            self.stats.preparation_buffer_copies += 1;
        }
        let resident = self
            .pending_meshes
            .pop()
            .expect("mesh preparation reservation remains owned");
        self.scratch.return_buffer(mesh.vertices);
        if let Some(indices) = mesh.indices {
            self.scratch.return_buffer(indices);
        }
        Ok(resident)
    }

    pub(crate) fn prepare_mesh(
        &mut self,
        scene: &Scene,
        id: MeshId,
        encoder: &mut wgpu::CommandEncoder,
        snapshot: RenderSnapshot<'_>,
    ) -> Result<(), PlainError> {
        if let Some(entry) = self.meshes.get_mut(&id) {
            entry.last_used = self.frame;
            self.stats.cache_hits += 1;
            return Ok(());
        }
        let source = scene.resources.mesh(id).expect("scene was validated");
        let desc = *source.descriptor();
        let mesh = if self.mode == PlacementMode::Atlas
            && source.output_layout() == PrepareOutputLayout::AnyRegion
        {
            self.reserve_mesh(desc, true)?;
            let mesh = self
                .pending_meshes
                .last()
                .expect("direct mesh reservation registered");
            source
                .prepare(MeshPrepareContext {
                    gpu: GpuPrepareContext {
                        device: &self.device,
                        encoder,
                        snapshot,
                        render_pass_cache: &mut self.render_pass_cache,
                    },
                    target: MeshTarget {
                        desc: &desc,
                        vertices: mesh.vertices.slice(mesh.vertex_range.clone()),
                        indices: mesh
                            .indices
                            .as_ref()
                            .map(|buffer| buffer.slice(mesh.index_range.clone())),
                    },
                })
                .map_err(|source| PlainError::Prepare {
                    id: id.get(),
                    source,
                })?;
            self.pending_meshes
                .pop()
                .expect("successful direct mesh remains owned")
        } else {
            let vertices = self.take_output_buffer(
                u64::from(desc.vertex_count) * std::mem::size_of::<Vertex>() as u64,
                desc.usages | wgpu::BufferUsages::VERTEX,
            );
            let indices = (desc.index_count != 0).then(|| {
                self.take_output_buffer(
                    u64::from(desc.index_count) * 4,
                    desc.usages | wgpu::BufferUsages::INDEX,
                )
            });
            source
                .prepare(MeshPrepareContext {
                    gpu: GpuPrepareContext {
                        device: &self.device,
                        encoder,
                        snapshot,
                        render_pass_cache: &mut self.render_pass_cache,
                    },
                    target: MeshTarget {
                        desc: &desc,
                        vertices: vertices.slice(..),
                        indices: indices.as_ref().map(|buffer| buffer.slice(..)),
                    },
                })
                .map_err(|source| PlainError::Prepare {
                    id: id.get(),
                    source,
                })?;
            let vertex_range = 0..vertices.size();
            let index_range = indices.as_ref().map_or(0..0, |buffer| 0..buffer.size());
            self.pack_mesh(
                Mesh {
                    desc,
                    vertices,
                    indices,
                    vertex_range,
                    index_range,
                    vertex_lease: None,
                    index_lease: None,
                },
                encoder,
            )?
        };
        let bytes = u64::from(desc.vertex_count) * std::mem::size_of::<Vertex>() as u64
            + u64::from(desc.index_count) * 4;
        self.accounting.insert(bytes, dedicated_mesh(&mesh));
        self.meshes.insert(
            id,
            Entry {
                value: mesh,
                bytes,
                last_used: self.frame,
                created_frame: self.frame,
            },
        );
        self.stats.prepared += 1;
        Ok(())
    }

    pub(crate) fn prepare_texture(
        &mut self,
        scene: &Scene,
        id: TextureId,
        encoder: &mut wgpu::CommandEncoder,
        snapshot: RenderSnapshot<'_>,
    ) -> Result<(), PlainError> {
        if let Some(entry) = self.textures.get_mut(&id) {
            entry.last_used = self.frame;
            self.stats.cache_hits += 1;
            return Ok(());
        }
        let source = scene.resources.texture(id).expect("scene was validated");
        let desc = *source.descriptor();
        let image = if self.mode == PlacementMode::Atlas
            && source.output_layout() == PrepareOutputLayout::AnyRegion
        {
            self.reserve_image(desc, desc.usages)?;
            let image = self
                .pending_images
                .last()
                .expect("direct image reservation registered");
            source
                .prepare(TexturePrepareContext {
                    gpu: GpuPrepareContext {
                        device: &self.device,
                        encoder,
                        snapshot,
                        render_pass_cache: &mut self.render_pass_cache,
                    },
                    target: image.target(),
                })
                .map_err(|source| PlainError::Prepare {
                    id: id.get(),
                    source,
                })?;
            self.pending_images
                .pop()
                .expect("successful direct image remains owned")
        } else {
            let image = self.take_output_image(desc);
            source
                .prepare(TexturePrepareContext {
                    gpu: GpuPrepareContext {
                        device: &self.device,
                        encoder,
                        snapshot,
                        render_pass_cache: &mut self.render_pass_cache,
                    },
                    target: image.target(),
                })
                .map_err(|source| PlainError::Prepare {
                    id: id.get(),
                    source,
                })?;
            self.pack_image(image, encoder)?
        };
        self.accounting
            .insert(image.bytes(), dedicated_image(&image));
        self.textures.insert(
            id,
            Entry {
                bytes: image.bytes(),
                value: image,
                last_used: self.frame,
                created_frame: self.frame,
            },
        );
        self.stats.prepared += 1;
        Ok(())
    }

    pub(crate) fn prepare_object_texture(
        &mut self,
        scene: &Scene,
        id: TextureId,
        object_to_clip: Matrix4<f32>,
        encoder: &mut wgpu::CommandEncoder,
        snapshot: RenderSnapshot<'_>,
    ) -> Result<Image, PlainError> {
        let source = scene.resources.texture(id).expect("scene was validated");
        let desc = *source.descriptor();
        let image = self.scratch.take_image(&self.device, desc);
        source
            .prepare_for_object(ObjectTexturePrepareContext {
                gpu: GpuPrepareContext {
                    device: &self.device,
                    encoder,
                    snapshot,
                    render_pass_cache: &mut self.render_pass_cache,
                },
                target: image.target(),
                object_to_clip,
            })
            .map_err(|source| PlainError::Prepare {
                id: id.get(),
                source,
            })?;
        self.stats.prepared += 1;
        Ok(image)
    }

    pub(crate) fn return_transient_texture(&mut self, image: Image) {
        self.scratch.return_image(image);
    }

    pub(crate) fn prepare_mask(
        &mut self,
        scene: &Scene,
        id: MaskId,
        encoder: &mut wgpu::CommandEncoder,
        snapshot: RenderSnapshot<'_>,
    ) -> Result<(), PlainError> {
        if let Some(entry) = self.masks.get_mut(&id) {
            entry.last_used = self.frame;
            self.stats.cache_hits += 1;
            return Ok(());
        }
        let source = scene.resources.mask(id).expect("scene was validated");
        let desc = *source.descriptor();
        let image = if self.mode == PlacementMode::Atlas
            && source.output_layout() == PrepareOutputLayout::AnyRegion
        {
            self.reserve_image(desc, desc.usages)?;
            let image = self
                .pending_images
                .last()
                .expect("direct mask reservation registered");
            source
                .prepare(MaskPrepareContext {
                    gpu: GpuPrepareContext {
                        device: &self.device,
                        encoder,
                        snapshot,
                        render_pass_cache: &mut self.render_pass_cache,
                    },
                    target: image.target(),
                })
                .map_err(|source| PlainError::Prepare {
                    id: id.get(),
                    source,
                })?;
            self.pending_images
                .pop()
                .expect("successful direct mask remains owned")
        } else {
            let image = self.take_output_image(desc);
            source
                .prepare(MaskPrepareContext {
                    gpu: GpuPrepareContext {
                        device: &self.device,
                        encoder,
                        snapshot,
                        render_pass_cache: &mut self.render_pass_cache,
                    },
                    target: image.target(),
                })
                .map_err(|source| PlainError::Prepare {
                    id: id.get(),
                    source,
                })?;
            self.pack_image(image, encoder)?
        };
        self.accounting
            .insert(image.bytes(), dedicated_image(&image));
        self.masks.insert(
            id,
            Entry {
                bytes: image.bytes(),
                value: image,
                last_used: self.frame,
                created_frame: self.frame,
            },
        );
        self.stats.prepared += 1;
        Ok(())
    }

    fn take_output_image(&mut self, desc: TextureDescriptor) -> Image {
        if self.mode == PlacementMode::Atlas {
            return self.scratch.take_image(&self.device, desc);
        }
        self.stats.output_texture_allocations += 1;
        make_image(&self.device, desc)
    }
    fn take_output_buffer(&mut self, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        if self.mode == PlacementMode::Atlas {
            return self.scratch.take_buffer(&self.device, size, usage);
        }
        self.stats.output_buffer_allocations += 1;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dedicated source output"),
            size,
            usage: usage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
}
