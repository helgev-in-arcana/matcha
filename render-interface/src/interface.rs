//! Rendering contract types and GPU preparation helpers.
//! Ownership and execution rules are documented at the crate root.

pub use nalgebra::Matrix4;
pub use wgpu;

use std::{
    collections::HashMap,
    error::Error,
    hash::{Hash, Hasher},
    sync::atomic::{AtomicU64, Ordering},
};

// Immutable resource content identifiers.

// An ID identifies immutable logical content, independently of GPU placement.
// Relocation and eviction preserve it; reuse promises identical content.

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

macro_rules! content_id {
    ($($name:ident),+) => {$ (
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name(u64);
        impl $name {
            pub fn new() -> Self {
                Self(NEXT_ID.fetch_update(Ordering::Relaxed, Ordering::Relaxed,
                    |v| v.checked_add(1)).expect("Content ID space exhausted, though this is unlikely in real-world scenarios."))
            }
            pub fn get(self) -> u64 { self.0 }
        }
        impl Default for $name { fn default() -> Self { Self::new() } }
    )+};
}

content_id!(MeshId, TextureId, MaskId);

// Renderer entry point and ordered scene data.

/// A render call's destination is backend-defined; implementations may accept a
/// surface attachment or an offscreen target without putting surfaces in Scene.
///
/// CPU preparation callbacks complete before this call returns, but GPU work
/// need not. A [`crate::PrepareError`] aborts submission of that frame's recorded
/// work and publication of its new cache entries. Content from successfully
/// submitted frames is preserved. External CPU side effects of callbacks cannot
/// be rolled back by the renderer.
/// `Ok(())` does not assert GPU completion or absence of errors delivered through
/// wgpu's validation/device notification mechanism.
pub trait Renderer {
    type Target<'a>;
    type Error: Error;
    fn render(&mut self, scene: &Scene, target: Self::Target<'_>) -> Result<(), Self::Error>;
}

// Ordered drawing data. Phase scheduling belongs to the calling framework;
// renderers schedule opted-in runs within phases and own no UI hierarchy.

/// Inclusive world-space depth interval, increasing away from the viewer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthRange {
    near: f32,
    far: f32,
}

impl DepthRange {
    /// Panics unless both endpoints and their positive difference are finite.
    pub fn new(near: f32, far: f32) -> Self {
        assert!(
            near < far && (far - near).is_finite(),
            "invalid depth range"
        );
        Self { near, far }
    }

    pub fn near(self) -> f32 {
        self.near
    }
    pub fn far(self) -> f32 {
        self.far
    }
}

/// Complete drawing data borrowed by a renderer for one call.
///
/// Every referenced resource needs a definition even when its GPU content is
/// cached. An empty scene is valid. Unreferenced definitions request no work.
#[derive(Default)]
pub struct Scene {
    pub camera: crate::Camera,
    /// Strictly increasing flat indices. Changes apply even without depth testing.
    pub camera_changes: Vec<crate::CameraChange>,
    pub resources: ResourcePool,
    pub phases: Vec<Phase>,
    pub pixel_masks: Vec<PixelMask>,
    /// Requested camera-space projection interval. None keeps the renderer's
    /// native depth convention. Object transforms remain in scene coordinates.
    /// PlainRenderer clips to this interval even when depth testing is off.
    pub depth_range: Option<DepthRange>,
    /// Request a depth-only clear before each specified object (zero-based
    /// across all phases, strictly increasing). Color and phase snapshots
    /// survive. Ignored without depth testing.
    pub depth_clear_before: Vec<usize>,
}

/// One group whose generators all read the same phase-start snapshot.
/// Sorting is confined to consecutive Opaque/Transparent objects within a
/// phase and cannot cross depth clears or camera changes. Equal keys keep order.
///
/// Sources are prepared on their first referenced phase, including references
/// through mask ancestors. A source reused by later phases keeps that content.
/// Array order is meaningful; phase numbers carry no widget-local semantics.
#[derive(Default, Clone)]
pub struct Phase {
    pub objects: Vec<Object>,
}

/// Scheduling when depth testing is enabled. With testing off all objects
/// retain array order. The renderer never infers opacity from texture data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderMode {
    /// Preserve order and write depth. Ends the preceding sortable run.
    #[default]
    Ordered,
    /// Write depth before drawing transparent objects in the same run.
    Opaque,
    /// Back-to-front by camera-space mesh center (origin without bounds).
    /// Test depth without writing it. Intersecting surfaces may require splitting.
    Transparent,
}

/// One triangle mesh composited using premultiplied linear RGBA
/// and source-over. Opacity scales its channels, not an isolated group image.
///
/// Transforms must contain finite values. For `p = transform * [x, y, z, 1]`,
/// the default projected position is `[p.x / p.w, p.y / p.w]` in Y-down logical Scene
/// coordinates. The renderer's logical Scene extent is `[width, height]`.
/// Homogeneous `w` is preserved for clipping and perspective interpolation.
/// Both triangle windings draw. By default, clip coordinates are
/// `[2*p.x/width-p.w, p.w-2*p.y/height, 0, p.w]` and array order determines
/// overlap. With the default camera PlainRenderer uses `(p.z - near * p.w) / (far - near)` for clip Z
/// with [`Scene::depth_range`], or `p.z` with depth testing alone. Drawing and
/// [`ObjectTexturePrepareContext::object_to_clip`] use the same projection.
#[derive(Debug, Clone)]
pub struct Object {
    pub mesh: MeshId,
    pub texture: TextureId,
    pub render_mode: RenderMode,
    pub transform: Matrix4<f32>,
    pub mask: Option<PixelMaskIndex>,
    /// Finite value in `0.0..=1.0`, multiplying all premultiplied channels.
    /// Invalid values are a scene error, not implicitly clamped.
    pub opacity: f32,
}

impl Object {
    pub fn new(mesh: MeshId, texture: TextureId, transform: Matrix4<f32>) -> Self {
        Self {
            mesh,
            texture,
            render_mode: RenderMode::Ordered,
            transform,
            mask: None,
            opacity: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PixelMaskIndex(pub u32);

#[derive(Debug, Clone)]
pub struct PixelMask {
    pub mesh: MeshId,
    pub texture: MaskId,
    /// Absolute transform with the same X, Y and W projection as [`Object`].
    /// Masks always use clip Z = 0, so transformed Z never clips mask coverage,
    /// even when object depth testing is enabled. Parent masks contribute
    /// coverage, never an additional transform.
    pub transform: Matrix4<f32>,
    /// Must refer to a strictly preceding element of Scene.pixel_masks.
    pub parent: Option<PixelMaskIndex>,
}

// Resources

/// Owns logical source definitions, not GPU allocations.
#[derive(Default)]
pub struct ResourcePool {
    meshes: HashMap<MeshId, MeshSource, fxhash::FxBuildHasher>,
    textures: HashMap<TextureId, TextureSource, fxhash::FxBuildHasher>,
    masks: HashMap<MaskId, MaskSource, fxhash::FxBuildHasher>,
}

#[derive(Debug, thiserror::Error)]
#[error("duplicate resource definition {0}")]
pub struct DuplicateResource(pub u64);

impl ResourcePool {
    /// Remove all CPU source definitions, retaining map capacity for reuse.
    /// This does not invalidate content IDs or clear a renderer's GPU cache.
    pub fn clear(&mut self) {
        self.meshes.clear();
        self.textures.clear();
        self.masks.clear();
    }

    pub fn share_mesh(&mut self, source: &MeshSource) -> Result<MeshId, DuplicateResource> {
        if let Some(existing) = self.mesh(source.id()) {
            if !source.same_definition(existing) {
                return Err(DuplicateResource(source.id().get()));
            }
            return Ok(source.id());
        }
        self.insert_mesh(source.clone())
    }

    pub fn share_texture(
        &mut self,
        source: &TextureSource,
    ) -> Result<TextureId, DuplicateResource> {
        if let Some(existing) = self.texture(source.id()) {
            if !source.same_definition(existing) {
                return Err(DuplicateResource(source.id().get()));
            }
            return Ok(source.id());
        }
        self.insert_texture(source.clone())
    }

    pub fn share_mask(&mut self, source: &MaskSource) -> Result<MaskId, DuplicateResource> {
        if let Some(existing) = self.mask(source.id()) {
            if !source.same_definition(existing) {
                return Err(DuplicateResource(source.id().get()));
            }
            return Ok(source.id());
        }
        self.insert_mask(source.clone())
    }

    /// Merge definitions contributed by independent resource pools under the
    /// immutable-content-ID contract. Descriptor or output-layout conflicts fail;
    /// the producer guarantees that equal IDs generate equal contents.
    /// This operation deduplicates matching definitions by ID, while insert_*
    /// methods reject duplicate IDs. A matching destination entry is reused
    /// without cloning its Source or allocating another generator.
    pub fn import(&mut self, other: &Self) -> Result<(), DuplicateResource> {
        macro_rules! check {
            ($map:ident) => {
                for (id, source) in &other.$map {
                    if self
                        .$map
                        .get(id)
                        .is_some_and(|existing| !source.same_definition(existing))
                    {
                        return Err(DuplicateResource(id.get()));
                    }
                }
            };
        }
        check!(meshes);
        check!(textures);
        check!(masks);
        macro_rules! merge {
            ($map:ident) => {
                for (id, source) in &other.$map {
                    self.$map.entry(*id).or_insert_with(|| source.clone());
                }
            };
        }
        merge!(meshes);
        merge!(textures);
        merge!(masks);
        Ok(())
    }

    pub fn mesh_ids(&self) -> impl Iterator<Item = MeshId> + '_ {
        self.meshes.keys().copied()
    }

    pub fn texture_ids(&self) -> impl Iterator<Item = TextureId> + '_ {
        self.textures.keys().copied()
    }

    pub fn mask_ids(&self) -> impl Iterator<Item = MaskId> + '_ {
        self.masks.keys().copied()
    }

    pub fn len(&self) -> usize {
        self.meshes.len() + self.textures.len() + self.masks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

macro_rules! pool {
    ($insert:ident, $get:ident, $retain:ident, $map:ident, $id:ident, $source:ident) => {
        pub fn $insert(&mut self, source: $source) -> Result<$id, DuplicateResource> {
            let id = source.id();
            match self.$map.entry(id) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(source);
                    Ok(id)
                }
                std::collections::hash_map::Entry::Occupied(_) => Err(DuplicateResource(id.get())),
            }
        }
        pub fn $get(&self, id: $id) -> Option<&$source> {
            self.$map.get(&id)
        }
        pub fn $retain(&mut self, mut keep: impl FnMut($id) -> bool) {
            self.$map.retain(|id, _| keep(*id));
        }
    };
}

impl ResourcePool {
    pool!(insert_mesh, mesh, retain_meshes, meshes, MeshId, MeshSource);
    pool!(
        insert_texture,
        texture,
        retain_textures,
        textures,
        TextureId,
        TextureSource
    );
    pool!(insert_mask, mask, retain_masks, masks, MaskId, MaskSource);
}

macro_rules! source {
    ($name:ident, $id:ident, $desc:ident, $ctx:ident, $prepare:ident) => {
        pub type $prepare = dyn for<'a> Fn($ctx<'a>) -> PrepareResult + Send + Sync + 'static;
        #[derive(Clone)]
        pub struct $name {
            id: $id,
            desc: $desc,
            output_layout: PrepareOutputLayout,
            prepare: std::sync::Arc<$prepare>,
        }
        impl $name {
            pub fn new(
                desc: $desc,
                prepare: impl for<'a> Fn($ctx<'a>) -> PrepareResult + Send + Sync + 'static,
            ) -> Self {
                Self::with_id($id::new(), desc, prepare)
            }
            /// Re-submit an existing immutable definition. Caller guarantees the
            /// descriptor and generated content are identical for this ID.
            pub fn with_id(
                id: $id,
                desc: $desc,
                prepare: impl for<'a> Fn($ctx<'a>) -> PrepareResult + Send + Sync + 'static,
            ) -> Self {
                Self {
                    id,
                    desc,
                    output_layout: PrepareOutputLayout::WholeResource,
                    prepare: std::sync::Arc::new(prepare),
                }
            }
            /// Declare which physical output placements this generator accepts.
            /// This changes preparation requirements, not logical content or ID.
            pub fn with_output_layout(mut self, layout: PrepareOutputLayout) -> Self {
                self.output_layout = layout;
                self
            }
            pub fn output_layout(&self) -> PrepareOutputLayout {
                self.output_layout
            }
            /// Copy this definition under a new content ID, sharing the preparation
            /// callback. Use `clone` to keep the original ID.
            #[must_use]
            pub fn with_fresh_id(&self) -> Self {
                Self {
                    id: $id::new(),
                    ..self.clone()
                }
            }
            pub fn id(&self) -> $id {
                self.id
            }
            pub fn descriptor(&self) -> &$desc {
                &self.desc
            }
            pub fn prepare(&self, ctx: $ctx<'_>) -> PrepareResult {
                (self.prepare)(ctx)
            }
            fn same_definition(&self, other: &Self) -> bool {
                self.id == other.id
                    && self.desc == other.desc
                    && self.output_layout == other.output_layout
            }
        }
    };
}

/// Physical output layouts accepted by a generator, independent of content IDs.
/// Snapshot readers always honor the snapshot region, regardless of this choice.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrepareOutputLayout {
    /// Texture origin / buffer offset is zero and physical size equals logical
    /// output size. A renderer may prepare separately and copy into residency.
    #[default]
    WholeResource,
    /// Also accepts a region of a larger allocation. The generator initializes
    /// only that region and preserves every byte/texel outside it. Dedicated
    /// output is still allowed; direct atlas placement is not guaranteed.
    AnyRegion,
}

source!(
    MeshSource,
    MeshId,
    MeshDescriptor,
    MeshPrepareContext,
    MeshPrepare
);

pub type TexturePrepare =
    dyn for<'a> Fn(TexturePrepareContext<'a>) -> PrepareResult + Send + Sync + 'static;
pub type ObjectTexturePrepare =
    dyn for<'a> Fn(ObjectTexturePrepareContext<'a>) -> PrepareResult + Send + Sync + 'static;

#[derive(Clone)]
enum TextureGenerator {
    Shared(std::sync::Arc<TexturePrepare>),
    PerObject(std::sync::Arc<ObjectTexturePrepare>),
}

/// Logical 2D texture definition: either a content-addressed shared texture or a
/// placement-dependent per-object generator ([`TextureSource::per_object`]).
#[derive(Clone)]
pub struct TextureSource {
    id: TextureId,
    desc: TextureDescriptor,
    output_layout: PrepareOutputLayout,
    generator: TextureGenerator,
}

impl TextureSource {
    pub fn new(
        desc: TextureDescriptor,
        prepare: impl for<'a> Fn(TexturePrepareContext<'a>) -> PrepareResult + Send + Sync + 'static,
    ) -> Self {
        Self::with_id(TextureId::new(), desc, prepare)
    }

    /// Re-submit an existing immutable shared texture definition. Caller guarantees
    /// the descriptor and generated content are identical for this ID.
    pub fn with_id(
        id: TextureId,
        desc: TextureDescriptor,
        prepare: impl for<'a> Fn(TexturePrepareContext<'a>) -> PrepareResult + Send + Sync + 'static,
    ) -> Self {
        Self {
            id,
            desc,
            output_layout: PrepareOutputLayout::WholeResource,
            generator: TextureGenerator::Shared(std::sync::Arc::new(prepare)),
        }
    }

    /// Define a placement-dependent (e.g. backdrop-sampling) texture generator
    /// receiving each referencing `Object`'s `object_to_clip` matrix into transient
    /// output storage rather than resident ID-cached storage.
    pub fn per_object(
        desc: TextureDescriptor,
        prepare: impl for<'a> Fn(ObjectTexturePrepareContext<'a>) -> PrepareResult
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self::per_object_with_id(TextureId::new(), desc, prepare)
    }

    pub fn per_object_with_id(
        id: TextureId,
        desc: TextureDescriptor,
        prepare: impl for<'a> Fn(ObjectTexturePrepareContext<'a>) -> PrepareResult
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            id,
            desc,
            output_layout: PrepareOutputLayout::WholeResource,
            generator: TextureGenerator::PerObject(std::sync::Arc::new(prepare)),
        }
    }

    /// Declare which physical output placements this generator accepts.
    /// This changes preparation requirements, not logical content or ID.
    pub fn with_output_layout(mut self, layout: PrepareOutputLayout) -> Self {
        self.output_layout = layout;
        self
    }

    pub fn output_layout(&self) -> PrepareOutputLayout {
        self.output_layout
    }

    /// Copy this definition under a new content ID, sharing the preparation
    /// callback and preserving per-object behavior. Use `clone` to keep the original ID.
    #[must_use]
    pub fn with_fresh_id(&self) -> Self {
        Self {
            id: TextureId::new(),
            ..self.clone()
        }
    }

    pub fn id(&self) -> TextureId {
        self.id
    }

    pub fn descriptor(&self) -> &TextureDescriptor {
        &self.desc
    }

    pub fn is_per_object(&self) -> bool {
        matches!(self.generator, TextureGenerator::PerObject(_))
    }

    pub fn prepare(&self, ctx: TexturePrepareContext<'_>) -> PrepareResult {
        match &self.generator {
            TextureGenerator::Shared(prepare) => prepare(ctx),
            TextureGenerator::PerObject(_) => {
                Err("per-object texture source requires prepare_for_object".into())
            }
        }
    }

    pub fn prepare_for_object(&self, ctx: ObjectTexturePrepareContext<'_>) -> PrepareResult {
        match &self.generator {
            TextureGenerator::PerObject(prepare) => prepare(ctx),
            TextureGenerator::Shared(_) => Err("shared texture source requires prepare".into()),
        }
    }

    fn same_definition(&self, other: &Self) -> bool {
        self.id == other.id
            && self.desc == other.desc
            && self.output_layout == other.output_layout
            && self.is_per_object() == other.is_per_object()
    }
}

source!(
    MaskSource,
    MaskId,
    MaskDescriptor,
    MaskPrepareContext,
    MaskPrepare
);

/// Logical triangle-list output, independent of its eventual GPU placement.
///
/// Referenced meshes must have at least one vertex. For non-indexed drawing,
/// `vertex_count` must be a multiple of three; otherwise `index_count` must be a
/// multiple of three and every generated index must be below `vertex_count`.
/// An empty draw is represented by omitting its Object, not an empty mesh.
/// Constructors do not validate these requirements; the renderer validates the
/// descriptor before preparation, while valid index contents are the producer's
/// responsibility (they may be generated entirely on the GPU).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshDescriptor {
    pub vertex_count: u32,
    /// Zero selects non-indexed drawing; otherwise indices are u32.
    pub index_count: u32,
    /// Additional buffer usages, e.g. STORAGE for compute generation.
    /// Outputs already guarantee COPY_SRC | COPY_DST and respectively VERTEX
    /// or INDEX. Mappable outputs are not supported. Device limits and requested
    /// usage support are checked by the renderer before calling the generator.
    pub usages: wgpu::BufferUsages,
    /// Optional conservative local AABB, including every generated vertex.
    /// A renderer may ignore it. Incorrectly narrow bounds violate the content
    /// contract. None preserves full generality for procedural geometry.
    pub bounds: Option<[[f32; 3]; 2]>,
    /// Every point of the projected surface is covered at most once. This
    /// permits coincident object/mask meshes to sample coverage directly by UV.
    /// Leave false for arbitrary overlapping triangle soups.
    pub non_overlapping: bool,
}

impl MeshDescriptor {
    pub fn triangles(vertex_count: u32, index_count: u32) -> Self {
        Self {
            vertex_count,
            index_count,
            usages: wgpu::BufferUsages::empty(),
            bounds: None,
            non_overlapping: false,
        }
    }
}

/// Fixed triangle vertex ABI: three position floats followed by two UV floats.
/// Positions are object-local; UVs are normalized, linearly sampled and clamped.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub uv: [f32; 2],
}

fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0_f32.to_bits()
    } else if value.is_nan() {
        f32::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

/// Requested extent of a texture or mask definition.
#[derive(Debug, Clone, Copy)]
pub enum TextureExtent {
    /// Exact physical pixel dimensions (e.g. a 1x1 solid color or decoded image).
    /// The renderer allocates a region of this exact pixel size.
    Fixed([u32; 2]),
    /// Logical Scene extent. The renderer decides the physical pixel dimensions
    /// supplied through [`TextureTarget::region`]. A generator must produce
    /// logically identical content at any physical resolution assigned for this ID.
    Scalable([f32; 2]),
}

impl PartialEq for TextureExtent {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Fixed(a), Self::Fixed(b)) => a == b,
            (Self::Scalable(a), Self::Scalable(b)) => {
                canonical_f32_bits(a[0]) == canonical_f32_bits(b[0])
                    && canonical_f32_bits(a[1]) == canonical_f32_bits(b[1])
            }
            _ => false,
        }
    }
}

impl Eq for TextureExtent {}

impl Hash for TextureExtent {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match *self {
            Self::Fixed(size) => size.hash(state),
            Self::Scalable(size) => {
                canonical_f32_bits(size[0]).hash(state);
                canonical_f32_bits(size[1]).hash(state);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureDescriptor {
    /// Nonzero extent; exactly one 2D layer, mip and sample.
    /// `Fixed` promises exact region pixel dimensions; `Scalable` lets the
    /// renderer choose the physical pixel dimensions and prepare the same ID at
    /// different resolutions with logically identical content.
    pub size: TextureExtent,
    /// Colour is premultiplied in linear space. sRGB formats encode those
    /// premultiplied RGB values; linear formats store them directly.
    /// Supported formats are backend capabilities, not arbitrary format
    /// conversion requests; unsupported descriptors fail before preparation.
    pub format: wgpu::TextureFormat,
    /// Additional usages beyond TEXTURE_BINDING | COPY_SRC | COPY_DST.
    /// The renderer checks format/device support before calling the generator.
    pub usages: wgpu::TextureUsages,
}

impl TextureDescriptor {
    pub fn fixed(size: [u32; 2], format: wgpu::TextureFormat) -> Self {
        Self {
            size: TextureExtent::Fixed(size),
            format,
            usages: wgpu::TextureUsages::empty(),
        }
    }

    pub fn scalable(logical_size: [f32; 2], format: wgpu::TextureFormat) -> Self {
        Self {
            size: TextureExtent::Scalable(logical_size),
            format,
            usages: wgpu::TextureUsages::empty(),
        }
    }
}

/// A coverage image. Its sampled red channel represents linear coverage [0, 1];
/// other channels do not affect masking. It has the same output usage guarantees.
pub type MaskDescriptor = TextureDescriptor;

// Borrowed GPU recording contexts; submission and resident placement belong
// to the renderer, while the source initializes its complete logical output.

/// A CPU-side failure to record valid generation work.
///
/// Returning an error aborts the frame's submission and new cache publication;
/// callbacks should avoid external side effects because those cannot be undone.
/// This is distinct from wgpu validation/device errors and GPU completion.
pub type PrepareError = Box<dyn Error + Send + Sync + 'static>;
pub type PrepareResult = Result<(), PrepareError>;

/// A logical rectangle in a single-layer, single-mip, single-sample 2D texture.
///
/// The view must be a D2 view of that entire subresource with `view_format`.
/// wgpu exposes its texture but not its descriptor, so the provider guarantees
/// the view dimension, aspect and declared format. `new` checks everything
/// observable. A view does not isolate a pixel rectangle: raw render/compute
/// commands must honor this region explicitly. [`TextureRegion::uv_clamp`]
/// limits sampling to texel centers inside the region; sampler ClampToEdge alone
/// addresses the entire texture rather than this rectangle.
#[derive(Debug, Clone, Copy)]
pub struct TextureRegion<'a> {
    view: &'a wgpu::TextureView,
    view_format: wgpu::TextureFormat,
    origin: [u32; 2],
    size: [u32; 2],
}

impl<'a> TextureRegion<'a> {
    pub fn new(
        view: &'a wgpu::TextureView,
        view_format: wgpu::TextureFormat,
        origin: [u32; 2],
        size: [u32; 2],
    ) -> Result<Self, PrepareError> {
        let texture = view.texture();
        if texture.dimension() != wgpu::TextureDimension::D2
            || texture.depth_or_array_layers() != 1
            || texture.mip_level_count() != 1
            || texture.sample_count() != 1
            || texture.format().remove_srgb_suffix() != view_format.remove_srgb_suffix()
            || view_format.is_depth_stencil_format()
            || view_format.is_compressed()
        {
            return Err("region requires an uncompressed colour 2D texture with one layer, mip and sample, and a compatible view format".into());
        }
        validate_region_bounds([texture.width(), texture.height()], origin, size)?;
        Ok(Self {
            view,
            view_format,
            origin,
            size,
        })
    }

    pub fn whole(
        view: &'a wgpu::TextureView,
        view_format: wgpu::TextureFormat,
    ) -> Result<Self, PrepareError> {
        Self::new(
            view,
            view_format,
            [0, 0],
            [view.texture().width(), view.texture().height()],
        )
    }

    pub fn view(&self) -> &'a wgpu::TextureView {
        self.view
    }
    pub fn texture(&self) -> &'a wgpu::Texture {
        self.view.texture()
    }
    pub fn origin(&self) -> [u32; 2] {
        self.origin
    }
    pub fn size(&self) -> [u32; 2] {
        self.size
    }
    pub fn view_format(&self) -> wgpu::TextureFormat {
        self.view_format
    }

    /// `[scale_x, scale_y, bias_x, bias_y]` mapping logical normalized UV to
    /// physical UV: `physical_uv = logical_uv * scale + bias`.
    pub fn uv_scale_bias(&self) -> [f32; 4] {
        region_uv_scale_bias(self.texture(), self.origin, self.size)
    }

    /// `[min_u, min_v, max_u, max_v]`, inset by half a texel for linear
    /// sampling without filtering neighbouring allocations. Apply after UV mapping.
    pub fn uv_clamp(&self) -> [f32; 4] {
        region_uv_clamp(self.texture(), self.origin, self.size)
    }

    /// Copy corresponding logical rectangles, cropping both ends to their
    /// regions. Negative coordinates are allowed; cropping preserves the pixel
    /// correspondence. Returns the copied extent. An empty intersection records
    /// no commands. No rescaling, format conversion or sRGB conversion occurs.
    /// Copies within the same texture subresource are rejected conservatively,
    /// even when the two logical rectangles do not overlap.
    pub fn copy_to(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        destination: &TextureRegion<'_>,
        src_origin: [i32; 2],
        dst_origin: [i32; 2],
        size: [u32; 2],
    ) -> Result<[u32; 2], PrepareError> {
        let Some(copy) = crop_copy(self.size, destination.size, src_origin, dst_origin, size)
        else {
            return Ok([0, 0]);
        };
        if self.texture() == destination.texture() {
            return Err("copy within the same texture subresource is unsupported".into());
        }
        if self.texture().format().remove_srgb_suffix()
            != destination.texture().format().remove_srgb_suffix()
            || !self
                .texture()
                .usage()
                .contains(wgpu::TextureUsages::COPY_SRC)
            || !destination
                .texture()
                .usage()
                .contains(wgpu::TextureUsages::COPY_DST)
        {
            return Err(
                "region copy needs compatible physical formats and COPY_SRC/COPY_DST usages".into(),
            );
        }
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d {
                    x: self.origin[0] + copy.src[0],
                    y: self.origin[1] + copy.src[1],
                    z: 0,
                },
                ..self.texture().as_image_copy()
            },
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d {
                    x: destination.origin[0] + copy.dst[0],
                    y: destination.origin[1] + copy.dst[1],
                    z: 0,
                },
                ..destination.texture().as_image_copy()
            },
            wgpu::Extent3d {
                width: copy.size[0],
                height: copy.size[1],
                depth_or_array_layers: 1,
            },
        );
        Ok(copy.size)
    }
}

fn region_uv_scale_bias(texture: &wgpu::Texture, [x, y]: [u32; 2], [w, h]: [u32; 2]) -> [f32; 4] {
    let width = texture.width() as f32;
    let height = texture.height() as f32;
    [
        w as f32 / width,
        h as f32 / height,
        x as f32 / width,
        y as f32 / height,
    ]
}

fn region_uv_clamp(texture: &wgpu::Texture, [x, y]: [u32; 2], [w, h]: [u32; 2]) -> [f32; 4] {
    let width = texture.width() as f32;
    let height = texture.height() as f32;
    [
        (x as f32 + 0.5) / width,
        (y as f32 + 0.5) / height,
        ((x + w) as f32 - 0.5) / width,
        ((y + h) as f32 - 0.5) / height,
    ]
}

fn validate_region_bounds(physical: [u32; 2], origin: [u32; 2], size: [u32; 2]) -> PrepareResult {
    if (0..2).any(|axis| {
        size[axis] == 0
            || origin[axis]
                .checked_add(size[axis])
                .is_none_or(|end| end > physical[axis])
    }) {
        return Err("texture region is empty or outside its physical texture".into());
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct CroppedCopy {
    src: [u32; 2],
    dst: [u32; 2],
    size: [u32; 2],
}

fn crop_copy(
    src_size: [u32; 2],
    dst_size: [u32; 2],
    src: [i32; 2],
    dst: [i32; 2],
    size: [u32; 2],
) -> Option<CroppedCopy> {
    let mut result = CroppedCopy {
        src: [0; 2],
        dst: [0; 2],
        size: [0; 2],
    };
    for axis in 0..2 {
        let s = i64::from(src[axis]);
        let d = i64::from(dst[axis]);
        let start = 0.max(-s).max(-d);
        let end = i64::from(size[axis])
            .min(i64::from(src_size[axis]) - s)
            .min(i64::from(dst_size[axis]) - d);
        if start >= end {
            return None;
        }
        result.src[axis] = (s + start) as u32;
        result.dst[axis] = (d + start) as u32;
        result.size[axis] = (end - start) as u32;
    }
    Some(result)
}

/// A read-only color or depth region, possibly multisampled.
///
/// The provider guarantees a bindable D2 view of the declared format and
/// aspect. For combined depth/stencil textures use a depth-only view and its
/// aspect-specific format. wgpu exposes only the backing texture descriptor.
#[derive(Debug, Clone, Copy)]
pub struct SnapshotTexture<'a> {
    view: &'a wgpu::TextureView,
    format: wgpu::TextureFormat,
    origin: [u32; 2],
    size: [u32; 2],
}

impl<'a> SnapshotTexture<'a> {
    pub fn new(
        view: &'a wgpu::TextureView,
        format: wgpu::TextureFormat,
        origin: [u32; 2],
        size: [u32; 2],
    ) -> Result<Self, PrepareError> {
        let texture = view.texture();
        if texture.dimension() != wgpu::TextureDimension::D2
            || texture.depth_or_array_layers() != 1
            || texture.mip_level_count() != 1
            || !texture
                .usage()
                .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        {
            return Err("snapshot requires a bindable 2D texture with one layer and mip".into());
        }
        let backing = texture.format();
        let compatible = if backing.is_depth_stencil_format() {
            backing.aspect_specific_format(wgpu::TextureAspect::DepthOnly) == Some(format)
        } else {
            !format.is_compressed()
                && !format.is_multi_planar_format()
                && backing.remove_srgb_suffix() == format.remove_srgb_suffix()
        };
        if !compatible {
            return Err("snapshot requires a compatible color or depth view format".into());
        }
        validate_region_bounds([texture.width(), texture.height()], origin, size)?;
        Ok(Self {
            view,
            format,
            origin,
            size,
        })
    }

    pub fn whole(
        view: &'a wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) -> Result<Self, PrepareError> {
        Self::new(
            view,
            format,
            [0, 0],
            [view.texture().width(), view.texture().height()],
        )
    }

    pub fn view(&self) -> &'a wgpu::TextureView {
        self.view
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    pub fn sample_count(&self) -> u32 {
        self.view.texture().sample_count()
    }

    /// Add this offset to region-local integer coordinates for `textureLoad`.
    pub fn origin(&self) -> [u32; 2] {
        self.origin
    }

    pub fn physical_size(&self) -> [u32; 2] {
        self.size
    }
}

/// Read-only phase-start color and optional depth in logical Scene coordinates.
///
/// Both images describe the same instant, before a depth clear on the first
/// object of this phase. A clear inside a phase never changes its snapshot.
/// The renderer may alias accumulation when all reads precede phase drawing.
///
/// UV transforms and physical texel coordinates apply to both images. For
/// multisampled snapshots use `textureLoad` with the same sample index on
/// both views. The generator chooses how to resolve the samples.
#[derive(Clone, Copy)]
pub struct RenderSnapshot<'a> {
    camera: Option<&'a crate::CameraTransform>,
    color: SnapshotTexture<'a>,
    depth: Option<SnapshotTexture<'a>>,
    logical_size: [f32; 2],
}

impl<'a> RenderSnapshot<'a> {
    /// Construct a single-sampled color snapshot, including resolved color.
    /// The region's texture must support `TEXTURE_BINDING`.
    pub fn new(color: TextureRegion<'a>, logical_size: [f32; 2]) -> Result<Self, PrepareError> {
        let color = SnapshotTexture::new(color.view, color.view_format, color.origin, color.size)?;
        Self::from_textures(color, None, logical_size)
    }

    /// Supply the phase's original samples. Depth, when present, must use
    /// the same physical region, backing extent and sample layout as color.
    pub fn from_textures(
        color: SnapshotTexture<'a>,
        depth: Option<SnapshotTexture<'a>>,
        logical_size: [f32; 2],
    ) -> Result<Self, PrepareError> {
        if !logical_size.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err("snapshot logical size must be finite and positive".into());
        }
        if color.format.is_depth_stencil_format() {
            return Err("snapshot color requires a color view".into());
        }
        if let Some(depth) = depth {
            if !depth.format.has_depth_aspect() {
                return Err("snapshot depth requires a depth view".into());
            }
            if color.origin != depth.origin
                || color.size != depth.size
                || color.view.texture().size() != depth.view.texture().size()
                || color.sample_count() != depth.sample_count()
            {
                return Err(
                    "snapshot color and depth must match in region, extent and sample count".into(),
                );
            }
        }
        Ok(Self {
            camera: None,
            color,
            depth,
            logical_size,
        })
    }

    pub fn with_camera(mut self, camera: &'a crate::CameraTransform) -> Self {
        self.camera = Some(camera);
        self
    }

    /// Camera of the phase-start depth samples, before any camera change.
    pub fn camera(&self) -> Option<&'a crate::CameraTransform> {
        self.camera
    }

    pub fn color(&self) -> SnapshotTexture<'a> {
        self.color
    }

    /// None when depth testing is off or the renderer supplies only color.
    pub fn depth(&self) -> Option<SnapshotTexture<'a>> {
        self.depth
    }

    /// Color view. Check [`SnapshotTexture::sample_count`] before binding.
    pub fn view(&self) -> &'a wgpu::TextureView {
        self.color.view()
    }

    pub fn view_format(&self) -> wgpu::TextureFormat {
        self.color.format()
    }

    pub fn logical_size(&self) -> [f32; 2] {
        self.logical_size
    }

    pub fn physical_size(&self) -> [u32; 2] {
        self.color.physical_size()
    }

    /// `[scale_x, scale_y, bias_x, bias_y]` mapping normalized snapshot UV
    /// (`[0, 1] x [0, 1]`) to physical texture UV.
    pub fn uv_scale_bias(&self) -> [f32; 4] {
        region_uv_scale_bias(
            self.color.view.texture(),
            self.color.origin,
            self.color.size,
        )
    }

    /// `[scale_x, scale_y, bias_x, bias_y]` mapping logical Scene coordinates
    /// (`[0, logical_size[0]] x [0, logical_size[1]]`) directly to physical texture UV.
    pub fn logical_to_uv_scale_bias(&self) -> [f32; 4] {
        let [sx, sy, bx, by] = self.uv_scale_bias();
        [sx / self.logical_size[0], sy / self.logical_size[1], bx, by]
    }

    /// `[scale_x, scale_y, bias_x, bias_y]` mapping WebGPU NDC
    /// (`x in [-1, 1]` left-to-right, `y in [-1, 1]` bottom-to-top) directly to
    /// physical snapshot texture UV: `physical_uv = ndc * scale + bias`.
    pub fn ndc_to_uv_scale_bias(&self) -> [f32; 4] {
        ndc_to_uv_from_region(self.uv_scale_bias())
    }

    /// `[min_u, min_v, max_u, max_v]`, inset by half a physical texel for
    /// linear sampling without filtering outside the snapshot region.
    pub fn uv_clamp(&self) -> [f32; 4] {
        region_uv_clamp(
            self.color.view.texture(),
            self.color.origin,
            self.color.size,
        )
    }
}

fn ndc_to_uv_from_region(uv_scale_bias: [f32; 4]) -> [f32; 4] {
    let [sx, sy, bx, by] = uv_scale_bias;
    [0.5 * sx, -0.5 * sy, 0.5 * sx + bx, 0.5 * sy + by]
}

/// Borrowed recording access for a resource generator.
///
/// Callbacks must not retain output/snapshot handles (including clones) or the
/// encoder, submit commands, destroy borrowed resources, or mutate the snapshot.
/// Device clones and private pipelines/work resources may be retained, with
/// caches scoped to device identity. Callbacks may record
/// copy, compute and render work and create private intermediates. Every declared
/// output byte/texel must be initialized; prior output contents are unspecified.
/// Output placement follows the Source's [`PrepareOutputLayout`]. Region-aware
/// generators preserve all bytes/texels outside their output. Its identity and
/// fresh allocation are not guaranteed. A renderer may copy it
/// into resident storage and reuse it later in the same ordered command stream.
/// These are trusted extension rules: raw wgpu access is not a sandbox.
pub struct GpuPrepareContext<'a> {
    pub device: &'a wgpu::Device,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub snapshot: RenderSnapshot<'a>,
    pub render_pass_cache: &'a mut RegionRenderPassCache,
}

/// Render pass returned by [`TextureRegion::begin_render_pass`]. This alias
/// exposes wgpu's pass methods; callers must preserve the region's viewport and
/// scissor when limiting writes to that region.
pub type RegionRenderPass<'a> = wgpu::RenderPass<'a>;

/// One colour attachment with automatic region viewport/scissor. Partial
/// regions require Store and cannot have a depth/stencil attachment: attachment
/// discard and depth/stencil clears are not confined by colour scissor.
pub struct RegionRenderPassDescriptor<'a> {
    pub label: Option<&'a str>,
    pub load: wgpu::LoadOp<wgpu::Color>,
    pub store: wgpu::StoreOp,
    pub depth_stencil_attachment: Option<wgpu::RenderPassDepthStencilAttachment<'a>>,
}

impl Default for RegionRenderPassDescriptor<'_> {
    fn default() -> Self {
        Self {
            label: None,
            load: wgpu::LoadOp::Load,
            store: wgpu::StoreOp::Store,
            depth_stencil_attachment: None,
        }
    }
}

/// Renderer-owned, device-scoped helper pipelines. It retains no output or
/// snapshot handles; dropping the renderer can release all these resources.
pub struct RegionRenderPassCache {
    device: wgpu::Device,
    clear_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline, fxhash::FxBuildHasher>,
}

impl RegionRenderPassCache {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            device: device.clone(),
            clear_pipelines: HashMap::default(),
        }
    }

    fn clear_pipeline(&mut self, format: wgpu::TextureFormat) -> &wgpu::RenderPipeline {
        self.clear_pipelines.entry(format).or_insert_with(|| {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("region clear shader"),
                    source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                        r#"
@group(0) @binding(0) var<uniform> color: vec4<f32>;
@vertex fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let positions = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4(positions[index], 0.0, 1.0);
}
@fragment fn fragment() -> @location(0) vec4<f32> { return color; }
"#,
                    )),
                });
            self.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("region clear pipeline"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vertex"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fragment"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: None,
                })
        })
    }
}

impl TextureRegion<'_> {
    /// Begin a colour pass scoped to this region. A partial Clear is encoded as
    /// an initial unblended triangle in the same pass; neighbouring texels load
    /// and store unchanged. Subsequent draws must set their pipeline and bind
    /// groups normally. Raw pass methods can override the viewport/scissor, so
    /// this helper does not sandbox a generator. Fragment position remains in
    /// physical attachment coordinates; subtract `origin()` for local pixels.
    pub fn begin_render_pass<'encoder>(
        &self,
        gpu: &'encoder mut GpuPrepareContext<'_>,
        descriptor: RegionRenderPassDescriptor<'_>,
    ) -> Result<RegionRenderPass<'encoder>, PrepareError> {
        use wgpu::util::DeviceExt;
        if !self
            .texture()
            .usage()
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            return Err("region render target lacks RENDER_ATTACHMENT".into());
        }
        let whole =
            self.origin == [0, 0] && self.size == [self.texture().width(), self.texture().height()];
        if !whole
            && (descriptor.depth_stencil_attachment.is_some()
                || descriptor.store != wgpu::StoreOp::Store)
        {
            return Err(
                "partial region passes require Store and no depth/stencil attachment".into(),
            );
        }
        if &gpu.render_pass_cache.device != gpu.device {
            return Err("region pass cache belongs to a different device".into());
        }
        let partial_clear = match descriptor.load {
            wgpu::LoadOp::Clear(color) if !whole => Some(color),
            _ => None,
        };
        let clear = if let Some(color) = partial_clear {
            if !matches!(
                self.view_format
                    .sample_type(None, Some(gpu.device.features())),
                Some(wgpu::TextureSampleType::Float { .. })
            ) {
                return Err("partial region clear requires a floating-point colour format".into());
            }
            let rgba = [
                color.r as f32,
                color.g as f32,
                color.b as f32,
                color.a as f32,
            ];
            if !rgba.iter().all(|v| v.is_finite()) {
                return Err(
                    "partial region clear colour must be finite and representable as f32".into(),
                );
            }
            let pipeline = gpu.render_pass_cache.clear_pipeline(self.view_format);
            let uniform = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("region clear colour"),
                    contents: bytemuck::cast_slice(&rgba),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("region clear colour"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                }],
            });
            Some((pipeline.clone(), group))
        } else {
            None
        };
        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: self.view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: if partial_clear.is_some() {
                    wgpu::LoadOp::Load
                } else {
                    descriptor.load
                },
                store: descriptor.store,
            },
        })];
        let mut pass = gpu.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: descriptor.label,
            color_attachments: &attachments,
            depth_stencil_attachment: descriptor.depth_stencil_attachment,
            ..Default::default()
        });
        pass.set_viewport(
            self.origin[0] as f32,
            self.origin[1] as f32,
            self.size[0] as f32,
            self.size[1] as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(self.origin[0], self.origin[1], self.size[0], self.size[1]);
        if let Some((pipeline, group)) = clear {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        Ok(pass)
    }
}

pub struct MeshTarget<'a> {
    pub desc: &'a MeshDescriptor,
    /// Exactly `vertex_count * size_of::<Vertex>()` accessible bytes;
    /// usages include COPY_SRC | COPY_DST | VERTEX and descriptor additions.
    pub vertices: wgpu::BufferSlice<'a>,
    /// Present exactly when `index_count != 0`, with `index_count * 4` bytes at
    /// COPY_SRC | COPY_DST | INDEX plus descriptor additions.
    pub indices: Option<wgpu::BufferSlice<'a>>,
}

/// 2D output target matching `desc`. When `desc.size` is [`TextureExtent::Fixed`],
/// `region.size()` equals that exact pixel size; when `desc.size` is
/// [`TextureExtent::Scalable`], the renderer chooses `region.size()`, may invoke
/// preparation multiple times at different resolutions for the same ID, and the
/// generator must produce logically identical content at any assigned resolution.
/// `region.view_format()` equals `desc.format`. The enclosing texture may be larger.
/// Its usages include TEXTURE_BINDING | COPY_SRC | COPY_DST and descriptor additions.
pub struct TextureTarget<'a> {
    pub desc: &'a TextureDescriptor,
    pub region: TextureRegion<'a>,
}
pub struct MeshPrepareContext<'a> {
    pub gpu: GpuPrepareContext<'a>,
    pub target: MeshTarget<'a>,
}
pub struct TexturePrepareContext<'a> {
    pub gpu: GpuPrepareContext<'a>,
    pub target: TextureTarget<'a>,
}
/// Preparation context for per-object (placement-dependent, e.g. backdrop)
/// textures. Prepared once per referencing `Object` in its `Phase` into
/// transient storage, never cached across objects or frames by `TextureId`.
pub struct ObjectTexturePrepareContext<'a> {
    pub gpu: GpuPrepareContext<'a>,
    pub target: TextureTarget<'a>,
    /// Matrix mapping object-local homogeneous coordinates to WebGPU clip
    /// space (`ndc = clip.xy / clip.w`, `x` left-to-right, `y` bottom-to-top).
    pub object_to_clip: Matrix4<f32>,
}
pub struct MaskPrepareContext<'a> {
    pub gpu: GpuPrepareContext<'a>,
    pub target: TextureTarget<'a>,
}

// Optional byte-upload conveniences for preparation callbacks. They record
// staging copies into the supplied encoder and never submit work themselves.

/// Record a byte upload without Queue access; submit remains renderer-owned.
/// Empty data is a no-op. Nonempty data must fit the slice and both its length
/// and physical offset must be copy-aligned; this helper
/// may write a prefix, but the generator must initialize its complete output.
pub fn upload_buffer(
    gpu: &mut GpuPrepareContext<'_>,
    target: wgpu::BufferSlice<'_>,
    bytes: &[u8],
) -> PrepareResult {
    use wgpu::util::DeviceExt;
    let size = buffer_upload_size(target.size().get(), bytes.len())?;
    if size == 0 {
        return Ok(());
    }
    if target.offset() % wgpu::COPY_BUFFER_ALIGNMENT != 0 {
        return Err("buffer upload target offset is not copy aligned".into());
    }
    if !target
        .buffer()
        .usage()
        .contains(wgpu::BufferUsages::COPY_DST)
    {
        return Err("buffer upload target lacks COPY_DST".into());
    }
    if size > gpu.device.limits().max_buffer_size {
        return Err("buffer upload exceeds device buffer limit".into());
    }
    let staging = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("source upload"),
            contents: bytes,
            usage: wgpu::BufferUsages::COPY_SRC,
        });
    gpu.encoder
        .copy_buffer_to_buffer(&staging, 0, target.buffer(), target.offset(), size);
    Ok(())
}

/// Tightly packed rows, padded here to WebGPU's copy alignment.
/// Supported formats are R8Unorm, Rgba8Unorm, Rgba8UnormSrgb and Rgba16Float.
/// Zero dimensions, invalid byte counts and unrepresentable staging sizes fail
/// before any GPU commands are recorded; no conversion or rescaling is performed.
pub fn upload_texture(
    gpu: &mut GpuPrepareContext<'_>,
    target: &TextureTarget<'_>,
    bytes: &[u8],
) -> PrepareResult {
    use wgpu::util::DeviceExt;
    let [w, h] = target.region.size();
    let fixed_size_matches = match target.desc.size {
        TextureExtent::Fixed(expected) => [w, h] == expected,
        TextureExtent::Scalable(_) => true,
    };
    if !fixed_size_matches
        || target.region.view_format() != target.desc.format
        || !target
            .region
            .texture()
            .usage()
            .contains(wgpu::TextureUsages::COPY_DST)
    {
        return Err("texture upload target does not match its descriptor or lacks COPY_DST".into());
    }
    let layout = texture_upload_layout(
        [w, h],
        target.desc.format,
        bytes.len(),
        gpu.device.limits().max_buffer_size,
    )?;
    let data = padded_texture_data(bytes, &layout)?;
    let staging = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("texture source upload"),
            contents: &data,
            usage: wgpu::BufferUsages::COPY_SRC,
        });
    gpu.encoder.copy_buffer_to_texture(
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(layout.padded_row),
                rows_per_image: Some(h),
            },
        },
        wgpu::TexelCopyTextureInfo {
            origin: wgpu::Origin3d {
                x: target.region.origin()[0],
                y: target.region.origin()[1],
                z: 0,
            },
            ..target.region.texture().as_image_copy()
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    Ok(())
}

fn buffer_upload_size(target_size: u64, byte_len: usize) -> Result<u64, PrepareError> {
    let size = u64::try_from(byte_len).map_err(|_| "buffer upload length overflow")?;
    if size > target_size || size % wgpu::COPY_BUFFER_ALIGNMENT != 0 {
        return Err("invalid buffer upload length/alignment".into());
    }
    Ok(size)
}

struct TextureUploadLayout {
    row: usize,
    padded_row: u32,
    staging_size: usize,
}

fn texture_upload_layout(
    [w, h]: [u32; 2],
    format: wgpu::TextureFormat,
    byte_len: usize,
    max_buffer_size: u64,
) -> Result<TextureUploadLayout, PrepareError> {
    let bpp = match format {
        wgpu::TextureFormat::R8Unorm => 1,
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => 4,
        wgpu::TextureFormat::Rgba16Float => 8,
        _ => return Err("unsupported upload format".into()),
    };
    if w == 0 || h == 0 {
        return Err("texture upload dimensions must be nonzero".into());
    }
    let row = w.checked_mul(bpp).ok_or("row size overflow")?;
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_row = row
        .checked_next_multiple_of(alignment)
        .ok_or("row padding overflow")?;
    let byte_len = u64::try_from(byte_len).map_err(|_| "texture upload length overflow")?;
    if byte_len != u64::from(row) * u64::from(h) {
        return Err("invalid texture upload length".into());
    }
    let staging_size = u64::from(padded_row) * u64::from(h);
    if staging_size > max_buffer_size {
        return Err("texture upload exceeds device buffer limit".into());
    }
    // Vec allocations cannot exceed isize::MAX even on a 64-bit host. Check
    // before narrowing to usize; padded rows can overflow a 32-bit allocation
    // even when the tightly packed input byte slice fits that address space.
    let staging_size = usize::try_from(staging_size)
        .ok()
        .filter(|size| *size <= isize::MAX as usize)
        .ok_or("texture staging allocation size overflow")?;
    Ok(TextureUploadLayout {
        row: usize::try_from(row).map_err(|_| "texture row size overflow")?,
        padded_row,
        staging_size,
    })
}

fn padded_texture_data(
    bytes: &[u8],
    layout: &TextureUploadLayout,
) -> Result<Vec<u8>, PrepareError> {
    let mut data = Vec::new();
    data.try_reserve_exact(layout.staging_size)?;
    data.resize(layout.staging_size, 0);
    for (source, target) in bytes
        .chunks_exact(layout.row)
        .zip(data.chunks_exact_mut(layout.padded_row as usize))
    {
        target[..layout.row].copy_from_slice(source);
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_bounds_reject_empty_overflow_and_outside_extent() {
        assert!(validate_region_bounds([8, 9], [3, 4], [5, 5]).is_ok());
        for (origin, size) in [
            ([0, 0], [0, 1]),
            ([8, 0], [1, 1]),
            ([0, 8], [1, 2]),
            ([u32::MAX, 0], [2, 1]),
        ] {
            assert!(validate_region_bounds([8, 9], origin, size).is_err());
        }
    }

    #[test]
    fn cropped_copies_preserve_pixel_correspondence_for_both_edges() {
        // Compare interval clipping to independent enumeration of every requested
        // pixel pair, including empty requests and both negative origins.
        for src in -5..=6 {
            for dst in -5..=6 {
                for size in 0..=8 {
                    let pairs: Vec<_> = (0..size as i32)
                        .filter_map(|i| {
                            ((0..3).contains(&(src + i)) && (0..4).contains(&(dst + i)))
                                .then_some(((src + i) as u32, (dst + i) as u32))
                        })
                        .collect();
                    let result = crop_copy([3, 1], [4, 1], [src, 0], [dst, 0], [size, 1]);
                    match pairs.first() {
                        None => assert_eq!(result, None),
                        Some(&(s, d)) => assert_eq!(
                            result,
                            Some(CroppedCopy {
                                src: [s, 0],
                                dst: [d, 0],
                                size: [pairs.len() as u32, 1]
                            })
                        ),
                    }
                }
            }
        }
        assert_eq!(
            crop_copy([8, 7], [9, 8], [-2, 1], [1, -3], [10, 10]),
            Some(CroppedCopy {
                src: [0, 4],
                dst: [3, 0],
                size: [6, 3]
            })
        );
        assert_eq!(
            crop_copy([1, 1], [1, 1], [i32::MIN, 0], [i32::MAX, 0], [u32::MAX, 1]),
            None
        );
    }

    #[test]
    fn layout_requirements_are_immutable_definition_metadata_not_content_ids() {
        let desc = TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::R8Unorm);
        let source = TextureSource::new(desc, |_| Ok(()));
        assert_eq!(source.output_layout(), PrepareOutputLayout::WholeResource);
        let region_source = source
            .clone()
            .with_output_layout(PrepareOutputLayout::AnyRegion);
        assert_eq!(source.id(), region_source.id());
        let mut a = ResourcePool::default();
        a.share_texture(&source).expect("first definition");
        assert!(a.share_texture(&region_source).is_err());
        let mut b = ResourcePool::default();
        b.share_texture(&region_source)
            .expect("independent definition");
        assert!(a.import(&b).is_err());
        assert_eq!(
            a.texture(source.id())
                .expect("unchanged definition")
                .output_layout(),
            PrepareOutputLayout::WholeResource
        );
        assert_eq!(
            MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()))
                .with_output_layout(PrepareOutputLayout::AnyRegion)
                .output_layout(),
            PrepareOutputLayout::AnyRegion
        );
        assert_eq!(
            MaskSource::new(desc, |_| Ok(()))
                .with_output_layout(PrepareOutputLayout::AnyRegion)
                .output_layout(),
            PrepareOutputLayout::AnyRegion
        );
    }

    #[test]
    fn buffer_upload_rejects_unaligned_or_oversized_data_but_allows_empty() {
        assert_eq!(buffer_upload_size(0, 0).expect("empty upload is valid"), 0);
        assert_eq!(buffer_upload_size(8, 4).expect("aligned prefix fits"), 4);
        assert!(buffer_upload_size(8, 3).is_err());
        assert!(buffer_upload_size(8, 12).is_err());
    }

    #[test]
    fn texture_rows_preserve_pixels_and_zero_the_padding() {
        let bytes: Vec<u8> = (0..24).collect();
        let layout = texture_upload_layout([3, 2], wgpu::TextureFormat::Rgba8Unorm, bytes.len(), 512)
            .expect("two short rows fit the staging buffer");
        let padded = padded_texture_data(&bytes, &layout).expect("small CPU allocation succeeds");
        assert_eq!(padded.len(), 512);
        assert_eq!(&padded[..12], &bytes[..12]);
        assert_eq!(&padded[256..268], &bytes[12..]);
        assert!(padded[12..256].iter().all(|b| *b == 0));
        assert!(padded[268..].iter().all(|b| *b == 0));
    }

    #[test]
    fn aligned_rows_need_no_extra_padding_for_each_supported_format() {
        for (format, width) in [
            (wgpu::TextureFormat::R8Unorm, 256),
            (wgpu::TextureFormat::Rgba8Unorm, 64),
            (wgpu::TextureFormat::Rgba8UnormSrgb, 64),
            (wgpu::TextureFormat::Rgba16Float, 32),
        ] {
            let bytes = vec![19; 512];
            let layout = texture_upload_layout([width, 2], format, bytes.len(), 512)
                .expect("aligned rows occupy exactly their packed byte count");
            assert_eq!(
                padded_texture_data(&bytes, &layout).expect("small CPU allocation succeeds"),
                bytes
            );
        }
    }

    #[test]
    fn empty_extents_bad_lengths_and_unsupported_formats_fail_on_cpu() {
        for size in [[0, 1], [1, 0], [0, 0]] {
            assert!(texture_upload_layout(size, wgpu::TextureFormat::R8Unorm, 0, 1024).is_err());
        }
        assert!(texture_upload_layout([2, 2], wgpu::TextureFormat::R8Unorm, 3, 1024).is_err());
        assert!(texture_upload_layout([2, 2], wgpu::TextureFormat::R8Unorm, 5, 1024).is_err());
        assert!(
            texture_upload_layout([1, 1], wgpu::TextureFormat::Depth32Float, 4, 1024).is_err()
        );
    }

    #[test]
    fn row_overflow_and_padded_device_limit_fail_without_allocating() {
        assert!(
            texture_upload_layout([u32::MAX, 1], wgpu::TextureFormat::Rgba16Float, 0, u64::MAX)
                .is_err()
        );
        assert!(
            texture_upload_layout([u32::MAX, 1], wgpu::TextureFormat::R8Unorm, 0, u64::MAX).is_err()
        );
        // Two one-byte source rows require two 256-byte staging rows.
        assert!(texture_upload_layout([1, 2], wgpu::TextureFormat::R8Unorm, 2, 511).is_err());
        assert!(texture_upload_layout([1, 2], wgpu::TextureFormat::R8Unorm, 2, 512).is_ok());
    }

    #[test]
    fn staging_larger_than_addressable_allocation_fails_without_allocating() {
        // Width one keeps the logical bytes representable on 32-bit hosts while
        // padding overflows their address space. On 64-bit hosts the wide image
        // fits usize, but its staging allocation exceeds Vec's isize::MAX bound.
        let size = if usize::BITS == 32 {
            [1, u32::MAX]
        } else {
            [0x8000_0100, u32::MAX]
        };
        let byte_len = usize::try_from(u64::from(size[0]) * u64::from(size[1]))
            .expect("the declared packed byte count fits this architecture");
        let error = texture_upload_layout(size, wgpu::TextureFormat::R8Unorm, byte_len, u64::MAX)
            .err()
            .expect("oversized CPU staging must be rejected before allocation");
        assert!(error.to_string().contains("allocation size overflow"));
    }

    #[test]
    fn duplicate_registration_is_rejected_without_replacing_original() {
        let mut pool = ResourcePool::default();
        let desc = TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm);
        let first = TextureSource::new(desc, |_| Ok(()));
        let id = first.id();
        pool.insert_texture(first).expect("first definition");
        let different = TextureDescriptor::fixed([2, 2], wgpu::TextureFormat::Rgba8Unorm);
        assert!(
            pool.insert_texture(TextureSource::with_id(id, different, |_| Ok(())))
                .is_err()
        );
        assert_eq!(
            *pool.texture(id).expect("original remains").descriptor(),
            desc
        );
        assert_eq!(pool.len(), 1);
    }

    #[test]
    fn fresh_ids_share_generators_and_preserve_their_output_contracts() {
        use std::sync::Arc;

        use TextureGenerator::{PerObject, Shared};

        let mesh = MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()))
            .with_output_layout(PrepareOutputLayout::AnyRegion);
        let fresh = mesh.with_fresh_id();
        assert_ne!(fresh.id(), mesh.id());
        assert_eq!(fresh.descriptor(), mesh.descriptor());
        assert_eq!(fresh.output_layout(), mesh.output_layout());
        assert!(Arc::ptr_eq(&fresh.prepare, &mesh.prepare));

        let desc = TextureDescriptor::fixed([4, 4], wgpu::TextureFormat::Rgba8Unorm);
        for texture in [
            TextureSource::new(desc, |_| Ok(())),
            TextureSource::per_object(desc, |_| Ok(())),
        ] {
            let texture = texture.with_output_layout(PrepareOutputLayout::AnyRegion);
            let fresh = texture.with_fresh_id();
            assert_ne!(fresh.id(), texture.id());
            assert_eq!(fresh.descriptor(), texture.descriptor());
            assert_eq!(fresh.output_layout(), texture.output_layout());
            match (&texture.generator, &fresh.generator) {
                (Shared(a), Shared(b)) => assert!(Arc::ptr_eq(a, b)),
                (PerObject(a), PerObject(b)) => assert!(Arc::ptr_eq(a, b)),
                _ => panic!("generator kind changed"),
            }
        }
    }

    #[test]
    fn ids_are_unique_across_resource_types_and_concurrent_allocation() {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    (0..500)
                        .flat_map(|_| {
                            [
                                MeshId::new().get(),
                                TextureId::new().get(),
                                MaskId::new().get(),
                            ]
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let ids: std::collections::HashSet<_> = handles
            .into_iter()
            .flat_map(|h| h.join().expect("ID allocator thread"))
            .collect();
        assert_eq!(ids.len(), 6000);
    }

    #[test]
    fn composing_definitions_uses_content_identity_not_closure_pointer_identity() {
        let desc = TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm);
        let id = TextureId::new();
        let mut a = ResourcePool::default();
        let mut b = ResourcePool::default();
        a.insert_texture(TextureSource::with_id(id, desc, |_| Ok(())))
            .expect("first definition");
        b.insert_texture(TextureSource::with_id(id, desc, |_| Ok(())))
            .expect("same content reconstructed independently");
        a.import(&b)
            .expect("caller promises same logical content for this ID");
        assert_eq!(a.len(), 1);
        assert!(
            a.insert_texture(TextureSource::with_id(id, desc, |_| Ok(())))
                .is_err(),
            "direct duplicate submissions remain errors"
        );
    }

    #[test]
    fn conflicting_import_leaves_all_resource_types_unchanged() {
        let mut destination = ResourcePool::default();
        let mut incoming = ResourcePool::default();
        let desc = TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::R8Unorm);
        let mask = MaskSource::new(desc, |_| panic!("registration must not prepare resources"));
        let mask_id = mask.id();
        destination.insert_mask(mask).expect("original mask");
        incoming
            .insert_mask(MaskSource::with_id(
                mask_id,
                TextureDescriptor::fixed([2, 2], desc.format),
                |_| panic!("registration must not prepare resources"),
            ))
            .expect("conflicting definition in a separate pool");
        let mesh_id = incoming
            .insert_mesh(MeshSource::new(MeshDescriptor::triangles(3, 0), |_| {
                panic!("registration must not prepare resources")
            }))
            .expect("new mesh");

        assert!(destination.import(&incoming).is_err());
        assert_eq!(destination.len(), 1);
        assert!(destination.mesh(mesh_id).is_none());
        assert_eq!(
            *destination
                .mask(mask_id)
                .expect("original mask")
                .descriptor(),
            desc
        );
    }

    #[test]
    fn texture_extent_canonical_equality_hashing_and_conflict_detection() {
        use std::hash::{DefaultHasher, Hash, Hasher};

        let hash_of = |extent: TextureExtent| {
            let mut hasher = DefaultHasher::new();
            extent.hash(&mut hasher);
            hasher.finish()
        };

        let pos_zero = TextureExtent::Scalable([0.0, 12.5]);
        let neg_zero = TextureExtent::Scalable([-0.0, 12.5]);
        assert_eq!(pos_zero, neg_zero);
        assert_eq!(hash_of(pos_zero), hash_of(neg_zero));

        let nan_a = TextureExtent::Scalable([f32::NAN, 1.0]);
        let nan_b = TextureExtent::Scalable([f32::from_bits(0x7fc0_1234), 1.0]);
        assert_eq!(nan_a, nan_b);
        assert_eq!(hash_of(nan_a), hash_of(nan_b));

        assert_ne!(
            TextureExtent::Fixed([10, 20]),
            TextureExtent::Scalable([10.0, 20.0])
        );

        let mut pool = ResourcePool::default();
        let scalable = TextureSource::new(
            TextureDescriptor::scalable([16.0, 8.0], wgpu::TextureFormat::Rgba8Unorm),
            |_| Ok(()),
        );
        let id = pool.insert_texture(scalable).expect("first scalable texture");
        let conflicting = TextureSource::with_id(
            id,
            TextureDescriptor::scalable([16.5, 8.0], wgpu::TextureFormat::Rgba8Unorm),
            |_| Ok(()),
        );
        assert!(pool.insert_texture(conflicting).is_err());
    }

    #[test]
    fn sharing_and_retention_do_not_prepare_or_invalidate_provider_definitions() {
        let source = MeshSource::new(MeshDescriptor::triangles(3, 0), |_| {
            panic!("pool operations must not prepare resources")
        });
        let mut pool = ResourcePool::default();
        assert_eq!(pool.share_mesh(&source).expect("first share"), source.id());
        pool.share_mesh(&source).expect("repeated share");
        assert_eq!(pool.mesh_ids().collect::<Vec<_>>(), vec![source.id()]);
        pool.retain_meshes(|_| false);
        assert!(pool.is_empty());
        pool.share_mesh(&source)
            .expect("provider definition remains reusable");
        assert_eq!(pool.len(), 1);
    }

    #[test]
    fn per_object_texture_source_distinguishes_kind_and_rejects_pool_conflict() {
        let desc = TextureDescriptor::fixed([4, 4], wgpu::TextureFormat::Rgba8Unorm);
        let per_object = TextureSource::per_object(desc, |_| Ok(()));
        assert!(per_object.is_per_object());

        let same_per_object =
            TextureSource::per_object_with_id(per_object.id(), desc, |_| Ok(()));
        assert!(same_per_object.is_per_object());

        let conflicting_shared = TextureSource::with_id(per_object.id(), desc, |_| Ok(()));
        assert!(!conflicting_shared.is_per_object());

        let mut pool = ResourcePool::default();
        assert_eq!(pool.share_texture(&per_object).unwrap(), per_object.id());
        assert_eq!(
            pool.share_texture(&same_per_object).unwrap(),
            per_object.id()
        );
        assert!(pool.share_texture(&conflicting_shared).is_err());
    }

    #[test]
    fn render_snapshot_ndc_to_uv_maps_corners_and_center_for_subregion() {
        // Region occupies u in [0.25, 0.75] (scale 0.5, bias 0.25),
        // v in [0.2, 0.6] (scale 0.4, bias 0.2).
        let [sx, sy, bx, by] = ndc_to_uv_from_region([0.5, 0.4, 0.25, 0.2]);
        let map = |ndc_x: f32, ndc_y: f32| [ndc_x * sx + bx, ndc_y * sy + by];

        assert_eq!(map(-1.0, 1.0), [0.25, 0.2]);
        assert_eq!(map(1.0, -1.0), [0.75, 0.6]);
        assert_eq!(map(0.0, 0.0), [0.5, 0.4]);
    }
}
