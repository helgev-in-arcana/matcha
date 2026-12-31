//! Widget-local drawing definitions ([`Draw`], [`Paint`], and [`Mask`]).

use nalgebra::Matrix4;
use smallvec::SmallVec;

const COLOR_SMALLVEC: usize = 2;

/// Own content is painted before children. Siblings paint in ascending z-index,
/// with ties following the parent's child order.
#[derive(Clone, Default)]
pub struct Draw {
    pub color: SmallVec<[Paint; COLOR_SMALLVEC]>,
    /// Range of color paints passed to [super::WidgetRender::animate].
    /// The default empty range has no callback or scheduling cost.
    pub animated: std::ops::Range<usize>,
    /// Coverage applied to this widget's colors and its entire descendant subtree.
    /// Nested coverage multiplies. This is a visual mask, not a pointer hit-test shape.
    pub mask: Option<Mask>,
}

/// Per-frame values initialized from the original cached paint on each call.
#[derive(Clone, Copy)]
pub struct PaintParams {
    pub transform: Matrix4<f32>,
    pub opacity: f32,
}

#[derive(Clone)]
pub struct Paint {
    pub mesh: render_interface::MeshSource,
    pub texture: render_interface::TextureSource,
    /// Object-local -> widget-local; ancestors' placement is composed during Scene assembly.
    pub transform: Matrix4<f32>,
    pub opacity: f32,
    /// Explicit depth and scheduling policy. Default preserves paint order.
    /// Sorting affects rendering only. Equal-depth hits still follow UI paint order.
    pub render_mode: render_interface::RenderMode,
    /// Coverage applied only to this paint, composed under any enclosing [`Draw::mask`].
    /// `mask.transform` is mask-local -> widget-local, matching [`Draw::mask`].
    pub mask: Option<Mask>,
    /// Whether `texture` reads the phase-start snapshot.
    /// Scene assembly starts a new phase before this paint if the current phase has objects.
    /// Shared snapshot readers get a fresh texture ID on each scene build. Per-object
    /// textures keep their managed ID and are prepared for each referencing object.
    pub reads_backdrop: bool,
}

#[derive(Clone)]
pub struct Mask {
    pub mesh: render_interface::MeshSource,
    pub mask: render_interface::MaskSource,
    /// Mask-local -> widget-local. Parent masks contribute coverage, not another transform.
    pub transform: Matrix4<f32>,
}
