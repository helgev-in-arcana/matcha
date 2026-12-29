//! Text layout identity and lazy paint shared by read-only and editable text.
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::widget::Paint;

use super::{TextEngine, TextLayout, build_text_paint};

/// An engine is identified by both its instance and its font generation.
/// Shaping during a redraw must not hide a pending relayout from poll or update.
#[derive(Default)]
pub(crate) struct FontVersions {
    notified: Option<(u64, u64)>,
    shaped: Option<(u64, u64)>,
    pub laid_out: Option<(u64, u64)>,
}

impl FontVersions {
    pub fn new(ctx: &Context<'_>) -> Self {
        let initial = ctx.resource::<TextEngine>().map(|engine| engine.version());
        Self {
            notified: initial,
            shaped: initial,
            laid_out: None,
        }
    }

    /// Acknowledge a change once, and only when cached work depends on it.
    pub fn poll(&mut self, ctx: &Context<'_>, has_shapes: bool) -> Option<(u64, u64)> {
        let current = ctx.resource::<TextEngine>()?.version();
        if self.notified == Some(current) || (!has_shapes && self.laid_out.is_none()) {
            return None;
        }
        self.notified = Some(current);
        Some(current)
    }

    /// The first measurement may create the engine after mount.
    pub fn record_initial_version(&mut self, current: (u64, u64)) {
        self.notified.get_or_insert(current);
    }

    /// Returns whether previously shaped text must be discarded.
    #[must_use]
    pub fn sync_shaping(&mut self, current: (u64, u64)) -> bool {
        self.shaped.replace(current) != Some(current)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LayoutKey {
    width_bits: u32,
    height_bits: u32,
}

impl LayoutKey {
    pub fn from_bounds(bounds: Bounds) -> Self {
        Self {
            width_bits: canonical_f32_bits(bounds.x),
            height_bits: canonical_f32_bits(bounds.y),
        }
    }
}

#[inline]
fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0_f32.to_bits()
    } else if value.is_nan() {
        f32::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

/// A paint is valid for exactly one line-broken layout. Keep both in the same
/// allocation so eviction cannot leave a paint attached to a different layout.
#[derive(Clone)]
pub(crate) struct CachedLayout(Arc<LayoutData>);

struct LayoutData {
    layout: TextLayout,
    paint: OnceLock<Option<Paint>>,
}

impl CachedLayout {
    pub fn new(layout: TextLayout) -> Self {
        Self(Arc::new(LayoutData {
            layout,
            paint: OnceLock::new(),
        }))
    }

    // Widget opacity and scrolling are applied only to the returned clone.
    pub fn paint(&self, ctx: &mut Context<'_>) -> Option<Paint> {
        self.0
            .paint
            .get_or_init(|| build_text_paint(&self.0.layout, 1.0, ctx))
            .clone()
    }
}

impl Deref for CachedLayout {
    type Target = TextLayout;

    fn deref(&self) -> &Self::Target {
        &self.0.layout
    }
}
