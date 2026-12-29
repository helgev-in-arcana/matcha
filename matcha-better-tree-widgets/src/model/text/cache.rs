//! Text layout identity and lazy paint shared by read-only and editable text.
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::widget::Paint;

use super::{TextLayout, build_text_paint};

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
