//! Core layout widgets built on proposal-based [`Measured`](matcha_better_tree::metrics::Measured)
//! negotiation and [`metrics`](crate::metrics) primitives.
//!
//! Layout views declare their children during [`View::apply`]. Each mount retains its own
//! widget and layout caches.

mod align;
mod anchored;
mod aspect_ratio;
mod empty;
mod flex;
mod flow;
mod grid;
mod padding;
mod sized;
mod stack;
mod transform;
mod wrap;

use matcha_better_tree::widget::{AnyView, Dirty, TreeContext, View};

use crate::metrics::{Alignment, EdgeInsets, Length};

/// For layouts whose entire mounted state is a set of copyable settings.
/// Compare those fields without requiring the child view to implement PartialEq.
fn apply_settings<W, P: PartialEq>(
    widget: Option<Box<W>>,
    next: W,
    settings: impl Fn(&W) -> P,
) -> (Box<W>, Dirty) {
    match widget {
        None => (Box::new(next), Dirty::empty()),
        Some(w) if settings(&w) == settings(&next) => (w, Dirty::empty()),
        Some(mut w) => {
            *w = next;
            (w, Dirty::LAYOUT)
        }
    }
}

// The parent owns the placement hints alongside each heterogeneous view.
struct LayoutChild<P> {
    view: Box<dyn AnyView>,
    item: P,
    z_index: i32,
}

impl<P> LayoutChild<P> {
    fn new(view: impl View, item: P, z_index: i32) -> Self {
        Self {
            view: Box::new(view),
            item,
            z_index,
        }
    }
}

fn declare_children<P: Copy + PartialEq>(ctx: TreeContext<'_, P>, items: &[LayoutChild<P>]) {
    ctx.children(|children| {
        for child in items {
            children.child_with_z_index(&*child.view, child.item, child.z_index);
        }
    });
}

pub use align::Align;
pub use anchored::{AnchorPlacement, Anchored};
pub use aspect_ratio::AspectRatio;
pub use empty::Empty;
pub use flex::{Flex, FlexItem, FlexSizing, column, row};
pub use grid::{Grid, GridItem, TrackSize};
pub use padding::Padding;
pub(crate) use padding::{layout_padded, measure_padded};
pub use sized::SizedBox;
pub use stack::{Stack, StackItem, StackPlacement};
pub use transform::Transform;
pub use wrap::Wrap;

/// Ergonomic postfix builders for wrapping any [`View`] in core layout containers.
///
/// Postfix combinators wrap **inside-out**: each chained call becomes the parent of the
/// previous view (e.g. `view.padding_all(8.0).center()` builds `Align::center(Padding::all(8.0, view))`).
pub trait LayoutExt: View + Sized {
    /// Wraps `self` in a [`Padding`] with the given [`EdgeInsets`].
    #[must_use]
    fn padding(self, insets: EdgeInsets) -> Padding<Self> {
        Padding::new(insets, self)
    }

    /// Wraps `self` in a [`Padding`] with uniform inset `value` on all four sides.
    #[must_use]
    fn padding_all(self, value: f32) -> Padding<Self> {
        Padding::all(value, self)
    }

    /// Wraps `self` in a [`Padding`] with symmetric `horizontal` and `vertical` insets.
    #[must_use]
    fn padding_xy(self, horizontal: f32, vertical: f32) -> Padding<Self> {
        Padding::symmetric(horizontal, vertical, self)
    }

    /// Wraps `self` in a [`SizedBox`] with explicit [`Length`] directives on both axes.
    #[must_use]
    fn sized(self, width: Length, height: Length) -> SizedBox<Self> {
        SizedBox::new(self).width(width).height(height)
    }

    /// Wraps `self` in a [`SizedBox`] with fixed logical-pixel `width` and `height`.
    #[must_use]
    fn sized_px(self, width: f32, height: f32) -> SizedBox<Self> {
        SizedBox::fixed(width, height, self)
    }

    /// Wraps `self` in a [`SizedBox`] with the given `width` directive and `Length::Fit` height.
    #[must_use]
    fn width(self, width: Length) -> SizedBox<Self> {
        SizedBox::new(self).width(width)
    }

    /// Wraps `self` in a [`SizedBox`] with `Length::Fit` width and the given `height` directive.
    #[must_use]
    fn height(self, height: Length) -> SizedBox<Self> {
        SizedBox::new(self).height(height)
    }

    /// Sizes the depth while preserving the child's width and height.
    #[must_use]
    fn depth(self, depth: Length) -> SizedBox<Self> {
        SizedBox::new(self).depth(depth)
    }

    /// Wraps `self` in an [`Align`] with the given [`Alignment`].
    #[must_use]
    fn align(self, alignment: Alignment) -> Align<Self> {
        Align::new(alignment, self)
    }

    /// Wraps `self` in an [`Align`] centered on both XY axes (`Alignment::CENTER`).
    #[must_use]
    fn center(self) -> Align<Self> {
        Align::center(self)
    }

    /// Wraps `self` in an identity [`Transform`] for further chained affine configuration.
    #[must_use]
    fn transform(self) -> Transform<Self> {
        Transform::new(self)
    }

    /// Wraps `self` in an [`AspectRatio`] with the given `width / height` ratio.
    #[must_use]
    fn aspect_ratio(self, ratio: f32) -> AspectRatio<Self> {
        AspectRatio::new(ratio, self)
    }
}

impl<V: View + Sized> LayoutExt for V {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_ext_methods_build_equivalent_wrappers() {
        let insets = EdgeInsets::only(1.0, 2.0, 3.0, 4.0);
        assert_eq!(Empty::new().padding(insets), Padding::new(insets, Empty::new()));
        assert_eq!(Empty::new().padding_all(8.0), Padding::all(8.0, Empty::new()));
        assert_eq!(
            Empty::new().padding_xy(12.0, 6.0),
            Padding::symmetric(12.0, 6.0, Empty::new())
        );

        assert_eq!(
            Empty::new().sized(Length::px(40.0), Length::FULL),
            SizedBox::new(Empty::new())
                .width(Length::px(40.0))
                .height(Length::FULL)
        );
        assert_eq!(
            Empty::new().sized_px(30.0, 20.0),
            SizedBox::fixed(30.0, 20.0, Empty::new())
        );
        assert_eq!(
            Empty::new().width(Length::px(50.0)),
            SizedBox::new(Empty::new()).width(Length::px(50.0))
        );
        assert_eq!(
            Empty::new().height(Length::px(60.0)),
            SizedBox::new(Empty::new()).height(Length::px(60.0))
        );

        // Inherent SizedBox::width/height take precedence over LayoutExt when chaining on SizedBox.
        let chained: SizedBox<Empty> = Empty::new()
            .width(Length::px(50.0))
            .height(Length::px(60.0));
        assert_eq!(chained, SizedBox::fixed(50.0, 60.0, Empty::new()));

        assert_eq!(
            Empty::new().align(Alignment::BOTTOM_RIGHT),
            Align::new(Alignment::BOTTOM_RIGHT, Empty::new())
        );
        assert_eq!(Empty::new().center(), Align::center(Empty::new()));
        assert_eq!(
            Empty::new().transform().translate(5.0, 10.0),
            Transform::new(Empty::new()).translate(5.0, 10.0)
        );
        assert_eq!(
            Empty::new().aspect_ratio(16.0 / 9.0),
            AspectRatio::new(16.0 / 9.0, Empty::new())
        );
    }
}
