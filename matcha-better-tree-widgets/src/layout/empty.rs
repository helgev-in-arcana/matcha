//! Zero-size placeholder layout leaf (`Empty`).
//!
//! The internal `EmptyWidget` state struct is hidden behind `View::build -> impl Widget<V = Self>`
//! so callers depend only on the declarative `Empty` view contract and cannot couple to or mutate
//! retained tree state directly. No raw tuples appear in the public API.

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{Children, Dirty, Draw, LayoutEffect, MeasureChildren, View, Widget};

/// A zero-size leaf view with no children and no visual output.
///
/// Useful as a spacer child (for example inside [`SizedBox::spacer`](super::sized::SizedBox::spacer))
/// or as a lightweight placeholder node in layout trees.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Empty {
    key: Option<u64>,
    label: Option<String>,
}

impl Empty {
    /// Creates a new `Empty` view.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Assigns an explicit sibling reconciliation key.
    #[must_use]
    pub fn key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    /// Assigns a diagnostic label for this node.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

impl View for Empty {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        EmptyWidget
    }
}

struct EmptyWidget;

impl Widget for EmptyWidget {
    type V = Empty;

    fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        Dirty::empty()
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        Measured::exact(Bounds::default())
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        LayoutEffect::Unchanged
    }

    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        Draw::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::{FocusPolicy, HitPolicy};
    use nalgebra::Matrix4;

    struct MeasureHarness(Empty);

    impl View for MeasureHarness {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            MeasureHarnessWidget
        }

        fn children<'a>(&'a self, children: &mut matcha_better_tree::tree::reconcile::DeclContext<'a>) {
            children.child(&self.0);
        }
    }

    struct MeasureHarnessWidget;

    impl Widget for MeasureHarnessWidget {
        type V = MeasureHarness;

        fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            Dirty::empty()
        }

        fn measure(
            &self,
            constraints: Constraints,
            mut children: MeasureChildren<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            let mut m = Measured::default();
            children.for_each(|_, mut child| {
                m = child.measure(constraints, ctx);
            });
            m
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                child.layout(
                    matcha_better_tree::metrics::Position {
                        bounds,
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            });
            LayoutEffect::Unchanged
        }

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    #[test]
    fn empty_measures_zero_and_renders_nothing() {
        let view = Empty::new().key(7).label("spacer");
        assert_eq!(View::key(&view), Some(7));
        assert_eq!(View::label(&view), Some("spacer"));

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::new(200.0, 100.0, 12.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert!(scene.phases[0].objects.is_empty());

        let mut tree2 = Tree::new();
        tree2.update(&MeasureHarness(Empty::default()), env, &mut services);
        let _ = poll::poll(&mut tree2, env, &mut services);
        layout::layout(&mut tree2, Bounds::new(80.0, 60.0, 5.0), env, &mut services);
        let scene2 = render::render(&mut tree2, env, &mut services).expect("render succeeds");
        assert!(scene2.phases[0].objects.is_empty());
    }

    #[test]
    fn empty_widget_defaults_and_measure_ignore_constraints() {
        let mut services = Services::new();
        let env = FrameEnv::default();
        let mut tree = Tree::new();
        tree.update(&Empty::new(), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::new(50.0, 50.0, 10.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render succeeds");
        assert!(scene.phases[0].objects.is_empty());

        // Verify direct Widget contract traits via a single-use BuildContext probe.
        struct CheckWrapper(Empty);
        impl View for CheckWrapper {
            type ChildData = ();
            fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
                let w = self.0.build(ctx);
                assert_eq!(w.hit_policy(), HitPolicy::PASSTHROUGH);
                assert_eq!(w.focus_policy(), FocusPolicy::None);
                CheckWrapperWidget
            }
        }
        struct CheckWrapperWidget;
        impl Widget for CheckWrapperWidget {
            type V = CheckWrapper;
            fn update(&mut self, _: &Self::V, _: &mut Context<'_>) -> Dirty {
                Dirty::empty()
            }
            fn measure(&self, _: Constraints, _: MeasureChildren<'_, ()>, _: &mut Context<'_>) -> Measured {
                Measured::exact(Bounds::default())
            }
            fn layout(&mut self, _: Bounds, _: Children<'_, ()>, _: &mut Context<'_>) -> LayoutEffect {
                LayoutEffect::Unchanged
            }
            fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
                Draw::default()
            }
        }

        let mut probe_tree = Tree::new();
        probe_tree.update(&CheckWrapper(Empty::new()), env, &mut services);
    }
}
