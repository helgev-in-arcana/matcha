//! Test parents for measuring a child under explicit constraints.
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};

/// Save the measurement made during layout, then give the child the full bounds.
pub(crate) struct MeasureProbe<V: View> {
    pub constraints: Constraints,
    pub observed: Arc<Mutex<Option<Measured>>>,
    pub child: V,
}

impl<V: View> View for MeasureProbe<V> {
    type W = MeasureProbeWidget<V>;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            widget.constraints = self.constraints;
            (widget, Dirty::LAYOUT)
        } else {
            (
                Box::new(MeasureProbeWidget::<V> {
                    constraints: self.constraints,
                    observed: Arc::clone(&self.observed),
                    _marker: PhantomData,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| children.child(&self.child));
        (widget, dirty)
    }
}

pub(crate) struct MeasureProbeWidget<V: View> {
    constraints: Constraints,
    observed: Arc<Mutex<Option<Measured>>>,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> Widget for MeasureProbeWidget<V> {
    type V = MeasureProbe<V>;

    fn measure(
        &self,
        _: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let mut out = Measured::default();
        children.for_each(|_, mut child| {
            out = child.measure(self.constraints, ctx);
        });
        out
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        children.for_each(|_, mut child| {
            let m = child.measure(self.constraints, ctx);
            *self.observed.lock().expect("probe lock") = Some(m);
            child.layout(
                Position {
                    bounds,
                    ..Position::default()
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }
}

impl<V: View> WidgetInput for MeasureProbeWidget<V> {}

impl<V: View> WidgetRender for MeasureProbeWidget<V> {}
