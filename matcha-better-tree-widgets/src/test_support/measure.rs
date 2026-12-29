//! Test parents for measuring a child under explicit constraints.
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};

pub(crate) trait MeasureLog: Send + 'static {
    fn record(&mut self, measured: Measured);
}

impl MeasureLog for Option<Measured> {
    fn record(&mut self, measured: Measured) {
        *self = Some(measured);
    }
}

impl MeasureLog for Vec<Measured> {
    fn record(&mut self, measured: Measured) {
        self.push(measured);
    }
}

#[derive(Default)]
pub(crate) struct ProbeState {
    pub measured_constraints: Vec<Constraints>,
    pub layout_bounds: Vec<Bounds>,
    pub parent_measured: Vec<Measured>,
}

impl MeasureLog for ProbeState {
    fn record(&mut self, measured: Measured) {
        self.parent_measured.push(measured);
    }
}

/// Save the measurement made during layout, then give the child the full bounds.
pub(crate) struct MeasureProbe<V: View, T = Option<Measured>> {
    pub constraints: Constraints,
    pub observed: Arc<Mutex<T>>,
    pub child: V,
}

impl<V: View, T: MeasureLog> View for MeasureProbe<V, T> {
    type W = MeasureProbeWidget<V, T>;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            widget.constraints = self.constraints;
            (widget, Dirty::LAYOUT)
        } else {
            (
                Box::new(MeasureProbeWidget::<V, T> {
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

pub(crate) struct MeasureProbeWidget<V: View, T> {
    constraints: Constraints,
    observed: Arc<Mutex<T>>,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View, T: MeasureLog> Widget for MeasureProbeWidget<V, T> {
    type V = MeasureProbe<V, T>;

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
            self.observed.lock().expect("probe lock").record(m);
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

impl<V: View, T: MeasureLog> WidgetInput for MeasureProbeWidget<V, T> {}

impl<V: View, T: MeasureLog> WidgetRender for MeasureProbeWidget<V, T> {}
