//! Record the constraints, measured sizes and bounds used by test layouts.
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, Draw, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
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
pub(crate) type MeasureProbe<V, T = Option<Measured>> = ProbeParent<V, T, false>;

/// Record the latest result in both callbacks and follow the current view's output.
pub(crate) type MeasureAndLayoutProbe<V> = ProbeParent<V, Option<Measured>, true>;

pub(crate) struct ProbeParent<V: View, T, const BOTH: bool> {
    pub constraints: Constraints,
    pub observed: Arc<Mutex<T>>,
    pub child: V,
}

impl<V: View, T: MeasureLog, const BOTH: bool> View for ProbeParent<V, T, BOTH> {
    type W = MeasureProbeWidget<V, T, BOTH>;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            widget.constraints = self.constraints;
            if BOTH {
                widget.observed = Arc::clone(&self.observed);
            }
            (widget, Dirty::LAYOUT)
        } else {
            (
                Box::new(MeasureProbeWidget {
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

pub(crate) struct MeasureProbeWidget<V: View, T, const BOTH: bool> {
    constraints: Constraints,
    observed: Arc<Mutex<T>>,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View, T: MeasureLog, const BOTH: bool> Widget for MeasureProbeWidget<V, T, BOTH> {
    type V = ProbeParent<V, T, BOTH>;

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
        if BOTH {
            self.observed.lock().expect("probe lock").record(out);
        }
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

impl<V: View, T: MeasureLog, const BOTH: bool> WidgetInput for MeasureProbeWidget<V, T, BOTH> {}

impl<V: View, T: MeasureLog, const BOTH: bool> WidgetRender for MeasureProbeWidget<V, T, BOTH> {}

// A fixed leaf leaves invalidation to its parent. The resizable leaf also
// invalidates layout when its own reported size changes.
pub(crate) type FixedLeaf = ProbeLeaf<false>;
pub(crate) type ResizableLeaf = ProbeLeaf<true>;

#[derive(Clone)]
pub(crate) struct ProbeLeaf<const RELAYOUT: bool> {
    pub reported: Measured,
    pub state: Arc<Mutex<ProbeState>>,
}

impl<const RELAYOUT: bool> View for ProbeLeaf<RELAYOUT> {
    type W = Self;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        if let Some(mut widget) = widget {
            let dirty = if RELAYOUT && widget.reported != self.reported {
                Dirty::LAYOUT
            } else {
                Dirty::empty()
            };
            *widget = self.clone();
            (widget, dirty)
        } else {
            (Box::new(self.clone()), Dirty::empty())
        }
    }
}

impl<const RELAYOUT: bool> Widget for ProbeLeaf<RELAYOUT> {
    type V = Self;

    fn measure(
        &self,
        constraints: Constraints,
        _: MeasureChildren<'_, ()>,
        _: &mut Context<'_>,
    ) -> Measured {
        self.state
            .lock()
            .expect("probe lock")
            .measured_constraints
            .push(constraints);
        self.reported
    }

    fn layout(&mut self, bounds: Bounds, _: Children<'_, ()>, _: &mut Context<'_>) -> LayoutEffect {
        self.state
            .lock()
            .expect("probe lock")
            .layout_bounds
            .push(bounds);
        LayoutEffect::Unchanged
    }
}

impl<const RELAYOUT: bool> WidgetInput for ProbeLeaf<RELAYOUT> {}

impl<const RELAYOUT: bool> WidgetRender for ProbeLeaf<RELAYOUT> {
    fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
        super::probe_draw(1)
    }
}
