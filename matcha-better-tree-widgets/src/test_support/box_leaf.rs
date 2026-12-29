//! Keyed leaves for layout tests. The texture tag identifies each leaf after rendering.
use std::sync::{Arc, Mutex};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, Dirty, Draw, LayoutEffect, MeasureChildren, TreeContext, View, Widget, WidgetInput,
    WidgetRender,
};

use super::probe_draw;

#[derive(Default)]
pub(crate) struct BoxLog {
    pub measures: Vec<Constraints>,
    pub layouts: Vec<Bounds>,
}

#[derive(Clone, Copy, PartialEq)]
enum Size {
    LayoutOnly(Bounds),
    Range(Measured),
    Flexible(Bounds),
    Wrapping {
        natural_width: f32,
        expand_max: bool,
    },
}

#[derive(Clone)]
pub(crate) struct BoxLeaf {
    key: u64,
    size: Size,
    log: Arc<Mutex<BoxLog>>,
}

impl BoxLeaf {
    fn new(key: u64, size: Size) -> (Self, Arc<Mutex<BoxLog>>) {
        let leaf = Self {
            key,
            size,
            log: Arc::default(),
        };
        let log = Arc::clone(&leaf.log);
        (leaf, log)
    }

    /// A layout-only probe with a constant size.
    pub fn layout_only(key: u64, w: f32, h: f32) -> (Self, Arc<Mutex<BoxLog>>) {
        Self::new(key, Size::LayoutOnly(Bounds::xy(w, h)))
    }

    pub fn fixed(key: u64, w: f32, h: f32) -> (Self, Arc<Mutex<BoxLog>>) {
        Self::new(key, Size::Range(Measured::exact(Bounds::xy(w, h))))
    }

    pub fn ranged(
        key: u64,
        min: Bounds,
        preferred: Bounds,
        max: Bounds,
    ) -> (Self, Arc<Mutex<BoxLog>>) {
        Self::new(
            key,
            Size::Range(Measured {
                min,
                preferred,
                max,
            }),
        )
    }

    pub fn flexible(key: u64, w: f32, h: f32) -> (Self, Arc<Mutex<BoxLog>>) {
        Self::new(key, Size::Flexible(Bounds::xy(w, h)))
    }

    pub fn wrapping(key: u64, natural_width: f32) -> (Self, Arc<Mutex<BoxLog>>) {
        Self::new(
            key,
            Size::Wrapping {
                natural_width,
                expand_max: false,
            },
        )
    }

    pub fn wrapping_with_expanding_max(key: u64, natural_width: f32) -> (Self, Arc<Mutex<BoxLog>>) {
        Self::new(
            key,
            Size::Wrapping {
                natural_width,
                expand_max: true,
            },
        )
    }
}

impl View for BoxLeaf {
    type W = Self;
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn apply(&self, widget: Option<Box<Self>>, _: TreeContext<'_>) -> (Box<Self>, Dirty) {
        let Some(mut widget) = widget else {
            return (Box::new(self.clone()), Dirty::empty());
        };
        let dirty = if widget.size != self.size {
            Dirty::LAYOUT | Dirty::RENDER
        } else {
            Dirty::empty()
        };
        *widget = self.clone();
        (widget, dirty)
    }
}

impl Widget for BoxLeaf {
    type V = Self;

    fn measure(&self, c: Constraints, _: MeasureChildren<'_>, _: &mut Context<'_>) -> Measured {
        if !matches!(self.size, Size::LayoutOnly(_)) {
            self.log.lock().expect("lock").measures.push(c);
        }
        match self.size {
            Size::LayoutOnly(size) => Measured::exact(size),
            Size::Range(m) => Measured::new(m.min, m.preferred, m.max),
            Size::Flexible(preferred) => {
                let preferred = c.clamp(preferred);
                Measured::new(
                    c.clamp(Bounds::default()),
                    preferred,
                    Bounds::new(Constraints::UNBOUNDED, Constraints::UNBOUNDED, preferred.z),
                )
            }
            Size::Wrapping {
                natural_width,
                expand_max,
            } => {
                let width = if c.x[1].is_finite() {
                    c.x[1].max(20.0)
                } else {
                    natural_width
                };
                let height = (natural_width * 20.0 / width).ceil();
                let max = natural_width * 2.0;
                let max = if expand_max { width.max(max) } else { max };
                Measured::new(
                    Bounds::xy(20.0, height),
                    Bounds::xy(width, height),
                    Bounds::xy(max, height),
                )
            }
        }
    }

    fn layout(&mut self, bounds: Bounds, _: Children<'_>, _: &mut Context<'_>) -> LayoutEffect {
        self.log.lock().expect("lock").layouts.push(bounds);
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for BoxLeaf {}

impl WidgetRender for BoxLeaf {
    fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
        probe_draw(self.key)
    }
}
