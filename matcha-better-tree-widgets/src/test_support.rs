use std::sync::Mutex;

use matcha_better_tree::StandaloneUi;
use matcha_better_tree::context::Context;
use matcha_better_tree::env::FrameEnv;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View, Widget,
};

pub(crate) fn run_with_context(f: impl FnOnce(&mut Context<'_>) + utils::MaybeSendSync + 'static) {
    with_tree_context(&mut StandaloneUi::new(), move |mut ctx| {
        f(&mut ctx.context())
    });
}

pub(crate) fn with_tree_context(
    ui: &mut StandaloneUi,
    f: impl FnOnce(TreeContext<'_>) + utils::MaybeSendSync + 'static,
) {
    let probe = Probe(Mutex::new(Some(f)));
    ui.update(&probe, FrameEnv::default());
    assert!(
        probe.0.into_inner().expect("probe lock").is_none(),
        "probe must run"
    );
}

struct Probe<F>(Mutex<Option<F>>);

impl<F: FnOnce(TreeContext<'_>) + utils::MaybeSendSync + 'static> View for Probe<F> {
    type W = Self;
    type ChildData = ();

    fn apply(&self, _: Option<Box<Self>>, ctx: TreeContext<'_>) -> (Box<Self>, Dirty) {
        let callback = self
            .0
            .lock()
            .expect("probe lock")
            .take()
            .expect("run probe once");
        callback(ctx);
        (Box::new(Probe(Mutex::new(None))), Dirty::empty())
    }
}

impl<F: FnOnce(TreeContext<'_>) + utils::MaybeSendSync + 'static> Widget for Probe<F> {
    type V = Self;

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&mut self, _: Bounds, _: Children<'_>, _: &mut Context) -> LayoutEffect {
        LayoutEffect::Unchanged
    }
}
