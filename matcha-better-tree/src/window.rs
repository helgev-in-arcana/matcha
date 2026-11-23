//! Declarative native windows hosted in the application's UI tree.

use std::marker::PhantomData;
use std::sync::Arc;

use matcha_window::event::device_event::DeviceEvent;

use crate::context::Context;
use crate::metrics::{Bounds, Constraints, Measured, Point};
use crate::tree::reconcile::DeclContext;
use crate::widget::{Children, Draw, InputResult, UpdateResult, View, Widget};

pub mod config;
use config::{CloseHandler, WindowConfig, WindowSpec};

/// Declares an independent native window, with content in the same UI tree.
pub struct Window<V: View> {
    label: Option<String>,
    key: Option<u64>,
    config: WindowConfig,
    on_close_requested: Option<Arc<CloseHandler>>,
    view: V,
}

impl<V: View> Window<V> {
    pub fn new(view: V) -> Self {
        Self {
            label: None,
            key: None,
            config: WindowConfig::default(),
            on_close_requested: None,
            view,
        }
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    pub fn with_config(mut self, config: WindowConfig) -> Self {
        self.config = config;
        self
    }

    /// Notify the model when the user asks to close this window. The native
    /// window stays open until the model omits its declaration.
    pub fn on_close_requested(
        mut self,
        callback: impl Fn() + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_close_requested = Some(Arc::new(callback));
        self
    }
}

impl<V: View> View for Window<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
        ctx.declare_window(
            WindowSpec {
                config: &self.config,
                on_close_requested: &self.on_close_requested,
            },
            &self.view,
        );
        WindowWidget::<V>(PhantomData)
    }
}

struct WindowWidget<V: View>(PhantomData<fn() -> V>);

impl<V: View> Widget for WindowWidget<V> {
    type V = Window<V>;

    fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
        ctx.declare_window(
            WindowSpec {
                config: &view.config,
                on_close_requested: &view.on_close_requested,
            },
            &view.view,
        );
        UpdateResult::empty()
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }

    fn is_inside(&self, _: Bounds, _: Point, _: &mut Context) -> bool {
        false
    }

    fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&self, _: Bounds, _: Children<'_>, _: &mut Context) {
        // Window content is laid out independently of this zero-size declaration.
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}
