//! Matcha GUI framework facade.
//!
//! Re-exports the `matcha-better-tree` core at the crate root, the standard
//! widget set under [`widgets`] (enabled by the default `widgets` feature),
//! and the runtime/rendering entry points needed to build and run an
//! application ([`adapter`], [`event`], [`gpu`], [`render`]).

pub use matcha_better_tree::{
    StandaloneUi, app, component, context, env, layer, metrics, pass, provide, services, tree,
    widget, window,
};

#[cfg(feature = "widgets")]
pub use matcha_better_tree_widgets as widgets;

pub use gpu_utils::gpu;
pub use matcha_window::{adapter, event};
pub use render_interface as render;

#[cfg(feature = "headless")]
pub use matcha_window::headless_interface as headless;

pub mod prelude;
