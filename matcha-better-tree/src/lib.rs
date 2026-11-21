//! Retained UI tree with reconciliation, layout, input, and renderer-independent scenes.
//! [`App`] drives the root model and its windows through the matcha-window event loop.
pub mod app;
mod arena;
pub mod component;
pub mod metrics;
mod services;
pub mod ui_tree;
pub mod window;

pub use app::{App, Model, ModelContext, ViewUpdateHandle};
pub use render_interface;
pub use ui_tree::UiTree;
