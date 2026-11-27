//! Retained UI tree, independent UI passes, and matcha-window application host.
//!
//! A [`View`](widget::View) declares children on each build or update. The
//! [`Tree`](tree::Tree) retains widget state across declarations by explicit sibling key
//! or, for unkeyed siblings, by occurrence within the same view type. A change of view
//! type replaces the widget; its children can still match the new declarations.
//!
//! [Polling](pass::poll) visits children before parents and drives entry, exit, and the
//! next wake time. Pending children can wake the host before they participate in layout.
//! Exiting children remain visible until they finish and no longer receive ordinary input.
//!
//! Parents [measure and place](pass::layout) their children in logical pixels.
//! Geometry depends on the constraints or bounds and the environment read by the
//! callback, including child results it used. Moving a widget preserves its local
//! geometry and drawing when its bounds stay the same. [Rendering](pass::render)
//! requires current layout and paints siblings in stable z-order. [Pointer hit
//! testing](pass::input) visits that order in reverse.
//!
//! A standalone tree uses caller-owned [`Services`](services::Services).
//! [`App`](app::App) also drives the model and its declared windows. Windows share
//! application resources and independently own their viewport, input state, and
//! poll requests. [Component pods](component::ComponentPod) process the messages
//! queued at the start of each evaluation in FIFO order.

pub mod app;
mod arena;
mod cache;
pub mod component;
pub mod context;
mod dpi;
pub mod env;
pub mod metrics;
pub mod pass;
pub mod services;
pub mod sizing;
pub mod tree;
pub mod widget;
pub mod window;

#[cfg(test)]
mod tests;
