//! Convenient re-exports for building and running Matcha applications.

pub use crate::adapter::Adapter;
pub use crate::app::App;
pub use crate::component::{Component, ComponentView, EventSender};
pub use crate::context::Context;
pub use crate::widget::View;
pub use crate::window::Window;
pub use crate::window::config::{Apply, WindowConfig};

#[cfg(not(feature = "widgets"))]
pub use crate::layer::{Background, Layer, Overlay};
#[cfg(not(feature = "widgets"))]
pub use crate::provide::Provide;
#[cfg(not(feature = "widgets"))]
pub use crate::widget::{FocusHandle, FocusScope, UiId};

#[cfg(feature = "widgets")]
pub use crate::widgets::prelude::*;
