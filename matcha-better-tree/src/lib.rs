//! Retained UI tree, independent UI passes, and matcha-window application host.
//!
//! [`View::apply`](widget::View::apply) constructs or updates a widget and declares or keeps its children.
//! The tree retains widget state across declarations by explicit sibling key
//! or, for unkeyed siblings, by occurrence within the same view type. A change of view
//! type replaces the widget; its children can still match the new declarations.
//!
//! [Polling](StandaloneUi::poll) visits parents before their updated children and drives entry, exit, and the
//! next wake time. Inactive subtrees still poll and can wake the host.
//! Exiting children still participate in layout and drawing and are excluded from hit testing.
//!
//! Parents [measure and place](StandaloneUi::layout) their children in logical pixels.
//! During measurement, [`MeasureChildren`](widget::MeasureChildren) lets a widget
//! query child geometry. During layout, [`Children`](widget::Children) also lets it
//! place children after measuring them under as many constraints as needed.
//! Geometry depends on the constraints or bounds and the environment read by the
//! callback, including child results it used. Changing only the placement transform
//! preserves local layout and drawing. [Rendering](StandaloneUi::render) requires current
//! layout, caches successfully prepared draws, and emits siblings in stable z-order.
//! Returned scenes retain their resources after the tree clears its caches.
//!
//! [Paint bounds](widget::WidgetRender::paint_bounds) and [hit bounds](widget::WidgetInput::hit_bounds)
//! describe only the widget's own coverage. The tree combines child envelopes in parent
//! coordinates. Use [metrics::Extent::Unbounded] for unknown coverage. Report
//! [widget::Dirty::BOUNDS] for changes independent of layout, combined with
//! [widget::Dirty::RENDER] when the drawing definitions also change.
//!
//! To animate cached paints, set [widget::Draw::animated] to their range in the color
//! list. Existing Draw literals can use `..Draw::default()` for an empty range.
//! [widget::WidgetRender::animate] can change transforms and opacity for this frame.
//! Include the whole motion in the paint bounds. When a branch is culled it contributes
//! no animation deadline. Sample elapsed time on re-entry and keep lifecycle work in
//! [widget::Widget::poll]. [StandaloneUi::render_frame] returns the visible animation
//! deadline to merge with the poll result. [app::App] handles this automatically.
//!
//! [Pointer hit testing](StandaloneUi::input) maps a [mouse ray](widget::MouseRay) into each
//! widget's local coordinates and visits siblings in reverse paint order. Both depth
//! modes restrict targets to the configured input range. With depth testing enabled,
//! the nearest eligible hit wins within layers sharing depth. Ties use the original
//! widget order, independent of any renderer-side [sorting](widget::RenderMode).
//! The default
//! [hit test](widget::WidgetInput::hit_test) uses the intersection with the local XY plane.
//! Parents can query an individual child's shape through [`Child::hit_test`](widget::Child::hit_test)
//! with a ray in the parent's coordinates.
//! [Device events](widget::DeviceEvent) normally travel down the target path for
//! preview and back up for ordinary input until propagation stops. When a widget
//! receives both callbacks, its ordinary input response determines its capture request.
//! [Widget notifications](widget::WidgetEvent) report changes to hover, press,
//! focus and capture directly to the affected widgets. On a normal pointer press,
//! hover and press notifications precede preview. The last button release clears
//! the pressed path after input dispatch, even when released outside the target.
//!
//! [StandaloneUi] groups a tree with its resources and input state for a caller-driven host.
//! [`App`](app::App) drives a root view and its declared windows. Windows share
//! application resources and independently own their viewport, input state, and
//! poll requests. [Component views](component::ComponentView) process the messages
//! queued at the start of their own poll in FIFO order.

pub mod app;
mod arena;
pub mod component;
pub mod context;
mod dpi;
pub mod env;
pub mod layer;
pub mod metrics;
pub mod pass;
pub mod provide;
pub mod services;
mod shared;
mod spatial;
mod standalone;
pub mod tree;
pub mod widget;
pub mod window;

pub use standalone::StandaloneUi;

#[cfg(test)]
mod tests;
