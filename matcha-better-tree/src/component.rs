//! Components are ordinary mounted widgets. A declaration can be reused at
//! multiple positions. Each mount owns its state and message queue.

use std::num::NonZeroUsize;

use async_channel::{Receiver, Sender};

use crate::app::RedrawHandle;
use crate::context::Context;
use crate::metrics::{Bounds, Constraints, Measured, Position};
use crate::widget::{
    AppLifecycle, Children, Dirty, Draw, LayoutEffect, MeasureChildren, PollEffect, TreeContext,
    View, Widget, WidgetPhase,
};

pub use async_channel::TrySendError as TryEmitError;

/// A stateful part of the UI, evaluated on demand during its own poll.
pub trait Component: utils::MaybeSendSync + 'static {
    type Props: utils::MaybeSendSync + 'static;
    type Message: utils::MaybeSend + 'static;

    /// Construct component state when first mounted from the declared props.
    fn new(props: &Self::Props) -> Self;

    /// Receive updated props on a retained mount. Return `true` to re-evaluate
    /// [`Self::view`] on the next poll.
    fn update_props(&mut self, _props: &Self::Props) -> bool {
        false
    }

    /// Called once on initial mount, before any `lifecycle`, `update`, or `view`.
    /// Use [`Context::spawn`] and a clone of `events` to deliver a task's result
    /// to this component.
    ///
    /// ```
    /// # use matcha_better_tree::context::Context;
    /// # use matcha_better_tree::component::EventSender;
    /// # async fn load_title() -> String { String::from("Matcha") }
    /// # fn init(ctx: &mut Context<'_>, events: &EventSender<String>) {
    /// let events = events.clone();
    /// ctx.spawn(async move {
    ///     let title = load_title().await;
    ///     let _ = events.emit_async(title).await;
    /// });
    /// # }
    /// ```
    fn init(&mut self, _ctx: &mut Context, _events: &EventSender<Self::Message>) {}

    /// Receive application lifecycle transitions (`Resumed`, `Suspended`, `Exiting`).
    fn lifecycle(
        &mut self,
        _event: AppLifecycle,
        _ctx: &mut Context,
        _events: &EventSender<Self::Message>,
    ) {
    }

    /// Apply one queued message before building the view. Messages emitted to
    /// this component from this method are processed on its next evaluation.
    fn update(
        &mut self,
        message: Self::Message,
        ctx: &mut Context,
        events: &EventSender<Self::Message>,
    );

    /// Build the child view and move `events` into widget callbacks.
    fn view(&mut self, ctx: &mut Context, events: EventSender<Self::Message>) -> impl View;
}

/// The component was dropped before it could accept an asynchronous send.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum EmitError<M> {
    #[error("the component's message channel is closed")]
    Closed(M),
}

/// Sends messages to one component instance from widget callbacks or tasks.
pub struct EventSender<M> {
    sender: Sender<M>,
    redraw: RedrawHandle,
}

impl<M> Clone for EventSender<M> {
    fn clone(&self) -> Self {
        Self {
            sender: self.sender.clone(),
            redraw: self.redraw.clone(),
        }
    }
}

impl<M> EventSender<M> {
    /// Send from a widget callback without waiting. A full queue or a dropped
    /// component returns the original message to the caller.
    pub fn try_emit(&self, message: M) -> Result<(), TryEmitError<M>> {
        self.sender.try_send(message)?;
        self.redraw.request();
        Ok(())
    }

    /// Wait for room in the queue without blocking the calling thread. A full
    /// queue can stay full until the enclosing window redraws.
    /// Dropping the component wakes waiting senders and returns their messages.
    pub async fn emit_async(&self, message: M) -> Result<(), EmitError<M>> {
        self.sender
            .send(message)
            .await
            .map_err(|error| EmitError::Closed(error.0))?;
        self.redraw.request();
        Ok(())
    }
}

/// Declarative mount for a stateful [`Component`], holding its [`Component::Props`] by value.
pub struct ComponentView<C: Component> {
    props: C::Props,
    capacity: NonZeroUsize,
    key: Option<u64>,
    label: Option<String>,
}

impl<C: Component> Clone for ComponentView<C>
where
    C::Props: Clone,
{
    fn clone(&self) -> Self {
        Self {
            props: self.props.clone(),
            capacity: self.capacity,
            key: self.key,
            label: self.label.clone(),
        }
    }
}

impl<C: Component> Default for ComponentView<C>
where
    C::Props: Default,
{
    fn default() -> Self {
        Self::new(C::Props::default())
    }
}

impl<C: Component> ComponentView<C> {
    pub fn new(props: C::Props) -> Self {
        Self {
            props,
            capacity: NonZeroUsize::new(16).expect("16 is nonzero"),
            key: None,
            label: None,
        }
    }

    pub fn with_capacity(mut self, capacity: NonZeroUsize) -> Self {
        self.capacity = capacity;
        self
    }

    pub fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

pub struct ComponentWidget<C: Component> {
    component: C,
    events: EventSender<C::Message>,
    receiver: Receiver<C::Message>,
    needs_view: bool,
}

impl<C: Component> View for ComponentView<C> {
    type W = ComponentWidget<C>;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        mut ctx: TreeContext<'_>,
    ) -> (Box<Self::W>, Dirty) {
        let widget = if let Some(mut w) = widget {
            if w.component.update_props(&self.props) {
                w.needs_view = true;
            }
            w
        } else {
            let (sender, receiver) = async_channel::bounded(self.capacity.get());
            let mut context = ctx.context();
            let events = EventSender {
                sender,
                redraw: context.redraw_handle(),
            };
            let mut component = C::new(&self.props);
            component.init(&mut context, &events);
            Box::new(ComponentWidget {
                component,
                events,
                receiver,
                needs_view: true,
            })
        };
        (widget, Dirty::empty())
    }
}

impl<C: Component> Widget for ComponentWidget<C> {
    type V = ComponentView<C>;

    fn lifecycle(&mut self, event: AppLifecycle, ctx: &mut Context) {
        self.component.lifecycle(event, ctx, &self.events);
    }

    fn poll(&mut self, phase: WidgetPhase, mut pass: TreeContext<'_>) -> PollEffect {
        let effect = phase.default_effect();
        if effect == PollEffect::FinishExit {
            return effect;
        }
        let requested = std::mem::take(&mut self.needs_view);
        // Freeze the batch before callbacks. Self-sends belong to the next pass.
        let count = self.receiver.len();
        if !requested && count == 0 {
            return effect;
        }
        let view = {
            let mut ctx = pass.context();
            for _ in 0..count {
                let Ok(message) = self.receiver.try_recv() else {
                    break;
                };
                self.component.update(message, &mut ctx, &self.events);
            }
            self.component.view(&mut ctx, self.events.clone())
        };
        pass.children(|children| children.child(&view));
        effect
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        let mut result = Measured::default();
        children.for_each(|_, mut child| result = child.measure(constraints, ctx));
        result
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds,
                    ..Position::default()
                },
                ctx,
            )
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}

impl<C: Component> Drop for ComponentWidget<C> {
    fn drop(&mut self) {
        self.receiver.close();
        while self.receiver.try_recv().is_ok() {}
    }
}

#[cfg(test)]
mod tests;
