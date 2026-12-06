//! Convenient re-exports of commonly used layout, visual, metrics, and interaction types.
//!
//! Importing `matcha_better_tree_widgets::prelude::*` brings all core views, descriptors,
//! and postfix extension traits ([`LayoutExt`], [`ModelExt`], [`FunctionExt`], and
//! [`EventSenderExt`]) into scope without ambiguous names.

pub use crate::function::{
    ClickArea, ClickEvent, ClickState, DragArea, DragEvent, DragState, EventSenderExt,
    FocusChange, FunctionExt, HoverArea, HoverState, KeyArea, KeyState, ScrollAxis,
    ScrollMetrics, ScrollOffset, ScrollState, ScrollView, TextInput, TextSelection, TextState,
};
pub use crate::layout::{
    Align, Empty, Flex, FlexItem, FlexSizing, LayoutExt, Padding, SizedBox, Stack, StackItem,
    StackPlacement, Transform, column, row,
};
pub use crate::metrics::{
    Alignment, Axis, AxisAlign, CrossAlign, EdgeInsets, Length, MainAlign,
};
pub use crate::model::{
    Border, Brush, Canvas, CanvasVisual, Clip, Color, ColorStop, ContentFit, CornerRadius,
    EmptyVisual, FontFamily, FontStyle, FontWeight, GenericFamily, Graphic, Image, ImageData,
    ImageVisual, LineHeight, LinearGradient, ModelExt, Shape2D, ShapeStyle, Surface, Text,
    TextAlign, TextSpan, TextStyle, TextVisual, TextWrap, Visual,
};
