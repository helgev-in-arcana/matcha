//! Convenient re-exports of commonly used layout, visual, metrics, interaction, and control types.
//!
//! Importing `matcha_better_tree_widgets::prelude::*` brings all core views, descriptors,
//! standard controls, and postfix extension traits ([`LayoutExt`], [`ModelExt`],
//! [`FunctionExt`], and [`EventSenderExt`]) into scope without ambiguous names.

pub use matcha_better_tree::layer::{Background, Layer, Overlay};
pub use matcha_better_tree::provide::Provide;
pub use matcha_better_tree::widget::{FocusHandle, FocusScope, UiId};

pub use crate::control::{
    Accordion, AccordionItem, AccordionStyle, Alert, AlertStyle, AlertVariant, Badge, BadgeStyle,
    BadgeVariant, Button, ButtonStyle, ButtonVariant, Card, CardStyle, CheckState, Checkbox,
    CheckboxStyle, ChoiceOption, Collapsible, CollapsibleStyle, ControlPalette, Dialog,
    DialogStyle, Field, FieldStyle, ListBox, ListBoxItem, ListBoxStyle, Meter, MeterStyle,
    MeterVariant, NumberInput, NumberInputStyle, Popover, PopoverStyle, RadioGroup,
    RadioGroupStyle, RangeSlider, ScrollArea, Scrollbar, ScrollbarStyle, SegmentedControl,
    SegmentedControlStyle, Select, SelectStyle, Separator, SeparatorStyle, Slider, SliderStyle,
    SortDirection, Spinner, SpinnerStyle, SplitPane, SplitPaneStyle, Switch, SwitchStyle, TabItem,
    Table, TableColumn, TableRow, TableStyle, Tabs, TabsStyle, TextField, TextFieldStyle,
    ToggleButton, ToggleButtonStyle, Tooltip, TooltipStyle, TreeNode, TreeView, TreeViewStyle,
};
pub use crate::function::{
    ClickArea, ClickEvent, ClickState, DragArea, DragEvent, DragState, EventSenderExt,
    FocusChange, FocusRegion, FocusTarget, FunctionExt, HoverArea, HoverEvent, HoverState, KeyArea,
    KeyState, ScrollAxis, ScrollMetrics, ScrollOffset, ScrollState, ScrollView, SmoothScroll,
    SmoothScroller, TextInput, TextSelection, TextState, WheelOutcome,
};
pub use crate::layout::{
    Align, AnchorPlacement, Anchored, AspectRatio, Empty, Flex, FlexItem, FlexSizing, Grid,
    GridItem, LayoutExt, Padding, SizedBox, Stack, StackItem, StackPlacement, TrackSize, Transform,
    Wrap, column, row,
};
pub use crate::metrics::{
    Alignment, Axis, Axis3, AxisAlign, CrossAlign, Distribution, EdgeInsets, ItemAlign, Length,
    MainAlign,
};
pub use crate::model::{
    Border, Brush, Canvas, CanvasVisual, Clip, Color, ColorStop, ContentFit, CornerRadius,
    EmptyVisual, FontFamily, FontStyle, FontWeight, GenericFamily, Graphic, Image, ImageData,
    ImageVisual, LineHeight, LinearGradient, ModelExt, Shape2D, ShapeStyle, Surface, Text,
    TextAlign, TextSpan, TextStyle, TextVisual, TextWrap, Visual,
};
