//! Section 1 of the widgets showcase: `metrics` and `layout` interactive demos.
//!
//! Covers `Flex` (`row`/`column`, `MainAlign`, `CrossAlign`, `gap`, `FlexItem::align`,
//! `FlexSizing` water-filling `Grow`/`Shrink`/`Expand`/`fixed`/`flexible`), `SizedBox`
//! (`Length::Px`/`Fit`/`Fraction`/`FULL`, `min_*`/`max_*`, `spacer`), `Padding`
//! (`EdgeInsets::all`/`symmetric`/`only`), `LayoutExt` postfix chaining, `Align`
//! (9-point anchor grid + custom `Alignment::new`), `Stack` (`Aligned`, `Positioned`,
//! live `z_index` swapping), `Transform` (`translate`/`rotate`/`scale`/`origin`), and `Empty`.

use matcha_better_tree::app::model::ModelContext;
use matcha_better_tree::component::{Component, EventSender};
use matcha_better_tree::widget::View;
use matcha_better_tree_widgets::prelude::*;

use crate::theme;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FlexAxisChoice {
    #[default]
    Row,
    Column,
}

impl FlexAxisChoice {
    const fn to_axis(self) -> Axis {
        match self {
            Self::Row => Axis::Horizontal,
            Self::Column => Axis::Vertical,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Row => "Row (Horizontal)",
            Self::Column => "Column (Vertical)",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GapPreset {
    Zero,
    #[default]
    Medium,
    Wide,
}

impl GapPreset {
    const fn px(self) -> f32 {
        match self {
            Self::Zero => 0.0,
            Self::Medium => 8.0,
            Self::Wide => 20.0,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Zero => "0px",
            Self::Medium => "8px",
            Self::Wide => "20px",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SelfAlignChoice {
    Start,
    Center,
    #[default]
    End,
    Stretch,
}

impl SelfAlignChoice {
    const fn to_cross(self) -> CrossAlign {
        match self {
            Self::Start => CrossAlign::Start,
            Self::Center => CrossAlign::Center,
            Self::End => CrossAlign::End,
            Self::Stretch => CrossAlign::Stretch,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WidthPreset {
    Narrow,
    #[default]
    Normal,
    Wide,
}

impl WidthPreset {
    const fn px(self) -> f32 {
        match self {
            Self::Narrow => 260.0,
            Self::Normal => 520.0,
            Self::Wide => 760.0,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Narrow => "Narrow (260px)",
            Self::Normal => "Normal (520px)",
            Self::Wide => "Wide (760px)",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AlignPreset {
    TopLeft,
    TopCenter,
    TopRight,
    CenterLeft,
    #[default]
    Center,
    CenterRight,
    BottomLeft,
    BottomCenter,
    BottomRight,
    CustomLow,
    CustomHigh,
}

impl AlignPreset {
    fn alignment(self) -> Alignment {
        match self {
            Self::TopLeft => Alignment::TOP_LEFT,
            Self::TopCenter => Alignment::TOP_CENTER,
            Self::TopRight => Alignment::TOP_RIGHT,
            Self::CenterLeft => Alignment::CENTER_LEFT,
            Self::Center => Alignment::CENTER,
            Self::CenterRight => Alignment::CENTER_RIGHT,
            Self::BottomLeft => Alignment::BOTTOM_LEFT,
            Self::BottomCenter => Alignment::BOTTOM_CENTER,
            Self::BottomRight => Alignment::BOTTOM_RIGHT,
            Self::CustomLow => Alignment::new(AxisAlign::fraction(0.25), AxisAlign::fraction(0.72)),
            Self::CustomHigh => {
                Alignment::new(AxisAlign::fraction(0.78), AxisAlign::fraction(0.22))
            }
        }
    }

    const fn short_label(self) -> &'static str {
        match self {
            Self::TopLeft => "TL",
            Self::TopCenter => "TC",
            Self::TopRight => "TR",
            Self::CenterLeft => "CL",
            Self::Center => "C",
            Self::CenterRight => "CR",
            Self::BottomLeft => "BL",
            Self::BottomCenter => "BC",
            Self::BottomRight => "BR",
            Self::CustomLow => "Custom (0.25, 0.72)",
            Self::CustomHigh => "Custom (0.78, 0.22)",
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::TopLeft => "TOP_LEFT",
            Self::TopCenter => "TOP_CENTER",
            Self::TopRight => "TOP_RIGHT",
            Self::CenterLeft => "CENTER_LEFT",
            Self::Center => "CENTER",
            Self::CenterRight => "CENTER_RIGHT",
            Self::BottomLeft => "BOTTOM_LEFT",
            Self::BottomCenter => "BOTTOM_CENTER",
            Self::BottomRight => "BOTTOM_RIGHT",
            Self::CustomLow => "Custom(0.25, 0.72)",
            Self::CustomHigh => "Custom(0.78, 0.22)",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StackLayer {
    #[default]
    CardA,
    CardB,
    CardC,
}

impl StackLayer {
    const fn z_order(self) -> (i32, i32, i32) {
        match self {
            Self::CardA => (30, 20, 10),
            Self::CardB => (10, 30, 20),
            Self::CardC => (20, 10, 30),
        }
    }

    const fn next(self) -> Self {
        match self {
            Self::CardA => Self::CardB,
            Self::CardB => Self::CardC,
            Self::CardC => Self::CardA,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RotPreset {
    Neg45,
    Neg15,
    Zero,
    #[default]
    Pos15,
    Pos45,
}

impl RotPreset {
    const fn degrees(self) -> f32 {
        match self {
            Self::Neg45 => -45.0,
            Self::Neg15 => -15.0,
            Self::Zero => 0.0,
            Self::Pos15 => 15.0,
            Self::Pos45 => 45.0,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Neg45 => "-45°",
            Self::Neg15 => "-15°",
            Self::Zero => "0°",
            Self::Pos15 => "+15°",
            Self::Pos45 => "+45°",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScalePreset {
    Small,
    #[default]
    Unit,
    Large,
    Stretch,
}

impl ScalePreset {
    const fn xy(self) -> (f32, f32) {
        match self {
            Self::Small => (0.72, 0.72),
            Self::Unit => (1.0, 1.0),
            Self::Large => (1.25, 1.25),
            Self::Stretch => (1.35, 0.75),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Small => "0.72x",
            Self::Unit => "1.0x",
            Self::Large => "1.25x",
            Self::Stretch => "1.35x, 0.75x",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OffsetPreset {
    Left,
    #[default]
    Zero,
    UpRight,
    DownRight,
}

impl OffsetPreset {
    const fn xy(self) -> (f32, f32) {
        match self {
            Self::Left => (-36.0, 0.0),
            Self::Zero => (0.0, 0.0),
            Self::UpRight => (28.0, -14.0),
            Self::DownRight => (44.0, 18.0),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Left => "(-36, 0)",
            Self::Zero => "(0, 0)",
            Self::UpRight => "(+28, -14)",
            Self::DownRight => "(+44, +18)",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PivotPreset {
    TopLeft,
    #[default]
    Center,
    BottomRight,
}

impl PivotPreset {
    const fn alignment(self) -> Alignment {
        match self {
            Self::TopLeft => Alignment::TOP_LEFT,
            Self::Center => Alignment::CENTER,
            Self::BottomRight => Alignment::BOTTOM_RIGHT,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::TopLeft => "TOP_LEFT",
            Self::Center => "CENTER",
            Self::BottomRight => "BOTTOM_RIGHT",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GridColsPreset {
    #[default]
    ThreeEqual,
    SidebarMain,
    AutoFlexAuto,
}

impl GridColsPreset {
    fn tracks(self) -> Vec<TrackSize> {
        match self {
            Self::ThreeEqual => vec![TrackSize::fr(1.0), TrackSize::fr(1.0), TrackSize::fr(1.0)],
            Self::SidebarMain => {
                vec![TrackSize::px(96.0), TrackSize::fr(1.0), TrackSize::fr(2.0)]
            }
            Self::AutoFlexAuto => vec![TrackSize::Auto, TrackSize::fr(1.0), TrackSize::Auto],
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::ThreeEqual => "3 × 1fr",
            Self::SidebarMain => "96px / 1fr / 2fr",
            Self::AutoFlexAuto => "Auto / 1fr / Auto",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WrapWidthPreset {
    Compact,
    #[default]
    Medium,
    Wide,
}

impl WrapWidthPreset {
    const fn px(self) -> f32 {
        match self {
            Self::Compact => 250.0,
            Self::Medium => 410.0,
            Self::Wide => 600.0,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Compact => "250px",
            Self::Medium => "410px",
            Self::Wide => "600px",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AspectPreset {
    #[default]
    Widescreen,
    Standard,
    Square,
    Ultrawide,
}

impl AspectPreset {
    const fn ratio(self) -> f32 {
        match self {
            Self::Widescreen => 16.0 / 9.0,
            Self::Standard => 4.0 / 3.0,
            Self::Square => 1.0,
            Self::Ultrawide => 21.0 / 9.0,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Widescreen => "16:9",
            Self::Standard => "4:3",
            Self::Square => "1:1",
            Self::Ultrawide => "21:9",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum LayoutMsg {
    SetAxis(FlexAxisChoice),
    SetMainAlign(MainAlign),
    SetCrossAlign(CrossAlign),
    SetGap(GapPreset),
    SetAlignSelf(SelfAlignChoice),
    SetWidthPreset(WidthPreset),
    SetAlignPreset(AlignPreset),
    SetStackFront(StackLayer),
    CycleStackFront,
    SetRot(RotPreset),
    SetScale(ScalePreset),
    SetOffset(OffsetPreset),
    SetPivot(PivotPreset),
    ResetTransform,
    SetGridCols(GridColsPreset),
    SetGridGap(GapPreset),
    SetWrapWidth(WrapWidthPreset),
    SetWrapAlign(MainAlign),
    SetAspect(AspectPreset),
}

/// Interactive showcase section for `matcha_better_tree_widgets::metrics` and `layout`.
#[derive(Default)]
pub struct LayoutSection {
    flex_axis: FlexAxisChoice,
    flex_main: MainAlign,
    flex_cross: CrossAlign,
    flex_gap: GapPreset,
    flex_align_self: SelfAlignChoice,
    sizing_width: WidthPreset,
    align_preset: AlignPreset,
    stack_front: StackLayer,
    transform_rot: RotPreset,
    transform_scale: ScalePreset,
    transform_offset: OffsetPreset,
    transform_pivot: PivotPreset,
    grid_cols: GridColsPreset,
    grid_gap: GapPreset,
    wrap_width: WrapWidthPreset,
    wrap_align: MainAlign,
    aspect_preset: AspectPreset,
}

impl Component for LayoutSection {
    type Message = LayoutMsg;

    fn update(
        &mut self,
        message: Self::Message,
        _ctx: &ModelContext<'_>,
        _events: &EventSender<Self::Message>,
    ) {
        match message {
            LayoutMsg::SetAxis(v) => self.flex_axis = v,
            LayoutMsg::SetMainAlign(v) => self.flex_main = v,
            LayoutMsg::SetCrossAlign(v) => self.flex_cross = v,
            LayoutMsg::SetGap(v) => self.flex_gap = v,
            LayoutMsg::SetAlignSelf(v) => self.flex_align_self = v,
            LayoutMsg::SetWidthPreset(v) => self.sizing_width = v,
            LayoutMsg::SetAlignPreset(v) => self.align_preset = v,
            LayoutMsg::SetStackFront(v) => self.stack_front = v,
            LayoutMsg::CycleStackFront => self.stack_front = self.stack_front.next(),
            LayoutMsg::SetRot(v) => self.transform_rot = v,
            LayoutMsg::SetScale(v) => self.transform_scale = v,
            LayoutMsg::SetOffset(v) => self.transform_offset = v,
            LayoutMsg::SetPivot(v) => self.transform_pivot = v,
            LayoutMsg::ResetTransform => {
                self.transform_rot = RotPreset::Zero;
                self.transform_scale = ScalePreset::Unit;
                self.transform_offset = OffsetPreset::Zero;
                self.transform_pivot = PivotPreset::Center;
            }
            LayoutMsg::SetGridCols(v) => self.grid_cols = v,
            LayoutMsg::SetGridGap(v) => self.grid_gap = v,
            LayoutMsg::SetWrapWidth(v) => self.wrap_width = v,
            LayoutMsg::SetWrapAlign(v) => self.wrap_align = v,
            LayoutMsg::SetAspect(v) => self.aspect_preset = v,
        }
    }

    fn view(&mut self, _ctx: &ModelContext<'_>, events: EventSender<Self::Message>) -> impl View {
        let body = column()
            .gap(16.0)
            .cross_align(CrossAlign::Stretch)
            .child(self.view_flex_playground(&events))
            .child(self.view_flex_sizing(&events))
            .child(self.view_grid_wrap_aspect(&events))
            .child(self.view_sized_and_padding())
            .child(self.view_align_grid(&events))
            .child(self.view_stack_layering(&events))
            .child(self.view_transform_playground(&events));

        theme::section_card(
            "1. Layout & Metrics",
            "Proposal-based sizing, Flex water-filling, Grid, Wrap, AspectRatio, SizedBox/Length/Padding, Align, Stack z_index, and Transform.",
            body,
        )
    }
}

impl LayoutSection {
    fn view_flex_playground(&self, events: &EventSender<LayoutMsg>) -> impl View {
        let axis_row = control_row(
            "Axis",
            row()
                .gap(6.0)
                .child(theme::pill_button(
                    "Row",
                    self.flex_axis == FlexAxisChoice::Row,
                    events.emit_any(LayoutMsg::SetAxis(FlexAxisChoice::Row)),
                ))
                .child(theme::pill_button(
                    "Column",
                    self.flex_axis == FlexAxisChoice::Column,
                    events.emit_any(LayoutMsg::SetAxis(FlexAxisChoice::Column)),
                )),
        );

        let main_buttons = [
            ("Start", MainAlign::Start),
            ("Center", MainAlign::Center),
            ("End", MainAlign::End),
            ("SpaceBetween", MainAlign::SpaceBetween),
            ("SpaceAround", MainAlign::SpaceAround),
            ("SpaceEvenly", MainAlign::SpaceEvenly),
        ];
        let mut main_bar = row().gap(6.0);
        for (label, variant) in main_buttons {
            main_bar = main_bar.child(theme::pill_button(
                label,
                self.flex_main == variant,
                events.emit_any(LayoutMsg::SetMainAlign(variant)),
            ));
        }
        let main_row = control_row("MainAlign", main_bar);

        let cross_buttons = [
            ("Start", CrossAlign::Start),
            ("Center", CrossAlign::Center),
            ("End", CrossAlign::End),
            ("Stretch", CrossAlign::Stretch),
        ];
        let mut cross_bar = row().gap(6.0);
        for (label, variant) in cross_buttons {
            cross_bar = cross_bar.child(theme::pill_button(
                label,
                self.flex_cross == variant,
                events.emit_any(LayoutMsg::SetCrossAlign(variant)),
            ));
        }
        let cross_row = control_row("CrossAlign", cross_bar);

        let gap_bar = row()
            .gap(6.0)
            .child(theme::pill_button(
                GapPreset::Zero.label(),
                self.flex_gap == GapPreset::Zero,
                events.emit_any(LayoutMsg::SetGap(GapPreset::Zero)),
            ))
            .child(theme::pill_button(
                GapPreset::Medium.label(),
                self.flex_gap == GapPreset::Medium,
                events.emit_any(LayoutMsg::SetGap(GapPreset::Medium)),
            ))
            .child(theme::pill_button(
                GapPreset::Wide.label(),
                self.flex_gap == GapPreset::Wide,
                events.emit_any(LayoutMsg::SetGap(GapPreset::Wide)),
            ));

        let self_buttons = [
            ("Start", SelfAlignChoice::Start),
            ("Center", SelfAlignChoice::Center),
            ("End", SelfAlignChoice::End),
            ("Stretch", SelfAlignChoice::Stretch),
        ];
        let mut self_bar = row().gap(6.0);
        for (label, choice) in self_buttons {
            self_bar = self_bar.child(theme::pill_button(
                label,
                self.flex_align_self == choice,
                events.emit_any(LayoutMsg::SetAlignSelf(choice)),
            ));
        }

        let gap_and_self_row = row()
            .gap(20.0)
            .cross_align(CrossAlign::Center)
            .child(control_row("Gap", gap_bar))
            .child(control_row("Tile 5 align_self", self_bar));

        let axis = self.flex_axis.to_axis();
        let gap = self.flex_gap.px();
        let stage_height = match self.flex_axis {
            FlexAxisChoice::Row => 152.0,
            FlexAxisChoice::Column => 340.0,
        };

        let sample_dist = self.flex_main.distribute(520.0, 396.0, 5, gap);
        let readout = Text::new(format!(
            "axis={} | cross_axis={:?} | main={:?} | cross={:?} | gap={gap:.0}px | sample distribute(520,396,5) -> start={:.1}, gap={:.1}",
            self.flex_axis.label(),
            axis.cross(),
            self.flex_main,
            self.flex_cross,
            sample_dist.start_offset,
            sample_dist.gap,
        ))
        .style(theme::mono_style().color(theme::TEXT_MUTED));

        let stage = Flex::new(axis)
            .gap(gap)
            .main_align(self.flex_main)
            .cross_align(self.flex_cross)
            .label("flex-playground")
            .child(fixed_tile("A", "68×32", theme::ACCENT, 68.0, 32.0))
            .child(fixed_tile("B", "92×54", theme::INFO, 92.0, 54.0))
            .child(fixed_tile("C", "72×38", theme::SUCCESS, 72.0, 38.0))
            .child(fixed_tile("D", "84×46", theme::PURPLE, 84.0, 46.0))
            .child_with(
                fixed_tile("Self", "override", theme::WARNING, 80.0, 30.0),
                FlexItem::default().align(self.flex_align_self.to_cross()),
            )
            .padding_all(12.0)
            .sized(Length::FULL, Length::px(stage_height))
            .surface(well_style())
            .clip(true);

        theme::sub_card(
            "Flex MainAlign & CrossAlign Playground",
            column()
                .gap(10.0)
                .cross_align(CrossAlign::Stretch)
                .child(axis_row)
                .child(main_row)
                .child(cross_row)
                .child(gap_and_self_row)
                .child(stage)
                .child(readout),
        )
    }

    fn view_flex_sizing(&self, events: &EventSender<LayoutMsg>) -> impl View {
        let width_px = self.sizing_width.px();

        let width_bar = control_row(
            "Container Width",
            row()
                .gap(6.0)
                .child(theme::pill_button(
                    WidthPreset::Narrow.label(),
                    self.sizing_width == WidthPreset::Narrow,
                    events.emit_any(LayoutMsg::SetWidthPreset(WidthPreset::Narrow)),
                ))
                .child(theme::pill_button(
                    WidthPreset::Normal.label(),
                    self.sizing_width == WidthPreset::Normal,
                    events.emit_any(LayoutMsg::SetWidthPreset(WidthPreset::Normal)),
                ))
                .child(theme::pill_button(
                    WidthPreset::Wide.label(),
                    self.sizing_width == WidthPreset::Wide,
                    events.emit_any(LayoutMsg::SetWidthPreset(WidthPreset::Wide)),
                )),
        );

        // Track A: Surplus water-filling (Fixed/Intrinsic, Grow(1) capped at 130px, Grow(2), Expand(1), Empty spacer).
        let grow_capped = SizedBox::new(growable_tile(
            "Grow(1)",
            "cap 130px",
            theme::INFO,
        ))
        .min_width(60.0)
        .max_width(130.0)
        .height(Length::px(46.0));

        let grow_uncapped = SizedBox::new(growable_tile(
            "Grow(2)",
            "uncapped",
            theme::ACCENT,
        ))
        .min_width(60.0)
        .height(Length::px(46.0));

        let expand_tile = growable_tile("Expand(1)", "basis=0", theme::PURPLE)
            .height(Length::px(46.0));

        let spacer_visual = SizedBox::spacer(14.0, 46.0)
            .surface(
                ShapeStyle::rounded(4.0)
                    .fill(theme::BG_SURFACE_ALT)
                    .stroke(1.0, theme::BORDER_STRONG),
            );

        let track_a = row()
            .gap(6.0)
            .cross_align(CrossAlign::Center)
            .child_with(
                fixed_tile("Fixed", "60px", theme::TEXT_MUTED, 60.0, 46.0),
                FlexItem {
                    sizing: FlexSizing::fixed(),
                    align: None,
                },
            )
            .child_with(grow_capped, FlexItem::default().grow(1.0))
            .child_with(
                grow_uncapped,
                FlexItem {
                    sizing: FlexSizing::grow(2.0),
                    align: None,
                },
            )
            .child(spacer_visual)
            .expand(expand_tile, 1.0)
            .padding_all(8.0)
            .sized_px(width_px, 62.0)
            .surface(well_style())
            .clip(true);

        // Track B: Deficit negotiation (Shrink(0) unshrinkable vs Shrink(1) vs Shrink(2) + Flexible(1,1)).
        let unshrinkable = fixed_tile("NoShrink", "104px", theme::DANGER, 104.0, 46.0);

        let shrink_1 = SizedBox::new(
            SizedBox::new(growable_tile("Shrink(1)", "w=1", theme::SUCCESS)).min_width(38.0),
        )
        .width(Length::fraction(0.42))
        .height(Length::px(46.0));

        let shrink_2 = SizedBox::new(
            SizedBox::new(growable_tile("Shrink(2)", "w=2", theme::CYAN)).min_width(38.0),
        )
        .width(Length::fraction(0.42))
        .height(Length::px(46.0));

        let track_b = row()
            .gap(6.0)
            .cross_align(CrossAlign::Center)
            .child_with(
                unshrinkable,
                FlexItem {
                    sizing: FlexSizing::shrink(0.0),
                    align: None,
                },
            )
            .child_with(
                shrink_1,
                FlexItem {
                    sizing: FlexSizing::flexible(0.5, 1.0),
                    align: None,
                },
            )
            .child_with(shrink_2, FlexItem::default().shrink(2.0))
            .padding_all(8.0)
            .sized_px(width_px, 62.0)
            .surface(well_style())
            .clip(true);

        theme::sub_card(
            "FlexSizing Distribution (Water-Filling Grow / Shrink / Expand / Empty Spacer)",
            column()
                .gap(10.0)
                .cross_align(CrossAlign::Start)
                .child(width_bar)
                .child(
                    Text::new("Track A — Surplus water-filling: Grow(1) freezes at max_width=130px; Grow(2) & Expand(1) share remaining surplus; boxed gap is SizedBox::spacer(14,46) over Empty.")
                        .style(theme::caption_style().color(theme::TEXT_SECONDARY)),
                )
                .child(track_a)
                .child(
                    Text::new("Track B — Deficit shrinking: NoShrink stays 104px at Narrow (260px), while Shrink(2) compresses twice as fast as Shrink(1) down to min_width=38px.")
                        .style(theme::caption_style().color(theme::TEXT_SECONDARY)),
                )
                .child(track_b),
        )
    }

    fn view_sized_and_padding(&self) -> impl View {
        // Length modes & min/max constraints inside a full-width CrossAlign::Start ruler well.
        let ruler_px = ruler_bar("Length::px(160)", theme::ACCENT)
            .width(Length::px(160.0))
            .height(Length::px(28.0));

        let ruler_fit = ruler_bar("Length::Fit (shrink-wraps text)", theme::INFO)
            .width(Length::Fit)
            .height(Length::px(28.0));

        let ruler_half = ruler_bar("Length::fraction(0.50)", theme::PURPLE)
            .width(Length::fraction(0.50))
            .height(Length::px(28.0));

        let ruler_full = ruler_bar("Length::FULL (100%)", theme::SUCCESS)
            .width(Length::FULL)
            .height(Length::px(28.0));

        let ruler_clamped = SizedBox::new(ruler_bar(
            "FULL [w: 180..300, h: 30..34]",
            theme::WARNING,
        ))
        .width(Length::FULL)
        .min_width(180.0)
        .max_width(300.0)
        .min_height(30.0)
        .max_height(34.0);

        let length_well = column()
            .gap(8.0)
            .cross_align(CrossAlign::Start)
            .child(ruler_px)
            .child(ruler_fit)
            .child(ruler_half)
            .child(ruler_full)
            .child(ruler_clamped)
            .padding_all(12.0)
            .width(Length::FULL)
            .surface(well_style());

        // EdgeInsets & Padding + LayoutExt postfix chaining comparison.
        let pad_all = Padding::all(
            14.0,
            inner_pad_box("Padding::all(14)\nEdgeInsets::all(14)"),
        )
        .surface(pad_shell_style(theme::ACCENT));

        let pad_xy = inner_pad_box(".padding_xy(24, 6)\nEdgeInsets::symmetric")
            .padding_xy(24.0, 6.0)
            .surface(pad_shell_style(theme::CYAN));

        let pad_only = inner_pad_box(".padding(only(4,28,18,10))\nasymmetric insets")
            .padding(EdgeInsets::only(4.0, 28.0, 18.0, 10.0))
            .surface(pad_shell_style(theme::PURPLE));

        let chained_ext = Text::new(".center().sized_px()\n.padding_all(8)")
            .style(theme::mono_style().color(theme::TEXT_PRIMARY))
            .align(TextAlign::Center)
            .center()
            .sized_px(156.0, 44.0)
            .surface(
                ShapeStyle::rounded(6.0)
                    .fill(theme::BG_SURFACE)
                    .stroke(1.0, theme::SUCCESS),
            )
            .padding_all(8.0)
            .surface(pad_shell_style(theme::SUCCESS));

        let padding_row = row()
            .gap(12.0)
            .cross_align(CrossAlign::Center)
            .child(pad_all)
            .child(pad_xy)
            .child(pad_only)
            .child(chained_ext);

        theme::sub_card(
            "SizedBox, Length, EdgeInsets & LayoutExt Chaining",
            column()
                .gap(12.0)
                .cross_align(CrossAlign::Stretch)
                .child(
                    Text::new("Length directives & min/max overrides (non-clamping proposal sizing):")
                        .style(theme::caption_style().color(theme::TEXT_SECONDARY)),
                )
                .child(length_well)
                .child(
                    Text::new("Outer tinted bands highlight EdgeInsets::all, symmetric (.padding_xy), only (asymmetric), and postfix LayoutExt chains:")
                        .style(theme::caption_style().color(theme::TEXT_SECONDARY)),
                )
                .child(padding_row),
        )
    }

    fn view_align_grid(&self, events: &EventSender<LayoutMsg>) -> impl View {
        let grid_rows = [
            [AlignPreset::TopLeft, AlignPreset::TopCenter, AlignPreset::TopRight],
            [
                AlignPreset::CenterLeft,
                AlignPreset::Center,
                AlignPreset::CenterRight,
            ],
            [
                AlignPreset::BottomLeft,
                AlignPreset::BottomCenter,
                AlignPreset::BottomRight,
            ],
        ];

        let mut grid = column().gap(6.0).cross_align(CrossAlign::Start);
        for presets in grid_rows {
            let mut r = row().gap(6.0);
            for preset in presets {
                r = r.child(theme::pill_button(
                    preset.short_label(),
                    self.align_preset == preset,
                    events.emit_any(LayoutMsg::SetAlignPreset(preset)),
                ));
            }
            grid = grid.child(r);
        }

        let custom_controls = column()
            .gap(6.0)
            .cross_align(CrossAlign::Start)
            .child(theme::pill_button(
                AlignPreset::CustomLow.short_label(),
                self.align_preset == AlignPreset::CustomLow,
                events.emit_any(LayoutMsg::SetAlignPreset(AlignPreset::CustomLow)),
            ))
            .child(theme::pill_button(
                AlignPreset::CustomHigh.short_label(),
                self.align_preset == AlignPreset::CustomHigh,
                events.emit_any(LayoutMsg::SetAlignPreset(AlignPreset::CustomHigh)),
            ));

        let controls_col = column()
            .gap(10.0)
            .cross_align(CrossAlign::Start)
            .child(
                Text::new("9-Point Anchors")
                    .style(theme::caption_style().color(theme::TEXT_SECONDARY)),
            )
            .child(grid)
            .child(
                Text::new("Custom AxisAlign::fraction")
                    .style(theme::caption_style().color(theme::TEXT_SECONDARY)),
            )
            .child(custom_controls);

        let align = self.align_preset.alignment();
        let marker = column()
            .gap(1.0)
            .cross_align(CrossAlign::Center)
            .child(
                Text::new(self.align_preset.name())
                    .style(
                        theme::caption_style()
                            .color(theme::TEXT_PRIMARY)
                            .font_weight(FontWeight::SEMI_BOLD),
                    )
                    .wrap(TextWrap::NoWrap),
            )
            .child(
                Text::new(format!(
                    "x={:.2}, y={:.2}",
                    align.x.value(),
                    align.y.value()
                ))
                .style(theme::mono_style().color(theme::TEXT_SECONDARY))
                .wrap(TextWrap::NoWrap),
            )
            .padding_xy(10.0, 6.0)
            .surface(
                ShapeStyle::rounded(6.0)
                    .fill(theme::ACCENT.with_alpha(0.32))
                    .stroke(1.5, theme::ACCENT),
            );

        let stage = Stack::new()
            .alignment(Alignment::CENTER)
            .child(Empty::new().sized_px(380.0, 176.0))
            .aligned(
                Empty::new()
                    .surface(ShapeStyle::rect().fill(theme::BORDER_SUBTLE))
                    .sized(Length::FULL, Length::px(1.0)),
                Alignment::CENTER,
            )
            .aligned(
                Empty::new()
                    .surface(ShapeStyle::rect().fill(theme::BORDER_SUBTLE))
                    .sized(Length::px(1.0), Length::FULL),
                Alignment::CENTER,
            )
            .positioned(
                Align::new(align, marker),
                Some(10.0),
                Some(10.0),
                Some(10.0),
                Some(10.0),
            )
            .sized_px(380.0, 176.0)
            .surface(well_style())
            .clip(true);

        theme::sub_card(
            "Align (9-Point Anchor Grid + Custom Alignment::new)",
            row()
                .gap(20.0)
                .cross_align(CrossAlign::Center)
                .child(controls_col)
                .child(stage),
        )
    }

    fn view_stack_layering(&self, events: &EventSender<LayoutMsg>) -> impl View {
        let (za, zb, zc) = self.stack_front.z_order();

        let controls = row()
            .gap(8.0)
            .cross_align(CrossAlign::Center)
            .child(theme::pill_button(
                "Bring Card A Front",
                self.stack_front == StackLayer::CardA,
                events.emit_any(LayoutMsg::SetStackFront(StackLayer::CardA)),
            ))
            .child(theme::pill_button(
                "Bring Card B Front",
                self.stack_front == StackLayer::CardB,
                events.emit_any(LayoutMsg::SetStackFront(StackLayer::CardB)),
            ))
            .child(theme::pill_button(
                "Bring Card C Front",
                self.stack_front == StackLayer::CardC,
                events.emit_any(LayoutMsg::SetStackFront(StackLayer::CardC)),
            ))
            .child(theme::pill_button(
                "Cycle z_index",
                false,
                events.emit_any(LayoutMsg::CycleStackFront),
            ));

        let card_a = stack_card("Card A (Accent)", za, theme::ACCENT);
        let card_b = stack_card("Card B (Purple)", zb, theme::PURPLE);
        let card_c = stack_card("Card C (Cyan)", zc, theme::CYAN);

        let inset_frame = Empty::new().surface(
            ShapeStyle::rounded(6.0)
                .fill(theme::BG_SURFACE_ALT.with_alpha(0.55))
                .stroke(1.0, theme::BORDER_STRONG),
        );

        let canvas = Stack::new()
            .alignment(Alignment::CENTER)
            .label("stack-layering-demo")
            .child(Empty::new().sized(Length::FULL, Length::px(228.0)))
            // Inset-all Positioned stretches across all 4 pinned edges.
            .positioned(inset_frame, Some(16.0), Some(16.0), Some(16.0), Some(16.0))
            // 4 corner Positioned overlays.
            .positioned(
                theme::badge("Pos L:8 T:8", theme::BG_SURFACE),
                Some(8.0),
                Some(8.0),
                None,
                None,
            )
            .positioned(
                theme::badge("Pos R:8 T:8", theme::BG_SURFACE),
                None,
                Some(8.0),
                Some(8.0),
                None,
            )
            .positioned(
                theme::badge("Pos L:8 B:8", theme::BG_SURFACE),
                Some(8.0),
                None,
                None,
                Some(8.0),
            )
            .positioned(
                theme::badge("Pos R:8 B:8", theme::BG_SURFACE),
                None,
                None,
                Some(8.0),
                Some(8.0),
            )
            // Aligned placements via both Stack::aligned and StackItem::aligned.
            .aligned(
                theme::badge("Aligned TOP_CENTER", theme::INFO.with_alpha(0.35)),
                Alignment::TOP_CENTER,
            )
            .child_with(
                theme::badge("Aligned BOTTOM_CENTER", theme::SUCCESS.with_alpha(0.35)),
                StackItem {
                    placement: Some(StackPlacement::Aligned(Alignment::BOTTOM_CENTER)),
                },
            )
            // Overlapping cards demonstrating live z_index paint ordering.
            .child_with_z(
                card_a,
                StackItem::positioned(Some(96.0), Some(42.0), None, None),
                za,
            )
            .child_with_z(
                card_b,
                StackItem::positioned(Some(176.0), Some(68.0), None, None),
                zb,
            )
            .child_with_z(
                card_c,
                StackItem::positioned(Some(256.0), Some(94.0), None, None),
                zc,
            )
            .sized(Length::FULL, Length::px(228.0))
            .surface(well_style())
            .clip(true);

        theme::sub_card(
            "Stack (Aligned + Positioned + Inset-All + Live z_index Layering)",
            column()
                .gap(10.0)
                .cross_align(CrossAlign::Stretch)
                .child(controls)
                .child(canvas)
                .child(
                    Text::new(format!(
                        "Active z_index order: Card A = {za}, Card B = {zb}, Card C = {zc} (higher z paints on top; inner border is Positioned inset-all 16px)."
                    ))
                    .style(theme::mono_style().color(theme::TEXT_MUTED)),
                ),
        )
    }

    fn view_transform_playground(&self, events: &EventSender<LayoutMsg>) -> impl View {
        let rot_presets = [
            RotPreset::Neg45,
            RotPreset::Neg15,
            RotPreset::Zero,
            RotPreset::Pos15,
            RotPreset::Pos45,
        ];
        let mut rot_bar = row().gap(6.0);
        for p in rot_presets {
            rot_bar = rot_bar.child(theme::pill_button(
                p.label(),
                self.transform_rot == p,
                events.emit_any(LayoutMsg::SetRot(p)),
            ));
        }

        let scale_presets = [
            ScalePreset::Small,
            ScalePreset::Unit,
            ScalePreset::Large,
            ScalePreset::Stretch,
        ];
        let mut scale_bar = row().gap(6.0);
        for p in scale_presets {
            scale_bar = scale_bar.child(theme::pill_button(
                p.label(),
                self.transform_scale == p,
                events.emit_any(LayoutMsg::SetScale(p)),
            ));
        }

        let offset_presets = [
            OffsetPreset::Left,
            OffsetPreset::Zero,
            OffsetPreset::UpRight,
            OffsetPreset::DownRight,
        ];
        let mut offset_bar = row().gap(6.0);
        for p in offset_presets {
            offset_bar = offset_bar.child(theme::pill_button(
                p.label(),
                self.transform_offset == p,
                events.emit_any(LayoutMsg::SetOffset(p)),
            ));
        }

        let pivot_presets = [
            PivotPreset::TopLeft,
            PivotPreset::Center,
            PivotPreset::BottomRight,
        ];
        let mut pivot_bar = row().gap(6.0);
        for p in pivot_presets {
            pivot_bar = pivot_bar.child(theme::pill_button(
                p.label(),
                self.transform_pivot == p,
                events.emit_any(LayoutMsg::SetPivot(p)),
            ));
        }
        pivot_bar = pivot_bar.child(theme::pill_button(
            "Reset",
            false,
            events.emit_any(LayoutMsg::ResetTransform),
        ));

        let deg = self.transform_rot.degrees();
        let (sx, sy) = self.transform_scale.xy();
        let (tx, ty) = self.transform_offset.xy();
        let pivot = self.transform_pivot.alignment();

        let ghost_card = Text::new("Reference Ghost (Identity)")
            .style(theme::caption_style().color(theme::TEXT_MUTED))
            .wrap(TextWrap::NoWrap)
            .center()
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::BG_SURFACE.with_alpha(0.35))
                    .stroke(1.5, theme::BORDER_STRONG),
            )
            .sized_px(184.0, 82.0);

        let transformed_card = column()
            .gap(2.0)
            .cross_align(CrossAlign::Center)
            .child(
                Text::new("Transform Target")
                    .style(
                        theme::body_style()
                            .color(theme::TEXT_PRIMARY)
                            .font_weight(FontWeight::SEMI_BOLD),
                    )
                    .wrap(TextWrap::NoWrap),
            )
            .child(
                Text::new(format!("{deg:+.0}°  ({sx:.2},{sy:.2})"))
                    .style(theme::mono_style().color(theme::TEXT_SECONDARY))
                    .wrap(TextWrap::NoWrap),
            )
            .center()
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::ACCENT.with_alpha(0.30))
                    .stroke(2.0, theme::ACCENT),
            )
            .sized_px(184.0, 82.0)
            .transform()
            .origin(pivot)
            .translate(tx, ty)
            .scale(sx, sy)
            .rotate(deg.to_radians());

        let pivot_marker = Graphic::new(
            ShapeStyle::circle()
                .fill(theme::WARNING)
                .stroke(1.5, theme::BG_APP),
        )
        .sized_px(10.0, 10.0)
        .align(pivot)
        .sized_px(184.0, 82.0);

        let stage = Stack::new()
            .alignment(Alignment::CENTER)
            .child(Empty::new().sized(Length::FULL, Length::px(204.0)))
            .child(ghost_card)
            .child(transformed_card)
            .child(pivot_marker)
            .sized(Length::FULL, Length::px(204.0))
            .surface(well_style())
            .clip(true);

        let formula = Text::new(format!(
            "Transform: origin={} (amber dot) | translate=({tx:+.0}, {ty:+.0}) | scale=({sx:.2}, {sy:.2}) | rotate={deg:+.0}° ({:.3} rad)",
            self.transform_pivot.label(),
            deg.to_radians(),
        ))
        .style(theme::mono_style().color(theme::TEXT_MUTED));

        theme::sub_card(
            "Transform (Translate / Rotate / Scale / Pivot)",
            column()
                .gap(10.0)
                .cross_align(CrossAlign::Stretch)
                .child(control_row("Rotate", rot_bar))
                .child(control_row("Scale", scale_bar))
                .child(control_row("Translate", offset_bar))
                .child(control_row("Pivot", pivot_bar))
                .child(stage)
                .child(formula),
        )
    }

    fn view_grid_wrap_aspect(&self, events: &EventSender<LayoutMsg>) -> impl View {
        // --- Grid demo ---
        let grid_col_presets = [
            GridColsPreset::ThreeEqual,
            GridColsPreset::SidebarMain,
            GridColsPreset::AutoFlexAuto,
        ];
        let mut grid_cols_bar = row().gap(6.0);
        for preset in grid_col_presets {
            grid_cols_bar = grid_cols_bar.child(theme::pill_button(
                preset.label(),
                self.grid_cols == preset,
                events.emit_any(LayoutMsg::SetGridCols(preset)),
            ));
        }
        let grid_gap_bar = row()
            .gap(6.0)
            .child(theme::pill_button(
                GapPreset::Zero.label(),
                self.grid_gap == GapPreset::Zero,
                events.emit_any(LayoutMsg::SetGridGap(GapPreset::Zero)),
            ))
            .child(theme::pill_button(
                GapPreset::Medium.label(),
                self.grid_gap == GapPreset::Medium,
                events.emit_any(LayoutMsg::SetGridGap(GapPreset::Medium)),
            ))
            .child(theme::pill_button(
                GapPreset::Wide.label(),
                self.grid_gap == GapPreset::Wide,
                events.emit_any(LayoutMsg::SetGridGap(GapPreset::Wide)),
            ));

        let grid_stage = Grid::with_columns(self.grid_cols.tracks())
            .gap(self.grid_gap.px())
            .label("layout-grid-demo")
            .child_with(
                growable_tile("Header Banner", "col_span(2)", theme::ACCENT)
                    .height(Length::px(42.0)),
                GridItem::default().col_span(2),
            )
            .child_with(
                growable_tile("Rail", "row_span(2)", theme::PURPLE),
                GridItem::default().row_span(2),
            )
            .child(growable_tile("Cell 1", "1×1", theme::INFO).height(Length::px(42.0)))
            .child(growable_tile("Cell 2", "1×1", theme::SUCCESS).height(Length::px(42.0)))
            .child(growable_tile("Footer A", "1×1", theme::CYAN).height(Length::px(38.0)))
            .child_with(
                growable_tile("Footer B", "col_span(2)", theme::WARNING).height(Length::px(38.0)),
                GridItem::default().col_span(2),
            )
            .padding_all(10.0)
            .width(Length::FULL)
            .surface(well_style());

        // --- Wrap demo ---
        let wrap_widths = [
            WrapWidthPreset::Compact,
            WrapWidthPreset::Medium,
            WrapWidthPreset::Wide,
        ];
        let mut wrap_width_bar = row().gap(6.0);
        for w in wrap_widths {
            wrap_width_bar = wrap_width_bar.child(theme::pill_button(
                w.label(),
                self.wrap_width == w,
                events.emit_any(LayoutMsg::SetWrapWidth(w)),
            ));
        }
        let wrap_aligns = [
            ("Start", MainAlign::Start),
            ("Center", MainAlign::Center),
            ("SpaceBetween", MainAlign::SpaceBetween),
        ];
        let mut wrap_align_bar = row().gap(6.0);
        for (lbl, align) in wrap_aligns {
            wrap_align_bar = wrap_align_bar.child(theme::pill_button(
                lbl,
                self.wrap_align == align,
                events.emit_any(LayoutMsg::SetWrapAlign(align)),
            ));
        }

        let wrap_tags = [
            ("Rust", theme::ACCENT),
            ("Matcha UI", theme::INFO),
            ("Proposal Sizing", theme::PURPLE),
            ("Grid", theme::SUCCESS),
            ("Wrap Flow", theme::CYAN),
            ("AspectRatio", theme::WARNING),
            ("Zero-Clamp", theme::ACCENT),
            ("Retained Tree", theme::INFO),
            ("WGPU", theme::PURPLE),
        ];
        let mut wrap_box = Wrap::horizontal()
            .spacing(8.0)
            .run_spacing(8.0)
            .main_align(self.wrap_align)
            .label("layout-wrap-demo");
        for (tag, accent) in wrap_tags {
            wrap_box = wrap_box.child(
                Text::new(tag)
                    .style(
                        theme::caption_style()
                            .color(theme::TEXT_PRIMARY)
                            .font_weight(FontWeight::SEMI_BOLD),
                    )
                    .wrap(TextWrap::NoWrap)
                    .padding_xy(10.0, 5.0)
                    .surface(
                        ShapeStyle::rounded(999.0)
                            .fill(accent.with_alpha(0.24))
                            .stroke(1.0, accent),
                    ),
            );
        }
        let wrap_stage = wrap_box
            .padding_all(10.0)
            .width(Length::px(self.wrap_width.px()))
            .surface(well_style());

        // --- AspectRatio demo ---
        let aspect_presets = [
            AspectPreset::Widescreen,
            AspectPreset::Standard,
            AspectPreset::Square,
            AspectPreset::Ultrawide,
        ];
        let mut aspect_bar = row().gap(6.0);
        for preset in aspect_presets {
            aspect_bar = aspect_bar.child(theme::pill_button(
                preset.label(),
                self.aspect_preset == preset,
                events.emit_any(LayoutMsg::SetAspect(preset)),
            ));
        }
        let ratio = self.aspect_preset.ratio();
        let target_w = 240.0;
        let expected_h = target_w / ratio;
        let aspect_card = column()
            .gap(4.0)
            .cross_align(CrossAlign::Center)
            .child(
                Text::new(format!("AspectRatio ({})", self.aspect_preset.label()))
                    .style(
                        theme::body_style()
                            .color(theme::TEXT_PRIMARY)
                            .font_weight(FontWeight::SEMI_BOLD),
                    )
                    .wrap(TextWrap::NoWrap),
            )
            .child(
                Text::new(format!("{target_w:.0} × {expected_h:.0} px (ratio {ratio:.2})"))
                    .style(theme::mono_style().color(theme::TEXT_SECONDARY))
                    .wrap(TextWrap::NoWrap),
            )
            .center()
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(theme::ACCENT.with_alpha(0.22))
                    .stroke(1.5, theme::ACCENT),
            )
            .aspect_ratio(ratio)
            .width(Length::px(target_w))
            .padding_all(10.0)
            .surface(well_style());

        theme::sub_card(
            "Grid, Wrap & AspectRatio",
            column()
                .gap(12.0)
                .cross_align(CrossAlign::Stretch)
                .child(
                    Text::new("Grid — TrackSize (Fixed / Fraction / Auto) + col_span / row_span auto-placement:")
                        .style(theme::caption_style().color(theme::TEXT_SECONDARY)),
                )
                .child(
                    row()
                        .gap(18.0)
                        .cross_align(CrossAlign::Center)
                        .child(control_row("Columns", grid_cols_bar))
                        .child(control_row("Gap", grid_gap_bar)),
                )
                .child(grid_stage)
                .child(
                    Text::new("Wrap — Multi-line flow layout reacting to container width & MainAlign:")
                        .style(theme::caption_style().color(theme::TEXT_SECONDARY)),
                )
                .child(
                    row()
                        .gap(18.0)
                        .cross_align(CrossAlign::Center)
                        .child(control_row("Width", wrap_width_bar))
                        .child(control_row("MainAlign", wrap_align_bar)),
                )
                .child(
                    row()
                        .cross_align(CrossAlign::Start)
                        .child(wrap_stage),
                )
                .child(
                    Text::new("AspectRatio — LayoutExt::aspect_ratio(w / h) derives exact height from finite width:")
                        .style(theme::caption_style().color(theme::TEXT_SECONDARY)),
                )
                .child(control_row("Ratio", aspect_bar))
                .child(
                    row()
                        .cross_align(CrossAlign::Start)
                        .child(aspect_card),
                ),
        )
    }
}

fn well_style() -> ShapeStyle {
    ShapeStyle::rounded(8.0)
        .fill(theme::BG_WELL)
        .stroke(1.0, theme::BORDER_SUBTLE)
}

fn pad_shell_style(accent: Color) -> ShapeStyle {
    ShapeStyle::rounded(8.0)
        .fill(accent.with_alpha(0.22))
        .stroke(1.0, accent)
}

fn control_row(label: &str, controls: impl View) -> impl View {
    row()
        .gap(10.0)
        .cross_align(CrossAlign::Center)
        .child(
            Text::new(label)
                .style(theme::caption_style().color(theme::TEXT_MUTED))
                .wrap(TextWrap::NoWrap)
                .width(Length::px(110.0)),
        )
        .child(controls)
}

fn fixed_tile(label: &str, sub: &str, accent: Color, w: f32, h: f32) -> impl View {
    column()
        .gap(1.0)
        .cross_align(CrossAlign::Center)
        .child(
            Text::new(label)
                .style(
                    theme::caption_style()
                        .color(theme::TEXT_PRIMARY)
                        .font_weight(FontWeight::SEMI_BOLD),
                )
                .wrap(TextWrap::NoWrap),
        )
        .child(
            Text::new(sub)
                .style(theme::caption_style().color(theme::TEXT_SECONDARY))
                .wrap(TextWrap::NoWrap),
        )
        .center()
        .surface(
            ShapeStyle::rounded(6.0)
                .fill(accent.with_alpha(0.28))
                .stroke(1.5, accent),
        )
        .clip(true)
        .sized_px(w, h)
}

/// Content-based tile with `max = UNBOUNDED` (via `Graphic<EmptyVisual>` in `Stack`) so
/// `FlexSizing::grow` and `SizedBox::max_width` water-filling have real headroom above preferred.
fn growable_tile(label: &str, sub: &str, accent: Color) -> impl View {
    let text_col = column()
        .gap(1.0)
        .cross_align(CrossAlign::Center)
        .child(
            Text::new(label)
                .style(
                    theme::caption_style()
                        .color(theme::TEXT_PRIMARY)
                        .font_weight(FontWeight::SEMI_BOLD),
                )
                .wrap(TextWrap::NoWrap),
        )
        .child(
            Text::new(sub)
                .style(theme::caption_style().color(theme::TEXT_SECONDARY))
                .wrap(TextWrap::NoWrap),
        )
        .padding_xy(6.0, 2.0);

    Stack::new()
        .alignment(Alignment::CENTER)
        .child(Graphic::new(EmptyVisual))
        .child(text_col)
        .surface(
            ShapeStyle::rounded(6.0)
                .fill(accent.with_alpha(0.28))
                .stroke(1.5, accent),
        )
        .clip(true)
}

fn ruler_bar(label: &str, accent: Color) -> impl View {
    Stack::new()
        .alignment(Alignment::CENTER_LEFT)
        .child(
            Text::new(label)
                .style(theme::mono_style().color(theme::TEXT_PRIMARY))
                .wrap(TextWrap::NoWrap)
                .padding_xy(10.0, 4.0),
        )
        .surface(
            ShapeStyle::rounded(6.0)
                .fill(accent.with_alpha(0.25))
                .stroke(1.0, accent),
        )
        .clip(true)
}

fn inner_pad_box(label: &str) -> impl View {
    Text::new(label)
        .style(theme::mono_style().color(theme::TEXT_PRIMARY))
        .align(TextAlign::Center)
        .padding_xy(10.0, 6.0)
        .surface(
            ShapeStyle::rounded(5.0)
                .fill(theme::BG_SURFACE)
                .stroke(1.0, theme::BORDER_STRONG),
        )
}

fn stack_card(title: &str, z_index: i32, accent: Color) -> impl View {
    column()
        .gap(4.0)
        .cross_align(CrossAlign::Start)
        .child(
            Text::new(title)
                .style(
                    theme::body_style()
                        .color(theme::TEXT_PRIMARY)
                        .font_weight(FontWeight::SEMI_BOLD),
                )
                .wrap(TextWrap::NoWrap),
        )
        .child(
            Text::new(format!("z_index = {z_index}"))
                .style(theme::mono_style().color(theme::TEXT_SECONDARY))
                .wrap(TextWrap::NoWrap),
        )
        .padding_xy(12.0, 10.0)
        .surface(
            ShapeStyle::rounded(8.0)
                .fill(theme::BG_CARD.lerp(accent, 0.35))
                .stroke(2.0, accent),
        )
        .sized_px(172.0, 74.0)
}
