//! Sanitized typography value types, rich-text spans, and Parley style adapters.
//!
//! Keeping font descriptors, line-height metrics, and rich-span content isolated from shaping
//! and rasterization guarantees total sanitization over malformed floating-point inputs and
//! gives [`TextStyle`] / [`TextSpan`] a stable, renderer-agnostic API.

use std::borrow::Cow;

use crate::metrics::{sanitize_finite, sanitize_non_negative};
use crate::model::Color;

/// Default logical font size in pixels used by [`TextStyle::new`].
const DEFAULT_FONT_SIZE: f32 = 14.0;

/// Unicode horizontal ellipsis (`U+2026`) appended when truncating overflowing text.
const ELLIPSIS: &str = "\u{2026}";

/// Single font family entry in a typography fallback stack.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub enum FontFamily {
    /// Generic sans-serif font family (`sans-serif`).
    #[default]
    SansSerif,
    /// Generic serif font family (`serif`).
    Serif,
    /// Generic fixed-width font family (`monospace`).
    Monospace,
    /// Platform default user interface font family (`system-ui`).
    SystemUi,
    /// Explicitly named font family (for example `"Noto Sans JP"`).
    Named(Cow<'static, str>),
}

impl FontFamily {
    /// Creates an explicitly named font family entry.
    #[must_use]
    pub fn named(name: impl Into<Cow<'static, str>>) -> Self {
        Self::Named(name.into())
    }

    /// Converts this family into Parley's borrowed font-family entry.
    #[must_use]
    pub(crate) fn to_parley(&self) -> parley::FontFamilyName<'_> {
        match self {
            Self::SansSerif => parley::FontFamilyName::Generic(parley::GenericFamily::SansSerif),
            Self::Serif => parley::FontFamilyName::Generic(parley::GenericFamily::Serif),
            Self::Monospace => parley::FontFamilyName::Generic(parley::GenericFamily::Monospace),
            Self::SystemUi => parley::FontFamilyName::Generic(parley::GenericFamily::SystemUi),
            Self::Named(name) => parley::FontFamilyName::Named(Cow::Borrowed(name.as_ref())),
        }
    }
}

/// Visual font weight class sanitized into `[1.0, 1000.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FontWeight(f32);

impl FontWeight {
    /// Thin weight (`100`).
    pub const THIN: Self = Self(100.0);
    /// Extra-light weight (`200`).
    pub const EXTRA_LIGHT: Self = Self(200.0);
    /// Light weight (`300`).
    pub const LIGHT: Self = Self(300.0);
    /// Normal / regular weight (`400`).
    pub const NORMAL: Self = Self(400.0);
    /// Medium weight (`500`).
    pub const MEDIUM: Self = Self(500.0);
    /// Semi-bold weight (`600`).
    pub const SEMI_BOLD: Self = Self(600.0);
    /// Bold weight (`700`).
    pub const BOLD: Self = Self(700.0);
    /// Extra-bold weight (`800`).
    pub const EXTRA_BOLD: Self = Self(800.0);
    /// Black / heavy weight (`900`).
    pub const BLACK: Self = Self(900.0);

    /// Creates a [`FontWeight`] clamped to `[1.0, 1000.0]`.
    ///
    /// Non-finite inputs (`NaN`, `±inf`) fall back to [`FontWeight::NORMAL`].
    #[must_use]
    pub fn new(value: f32) -> Self {
        if !value.is_finite() {
            Self::NORMAL
        } else {
            Self(value.clamp(1.0, 1000.0))
        }
    }

    /// Returns the numeric font weight in `[1.0, 1000.0]`.
    #[must_use]
    pub const fn value(self) -> f32 {
        self.0
    }

    /// Converts this weight into Parley's font weight descriptor.
    #[must_use]
    pub(crate) fn to_parley(self) -> parley::FontWeight {
        parley::FontWeight::new(self.0)
    }
}

impl Default for FontWeight {
    fn default() -> Self {
        Self::NORMAL
    }
}

/// Visual slope of a font face.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum FontStyle {
    /// Upright ("roman") glyph forms.
    #[default]
    Normal,
    /// True italic glyph forms.
    Italic,
    /// Slanted glyph forms with an optional oblique angle in degrees (`[-90.0, 90.0]`).
    Oblique(Option<f32>),
}

impl FontStyle {
    /// Creates an [`FontStyle::Oblique`] style with `degrees` sanitized into `[-90.0, 90.0]`.
    ///
    /// Non-finite angles produce `FontStyle::Oblique(None)` so the engine selects its default slant.
    #[must_use]
    pub fn oblique(degrees: f32) -> Self {
        Self::Oblique(sanitize_oblique_angle(Some(degrees)))
    }

    /// Converts this style into Parley's font style descriptor.
    #[must_use]
    pub(crate) fn to_parley(self) -> parley::FontStyle {
        match self {
            Self::Normal => parley::FontStyle::Normal,
            Self::Italic => parley::FontStyle::Italic,
            Self::Oblique(angle) => parley::FontStyle::Oblique(sanitize_oblique_angle(angle)),
        }
    }
}

/// Vertical spacing mode for lines within a text block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LineHeight {
    /// Multiplier applied to the font's intrinsic line-height metrics.
    MetricsRelative(f32),
    /// Multiplier applied to the resolved font size (CSS unitless `line-height`).
    FontSizeRelative(f32),
    /// Fixed line height in logical pixels.
    Absolute(f32),
}

impl Default for LineHeight {
    fn default() -> Self {
        Self::MetricsRelative(1.0)
    }
}

impl LineHeight {
    /// Creates a [`LineHeight::MetricsRelative`] sanitized to a finite non-negative multiplier.
    ///
    /// Non-finite values fall back to `1.0`; negative finite values clamp to `0.0`.
    #[must_use]
    pub fn metrics_relative(multiplier: f32) -> Self {
        Self::MetricsRelative(sanitize_finite(multiplier, 1.0).max(0.0))
    }

    /// Creates a [`LineHeight::FontSizeRelative`] sanitized to a finite non-negative multiplier.
    ///
    /// Non-finite values fall back to `1.0`; negative finite values clamp to `0.0`.
    #[must_use]
    pub fn font_size_relative(multiplier: f32) -> Self {
        Self::FontSizeRelative(sanitize_finite(multiplier, 1.0).max(0.0))
    }

    /// Creates a [`LineHeight::Absolute`] sanitized to a finite non-negative logical height.
    ///
    /// Non-finite or negative values fall back to `0.0`.
    #[must_use]
    pub fn absolute(pixels: f32) -> Self {
        Self::Absolute(sanitize_non_negative(pixels))
    }

    /// Converts this line-height mode into Parley's [`parley::LineHeight`].
    #[must_use]
    pub(crate) fn to_parley(self) -> parley::LineHeight {
        match self {
            Self::MetricsRelative(v) => {
                parley::LineHeight::MetricsRelative(sanitize_finite(v, 1.0).max(0.0))
            }
            Self::FontSizeRelative(v) => {
                parley::LineHeight::FontSizeRelative(sanitize_finite(v, 1.0).max(0.0))
            }
            Self::Absolute(v) => parley::LineHeight::Absolute(sanitize_non_negative(v)),
        }
    }
}

/// Horizontal alignment of broken lines inside a text block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TextAlign {
    /// Aligns each line to the logical start edge (left for LTR, right for RTL).
    #[default]
    Start,
    /// Centers each line horizontally.
    Center,
    /// Aligns each line to the logical end edge (right for LTR, left for RTL).
    End,
    /// Justifies non-final lines across the available width.
    Justify,
}

impl TextAlign {
    /// Converts this alignment into Parley's [`parley::Alignment`].
    #[must_use]
    pub(crate) fn to_parley(self) -> parley::Alignment {
        match self {
            Self::Start => parley::Alignment::Start,
            Self::Center => parley::Alignment::Center,
            Self::End => parley::Alignment::End,
            Self::Justify => parley::Alignment::Justify,
        }
    }
}

/// Line-wrapping policy for text layout and measurement.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TextWrap {
    /// Wraps text onto multiple lines when constrained horizontally.
    #[default]
    Wrap,
    /// Never soft-wraps lines on width; only explicit line breaks start new lines.
    NoWrap,
}

/// Complete base typography style applied to plain text and inherited by [`TextSpan`] overrides.
#[derive(Debug, Clone, PartialEq)]
pub struct TextStyle {
    font_family: FontFamily,
    fallbacks: Vec<FontFamily>,
    font_size: f32,
    font_weight: FontWeight,
    font_style: FontStyle,
    color: Color,
    line_height: LineHeight,
    letter_spacing: f32,
    underline: bool,
    strikethrough: bool,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self::new()
    }
}

impl TextStyle {
    /// Compare inputs to text measurement. Color only affects painting, but
    /// underline and strikethrough make trailing spaces count toward line width.
    pub(crate) fn same_layout_as(&self, other: &Self) -> bool {
        self.family() == other.family()
            && self.fallback_families() == other.fallback_families()
            && self.size() == other.size()
            && self.weight() == other.weight()
            && self.style() == other.style()
            && self.height() == other.height()
            && self.spacing() == other.spacing()
            && self.has_underline() == other.has_underline()
            && self.has_strikethrough() == other.has_strikethrough()
    }

    /// Creates a [`TextStyle`] with default sans-serif 14px black typography.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            font_family: FontFamily::SansSerif,
            fallbacks: Vec::new(),
            font_size: DEFAULT_FONT_SIZE,
            font_weight: FontWeight::NORMAL,
            font_style: FontStyle::Normal,
            color: Color::BLACK,
            line_height: LineHeight::MetricsRelative(1.0),
            letter_spacing: 0.0,
            underline: false,
            strikethrough: false,
        }
    }

    /// Sets the primary [`FontFamily`].
    #[must_use]
    pub fn font_family(mut self, family: FontFamily) -> Self {
        self.font_family = family;
        self
    }

    /// Appends a fallback [`FontFamily`] consulted when the primary family lacks a glyph.
    #[must_use]
    pub fn fallback_family(mut self, family: FontFamily) -> Self {
        self.fallbacks.push(family);
        self
    }

    /// Sets the font size in logical pixels, sanitized to a finite non-negative value.
    #[must_use]
    pub fn font_size(mut self, size: f32) -> Self {
        self.font_size = sanitize_non_negative(size);
        self
    }

    /// Sets the [`FontWeight`].
    #[must_use]
    pub const fn font_weight(mut self, weight: FontWeight) -> Self {
        self.font_weight = weight;
        self
    }

    /// Sets the [`FontStyle`].
    #[must_use]
    pub const fn font_style(mut self, style: FontStyle) -> Self {
        self.font_style = style;
        self
    }

    /// Sets the text foreground [`Color`].
    #[must_use]
    pub const fn color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    /// Sets the [`LineHeight`].
    #[must_use]
    pub const fn line_height(mut self, line_height: LineHeight) -> Self {
        self.line_height = line_height;
        self
    }

    /// Sets additional horizontal spacing between characters in logical pixels.
    ///
    /// Non-finite inputs fall back to `0.0`.
    #[must_use]
    pub fn letter_spacing(mut self, spacing: f32) -> Self {
        self.letter_spacing = sanitize_finite(spacing, 0.0);
        self
    }

    /// Enables or disables underline decoration.
    #[must_use]
    pub const fn underline(mut self, underline: bool) -> Self {
        self.underline = underline;
        self
    }

    /// Enables or disables strikethrough decoration.
    #[must_use]
    pub const fn strikethrough(mut self, strikethrough: bool) -> Self {
        self.strikethrough = strikethrough;
        self
    }

    /// Returns the primary [`FontFamily`].
    #[must_use]
    pub fn family(&self) -> &FontFamily {
        &self.font_family
    }

    /// Returns the ordered slice of fallback [`FontFamily`] entries.
    #[must_use]
    pub fn fallback_families(&self) -> &[FontFamily] {
        &self.fallbacks
    }

    /// Returns the sanitized logical font size in pixels.
    #[must_use]
    pub const fn size(&self) -> f32 {
        self.font_size
    }

    /// Returns the [`FontWeight`].
    #[must_use]
    pub const fn weight(&self) -> FontWeight {
        self.font_weight
    }

    /// Returns the [`FontStyle`].
    #[must_use]
    pub const fn style(&self) -> FontStyle {
        self.font_style
    }

    /// Returns the text foreground [`Color`].
    #[must_use]
    pub const fn text_color(&self) -> Color {
        self.color
    }

    /// Returns the [`LineHeight`].
    #[must_use]
    pub const fn height(&self) -> LineHeight {
        self.line_height
    }

    /// Returns the extra letter spacing in logical pixels.
    #[must_use]
    pub const fn spacing(&self) -> f32 {
        self.letter_spacing
    }

    /// Returns `true` when underline decoration is enabled.
    #[must_use]
    pub const fn has_underline(&self) -> bool {
        self.underline
    }

    /// Returns `true` when strikethrough decoration is enabled.
    #[must_use]
    pub const fn has_strikethrough(&self) -> bool {
        self.strikethrough
    }

    /// Builds Parley's ordered font-family list starting with the primary family followed by fallbacks.
    #[must_use]
    pub(crate) fn parley_font_stack(&self) -> Vec<parley::FontFamilyName<'_>> {
        let mut stack = Vec::with_capacity(1 + self.fallbacks.len());
        stack.push(self.font_family.to_parley());
        stack.extend(self.fallbacks.iter().map(FontFamily::to_parley));
        stack
    }
}

/// Styled segment of rich text whose optional properties override a base [`TextStyle`].
#[derive(Debug, Clone, PartialEq)]
pub struct TextSpan {
    text: String,
    font_family: Option<FontFamily>,
    font_size: Option<f32>,
    font_weight: Option<FontWeight>,
    font_style: Option<FontStyle>,
    color: Option<Color>,
    line_height: Option<LineHeight>,
    letter_spacing: Option<f32>,
    underline: Option<bool>,
    strikethrough: Option<bool>,
}

impl TextSpan {
    /// Creates a rich-text span inheriting every style property from the base [`TextStyle`].
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            font_family: None,
            font_size: None,
            font_weight: None,
            font_style: None,
            color: None,
            line_height: None,
            letter_spacing: None,
            underline: None,
            strikethrough: None,
        }
    }

    /// Overrides the [`FontFamily`] for this span.
    #[must_use]
    pub fn font_family(mut self, family: FontFamily) -> Self {
        self.font_family = Some(family);
        self
    }

    /// Overrides the font size in logical pixels, sanitized to a finite non-negative value.
    #[must_use]
    pub fn font_size(mut self, size: f32) -> Self {
        self.font_size = Some(sanitize_non_negative(size));
        self
    }

    /// Overrides the [`FontWeight`] for this span.
    #[must_use]
    pub const fn font_weight(mut self, weight: FontWeight) -> Self {
        self.font_weight = Some(weight);
        self
    }

    /// Overrides the [`FontStyle`] for this span.
    #[must_use]
    pub const fn font_style(mut self, style: FontStyle) -> Self {
        self.font_style = Some(style);
        self
    }

    /// Overrides the foreground [`Color`] for this span.
    #[must_use]
    pub const fn color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }

    /// Overrides the [`LineHeight`] for this span.
    #[must_use]
    pub const fn line_height(mut self, line_height: LineHeight) -> Self {
        self.line_height = Some(line_height);
        self
    }

    /// Overrides the letter spacing in logical pixels for this span.
    ///
    /// Non-finite inputs fall back to `0.0`.
    #[must_use]
    pub fn letter_spacing(mut self, spacing: f32) -> Self {
        self.letter_spacing = Some(sanitize_finite(spacing, 0.0));
        self
    }

    /// Overrides underline decoration for this span.
    #[must_use]
    pub const fn underline(mut self, underline: bool) -> Self {
        self.underline = Some(underline);
        self
    }

    /// Overrides strikethrough decoration for this span.
    #[must_use]
    pub const fn strikethrough(mut self, strikethrough: bool) -> Self {
        self.strikethrough = Some(strikethrough);
        self
    }

    /// Returns the span's UTF-8 text slice.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the span's [`FontFamily`] override, if set.
    #[must_use]
    pub fn family(&self) -> Option<&FontFamily> {
        self.font_family.as_ref()
    }

    /// Returns the span's font size override, if set.
    #[must_use]
    pub const fn size(&self) -> Option<f32> {
        self.font_size
    }

    /// Returns the span's [`FontWeight`] override, if set.
    #[must_use]
    pub const fn weight(&self) -> Option<FontWeight> {
        self.font_weight
    }

    /// Returns the span's [`FontStyle`] override, if set.
    #[must_use]
    pub const fn style(&self) -> Option<FontStyle> {
        self.font_style
    }

    /// Returns the span's foreground [`Color`] override, if set.
    #[must_use]
    pub const fn text_color(&self) -> Option<Color> {
        self.color
    }

    /// Returns the span's [`LineHeight`] override, if set.
    #[must_use]
    pub const fn height(&self) -> Option<LineHeight> {
        self.line_height
    }

    /// Returns the span's letter spacing override, if set.
    #[must_use]
    pub const fn spacing(&self) -> Option<f32> {
        self.letter_spacing
    }

    /// Returns the span's underline override, if set.
    #[must_use]
    pub const fn has_underline(&self) -> Option<bool> {
        self.underline
    }

    /// Returns the span's strikethrough override, if set.
    #[must_use]
    pub const fn has_strikethrough(&self) -> Option<bool> {
        self.strikethrough
    }
}

/// Parley brush payload carrying a sanitized straight-sRGB [`Color`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TextBrush(pub(crate) Color);

impl Default for TextBrush {
    fn default() -> Self {
        Self(Color::BLACK)
    }
}

/// Internal storage for plain or rich-span text payloads.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TextContent {
    Plain(String),
    Rich(Vec<TextSpan>),
}

impl TextContent {
    /// Returns `true` when the text payload contains zero UTF-8 bytes.
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::Plain(text) => text.is_empty(),
            Self::Rich(spans) => spans.iter().all(|span| span.text.is_empty()),
        }
    }

    /// Returns the concatenated UTF-8 text without allocating for plain or single-span inputs.
    #[must_use]
    pub(crate) fn full_text(&self) -> Cow<'_, str> {
        match self {
            Self::Plain(text) => Cow::Borrowed(text.as_str()),
            Self::Rich(spans) => match spans.as_slice() {
                [] => Cow::Borrowed(""),
                [single] => Cow::Borrowed(single.text.as_str()),
                many => {
                    let total_len = many.iter().map(|span| span.text.len()).sum();
                    let mut combined = String::with_capacity(total_len);
                    for span in many {
                        combined.push_str(&span.text);
                    }
                    Cow::Owned(combined)
                }
            },
        }
    }

    /// Truncates the content at the largest UTF-8 character boundary `<= byte_end` and appends `"…"`.
    ///
    /// For rich text, the ellipsis inherits the style overrides of the last active span (or the
    /// first non-empty span when `byte_end` cuts before any character).
    #[must_use]
    pub(crate) fn slice_prefix_with_ellipsis(&self, byte_end: usize) -> Self {
        match self {
            Self::Plain(text) => {
                let cut = text.floor_char_boundary(byte_end);
                let mut out = String::with_capacity(cut + ELLIPSIS.len());
                out.push_str(&text[..cut]);
                out.push_str(ELLIPSIS);
                Self::Plain(out)
            }
            Self::Rich(spans) => {
                if spans.is_empty() {
                    return Self::Rich(vec![TextSpan::new(ELLIPSIS)]);
                }

                let mut remaining = byte_end;
                let mut out: Vec<TextSpan> = Vec::new();
                for span in spans {
                    if remaining == 0 {
                        break;
                    }
                    if span.text.is_empty() {
                        continue;
                    }
                    if span.text.len() <= remaining {
                        out.push(span.clone());
                        remaining -= span.text.len();
                    } else {
                        let cut = span.text.floor_char_boundary(remaining);
                        if cut > 0 {
                            let mut truncated = span.clone();
                            truncated.text.truncate(cut);
                            out.push(truncated);
                        }
                        break;
                    }
                }

                if let Some(last) = out.last_mut() {
                    last.text.push_str(ELLIPSIS);
                } else {
                    let template = spans
                        .iter()
                        .find(|span| !span.text.is_empty())
                        .unwrap_or(&spans[0]);
                    let mut ellipsis_span = template.clone();
                    ellipsis_span.text.clear();
                    ellipsis_span.text.push_str(ELLIPSIS);
                    out.push(ellipsis_span);
                }

                Self::Rich(out)
            }
        }
    }
}

/// Sanitizes an optional oblique slant angle into `[-90.0, 90.0]`, canonicalizing `-0.0` to `+0.0`.
#[inline]
#[must_use]
fn sanitize_oblique_angle(angle: Option<f32>) -> Option<f32> {
    let degrees = angle?;
    if !degrees.is_finite() {
        return None;
    }
    let clamped = degrees.clamp(-90.0, 90.0);
    Some(if clamped == 0.0 { 0.0 } else { clamped })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_ignores_color_and_the_sign_of_zero_spacing() {
        let style = TextStyle::new();
        assert!(style.same_layout_as(&TextStyle::new().color(Color::WHITE)));
        assert!(style.same_layout_as(&TextStyle::new().letter_spacing(-0.0)));
        assert!(!style.same_layout_as(&TextStyle::new().letter_spacing(1.0)));
    }

    #[test]
    fn text_style_defaults_and_builders() {
        let style = TextStyle::default();
        assert_eq!(style.family(), &FontFamily::SansSerif);
        assert!(style.fallback_families().is_empty());
        assert_eq!(style.size(), 14.0);
        assert_eq!(style.weight(), FontWeight::NORMAL);
        assert_eq!(style.style(), FontStyle::Normal);
        assert_eq!(style.text_color(), Color::BLACK);
        assert_eq!(style.height(), LineHeight::MetricsRelative(1.0));
        assert_eq!(style.spacing(), 0.0);
        assert!(!style.has_underline());
        assert!(!style.has_strikethrough());

        let red = Color::rgb(1.0, 0.0, 0.0);
        let custom = TextStyle::new()
            .font_family(FontFamily::named("Noto Sans JP"))
            .fallback_family(FontFamily::SansSerif)
            .fallback_family(FontFamily::Monospace)
            .font_size(20.0)
            .font_weight(FontWeight::BOLD)
            .font_style(FontStyle::Italic)
            .color(red)
            .line_height(LineHeight::font_size_relative(1.5))
            .letter_spacing(-0.5)
            .underline(true)
            .strikethrough(true);

        assert_eq!(custom.family(), &FontFamily::named("Noto Sans JP"));
        assert_eq!(
            custom.fallback_families(),
            &[FontFamily::SansSerif, FontFamily::Monospace]
        );
        assert_eq!(custom.size(), 20.0);
        assert_eq!(custom.weight(), FontWeight::BOLD);
        assert_eq!(custom.style(), FontStyle::Italic);
        assert_eq!(custom.text_color(), red);
        assert_eq!(custom.height(), LineHeight::FontSizeRelative(1.5));
        assert_eq!(custom.spacing(), -0.5);
        assert!(custom.has_underline());
        assert!(custom.has_strikethrough());

        let stack = custom.parley_font_stack();
        assert_eq!(
            stack,
            vec![
                parley::FontFamilyName::Named(Cow::Borrowed("Noto Sans JP")),
                parley::FontFamilyName::Generic(parley::GenericFamily::SansSerif),
                parley::FontFamilyName::Generic(parley::GenericFamily::Monospace),
            ]
        );
    }

    #[test]
    fn sanitization_handles_nan_infinities_and_negative_edge_cases() {
        assert_eq!(FontWeight::new(f32::NAN), FontWeight::NORMAL);
        assert_eq!(FontWeight::new(f32::INFINITY), FontWeight::NORMAL);
        assert_eq!(FontWeight::new(f32::NEG_INFINITY), FontWeight::NORMAL);
        assert_eq!(FontWeight::new(0.0).value(), 1.0);
        assert_eq!(FontWeight::new(-50.0).value(), 1.0);
        assert_eq!(FontWeight::new(2000.0).value(), 1000.0);
        assert_eq!(FontWeight::new(550.0).value(), 550.0);

        assert_eq!(FontStyle::oblique(f32::NAN), FontStyle::Oblique(None));
        assert_eq!(FontStyle::oblique(f32::INFINITY), FontStyle::Oblique(None));
        assert_eq!(FontStyle::oblique(120.0), FontStyle::Oblique(Some(90.0)));
        assert_eq!(FontStyle::oblique(-120.0), FontStyle::Oblique(Some(-90.0)));
        if let FontStyle::Oblique(Some(zero)) = FontStyle::oblique(-0.0) {
            assert_eq!(zero, 0.0);
            assert!(zero.is_sign_positive());
        } else {
            panic!("expected Some(0.0) for oblique(-0.0)");
        }
        assert_eq!(
            FontStyle::Oblique(Some(f32::NAN)).to_parley(),
            parley::FontStyle::Oblique(None)
        );
        assert_eq!(
            FontStyle::Oblique(Some(140.0)).to_parley(),
            parley::FontStyle::Oblique(Some(90.0))
        );

        assert_eq!(
            LineHeight::metrics_relative(f32::NAN),
            LineHeight::MetricsRelative(1.0)
        );
        assert_eq!(
            LineHeight::metrics_relative(f32::INFINITY),
            LineHeight::MetricsRelative(1.0)
        );
        assert_eq!(
            LineHeight::metrics_relative(-2.0),
            LineHeight::MetricsRelative(0.0)
        );
        assert_eq!(
            LineHeight::font_size_relative(f32::NAN),
            LineHeight::FontSizeRelative(1.0)
        );
        assert_eq!(
            LineHeight::font_size_relative(-1.0),
            LineHeight::FontSizeRelative(0.0)
        );
        assert_eq!(LineHeight::absolute(f32::NAN), LineHeight::Absolute(0.0));
        assert_eq!(LineHeight::absolute(-10.0), LineHeight::Absolute(0.0));
        assert_eq!(LineHeight::absolute(24.0), LineHeight::Absolute(24.0));

        let sanitized_style = TextStyle::new()
            .font_size(f32::NAN)
            .letter_spacing(f32::INFINITY);
        assert_eq!(sanitized_style.size(), 0.0);
        assert_eq!(sanitized_style.spacing(), 0.0);

        let negative_size = TextStyle::new().font_size(-12.0).letter_spacing(-0.0);
        assert_eq!(negative_size.size(), 0.0);
        assert_eq!(negative_size.spacing(), 0.0);
        assert!(negative_size.spacing().is_sign_positive());

        let sanitized_span = TextSpan::new("x")
            .font_size(-5.0)
            .letter_spacing(f32::NAN);
        assert_eq!(sanitized_span.size(), Some(0.0));
        assert_eq!(sanitized_span.spacing(), Some(0.0));
    }

    #[test]
    fn text_brush_defaults_to_black() {
        assert_eq!(TextBrush::default(), TextBrush(Color::BLACK));
    }

    #[test]
    fn slice_prefix_with_ellipsis_handles_utf8_japanese_and_rich_spans() {
        // Plain ASCII & boundary clamping.
        let plain = TextContent::Plain("Hello World".into());
        assert!(!plain.is_empty());
        assert_eq!(plain.full_text(), "Hello World");
        assert_eq!(
            plain.slice_prefix_with_ellipsis(5),
            TextContent::Plain("Hello\u{2026}".into())
        );
        assert_eq!(
            plain.slice_prefix_with_ellipsis(0),
            TextContent::Plain("\u{2026}".into())
        );
        assert_eq!(
            plain.slice_prefix_with_ellipsis(999),
            TextContent::Plain("Hello World\u{2026}".into())
        );

        // Plain multi-byte Japanese UTF-8 (3 bytes per char): mid-character cut backs up safely.
        let jp = TextContent::Plain("こんにちは世界".into());
        assert_eq!(
            jp.slice_prefix_with_ellipsis(7), // inside 3rd char "に" (bytes 6..9)
            TextContent::Plain("こん\u{2026}".into())
        );
        assert_eq!(
            jp.slice_prefix_with_ellipsis(1), // inside 1st char "こ" (bytes 0..3)
            TextContent::Plain("\u{2026}".into())
        );

        // Rich spans: inherits style from the last active span.
        let red = Color::rgb(1.0, 0.0, 0.0);
        let blue = Color::rgb(0.0, 0.0, 1.0);
        let rich = TextContent::Rich(vec![
            TextSpan::new("Hello ").color(red),
            TextSpan::new("世界!").color(blue).underline(true),
        ]);
        assert!(!rich.is_empty());
        assert_eq!(rich.full_text(), "Hello 世界!");

        // Cut after "Hello 世" (6 + 3 = 9 bytes): ellipsis inherits blue + underline.
        let cut_second = rich.slice_prefix_with_ellipsis(9);
        assert_eq!(
            cut_second,
            TextContent::Rich(vec![
                TextSpan::new("Hello ").color(red),
                TextSpan::new("世\u{2026}").color(blue).underline(true),
            ])
        );

        // Cut mid-character inside "世" (byte 7): no chars from span 1 survive, inherits red.
        let cut_mid_second = rich.slice_prefix_with_ellipsis(7);
        assert_eq!(
            cut_mid_second,
            TextContent::Rich(vec![TextSpan::new("Hello \u{2026}").color(red)])
        );

        // Cut at byte 0: inherits first non-empty span's style (red).
        let cut_zero = rich.slice_prefix_with_ellipsis(0);
        assert_eq!(
            cut_zero,
            TextContent::Rich(vec![TextSpan::new("\u{2026}").color(red)])
        );

        // Empty rich content.
        let empty_rich = TextContent::Rich(Vec::new());
        assert!(empty_rich.is_empty());
        assert_eq!(empty_rich.full_text(), "");
        assert_eq!(
            empty_rich.slice_prefix_with_ellipsis(0),
            TextContent::Rich(vec![TextSpan::new("\u{2026}")])
        );
    }
}
