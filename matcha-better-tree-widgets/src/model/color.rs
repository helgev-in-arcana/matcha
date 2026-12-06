//! Canonical sRGB color representation and premultiplied linear encoding for GPU uploads.
//!
//! `render-interface` composites in premultiplied linear RGBA, while UI authors think in
//! straight sRGB colors. Keeping [`Color`] sanitized in `[0.0, 1.0]` straight sRGB and
//! converting at interpolation and GPU-upload boundaries guarantees physically accurate
//! blending (with no dark fringing around transparent stops) and total behavior over
//! malformed floats (`NaN`, `-0.0`, infinities).

/// Straight (unpremultiplied) sRGB color with channels sanitized to `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Color {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

impl Color {
    /// Fully transparent black (`rgba(0, 0, 0, 0)`).
    pub const TRANSPARENT: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };

    /// Opaque black (`rgba(0, 0, 0, 1)`).
    pub const BLACK: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };

    /// Opaque white (`rgba(1, 1, 1, 1)`).
    pub const WHITE: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };

    /// Creates an opaque sRGB color, sanitizing each channel into `[0.0, 1.0]`.
    #[must_use]
    pub fn rgb(r: f32, g: f32, b: f32) -> Self {
        Self::rgba(r, g, b, 1.0)
    }

    /// Creates a straight sRGB color, sanitizing each channel into `[0.0, 1.0]`.
    #[must_use]
    pub fn rgba(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self {
            r: sanitize_unit(r),
            g: sanitize_unit(g),
            b: sanitize_unit(b),
            a: sanitize_unit(a),
        }
    }

    /// Creates an opaque sRGB color from 8-bit channels (`0..=255`).
    #[must_use]
    pub const fn from_rgb8(r: u8, g: u8, b: u8) -> Self {
        Self::from_rgba8(r, g, b, 255)
    }

    /// Creates a straight sRGB color from 8-bit channels (`0..=255`).
    #[must_use]
    pub const fn from_rgba8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: (r as f32) / 255.0,
            g: (g as f32) / 255.0,
            b: (b as f32) / 255.0,
            a: (a as f32) / 255.0,
        }
    }

    /// Creates an opaque sRGB color from a packed `0x00RRGGBB` hex literal.
    #[must_use]
    pub const fn from_hex(hex: u32) -> Self {
        let r = ((hex >> 16) & 0xFF) as u8;
        let g = ((hex >> 8) & 0xFF) as u8;
        let b = (hex & 0xFF) as u8;
        Self::from_rgb8(r, g, b)
    }

    /// Creates a straight sRGB color from a packed `0xRRGGBBAA` hex literal.
    #[must_use]
    pub const fn from_hex_alpha(hex: u32) -> Self {
        let r = ((hex >> 24) & 0xFF) as u8;
        let g = ((hex >> 16) & 0xFF) as u8;
        let b = ((hex >> 8) & 0xFF) as u8;
        let a = (hex & 0xFF) as u8;
        Self::from_rgba8(r, g, b, a)
    }

    /// Returns the straight sRGB red channel in `[0.0, 1.0]`.
    #[must_use]
    pub const fn r(self) -> f32 {
        self.r
    }

    /// Returns the straight sRGB green channel in `[0.0, 1.0]`.
    #[must_use]
    pub const fn g(self) -> f32 {
        self.g
    }

    /// Returns the straight sRGB blue channel in `[0.0, 1.0]`.
    #[must_use]
    pub const fn b(self) -> f32 {
        self.b
    }

    /// Returns the straight alpha channel in `[0.0, 1.0]`.
    #[must_use]
    pub const fn a(self) -> f32 {
        self.a
    }

    /// Returns a copy of this color with its alpha replaced by a sanitized value in `[0.0, 1.0]`.
    #[must_use]
    pub fn with_alpha(self, a: f32) -> Self {
        Self {
            a: sanitize_unit(a),
            ..self
        }
    }

    /// Returns `true` when alpha is zero (invisible).
    #[must_use]
    pub const fn is_transparent(self) -> bool {
        self.a <= 0.0
    }

    /// Returns `true` when alpha is `1.0` (fully opaque).
    #[must_use]
    pub const fn is_opaque(self) -> bool {
        self.a >= 1.0
    }

    /// Linearly interpolates between `self` and `other` in premultiplied linear RGBA space,
    /// then unpremultiplies back to straight sRGB.
    ///
    /// Returns [`Color::TRANSPARENT`] if the interpolated alpha is zero.
    #[must_use]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let t = sanitize_unit(t);
        let inv = 1.0 - t;
        let a = self.to_premultiplied_linear_f32();
        let b = other.to_premultiplied_linear_f32();

        let pr = a[0] * inv + b[0] * t;
        let pg = a[1] * inv + b[1] * t;
        let pb = a[2] * inv + b[2] * t;
        let pa = a[3] * inv + b[3] * t;

        if !pa.is_finite() || pa <= 0.0 {
            return Self::TRANSPARENT;
        }

        Self {
            r: linear_to_srgb(pr / pa),
            g: linear_to_srgb(pg / pa),
            b: linear_to_srgb(pb / pa),
            a: sanitize_unit(pa),
        }
    }

    /// Converts this color to premultiplied linear RGBA `[r, g, b, a]` floats.
    #[must_use]
    pub fn to_premultiplied_linear_f32(self) -> [f32; 4] {
        let a = self.a;
        [
            srgb_to_linear(self.r) * a,
            srgb_to_linear(self.g) * a,
            srgb_to_linear(self.b) * a,
            a,
        ]
    }

    /// Converts this color to premultiplied linear IEEE 754 binary16 bit patterns (`Rgba16Float`).
    #[must_use]
    pub fn to_premultiplied_linear_f16_bits(self) -> [u16; 4] {
        premultiplied_linear_f32_to_f16_bits(self.to_premultiplied_linear_f32())
    }

    /// Converts this color to little-endian `Rgba16Float` texel bytes ready for GPU upload.
    #[must_use]
    pub fn to_premultiplied_linear_f16_bytes(self) -> [u8; 8] {
        premultiplied_linear_f32_to_f16_bytes(self.to_premultiplied_linear_f32())
    }
}

/// Sanitizes `v` into `[0.0, 1.0]`, mapping non-finite or negative inputs to `+0.0`
/// and canonicalizing `-0.0` to `+0.0`.
#[inline]
#[must_use]
pub(crate) fn sanitize_unit(v: f32) -> f32 {
    if !v.is_finite() || v <= 0.0 {
        0.0
    } else if v >= 1.0 {
        1.0
    } else {
        v
    }
}

/// Applies the IEC 61966-2-1 sRGB EOTF (sRGB `[0, 1]` to linear light `[0, 1]`).
#[inline]
#[must_use]
pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    let c = sanitize_unit(c);
    if c <= 0.04045 {
        c / 12.92
    } else if c >= 1.0 {
        1.0
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Applies the IEC 61966-2-1 sRGB OETF (linear light `[0, 1]` to sRGB `[0, 1]`).
#[inline]
#[must_use]
pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    let c = sanitize_unit(c);
    if c <= 0.003_130_8 {
        c * 12.92
    } else if c >= 1.0 {
        1.0
    } else {
        sanitize_unit(1.055 * c.powf(1.0 / 2.4) - 0.055)
    }
}

/// Converts an IEEE 754 binary32 (`f32`) to binary16 (`u16`) using round-to-nearest-even.
///
/// Handles signed zeros (`±0.0`), subnormals, normals, rounding overflow into infinity,
/// infinities, and quiet NaNs without external crate dependencies.
#[inline]
#[must_use]
pub(crate) fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    // Infinity or NaN.
    if exp == 0xFF {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            // Preserve sign and top payload bits; set quiet NaN bit (0x0200) so
            // payloads with only low bits never collapse into infinity.
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    // f32 zero or f32 subnormal -> always ±0.0 in f16.
    if exp == 0 {
        return sign;
    }

    let unbiased = exp - 127;

    // Overflow directly to ±infinity (>= 2^16).
    if unbiased > 15 {
        return sign | 0x7C00;
    }

    // Normal f16 range (unbiased exponent in [-14, 15]).
    if unbiased >= -14 {
        let f16_exp = (unbiased + 15) as u32;
        let lsb = (mant >> 13) & 1;
        let rounded = mant + 0x0FFF + lsb;
        // Carry out of the 10-bit mantissa increments f16_exp; if f16_exp was 30,
        // it naturally produces 0x7C00 (±infinity).
        let combined = (f16_exp << 10) + (rounded >> 13);
        return sign | (combined as u16);
    }

    // Subnormal f16 range (unbiased exponent in [-25, -15]).
    // At unbiased == -25, 2^-25 is halfway between 0 and 2^-24: ties round to even (0),
    // while anything strictly larger rounds up to 0x0001.
    if unbiased >= -25 {
        let sig = 0x0080_0000 | mant;
        let shift = (-1 - unbiased) as u32; // in 14..=24
        let half = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = sig & rem_mask;
        let quot = sig >> shift;
        let round_up = rem > half || (rem == half && (quot & 1) != 0);
        // Carry from 0x03FF + 1 produces 0x0400, the exact encoding of min normal (2^-14).
        let f16_bits = (quot + u32::from(round_up)) as u16;
        return sign | f16_bits;
    }

    // Strictly smaller than half of the smallest f16 subnormal -> ±0.0.
    sign
}

/// Encodes premultiplied linear `[r, g, b, a]` floats into four IEEE 754 binary16 bit patterns.
#[inline]
#[must_use]
pub(crate) fn premultiplied_linear_f32_to_f16_bits(rgba: [f32; 4]) -> [u16; 4] {
    [
        f32_to_f16(rgba[0]),
        f32_to_f16(rgba[1]),
        f32_to_f16(rgba[2]),
        f32_to_f16(rgba[3]),
    ]
}

/// Encodes premultiplied linear `[r, g, b, a]` floats into 8 little-endian `Rgba16Float` bytes.
#[inline]
#[must_use]
pub(crate) fn premultiplied_linear_f32_to_f16_bytes(rgba: [f32; 4]) -> [u8; 8] {
    let [r, g, b, a] = premultiplied_linear_f32_to_f16_bits(rgba);
    let r = r.to_le_bytes();
    let g = g.to_le_bytes();
    let b = b.to_le_bytes();
    let a = a.to_le_bytes();
    [r[0], r[1], g[0], g[1], b[0], b[1], a[0], a[1]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_unit_clamps_and_canonicalizes_edge_cases() {
        let neg_zero = sanitize_unit(-0.0);
        assert_eq!(neg_zero, 0.0);
        assert!(neg_zero.is_sign_positive());
        assert_eq!(sanitize_unit(0.0), 0.0);
        assert_eq!(sanitize_unit(0.25), 0.25);
        assert_eq!(sanitize_unit(1.0), 1.0);
        assert_eq!(sanitize_unit(-3.5), 0.0);
        assert_eq!(sanitize_unit(2.5), 1.0);
        assert_eq!(sanitize_unit(f32::NAN), 0.0);
        assert_eq!(sanitize_unit(f32::INFINITY), 0.0);
        assert_eq!(sanitize_unit(f32::NEG_INFINITY), 0.0);
    }

    #[test]
    fn srgb_eotf_and_oetf_roundtrip_and_endpoints() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert_eq!(srgb_to_linear(1.0), 1.0);
        assert_eq!(linear_to_srgb(0.0), 0.0);
        assert_eq!(linear_to_srgb(1.0), 1.0);

        // IEC 61966-2-1 midpoint sanity: sRGB 0.5 is ~0.21404114 linear.
        let mid_lin = srgb_to_linear(0.5);
        assert!((mid_lin - 0.214_041_14).abs() < 1e-5);
        assert!((linear_to_srgb(mid_lin) - 0.5).abs() < 1e-5);

        // Linear segment below 0.04045.
        let dark_lin = srgb_to_linear(0.02);
        assert!((dark_lin - (0.02 / 12.92)).abs() < 1e-7);
        assert!((linear_to_srgb(dark_lin) - 0.02).abs() < 1e-6);

        // Roundtrip every 8-bit sRGB value.
        for byte in 0u8..=255 {
            let s = f32::from(byte) / 255.0;
            let roundtripped = linear_to_srgb(srgb_to_linear(s));
            assert!(
                (roundtripped - s).abs() < 1e-5,
                "sRGB roundtrip failed for {byte}: got {roundtripped}, expected {s}"
            );
        }
    }

    #[test]
    fn f32_to_f16_handles_specials_normals_subnormals_and_rounding() {
        // Signed zeros.
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);

        // Exact normals.
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(2.0), 0x4000);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF); // Max finite f16.

        // Overflow into ±infinity (including rounding overflow at 65520.0).
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(65536.0), 0x7C00);
        assert_eq!(f32_to_f16(-100_000.0), 0xFC00);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);

        // Smallest positive normal: 2^-14.
        let min_normal = 2.0_f32.powi(-14);
        assert_eq!(f32_to_f16(min_normal), 0x0400);

        // Largest subnormal: (1023) * 2^-24.
        let max_subnormal = 1023.0 * 2.0_f32.powi(-24);
        assert_eq!(f32_to_f16(max_subnormal), 0x03FF);

        // Midpoint between max subnormal (0x03FF, odd) and min normal (0x0400, even) rounds to even (0x0400).
        let sub_to_norm_tie = 1023.5 * 2.0_f32.powi(-24);
        assert_eq!(f32_to_f16(sub_to_norm_tie), 0x0400);

        // Smallest subnormal: 2^-24 -> 0x0001.
        let min_subnormal = 2.0_f32.powi(-24);
        assert_eq!(f32_to_f16(min_subnormal), 0x0001);
        assert_eq!(f32_to_f16(-min_subnormal), 0x8001);

        // Exact half of smallest subnormal: 2^-25 ties to even (0x0000).
        let half_min_subnormal = 2.0_f32.powi(-25);
        assert_eq!(f32_to_f16(half_min_subnormal), 0x0000);

        // Strictly above 2^-25 rounds up to 0x0001.
        let above_half = f32::from_bits(half_min_subnormal.to_bits() + 1);
        assert_eq!(f32_to_f16(above_half), 0x0001);

        // Deep underflow preserves sign bit.
        assert_eq!(f32_to_f16(1e-20), 0x0000);
        assert_eq!(f32_to_f16(-1e-20), 0x8000);

        // Normal round-to-nearest-even check:
        // Between 1.0 (0x3C00, even) and 1.0 + 2^-10 (0x3C01, odd): midpoint 1.0 + 2^-11 ties to 0x3C00.
        assert_eq!(f32_to_f16(1.0 + 2.0_f32.powi(-11)), 0x3C00);
        // Between 1.0 + 2^-10 (0x3C01, odd) and 1.0 + 2^-9 (0x3C02, even): midpoint ties to 0x3C02.
        assert_eq!(
            f32_to_f16(1.0 + 2.0_f32.powi(-10) + 2.0_f32.powi(-11)),
            0x3C02
        );

        // NaN produces a quiet NaN (exponent 0x1F, nonzero mantissa).
        let nan_bits = f32_to_f16(f32::NAN);
        assert_eq!(nan_bits & 0x7C00, 0x7C00);
        assert_ne!(nan_bits & 0x03FF, 0);

        // Signaling NaN with only the lowest payload bit still becomes a quiet NaN, never inf.
        let low_payload_nan = f32::from_bits(0x7F80_0001);
        let low_nan_f16 = f32_to_f16(low_payload_nan);
        assert_eq!(low_nan_f16 & 0x7C00, 0x7C00);
        assert_ne!(low_nan_f16 & 0x03FF, 0);
    }

    #[test]
    fn constructors_and_accessors() {
        let hex = Color::from_hex(0x33_66_99);
        assert_eq!(hex, Color::from_rgb8(0x33, 0x66, 0x99));
        assert!(hex.is_opaque());
        assert!(!hex.is_transparent());

        let hex_a = Color::from_hex_alpha(0xFF_80_00_80);
        assert_eq!(hex_a, Color::from_rgba8(0xFF, 0x80, 0x00, 0x80));
        assert!(!hex_a.is_opaque());
        assert!(!hex_a.is_transparent());

        let sanitized = Color::rgba(f32::NAN, -0.0, 2.0, -1.0);
        assert_eq!(sanitized.r(), 0.0);
        assert_eq!(sanitized.g(), 0.0);
        assert!(sanitized.g().is_sign_positive());
        assert_eq!(sanitized.b(), 1.0);
        assert_eq!(sanitized.a(), 0.0);
        assert!(sanitized.is_transparent());

        let half = Color::WHITE.with_alpha(0.5);
        assert_eq!(half.r(), 1.0);
        assert_eq!(half.a(), 0.5);
    }

    #[test]
    fn lerp_interpolates_in_premultiplied_linear_space() {
        // Transparent to white at t=0.5 must stay white (not darkened by transparent black RGB).
        let mid = Color::TRANSPARENT.lerp(Color::WHITE, 0.5);
        assert!((mid.r() - 1.0).abs() < 1e-5);
        assert!((mid.g() - 1.0).abs() < 1e-5);
        assert!((mid.b() - 1.0).abs() < 1e-5);
        assert!((mid.a() - 0.5).abs() < 1e-5);

        // Both transparent -> Color::TRANSPARENT.
        assert_eq!(
            Color::rgb(1.0, 0.0, 0.0)
                .with_alpha(0.0)
                .lerp(Color::TRANSPARENT, 0.5),
            Color::TRANSPARENT
        );

        // Endpoints and malformed t.
        assert_eq!(Color::BLACK.lerp(Color::WHITE, 0.0), Color::BLACK);
        assert_eq!(Color::BLACK.lerp(Color::WHITE, 1.0), Color::WHITE);
        assert_eq!(Color::BLACK.lerp(Color::WHITE, f32::NAN), Color::BLACK);

        // Opaque linear midpoint: linear 0.5 -> sRGB ~0.7353569.
        let gray = Color::BLACK.lerp(Color::WHITE, 0.5);
        assert!((gray.r() - linear_to_srgb(0.5)).abs() < 1e-5);
        assert_eq!(gray.a(), 1.0);
    }

    #[test]
    fn premultiplied_linear_output_and_bytes() {
        let half_white = Color::WHITE.with_alpha(0.5);
        assert_eq!(half_white.to_premultiplied_linear_f32(), [0.5, 0.5, 0.5, 0.5]);
        assert_eq!(
            half_white.to_premultiplied_linear_f16_bits(),
            [0x3800, 0x3800, 0x3800, 0x3800]
        );
        assert_eq!(
            half_white.to_premultiplied_linear_f16_bytes(),
            [0x00, 0x38, 0x00, 0x38, 0x00, 0x38, 0x00, 0x38]
        );

        assert_eq!(
            Color::TRANSPARENT.to_premultiplied_linear_f32(),
            [0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            Color::BLACK.to_premultiplied_linear_f16_bits(),
            [0x0000, 0x0000, 0x0000, 0x3C00]
        );
    }
}
