//! Shared input for the headers of tabs and accordion sections.
use matcha_window::event::device_event::{Key, NamedKey};

use crate::metrics::Axis;

/// Movement wraps across enabled headers, including the current one
/// when all the other headers are disabled.
pub(super) fn navigation_target(
    key: &Key,
    axis: Axis,
    current: usize,
    len: usize,
    enabled: impl Fn(usize) -> bool,
) -> Option<usize> {
    let Key::Named(key) = key else {
        return None;
    };
    let start = current.min(len.checked_sub(1)?);
    match (axis, *key) {
        (_, NamedKey::Home) => (0..len).find(|&i| enabled(i)),
        (_, NamedKey::End) => (0..len).rfind(|&i| enabled(i)),
        (Axis::Horizontal, NamedKey::ArrowRight) | (Axis::Vertical, NamedKey::ArrowDown) => {
            (start + 1..len).chain(0..=start).find(|&i| enabled(i))
        }
        (Axis::Horizontal, NamedKey::ArrowLeft) | (Axis::Vertical, NamedKey::ArrowUp) => (0..start)
            .rev()
            .chain((start..len).rev())
            .find(|&i| enabled(i)),
        _ => None,
    }
}
