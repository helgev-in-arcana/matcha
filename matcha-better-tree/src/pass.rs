//! Pass results for [StandaloneUi](crate::StandaloneUi) and the application host.

pub(crate) mod input;
pub(crate) mod layout;
pub mod poll;
pub mod render;

use crate::arena::Id as NodeId;
use crate::metrics::Position;
use crate::provide::InheritedScope;
use crate::tree::node::UiNode;

/// An independent visual subtree in window coordinates.
struct LayerRoot {
    node: NodeId,
    anchor: Option<Position>,
    inherited: InheritedScope,
}

fn portal_roots<'a>(
    portal: &'a UiNode,
    anchor: Option<Position>,
    inherited: &'a InheritedScope,
) -> impl Iterator<Item = LayerRoot> + 'a {
    portal
        .body()
        .branch()
        .child_ids()
        .map(move |node| LayerRoot {
            node,
            anchor,
            inherited: inherited.clone(),
        })
}
