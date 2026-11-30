//! One node of an MDD, with the edges that enter and leave it.
//!
//! # Meaning
//!
//! A node of layer `l` is a set of partial assignments of the first `l` variables of the branching
//! order that the compiler could not tell apart. It lists the edges that reach it (parents) and
//! the edges that leave it (children), both as `EdgeIndex`es into the diagram, and carries three
//! flags used by the compiler.
//!
//! # How it works
//!
//! - **Active.** A removed node is only deactivated; the next compaction (`Compiler::clean`,
//!   `Compiler::force_clean` or `Compiler::compact_around`) drops it.
//! - **Relaxed.** A node is relaxed if the paths that reach it do not all lead to the same state
//!   of the constraints, or if one of its parents is relaxed: it may accept paths that no
//!   constraint-consistent node would. The compiler derives it (see `Compiler::update_exactness`)
//!   and never sets it by hand. A diagram without relaxed nodes is exact.
//! - **Property flag.** Set when the top-down or bottom-up properties of the node are out of date
//!   and must be recomputed by the next propagation.
//!
//! Edge lists are unordered and may list deactivated edges: unlinking an edge deactivates it and
//! leaves its entries in place (so unlinking is O(1)); the lists are compacted later by
//! the next compaction. `number_parents` and `number_children` count only the active ones, and every
//! traversal that must see only live edges filters on `is_active` (or runs right after a clean).

use super::*;

/// A decision node of the MDD.
#[derive(Clone)]
pub(crate) struct Node {
    /// Layer containing the node. Its position in the layer is not stored: compactions move
    /// nodes, and the `NodeIndex` that names a node is the only record of where it is.
    layer: usize,
    /// Edges entering the node.
    parents_edges: Vec<EdgeIndex>,
    /// Edges leaving the node.
    children_edges: Vec<EdgeIndex>,
    /// `false` once the node has been removed.
    active: bool,
    /// How many of the listed parent edges are still active. Deactivating an edge through
    /// `Mdd::deactivate_edge` decrements it, so the count stays exact while the deactivated
    /// entries wait in the list for the next compaction to drop them.
    active_parents: u32,
    /// How many of the listed child edges are still active; see `active_parents`.
    active_children: u32,
    /// `true` if the node is not exact: the paths that reach it lead to different states of the
    /// constraints, or one of its parents is relaxed. Set by `Compiler::update_exactness`.
    relaxed: bool,
    /// `true` if the node's properties must be recomputed.
    property_flag: bool,
}

impl Node {
    /// Creates an active node of `layer` without edges.
    pub(crate) fn new(layer: usize, relaxed: bool) -> Self {
        Self {
            layer,
            parents_edges: vec![],
            children_edges: vec![],
            active: true,
            active_parents: 0,
            active_children: 0,
            relaxed,
            property_flag: false,
        }
    }

    /// Number of active child edges.
    pub(crate) fn number_children(&self) -> usize {
        self.active_children as usize
    }

    /// Number of listed child edges, deactivated ones included. Only the compactions and traversals
    /// that filter on `is_active` may look at these.
    pub(crate) fn number_listed_children(&self) -> usize {
        self.children_edges.len()
    }

    /// Lists `edge` as a child edge.
    pub(crate) fn add_child_edge(&mut self, edge: EdgeIndex) {
        self.children_edges.push(edge);
        self.active_children += 1;
    }

    /// The child edge at position `index` of the list.
    pub(crate) fn child_edge_at(&self, index: usize) -> EdgeIndex {
        self.children_edges[index]
    }

    /// All listed child edges, deactivated ones included.
    #[cfg(test)]
    pub(crate) fn child_edges(&self) -> &[EdgeIndex] {
        &self.children_edges
    }

    /// One of the active child edges was deactivated.
    pub(crate) fn lose_child_edge(&mut self) {
        self.active_children -= 1;
    }

    /// Number of active parent edges.
    pub(crate) fn number_parents(&self) -> usize {
        self.active_parents as usize
    }

    /// Number of listed parent edges, deactivated ones included; see `number_listed_children`.
    pub(crate) fn number_listed_parents(&self) -> usize {
        self.parents_edges.len()
    }

    /// Lists `edge` as a parent edge.
    pub(crate) fn add_parent_edge(&mut self, edge: EdgeIndex) {
        self.parents_edges.push(edge);
        self.active_parents += 1;
    }

    /// The parent edge at position `index` of the list.
    pub(crate) fn parent_edge_at(&self, index: usize) -> EdgeIndex {
        self.parents_edges[index]
    }

    /// One of the active parent edges was deactivated.
    pub(crate) fn lose_parent_edge(&mut self) {
        self.active_parents -= 1;
    }

    /// Rewrites the parent list to list exactly `edges`, in that order: they must be the node's
    /// active parent edges. Used by `split_node`, whose deactivated parent edges still wait in the
    /// list (the count is already down to the active ones).
    pub(crate) fn keep_only_parent_edges(&mut self, edges: &[EdgeIndex]) {
        debug_assert!(edges.iter().all(|edge| self.parents_edges.contains(edge)));
        debug_assert_eq!(self.active_parents as usize, edges.len());
        self.parents_edges.clear();
        self.parents_edges.extend_from_slice(edges);
    }

    /// Marks the node as removed. It stays in its layer until the next compaction.
    pub(crate) fn deactivate(&mut self) {
        self.active = false;
    }

    /// `false` once the node has been removed.
    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    /// Iterates over the listed parent edges, deactivated ones included.
    pub(crate) fn iter_parents(&self) -> impl Iterator<Item = EdgeIndex> {
        self.parents_edges.iter().copied()
    }

    /// Iterates over the listed child edges, deactivated ones included.
    pub(crate) fn iter_children(&self) -> impl Iterator<Item = EdgeIndex> {
        self.children_edges.iter().copied()
    }

    /// `true` if the node is not exact; see the `relaxed` field.
    pub(crate) fn is_relaxed(&self) -> bool {
        self.relaxed
    }

    /// Sets whether the node is exact. Only `Compiler::update_exactness` decides it.
    pub(crate) fn set_relaxed(&mut self, relaxed: bool) {
        self.relaxed = relaxed
    }

    /// `true` if the node's properties must be recomputed.
    pub(crate) fn is_property_flag(&self) -> bool {
        self.property_flag
    }

    /// Flags the node's properties as out of date.
    pub(crate) fn set_property_flag(&mut self) {
        self.property_flag = true;
    }

    /// Clears the flag after the properties have been recomputed.
    pub(crate) fn unset_property_flag(&mut self) {
        self.property_flag = false;
    }

    /// Renames the listed edges through `edge_remap`, the per-layer old-to-new edge numbering
    /// built by `Compiler::force_clean`, and drops the edges that are not in it (the removed
    /// ones). The parent edges are in `edges[layer - 1]`, the child edges in `edges[layer]`.
    pub(crate) fn update_edge_indices(&mut self, edge_remap: &[Vec<Option<usize>>]) {
        if !self.parents_edges.is_empty() {
            self.renumber_parent_edges(&edge_remap[self.layer - 1]);
        }
        if !self.children_edges.is_empty() {
            self.renumber_child_edges(&edge_remap[self.layer]);
        }
    }

    /// Renames the parent edges through `remap`, the old-to-new numbering of the edges of the
    /// layer below this node's, and drops those that are not in it.
    pub(crate) fn renumber_parent_edges(&mut self, remap: &[Option<usize>]) {
        Self::renumber_edges(&mut self.parents_edges, self.layer - 1, remap);
    }

    /// Renames the child edges through `remap`, the old-to-new numbering of the edges of this
    /// node's layer, and drops those that are not in it.
    pub(crate) fn renumber_child_edges(&mut self, remap: &[Option<usize>]) {
        Self::renumber_edges(&mut self.children_edges, self.layer, remap);
    }

    /// Rewrites every `EdgeIndex` of `edges` (edges of `layer`) through `remap`, the numbering
    /// of that layer's edges, dropping the entries that were not renumbered.
    fn renumber_edges(edges: &mut Vec<EdgeIndex>, layer: usize, remap: &[Option<usize>]) {
        // Order-preserving, so that the order of the lists (which `split_node` follows) does not
        // depend on when `clean` runs.
        edges.retain_mut(|edge| match remap[edge.position()] {
            Some(new_position) => {
                *edge = EdgeIndex(layer, new_position);
                true
            }
            None => false,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(layer: usize, i: usize) -> EdgeIndex {
        EdgeIndex(layer, i)
    }

    fn node_with(parents: &[EdgeIndex], children: &[EdgeIndex]) -> Node {
        let mut node = Node::new(1, false);
        parents.iter().for_each(|&p| node.add_parent_edge(p));
        children.iter().for_each(|&c| node.add_child_edge(c));
        node
    }

    #[test]
    fn a_new_node_is_active_exact_unflagged_and_has_no_edges() {
        let node = Node::new(3, false);
        assert_eq!(node.layer, 3);
        assert!(node.is_active() && !node.is_relaxed() && !node.is_property_flag());
        assert_eq!((node.number_parents(), node.number_children()), (0, 0));
        assert!(Node::new(0, true).is_relaxed());
    }

    #[test]
    fn a_node_is_72_bytes() {
        // Stored once per node, sometimes millions of times: the documentation of the data
        // structures states this size.
        assert_eq!(std::mem::size_of::<Node>(), 72);
    }

    #[test]
    fn flags_toggle_independently() {
        let mut node = Node::new(1, false);
        node.set_property_flag();
        assert!(node.is_property_flag() && node.is_active() && !node.is_relaxed());
        node.unset_property_flag();
        node.set_relaxed(true);
        node.deactivate();
        assert!(!node.is_property_flag() && !node.is_active() && node.is_relaxed());
    }

    #[test]
    fn edges_are_listed_in_insertion_order_and_readable_three_ways() {
        let node = node_with(&[e(0, 0), e(0, 1)], &[e(1, 4), e(1, 5), e(1, 6)]);
        assert_eq!(node.child_edges(), &[e(1, 4), e(1, 5), e(1, 6)]);
        assert_eq!(node.iter_children().collect::<Vec<_>>(), node.child_edges());
        assert_eq!(node.child_edge_at(1), e(1, 5));
        assert_eq!(
            node.iter_parents().collect::<Vec<_>>(),
            vec![e(0, 0), e(0, 1)]
        );
        assert_eq!(node.parent_edge_at(1), e(0, 1));
    }

    #[test]
    fn listing_edges_counts_them_but_losing_them_does_not_unlist_them() {
        let mut node = node_with(&[e(0, 1), e(0, 2)], &[e(1, 1), e(1, 2), e(1, 3)]);
        assert_eq!((node.number_parents(), node.number_children()), (2, 3));
        assert_eq!(
            (node.number_listed_parents(), node.number_listed_children()),
            (2, 3)
        );
        node.lose_parent_edge();
        node.lose_child_edge();
        node.lose_child_edge();
        assert_eq!((node.number_parents(), node.number_children()), (1, 1));
        // The deactivated edges stay listed until clean drops them.
        assert_eq!(
            (node.number_listed_parents(), node.number_listed_children()),
            (2, 3)
        );
    }

    #[test]
    fn keeping_one_parent_edge_leaves_only_it_listed() {
        let mut node = node_with(&[e(0, 1), e(0, 2), e(0, 3)], &[]);
        node.lose_parent_edge();
        node.lose_parent_edge();
        node.keep_only_parent_edges(&[e(0, 3)]);
        assert_eq!(node.number_parents(), 1);
        assert_eq!(node.iter_parents().collect::<Vec<_>>(), vec![e(0, 3)]);
    }

    #[test]
    fn renumbering_edges_renames_survivors_and_drops_the_others() {
        let mut node = node_with(&[e(0, 0), e(0, 3)], &[e(1, 2), e(1, 5), e(1, 7)]);
        // Edge remap per layer: layer 0 keeps only position 3 (renamed to 0); layer 1 keeps
        // positions 5 and 7 (renamed to 1 and 2).
        let edge_remap = vec![
            vec![None, None, None, Some(0)],
            vec![None, None, None, None, None, Some(1), None, Some(2)],
        ];
        node.update_edge_indices(&edge_remap);
        assert_eq!(node.iter_parents().collect::<Vec<_>>(), vec![e(0, 0)]);
        let mut children = node.child_edges().to_vec();
        children.sort();
        assert_eq!(children, vec![e(1, 1), e(1, 2)]);
    }
}
