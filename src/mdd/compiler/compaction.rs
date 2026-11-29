//! Dropping the deactivated nodes and edges: the numbering they go through, and when it runs.

use super::*;

/// `clean` compacts once the stale nodes or edges exceed 1/2 of the active ones. A pressure
/// threshold, as the decision-diagram packages use (CUDD collects only past a dead fraction of
/// its node table): the cost of a collection must buy a proportional reduction of the walks that
/// pay for the stale entries. Tuned on the gcol instances: 1/2 beat 1/4 and 1/8 there.
pub(super) const CLEAN_FRACTION: usize = 2;

/// The numbering that a compaction gives the `len` elements of a vector: the elements for
/// which `keep` holds get the positions 0, 1, ... in their order, the others none. Returns it
/// with the number of elements kept.
pub(super) fn numbering(len: usize, keep: impl Fn(usize) -> bool) -> (Vec<Option<usize>>, usize) {
    let mut kept = 0;
    let remap = (0..len)
        .map(|index| {
            keep(index).then(|| {
                kept += 1;
                kept - 1
            })
        })
        .collect();
    (remap, kept)
}

/// Compacts `items`, made of blocks of `width` elements (one per node or edge), as `remap`
/// says (see [`numbering`]): the block at `index` moves to `remap[index]`, the blocks without a
/// position are dropped, and `kept` remain. Every vector of a layer (its nodes, the property
/// rows of each group, the row hashes) goes through this with the same numbering, which is what
/// keeps them aligned.
pub(super) fn apply_numbering<T>(
    items: &mut Vec<T>,
    remap: &[Option<usize>],
    kept: usize,
    width: usize,
) {
    for (index, target) in remap.iter().enumerate() {
        if let Some(new_index) = *target
            && new_index != index
        {
            // `new_index < index`: the block moves forward over one already moved away.
            for offset in 0..width {
                items.swap(new_index * width + offset, index * width + offset);
            }
        }
    }
    items.truncate(kept * width);
}

impl Compiler {
    /// Compacts `layer`, a layer between the root and the sink, and the edges on both sides of it:
    /// drops its inactive nodes and the inactive edges that enter or leave it, renumbers the
    /// survivors keeping their order, and releases the spare capacity of the vectors involved.
    ///
    /// `refine` calls it on the layer it just split and merged. A split pushes one new node per
    /// class of parent edges, up to the width times the domain size, into the layer, and one row
    /// per new node into the layer's vectors of every group; the merges bring the layer back to
    /// the width, but truncating a vector keeps its capacity. Without this, every vector would
    /// keep the capacity of the largest split its layer ever saw, a multiple of the live width.
    /// See "Cleaning" in the module documentation.
    ///
    /// Only the two edge layers incident to `layer` are touched, so the nodes that list their
    /// edges are those of `layer` and of the layers just above and below it; the renumbering is
    /// local to them. The order of nodes and edges is kept, so the compiled diagram does not
    /// depend on when this runs.
    pub(super) fn compact_around(&mut self, layer: usize) {
        debug_assert!(layer >= 1 && layer + 1 < self.mdd.nodes.len());
        let (node_remap, removed_nodes) = self.compact_node_layer(layer);
        self.mdd.stale_nodes -= removed_nodes;
        // The edges entering the layer and leaving it. Active edges have active endpoints, so
        // they all have a new position to point at.
        let (entering, removed_entering) = self.compact_edge_layer(layer - 1);
        let (leaving, removed_leaving) = self.compact_edge_layer(layer);
        self.mdd.stale_edges -= removed_entering + removed_leaving;
        if removed_nodes > 0 {
            for edge in &mut self.mdd.edges[layer - 1] {
                edge.renumber_to(&node_remap);
            }
            for edge in &mut self.mdd.edges[layer] {
                edge.renumber_from(&node_remap);
            }
        }
        if removed_entering + removed_leaving > 0 {
            for node in &mut self.mdd.nodes[layer - 1] {
                node.renumber_child_edges(&entering);
            }
            for node in &mut self.mdd.nodes[layer] {
                node.renumber_parent_edges(&entering);
                node.renumber_child_edges(&leaving);
            }
            for node in &mut self.mdd.nodes[layer + 1] {
                node.renumber_parent_edges(&leaving);
            }
        }
        // Release what the split reserved: once a vector holds less than a quarter of its
        // capacity, move it to a fresh allocation of its length (the next split of the layer
        // grows it again in a few doublings). Not `shrink_to`: the allocator shrinks in place and
        // leaves the tail as a hole smaller than what the next split asks for, and the memory
        // keeps growing anyway (1.4 GB instead of 250 MB on gcol100 at width 10).
        // `unit` is the smallest amount worth keeping: one element, or one row of properties.
        fn release<T>(vector: &mut Vec<T>, unit: usize) {
            if vector.capacity() > 4 * vector.len().max(4 * unit) {
                let mut fresh = Vec::with_capacity(vector.len());
                fresh.append(vector);
                *vector = fresh;
            }
        }
        release(&mut self.mdd.nodes[layer], 1);
        release(&mut self.mdd.edges[layer - 1], 1);
        release(&mut self.mdd.edges[layer], 1);
        for kind in &mut self.groups {
            group!(mut kind, |group| group.release_layer(layer, release));
        }
    }

    /// Drops the inactive nodes of `layer`, with their property rows and row hashes, keeping the
    /// order of the others. Returns the old-to-new numbering of the nodes and how many were
    /// dropped; the indices stored in the edges are left to the caller.
    pub(super) fn compact_node_layer(&mut self, layer: usize) -> (Vec<Option<usize>>, usize) {
        let nodes = &self.mdd.nodes[layer];
        let (remap, kept) = numbering(nodes.len(), |index| nodes[index].is_active());
        let removed = remap.len() - kept;
        if removed > 0 {
            apply_numbering(&mut self.mdd.nodes[layer], &remap, kept, 1);
            apply_numbering(&mut self.row_hashes[layer], &remap, kept, 1);
            for kind in &mut self.groups {
                group!(mut kind, |group| group.compact_layer(layer, &remap, kept));
            }
        }
        (remap, removed)
    }

    /// Drops the inactive edges of `layer`, keeping the order of the others. Returns the
    /// old-to-new numbering of the edges and how many were dropped; the indices stored in the
    /// nodes are left to the caller.
    pub(super) fn compact_edge_layer(&mut self, layer: usize) -> (Vec<Option<usize>>, usize) {
        let edges = &self.mdd.edges[layer];
        let (remap, kept) = numbering(edges.len(), |index| edges[index].is_active());
        let removed = remap.len() - kept;
        if removed > 0 {
            apply_numbering(&mut self.mdd.edges[layer], &remap, kept, 1);
        }
        (remap, removed)
    }

    /// Drops the inactive nodes and edges and renumbers the others, keeping their order, in every
    /// vector (nodes, edges, properties), and rewrites the indices stored in the nodes and edges.
    /// The root and the sink are kept even if inactive. See the module documentation.
    ///
    /// The renumbering is a full pass over the diagram, so it only pays for itself when enough
    /// has accumulated: `clean` compacts only when the stale nodes or edges exceed
    /// [`CLEAN_FRACTION`] of the active ones, and does nothing otherwise. The call sites that
    /// hand a diagram to its readers use [`Compiler::force_clean`], which always compacts.
    ///
    /// Renumbering is layer-local and dense (survivors keep their relative order), so the
    /// old-to-new positions are held as a vector of optional positions per layer rather than a
    /// hash map: one indexed read per rewritten index instead of a hashed lookup.
    pub(super) fn clean(&mut self) {
        // Everything skips the stale entries, so leaving them in place costs walks, not
        // correctness; collect once they are a sizeable part of the diagram.
        if self.mdd.stale_edges * CLEAN_FRACTION <= self.mdd.active_edges
            && self.mdd.stale_nodes * CLEAN_FRACTION <= self.mdd.active_nodes
        {
            return;
        }
        self.force_clean();
    }

    /// [`Compiler::clean`], without the threshold: for the points where a diagram is handed to
    /// readers that walk the listed nodes and edges (`Compiler::new`, the end of `refine`).
    pub(super) fn force_clean(&mut self) {
        let last = self.mdd.nodes.len() - 1;
        // The root and the sink stay where they are, alone in their layers.
        let node_remap: Vec<Vec<Option<usize>>> = (0..=last)
            .map(|layer| {
                if layer == 0 || layer == last {
                    vec![Some(0)]
                } else {
                    self.compact_node_layer(layer).0
                }
            })
            .collect();
        let edge_remap: Vec<Vec<Option<usize>>> = (0..last)
            .map(|layer| self.compact_edge_layer(layer).0)
            .collect();
        for layer in 0..=last {
            for node in &mut self.mdd.nodes[layer] {
                node.update_edge_indices(&edge_remap);
            }
            if layer > 0 {
                for edge in &mut self.mdd.edges[layer - 1] {
                    edge.update_node_indices(&node_remap);
                }
            }
        }
        self.mdd.active_nodes = self.mdd.nodes.iter().map(Vec::len).sum();
        self.mdd.stale_nodes = 0;
        self.mdd.active_edges = self.mdd.edges.iter().map(Vec::len).sum();
        self.mdd.stale_edges = 0;
    }
}
