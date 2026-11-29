//! The hashes of the nodes' properties, cached per node, and the fingerprint of the diagram.

use super::*;

/// The value of an entry of `Compiler::row_hashes` that has to be recomputed. A computed hash
/// that happens to be this value is stored as 1 instead (see `Compiler::row_hash`).
pub(super) const UNKNOWN_HASH: u64 = 0;

impl Compiler {
    /// The hash of the live properties of the node at `position` of `layer`, computed afresh.
    /// Never `UNKNOWN_HASH`.
    pub(super) fn row_hash(&self, layer: usize, position: usize) -> u64 {
        let mut hasher = FxHasher::default();
        for kind in &self.groups {
            group!(kind, |group| group.hash_node(layer, position, &mut hasher));
        }
        match hasher.finish() {
            UNKNOWN_HASH => 1,
            hash => hash,
        }
    }

    /// Computes the row hashes of the active nodes of `layer` that are not known. In debug
    /// builds, also checks that the known ones are still right: a stale hash would hide equal
    /// nodes from `collapse` and changes from `fingerprint`.
    pub(super) fn refresh_row_hashes(&mut self, layer: usize) {
        for index in 0..self.mdd.nodes[layer].len() {
            if !self.mdd.nodes[layer][index].is_active() {
                continue;
            }
            let cached = self.row_hashes[layer][index];
            if cached == UNKNOWN_HASH {
                self.row_hashes[layer][index] = self.row_hash(layer, index);
            } else {
                debug_assert_eq!(
                    cached,
                    self.row_hash(layer, index),
                    "stale row hash at node ({layer}, {index}): a change of its properties did not \
                     reset it"
                );
            }
        }
    }

    /// A hash of the diagram: for each layer, the row hashes of its active nodes, with where their
    /// active child edges lead, combined without regard to their order; the layers are then
    /// combined in order. `refine` uses it to notice that it is going in circles, so a sweep that
    /// only moves an edge must change it: that is progress.
    pub(super) fn fingerprint(&mut self) -> u64 {
        for layer in 0..self.mdd.nodes.len() {
            self.refresh_row_hashes(layer);
        }
        // Nodes are named by their rank among the active nodes of their layer, not by their
        // position: positions depend on when the layer was last compacted, ranks do not.
        let ranks: Vec<Vec<usize>> = self
            .mdd
            .nodes
            .iter()
            .map(|nodes| {
                let mut rank = 0;
                nodes
                    .iter()
                    .map(|node| {
                        let current = rank;
                        rank += usize::from(node.is_active());
                        current
                    })
                    .collect()
            })
            .collect();
        let mut total: u64 = 0;
        for layer in 0..self.mdd.nodes.len() {
            let mut layer_signature: u64 = 0;
            for index in 0..self.mdd.nodes[layer].len() {
                if !self.mdd.nodes[layer][index].is_active() {
                    continue;
                }
                let mut hasher = DefaultHasher::new();
                self.row_hashes[layer][index].hash(&mut hasher);
                ranks[layer][index].hash(&mut hasher);
                for edge in self.mdd.nodes[layer][index].iter_children() {
                    if self.mdd[edge].is_active() {
                        let NodeIndex(child_layer, child_index) = self.mdd[edge].to();
                        self.mdd[edge].assignment().hash(&mut hasher);
                        child_layer.hash(&mut hasher);
                        ranks[child_layer][child_index].hash(&mut hasher);
                    }
                }
                layer_signature ^= hasher.finish();
            }
            total = total
                .wrapping_mul(1_000_000_007)
                .wrapping_add(layer_signature);
        }
        total
    }
}
