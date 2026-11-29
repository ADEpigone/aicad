//! The consistency check of the compiler's structures, run in debug builds.

use super::*;

impl Compiler {
    /// Panics, with what is wrong, unless the diagram and the compiler's tables are consistent.
    /// It reads everything, so it runs only in debug builds, where `Compiler::new` and
    /// [`Compiler::refine`] call it before they return. Decision-diagram packages ship such a
    /// checker for the same reason (CUDD's `Cudd_DebugCheck`): an inconsistency caught where it
    /// appears is much cheaper to fix than the wrong diagram it leads to later.
    ///
    /// It checks a diagram as it is handed over, compacted: every node and edge listed is active,
    /// so the checks below are exact.
    ///
    /// - The root and the sink are alone in their layers, and every other node has a parent and
    ///   a child: every node is on a path from the root to the sink.
    /// - Each edge goes from a node of its layer to a node of the next one, and is listed once by
    ///   each of its endpoints; each listed edge names its node as an endpoint.
    /// - The active counts of the nodes and of the diagram match what is listed.
    /// - Each group holds one row of properties per node, and `row_hashes` one hash per node,
    ///   right if it is known.
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn check_invariants(&self) {
        let mdd = &self.mdd;
        if mdd.is_unsat() {
            assert!(
                mdd.edges.is_empty() && self.row_hashes.is_empty(),
                "unsat but not cleared"
            );
            return;
        }
        let last = mdd.nodes.len() - 1;
        assert_eq!(
            mdd.edges.len(),
            last,
            "one layer of edges between two layers of nodes"
        );
        assert_eq!(
            (mdd.nodes[0].len(), mdd.nodes[last].len()),
            (1, 1),
            "root or sink not alone"
        );
        let mut nodes = 0;
        for layer in 0..=last {
            for position in 0..mdd.nodes[layer].len() {
                let id = NodeIndex(layer, position);
                let node = &mdd[id];
                assert!(node.is_active(), "{id:?} is listed but inactive");
                assert_eq!(
                    node.number_parents(),
                    node.number_listed_parents(),
                    "{id:?}: parent count"
                );
                assert_eq!(
                    node.number_children(),
                    node.number_listed_children(),
                    "{id:?}: child count"
                );
                assert!(
                    layer == 0 || node.number_parents() > 0,
                    "{id:?} has no parent"
                );
                assert!(
                    layer == last || node.number_children() > 0,
                    "{id:?} has no child"
                );
                for edge in node.iter_parents() {
                    assert_eq!(
                        mdd[edge].to(),
                        id,
                        "{id:?} lists the parent edge {edge:?}, which does not enter it"
                    );
                }
                for edge in node.iter_children() {
                    assert_eq!(
                        mdd[edge].from(),
                        id,
                        "{id:?} lists the child edge {edge:?}, which does not leave it"
                    );
                }
                nodes += 1;
            }
        }
        let mut edges = 0;
        for layer in 0..last {
            for position in 0..mdd.edges[layer].len() {
                let id = EdgeIndex(layer, position);
                let edge = &mdd[id];
                assert!(edge.is_active(), "{id:?} is listed but inactive");
                let (from, to) = (edge.from(), edge.to());
                assert_eq!(
                    (from.layer(), to.layer()),
                    (layer, layer + 1),
                    "{id:?} does not join layer {layer} to the next"
                );
                let listed =
                    |list: &mut dyn Iterator<Item = EdgeIndex>| list.filter(|&e| e == id).count();
                assert_eq!(
                    listed(&mut mdd[from].iter_children()),
                    1,
                    "{id:?} is not listed once by its source"
                );
                assert_eq!(
                    listed(&mut mdd[to].iter_parents()),
                    1,
                    "{id:?} is not listed once by its target"
                );
                edges += 1;
            }
        }
        assert_eq!(
            (mdd.active_nodes, mdd.stale_nodes),
            (nodes, 0),
            "node counters"
        );
        assert_eq!(
            (mdd.active_edges, mdd.stale_edges),
            (edges, 0),
            "edge counters"
        );
        assert_eq!(
            self.row_hashes.len(),
            mdd.nodes.len(),
            "row hashes: one vector per layer"
        );
        for layer in 0..=last {
            let width = mdd.nodes[layer].len();
            for kind in &self.groups {
                group!(kind, |group| group.check_rows(layer, width));
            }
            assert_eq!(
                self.row_hashes[layer].len(),
                width,
                "layer {layer}: one row hash per node"
            );
            for position in 0..width {
                let hash = self.row_hashes[layer][position];
                assert!(
                    hash == UNKNOWN_HASH || hash == self.row_hash(layer, position),
                    "stale row hash at node ({layer}, {position})"
                );
            }
        }
    }
}
