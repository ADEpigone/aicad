//! [`Mdd`]: a compiled decision diagram, laid out for the code that reads it.
//!
//! # Meaning
//!
//! An [`Mdd`] is what a [`Compiler`] hands out: the nodes and edges of the diagram, the variable
//! branched on at each layer, and the problem that gives the variables and their values a meaning.
//! It carries nothing that only the compilation needs (the constraints, their properties, the
//! heuristics, the lists of parents), and it does not change. Counting, sampling, weighted
//! counting, belief propagation and the loss of the network read it, most of them thousands of
//! times; the compiler works on its own structure, a [`LayeredMdd`], and makes an [`Mdd`] of it
//! when asked for one.
//!
//! # How it works
//!
//! The edges are stored in compressed sparse row layout (Saad, *Iterative Methods for Sparse
//! Linear Systems*, 2003, §3.4). The nodes are numbered from 0, layer after layer, each layer in
//! the order of its positions, so that layer `l` holds the node ids `layer_start[l] ..
//! layer_start[l + 1]`. The child edges are numbered the same way, node after node, so that the
//! children of node id `u` are the edges `child_start[u] .. child_start[u + 1]`, and edge `e` goes
//! to position `to[e]` of the next layer with the value `value[e]`. A pass over a layer reads
//! these arrays front to back; an edge takes 8 bytes.
//!
//! A diagram has these properties, which the code that reads it relies on:
//!
//! - the layers are numbered from the root's (0) to the sink's, and `number_layers` counts the
//!   sink's layer (one more than the number of variables);
//! - the root is the only node of layer 0 and the sink the only node of the last layer, so they
//!   are always `NodeIndex(0, 0)` and `NodeIndex(last_layer, 0)`;
//! - an unsatisfiable diagram holds nothing: it has no layer at all, and has neither root nor sink;
//! - an edge goes from a layer to the next one.
//!
//! # Design notes
//!
//! - **Same order as the compiler's diagram.** The nodes keep their positions and each node the
//!   order of its children, so a [`NodeIndex`] names the same node in both structures, and a pass
//!   adds the same numbers in the same order as it would over the [`LayeredMdd`].
//! - **Children only.** Every reader walks from a node to its children: the forward pass pushes
//!   along them and the backward pass pulls along them. The lists of parents, which the compiler
//!   needs to split and merge, are not kept.

use std::ops::Range;
use std::sync::Arc;

use num_bigint::BigUint;

use super::*;
use crate::modelling::*;

/// A compiled decision diagram of the solutions of some constraints of a problem. See the
/// [module documentation](crate::mdd) for how to build one, and [`Compiler::into_mdd`].
pub struct Mdd {
    /// The problem whose variables and values the diagram speaks about.
    pub(super) problem: Arc<Problem>,
    /// Variable branched on at each layer.
    pub(super) order: Vec<VariableIndex>,
    /// The first node id of each layer, and the number of nodes at the end: layer `l` holds the
    /// node ids `layer_start[l] .. layer_start[l + 1]`. Only the final 0 if the diagram is
    /// unsatisfiable.
    layer_start: Vec<u32>,
    /// The first child edge of each node id, and the number of edges at the end: the children of
    /// node id `u` are the edges `child_start[u] .. child_start[u + 1]`.
    child_start: Vec<u32>,
    /// For each edge, the position of its target in the next layer.
    to: Vec<u32>,
    /// For each edge, its value (the index of the value in the domain of the layer's variable).
    value: Vec<u32>,
    /// For each node id, whether the node is relaxed: the paths that reach it lead to different
    /// states of the constraints, or one of its parents is relaxed.
    relaxed: Vec<bool>,
}

impl Mdd {
    /// The diagram that `layered` holds, which must be clean: every node and edge it lists is
    /// active (see `Compiler::clean`).
    ///
    /// # Panics
    ///
    /// If the diagram has `u32::MAX` nodes or edges or more.
    pub(crate) fn from_layered(layered: &LayeredMdd) -> Self {
        let number = |count: usize| u32::try_from(count).expect("diagram too large to lay out");
        let mut mdd = Self {
            problem: Arc::clone(&layered.problem),
            order: layered.order.clone(),
            layer_start: Vec::with_capacity(layered.number_layers() + 1),
            child_start: Vec::with_capacity(layered.active_nodes + 1),
            to: Vec::with_capacity(layered.active_edges),
            value: Vec::with_capacity(layered.active_edges),
            relaxed: Vec::with_capacity(layered.active_nodes),
        };
        for layer in 0..layered.number_layers() {
            mdd.layer_start.push(number(mdd.child_start.len()));
            for node in layered.nodes_in_layer(layer) {
                debug_assert!(layered[node].is_active(), "{node:?} is listed but inactive");
                mdd.child_start.push(number(mdd.to.len()));
                mdd.relaxed.push(layered[node].is_relaxed());
                for edge in layered[node].iter_children() {
                    debug_assert!(layered[edge].is_active(), "{edge:?} is listed but inactive");
                    let NodeIndex(to_layer, to) = layered[edge].to();
                    debug_assert_eq!(
                        to_layer,
                        layer + 1,
                        "edge {edge:?} leaves layer {layer} but does not enter layer {}",
                        layer + 1
                    );
                    mdd.to.push(number(to));
                    mdd.value.push(number(layered[edge].assignment().0));
                }
            }
        }
        mdd.layer_start.push(number(mdd.child_start.len()));
        mdd.child_start.push(number(mdd.to.len()));
        mdd
    }

    /// Number of layers, the sink's included; 0 for an unsatisfiable diagram.
    #[inline]
    pub fn number_layers(&self) -> usize {
        self.layer_start.len() - 1
    }

    /// Number of nodes in `layer`.
    pub fn number_nodes_in_layer(&self, layer: usize) -> usize {
        self.node_range(layer).len()
    }

    /// Number of nodes, in every layer.
    pub fn number_nodes(&self) -> usize {
        self.child_start.len() - 1
    }

    /// Number of edges, in every layer.
    pub fn number_edges(&self) -> usize {
        self.to.len()
    }

    /// `true` if the MDD is unsat. An unsat MDD has no layer, no node and no edge.
    pub fn is_unsat(&self) -> bool {
        self.number_layers() == 0
    }

    /// Returns the root of the MDD. Panics if the MDD is unsat.
    pub fn root(&self) -> NodeIndex {
        assert!(!self.is_unsat(), "an unsatisfiable diagram has no root");
        NodeIndex(0, 0)
    }

    /// Returns the sink of the MDD. Panics if the MDD is unsat.
    pub fn sink(&self) -> NodeIndex {
        assert!(!self.is_unsat(), "an unsatisfiable diagram has no sink");
        NodeIndex(self.number_layers() - 1, 0)
    }

    /// Iterates over the nodes of `layer`.
    pub fn nodes_in_layer(&self, layer: usize) -> impl Iterator<Item = NodeIndex> + '_ {
        (0..self.number_nodes_in_layer(layer)).map(move |index| NodeIndex(layer, index))
    }

    /// Checks, in debug builds only, that the first layer and the last layer hold a single node
    /// each, which is what makes the root and the sink `NodeIndex(0, 0)` and
    /// `NodeIndex(last_layer, 0)`. Does nothing for an unsatisfiable diagram.
    pub fn debug_assert_root_and_sink(&self) {
        if self.is_unsat() {
            return;
        }
        let last_layer = self.number_layers() - 1;
        debug_assert_eq!(
            self.number_nodes_in_layer(0),
            1,
            "the root layer must have exactly one node"
        );
        debug_assert_eq!(
            self.number_nodes_in_layer(last_layer),
            1,
            "the sink layer must have exactly one node"
        );
    }

    /// The edges leaving `node`, as the value of each and the node it goes to, in the order of the
    /// diagram.
    pub fn children(&self, node: NodeIndex) -> impl Iterator<Item = (ValueIndex, NodeIndex)> + '_ {
        let next = node.layer() + 1;
        self.edge_range(self.node_id(node)).map(move |edge| {
            (
                ValueIndex(self.value(edge)),
                NodeIndex(next, self.target(edge)),
            )
        })
    }

    /// `true` if `node` is relaxed: the paths that reach it lead to different states of the
    /// constraints, or one of its parents is relaxed. A node that is not relaxed is exact.
    pub fn is_relaxed(&self, node: NodeIndex) -> bool {
        self.relaxed[self.node_id(node)]
    }

    /// `true` if no node is relaxed: the paths are then exactly the solutions of the compiled
    /// constraints. An unsatisfiable diagram is exact. A refinement to `max_width = usize::MAX`
    /// that runs to its end gives an exact diagram; one stopped by a limit (see
    /// [`CompileLimits`]) or by a width usually does not.
    pub fn is_exact(&self) -> bool {
        !self.relaxed.contains(&true)
    }

    /// Number of variables branched on, which is the number of layers but the sink's.
    pub fn number_decisions(&self) -> usize {
        self.order.len()
    }

    /// The variable branched on at `layer`. Panics if `layer` is the sink's layer or beyond, or if
    /// the diagram is unsatisfiable (it then has no layers).
    pub fn decision_at_layer(&self, layer: usize) -> VariableIndex {
        self.order[layer]
    }

    /// The problem this diagram was compiled from.
    pub fn problem(&self) -> &Problem {
        &self.problem
    }

    /// Counts the number of root-to-sink paths (i.e. encoded assignments) of the diagram, which is
    /// the number of solutions if the diagram is exact and an upper bound if it is relaxed.
    ///
    /// It is a dynamic program over the layers: the sink counts 1 and a node counts the sum of the
    /// counts of its children, computed from the sink up to the root. Runs in O(nodes + edges).
    /// Returns 0 for an unsatisfiable diagram.
    pub fn count_solutions(&self) -> BigUint {
        if self.is_unsat() {
            return BigUint::from(0u32);
        }
        let last_layer = self.number_layers() - 1;
        // `counts[id]` for the node ids of the layers below the one being counted.
        let mut counts = vec![BigUint::from(0u32); self.number_nodes()];
        counts[self.node_range(last_layer).start] = BigUint::from(1u32);
        for layer in (0..last_layer).rev() {
            let next = self.node_range(layer + 1).start;
            for id in self.node_range(layer) {
                let mut total = BigUint::from(0u32);
                for edge in self.edge_range(id) {
                    total += &counts[next + self.target(edge)];
                }
                counts[id] = total;
            }
        }
        counts.swap_remove(0)
    }

    /// Reads one solution off the diagram: the value index chosen at each layer (but the sink's)
    /// along a path whose nodes are all exact, i.e. not relaxed, or `None` if there is no such
    /// path.
    ///
    /// The layers are visited from the sink up. A node can *continue* if it is exact and has a
    /// child edge into the sink or into a node that can continue; the first such edge is kept as
    /// the node's way on. This is one active path per node: a node with no exact way down is
    /// dropped, and so are the paths that reach it. The root can continue exactly when an exact
    /// path exists, and following the kept edges from it reads the path. It runs in
    /// O(nodes + edges) and needs no backtracking.
    ///
    /// A path of exact nodes is a solution of the compiled constraints, since none of its nodes is
    /// the result of a lossy merge.
    pub fn exact_path(&self) -> Option<Vec<ValueIndex>> {
        if self.is_unsat() {
            return None;
        }
        let sink_layer = self.number_layers() - 1;
        // `way_on[id]` is the child edge that the node continues by, if it can.
        let mut way_on: Vec<Option<usize>> = vec![None; self.number_nodes()];
        for layer in (0..sink_layer).rev() {
            let next = self.node_range(layer + 1).start;
            for id in self.node_range(layer) {
                if self.relaxed[id] {
                    continue;
                }
                way_on[id] = self.edge_range(id).find(|&edge| {
                    layer + 1 == sink_layer || way_on[next + self.target(edge)].is_some()
                });
            }
        }
        let mut path = Vec::with_capacity(sink_layer);
        let mut id = 0;
        for layer in 0..sink_layer {
            let edge = way_on[id]?;
            path.push(ValueIndex(self.value(edge)));
            id = self.node_range(layer + 1).start + self.target(edge);
        }
        Some(path)
    }

    /// The node ids of `layer`.
    #[inline]
    pub(crate) fn node_range(&self, layer: usize) -> Range<usize> {
        self.layer_start[layer] as usize..self.layer_start[layer + 1] as usize
    }

    /// The id of `node`.
    #[inline]
    pub(crate) fn node_id(&self, node: NodeIndex) -> usize {
        self.layer_start[node.layer()] as usize + node.position()
    }

    /// The child edges of the node of id `id`.
    #[inline]
    pub(crate) fn edge_range(&self, id: usize) -> Range<usize> {
        self.child_start[id] as usize..self.child_start[id + 1] as usize
    }

    /// The position, in the next layer, of the target of `edge`.
    #[inline]
    pub(crate) fn target(&self, edge: usize) -> usize {
        self.to[edge] as usize
    }

    /// The value of `edge`.
    #[inline]
    pub(crate) fn value(&self, edge: usize) -> usize {
        self.value[edge] as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::all_different;
    use crate::mdd::Compiler;
    use crate::mdd::heuristics::CompilationHeuristic;
    use crate::mdd::layered::tests::{fork, structure_with_roots};
    use crate::mdd::{LayeredMdd, Node};
    use crate::modelling::Problem;
    use std::sync::Arc;

    /// A compiled all-different of three variables over `{0, 1, 2}`, or over `{0}` if `unsat`.
    fn compiled(unsat: bool) -> Mdd {
        let domain = if unsat { vec![0] } else { vec![0, 1, 2] };
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, domain);
        let c = all_different(&mut problem, vars);
        let mut compiler = Compiler::new(Arc::new(problem), CompilationHeuristic::default(), &[c]);
        compiler.refine(usize::MAX, usize::MAX);
        compiler.into_mdd()
    }

    /// The diagram of [`fork`]: see there.
    fn read_fork(relaxed: [[bool; 2]; 2]) -> Mdd {
        Mdd::from_layered(&fork(relaxed))
    }

    fn compiler(domain: Vec<isize>, width: usize) -> Compiler {
        let mut problem = Problem::default();
        let x = problem.add_variables(4, domain);
        all_different(&mut problem, x);
        let constraints: Vec<_> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::new(problem),
            CompilationHeuristic::default(),
            &constraints,
        );
        compiler.refine(width, usize::MAX);
        compiler
    }

    #[test]
    fn the_diagram_lists_every_node_and_edge_of_the_compiler_in_order() {
        let compiler = compiler(vec![0, 1, 2, 3], 3);
        let layered = compiler.layered();
        let mdd = Mdd::from_layered(layered);

        assert_eq!(mdd.number_layers(), layered.number_layers());
        assert_eq!(mdd.number_decisions(), layered.number_decisions());
        for layer in 0..layered.number_layers() {
            assert_eq!(
                mdd.number_nodes_in_layer(layer),
                layered.number_nodes_in_layer(layer)
            );
            for node in layered.nodes_in_layer(layer) {
                let listed: Vec<(ValueIndex, NodeIndex)> = layered[node]
                    .iter_children()
                    .map(|edge| (layered[edge].assignment(), layered[edge].to()))
                    .collect();
                assert_eq!(mdd.children(node).collect::<Vec<_>>(), listed, "{node:?}");
                assert_eq!(mdd.is_relaxed(node), layered[node].is_relaxed());
            }
        }
        let edges: usize = (0..layered.number_layers() - 1)
            .map(|layer| layered.edges[layer].len())
            .sum();
        assert_eq!(mdd.number_edges(), edges);
    }

    #[test]
    fn an_unsatisfiable_diagram_has_no_layer() {
        let mdd = compiler(vec![0, 1], usize::MAX).into_mdd();
        assert!(mdd.is_unsat());
        assert_eq!(mdd.number_layers(), 0);
        assert_eq!(mdd.number_nodes(), 0);
        assert_eq!(mdd.number_edges(), 0);
        assert_eq!(mdd.count_solutions().to_string(), "0");
        assert_eq!(mdd.exact_path(), None);
    }

    #[test]
    fn the_first_layer_holds_the_root_and_the_last_the_sink() {
        let mdd = compiled(false);
        assert_eq!(mdd.root(), NodeIndex(0, 0));
        assert_eq!(mdd.number_layers(), 4);
        assert_eq!(mdd.sink().layer(), mdd.number_layers() - 1);
        assert_eq!(mdd.number_nodes_in_layer(0), 1);
        assert_eq!(mdd.number_nodes_in_layer(3), 1);
        assert!(!mdd.is_unsat());
    }

    #[test]
    fn the_order_names_each_variable_once() {
        let mdd = compiled(false);
        let mut seen: Vec<_> = (0..mdd.number_decisions())
            .map(|l| *mdd.decision_at_layer(l))
            .collect();
        seen.sort();
        assert_eq!(seen, vec![0, 1, 2]);
    }

    #[test]
    fn an_unsatisfiable_diagram_holds_nothing() {
        let mdd = compiled(true);
        assert!(mdd.is_unsat());
        assert_eq!(mdd.number_layers(), 0);
        assert_eq!(mdd.count_solutions().to_string(), "0");
        assert_eq!(mdd.exact_path(), None);
        mdd.debug_assert_root_and_sink();
    }

    #[test]
    #[should_panic(expected = "an unsatisfiable diagram has no root")]
    fn an_unsatisfiable_diagram_has_no_root() {
        compiled(true).root();
    }

    #[test]
    #[should_panic(expected = "an unsatisfiable diagram has no sink")]
    fn an_unsatisfiable_diagram_has_no_sink() {
        compiled(true).sink();
    }

    #[test]
    fn the_solutions_are_counted_and_an_exact_one_is_read_off() {
        let mdd = compiled(false);
        assert_eq!(mdd.count_solutions().to_string(), "6");
        let path = mdd.exact_path().expect("the diagram is exact");
        assert_eq!(path.len(), 3);
        // The values of a permutation of three values are all different.
        let mut values: Vec<usize> = path.iter().map(|value| value.0).collect();
        values.sort();
        assert_eq!(values, vec![0, 1, 2]);
    }

    #[test]
    fn a_single_root_and_sink_pass_the_check() {
        Mdd::from_layered(&structure_with_roots(1)).debug_assert_root_and_sink();
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the root layer must have exactly one node")]
    fn two_roots_fail_the_check() {
        Mdd::from_layered(&structure_with_roots(2)).debug_assert_root_and_sink();
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the sink layer must have exactly one node")]
    fn two_sinks_fail_the_check() {
        let mut structure = structure_with_roots(1);
        structure.nodes[1].push(Node::new(1, true));
        Mdd::from_layered(&structure).debug_assert_root_and_sink();
    }

    #[test]
    fn an_exact_path_is_found_even_when_the_first_branch_is_a_dead_end() {
        // Z is relaxed, so the branch through C (the first parent of the sink) is a dead end; the
        // path through W and E is exact.
        let structure = read_fork([[true, false], [false, false]]);
        assert_eq!(
            structure.exact_path(),
            Some(vec![ValueIndex(1), ValueIndex(0), ValueIndex(1)])
        );
    }

    #[test]
    fn the_first_exact_path_is_the_one_returned() {
        let structure = read_fork([[false, false], [false, false]]);
        assert_eq!(
            structure.exact_path(),
            Some(vec![ValueIndex(0), ValueIndex(0), ValueIndex(0)])
        );
    }

    #[test]
    fn there_is_no_exact_path_when_every_branch_crosses_a_relaxed_node() {
        assert_eq!(read_fork([[true, false], [false, true]]).exact_path(), None);
        assert_eq!(read_fork([[true, true], [false, false]]).exact_path(), None);
        assert_eq!(read_fork([[false, false], [true, true]]).exact_path(), None);
    }

    #[test]
    fn a_diagram_without_variables_has_the_empty_path() {
        let structure = Mdd::from_layered(&LayeredMdd::from_parts(
            vec![vec![Node::new(0, false)]],
            vec![],
        ));
        assert_eq!(structure.exact_path(), Some(vec![]));
    }
}
