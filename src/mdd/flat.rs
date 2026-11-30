//! [`FlatMdd`], the read-only layout of a diagram for the passes that walk it again and again.

use std::ops::Range;

use super::{Mdd, NodeIndex};

/// A read-only copy of a diagram, laid out for the passes that walk it again and again.
///
/// # Meaning
///
/// The weighted count, belief propagation and the loss of the network walk the same diagrams
/// thousands of times without changing them. A [`FlatMdd`] holds what those walks read, and
/// nothing else: the nodes of each layer, and for each node the target and the value of each of
/// its child edges. The compiler keeps its own structure ([`Mdd`]), made to be changed.
///
/// # How it works
///
/// It is the compressed sparse row layout of the edges (Saad, *Iterative Methods for Sparse Linear
/// Systems*, 2003, §3.4). The nodes are numbered from 0, layer after layer, each layer in the
/// order of its positions, so that layer `l` holds the nodes `layer_start[l] ..
/// layer_start[l + 1]`. The child edges are numbered the same way, node after node, so that the
/// children of node `u` are the edges `child_start[u] .. child_start[u + 1]`, and edge `e` goes to
/// position `to[e]` of the next layer with the value `value[e]`.
///
/// A pass over a layer then reads three arrays front to back, instead of following, for each
/// node, its list of edge indices into the edge vector of the layer. The arrays are `u32`, which
/// makes an edge 8 bytes, where the diagram holds an `Edge` struct and its index in a
/// node's list.
///
/// # Design notes
///
/// - **Same order as the diagram.** The nodes keep their positions and each node its order of
///   children, so a pass adds the same numbers in the same order as a pass over the [`Mdd`] would,
///   and computes the same floating-point results.
/// - **Built once, on demand.** [`Mdd::flat`] builds it the first time a pass asks for it and
///   keeps it: a diagram shared through the arena by many constraints is laid out once. The
///   compiler drops it when it changes the diagram (see `Compiler::refine`).
/// - **Only active edges.** It is built from a well-formed diagram (as the passes require): every
///   listed edge is active.
#[derive(Debug, Default)]
pub struct FlatMdd {
    /// The first node of each layer, and the number of nodes at the end: layer `l` holds the nodes
    /// `layer_start[l] .. layer_start[l + 1]`. Empty but for the final 0 if the diagram is
    /// unsatisfiable.
    layer_start: Vec<u32>,
    /// The first child edge of each node, and the number of edges at the end: the children of node
    /// `u` are the edges `child_start[u] .. child_start[u + 1]`.
    child_start: Vec<u32>,
    /// For each edge, the position of its target in the next layer.
    to: Vec<u32>,
    /// For each edge, its value (the index of the value in the domain of the layer's variable).
    value: Vec<u32>,
}

impl FlatMdd {
    /// The layout of `mdd`, which must be well formed (see *Design notes*).
    ///
    /// # Panics
    ///
    /// If the diagram has `u32::MAX` nodes or edges or more.
    pub fn new(mdd: &Mdd) -> Self {
        let number_layers = mdd.number_layers();
        let mut flat = Self::default();
        let number = |count: usize| u32::try_from(count).expect("diagram too large to lay out");
        for layer in 0..number_layers {
            flat.layer_start.push(number(flat.child_start.len()));
            for node in mdd.nodes_in_layer(layer) {
                flat.child_start.push(number(flat.to.len()));
                for edge in mdd[node].iter_children() {
                    let NodeIndex(_, to) = mdd[edge].to();
                    flat.to.push(number(to));
                    flat.value.push(number(mdd[edge].assignment().0));
                }
            }
        }
        flat.layer_start.push(number(flat.child_start.len()));
        flat.child_start.push(number(flat.to.len()));
        flat
    }

    /// Number of layers, the sink's included; 0 for an unsatisfiable diagram.
    #[inline]
    pub fn number_layers(&self) -> usize {
        self.layer_start.len() - 1
    }

    /// Number of nodes, in every layer.
    #[inline]
    pub fn number_nodes(&self) -> usize {
        self.child_start.len() - 1
    }

    /// The nodes of `layer`.
    #[inline]
    pub fn nodes(&self, layer: usize) -> Range<usize> {
        self.layer_start[layer] as usize..self.layer_start[layer + 1] as usize
    }

    /// The child edges of `node`.
    #[inline]
    pub fn children(&self, node: usize) -> Range<usize> {
        self.child_start[node] as usize..self.child_start[node + 1] as usize
    }

    /// The position, in the next layer, of the target of `edge`.
    #[inline]
    pub fn to(&self, edge: usize) -> usize {
        self.to[edge] as usize
    }

    /// The value of `edge`.
    #[inline]
    pub fn value(&self, edge: usize) -> usize {
        self.value[edge] as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::all_different;
    use crate::mdd::Compiler;
    use crate::mdd::heuristics::CompilationHeuristic;
    use crate::modelling::Problem;
    use std::sync::Arc;

    #[test]
    fn the_layout_lists_every_node_and_edge_of_the_diagram_in_order() {
        let mut problem = Problem::default();
        let x = problem.add_variables(4, vec![0, 1, 2, 3]);
        all_different(&mut problem, x);
        let constraints: Vec<_> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::new(problem),
            CompilationHeuristic::default(),
            &constraints,
        );
        compiler.refine(3, usize::MAX);
        let mdd = compiler.into_mdd();
        let flat = FlatMdd::new(&mdd);

        assert_eq!(flat.number_layers(), mdd.number_layers());
        let mut node = 0;
        for layer in 0..mdd.number_layers() {
            assert_eq!(flat.nodes(layer).len(), mdd.number_nodes_in_layer(layer));
            for id in mdd.nodes_in_layer(layer) {
                let listed: Vec<(usize, usize)> = mdd[id]
                    .iter_children()
                    .map(|edge| (mdd[edge].to().position(), mdd[edge].assignment().0))
                    .collect();
                let laid_out: Vec<(usize, usize)> = flat
                    .children(node)
                    .map(|edge| (flat.to(edge), flat.value(edge)))
                    .collect();
                assert_eq!(laid_out, listed, "children of {id:?}");
                node += 1;
            }
        }
        assert_eq!(node, flat.number_nodes());
    }

    #[test]
    fn an_unsatisfiable_diagram_has_no_layer() {
        let mut problem = Problem::default();
        let x = problem.add_variables(3, vec![0, 1]);
        all_different(&mut problem, x);
        let constraints: Vec<_> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::new(problem),
            CompilationHeuristic::default(),
            &constraints,
        );
        compiler.refine(usize::MAX, usize::MAX);
        let flat = FlatMdd::new(compiler.mdd());
        assert_eq!(flat.number_layers(), 0);
        assert_eq!(flat.number_nodes(), 0);
    }
}
