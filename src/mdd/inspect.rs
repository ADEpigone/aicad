//! Ways to look at an `Mdd` in terms of its problem: solutions, Graphviz, a text dump, memory.
//!
//! # Meaning
//!
//! The methods of this module read a diagram and translate it with the variables and values of the
//! problem it was compiled from, which the diagram alone does not tell. None of them
//! changes the diagram.
//!
//! # Design notes
//!
//! - **Printing goes through the caller.** `as_graphviz` returns the text and `to_file` writes it
//!   where asked; the memory report goes through `log`, so that the caller chooses what is shown.

use super::memory::MemoryReport;
use super::*;
use crate::modelling::{ValueIndex, VariableIndex};

use std::fs;

impl Mdd {
    /// Reads one solution off the diagram, or `None` if the diagram has no path of exact nodes (in
    /// particular if it is unsatisfiable). A relaxed diagram can hold solutions that this does
    /// not find: see [`Mdd::exact_path`], which finds a path whenever there is one.
    ///
    /// The solution is given as in [`Mdd::solution_from_path`]: the values, and the variables
    /// they are the values of.
    pub fn get_solution(&self) -> Option<(Vec<isize>, Vec<VariableIndex>)> {
        Some(self.solution_from_path(&self.exact_path()?))
    }

    /// The assignment that a path of the diagram stands for, given as the value index taken at
    /// each layer (as returned by [`Mdd::exact_path`] or `sampling::sample_solution`). It is
    /// returned as the values taken and the variables they are the values of, both in the
    /// branching order of the diagram: the first value is the one of the variable of the first
    /// layer. A diagram compiled from constraints that do not cover every variable of the
    /// problem holds only the variables in their scope, and its branching order is not the order
    /// the variables were declared in, so the variables are returned too.
    ///
    /// Panics if `path` is not as long as the number of variables branched on.
    pub fn solution_from_path(&self, path: &[ValueIndex]) -> (Vec<isize>, Vec<VariableIndex>) {
        assert_eq!(
            path.len(),
            self.order.len(),
            "a path needs a value for each of the {} variables of the diagram",
            self.order.len()
        );
        path.iter()
            .zip(&self.order)
            .map(|(&value, &variable)| (self.problem[variable].value(value), variable))
            .unzip()
    }

    /// True if the diagram has a path from the root to the sink for `assignment`, which is given
    /// as [`Problem::is_solution`](crate::modelling::Problem::is_solution) takes it: one value per
    /// variable of the problem, in the order the variables were declared. Only the variables
    /// branched on are read: the others have no layer and are free in the diagram.
    ///
    /// An exact diagram accepts exactly the assignments that satisfy the constraints it was
    /// compiled from; a relaxed one accepts all of them, and possibly others. An unsatisfiable
    /// diagram accepts nothing, and neither does any diagram when a value read is not in the
    /// domain of its variable.
    ///
    /// It follows the edges labelled by the assignment from the root, one layer at a time, and
    /// keeps every node reached (a set, not a single node, so that it does not rely on a node
    /// having at most one edge per value). It runs in O(nodes + edges) at worst.
    ///
    /// Panics if `assignment` does not have one value per variable of the problem.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use aicad::constraints::not_equals;
    /// use aicad::mdd::Compiler;
    /// use aicad::mdd::heuristics::CompilationHeuristic;
    /// use aicad::modelling::Problem;
    ///
    /// let mut problem = Problem::default();
    /// let x = problem.add_variables(2, vec![0, 1]);
    /// not_equals(&mut problem, x[0], x[1]);
    /// let constraints: Vec<_> = problem.iter_constraints().collect();
    /// let problem = Arc::new(problem);
    /// let mut compiler = Compiler::new(problem, CompilationHeuristic::default(), &constraints);
    /// compiler.refine(usize::MAX, usize::MAX);
    /// assert!(compiler.mdd().accepts(&[0, 1]));
    /// assert!(!compiler.mdd().accepts(&[1, 1]));
    /// assert!(!compiler.mdd().accepts(&[0, 7]));
    /// ```
    pub fn accepts(&self, assignment: &[isize]) -> bool {
        assert_eq!(
            assignment.len(),
            self.problem.number_variables(),
            "an assignment needs a value for each of the {} variables of the problem",
            self.problem.number_variables()
        );
        if self.is_unsat() {
            return false;
        }
        let mut reached = vec![self.root()];
        for (layer, &variable) in self.order.iter().enumerate() {
            let value = assignment[variable.0];
            let Some(value) = self.problem[variable]
                .iter_domain()
                .position(|v| v == value)
            else {
                return false;
            };
            let mut seen = vec![false; self.number_nodes_in_layer(layer + 1)];
            let mut next = vec![];
            for &node in &reached {
                for (edge_value, to) in self.children(node) {
                    if edge_value.0 == value && !seen[to.position()] {
                        seen[to.position()] = true;
                        next.push(to);
                    }
                }
            }
            if next.is_empty() {
                return false;
            }
            reached = next;
        }
        true
    }

    /// The diagram in Graphviz's DOT format: one point per node, one labelled edge per value.
    pub fn as_graphviz(&self) -> String {
        let mut out = String::new();
        out.push_str("digraph {\nrankdir=TD;\ntranksep = 3;\n\n");

        let mut subgraph = String::new();
        subgraph.push_str("subgraph mdd {\n");
        let mut layer_labels = String::new();
        layer_labels.push_str("subgraph labels {\n");

        for (layer, variable) in self.order.iter().copied().enumerate() {
            layer_labels.push_str(&format!(
                "\tL{} [shape=plaintext, label=\"x{}\"];\n",
                layer, variable.0
            ));
        }

        for layer in 0..self.number_layers() {
            for index in 0..self.number_nodes_in_layer(layer) {
                let id = format!(
                    "{{rank=same; N{}_{} [shape=point,width=0.05] L{}}}",
                    layer, index, layer
                );
                subgraph.push_str(&format!("\t{id};\n"));
            }
        }

        for layer in 0..self.number_layers().saturating_sub(1) {
            let variable = self.order[layer];
            for from in self.nodes_in_layer(layer) {
                for (value, to) in self.children(from) {
                    let assignment = self.problem[variable].value(value);
                    subgraph.push_str(&format!(
                        "\tN{}_{} -> N{}_{} [penwidth=1, label=\"{}\"];\n",
                        from.layer(),
                        from.position(),
                        to.layer(),
                        to.position(),
                        assignment
                    ));
                }
            }
        }

        layer_labels.push_str("}\n");
        subgraph.push_str("}\n");

        out.push_str(&layer_labels);
        out.push_str(&subgraph);
        out.push('}');
        out
    }

    /// Writes [`Mdd::as_graphviz`] to the file `filename`. Panics if it cannot be written.
    pub fn to_file(&self, filename: &str) {
        fs::write(filename, self.as_graphviz()).unwrap();
    }

    /// Logs, at `info` level, which constraint types take the most memory.
    pub fn show_memory_footprint(&self) {
        log::info!("Memory report for mdd with {} nodes", self.number_nodes());
        let report = MemoryReport::build(self.problem.constraints().iter());
        report.print(80);
    }
}

/// The text dump of the diagram: `UNSAT`, or the variable order, the numbers of nodes and edges,
/// the layer of each node and the edges as `source target value`, node after node.
impl std::fmt::Debug for Mdd {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.is_unsat() {
            write!(f, "UNSAT")?;
        } else {
            // First, we print the variable order
            let vorder_str = self
                .order
                .iter()
                .map(|variable| format!("{}", variable.0))
                .collect::<Vec<String>>()
                .join(" ");
            writeln!(f, "{}", vorder_str)?;
            writeln!(f, "{} {}", self.number_nodes(), self.number_edges())?;
            // The nodes are numbered layer after layer, as their ids.
            for layer in 0..self.number_layers() {
                for id in self.node_range(layer) {
                    writeln!(f, "{} {}", id, layer)?;
                }
            }
            let mut written = 0;
            for layer in 0..self.number_layers() - 1 {
                let variable = self.order[layer];
                let next = self.node_range(layer + 1).start;
                for source in self.node_range(layer) {
                    for edge in self.edge_range(source) {
                        let assignment = self.problem[variable].value(ValueIndex(self.value(edge)));
                        write!(f, "{} {} {}", source, next + self.target(edge), assignment)?;
                        written += 1;
                        if written < self.number_edges() {
                            writeln!(f)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
