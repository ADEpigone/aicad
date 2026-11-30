//! The branching order, and where each constraint's properties live along it.

use super::*;

/// Repairs `var_order` (as produced by an `OrderingHeuristic`) so it satisfies every
/// `precedence_edges` pair from `constraints` -- e.g. `Regular`'s requirement that its scope be
/// branched in the exact sequence its automaton walks it.
///
/// Implemented as a "stable" topological sort (Kahn's algorithm, breaking ties by the heuristic's
/// own rank): among the variables with no unsatisfied precedence-predecessor remaining, always
/// picks the one the heuristic placed earliest. This satisfies every precedence pair while
/// otherwise disturbing the heuristic's chosen order as little as possible.
///
/// Panics if the combined precedence edges are contradictory (e.g. two `Regular` constraints over
/// the same scope declared in incompatible sequences).
/// That's a genuine modelling conflict between the constraints being compiled into this MDD, not
/// something any variable ordering can resolve.
pub(crate) fn enforce_precedence_order(
    var_order: Vec<VariableIndex>,
    constraints: &[Box<dyn Constraint>],
) -> Vec<VariableIndex> {
    let edges: HashSet<(VariableIndex, VariableIndex)> = constraints
        .iter()
        .flat_map(|c| c.precedence_edges())
        .collect();
    if edges.is_empty() {
        return var_order;
    }

    let rank: FxHashMap<VariableIndex, usize> =
        var_order.iter().enumerate().map(|(i, &v)| (v, i)).collect();

    let mut successors: FxHashMap<VariableIndex, Vec<VariableIndex>> = FxHashMap::default();
    let mut in_degree: FxHashMap<VariableIndex, usize> =
        var_order.iter().map(|&v| (v, 0)).collect();
    for (before, after) in edges {
        successors.entry(before).or_default().push(after);
        *in_degree.get_mut(&after).expect(
            "precedence_edges must only reference variables in this constraint's (and hence \
             the MDD's) own scope",
        ) += 1;
    }

    let mut heap: BinaryHeap<Reverse<(usize, VariableIndex)>> = var_order
        .iter()
        .filter(|&&v| in_degree[&v] == 0)
        .map(|&v| Reverse((rank[&v], v)))
        .collect();

    let mut result = Vec::with_capacity(var_order.len());
    while let Some(Reverse((_, v))) = heap.pop() {
        result.push(v);
        for &succ in successors.get(&v).map(Vec::as_slice).unwrap_or(&[]) {
            let deg = in_degree.get_mut(&succ).unwrap();
            *deg -= 1;
            if *deg == 0 {
                heap.push(Reverse((rank[&succ], succ)));
            }
        }
    }

    assert_eq!(
        result.len(),
        var_order.len(),
        "conflicting precedence requirements between constraints being compiled into the same \
         MDD -- no variable ordering can satisfy every order-sensitive constraint's declared \
         sequence simultaneously"
    );
    result
}

impl Compiler {
    /// The first and last layer of the scope of each constraint (`None` for an empty scope, which
    /// is never folded nor filtered), and per layer the constraints the full bottom-up pass visits:
    /// those live at the layer and those whose scope contains it, in their order.
    pub(super) fn spans(
        constraints: &[Box<dyn Constraint>],
        var_order: &[VariableIndex],
        number_layers: usize,
    ) -> (Vec<Span>, PerLayer<ConstraintIndex>) {
        let layer_of: FxHashMap<VariableIndex, usize> = var_order
            .iter()
            .enumerate()
            .map(|(layer, &variable)| (variable, layer))
            .collect();
        let spans: Vec<Span> = constraints
            .iter()
            .map(|constraint| {
                let scope_layers: Vec<usize> = constraint
                    .scope()
                    .iter()
                    .copied()
                    .map(|variable| layer_of[&variable])
                    .collect();
                Some((
                    scope_layers.iter().min().copied()?,
                    scope_layers.iter().max().copied()?,
                ))
            })
            .collect();
        let full_pass = (0..=number_layers)
            .map(|layer| {
                (0..constraints.len())
                    .filter(|&c| {
                        let live = is_live(spans[c], layer);
                        live || (layer < number_layers && constraints[c].is_layer_in_scope(layer))
                    })
                    .map(ConstraintIndex)
                    .collect()
            })
            .collect();
        (spans, full_pass)
    }
}
