//! The constraints of one kind and their properties, laid out node by node (`Group`), and
//! the per-layer descriptors that drive their folds and filters (`Fold`, `Filter`).

use super::*;

/// No position: a member that is not stored at the layer looked at.
pub(super) const NONE: u32 = u32::MAX;

/// A member folded at a layer from the layer next to it: its column at the layer, the member, its
/// column at the next layer (`NONE` if it is not stored there, and its constant stands in), and
/// for a member in the scope of the edges between the two layers, its position in `scope` there.
#[derive(Clone, Copy, Debug)]
pub(super) struct Fold {
    /// The column of the member in the rows of the layer.
    pub(super) column: u32,
    /// The member.
    pub(super) member: u32,
    /// The column of the member in the rows of the next layer, or `NONE`.
    pub(super) source: u32,
    /// The position of the member in the scope of the edges' layer, or `NONE` out of the scope.
    pub(super) scope: u32,
}

/// A member that filters the edges of a layer: its position in `scope`, the member, and its
/// columns at the layer (top-down property of the parent) and at the next one (bottom-up property
/// of the child), `NONE` where it is not stored and its constant stands in.
#[derive(Clone, Copy, Debug)]
pub(super) struct Filter {
    /// The position of the member in the scope of the layer.
    pub(super) scope: u32,
    /// The member.
    pub(super) member: u32,
    /// The column of the member in the rows of the layer, or `NONE`.
    pub(super) top_down: u32,
    /// The column of the member in the rows of the next layer, or `NONE`.
    pub(super) bottom_up: u32,
}

/// The constraints of one kind compiled into this diagram, with the properties they keep on the
/// nodes laid out node by node.
///
/// A group holds every compiled constraint of its kind (its *members*, in the order they were
/// given to [`Compiler::new`]). A layer stores the properties of its *live* members only, those
/// whose scope has layers both above and at or below it (see "Live properties" in the module
/// documentation): one flat vector per direction, made of one *row* per node, with one entry per
/// live member in the order of the members. The row of the node at position `p` of a layer whose
/// live members are `w` is `top_down[layer][p * w .. (p + 1) * w]`. So the properties a node
/// needs for a fold, a comparison or a merge are next to each other in memory, and the properties
/// of a parent are read in order. The kind of the members, and the type of their property, are
/// known statically: there is no trait object in the hot loops, and dispatching on the kind
/// happens once per group (at most one per kind of constraint) rather than once per constraint.
/// See "Property layout" in the module documentation.
#[derive(Clone)]
pub(super) struct Group<C: Propagator> {
    /// The members, which build and fold their properties.
    pub(super) propagators: Vec<C>,
    /// Top-down properties, indexed `[layer][position * width[layer] + column]`.
    pub(super) top_down: Vec<Vec<C::Property>>,
    /// Bottom-up properties, indexed like `top_down`.
    pub(super) bottom_up: Vec<Vec<C::Property>>,
    /// Per layer, the live members, in increasing order: column `j` of a row is `live[layer][j]`.
    pub(super) live: Vec<Vec<u32>>,
    /// Per member, its top-down property at the first layer of its scope, where it is not stored
    /// yet: the empty property at the root, the identity that absorbed the empty path below it.
    pub(super) entry: Vec<C::Property>,
    /// Per member, its bottom-up property just below the last layer of its scope, where it is not
    /// stored any more: the empty property at the sink, the identity that absorbed it above it.
    pub(super) exit: Vec<C::Property>,
    /// Per layer, the members whose scope contains the layer, in increasing order.
    pub(super) scope: Vec<Vec<u32>>,
    /// Per layer, the symbols of the values of the layer's variable for the members of `scope`.
    pub(super) symbols: Vec<Symbols<C::Symbol>>,
    /// Per layer, the live members whose top-down property folds the edges from the layer above
    /// (those in its scope).
    pub(super) top_down_folded: Vec<Vec<Fold>>,
    /// Per layer, the live members whose top-down property absorbs the parents' (the others).
    pub(super) top_down_absorbed: Vec<Vec<Fold>>,
    /// Per layer, the live members whose bottom-up property folds the edges to the layer below
    /// (those in its scope).
    pub(super) bottom_up_folded: Vec<Vec<Fold>>,
    /// Per layer, the live members whose bottom-up property absorbs the children's.
    pub(super) bottom_up_absorbed: Vec<Vec<Fold>>,
    /// Per layer, the members that filter the edges of the layer in `update_top_down`: those in
    /// its scope whose top-down property is stored at the layer.
    pub(super) top_down_filters: Vec<Vec<Filter>>,
    /// Per layer, the members that filter the edges of the layer in `update_bottom_up`: all those
    /// in its scope.
    pub(super) bottom_up_filters: Vec<Vec<Filter>>,
    /// A spare row the folds are computed into, as long as the widest layer.
    pub(super) scratch: Vec<C::Property>,
    /// A second spare row, for comparing the properties two parent edges bring.
    pub(super) split_scratch: Vec<C::Property>,
    /// The distinct parents (or children) of the node being folded, by position: the absorbing
    /// members read each one once (see `Group::fold_parents`). Reused from fold to fold.
    pub(super) neighbours: Vec<u32>,
}

/// The direction of a fold: from the parents (top-down properties) or from the children
/// (bottom-up properties). The helpers below take it as an argument so that one body serves both;
/// every call passes a constant, and once inlined the other branch is gone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Direction {
    /// Folding the parent edges into top-down properties.
    Down,
    /// Folding the child edges into bottom-up properties.
    Up,
}

use Direction::{Down, Up};

/// The symbols of the values of one layer's variable, for the members whose scope contains the
/// layer: the constraints read edge values through them (see [`Propagator::symbol`]).
#[derive(Clone)]
pub(super) struct Symbols<S> {
    /// The symbol of the value of index `v` for the `i`-th member of the scope of the layer is
    /// at `i * domain + v`.
    pub(super) table: Vec<S>,
    /// The size of the domain of the layer's variable (0 for the sink's layer).
    pub(super) domain: usize,
}

impl<S: Copy> Symbols<S> {
    /// The symbol of the value of index `value` for the member at `position` in the scope of the
    /// layer.
    #[inline]
    pub(super) fn of(&self, position: u32, value: usize) -> S {
        self.table[position as usize * self.domain + value]
    }
}

/// The row of the node at `position` in a layer's vector of properties whose rows are `width`
/// long.
#[inline]
pub(super) fn row_of<T>(properties: &[T], position: usize, width: usize) -> &[T] {
    &properties[position * width..(position + 1) * width]
}

/// The row of the node at `position`, mutably; see [`row_of`].
#[inline]
pub(super) fn row_mut<T>(properties: &mut [T], position: usize, width: usize) -> &mut [T] {
    &mut properties[position * width..(position + 1) * width]
}

/// Resets to the identity the scratch column of each member of `folds`: the start of a fold.
#[inline]
pub(super) fn set_identities<C: Propagator>(
    propagators: &[C],
    folds: &[Fold],
    scratch: &mut [C::Property],
) {
    for fold in folds {
        propagators[fold.member as usize].set_identity(&mut scratch[fold.column as usize]);
    }
}

/// Folds one edge into the scratch columns of the members of `folded`, those in the scope of the
/// edge's layer: [`Propagator::update`] going `Down`, [`Propagator::update_backward`] going
/// `Up`, with the symbol of the edge's value. `neighbour` is the row of the node at the other end
/// of the edge; a member not stored there (`source == NONE`) reads `constant` instead, its
/// `entry` going down and its `exit` going up.
#[inline]
pub(super) fn fold_edge<C: Propagator>(
    direction: Direction,
    propagators: &[C],
    folded: &[Fold],
    constant: &[C::Property],
    neighbour: &[C::Property],
    (symbols, value): (&Symbols<C::Symbol>, usize),
    scratch: &mut [C::Property],
) {
    for fold in folded {
        let member = fold.member as usize;
        let from = if fold.source == NONE {
            &constant[member]
        } else {
            &neighbour[fold.source as usize]
        };
        let symbol = symbols.of(fold.scope, value);
        let property = &mut scratch[fold.column as usize];
        match direction {
            Down => propagators[member].update(property, from, symbol),
            Up => propagators[member].update_backward(property, from, symbol),
        }
    }
}

/// Absorbs the row `neighbour` of a parent (going `Down`) or of a child (going `Up`) into the
/// scratch columns of the members of `absorbed`, those out of the scope of the edges' layer.
#[inline]
pub(super) fn absorb_row<C: Propagator>(
    direction: Direction,
    propagators: &[C],
    absorbed: &[Fold],
    neighbour: &[C::Property],
    scratch: &mut [C::Property],
) {
    for fold in absorbed {
        let property = &mut scratch[fold.column as usize];
        let from = &neighbour[fold.source as usize];
        match direction {
            Down => propagators[fold.member as usize].absorb(property, from),
            Up => propagators[fold.member as usize].absorb_backward(property, from),
        }
    }
}

/// Swaps the scratch column of each member of `folds` into `row`, and returns whether any of them
/// differs from what `row` held: the end of a fold.
#[inline]
pub(super) fn finish_fold<P: PartialEq>(folds: &[Fold], scratch: &mut [P], row: &mut [P]) -> bool {
    let mut changed = false;
    for fold in folds {
        let column = fold.column as usize;
        changed |= scratch[column] != row[column];
        std::mem::swap(&mut row[column], &mut scratch[column]);
    }
    changed
}

/// Writes into `out`, sorted and without repetition, the positions of the nodes at the other end
/// of the active parent edges of `node` (going `Down`) or of its active child edges (`Up`).
pub(super) fn distinct_neighbours(
    mdd: &LayeredMdd,
    node: NodeIndex,
    direction: Direction,
    out: &mut Vec<u32>,
) {
    out.clear();
    match direction {
        Down => out.extend(
            mdd.active_parents(node)
                .map(|edge| mdd[edge].from().position() as u32),
        ),
        Up => out.extend(
            mdd.active_children(node)
                .map(|edge| mdd[edge].to().position() as u32),
        ),
    }
    out.sort_unstable();
    out.dedup();
}

/// Which members of a group are stored at each layer (`live`) and which have the layer in their
/// scope (`scope`), from which `Group::new` builds the descriptors of the folds and filters.
pub(super) struct Layout<'a> {
    /// Per layer, the live members, in increasing order: the columns of the rows.
    pub(super) live: &'a [Vec<u32>],
    /// Per layer, the members whose scope contains the layer, in increasing order.
    pub(super) scope: &'a [Vec<u32>],
}

impl Layout<'_> {
    /// The column of `member` in the rows of `layer`, or `NONE` if it is not stored there.
    pub(super) fn column(&self, layer: usize, member: u32) -> u32 {
        self.live
            .get(layer)
            .and_then(|members| members.binary_search(&member).ok())
            .map_or(NONE, |column| column as u32)
    }

    /// The position of `member` in the scope of `layer`, or `NONE` if it is out of the scope.
    pub(super) fn position(&self, layer: usize, member: u32) -> u32 {
        self.scope
            .get(layer)
            .and_then(|members| members.binary_search(&member).ok())
            .map_or(NONE, |position| position as u32)
    }

    /// Per layer, the `Fold`s of the live members in `direction`, split into those that fold the
    /// edges (in the scope of the edges' layer) and those that absorb the neighbours. Going down,
    /// the edges are those from the layer above and the neighbours are parents; going up, the
    /// edges are those of the layer and the neighbours are children.
    pub(super) fn folds(&self, direction: Direction) -> (PerLayer<Fold>, PerLayer<Fold>) {
        let layers = self.live.len();
        let mut folded = vec![Vec::new(); layers];
        let mut absorbed = vec![Vec::new(); layers];
        for layer in 0..layers {
            for (column, &member) in self.live[layer].iter().enumerate() {
                // A live member is never at the root or at the sink: there is a layer on each
                // side.
                let (edges, neighbours) = match direction {
                    Down => (layer - 1, layer - 1),
                    Up => (layer, layer + 1),
                };
                let fold = Fold {
                    column: column as u32,
                    member,
                    source: self.column(neighbours, member),
                    scope: self.position(edges, member),
                };
                if fold.scope == NONE {
                    debug_assert!(
                        fold.source != NONE,
                        "an absorbing member is stored next door"
                    );
                    absorbed[layer].push(fold);
                } else {
                    folded[layer].push(fold);
                }
            }
        }
        (folded, absorbed)
    }

    /// Per layer, the `Filter` of each member whose scope contains the layer: where its top-down
    /// property is at the layer and its bottom-up property at the next one (`NONE` where it is
    /// not stored, and its `entry` or `exit` stands in).
    pub(super) fn filters(&self) -> PerLayer<Filter> {
        (0..self.scope.len())
            .map(|layer| {
                self.scope[layer]
                    .iter()
                    .enumerate()
                    .map(|(position, &member)| Filter {
                        scope: position as u32,
                        member,
                        top_down: self.column(layer, member),
                        bottom_up: self.column(layer + 1, member),
                    })
                    .collect()
            })
            .collect()
    }
}

impl<C: Propagator> Group<C> {
    /// An empty group of `propagators` (copies of the problem's constraints, whose variable order
    /// has already been set) for a diagram of `number_layers` layers plus the sink's. `spans`
    /// gives the first and last layer of the scope of each member (`None` for an empty scope),
    /// and `layer_values` the values of the domain of each layer's variable (by value index).
    pub(super) fn new(
        propagators: Vec<C>,
        spans: &[Span],
        layer_values: &[Vec<isize>],
        number_layers: usize,
    ) -> Self {
        // Members, columns and positions are stored as `u32`, with `NONE` for "not stored".
        assert!(
            propagators.len() < NONE as usize,
            "{} constraints of one kind: more than the compiler can index",
            propagators.len()
        );
        let (entry, exit) = Self::boundary_constants(&propagators, spans, number_layers);
        let live: Vec<Vec<u32>> = (0..=number_layers)
            .map(|layer| {
                (0..spans.len() as u32)
                    .filter(|&member| is_live(spans[member as usize], layer))
                    .collect()
            })
            .collect();
        let scope: Vec<Vec<u32>> = (0..=number_layers)
            .map(|layer| {
                (0..propagators.len() as u32)
                    .filter(|&member| {
                        layer < number_layers
                            && propagators[member as usize].is_layer_in_scope(layer)
                    })
                    .collect()
            })
            .collect();
        let symbols = Self::symbol_tables(&propagators, &scope, layer_values);
        let layout = Layout {
            live: &live,
            scope: &scope,
        };
        let (top_down_folded, top_down_absorbed) = layout.folds(Down);
        let (bottom_up_folded, bottom_up_absorbed) = layout.folds(Up);
        let bottom_up_filters = layout.filters();
        // `update_top_down` filters with the property it has just refolded: only the members
        // whose top-down property is stored at the layer.
        let top_down_filters = bottom_up_filters
            .iter()
            .map(|filters| {
                filters
                    .iter()
                    .copied()
                    .filter(|filter| filter.top_down != NONE)
                    .collect()
            })
            .collect();
        let widest = live.iter().map(Vec::len).max().unwrap_or(0);
        let scratch: Vec<C::Property> = (0..widest)
            .map(|_| match propagators.first() {
                Some(propagator) => propagator.identity_property(),
                None => unreachable!("a group has at least one member"),
            })
            .collect();
        Self {
            top_down: vec![Vec::new(); number_layers + 1],
            bottom_up: vec![Vec::new(); number_layers + 1],
            live,
            entry,
            exit,
            scope,
            symbols,
            top_down_folded,
            top_down_absorbed,
            bottom_up_folded,
            bottom_up_absorbed,
            top_down_filters,
            bottom_up_filters,
            split_scratch: scratch.clone(),
            neighbours: Vec::new(),
            scratch,
            propagators,
        }
    }

    /// The `entry` and the `exit` of each member (see "Live properties" in the module
    /// documentation): its top-down property at the first layer of its scope, and its bottom-up
    /// property just below the last one. At the root, the first is the empty property itself; at
    /// the sink, the second is the backward empty property; elsewhere, the identity that absorbed
    /// them.
    pub(super) fn boundary_constants(
        propagators: &[C],
        spans: &[Span],
        number_layers: usize,
    ) -> (Vec<C::Property>, Vec<C::Property>) {
        let entry = propagators
            .iter()
            .zip(spans)
            .map(|(propagator, span)| {
                let empty = propagator.empty_property();
                if matches!(span, Some((0, _))) {
                    return empty;
                }
                let mut seed = propagator.identity_property();
                propagator.absorb(&mut seed, &empty);
                seed
            })
            .collect();
        let exit = propagators
            .iter()
            .zip(spans)
            .map(|(propagator, span)| {
                let empty = propagator.empty_property_backward();
                if matches!(span, Some((_, last)) if last + 1 == number_layers) {
                    return empty;
                }
                let mut seed = propagator.identity_property();
                propagator.absorb_backward(&mut seed, &empty);
                seed
            })
            .collect();
        (entry, exit)
    }

    /// Per layer, the symbols of the values of the layer's variable (`layer_values`) for the
    /// members of `scope` there.
    pub(super) fn symbol_tables(
        propagators: &[C],
        scope: &[Vec<u32>],
        layer_values: &[Vec<isize>],
    ) -> Vec<Symbols<C::Symbol>> {
        scope
            .iter()
            .enumerate()
            .map(|(layer, members)| {
                let values = layer_values.get(layer).map_or(&[][..], Vec::as_slice);
                Symbols {
                    table: members
                        .iter()
                        .flat_map(|&member| {
                            values
                                .iter()
                                .map(move |&value| propagators[member as usize].symbol(value))
                        })
                        .collect(),
                    domain: values.len(),
                }
            })
            .collect()
    }

    /// The number of live members of `layer`, which is the length of its rows.
    pub(super) fn width(&self, layer: usize) -> usize {
        self.live[layer].len()
    }

    /// Drops the properties of every layer. Used when the diagram turns out to be unsatisfiable.
    pub(super) fn clear(&mut self) {
        self.top_down.clear();
        self.bottom_up.clear();
    }

    /// Appends the row of a new node at the end of `layer`: the identity for every live member,
    /// which no path reaches, so that the node's first fold always counts as a change and its
    /// edges and children get propagated. The root and the sink have no live member.
    pub(super) fn push_node(&mut self, layer: usize) {
        let width = self.width(layer);
        let top_down = &mut self.top_down[layer];
        let bottom_up = &mut self.bottom_up[layer];
        // Room for one row: the first row of a layer gets an allocation of exactly its size.
        top_down.reserve(width);
        bottom_up.reserve(width);
        for &member in &self.live[layer] {
            let propagator = &self.propagators[member as usize];
            top_down.push(propagator.identity_property());
            bottom_up.push(propagator.identity_property());
        }
    }

    /// Recomputes the top-down properties of the live members of `target`'s layer from its active
    /// parent edges, and returns whether any of them changed. The members in the scope of the
    /// parents' layer fold each edge with [`Propagator::update`]. The others absorb the
    /// properties of the parents, once per distinct parent: they do not read the edge's value,
    /// and absorbing is a join (law 7 of [`constraints`](crate::constraints)), so the edges that
    /// come from the same parent add nothing after the first. With a single parent edge, these
    /// are copied.
    pub(super) fn fold_parents(&mut self, mdd: &LayeredMdd, target: NodeIndex) -> bool {
        let NodeIndex(layer, index) = target;
        let width = self.width(layer);
        if width == 0 {
            return false;
        }
        let parent_layer = layer - 1;
        let parent_width = self.width(parent_layer);
        let Self {
            propagators,
            top_down,
            scratch,
            entry,
            symbols,
            top_down_folded: folded,
            top_down_absorbed: absorbed,
            neighbours,
            ..
        } = self;
        let (folded, absorbed) = (&folded[layer], &absorbed[layer]);
        let (above, rest) = top_down.split_at_mut(layer);
        let parents = &above[parent_layer];
        let row = row_mut(&mut rest[0], index, width);
        let mut changed = false;

        let mut active = mdd.active_parents(target);
        let first = active.next();
        let copy = C::ABSORB_COPIES && first.is_some() && active.next().is_none();
        if copy {
            // A single parent: the absorbing members copy its properties.
            let parent = row_of(parents, mdd[first.unwrap()].from().position(), parent_width);
            for fold in absorbed {
                let (column, source) = (fold.column as usize, fold.source as usize);
                if row[column] != parent[source] {
                    row[column].clone_from(&parent[source]);
                    changed = true;
                }
            }
        } else {
            set_identities(propagators, absorbed, scratch);
        }
        set_identities(propagators, folded, scratch);
        for j in 0..mdd[target].number_listed_parents() {
            let edge = mdd[target].parent_edge_at(j);
            if !mdd[edge].is_active() {
                continue;
            }
            let parent = row_of(parents, mdd[edge].from().position(), parent_width);
            let edge_symbols = (&symbols[parent_layer], mdd[edge].assignment().0);
            fold_edge(
                Down,
                propagators,
                folded,
                entry,
                parent,
                edge_symbols,
                scratch,
            );
        }
        if !copy && !absorbed.is_empty() {
            distinct_neighbours(mdd, target, Down, neighbours);
            for &source in neighbours.iter() {
                let parent = row_of(parents, source as usize, parent_width);
                absorb_row(Down, propagators, absorbed, parent, scratch);
            }
        }
        changed |= finish_fold(folded, scratch, row);
        if !copy {
            changed |= finish_fold(absorbed, scratch, row);
        }
        changed
    }

    /// Recomputes the bottom-up properties of the live members of `target`'s layer from its active
    /// child edges, and returns whether any of them changed. The members in the scope of the layer
    /// fold each edge with [`Propagator::update_backward`], the others absorb the properties of
    /// the children, once per distinct child (see [`Group::fold_parents`]).
    pub(super) fn fold_children(&mut self, mdd: &LayeredMdd, target: NodeIndex) -> bool {
        let NodeIndex(layer, index) = target;
        let width = self.width(layer);
        if width == 0 {
            return false;
        }
        let child_width = self.width(layer + 1);
        let Self {
            propagators,
            bottom_up,
            scratch,
            exit,
            symbols,
            bottom_up_folded: folded,
            bottom_up_absorbed: absorbed,
            neighbours,
            ..
        } = self;
        let (folded, absorbed) = (&folded[layer], &absorbed[layer]);
        let (here, below) = bottom_up.split_at_mut(layer + 1);
        let children = &below[0];
        let row = row_mut(&mut here[layer], index, width);
        set_identities(propagators, folded, scratch);
        set_identities(propagators, absorbed, scratch);
        for j in 0..mdd[target].number_listed_children() {
            let edge = mdd[target].child_edge_at(j);
            if !mdd[edge].is_active() {
                continue;
            }
            let child = row_of(children, mdd[edge].to().position(), child_width);
            let edge_symbols = (&symbols[layer], mdd[edge].assignment().0);
            fold_edge(Up, propagators, folded, exit, child, edge_symbols, scratch);
        }
        if !absorbed.is_empty() {
            distinct_neighbours(mdd, target, Up, neighbours);
            for &child in neighbours.iter() {
                let child = row_of(children, child as usize, child_width);
                absorb_row(Up, propagators, absorbed, child, scratch);
            }
        }
        finish_fold(folded, scratch, row) | finish_fold(absorbed, scratch, row)
    }

    /// The step of the full bottom-up pass for `member` at `target`: recomputes its bottom-up
    /// property if it is live at the layer, then filters the node's edges with it if the layer is
    /// in its scope. The pass goes constraint by constraint, since the filtering of one removes
    /// children that the folds of the next ones then no longer see.
    pub(super) fn full_pass_member(
        &mut self,
        mdd: &mut LayeredMdd,
        target: NodeIndex,
        member: u32,
    ) {
        let NodeIndex(layer, index) = target;
        // The member's `Fold` of the layer, if it is stored there: one of the two lists.
        let fold = [
            &self.bottom_up_folded[layer],
            &self.bottom_up_absorbed[layer],
        ]
        .into_iter()
        .find_map(|folds| folds.iter().find(|fold| fold.member == member))
        .copied();
        if let Some(fold) = fold {
            let width = self.width(layer);
            let child_width = self.width(layer + 1);
            let Self {
                propagators,
                bottom_up,
                scratch,
                exit,
                symbols,
                ..
            } = self;
            let fold = std::slice::from_ref(&fold);
            let (here, below) = bottom_up.split_at_mut(layer + 1);
            let children = &below[0];
            set_identities(propagators, fold, scratch);
            for j in 0..mdd[target].number_listed_children() {
                let edge = mdd[target].child_edge_at(j);
                if !mdd[edge].is_active() {
                    continue;
                }
                let child = row_of(children, mdd[edge].to().position(), child_width);
                if fold[0].scope == NONE {
                    absorb_row(Up, propagators, fold, child, scratch);
                } else {
                    let edge_symbols = (&symbols[layer], mdd[edge].assignment().0);
                    fold_edge(Up, propagators, fold, exit, child, edge_symbols, scratch);
                }
            }
            finish_fold(fold, scratch, row_mut(&mut here[layer], index, width));
        }
        if let Ok(position) = self.scope[layer].binary_search(&member) {
            let filter = self.bottom_up_filters[layer][position];
            self.filter(mdd, target, &[filter]);
        }
    }

    /// Deactivates every child edge of `target` that one of `filters` rules out, given `target`'s
    /// top-down property and the child's bottom-up property (both assumed up to date).
    /// Deactivating an edge can leave a node without active parents or children, in which case
    /// that node is removed too (cascading through `remove_node`). The deactivated edges stay
    /// listed until the next compaction.
    pub(super) fn filter(&self, mdd: &mut LayeredMdd, target: NodeIndex, filters: &[Filter]) {
        let NodeIndex(layer, index) = target;
        let row = row_of(&self.top_down[layer], index, self.width(layer));
        let children = &self.bottom_up[layer + 1];
        let child_width = self.width(layer + 1);
        for filter in filters {
            let member = filter.member as usize;
            let parent_property = if filter.top_down == NONE {
                &self.entry[member]
            } else {
                &row[filter.top_down as usize]
            };
            for j in (0..mdd[target].number_listed_children()).rev() {
                let edge = mdd[target].child_edge_at(j);
                if !mdd[edge].is_active() {
                    continue;
                }
                let child = mdd[edge].to();
                let child_property = if filter.bottom_up == NONE {
                    &self.exit[member]
                } else {
                    &row_of(children, child.position(), child_width)[filter.bottom_up as usize]
                };
                let symbol = self.symbols[layer].of(filter.scope, mdd[edge].assignment().0);
                let invalid = self.propagators[member].is_assignment_invalid(
                    parent_property,
                    child_property,
                    layer,
                    symbol,
                );
                if !invalid {
                    continue;
                }
                mdd.deactivate_edge(edge);
                if mdd[target].number_children() == 0 {
                    remove_node(mdd, target);
                }
                if mdd[child].number_parents() == 0 {
                    remove_node(mdd, child);
                }
            }
        }
    }

    /// Joins, in both directions, the row of the node at `from` into the row of the node at
    /// `into`, both in `layer`.
    pub(super) fn merge_nodes(&mut self, layer: usize, from: usize, into: usize) {
        let width = self.width(layer);
        let propagators = &self.propagators;
        let live = &self.live[layer];
        for table in [&mut self.top_down, &mut self.bottom_up] {
            let properties = &mut table[layer];
            let (from_row, into_row) = if from < into {
                let (left, right) = properties.split_at_mut(into * width);
                (&left[from * width..(from + 1) * width], &mut right[..width])
            } else {
                let (left, right) = properties.split_at_mut(from * width);
                (&right[..width], &mut left[into * width..(into + 1) * width])
            };
            for (column, (into_property, from_property)) in
                into_row.iter_mut().zip(from_row).enumerate()
            {
                propagators[live[column] as usize].merge(into_property, from_property);
            }
        }
    }

    /// Feeds the properties `collapse` compares, the live ones of `layer`, of the node at
    /// `position` into `state`.
    pub(super) fn hash_node<H: Hasher>(&self, layer: usize, position: usize, state: &mut H) {
        let width = self.width(layer);
        let rows = position * width..(position + 1) * width;
        self.top_down[layer][rows.clone()].hash(state);
        self.bottom_up[layer][rows].hash(state);
    }

    /// True if the nodes at positions `a` and `b` of `layer` have equal live properties.
    pub(super) fn same_nodes(&self, layer: usize, a: usize, b: usize) -> bool {
        let width = self.width(layer);
        let (a, b) = (a * width..(a + 1) * width, b * width..(b + 1) * width);
        self.top_down[layer][a.clone()] == self.top_down[layer][b.clone()]
            && self.bottom_up[layer][a] == self.bottom_up[layer][b]
    }

    /// True if every live top-down property of the node at `position` of `layer` is a single
    /// state.
    pub(super) fn single_state(&self, layer: usize, position: usize) -> bool {
        let width = self.width(layer);
        self.top_down[layer][position * width..(position + 1) * width]
            .iter()
            .zip(&self.live[layer])
            .all(|(property, &member)| {
                self.propagators[member as usize].is_single_state(property, layer)
            })
    }

    /// Writes into the scratch row (or the second scratch row, with `second`) the live top-down
    /// properties of `layer` that the parent edge `edge` (into `layer`) brings to its child.
    pub(super) fn through_edge(
        &mut self,
        mdd: &LayeredMdd,
        edge: EdgeIndex,
        layer: usize,
        second: bool,
    ) {
        let NodeIndex(parent_layer, parent) = mdd[edge].from();
        let parent_width = self.width(parent_layer);
        let Self {
            propagators,
            top_down,
            scratch,
            split_scratch,
            entry,
            symbols,
            top_down_folded: folded,
            top_down_absorbed: absorbed,
            ..
        } = self;
        let (folded, absorbed) = (&folded[layer], &absorbed[layer]);
        let buffer = if second { split_scratch } else { scratch };
        let parent = row_of(&top_down[parent_layer], parent, parent_width);
        // What `fold_parents` would compute for a node whose only parent edge is `edge`.
        set_identities(propagators, folded, buffer);
        let edge_symbols = (&symbols[parent_layer], mdd[edge].assignment().0);
        fold_edge(
            Down,
            propagators,
            folded,
            entry,
            parent,
            edge_symbols,
            buffer,
        );
        if C::ABSORB_COPIES {
            for fold in absorbed {
                buffer[fold.column as usize].clone_from(&parent[fold.source as usize]);
            }
        } else {
            set_identities(propagators, absorbed, buffer);
            absorb_row(Down, propagators, absorbed, parent, buffer);
        }
    }

    /// Feeds into `state` the properties [`Group::through_edge`] wrote into the scratch row.
    pub(super) fn hash_scratch<H: Hasher>(&self, layer: usize, state: &mut H) {
        self.scratch[..self.width(layer)].hash(state);
    }

    /// True if the two scratch rows agree on the live members of `layer`.
    pub(super) fn scratches_agree(&self, layer: usize) -> bool {
        let width = self.width(layer);
        self.scratch[..width] == self.split_scratch[..width]
    }

    /// Appends to `out` the coordinates that place the properties of the live member in `column`
    /// at the node at `position` of `layer` in its state space: the keys of the top-down property,
    /// then of the bottom-up one.
    pub(super) fn push_order_keys(
        &self,
        layer: usize,
        position: usize,
        column: usize,
        out: &mut Vec<f64>,
    ) {
        let index = position * self.width(layer) + column;
        let propagator = &self.propagators[self.live[layer][column] as usize];
        propagator.push_order_key(&self.top_down[layer][index], out);
        propagator.push_order_key(&self.bottom_up[layer][index], out);
    }

    /// Moves, in both directions of `layer`, the row of every node at `index` to `remap[index]`,
    /// which keeps the order (`remap[index] <= index`), and drops the rows of the nodes that
    /// `remap` leaves out. `kept` is the number of rows left.
    pub(super) fn compact_layer(&mut self, layer: usize, remap: &[Option<usize>], kept: usize) {
        let width = self.width(layer);
        apply_numbering(&mut self.top_down[layer], remap, kept, width);
        apply_numbering(&mut self.bottom_up[layer], remap, kept, width);
    }

    /// Panics unless both vectors of `layer` hold one row per node of the layer, `nodes` of them.
    /// See [`Compiler::check_invariants`].
    #[cfg(any(test, debug_assertions))]
    pub(super) fn check_rows(&self, layer: usize, nodes: usize) {
        let expected = nodes * self.width(layer);
        assert_eq!(
            (self.top_down[layer].len(), self.bottom_up[layer].len()),
            (expected, expected),
            "layer {layer}: the property rows are not one per node ({nodes} nodes of width {})",
            self.width(layer)
        );
    }

    /// Releases the spare capacity of the two vectors of `layer`, with `release` (whose second
    /// argument is the size of a row).
    pub(super) fn release_layer(
        &mut self,
        layer: usize,
        release: fn(&mut Vec<C::Property>, usize),
    ) {
        let width = self.width(layer).max(1);
        release(&mut self.top_down[layer], width);
        release(&mut self.bottom_up[layer], width);
    }
}
