//! The compiler of decision diagrams: every algorithm that builds one and changes it.
//!
//! # How it works.
//!
//! A [`Compiler`] starts from the fully relaxed universe MDD (one node per layer) and tighten it with
//! [`Compiler::refine`] up to a given maximum width.
//! To tighten it, we leverage constraint propagation on the MDD. Each constraint keeps a summary
//! (a [`Property`](crate::constraints::Property)) of the paths that reach a node from the root (top-down properties) and
//! the paths that leave that node to the sink (bottom-up properties).
//! An edge leaving a node can be filtered when the node's properties prove that no feasible path
//! use that edge. For a complete description of the constraints' propagator, see the
//! [`constraint`](crate::constraints) module.
//!
//! The compilation starts from a fully relaxed mdd, with one node per layer, and apply constraint
//! propagation. Then, during refinement, a node is selected for splitting (i.e., it is duplicated
//! and its incoming edges are splited among the copies). Modifying the MDD's topology this way
//! results in modified properties; and constraint propagation can be reapplied once the properties
//! have been updated.
//! If after this split operation the number of nodes in a layer exceed the maximum width, the
//! merge heuristic is applied.
//! This split-and-refine procedure is applied until a fixed point is reached, or the MDD is proven
//! to be unsat.
//!
//! The compiler owns the MDD during compilation. It can be moved out the compiler when compilation
//! is done, and the compiler is then dropped and its memory freed.
//!
//! ## Properties and filtering
//!
//! A property is a small summary that a constraint keeps of a set of paths. The
//! top-down property of a node summarises the paths from the root to it, the bottom-up property
//! the paths from it to the sink. Each is built by folding over the edges around the node:
//! starting from the constraint's identity property, `update` absorbs a parent's top-down
//! property through the edge's value, and `update_backward` a child's bottom-up property. The root
//! starts from the constraint's `empty_property`, the sink from `empty_property_backward`. An
//! edge leaving a node `u` into a node `v` is deactivated as soon as the constraint's
//! `is_assignment_invalid` says, from the top-down property of `u` and the bottom-up property of
//! `v`, that no solution goes through it; the deactivated edges wait, still listed, for the next
//! `clean`. A layer outside the scope of a constraint leaves its
//! properties unchanged.
//!
//! Merging two nodes joins their properties (`merge`): the result describes at least the paths of
//! both, so it accepts more, never less. This is what keeps the diagram a relaxation: a solution
//! is a path that no sound constraint ever removes, and merging only adds paths.
//!
//! ### Live properties
//!
//! A constraint whose scope spans the layers `first` to `last` of the branching order only needs
//! its properties in between: they are *live* at the layers `l` with `first < l <= last`, and
//! stored nowhere else.
//!
//! - Above, at `l <= first`, no path has assigned a variable of the scope yet: the top-down
//!   property is the same on every node (the empty path's at the root, the identity that absorbed
//!   it below), so it is a constant of the constraint, its *entry*. The bottom-up property there
//!   is never read: it would only filter edges above the scope.
//! - Below, at `l > last`, every path has assigned the whole scope, and the edges of the scope have
//!   all been filtered: the top-down property is never read again, and the bottom-up property is
//!   the same on every node (the empty path's at the sink, the identity that absorbed it above),
//!   the constraint's *exit*.
//!
//! Filtering the edges of a scope layer reads the parent's top-down property and the child's
//! bottom-up one; at the first and the last scope layer, the entry and the exit stand in for them.
//!
//! Not storing the properties that are never read also means that the nodes are not told apart by
//! them: two nodes of a layer that differ only in the state of a constraint already settled above,
//! or not started yet, are collapsed, are not split apart, and count as exact. This loses nothing.
//! Merging such nodes only recombines prefixes and suffixes, and the constraint's verdict depends
//! on the prefix alone (settled above) or on the suffix alone (not started), which the merge does
//! not change; every other constraint sees equal properties, which is the condition `collapse`
//! has always used. So a fully refined diagram is still exact, and has fewer nodes; a relaxed one
//! keeps its width for the states that still matter.
//!
//! Only the constraints whose scope contains a layer can filter its edges: a handful against the
//! constraints live there. Each layer keeps the list of those, so the filtering does not walk the
//! row.
//!
//! ### Property layout
//!
//! The properties are grouped by kind of constraint: all the `NotEquals` of the diagram form one
//! group, all its `Regular` another, and so on (a `Group`, at most one per kind). In a group, a
//! layer's properties are one flat vector per direction, with one *row* per node and one entry per
//! constraint of the group live at the layer; the order of the constraints in a row is their order
//! in [`Compiler::new`]. So everything the compiler does to a node (fold its parents, compare it with
//! another, merge two nodes, copy it in a split) reads and writes rows, in memory order, and a fold
//! over the parents reads each parent's row in order: the diagram's working set stays in the cache.
//! The kind is dispatched once per group, so the loops over a row are monomorphic.
//!
//! The layout does not change the diagram. The folds of different constraints are independent;
//! filtering decides on properties that it does not change, so the set of edges it removes from a
//! node does not depend on the order of the constraints; and the hashes of a node's properties are
//! only compared for equality. The one pass where the order matters, the full bottom-up pass that
//! filters each constraint right after folding it (so the next one folds over fewer children),
//! keeps the order of the constraints, as do the keys of the merge heuristic.
//!
//! ## Refinement
//!
//! [`Compiler::refine`] splits nodes whose parents bring different properties (see "Exact and
//! relaxed nodes" below) until none is left or the layers are full. For a fixed `max_width` it is
//! a fix-point loop (one pass of the loop is one iteration; the caller can limit their number):
//!
//! ```text
//! repeat
//!     for each layer 1 .. last - 1 that has fewer than max_width nodes
//!         pick a splittable node of the layer with the select heuristic; skip the layer if none
//!         split it                          (one exact node per incoming edge)
//!         propagate the change              (update_top_down, then update_bottom_up)
//!         collapse                          (exact merge of identical nodes)
//!         merge_layer                       (lossy merge down to max_width nodes)
//!         repair_after_merges               (the nodes around a merge)
//!         update the relaxed flags of the layer
//!     clean                              (once per sweep)
//! until a whole sweep splits nothing, or the diagram repeats an earlier one
//! settle                                    (recompute all properties, tighten)
//! ```
//!
//! With `max_width = usize::MAX` nothing is ever merged lossily and the loop runs until no
//! splittable node is left: the diagram is as exact as the properties allow. With a smaller width the
//! loop stops when every layer is as full as allowed and the nodes left cannot be split without
//! going over it. Splitting then merging can rebuild a diagram that was seen before, which would
//! loop forever; `fingerprint` is a hash of the nodes of each layer (their states and where their
//! edges lead), and the loop stops when one comes back. Then `settle` recomputes every property
//! from scratch, removes the edges they invalidate and collapses the nodes that became alike; if
//! that changed the diagram and no lossy merge was made in this call, the loop starts again, since
//! finer properties can allow more splits. Refining
//! again with a larger width continues from the diagram left by the previous call, so
//! refining with growing widths and ending with `usize::MAX` gives an exact diagram.
//!
//! ## Exact and relaxed nodes
//!
//! A node is *exact* if every path that reaches it leads to the same state of the constraints
//! and its parents are exact : a node below a relaxed one is reached by paths that the
//! relaxed node mixes. A node that is not exact is *relaxed*, and the diagram is exact if no node
//! is. The state of a node is the top-down property of each constraint live at its layer (see
//! "Live properties"), and "the paths lead to the same state" is
//! [`Propagator::is_single_state`] for each of them.
//! `update_exactness` computes the flag of a layer from the flags of the layer above and from the
//! properties, once the propagation of the layer is done; the root is exact.
//!
//! The node to split is not chosen by this flag. Splitting a node gives each parent edge its own
//! copy, which helps only if the properties that the parents bring differ; a node with a relaxed
//! parent and a single parent edge stays relaxed whatever is done to it. `is_splittable` is true
//! for the nodes whose parents do not all bring the same property.
//!
//! ## Incremental propagation
//!
//! After a split only the neighbourhood of the new nodes can change, so the properties are not
//! recomputed everywhere. The *property flag* of a node says that its properties are out of date.
//! `update_top_down` sweeps the layers downwards from the split layer: in each layer it recomputes
//! the top-down property of the flagged nodes by folding over their parents. If a node did not
//! change it is left alone, and its children are not flagged. If it did, it filters its outgoing
//! edges with the new property (an edge removed may remove nodes in turn, see `remove_node`),
//! flags its children for the next layer and flags itself for the upward pass. The sweep stops at
//! the first layer where nothing changed and returns the deepest layer that did.
//! `update_bottom_up` then sweeps upwards from that layer in the same way: it recomputes the
//! bottom-up property of the flagged nodes from their children, filters their outgoing edges, and
//! flags the parents of a node that changed or was removed. It also stops at the first layer where
//! nothing changed and no node of the next layer is flagged. A property left out of date by this
//! is coarser than the paths it stands for (an edge removed above a node, for instance, is not
//! followed by a recomputation below it).`settle` recomputes everything at the end of `refine`
//! because property finer than its paths would lose solutions: see `repair_after_merges`.
//!
//! ## Merging
//!
//! `collapse` merges, in each layer, the nodes whose top-down and bottom-up properties are all
//! equal. They are interchangeable for every constraint, so the merge loses nothing. Each node
//! is merged into the first node of the layer with the same properties; candidates are found
//! through the row hashes (below) and confirmed by comparing the rows. `merge_layer` is the lossy merge: if the layer has more than `max_width` nodes it
//! asks the merge heuristic for `max_width` groups of nodes and merges each group into its first
//! node. Whether the result is relaxed depends on the states it joins, see below. A merge joins
//! the properties of the nodes it merges, but the nodes below them now hold more paths than their
//! properties say, and the nodes above have a child that holds more: `repair_after_merges`
//! recomputes them, downwards then upwards, before anything is filtered against them.
//!
//! ## Row hashes
//!
//! `collapse` and `fingerprint` need a hash of each node's properties, and a node's properties
//! change far less often than they are hashed. `row_hashes` keeps one per node, next to
//! `mdd.nodes`: the Fx hash of the node's rows in every group, both directions, or
//! `UNKNOWN_HASH` once they may have changed. Every place that writes a row resets it: a fold that
//! reports a change, `merge_nodes`, `add_node`, and the full passes of `propagate_constraints`
//! (which reset them all). The compactions move it with the node. `refresh_row_hashes` computes
//! the unknown ones before they are read, and in debug builds checks the known ones against a
//! fresh computation, so a write that forgets to reset one fails the tests. The hash only picks
//! candidates: `collapse` still compares the rows, so a collision costs a comparison, not a
//! wrong merge.
//!
//! ## Cleaning
//!
//! Nothing is ever deleted while the diagram changes: nodes and edges are deactivated, so that the
//! indices held by the propagation and by the worklists stay valid. Every split adds nodes and
//! edges and every merge or filter leaves dead ones behind, so without care the vectors keep
//! growing. `clean` drops the inactive ones: in each layer between the root and the sink it moves
//! the active nodes to the front, keeping their order, and truncates the vector, doing the same for
//! the properties and the edges, then rewrites every `NodeIndex` and `EdgeIndex` stored in
//! nodes and edges with the new positions.
//!
//! `clean` runs on pressure, not on a schedule: it compacts only once the stale nodes or edges
//! exceed a fraction of the active ones (`CLEAN_FRACTION`, as CUDD collects only past a dead
//! fraction of its node table). Everything skips the stale entries, so leaving them costs walks,
//! not correctness. The points that hand a diagram to readers that walk the listed nodes and
//! edges (`Compiler::new`, the end of `refine`) compact unconditionally.
//!
//! The layer that `refine` has just split and merged is compacted at once by `compact_around`,
//! together with the edges on both sides of it. A split pushes one new node per class of parent
//! edges (up to the width times the domain size) into the layer, and one row per new node into the
//! layer's vectors of every group, and the merges bring the layer back to the width. The
//! vectors are then moved into allocations sized for what is left: truncating keeps the capacity,
//! and shrinking in place leaves holes that the next, larger split cannot reuse, so either way
//! the memory would grow with the largest split each layer ever saw rather than with the live
//! diagram. Compaction keeps the order of nodes and edges, so the compiled diagram does not
//! depend on when it runs.
//!
//! ## Unsatisfiability
//!
//! If propagation removes the root or the sink, the constraints have no solution. `Compiler::unsat`
//! then clears every structure, so that an unsatisfiable diagram has no layer at all and
//! `is_unsat` is `number_layers() == 0`.
//!
//! # Design notes
//!
//! - **The constraints are copies.** Each constraint keeps state that depends on the branching
//!   order of the diagram it is compiled into (which layers are in its scope), so [`Compiler::new`]
//!   clones the constraints of the problem and gives the clone the order.
//! - **The root and the sink are not stored.** They are the first node of the first layer and of
//!   the last layer; [`Mdd::debug_assert_root_and_sink`] checks that those layers have a single node.
//! - **The heuristics only choose.** They name the node to split and the groups to merge, and
//!   never change the diagram themselves, so no choice can make it unsound.
//! - **The branching order is repaired, not trusted.** Heuristics know nothing of constraints that
//!   need a specific sequence of variables (`Regular`); `Compiler::new` reorders for them and panics
//!   if two constraints ask for contradictory sequences.
//! - **A diagram is only as exact as its constraints' filtering.** Each constraint documents
//!   what its properties can and cannot detect.
//! - The MDD is separate from the compiler for at least two reasons. First, when compilation
//!   finishes and the MDD must be used for other tasks (e.g., sampling or counting) then all
//!   compilation-related data are not needed anymore (e.g., constraints' properties are not
//!   useful). Then, the MDD structure can be extracted and used as-is. Moreover, a compiler
//!   structure is useful when multiple turn of refine are called (e.g., with increased maximum
//!   width).

use super::heuristics::*;
use super::*;
use crate::modelling::*;

use rustc_hash::{FxHashMap, FxHasher};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::constraints::{
    AllDifferent, Among, AtLeast, Disjunctive, Gcc, NotEquals, Propagator, Regular, Sum, Table,
};

/// The compilation of some constraints of a problem into a decision diagram, and the state it
/// needs to go on.
pub struct Compiler {
    /// The diagram being built.
    mdd: Mdd,
    /// The constraints compiled in this diagram, grouped by kind, with the properties they keep on
    /// the nodes. They are copies of the problem's constraints: each one keeps the state that
    /// depends on this diagram's variable order (which layers it is in the scope of).
    groups: Vec<Kind>,
    /// For each constraint, in the order given to [`Compiler::new`]: its group in `groups` and its
    /// position in the group.
    locate: Vec<(usize, usize)>,
    /// Per layer, the constraints that the full bottom-up pass visits, in their order: those live
    /// at the layer (whose bottom-up property is folded) and those whose scope contains it (which
    /// filter its edges).
    full_pass: Vec<Vec<ConstraintIndex>>,
    /// Per layer, the group and the column of each constraint live there, in the order of the
    /// constraints: the order of the keys of the merge heuristic.
    order_keys: Vec<Vec<(usize, usize)>>,
    /// Per layer and per node position, the hash of the node's live properties in every group
    /// (both directions), or `UNKNOWN_HASH` if the properties changed since it was computed. Kept
    /// in step with `mdd.nodes`: see "Row hashes" in the module documentation.
    row_hashes: Vec<Vec<u64>>,
    /// The neighbours of the node being propagated, to flag once its edges are filtered. Reused
    /// from node to node, so that the propagation allocates nothing per node.
    neighbours: Vec<NodeIndex>,
    /// Heuristic used to score nodes during merging operation
    merge_heuristic: MergeHeuristic,
    /// Heuristic to select nodes to split
    select_heuristic: SelectHeuristic,
}

/// No position: a member that is not stored at the layer looked at.
const NONE: u32 = u32::MAX;

/// A member folded at a layer from the layer next to it: its column at the layer, the member, its
/// column at the next layer (`NONE` if it is not stored there, and its constant stands in), and
/// for a member in the scope of the edges between the two layers, its position in `scope` there.
#[derive(Clone, Copy, Debug)]
struct Fold {
    /// The column of the member in the rows of the layer.
    column: u32,
    /// The member.
    member: u32,
    /// The column of the member in the rows of the next layer, or `NONE`.
    source: u32,
    /// The position of the member in the scope of the edges' layer, or `NONE` out of the scope.
    scope: u32,
}

/// A member that filters the edges of a layer: its position in `scope`, the member, and its
/// columns at the layer (top-down property of the parent) and at the next one (bottom-up property
/// of the child), `NONE` where it is not stored and its constant stands in.
#[derive(Clone, Copy, Debug)]
struct Filter {
    /// The position of the member in the scope of the layer.
    scope: u32,
    /// The member.
    member: u32,
    /// The column of the member in the rows of the layer, or `NONE`.
    top_down: u32,
    /// The column of the member in the rows of the next layer, or `NONE`.
    bottom_up: u32,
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
struct Group<C: Propagator> {
    /// The members, which build and fold their properties.
    propagators: Vec<C>,
    /// Top-down properties, indexed `[layer][position * width[layer] + column]`.
    top_down: Vec<Vec<C::Property>>,
    /// Bottom-up properties, indexed like `top_down`.
    bottom_up: Vec<Vec<C::Property>>,
    /// Per layer, the live members, in increasing order: column `j` of a row is `live[layer][j]`.
    live: Vec<Vec<u32>>,
    /// Per member, its top-down property at the first layer of its scope, where it is not stored
    /// yet: the empty property at the root, the identity that absorbed the empty path below it.
    entry: Vec<C::Property>,
    /// Per member, its bottom-up property just below the last layer of its scope, where it is not
    /// stored any more: the empty property at the sink, the identity that absorbed it above it.
    exit: Vec<C::Property>,
    /// Per layer, the members whose scope contains the layer, in increasing order.
    scope: Vec<Vec<u32>>,
    /// Per layer, the symbols of the values of the layer's variable for the members of `scope`.
    symbols: Vec<Symbols<C::Symbol>>,
    /// Per layer, the live members whose top-down property folds the edges from the layer above
    /// (those in its scope).
    top_down_folded: Vec<Vec<Fold>>,
    /// Per layer, the live members whose top-down property absorbs the parents' (the others).
    top_down_absorbed: Vec<Vec<Fold>>,
    /// Per layer, the live members whose bottom-up property folds the edges to the layer below
    /// (those in its scope).
    bottom_up_folded: Vec<Vec<Fold>>,
    /// Per layer, the live members whose bottom-up property absorbs the children's.
    bottom_up_absorbed: Vec<Vec<Fold>>,
    /// Per layer, the members that filter the edges of the layer in `update_top_down`: those in
    /// its scope whose top-down property is stored at the layer.
    top_down_filters: Vec<Vec<Filter>>,
    /// Per layer, the members that filter the edges of the layer in `update_bottom_up`: all those
    /// in its scope.
    bottom_up_filters: Vec<Vec<Filter>>,
    /// A spare row the folds are computed into, as long as the widest layer.
    scratch: Vec<C::Property>,
    /// A second spare row, for comparing the properties two parent edges bring.
    split_scratch: Vec<C::Property>,
    /// The distinct parents (or children) of the node being folded, by position: the absorbing
    /// members read each one once (see `Group::fold_parents`). Reused from fold to fold.
    neighbours: Vec<u32>,
}

/// The direction of a fold: from the parents (top-down properties) or from the children
/// (bottom-up properties). The helpers below take it as an argument so that one body serves both;
/// every call passes a constant, and once inlined the other branch is gone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Direction {
    /// Folding the parent edges into top-down properties.
    Down,
    /// Folding the child edges into bottom-up properties.
    Up,
}

use Direction::{Down, Up};

/// The symbols of the values of one layer's variable, for the members whose scope contains the
/// layer: the constraints read edge values through them (see [`Propagator::symbol`]).
#[derive(Clone)]
struct Symbols<S> {
    /// The symbol of the value of index `v` for the `i`-th member of the scope of the layer is
    /// at `i * domain + v`.
    table: Vec<S>,
    /// The size of the domain of the layer's variable (0 for the sink's layer).
    domain: usize,
}

impl<S: Copy> Symbols<S> {
    /// The symbol of the value of index `value` for the member at `position` in the scope of the
    /// layer.
    #[inline]
    fn of(&self, position: u32, value: usize) -> S {
        self.table[position as usize * self.domain + value]
    }
}

/// The row of the node at `position` in a layer's vector of properties whose rows are `width`
/// long.
#[inline]
fn row_of<T>(properties: &[T], position: usize, width: usize) -> &[T] {
    &properties[position * width..(position + 1) * width]
}

/// The row of the node at `position`, mutably; see [`row_of`].
#[inline]
fn row_mut<T>(properties: &mut [T], position: usize, width: usize) -> &mut [T] {
    &mut properties[position * width..(position + 1) * width]
}

/// Resets to the identity the scratch column of each member of `folds`: the start of a fold.
#[inline]
fn set_identities<C: Propagator>(propagators: &[C], folds: &[Fold], scratch: &mut [C::Property]) {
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
fn fold_edge<C: Propagator>(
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
fn absorb_row<C: Propagator>(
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
fn settle<P: PartialEq>(folds: &[Fold], scratch: &mut [P], row: &mut [P]) -> bool {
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
fn distinct_neighbours(mdd: &Mdd, node: NodeIndex, direction: Direction, out: &mut Vec<u32>) {
    out.clear();
    match direction {
        Down => out.extend(
            mdd.active_parents(node)
                .map(|edge| mdd[edge].from().1 as u32),
        ),
        Up => out.extend(
            mdd.active_children(node)
                .map(|edge| mdd[edge].to().1 as u32),
        ),
    }
    out.sort_unstable();
    out.dedup();
}

/// Which members of a group are stored at each layer (`live`) and which have the layer in their
/// scope (`scope`), from which `Group::new` builds the descriptors of the folds and filters.
struct Layout<'a> {
    /// Per layer, the live members, in increasing order: the columns of the rows.
    live: &'a [Vec<u32>],
    /// Per layer, the members whose scope contains the layer, in increasing order.
    scope: &'a [Vec<u32>],
}

impl Layout<'_> {
    /// The column of `member` in the rows of `layer`, or `NONE` if it is not stored there.
    fn column(&self, layer: usize, member: u32) -> u32 {
        self.live
            .get(layer)
            .and_then(|members| members.binary_search(&member).ok())
            .map_or(NONE, |column| column as u32)
    }

    /// The position of `member` in the scope of `layer`, or `NONE` if it is out of the scope.
    fn position(&self, layer: usize, member: u32) -> u32 {
        self.scope
            .get(layer)
            .and_then(|members| members.binary_search(&member).ok())
            .map_or(NONE, |position| position as u32)
    }

    /// Per layer, the `Fold`s of the live members in `direction`, split into those that fold the
    /// edges (in the scope of the edges' layer) and those that absorb the neighbours. Going down,
    /// the edges are those from the layer above and the neighbours are parents; going up, the
    /// edges are those of the layer and the neighbours are children.
    fn folds(&self, direction: Direction) -> (PerLayer<Fold>, PerLayer<Fold>) {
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
    fn filters(&self) -> PerLayer<Filter> {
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
    fn new(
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
    fn boundary_constants(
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
    fn symbol_tables(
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
    fn width(&self, layer: usize) -> usize {
        self.live[layer].len()
    }

    /// Drops the properties of every layer. Used when the diagram turns out to be unsatisfiable.
    fn clear(&mut self) {
        self.top_down.clear();
        self.bottom_up.clear();
    }

    /// Appends the row of a new node at the end of `layer`: the identity for every live member,
    /// which no path reaches, so that the node's first fold always counts as a change and its
    /// edges and children get propagated. The root and the sink have no live member.
    fn push_node(&mut self, layer: usize) {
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
    fn fold_parents(&mut self, mdd: &Mdd, target: NodeIndex) -> bool {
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
            let parent = row_of(parents, mdd[first.unwrap()].from().1, parent_width);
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
            let parent = row_of(parents, mdd[edge].from().1, parent_width);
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
        changed |= settle(folded, scratch, row);
        if !copy {
            changed |= settle(absorbed, scratch, row);
        }
        changed
    }

    /// Recomputes the bottom-up properties of the live members of `target`'s layer from its active
    /// child edges, and returns whether any of them changed. The members in the scope of the layer
    /// fold each edge with [`Propagator::update_backward`], the others absorb the properties of
    /// the children, once per distinct child (see [`Group::fold_parents`]).
    fn fold_children(&mut self, mdd: &Mdd, target: NodeIndex) -> bool {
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
            let child = row_of(children, mdd[edge].to().1, child_width);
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
        settle(folded, scratch, row) | settle(absorbed, scratch, row)
    }

    /// The step of the full bottom-up pass for `member` at `target`: recomputes its bottom-up
    /// property if it is live at the layer, then filters the node's edges with it if the layer is
    /// in its scope. The pass goes constraint by constraint, since the filtering of one removes
    /// children that the folds of the next ones then no longer see.
    fn full_pass_member(&mut self, mdd: &mut Mdd, target: NodeIndex, member: u32) {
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
                let child = row_of(children, mdd[edge].to().1, child_width);
                if fold[0].scope == NONE {
                    absorb_row(Up, propagators, fold, child, scratch);
                } else {
                    let edge_symbols = (&symbols[layer], mdd[edge].assignment().0);
                    fold_edge(Up, propagators, fold, exit, child, edge_symbols, scratch);
                }
            }
            settle(fold, scratch, row_mut(&mut here[layer], index, width));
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
    fn filter(&self, mdd: &mut Mdd, target: NodeIndex, filters: &[Filter]) {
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
                    &row_of(children, child.1, child_width)[filter.bottom_up as usize]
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
    fn merge_nodes(&mut self, layer: usize, from: usize, into: usize) {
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
    fn hash_node<H: Hasher>(&self, layer: usize, position: usize, state: &mut H) {
        let width = self.width(layer);
        let rows = position * width..(position + 1) * width;
        self.top_down[layer][rows.clone()].hash(state);
        self.bottom_up[layer][rows].hash(state);
    }

    /// True if the nodes at positions `a` and `b` of `layer` have equal live properties.
    fn same_nodes(&self, layer: usize, a: usize, b: usize) -> bool {
        let width = self.width(layer);
        let (a, b) = (a * width..(a + 1) * width, b * width..(b + 1) * width);
        self.top_down[layer][a.clone()] == self.top_down[layer][b.clone()]
            && self.bottom_up[layer][a] == self.bottom_up[layer][b]
    }

    /// True if every live top-down property of the node at `position` of `layer` is a single
    /// state.
    fn single_state(&self, layer: usize, position: usize) -> bool {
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
    fn through_edge(&mut self, mdd: &Mdd, edge: EdgeIndex, layer: usize, second: bool) {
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
    fn hash_scratch<H: Hasher>(&self, layer: usize, state: &mut H) {
        self.scratch[..self.width(layer)].hash(state);
    }

    /// True if the two scratch rows agree on the live members of `layer`.
    fn scratches_agree(&self, layer: usize) -> bool {
        let width = self.width(layer);
        self.scratch[..width] == self.split_scratch[..width]
    }

    /// Appends to `out` the coordinates that place the properties of the live member in `column`
    /// at the node at `position` of `layer` in its state space: the keys of the top-down property,
    /// then of the bottom-up one.
    fn push_order_keys(&self, layer: usize, position: usize, column: usize, out: &mut Vec<f64>) {
        let index = position * self.width(layer) + column;
        let propagator = &self.propagators[self.live[layer][column] as usize];
        propagator.push_order_key(&self.top_down[layer][index], out);
        propagator.push_order_key(&self.bottom_up[layer][index], out);
    }

    /// Moves, in both directions of `layer`, the row of every node at `index` to `remap[index]`,
    /// which keeps the order (`remap[index] <= index`), and drops the rows of the nodes that
    /// `remap` leaves out. `kept` is the number of rows left.
    fn compact_layer(&mut self, layer: usize, remap: &[Option<usize>], kept: usize) {
        let width = self.width(layer);
        apply_numbering(&mut self.top_down[layer], remap, kept, width);
        apply_numbering(&mut self.bottom_up[layer], remap, kept, width);
    }

    /// Panics unless both vectors of `layer` hold one row per node of the layer, `nodes` of them.
    /// See [`Compiler::check_invariants`].
    fn check_rows(&self, layer: usize, nodes: usize) {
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
    fn release_layer(&mut self, layer: usize, release: fn(&mut Vec<C::Property>, usize)) {
        let width = self.width(layer).max(1);
        release(&mut self.top_down[layer], width);
        release(&mut self.bottom_up[layer], width);
    }
}

/// The kinds of constraint the compiler knows, as the names of their types. This is the only
/// list of them in the compiler: [`Kind`], the `group!` macro, [`kind_number`] and
/// [`new_group`] are generated from it. Compiling a new kind of constraint means adding its type
/// here, and implementing [`Propagator`] for it.
///
/// `for_each_kind!(callback)` expands to `callback! { AllDifferent, Among, ... }`. Tokens given
/// after the callback are passed before the list: `group!` needs a `$` that way, since a macro
/// cannot write one in the macro it defines.
macro_rules! for_each_kind {
    ($callback:ident $(, $before:tt)*) => {
        $callback! {
            $($before)*
            AllDifferent,
            Among,
            AtLeast,
            Disjunctive,
            Gcc,
            NotEquals,
            Regular,
            Sum,
            Table,
        }
    };
}

/// Defines [`Kind`], [`NUMBER_KINDS`], [`kind_number`] and [`new_group`] from the list of
/// `for_each_kind!`.
macro_rules! define_kinds {
    ($($kind:ident),* $(,)?) => {
        /// The constraints of one kind compiled into a diagram, with their properties: one
        /// variant per kind of constraint (see `for_each_kind!`), named after its type.
        #[derive(Clone)]
        enum Kind {
            $(
                #[doc = concat!("[`", stringify!($kind), "`] constraints and their properties.")]
                $kind(Group<$kind>),
            )*
        }

        /// The number of kinds of constraint the compiler knows.
        const NUMBER_KINDS: usize = [$(stringify!($kind)),*].len();

        /// The position of the kind of `constraint` in the list of `for_each_kind!`, or `None`
        /// if the compiler does not know it.
        fn kind_number(constraint: &dyn Constraint) -> Option<usize> {
            let any = constraint.as_any();
            [$(any.is::<$kind>()),*].iter().position(|&is| is)
        }

        /// The group of the kind at position `number` of the list of `for_each_kind!`, made of
        /// `constraints`, which must all be of that kind. The other arguments are those of
        /// [`Group::new`].
        fn new_group(
            number: usize,
            constraints: &[Box<dyn Constraint>],
            spans: &[Span],
            layer_values: &[Vec<isize>],
            number_layers: usize,
        ) -> Kind {
            // Downcasts once, here: from now on every member's kind is static.
            let mut position = 0;
            $(
                if number == position {
                    let members = constraints
                        .iter()
                        .map(|c| {
                            c.as_any()
                                .downcast_ref::<$kind>()
                                .expect("a group holds constraints of a single kind")
                                .clone()
                        })
                        .collect();
                    return Kind::$kind(Group::new(members, spans, layer_values, number_layers));
                }
                position += 1;
            )*
            unreachable!("kind number {number} of {position} kinds")
        }
    };
}

for_each_kind!(define_kinds);

/// Defines `group!` from the list of `for_each_kind!`; `$d` is the `$` of the macro it
/// defines.
macro_rules! define_group_macro {
    ($d:tt $($kind:ident),* $(,)?) => {
        /// Runs `$body` with `$group` bound to the typed group of `$kind`, a [`Kind`]. With
        /// `mut`, the group can be changed; without, it is only read. One arm per kind, all with
        /// the same body: each is compiled for the concrete type of its group, so the body calls
        /// the concrete [`Propagator`] with no dynamic dispatch.
        macro_rules! group {
            (mut $d kind:expr, |$d group:ident| $d body:expr) => {
                match $d kind {
                    $(crate::mdd::compiler::Kind::$kind($d group) => $d body,)*
                }
            };
            ($d kind:expr, |$d group:ident| $d body:expr) => {
                match $d kind {
                    $(crate::mdd::compiler::Kind::$kind($d group) => $d body,)*
                }
            };
        }
    };
}

for_each_kind!(define_group_macro, $);

/// Builds the groups of `constraints` (copies of a problem's constraints, whose variable order has
/// been set): one per kind, in the order the kinds first appear, each with its members in the
/// order of `constraints`. `spans` gives the first and last layer of each constraint's scope, and
/// `layer_values` the values of the variable of each layer, by value index. Returns the groups
/// with, for each constraint, its group and its position in the group, and for each layer, the
/// group and the column of each constraint live there, in the order of the constraints.
///
/// # Panics
///
/// If a constraint's kind is none of the kinds the compiler knows, which cannot happen for the
/// constraints of a [`Problem`].
fn build_groups(
    constraints: Vec<Box<dyn Constraint>>,
    spans: &[Span],
    layer_values: &[Vec<isize>],
    number_layers: usize,
) -> Groups {
    // The kind of each constraint, as its position in the list of `for_each_kind!`.
    let kind_of = |constraint: &dyn Constraint| -> usize {
        kind_number(constraint).unwrap_or_else(|| {
            panic!(
                "cannot compile a `{}` into an MDD: unknown kind of constraint",
                constraint.name()
            )
        })
    };
    let kinds: Vec<usize> = constraints.iter().map(|c| kind_of(c.as_ref())).collect();
    // Groups in order of first appearance; each constraint's (group, member).
    let mut group_of_kind = [usize::MAX; NUMBER_KINDS];
    let mut sizes: Vec<usize> = vec![];
    let mut kind_of_group: Vec<usize> = vec![];
    let mut locate = Vec::with_capacity(constraints.len());
    for &kind in &kinds {
        if group_of_kind[kind] == usize::MAX {
            group_of_kind[kind] = sizes.len();
            sizes.push(0);
            kind_of_group.push(kind);
        }
        let group = group_of_kind[kind];
        locate.push((group, sizes[group]));
        sizes[group] += 1;
    }
    // Per layer, the group and column of the live constraints, in their order: a constraint's
    // column is the number of live members of its group before it.
    let live = |layer: usize, index: usize| is_live(spans[index], layer);
    let order_keys = (0..=number_layers)
        .map(|layer| {
            let mut columns = vec![0; sizes.len()];
            let mut keys = vec![];
            for (index, &(group, _)) in locate.iter().enumerate() {
                if live(layer, index) {
                    keys.push((group, columns[group]));
                    columns[group] += 1;
                }
            }
            keys
        })
        .collect();
    let mut members: Vec<Vec<Box<dyn Constraint>>> = (0..sizes.len()).map(|_| vec![]).collect();
    let mut member_spans: Vec<Vec<Span>> = vec![vec![]; sizes.len()];
    for (index, constraint) in constraints.into_iter().enumerate() {
        let group = locate[index].0;
        members[group].push(constraint);
        member_spans[group].push(spans[index]);
    }
    let groups = members
        .iter()
        .enumerate()
        .map(|(group, constraints)| {
            new_group(
                kind_of_group[group],
                constraints,
                &member_spans[group],
                layer_values,
                number_layers,
            )
        })
        .collect();
    (groups, locate, order_keys)
}

/// A list per layer of the diagram.
type PerLayer<T> = Vec<Vec<T>>;

/// What one sweep of `refine` did: whether it split a node, and whether it had to merge nodes
/// that were not equivalent.
struct Sweep {
    /// A node was split in some layer.
    split: bool,
    /// A layer had to be merged down to the width with a loss.
    merged_lossily: bool,
}

/// What `refine` does after a sweep (see `Compiler::after_sweep`).
enum AfterSweep {
    /// Another sweep.
    Continue,
    /// Nothing more to do: hand the diagram over.
    Stop,
    /// The constraints have no solution: the diagram has been cleared.
    Unsat,
}

/// The first and the last layer of the scope of a constraint, or `None` for an empty scope.
type Span = Option<(usize, usize)>;

/// True if a constraint whose scope spans `span` has its properties stored at `layer`: there is a
/// layer of its scope above `layer`, and one at or below it (see "Live properties" in the module
/// documentation).
fn is_live(span: Span, layer: usize) -> bool {
    matches!(span, Some((first, last)) if first < layer && layer <= last)
}

/// What `build_groups` returns: the groups, the group and position of each constraint, and per
/// layer the group and column of each live constraint.
type Groups = (Vec<Kind>, Vec<(usize, usize)>, PerLayer<(usize, usize)>);

/// `clean` compacts once the stale nodes or edges exceed 1/2 of the active ones. A pressure
/// threshold, as the decision-diagram packages use (CUDD collects only past a dead fraction of
/// its node table): the cost of a collection must buy a proportional reduction of the walks that
/// pay for the stale entries. Tuned on the gcol instances: 1/2 beat 1/4 and 1/8 there.
const CLEAN_FRACTION: usize = 2;

/// The value of an entry of `Compiler::row_hashes` that has to be recomputed. A computed hash
/// that happens to be this value is stored as 1 instead (see `Compiler::row_hash`).
const UNKNOWN_HASH: u64 = 0;

/// The numbering that a compaction gives the `len` elements of a vector: the elements for
/// which `keep` holds get the positions 0, 1, ... in their order, the others none. Returns it
/// with the number of elements kept.
fn numbering(len: usize, keep: impl Fn(usize) -> bool) -> (Vec<Option<usize>>, usize) {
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
fn apply_numbering<T>(items: &mut Vec<T>, remap: &[Option<usize>], kept: usize, width: usize) {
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

/// Deactivates `node` and all its listed edges, then removes in turn every neighbour left without
/// an active parent or child, since such a node is on no root-to-sink path. Does nothing if the
/// node is already inactive. The deactivated edges stay listed until the next compaction.
fn remove_node(mdd: &mut Mdd, node: NodeIndex) {
    if !mdd[node].is_active() {
        return;
    }
    mdd.deactivate_node(node);
    for i in 0..mdd[node].number_listed_parents() {
        let edge = mdd[node].parent_edge_at(i);
        let parent = mdd[edge].from();
        mdd.deactivate_edge(edge);
        if mdd[parent].number_children() == 0 {
            remove_node(mdd, parent);
        }
    }
    for i in 0..mdd[node].number_listed_children() {
        let edge = mdd[node].child_edge_at(i);
        let child = mdd[edge].to();
        mdd.deactivate_edge(edge);
        if mdd[child].number_parents() == 0 {
            remove_node(mdd, child);
        }
    }
}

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
    /// Creates the diagram of `constraints` (indices into `problem`) and propagates them once.
    ///
    /// # Panics
    ///
    /// - If a constraint is of a kind the compiler does not know (see `for_each_kind!`), which
    ///   cannot happen for the constraints of this crate.
    /// - If two constraints ask for contradictory sequences of their variables (two `Regular`
    ///   over the same variables in different orders, say): no branching order satisfies both.
    /// - If the heuristic is invalid for `problem`: a `Custom` order that is not a permutation of
    ///   the variables in the scope of `constraints`, or `MostLikely` probabilities that are not a
    ///   distribution over each domain.
    pub fn new(
        problem: Arc<Problem>,
        heuristic: CompilationHeuristic,
        constraints: &[ConstraintIndex],
    ) -> Self {
        let CompilationHeuristic {
            ordering,
            merge: merge_heuristic,
            selection: select_heuristic,
        } = heuristic;
        merge_heuristic.check(&problem);
        let mut constraints = constraints
            .iter()
            .map(|&constraint| problem[constraint].clone() as Box<dyn Constraint>)
            .collect::<Vec<Box<dyn Constraint>>>();
        let order = Self::branching_order(&problem, &constraints, &ordering);
        let number_layers = order.len();
        // The constraints learn the order before the first property is created: the properties
        // of some of them (e.g., Table) are built from it.
        for constraint in constraints.iter_mut() {
            constraint.update_variable_ordering(&order);
        }
        // Where each constraint's properties are live, then its group: the kind is known from
        // here on, and the compiler never downcasts again.
        let (spans, full_pass) = Self::spans(&constraints, &order, number_layers);
        let layer_values: Vec<Vec<isize>> = order
            .iter()
            .map(|&variable| problem[variable].iter_domain().collect())
            .collect();
        let (groups, locate, order_keys) =
            build_groups(constraints, &spans, &layer_values, number_layers);
        let mut compiler = Self {
            mdd: Mdd::with_layers(problem, number_layers),
            groups,
            locate,
            full_pass,
            order_keys,
            row_hashes: vec![Vec::new(); number_layers + 1],
            neighbours: Vec::new(),
            merge_heuristic,
            select_heuristic,
        };
        compiler.mdd.order = order;
        compiler.build_width_one_diagram();
        compiler.propagate_constraints();
        if compiler.lost_root_or_sink() {
            compiler.unsat();
            return compiler;
        }
        compiler.force_clean();
        for layer in 0..compiler.mdd.number_layers() {
            compiler.update_exactness(layer);
        }
        #[cfg(debug_assertions)]
        compiler.check_invariants();
        compiler
    }

    /// The variables of the diagram in branching order: those in the scope of some of
    /// `constraints`, ordered by `ordering`, then repaired so that the constraints that need
    /// their variables in a given sequence (`Regular`, `Disjunctive`) get it.
    fn branching_order(
        problem: &Problem,
        constraints: &[Box<dyn Constraint>],
        ordering: &OrderingHeuristic,
    ) -> Vec<VariableIndex> {
        // The union of the scopes, in the order the variables are first met.
        let mut in_scope = vec![false; problem.number_variables()];
        let mut scope = vec![];
        for constraint in constraints {
            for variable in constraint.iter_scope() {
                if !in_scope[*variable] {
                    scope.push(variable);
                    in_scope[*variable] = true;
                }
            }
        }
        let order = ordering.get_order(problem, &scope);
        enforce_precedence_order(order, constraints)
    }

    /// Fills the empty layers of the diagram with the diagram of width 1: one node per layer, and
    /// an edge for every value of each layer's variable between consecutive nodes. It holds every
    /// assignment, and the first propagation removes what the constraints rule out.
    fn build_width_one_diagram(&mut self) {
        for layer in 0..self.mdd.number_layers() {
            self.add_node(layer);
        }
        for layer in 0..self.mdd.number_layers() - 1 {
            let (source, target) = (NodeIndex(layer, 0), NodeIndex(layer + 1, 0));
            let variable = self.mdd.order[layer];
            for value in (0..self.mdd.problem[variable].domain_size()).map(ValueIndex) {
                self.add_edge(layer, source, target, value);
            }
        }
    }

    /// The constraints whose properties are stored at `layer`, in their order: the live ones
    /// (see "Live properties" in the module documentation).
    #[cfg(test)]
    fn live_constraints(&self, layer: usize) -> Vec<ConstraintIndex> {
        (0..self.locate.len())
            .filter(|&c| {
                let (group, member) = self.locate[c];
                group!(&self.groups[group], |group| group.live[layer]
                    .binary_search(&(member as u32))
                    .is_ok())
            })
            .map(ConstraintIndex)
            .collect()
    }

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
                    (from.0, to.0),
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

    /// The first and last layer of the scope of each constraint (`None` for an empty scope, which
    /// is never folded nor filtered), and per layer the constraints the full bottom-up pass visits:
    /// those live at the layer and those whose scope contains it, in their order.
    fn spans(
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
                    .iter_scope()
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

    /// The diagram as it is now. It is a relaxation of the constraints' solutions, tighter after
    /// each [`Compiler::refine`].
    pub fn mdd(&self) -> &Mdd {
        &self.mdd
    }

    /// Gives the diagram away and drops everything that only the compilation needed: the
    /// constraints, their properties and the heuristics. The diagram cannot be refined any more.
    pub fn into_mdd(self) -> Mdd {
        self.mdd
    }

    /// Turns the diagram into the unsatisfiable one: nothing is kept, no layer, no node, no edge,
    /// no order and no property, so that [`Mdd::is_unsat`] holds. This is the only place that
    /// decides what an unsatisfiable diagram looks like; call it as soon as the constraints are
    /// found to have no solution.
    fn unsat(&mut self) {
        self.mdd.clear();
        self.row_hashes.clear();
        for kind in &mut self.groups {
            group!(mut kind, |group| group.clear());
        }
    }

    /// Adds a node to `layer` and returns its index. Its properties start at the identity of the
    /// constraints, except those of the root (top-down) and of the sink (bottom-up), which start
    /// at the empty property: the empty path.
    fn add_node(&mut self, layer: usize) -> NodeIndex {
        let index = NodeIndex(layer, self.mdd.nodes[layer].len());
        let node = Node::new(layer, false);
        self.mdd.nodes[layer].push(node);
        self.row_hashes[layer].push(UNKNOWN_HASH);
        self.mdd.active_nodes += 1;

        for kind in &mut self.groups {
            group!(mut kind, |group| group.push_node(layer));
        }
        index
    }

    /// Adds an edge from `from` (in `layer`) to `to` (in the next layer) labelled with the value
    /// `assignment` of the variable of `layer`, and registers it on both endpoints.
    fn add_edge(&mut self, layer: usize, from: NodeIndex, to: NodeIndex, assignment: ValueIndex) {
        let edge_index = EdgeIndex(layer, self.mdd.edges[layer].len());
        self.mdd[from].add_child_edge(edge_index);
        self.mdd[to].add_parent_edge(edge_index);
        let edge = Edge::new(from, to, assignment);
        self.mdd.edges[layer].push(edge);
        self.mdd.active_edges += 1;
    }

    /// True if propagation removed the root or the sink: no path is left, the constraints have
    /// no solution, and the caller must call [`Compiler::unsat`].
    fn lost_root_or_sink(&self) -> bool {
        !self.mdd[self.mdd.root()].is_active() || !self.mdd[self.mdd.sink()].is_active()
    }

    /// Number of constraints compiled in this diagram.
    pub fn number_constraints(&self) -> usize {
        self.locate.len()
    }

    // --- split and refine strategy ---- //

    /// Tightens the diagram by splitting the nodes that mix paths of different states, with at
    /// most `max_width` nodes per layer and in at most `max_iterations` passes of the fix-point
    /// loop (a pass visits every layer once, see "Refinement" in the module documentation).
    /// `usize::MAX` for `max_iterations` runs the loop until nothing more can be split.
    ///
    /// The later passes tighten the diagram little for what they cost, so a limit trades a looser
    /// diagram, still a valid relaxation, for time. It is chosen at each call: a solver can refine
    /// to a small width with many passes, then to a large one with a few. The relaxed flags of the
    /// diagram are up to date when it returns.
    ///
    /// # Panics
    ///
    /// - If `max_iterations` is 0, which would make the call do nothing: do not call it instead.
    /// - If `max_width` is 0: a layer cannot be merged down to no node.
    pub fn refine(&mut self, max_width: usize, max_iterations: usize) {
        assert!(
            max_iterations >= 1,
            "max_iterations must be at least 1: with 0 passes `refine` would do nothing"
        );
        assert!(
            max_width >= 1,
            "max_width must be at least 1: a layer cannot have no node"
        );
        if self.mdd.is_unsat() {
            return;
        }
        let mut merged_lossily = false;
        let mut seen_fingerprints: HashSet<u64> = HashSet::default();
        seen_fingerprints.insert(self.fingerprint());
        for _ in 0..max_iterations {
            let Some(sweep) = self.sweep(max_width) else {
                return; // Unsatisfiable: the diagram has been cleared.
            };
            merged_lossily |= sweep.merged_lossily;
            match self.after_sweep(sweep.split, merged_lossily, &mut seen_fingerprints) {
                AfterSweep::Continue => {}
                AfterSweep::Stop => break,
                AfterSweep::Unsat => return,
            }
        }
        // Handover: the readers of a finished diagram walk its listed nodes and edges.
        self.force_clean();
        #[cfg(debug_assertions)]
        self.check_invariants();
    }

    /// One pass of `refine` over the layers between the root and the sink, from the top: in each
    /// layer that is not full, splits one node, propagates, merges back to `max_width` and
    /// compacts (see [`Compiler::refine_layer`]); then updates the relaxed flags of the layer,
    /// which the next layers read. Returns what the pass did, or `None` if the diagram turned out
    /// to be unsatisfiable (it is then cleared).
    fn sweep(&mut self, max_width: usize) -> Option<Sweep> {
        let mut sweep = Sweep {
            split: false,
            merged_lossily: false,
        };
        let select_heuristic = self.select_heuristic;
        for layer in 1..self.mdd.nodes.len() - 1 {
            // Inactive nodes of previous splits are dropped once per sweep, so the width check
            // counts the active ones.
            if self.mdd.number_active_nodes_in_layer(layer) != max_width
                && let Some(node) = select_heuristic.select_node(self, layer)
            {
                sweep.split = true;
                sweep.merged_lossily |= self.refine_layer(node, max_width)?;
            }
            self.update_exactness(layer);
        }
        self.update_exactness(self.mdd.nodes.len() - 1);
        // The split layers were compacted as they went; what filtering and merging left
        // elsewhere is collected here once it is a sizeable part of the diagram.
        self.clean();
        Some(sweep)
    }

    /// Splits `node`, propagates the change, collapses its layer and merges it back to at most
    /// `max_width` nodes, then compacts the layer. Returns whether a lossy merge was needed, or
    /// `None` if the diagram turned out to be unsatisfiable (it is then cleared).
    fn refine_layer(&mut self, node: NodeIndex, max_width: usize) -> Option<bool> {
        let layer = node.0;
        let new_nodes = self.split_node(node);
        for &new_node in &new_nodes {
            self.mdd[new_node].set_property_flag();
        }
        let deepest_touched = self.update_top_down(layer);
        for &new_node in &new_nodes {
            self.mdd[new_node].set_property_flag();
        }
        self.update_bottom_up(deepest_touched);
        if self.lost_root_or_sink() {
            self.unsat();
            return None;
        }
        // Merge the equivalent nodes, then the others down to the width.
        let merged = self.collapse(layer);
        self.repair_after_merges(&merged);
        let merged = self.merge_layer(layer, max_width);
        let merged_lossily = !merged.is_empty();
        self.repair_after_merges(&merged);
        if self.lost_root_or_sink() {
            self.unsat();
            return None;
        }
        // The split pushed one row per new node into every property table of the layer: compact
        // the layer now and give that memory back.
        self.compact_around(layer);
        Some(merged_lossily)
    }

    /// Decides whether `refine` goes on after a sweep that split something (`split`), given
    /// whether a lossy merge happened during this call and the fingerprints seen so far.
    ///
    /// While nodes are split and the diagram is new, it goes on. When nothing more is split, or
    /// the diagram comes back to one seen before (going in circles), it settles: settling tightens
    /// what the incremental updates left coarse, and finer properties can allow more splits. So
    /// it goes on if settling gave a new diagram, which the fingerprint detects even when only
    /// properties changed, unless it was going in circles or a lossy merge happened (the diagram
    /// then keeps moving without settling).
    fn after_sweep(
        &mut self,
        split: bool,
        merged_lossily: bool,
        seen_fingerprints: &mut HashSet<u64>,
    ) -> AfterSweep {
        let cycled = split && !seen_fingerprints.insert(self.fingerprint());
        if split && !cycled {
            return AfterSweep::Continue;
        }
        self.settle();
        if self.mdd.is_unsat() {
            return AfterSweep::Unsat;
        }
        if cycled || merged_lossily || !seen_fingerprints.insert(self.fingerprint()) {
            AfterSweep::Stop
        } else {
            AfterSweep::Continue
        }
    }

    /// Recomputes every property from the paths the diagram holds now, removes the edges they
    /// invalidate, until no more is removed, and collapses the nodes that became alike. If the
    /// diagram turns out to be unsatisfiable, clears it.
    ///
    /// The incremental updates of `refine` do not follow every change: an edge removed above a
    /// node, for instance, does not make the properties below it recomputed, so they can stay
    /// coarser than the paths they summarise (never finer, which would lose solutions). The
    /// diagram is then still a valid relaxation, but a looser one than its properties allow:
    /// settling makes them exact again.
    ///
    /// It may tighten properties without removing a node or an edge, and tighter properties can
    /// make a node splittable again; so `refine` does not judge by the size of the diagram whether
    /// settling changed something, but by its fingerprint, which hashes the properties too.
    fn settle(&mut self) {
        let active_edges = |compiler: &Self| -> usize {
            compiler
                .mdd
                .edges
                .iter()
                .flatten()
                .filter(|edge| edge.is_active())
                .count()
        };
        loop {
            let edges = active_edges(self);
            self.propagate_constraints();
            if self.lost_root_or_sink() {
                self.unsat();
                return;
            }
            if active_edges(self) == edges {
                break;
            }
        }
        self.clean();
        for layer in 1..self.mdd.nodes.len() - 1 {
            let merged = self.collapse(layer);
            self.repair_after_merges(&merged);
        }
        if self.lost_root_or_sink() {
            self.unsat();
            return;
        }
        self.clean();
        for layer in 0..self.mdd.nodes.len() {
            self.update_exactness(layer);
        }
    }

    /// A hash of the diagram: for each layer, the row hashes of its active nodes, with where their
    /// active child edges lead, combined without regard to their order; the layers are then
    /// combined in order. `refine` uses it to notice that it is going in circles, so a sweep that
    /// only moves an edge must change it: that is progress.
    fn fingerprint(&mut self) -> u64 {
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

    /// Sets the relaxed flag of the nodes of `layer` from their top-down properties and the flags
    /// of their parents, which must be up to date.
    fn update_exactness(&mut self, layer: usize) {
        for index in 0..self.mdd.nodes[layer].len() {
            let node = NodeIndex(layer, index);
            if !self.mdd[node].is_active() {
                continue;
            }
            // Nothing is decided after the sink, so the states of its paths do not matter.
            let is_sink = layer == self.mdd.nodes.len() - 1;
            let single_state = self
                .groups
                .iter()
                .all(|kind| group!(kind, |group| group.single_state(layer, index)));
            let relaxed = layer != 0
                && (self
                    .mdd
                    .active_parents(node)
                    .any(|edge| self.mdd[self.mdd[edge].from()].is_relaxed())
                    || (!is_sink && !single_state));
            self.mdd[node].set_relaxed(relaxed);
        }
    }

    /// True if splitting `node` would separate paths that its properties mix: it has at least two
    /// parent edges and, for some constraint, they do not all bring the same top-down property.
    /// The heuristic that selects the node to split only chooses among these. A node whose
    /// parents agree, or that has a single parent, gains nothing from a split: its copies would
    /// have the same properties, and `collapse` would merge them back.
    pub(crate) fn is_splittable(&mut self, node: NodeIndex) -> bool {
        if self.mdd[node].number_parents() < 2 {
            return false;
        }
        // Only the live properties count (see "Live properties"). The
        // first active parent seeds the constraint's comparison buffer, the others are compared
        // against it through the tables' two scratch properties: this allocates nothing.
        let mut seeded = false;
        for i in 0..self.mdd[node].number_listed_parents() {
            let edge = self.mdd[node].parent_edge_at(i);
            if !self.mdd[edge].is_active() {
                continue;
            }
            let mut differs = false;
            for kind in &mut self.groups {
                group!(mut kind, |group| {
                    if !seeded {
                        group.through_edge(&self.mdd, edge, node.0, true);
                    } else {
                        group.through_edge(&self.mdd, edge, node.0, false);
                        differs |= !group.scratches_agree(node.0);
                    }
                });
            }
            if seeded && differs {
                return true;
            }
            seeded = true;
        }
        false
    }

    /// Splits `node` by the top-down property its parent edges bring, and returns the nodes it
    /// leaves (the original first). Parent edges that bring the same property, for every
    /// constraint live at the node's layer, form a class; the class of the first active
    /// parent edge stays on the original node, and every other class gets one new node with a copy
    /// of every active child edge of the original. Each parent edge but the first is deactivated
    /// and replaced by a new edge, with the same value, into its class's node. The properties of
    /// the new nodes are not computed here: they start at the identity, and the caller must flag
    /// them and propagate.
    ///
    /// One node per class rather than per parent edge: the copies of a class would get equal
    /// top-down properties, and the same children so equal bottom-up ones, so `collapse` would
    /// merge them right back, but only after each had been pushed into the table of every
    /// constraint, propagated and merged. The diagram is the same as with one copy per parent
    /// edge followed by `collapse`: the class nodes come in the order the first copy of each
    /// class would have, and every node lists its edges in the order the merges would have
    /// left them (see "Refinement" in the module documentation). This follows the refinement of
    /// Hadžić et al. (CP 2008), which splits a node by the equivalence classes of its incoming
    /// partial assignments.
    fn split_node(&mut self, node: NodeIndex) -> Vec<NodeIndex> {
        let mut nodes = vec![node];
        let NodeIndex(layer, _) = node;
        // Snapshot the active parent edges: the list also holds deactivated ones waiting for
        // `clean`, and it is rewritten below.
        let parent_edges: Vec<EdgeIndex> = self.mdd.active_parents(node).collect();
        let Some(&first) = parent_edges.first() else {
            return nodes;
        };
        let outgoing_assignments = self
            .mdd
            .active_children(node)
            .map(|edge| (self.mdd[edge].to(), self.mdd[edge].assignment()))
            .collect::<Vec<(NodeIndex, ValueIndex)>>();
        // The classes found so far: the hash of the property their edges bring, an edge of the
        // class to compare with, and the node that receives them. The first is the original's.
        let mut classes: Vec<(u64, EdgeIndex, NodeIndex)> =
            vec![(self.through_edge_hash(first, layer), first, node)];
        let mut by_hash = FxHashMap::<u64, Vec<usize>>::default();
        by_hash.entry(classes[0].0).or_default().push(0);
        // Same order as one copy per edge: from the last parent edge to the second.
        for &edge in parent_edges.iter().skip(1).rev() {
            let hash = self.through_edge_hash(edge, layer);
            let candidates = by_hash.get(&hash).cloned().unwrap_or_default();
            let existing = candidates
                .into_iter()
                .find(|&class| self.same_through_edge(classes[class].1, edge, layer));
            let target = match existing {
                Some(class) => classes[class].2,
                None => {
                    let new_node = self.add_node(layer);
                    nodes.push(new_node);
                    for (child, outgoing_assignment) in outgoing_assignments.iter().copied() {
                        self.add_edge(layer, new_node, child, outgoing_assignment);
                    }
                    by_hash.entry(hash).or_default().push(classes.len());
                    classes.push((hash, edge, new_node));
                    new_node
                }
            };
            let from = self.mdd[edge].from();
            let assignment = self.mdd[edge].assignment();
            self.add_edge(layer - 1, from, target, assignment);
            self.mdd.deactivate_edge(edge);
        }
        // The original keeps its first parent edge, then the new edges of its class in the order
        // they were made (the deactivated ones are dropped from its list).
        let kept: Vec<EdgeIndex> = self.mdd.active_parents(node).collect();
        debug_assert_eq!(kept.first(), Some(&first));
        self.mdd[node].keep_only_parent_edges(&kept);
        nodes
    }

    /// Writes into the scratch property of each constraint live at `layer` the
    /// property that the parent edge `edge` (into `layer`) brings to its child, and returns a hash
    /// of them all. Two edges that bring equal properties have equal hashes.
    fn through_edge_hash(&mut self, edge: EdgeIndex, layer: usize) -> u64 {
        // Only a bucket: the class is confirmed by `same_through_edge`, so a fast hash is enough.
        let mut hasher = FxHasher::default();
        for kind in &mut self.groups {
            group!(mut kind, |group| {
                group.through_edge(&self.mdd, edge, layer, false);
                group.hash_scratch(layer, &mut hasher);
            });
        }
        hasher.finish()
    }

    /// True if the parent edges `a` and `b` (into `layer`) bring equal properties for every
    /// constraint live at `layer`, as `collapse` compares them.
    fn same_through_edge(&mut self, a: EdgeIndex, b: EdgeIndex, layer: usize) -> bool {
        self.groups.iter_mut().all(|kind| {
            group!(mut kind, |group| {
                group.through_edge(&self.mdd, a, layer, true);
                group.through_edge(&self.mdd, b, layer, false);
                group.scratches_agree(layer)
            })
        })
    }

    /// Recomputes every node's top-down and bottom-up constraint properties, then removes any
    /// edge that `is_assignment_invalid` rules out given the freshly recomputed properties on
    /// both of its endpoints.
    ///
    /// The two passes must run in this order: bottom-up filtering compares a node's *already
    /// up to date* top-down property against its child's freshly-computed bottom-up property,
    /// so the top-down pass has to be complete first.
    pub(crate) fn propagate_constraints(&mut self) {
        self.update_top_down_properties();
        self.update_bottom_up_properties_and_filter_edges();
        // Every row may have changed: the full passes do not report which.
        for hashes in &mut self.row_hashes {
            hashes.fill(UNKNOWN_HASH);
        }
    }

    /// Recomputes the top-down properties of the flagged nodes, layer by layer from `start_layer`
    /// (but at least the first layer after the root), and filters the edges that leave the nodes
    /// whose property changed. Flags the children of a changed node for the next layer, and the
    /// node itself for `update_bottom_up`. Stops at the first layer where no node changed and none is flagged in the next one.
    /// Returns the deepest layer where one did. See the module documentation.
    fn update_top_down(&mut self, start_layer: usize) -> usize {
        let mut deepest_changed_layer = start_layer.max(1) - 1;
        for layer in start_layer.max(1)..self.mdd.nodes.len() {
            let mut any_changed = false;
            for index in 0..self.mdd.nodes[layer].len() {
                let target = NodeIndex(layer, index);
                if !self.mdd[target].is_property_flag() {
                    continue;
                }
                self.mdd[target].unset_property_flag();
                if !self.mdd[target].is_active() {
                    continue;
                }
                let mut changed = false;
                for kind in &mut self.groups {
                    changed |= group!(mut kind, |group| group.fold_parents(&self.mdd, target));
                }
                if !changed {
                    continue;
                }
                self.row_hashes[layer][index] = UNKNOWN_HASH;
                any_changed = true;
                deepest_changed_layer = deepest_changed_layer.max(layer);
                if layer < self.mdd.nodes.len() - 1 {
                    let mut children_before = std::mem::take(&mut self.neighbours);
                    children_before.clear();
                    children_before.extend(
                        self.mdd
                            .active_children(target)
                            .map(|edge| self.mdd[edge].to()),
                    );
                    for kind in &self.groups {
                        group!(kind, |group| {
                            group.filter(&mut self.mdd, target, &group.top_down_filters[layer])
                        });
                    }
                    for &child in &children_before {
                        if self.mdd[child].is_active() {
                            self.mdd[child].set_property_flag();
                        }
                    }
                    self.neighbours = children_before;
                }
                self.mdd[target].set_property_flag();
            }
            if !any_changed && !self.has_flagged_node(layer + 1) {
                break;
            }
        }
        deepest_changed_layer
    }

    /// Recomputes the bottom-up properties of the flagged nodes, layer by layer upwards from
    /// `start_layer` (at most the layer before the sink), and filters the edges that leave them.
    /// Flags the parents of a node whose property changed, or that was removed. Stops at the first
    /// layer where no node changed and none is flagged in the next one. See the module
    /// documentation.
    fn update_bottom_up(&mut self, start_layer: usize) {
        for layer in (0..=start_layer.min(self.mdd.nodes.len() - 2)).rev() {
            let mut any_changed = false;
            for index in 0..self.mdd.nodes[layer].len() {
                let target = NodeIndex(layer, index);
                if !self.mdd[target].is_property_flag() {
                    continue;
                }
                self.mdd[target].unset_property_flag();
                if !self.mdd[target].is_active() {
                    continue;
                }
                let mut changed = false;
                for kind in &mut self.groups {
                    changed |= group!(mut kind, |group| group.fold_children(&self.mdd, target));
                }
                if changed {
                    self.row_hashes[layer][index] = UNKNOWN_HASH;
                }
                let mut parents_before = std::mem::take(&mut self.neighbours);
                parents_before.clear();
                if layer > 0 {
                    parents_before.extend(
                        self.mdd
                            .active_parents(target)
                            .map(|edge| self.mdd[edge].from()),
                    );
                }
                for kind in &self.groups {
                    group!(kind, |group| {
                        group.filter(&mut self.mdd, target, &group.bottom_up_filters[layer])
                    });
                }
                let target_removed = !self.mdd[target].is_active();
                if changed || target_removed {
                    any_changed = true;
                    for &parent in &parents_before {
                        if self.mdd[parent].is_active() {
                            self.mdd[parent].set_property_flag();
                        }
                    }
                }
                self.neighbours = parents_before;
            }
            if !any_changed && (layer == 0 || !self.has_flagged_node(layer - 1)) {
                break;
            }
        }
    }

    /// Whether a node of `layer` is flagged for a property update. False beyond the last layer.
    fn has_flagged_node(&self, layer: usize) -> bool {
        self.mdd
            .nodes
            .get(layer)
            .is_some_and(|nodes| nodes.iter().any(|node| node.is_property_flag()))
    }

    /// Recomputes `top_down_properties` for every layer but the root (layer 0), whose top-down
    /// property is permanently `empty_property()` - see `add_node`.
    fn update_top_down_properties(&mut self) {
        for layer in 1..self.mdd.nodes.len() {
            for i in 0..self.mdd.nodes[layer].len() {
                if !self.mdd.nodes[layer][i].is_active() {
                    continue;
                }
                let target = NodeIndex(layer, i);
                for kind in &mut self.groups {
                    group!(mut kind, |group| group.fold_parents(&self.mdd, target));
                }
            }
        }
    }

    /// Recomputes `bottom_up_properties` for every layer but the sink, whose bottom-up property
    /// is permanently `empty_property()`. Once a node's bottom-up property (and its children's,
    /// since the pass runs layer by layer from the sink up) is up to date, edges out of it are
    /// filtered against the constraints in scope at that layer.
    fn update_bottom_up_properties_and_filter_edges(&mut self) {
        for layer in (0..self.mdd.nodes.len() - 1).rev() {
            for node_index in 0..self.mdd.nodes[layer].len() {
                let target = NodeIndex(layer, node_index);
                if !self.mdd[target].is_active() {
                    continue;
                }
                // Constraint by constraint, in their order: the filtering of one constraint
                // removes children that the folds of the next ones then no longer see.
                for position in 0..self.full_pass[layer].len() {
                    let (group_index, member) = self.locate[self.full_pass[layer][position].0];
                    group!(mut &mut self.groups[group_index], |group| {
                        group.full_pass_member(&mut self.mdd, target, member as u32)
                    });
                }
            }
        }
    }

    /// Merges, in `layer`, the nodes whose top-down and bottom-up properties are all equal. The
    /// merge loses nothing: the nodes are interchangeable for every constraint. Returns the nodes
    /// that took over others, see [`Compiler::merge_nodes`].
    fn collapse(&mut self, layer: usize) -> Vec<NodeIndex> {
        self.refresh_row_hashes(layer);
        let active = self.mdd.number_active_nodes_in_layer(layer);
        // The primaries found so far, chained by hash in position order: `first[hash]` is the
        // earliest, `next[k]` the one after `primaries[k]` with the same hash.
        let mut first =
            FxHashMap::<u64, usize>::with_capacity_and_hasher(active, Default::default());
        let mut last: Vec<usize> = Vec::with_capacity(active);
        let mut primaries: Vec<usize> = Vec::with_capacity(active);
        let mut next: Vec<usize> = Vec::with_capacity(active);
        let mut merges: Vec<(NodeIndex, NodeIndex)> = vec![];
        for index in 0..self.mdd.nodes[layer].len() {
            if !self.mdd.nodes[layer][index].is_active() {
                continue;
            }
            let hash = self.row_hashes[layer][index];
            let head = first.get(&hash).copied();
            // The first primary with equal properties, as the first node seen with them.
            let mut candidate = head;
            let mut found = None;
            while let Some(k) = candidate {
                if self.same_nodes(layer, primaries[k], index) {
                    found = Some(primaries[k]);
                    break;
                }
                candidate = (next[k] != usize::MAX).then_some(next[k]);
            }
            match found {
                Some(primary) => merges.push((NodeIndex(layer, index), NodeIndex(layer, primary))),
                None => {
                    let k = primaries.len();
                    primaries.push(index);
                    next.push(usize::MAX);
                    match head {
                        // Append at the end of the chain, so that it stays in position order.
                        Some(h) => {
                            let tail = last[h];
                            next[tail] = k;
                            last[h] = k;
                            last.push(k);
                        }
                        None => {
                            first.insert(hash, k);
                            last.push(k);
                        }
                    }
                }
            }
        }
        let mut merged = vec![];
        for (node, primary_node) in merges {
            merged.extend(self.merge_nodes(node, primary_node));
        }
        merged
    }

    /// True if the nodes at positions `a` and `b` of `layer` have equal live properties in every
    /// group, both directions: they are interchangeable for every constraint.
    fn same_nodes(&self, layer: usize, a: usize, b: usize) -> bool {
        self.groups
            .iter()
            .all(|kind| group!(kind, |group| group.same_nodes(layer, a, b)))
    }

    /// The hash of the live properties of the node at `position` of `layer`, computed afresh.
    /// Never `UNKNOWN_HASH`.
    fn row_hash(&self, layer: usize, position: usize) -> u64 {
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
    fn refresh_row_hashes(&mut self, layer: usize) {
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

    /// Merges the nodes of `layer` that the merge heuristic picks until at most `max_width` remain.
    /// The heuristic is only consulted when the layer has more active nodes than that. Returns the
    /// nodes that took over others, see [`Compiler::merge_nodes`].
    fn merge_layer(&mut self, layer: usize, max_width: usize) -> Vec<NodeIndex> {
        let active_nodes = self.mdd.number_active_nodes_in_layer(layer);
        if active_nodes <= max_width {
            return vec![];
        }
        let groups = self.merge_heuristic.group_nodes(self, layer, max_width);
        let mut merged = vec![];
        for group in groups {
            if let Some((&into, froms)) = group.split_first() {
                for &from in froms {
                    merged.extend(self.merge_nodes(from, into));
                }
            }
        }
        merged
    }

    /// Merges `from` into `into`: the parent edges of `from` now enter `into`, its child edges are
    /// moved, dropped or, where `into` has an edge of the same value towards another child, cause
    /// those two children to be merged in turn. The properties are joined and `from` is
    /// deactivated. Whether the result is relaxed is not decided here: see
    /// [`Compiler::update_exactness`]. See the module documentation.
    ///
    /// Returns the nodes that took over others (`into`, and the children merged in turn), which
    /// may have been merged away since: the properties of what lies above and below them are
    /// to be repaired by [`Compiler::repair_after_merges`].
    fn merge_nodes(&mut self, from: NodeIndex, into: NodeIndex) -> Vec<NodeIndex> {
        let mut worklist = vec![(from, into)];
        let mut took_over = vec![];
        // Nodes merged away so far, with the node that took them over. An entry of the worklist
        // can name a node that an earlier entry has already absorbed: it is followed to the node
        // that holds its paths now, since merging into a deactivated node would lose them.
        let mut absorbed = FxHashMap::<NodeIndex, NodeIndex>::default();
        while let Some((from, into)) = worklist.pop() {
            let resolve = |mut node: NodeIndex| {
                while let Some(&next) = absorbed.get(&node) {
                    node = next;
                }
                node
            };
            let (from, into) = (resolve(from), resolve(into));
            if from == into {
                continue;
            }
            took_over.push(into);
            for i in 0..self.mdd[from].number_listed_parents() {
                let edge = self.mdd[from].parent_edge_at(i);
                if !self.mdd[edge].is_active() {
                    continue;
                }
                self.mdd[edge].set_to(into);
                self.mdd[into].add_parent_edge(edge);
            }

            let mut existing_children = FxHashMap::<ValueIndex, NodeIndex>::default();
            for i in 0..self.mdd[into].number_listed_children() {
                let edge = self.mdd[into].child_edge_at(i);
                if !self.mdd[edge].is_active() {
                    continue;
                }
                existing_children.insert(self.mdd[edge].assignment(), self.mdd[edge].to());
            }

            for i in 0..self.mdd[from].number_listed_children() {
                let edge = self.mdd[from].child_edge_at(i);
                if !self.mdd[edge].is_active() {
                    continue;
                }
                let assignment = self.mdd[edge].assignment();
                let child = self.mdd[edge].to();
                match existing_children.get(&assignment).copied() {
                    None => {
                        self.mdd[edge].set_from(into);
                        self.mdd[into].add_child_edge(edge);
                        existing_children.insert(assignment, child);
                    }
                    Some(existing_child) if existing_child == child => {
                        self.mdd.deactivate_edge(edge);
                    }
                    Some(existing_child) => {
                        self.mdd.deactivate_edge(edge);
                        worklist.push((child, existing_child));
                    }
                }
            }
            for kind in &mut self.groups {
                group!(mut kind, |group| group.merge_nodes(from.0, from.1, into.1));
            }
            self.row_hashes[into.0][into.1] = UNKNOWN_HASH;
            self.mdd.deactivate_node(from);
            absorbed.insert(from, into);
        }
        took_over
    }

    /// Recomputes properties of nodes impacted by a merge operation. When merging nodes, their
    /// properties are merge using the relaxation operators (when they are not equivalent);
    /// however, this changes the properties of the nodes above and below them in the diagram.
    /// Propagating constraint on these tighter properties may lead to unwanted edge removal and
    /// lead to loss of solutions.
    fn repair_after_merges(&mut self, took_over: &[NodeIndex]) {
        let took_over: Vec<NodeIndex> = took_over
            .iter()
            .copied()
            .filter(|&node| self.mdd[node].is_active())
            .collect();
        let (Some(first), Some(last)) = (
            took_over.iter().map(|node| node.0).min(),
            took_over.iter().map(|node| node.0).max(),
        ) else {
            return;
        };
        for &node in &took_over {
            for edge in self.mdd[node].iter_children().collect::<Vec<_>>() {
                let child = self.mdd[edge].to();
                if self.mdd[edge].is_active() && self.mdd[child].is_active() {
                    self.mdd[child].set_property_flag();
                }
            }
        }
        let deepest_changed = self.update_top_down(first + 1).max(last);
        for &node in &took_over {
            if !self.mdd[node].is_active() {
                continue;
            }
            self.mdd[node].set_property_flag();
            for edge in self.mdd[node].iter_parents().collect::<Vec<_>>() {
                let parent = self.mdd[edge].from();
                if self.mdd[edge].is_active() && self.mdd[parent].is_active() {
                    self.mdd[parent].set_property_flag();
                }
            }
        }
        self.update_bottom_up(deepest_changed);
    }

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
    fn compact_around(&mut self, layer: usize) {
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
    fn compact_node_layer(&mut self, layer: usize) -> (Vec<Option<usize>>, usize) {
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
    fn compact_edge_layer(&mut self, layer: usize) -> (Vec<Option<usize>>, usize) {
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
    fn clean(&mut self) {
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
    fn force_clean(&mut self) {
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

    /// Appends to `out` the coordinates that place the properties of `node` in the state space
    /// of each compiled constraint: the keys of its top-down properties, then of its bottom-up
    /// ones, constraint by constraint. Used by `MergeHeuristic::StateSimilarity`.
    pub(crate) fn push_order_keys(&self, node: NodeIndex, out: &mut Vec<f64>) {
        // In the order of the constraints, which is the order the merge heuristic sorts on.
        for &(group_index, column) in &self.order_keys[node.0] {
            group!(&self.groups[group_index], |group| group
                .push_order_keys(node.0, node.1, column, out));
        }
    }
}

#[cfg(test)]
pub mod test_mdd {

    use crate::mdd::heuristics::*;
    use crate::mdd::*;
    use crate::modelling::*;
    use num_bigint::BigUint;
    use std::sync::Arc;

    pub fn get_all_solutions(mdd: &Mdd) -> Vec<Vec<isize>> {
        let mut solutions: Vec<Vec<isize>> = vec![];
        let mut current_solution: Vec<isize> = vec![0; mdd.number_layers() - 1];
        let root = NodeIndex(0, 0);
        _get_all_solutions(mdd, root, &mut solutions, &mut current_solution);
        solutions
    }

    fn _get_all_solutions(
        mdd: &Mdd,
        node: NodeIndex,
        solutions: &mut Vec<Vec<isize>>,
        current_solution: &mut Vec<isize>,
    ) {
        let NodeIndex(layer, _) = node;
        if layer == mdd.number_layers() - 1 {
            solutions.push(current_solution.clone());
            return;
        }
        let variable = mdd.decision_at_layer(layer);
        for edge in mdd[node].iter_children() {
            if mdd[edge].is_active() {
                let child = mdd[edge].to();
                let assignment = mdd.problem[variable].value(mdd[edge].assignment());
                current_solution[*variable] = assignment;
                _get_all_solutions(mdd, child, solutions, current_solution);
            }
        }
    }

    pub fn is_solution(solution: Vec<isize>, all_solutions: &[Vec<isize>]) -> bool {
        for sol in all_solutions.iter() {
            let mut eq = true;
            for i in 0..sol.len() {
                if sol[i] != solution[i] {
                    eq = false;
                    break;
                }
            }
            if eq {
                return true;
            }
        }
        false
    }

    #[test]
    pub fn mdd_creation() {
        let mut problem = Problem::default();
        let x = problem.add_variable(vec![0, 1]);
        let y = problem.add_variable(vec![0, 1]);
        let z = problem.add_variable(vec![0, 1, 2]);
        // Mdd::new's scope is the union of the *given* constraints' scopes, so an MDD covering
        // all 3 (otherwise free) variables needs a constraint that pulls them into scope. An
        // unbounded gcc (no value bounds at all) imposes no actual restriction - see
        // `test_no_bound_restriction` in gcc.rs for the same pattern - so it's a stand-in for
        // "no real constraint" that still lets every variable enumerate its full domain.
        gcc(&mut problem, vec![x, y, z], vec![]);

        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let compiler = Compiler::new(
            problem,
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &constraints,
        );
        let solutions = get_all_solutions(compiler.mdd());
        assert_eq!(solutions.len(), 2 * 2 * 3);
        assert!(is_solution(vec![0, 0, 0], &solutions));
        assert!(is_solution(vec![0, 0, 1], &solutions));
        assert!(is_solution(vec![0, 0, 2], &solutions));
        assert!(is_solution(vec![0, 1, 0], &solutions));
        assert!(is_solution(vec![0, 1, 1], &solutions));
        assert!(is_solution(vec![0, 1, 2], &solutions));
        assert!(is_solution(vec![1, 0, 0], &solutions));
        assert!(is_solution(vec![1, 0, 1], &solutions));
        assert!(is_solution(vec![1, 0, 2], &solutions));
        assert!(is_solution(vec![1, 1, 0], &solutions));
        assert!(is_solution(vec![1, 1, 1], &solutions));
        assert!(is_solution(vec![1, 1, 2], &solutions));
    }

    /// Regression test for `enforce_precedence_order`: `MinDomMaxLinked` has no notion of
    /// `Regular`'s required scope order, so without the repair pass in `Mdd::new`, a `Regular`
    /// constraint whose scope isn't the one `MinDomMaxLinked` would naturally pick first panics
    /// in `Regular::update_variable_ordering`. This inflates `vars[3]`'s constraint degree well
    /// above `vars[0..3]`'s so `MinDomMaxLinked`'s greedy score/tie-break picks `vars[3]` FIRST
    /// -- directly ahead of `vars[0]`, which the trivial automaton below requires to be branched
    /// before `vars[1]`, `vars[2]`, and `vars[3]`.
    #[test]
    pub fn min_dom_max_linked_repairs_order_for_regular_constraints() {
        let mut problem = Problem::default();
        let vars: Vec<VariableIndex> = (0..4).map(|_| problem.add_variable(vec![0, 1])).collect();
        // One state, self-loop on every value, always accepting: imposes no restriction on
        // solutions, only exercises the ordering requirement (vars[0] < vars[1] < vars[2] <
        // vars[3]).
        regular(
            &mut problem,
            vars.clone(),
            vec![vec![Some(0), Some(0)]],
            0,
            vec![0],
        );
        for _ in 0..3 {
            let dummy = problem.add_variable(vec![0, 1]);
            not_equals(&mut problem, dummy, vars[3]);
        }

        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        // Should not panic -- see the doc above.
        let compiler = Compiler::new(
            problem,
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &constraints,
        );

        let positions: Vec<usize> = (0..compiler.mdd().number_layers() - 1)
            .map(|layer| (compiler.mdd().decision_at_layer(layer), layer))
            .filter(|(v, _)| vars.contains(v))
            .map(|(_, layer)| layer)
            .collect();
        assert_eq!(positions.len(), vars.len());
        assert!(
            positions.windows(2).all(|w| w[0] < w[1]),
            "Regular's declared scope order was not respected: layers {positions:?}"
        );
    }

    /// Two `Regular` constraints declaring contradictory sequences over the same 2 variables
    /// (v0 before v1, and v1 before v0) is a genuine modelling conflict no variable ordering can
    /// satisfy -- `enforce_precedence_order` should detect the cycle and panic with a clear
    /// message rather than silently picking one order and violating the other constraint.
    #[test]
    #[should_panic(expected = "conflicting precedence requirements")]
    pub fn conflicting_regular_orderings_panics_with_a_clear_message() {
        let mut problem = Problem::default();
        let v0 = problem.add_variable(vec![0, 1]);
        let v1 = problem.add_variable(vec![0, 1]);
        let trivial = vec![vec![Some(0), Some(0)]];
        regular(&mut problem, vec![v0, v1], trivial.clone(), 0, vec![0]);
        regular(&mut problem, vec![v1, v0], trivial, 0, vec![0]);

        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let _ = Compiler::new(
            problem,
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &constraints,
        );
    }

    #[test]
    pub fn merge_nodes_merges_children_that_collide_on_the_same_label() {
        let mut problem = Problem::default();
        let x = problem.add_variable(vec![0, 1]);
        let y = problem.add_variable(vec![0, 1]);
        gcc(&mut problem, vec![x, y], vec![]);

        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            problem,
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &constraints,
        );

        let into = NodeIndex(1, 0);
        let c1 = NodeIndex(2, 0);
        let from = compiler.add_node(1);
        let c2 = compiler.add_node(2);
        let shared_assignment = ValueIndex(0);
        compiler.add_edge(1, from, c2, shared_assignment);

        compiler.merge_nodes(from, into);

        assert!(!compiler.mdd()[from].is_active());
        assert!(compiler.mdd()[into].is_active());
        assert!(compiler.mdd()[c1].is_active());
        assert!(!compiler.mdd()[c2].is_active());

        let mut seen_assignments = std::collections::HashSet::new();
        for edge in compiler.mdd()[into].iter_children() {
            if !compiler.mdd()[edge].is_active() {
                continue;
            }
            assert!(seen_assignments.insert(compiler.mdd()[edge].assignment()));
        }
        assert_eq!(seen_assignments.len(), 2);
    }

    #[test]
    pub fn incremental_refine_matches_full_recompute_on_all_different() {
        for n in 3..=7 {
            let mut problem = Problem::default();
            let vars: Vec<_> = (0..n)
                .map(|_| problem.add_variable((0..n as isize).collect()))
                .collect();
            all_different(&mut problem, vars);
            let problem = Arc::new(problem);
            let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
            let mut compiler = Compiler::new(
                problem,
                CompilationHeuristic {
                    ordering: OrderingHeuristic::MinDomMaxLinked,
                    merge: MergeHeuristic::LessRelaxed,
                    selection: SelectHeuristic::Greedy,
                },
                &constraints,
            );
            compiler.refine(usize::MAX, usize::MAX);
            let solutions = get_all_solutions(compiler.mdd());
            let mut factorial = 1usize;
            for k in 1..=n {
                factorial *= k;
            }
            assert_eq!(
                solutions.len(),
                factorial,
                "n={} produced {} solutions, expected {} (all permutations)",
                n,
                solutions.len(),
                factorial
            );
            let mut seen = std::collections::HashSet::new();
            for s in &solutions {
                assert!(
                    seen.insert(s.clone()),
                    "duplicate solution {:?} for n={}",
                    s,
                    n
                );
            }
        }
    }

    /// Regression test: a merge cascade can name a node that an earlier entry of the same cascade
    /// already absorbed. Merging into that dead node lost its paths: with `StateSimilarity`, six
    /// `AllDifferent` variables of six values and a width of 4 kept only 289 of the 720 solutions.
    #[test]
    pub fn merging_follows_nodes_absorbed_earlier_in_the_same_cascade() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(6, (0..6).collect());
        all_different(&mut problem, vars);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            problem,
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::StateSimilarity,
                selection: SelectHeuristic::Greedy,
            },
            &constraints,
        );
        compiler.refine(4, usize::MAX);
        assert!(compiler.mdd().count_solutions() >= BigUint::from(720u32));
    }

    fn permutations_of(n: usize) -> Vec<Vec<isize>> {
        fn go(n: usize, used: &mut Vec<bool>, current: &mut Vec<isize>, all: &mut Vec<Vec<isize>>) {
            if current.len() == n {
                all.push(current.clone());
                return;
            }
            for value in 0..n {
                if !used[value] {
                    used[value] = true;
                    current.push(value as isize);
                    go(n, used, current, all);
                    current.pop();
                    used[value] = false;
                }
            }
        }
        let mut used = vec![false; n];
        let mut current = vec![];
        let mut all = vec![];
        go(n, &mut used, &mut current, &mut all);
        all
    }

    #[test]
    pub fn merged_relaxed_mdd_still_contains_every_true_all_different_solution() {
        for n in 4..=6 {
            for max_width in [1usize, 2, 3] {
                let mut problem = Problem::default();
                let vars: Vec<_> = (0..n)
                    .map(|_| problem.add_variable((0..n as isize).collect()))
                    .collect();
                all_different(&mut problem, vars.clone());
                let problem = Arc::new(problem);
                let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
                let mut compiler = Compiler::new(
                    problem,
                    CompilationHeuristic {
                        ordering: OrderingHeuristic::MinDomMaxLinked,
                        merge: MergeHeuristic::LessRelaxed,
                        selection: SelectHeuristic::Greedy,
                    },
                    &constraints,
                );
                compiler.refine(max_width, usize::MAX);
                let candidate_solutions = get_all_solutions(compiler.mdd());
                for solution in permutations_of(n) {
                    assert!(
                        is_solution(solution.clone(), &candidate_solutions),
                        "n={} max_width={} true all-different solution {:?} missing from relaxed mdd -- unsound property merge",
                        n,
                        max_width,
                        solution
                    );
                }
            }
        }
    }

    fn all_assignments(n: usize, domain_size: usize) -> Vec<Vec<isize>> {
        let mut all = vec![vec![]];
        for _ in 0..n {
            let mut next = vec![];
            for prefix in all.iter() {
                for v in 0..domain_size as isize {
                    let mut extended = prefix.clone();
                    extended.push(v);
                    next.push(extended);
                }
            }
            all = next;
        }
        all
    }

    #[test]
    pub fn state_similarity_merge_caps_width_and_stays_sound_for_gcc() {
        // Gcc's order_key is the richest of the six (one axis per bounded value), so it
        // exercises the lexicographic multi-key sort the most; forcing max_width well below the
        // natural node count means merge_layer's bucket path must actually run.
        let n = 5;
        let candidates = all_assignments(n, n);
        for max_width in [1usize, 2, 3] {
            let mut problem = Problem::default();
            let vars: Vec<_> = (0..n)
                .map(|_| problem.add_variable((0..n as isize).collect()))
                .collect();
            // Every value can appear at most twice among the 5 variables.
            let bounds: Vec<(isize, usize, usize)> = (0..n as isize).map(|v| (v, 0, 2)).collect();
            gcc(&mut problem, vars.clone(), bounds);
            let problem = Arc::new(problem);
            let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
            let mut compiler = Compiler::new(
                Arc::clone(&problem),
                CompilationHeuristic {
                    ordering: OrderingHeuristic::MinDomMaxLinked,
                    merge: MergeHeuristic::StateSimilarity,
                    selection: SelectHeuristic::Greedy,
                },
                &constraints,
            );
            compiler.refine(max_width, usize::MAX);

            for layer in 1..compiler.mdd().number_layers() {
                assert!(
                    compiler.mdd().number_nodes_in_layer(layer) <= max_width,
                    "layer {} has {} nodes, exceeding max_width={}",
                    layer,
                    compiler.mdd().number_nodes_in_layer(layer),
                    max_width
                );
            }

            let candidate_solutions = get_all_solutions(compiler.mdd());
            for assignment in candidates.iter() {
                if problem.is_solution(assignment) {
                    assert!(
                        is_solution(assignment.clone(), &candidate_solutions),
                        "max_width={} true gcc solution {:?} missing from relaxed mdd -- unsound state-similarity merge",
                        max_width,
                        assignment
                    );
                }
            }
        }
    }

    #[test]
    pub fn count_solutions_matches_brute_force_when_exact() {
        let n = 5;
        let candidates = all_assignments(n, n);
        let mut problem = Problem::default();
        let vars: Vec<_> = (0..n)
            .map(|_| problem.add_variable((0..n as isize).collect()))
            .collect();
        let bounds: Vec<(isize, usize, usize)> = (0..n as isize).map(|v| (v, 0, 2)).collect();
        gcc(&mut problem, vars.clone(), bounds);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::clone(&problem),
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &constraints,
        );
        compiler.refine(usize::MAX, usize::MAX);

        let true_count = candidates
            .iter()
            .filter(|assignment| problem.is_solution(assignment))
            .count();
        let path_count = get_all_solutions(compiler.mdd()).len();
        assert_eq!(
            path_count, true_count,
            "get_all_solutions found {} but brute force found {}",
            path_count, true_count
        );
        assert_eq!(
            compiler.mdd().count_solutions(),
            BigUint::from(true_count),
            "count_solutions() should exactly match the brute-force count once compiled exactly \
             (no merging means the diagram is tree-shaped: every path is a distinct assignment)"
        );
    }

    #[test]
    pub fn count_solutions_is_zero_when_unsat() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(2, vec![1]);
        gcc(&mut problem, vars, vec![(1, 0, 1)]); // both forced to 1, but at most one allowed
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let compiler = Compiler::new(
            problem,
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &constraints,
        );
        assert!(compiler.mdd().is_unsat());
        assert_eq!(compiler.mdd().count_solutions(), BigUint::from(0u32));
    }

    #[test]
    pub fn count_solutions_upper_bounds_the_true_count_under_relaxed_width() {
        // A relaxed diagram over-approximates: it should never encode *fewer* paths than there
        // are true solutions, since every true solution must still be present (soundness).
        let n = 5;
        let candidates = all_assignments(n, n);
        for max_width in [1usize, 2, 3] {
            let mut problem = Problem::default();
            let vars: Vec<_> = (0..n)
                .map(|_| problem.add_variable((0..n as isize).collect()))
                .collect();
            let bounds: Vec<(isize, usize, usize)> = (0..n as isize).map(|v| (v, 0, 2)).collect();
            gcc(&mut problem, vars.clone(), bounds);
            let problem = Arc::new(problem);
            let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
            let mut compiler = Compiler::new(
                Arc::clone(&problem),
                CompilationHeuristic {
                    ordering: OrderingHeuristic::MinDomMaxLinked,
                    merge: MergeHeuristic::StateSimilarity,
                    selection: SelectHeuristic::Greedy,
                },
                &constraints,
            );
            compiler.refine(max_width, usize::MAX);
            let true_count = candidates
                .iter()
                .filter(|assignment| problem.is_solution(assignment))
                .count();
            assert!(
                compiler.mdd().count_solutions() >= BigUint::from(true_count),
                "max_width={} count_solutions()={} is less than the true count {} -- unsound relaxation",
                max_width,
                compiler.mdd().count_solutions(),
                true_count
            );
        }
    }

    /// The compiler of the tests of the iteration limit of `refine`: an all-different of `n`
    /// variables over `n` values.
    fn all_different_compiler(n: usize) -> Compiler {
        let mut problem = Problem::default();
        let vars: Vec<_> = (0..n)
            .map(|_| problem.add_variable((0..n as isize).collect()))
            .collect();
        all_different(&mut problem, vars);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        Compiler::new(
            problem,
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::StateSimilarity,
                selection: SelectHeuristic::Greedy,
            },
            &constraints,
        )
    }

    /// Paths of the all-different of 7 variables refined to `width` nodes per layer, with at most
    /// `max_iterations` passes.
    fn paths_after(width: usize, max_iterations: usize) -> BigUint {
        let mut compiler = all_different_compiler(7);
        compiler.refine(width, max_iterations);
        compiler.mdd().count_solutions()
    }

    #[test]
    fn a_generous_iteration_limit_changes_nothing() {
        let mut unlimited = all_different_compiler(7);
        unlimited.refine(6, usize::MAX);
        let mut generous = all_different_compiler(7);
        generous.refine(6, 1_000_000);
        assert_eq!(unlimited.fingerprint(), generous.fingerprint());
    }

    #[test]
    fn a_limited_refine_is_a_looser_but_sound_diagram_that_more_passes_tighten() {
        // Every solution stays a path whatever the limit; the later passes remove some of the
        // other paths, never add any.
        let solutions = BigUint::from(5040u32);
        let mut previous = None;
        for limit in [1, 2, 3, usize::MAX] {
            let paths = paths_after(6, limit);
            assert!(
                paths >= solutions,
                "limit {}: {} paths is fewer than the {} solutions: unsound",
                limit,
                paths,
                solutions
            );
            if let Some(previous) = &previous {
                assert!(
                    paths <= *previous,
                    "limit {}: more passes gave a looser diagram",
                    limit
                );
            }
            previous = Some(paths);
        }
        assert!(
            paths_after(6, 1) > paths_after(6, usize::MAX),
            "a single pass should leave paths that the fix-point removes"
        );
    }

    #[test]
    fn the_limit_is_chosen_at_each_call() {
        // A few passes to a small width, then the rest without width limit: each call has its
        // own limit, and the second continues from the diagram the first one left. The limited
        // call leaves a relaxation (more paths than the 5040 solutions), which the unlimited
        // call then compiles exactly.
        let mut compiler = all_different_compiler(7);
        compiler.refine(6, 1);
        let after_one = compiler.mdd().count_solutions();
        compiler.refine(usize::MAX, usize::MAX);
        let after_all = compiler.mdd().count_solutions();
        assert!(after_one > BigUint::from(5040u32));
        assert_eq!(after_all, BigUint::from(5040u32));
    }

    #[test]
    #[should_panic(expected = "max_iterations must be at least 1")]
    fn a_zero_iteration_limit_is_refused() {
        all_different_compiler(3).refine(usize::MAX, 0);
    }

    #[test]
    fn merging_does_not_read_removed_edges() {
        // Three variables with the domain {0, 1, 2}, and at least two of them take a value in
        // {0, 1}. With the order [2, 1, 0] and no width limit, `merge_nodes` used to
        // take the edges that a split had removed for live ones of the node it merged into,
        // and the solutions [2, 0, 0] and [2, 0, 1] disappeared from the MDD.
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, vec![0, 1, 2]);
        at_least(&mut problem, vars, vec![0, 1], 2);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::clone(&problem),
            CompilationHeuristic {
                ordering: OrderingHeuristic::Custom(vec![2, 1, 0]),
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &constraints,
        );
        compiler.refine(usize::MAX, usize::MAX);
        let solutions = get_all_solutions(compiler.mdd());
        for x in 0..3 {
            for y in 0..3 {
                for z in 0..3 {
                    let assignment = vec![x, y, z];
                    let satisfied = assignment.iter().filter(|&&v| v < 2).count() >= 2;
                    assert_eq!(
                        is_solution(assignment.clone(), &solutions),
                        satisfied,
                        "{assignment:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn refining_leaves_the_edge_counts_equal_to_the_listed_edges() {
        // Unlinking only deactivates edges and updates the active counts; `clean` drops the
        // deactivated entries. After `refine` (which ends on a clean), every node must count
        // exactly the active edges its lists hold: a drifted count would make the emptiness
        // cascades and the split heuristic read a diagram that is not there.
        for (max_width, passes) in [(1, 1), (3, 1), (usize::MAX, 1), (4, 3)] {
            let mut compiler = all_different_compiler(6);
            compiler.refine(max_width, passes);
            let mdd = compiler.mdd();
            for layer in 0..mdd.number_layers() {
                for index in 0..mdd.number_nodes_in_layer(layer) {
                    let node = NodeIndex(layer, index);
                    assert_eq!(
                        mdd[node].number_parents(),
                        mdd[node]
                            .iter_parents()
                            .filter(|&edge| mdd[edge].is_active())
                            .count(),
                        "parents of {node:?} at width {max_width}"
                    );
                    assert_eq!(
                        mdd[node].number_children(),
                        mdd[node]
                            .iter_children()
                            .filter(|&edge| mdd[edge].is_active())
                            .count(),
                        "children of {node:?} at width {max_width}"
                    );
                }
            }
        }
    }

    /// An all-different over three variables of two values: no solution.
    fn unsatisfiable() -> Compiler {
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, vec![0, 1]);
        all_different(&mut problem, vars);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        Compiler::new(
            problem,
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &constraints,
        )
    }

    #[test]
    fn an_unsatisfiable_diagram_holds_nothing() {
        let compiler = unsatisfiable();
        let mdd = compiler.mdd();
        assert!(mdd.is_unsat());
        assert!(mdd.nodes.is_empty());
        assert!(mdd.edges.is_empty());
        assert!(mdd.order.is_empty());
        for kind in &compiler.groups {
            group!(kind, |group| {
                assert!(group.top_down.is_empty() && group.bottom_up.is_empty());
            });
        }
        assert_eq!(mdd.number_layers(), 0);
        assert_eq!(mdd.get_solution(), None);
        assert_eq!(format!("{mdd:?}"), "UNSAT");
    }

    #[test]
    fn refining_an_unsatisfiable_diagram_changes_nothing() {
        let mut compiler = unsatisfiable();
        compiler.refine(usize::MAX, usize::MAX);
        compiler.refine(2, usize::MAX);
        assert!(compiler.mdd().is_unsat());
        assert!(compiler.mdd().nodes.is_empty());
    }

    #[test]
    fn the_root_and_the_sink_stay_alone_in_their_layer_at_every_width() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(4, vec![0, 1, 2, 3]);
        all_different(&mut problem, vars);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        for width in [1, 2, 3, usize::MAX] {
            let mut compiler = Compiler::new(
                Arc::clone(&problem),
                CompilationHeuristic {
                    ordering: OrderingHeuristic::MinDomMaxLinked,
                    merge: MergeHeuristic::LessRelaxed,
                    selection: SelectHeuristic::Greedy,
                },
                &constraints,
            );
            compiler.refine(width, usize::MAX);
            compiler.mdd().debug_assert_root_and_sink();
            let last_layer = compiler.mdd().number_layers() - 1;
            assert_eq!(compiler.mdd().root(), NodeIndex(0, 0), "width {width}");
            assert_eq!(
                compiler.mdd().sink(),
                NodeIndex(last_layer, 0),
                "width {width}"
            );
            assert_eq!(compiler.mdd().number_nodes_in_layer(0), 1, "width {width}");
            assert_eq!(
                compiler.mdd().number_nodes_in_layer(last_layer),
                1,
                "width {width}"
            );
        }
    }

    /// Five variables that must all differ, compiled but not refined.
    fn five_different_variables() -> Compiler {
        let mut problem = Problem::default();
        let vars = problem.add_variables(5, vec![0, 1, 2, 3, 4]);
        let constraint = crate::constraints::all_different(&mut problem, vars);
        Compiler::new(
            Arc::new(problem),
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &[constraint],
        )
    }

    #[test]
    fn refining_with_growing_widths_keeps_every_solution_and_respects_the_width() {
        let mut compiler = five_different_variables();
        assert!(compiler.mdd().count_solutions() >= 120u32.into());
        for width in [1, 2, 4, 8, 16] {
            compiler.refine(width, usize::MAX);
            let mdd = compiler.mdd();
            let layers = mdd.number_layers();
            assert!((0..layers).all(|layer| mdd.number_nodes_in_layer(layer) <= width));
            // Relaxing never loses a solution: the 120 permutations stay in the diagram.
            assert!(mdd.count_solutions() >= 120u32.into());
        }
    }

    /// Whether `assignment` (one value per variable) is a path of `mdd`.
    fn is_a_path(mdd: &Mdd, assignment: &[isize]) -> bool {
        let mut node = mdd.root();
        for layer in 0..mdd.number_layers() - 1 {
            let variable = mdd.decision_at_layer(layer);
            let next = mdd[node].iter_children().find(|&edge| {
                mdd[edge].is_active()
                    && mdd.problem()[variable].value(mdd[edge].assignment())
                        == assignment[variable.0]
            });
            match next {
                Some(edge) => node = mdd[edge].to(),
                None => return false,
            }
        }
        true
    }

    #[test]
    fn a_solution_names_the_variables_in_the_branching_order() {
        let mut problem = Problem::default();
        let vars = problem.add_variables(4, vec![0, 1, 2]);
        let constraint = not_equals(&mut problem, vars[3], vars[1]);
        let mut compiler = Compiler::new(
            Arc::new(problem),
            CompilationHeuristic {
                ordering: OrderingHeuristic::Custom(vec![3, 1]),
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &[constraint],
        );
        compiler.refine(usize::MAX, usize::MAX);
        let (values, variables) = compiler.mdd().get_solution().expect("satisfiable");
        assert_eq!(variables, vec![VariableIndex(3), VariableIndex(1)]);
        assert_eq!(values.len(), 2);
        assert_ne!(values[0], values[1]);
    }

    /// Checks that the stored properties describe at least the paths of the diagram: each one
    /// joined with the property recomputed from the neighbouring nodes is itself. A property that
    /// describes less would filter out solutions. With `same`, they must be equal, as when
    /// nothing is left coarse. The stored properties are put back afterwards.
    fn assert_properties_cover_the_paths(compiler: &mut Compiler, same: bool, context: &str) {
        let mdd = &compiler.mdd;
        for kind in &mut compiler.groups {
            group!(mut kind, |group| {
                let mut stored = group.clone();
                // Recompute the top-down properties of every active node but the root.
                for layer in 1..mdd.nodes.len() {
                    for index in 0..mdd.nodes[layer].len() {
                        if !mdd.nodes[layer][index].is_active() {
                            continue;
                        }
                        group.fold_parents(mdd, NodeIndex(layer, index));
                    }
                }
                // Recompute the bottom-up properties, from the sink upwards.
                for layer in (0..mdd.nodes.len() - 1).rev() {
                    for index in 0..mdd.nodes[layer].len() {
                        if !mdd.nodes[layer][index].is_active() {
                            continue;
                        }
                        group.fold_children(mdd, NodeIndex(layer, index));
                    }
                }
                // The root's top-down and the sink's bottom-up properties are fixed, and not
                // recomputed.
                let layers = stored.top_down.len();
                check_tables(
                    mdd,
                    (&stored.top_down, &group.top_down),
                    &group.propagators,
                    1..layers,
                    same,
                    context,
                    "top-down",
                );
                check_tables(
                    mdd,
                    (&stored.bottom_up, &group.bottom_up),
                    &group.propagators,
                    0..layers - 1,
                    same,
                    context,
                    "bottom-up",
                );
                std::mem::swap(group, &mut stored);
            });
        }
    }

    /// Checks one table of properties against a freshly recomputed one, active nodes only. Each
    /// stored property, joined with the fresh one, must give itself back (the stored property
    /// describes at least the paths of the node); with `same`, it must be the fresh one.
    /// A table of properties, `[layer][slot]`.
    type PropertyTable<'a, C> = &'a [Vec<<C as Propagator>::Property>];

    fn check_tables<C: Propagator>(
        mdd: &Mdd,
        (stored, fresh): (PropertyTable<'_, C>, PropertyTable<'_, C>),
        propagators: &[C],
        layers: std::ops::Range<usize>,
        same: bool,
        context: &str,
        direction: &str,
    ) {
        for layer in layers {
            for slot in 0..stored[layer].len() {
                let width = propagators.len();
                let index = slot / width;
                if !mdd[NodeIndex(layer, index)].is_active() {
                    continue;
                }
                let (stored, fresh) = (&stored[layer][slot], &fresh[layer][slot]);
                let mut joined = stored.clone();
                propagators[slot % width].merge(&mut joined, fresh);
                assert!(
                    joined == *stored,
                    "{context}: a {direction} property of node ({layer}, {index}) \
                     describes fewer paths than the node holds"
                );
                assert!(
                    !same || stored == fresh,
                    "{context}: a {direction} property of node ({layer}, {index}) is \
                     coarser than the node's paths"
                );
            }
        }
    }

    #[test]
    fn no_schedule_of_refinements_loses_a_solution() {
        use crate::constraints::{all_different, among, at_least, gcc, not_equals, sum};
        let variables = 5;
        let domain: Vec<isize> = (0..5).collect();
        for case in 0..5 {
            let mut problem = Problem::default();
            let vars = problem.add_variables(variables, domain.clone());
            let constraints = match case {
                0 => vec![gcc(
                    &mut problem,
                    vars,
                    vec![(0, 1, 2), (1, 0, 2), (2, 1, 3)],
                )],
                1 => vec![sum(&mut problem, vars, 9)],
                2 => vec![all_different(&mut problem, vars)],
                3 => vec![
                    all_different(&mut problem, vars[..3].to_vec()),
                    not_equals(&mut problem, vars[3], vars[4]),
                ],
                _ => vec![
                    at_least(&mut problem, vars.clone(), vec![2], 2),
                    among(&mut problem, vars, vec![0, 1], 2, 4),
                ],
            };
            let problem = Arc::new(problem);
            // The solutions, by brute force.
            let mut solutions: Vec<Vec<isize>> = vec![];
            let mut assignment = vec![0isize; variables];
            loop {
                if constraints
                    .iter()
                    .all(|&constraint| problem[constraint].is_satisfied(&assignment))
                {
                    solutions.push(assignment.clone());
                }
                let mut position = 0;
                while position < variables {
                    assignment[position] += 1;
                    if assignment[position] < 5 {
                        break;
                    }
                    assignment[position] = 0;
                    position += 1;
                }
                if position == variables {
                    break;
                }
            }
            let mut seed = 7u64;
            let mut next = |bound: u64| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (seed >> 33) % bound
            };
            let mut schedules: Vec<Vec<usize>> =
                vec![vec![1, 10], vec![5, 9], vec![6, 9], vec![3, 3, 7, 7]];
            for _ in 0..25 {
                let calls = 2 + next(3) as usize;
                schedules.push((0..calls).map(|_| 1 + next(12) as usize).collect());
            }
            for merge in [MergeHeuristic::LessRelaxed, MergeHeuristic::StateSimilarity] {
                for schedule in &schedules {
                    let mut compiler = Compiler::new(
                        Arc::clone(&problem),
                        CompilationHeuristic {
                            ordering: OrderingHeuristic::MinDomMaxLinked,
                            merge: merge.clone(),
                            selection: SelectHeuristic::Greedy,
                        },
                        &constraints,
                    );
                    for &width in schedule.iter().chain(&[usize::MAX]) {
                        compiler.refine(width, usize::MAX);
                        let mdd = compiler.mdd();
                        assert!(
                            solutions.iter().all(|solution| is_a_path(mdd, solution)),
                            "case {case}, {merge:?}, widths {schedule:?} then {width}: a solution was lost"
                        );
                        assert_properties_cover_the_paths(
                            &mut compiler,
                            width == usize::MAX,
                            &format!("case {case}, {merge:?}, widths {schedule:?} then {width}"),
                        );
                    }
                    assert_eq!(
                        compiler.mdd().count_solutions(),
                        solutions.len().into(),
                        "case {case}, {merge:?}, widths {schedule:?} then MAX: not exact"
                    );
                }
            }
        }
    }

    #[test]
    fn refining_in_several_calls_ends_as_exact_as_refining_once() {
        let exact = {
            let mut compiler = five_different_variables();
            compiler.refine(usize::MAX, usize::MAX);
            compiler.into_mdd()
        };
        let widths = |mdd: &Mdd| -> Vec<usize> {
            (0..mdd.number_layers())
                .map(|l| mdd.number_nodes_in_layer(l))
                .collect()
        };
        for schedule in [
            vec![1, usize::MAX],
            vec![2, usize::MAX],
            vec![4, usize::MAX],
            vec![1, 10, usize::MAX],
            vec![2, 4, 8, usize::MAX],
            vec![3, 3, 7, 7, usize::MAX],
            vec![2, usize::MAX, usize::MAX],
        ] {
            let mut compiler = five_different_variables();
            for &width in &schedule {
                compiler.refine(width, usize::MAX);
            }
            let mdd = compiler.into_mdd();
            assert_eq!(
                mdd.count_solutions(),
                120u32.into(),
                "schedule {schedule:?}"
            );
            assert!(
                (0..mdd.number_layers())
                    .flat_map(|layer| mdd.nodes_in_layer(layer))
                    .all(|node| !mdd[node].is_relaxed()),
                "schedule {schedule:?}"
            );
            assert!(
                widths(&mdd)
                    .iter()
                    .zip(widths(&exact))
                    .all(|(w, e)| *w >= e)
            );
        }
    }

    #[test]
    fn the_diagram_can_be_read_between_refinements_and_taken_at_the_end() {
        let mut compiler = five_different_variables();
        compiler.refine(16, usize::MAX);
        let coarse_layers = compiler.mdd().number_layers();
        compiler.refine(usize::MAX, usize::MAX);
        let mdd = compiler.into_mdd();
        assert_eq!(mdd.number_layers(), coarse_layers);
        assert_eq!(mdd.count_solutions(), 120u32.into());
        let (mut solution, _) = mdd.get_solution().expect("the diagram is satisfiable");
        solution.sort();
        assert_eq!(solution, vec![0, 1, 2, 3, 4]);
    }

    /// A compiler of two different variables, the merge heuristic being `merge`.
    fn two_variables_with(merge: MergeHeuristic) -> Compiler {
        let mut problem = Problem::default();
        let x = problem.add_variable(vec![0, 1, 2]);
        let y = problem.add_variable(vec![0, 1, 2]);
        not_equals(&mut problem, x, y);
        let problem = Arc::new(problem);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        Compiler::new(
            problem,
            CompilationHeuristic {
                ordering: OrderingHeuristic::MinDomMaxLinked,
                merge,
                selection: SelectHeuristic::Greedy,
            },
            &constraints,
        )
    }

    #[test]
    fn most_likely_takes_the_probabilities_it_is_given() {
        let probabilities = vec![vec![0.2, 0.3, 0.5], vec![1.0, 0.0, 0.0]];
        let mut compiler = two_variables_with(MergeHeuristic::MostLikely(probabilities));
        compiler.refine(1, usize::MAX);
        assert!(!compiler.mdd().is_unsat());
    }

    #[test]
    #[should_panic(expected = "one row of probabilities per variable")]
    fn most_likely_needs_a_row_per_variable() {
        two_variables_with(MergeHeuristic::MostLikely(vec![vec![0.2, 0.3, 0.5]]));
    }

    #[test]
    #[should_panic(expected = "they sum to")]
    fn most_likely_needs_distributions() {
        two_variables_with(MergeHeuristic::MostLikely(vec![
            vec![0.2, 0.3, 0.5],
            vec![0.5, 0.5, 0.5],
        ]));
    }

    #[test]
    #[should_panic(expected = "2 probabilities were given for a domain of 3 values")]
    fn most_likely_needs_a_probability_per_value() {
        two_variables_with(MergeHeuristic::MostLikely(vec![
            vec![0.5, 0.5],
            vec![0.2, 0.3, 0.5],
        ]));
    }

    #[test]
    fn refining_in_several_calls_gives_the_solutions_of_a_single_refinement_for_every_constraint() {
        use crate::constraints::{among, at_least, gcc, not_equals, sum};
        for case in 0..4 {
            let build = || {
                let mut problem = Problem::default();
                let vars = problem.add_variables(6, vec![0, 1, 2, 3]);
                let constraints = match case {
                    0 => vec![gcc(
                        &mut problem,
                        vars,
                        vec![(0, 1, 2), (1, 0, 2), (2, 1, 3)],
                    )],
                    1 => vec![sum(&mut problem, vars, 9)],
                    2 => vec![
                        crate::constraints::all_different(&mut problem, vars[..4].to_vec()),
                        not_equals(&mut problem, vars[4], vars[5]),
                    ],
                    _ => vec![
                        at_least(&mut problem, vars.clone(), vec![2], 2),
                        among(&mut problem, vars, vec![0, 1], 2, 4),
                    ],
                };
                Compiler::new(
                    Arc::new(problem),
                    CompilationHeuristic {
                        ordering: OrderingHeuristic::MinDomMaxLinked,
                        merge: MergeHeuristic::LessRelaxed,
                        selection: SelectHeuristic::Greedy,
                    },
                    &constraints,
                )
            };
            let mut once = build();
            once.refine(usize::MAX, usize::MAX);
            let expected = once.mdd().count_solutions();
            for schedule in [
                vec![1, usize::MAX],
                vec![3, usize::MAX],
                vec![2, 5, usize::MAX],
            ] {
                let mut compiler = build();
                for &width in &schedule {
                    compiler.refine(width, usize::MAX);
                }
                assert_eq!(
                    compiler.mdd().count_solutions(),
                    expected,
                    "case {case}, schedule {schedule:?}"
                );
            }
        }
    }

    /// For each node, the distinct sets of values on the paths from the root to it.
    fn value_sets_of_paths(mdd: &Mdd) -> Vec<Vec<std::collections::BTreeSet<Vec<usize>>>> {
        let mut sets: Vec<Vec<std::collections::BTreeSet<Vec<usize>>>> = (0..mdd.number_layers())
            .map(|layer| vec![Default::default(); mdd.number_nodes_in_layer(layer)])
            .collect();
        sets[0][0].insert(vec![]);
        for layer in 0..mdd.number_layers() - 1 {
            for node in mdd.nodes_in_layer(layer) {
                let here = sets[layer][node.1].clone();
                for edge in mdd[node].iter_children() {
                    let NodeIndex(to_layer, to_position) = mdd[edge].to();
                    for set in &here {
                        let mut set = set.clone();
                        set.push(mdd[edge].assignment().0);
                        set.sort();
                        sets[to_layer][to_position].insert(set);
                    }
                }
            }
        }
        sets
    }

    #[test]
    fn a_node_is_relaxed_exactly_when_its_paths_differ_or_a_parent_is_relaxed() {
        // The definition of an exact node: every path to it leads to the same state (for
        // `AllDifferent`, takes the same set of values) and its parents are exact.
        for width in [1, 2, 3, 4, 5, 6, 8, 12, 16, usize::MAX] {
            let mut compiler = five_different_variables();
            compiler.refine(width, usize::MAX);
            let mdd = compiler.mdd();
            let sets = value_sets_of_paths(mdd);
            let mut expected: Vec<Vec<bool>> = vec![];
            for layer in 0..mdd.number_layers() {
                let relaxed = mdd
                    .nodes_in_layer(layer)
                    .map(|node| {
                        layer != 0
                            && (sets[layer][node.1].len() > 1
                                || mdd[node]
                                    .iter_parents()
                                    .any(|edge| expected[layer - 1][mdd[edge].from().1]))
                    })
                    .collect();
                expected.push(relaxed);
            }
            for (layer, expected_in_layer) in expected.iter().enumerate() {
                for node in mdd.nodes_in_layer(layer) {
                    assert_eq!(
                        mdd[node].is_relaxed(),
                        expected_in_layer[node.1],
                        "width {width}, node {node:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_handed_over_diagram_is_compacted() {
        // The readers of a finished diagram walk the listed nodes and edges: whatever `clean`
        // skipped during the refinement, the end of it must compact everything.
        for width in [1, 3, usize::MAX] {
            let mut compiler = five_different_variables();
            compiler.refine(width, 2);
            let mdd = &compiler.mdd;
            assert_eq!(mdd.stale_nodes, 0, "width {width}");
            assert_eq!(mdd.stale_edges, 0, "width {width}");
            assert_eq!(
                mdd.active_nodes,
                mdd.nodes.iter().map(|layer| layer.len()).sum::<usize>()
            );
            assert_eq!(
                mdd.active_edges,
                mdd.edges.iter().map(|layer| layer.len()).sum::<usize>()
            );
        }
    }

    #[test]
    fn an_exact_diagram_has_no_relaxed_node() {
        let mut compiler = five_different_variables();
        compiler.refine(usize::MAX, usize::MAX);
        let mdd = compiler.mdd();
        assert!(
            (0..mdd.number_layers())
                .flat_map(|layer| mdd.nodes_in_layer(layer))
                .all(|node| !mdd[node].is_relaxed())
        );
    }

    /// A diagram of two `NotEquals`, refined: several nodes per layer.
    fn small_compiler() -> Compiler {
        use crate::constraints::not_equals;
        let mut problem = Problem::default();
        let x = problem.add_variables(3, vec![0, 1, 2]);
        not_equals(&mut problem, x[0], x[1]);
        not_equals(&mut problem, x[1], x[2]);
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::new(problem),
            CompilationHeuristic::default(),
            &constraints,
        );
        compiler.refine(usize::MAX, usize::MAX);
        compiler
    }

    #[test]
    fn the_invariants_hold_after_refining() {
        small_compiler().check_invariants();
    }

    #[test]
    #[should_panic(expected = "node counters")]
    fn the_invariant_check_notices_a_wrong_count() {
        let mut compiler = small_compiler();
        compiler.mdd.active_nodes += 1;
        compiler.check_invariants();
    }

    #[test]
    #[should_panic(expected = "stale row hash")]
    fn the_invariant_check_notices_a_stale_row_hash() {
        let mut compiler = small_compiler();
        compiler.row_hashes[1][0] = 12345;
        compiler.check_invariants();
    }

    #[test]
    #[should_panic(expected = "max_width must be at least 1")]
    fn refining_to_a_width_of_zero_is_refused() {
        small_compiler().refine(0, 1);
    }

    #[test]
    fn every_kind_of_constraint_has_its_own_number() {
        use crate::constraints::*;
        // One constraint of each kind; `kind_number` must tell them all apart, and count them.
        let mut problem = Problem::default();
        let x = problem.add_variables(3, vec![0, 1, 2]);
        all_different(&mut problem, x.clone());
        among(&mut problem, x.clone(), vec![0], 0, 2);
        at_least(&mut problem, x.clone(), vec![0], 1);
        disjunctive(
            &mut problem,
            x.clone(),
            vec![0; 3],
            vec![9; 3],
            vec![1; 3],
            None,
            None,
            false,
        );
        gcc(&mut problem, x.clone(), vec![(0, 0, 1)]);
        not_equals(&mut problem, x[0], x[1]);
        regular(&mut problem, x.clone(), vec![vec![Some(0); 3]], 0, vec![0]);
        sum(&mut problem, x.clone(), 3);
        table(&mut problem, x.clone(), vec![vec![0, 1, 2]]);
        let mut numbers: Vec<usize> = problem
            .iter_constraints()
            .map(|c| super::kind_number(problem[c].as_ref()).expect("a known kind"))
            .collect();
        numbers.sort_unstable();
        assert_eq!(numbers, (0..super::NUMBER_KINDS).collect::<Vec<_>>());
    }

    #[test]
    fn refining_goes_on_when_settling_only_tightens_properties() {
        // Found by `tests/brute_force.rs` (regular, seed 187); order [1, 3, 4, 5, 0, 6, 2]. Settling
        // tightened the properties without removing a node or an edge, so `refine` stopped,
        // leaving a node that mixes x4 = 0 and x4 = 1 although they allow different values of x2:
        // the exact diagram had 10 paths for 8 solutions.
        use crate::constraints::regular;
        let mut problem = Problem::default();
        let v = problem.add_variables(7, vec![0, 1, 2]);
        let automaton = vec![
            vec![Some(1), Some(0), Some(2)],
            vec![Some(1), None, Some(2)],
            vec![Some(3), None, Some(0)],
            vec![Some(0), Some(2), Some(3)],
        ];
        regular(&mut problem, vec![v[3], v[5], v[0]], automaton, 0, vec![0]);
        let automaton = vec![vec![Some(1), None, None], vec![Some(1), Some(0), Some(0)]];
        regular(
            &mut problem,
            vec![v[1], v[3], v[0], v[6], v[2]],
            automaton,
            0,
            vec![0],
        );
        let automaton = vec![
            vec![Some(1), Some(0), None],
            vec![Some(0), Some(1), Some(1)],
        ];
        regular(
            &mut problem,
            vec![v[1], v[4], v[6], v[2]],
            automaton,
            0,
            vec![0, 1],
        );
        let constraints: Vec<ConstraintIndex> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::new(problem),
            CompilationHeuristic::default(),
            &constraints,
        );
        compiler.refine(usize::MAX, usize::MAX);
        assert_eq!(compiler.mdd().count_solutions(), BigUint::from(8u32));
    }

    #[test]
    fn the_live_layers_follow_the_scope_layers_of_the_order() {
        // `NotEquals(vars[3], vars[1])`, branched in the order [3, 1]: the constraint is in scope
        // at layers 0 and 1, so its properties are live at layer 1 only (a scope layer above,
        // and one at or below), and the full bottom-up pass visits it at layers 0 and 1.
        let mut problem = Problem::default();
        let vars = problem.add_variables(4, vec![0, 1, 2]);
        let constraint = not_equals(&mut problem, vars[3], vars[1]);
        let compiler = Compiler::new(
            Arc::new(problem),
            CompilationHeuristic {
                ordering: OrderingHeuristic::Custom(vec![3, 1]),
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &[constraint],
        );
        let position = ConstraintIndex(0);
        let live: Vec<_> = (0..3)
            .map(|layer| compiler.live_constraints(layer))
            .collect();
        assert_eq!(live, vec![vec![], vec![position], vec![]]);
        assert_eq!(
            compiler.full_pass,
            vec![vec![position], vec![position], vec![]]
        );
    }

    #[test]
    fn only_the_live_properties_are_stored() {
        // `AllDifferent` over all the variables (layers 0 to 5) and `NotEquals(vars[1],
        // vars[4])`. The latter is live at layers 2 to 4 only: above, nothing of it is assigned
        // yet; below, it is settled. Its rows are empty elsewhere, at every width, and the
        // diagram is still exact once fully refined.
        let mut problem = Problem::default();
        let vars = problem.add_variables(6, vec![0, 1, 2, 3, 4, 5]);
        let all_different_constraint = all_different(&mut problem, vars.clone());
        let not_equals_constraint = not_equals(&mut problem, vars[1], vars[4]);
        let mut compiler = Compiler::new(
            Arc::new(problem),
            CompilationHeuristic {
                ordering: OrderingHeuristic::Custom(vec![0, 1, 2, 3, 4, 5]),
                merge: MergeHeuristic::LessRelaxed,
                selection: SelectHeuristic::Greedy,
            },
            &[all_different_constraint, not_equals_constraint],
        );
        for width in [1, 2, 10, usize::MAX] {
            compiler.refine(width, usize::MAX);
            let (group_index, _) = compiler.locate[1];
            group!(&compiler.groups[group_index], |group| {
                for layer in 0..compiler.mdd.number_layers() {
                    let live = (2..=4).contains(&layer);
                    assert_eq!(group.width(layer), usize::from(live), "layer {layer}");
                    let stored = compiler.mdd.nodes[layer].len() * usize::from(live);
                    assert_eq!(group.top_down[layer].len(), stored, "layer {layer}");
                    assert_eq!(group.bottom_up[layer].len(), stored, "layer {layer}");
                }
            });
        }
        // 6! permutations, of which those with vars[1] != vars[4]: all of them.
        assert_eq!(compiler.mdd().count_solutions().to_string(), "720");
    }

    #[test]
    fn splitting_does_not_leave_the_property_tables_oversized() {
        // A 6-colouring of a 12-cycle with chords: at width 3, nodes with up to 18 parent
        // edges are split, so every split pushes several copies into each table. Once a layer
        // is merged back, its vectors must not keep the capacity of the split (see
        // `compact_around`).
        let mut problem = Problem::default();
        let vars = problem.add_variables(12, (0..6).collect());
        for i in 0..12 {
            not_equals(&mut problem, vars[i], vars[(i + 1) % 12]);
            not_equals(&mut problem, vars[i], vars[(i + 5) % 12]);
        }
        let constraints: Vec<_> = problem.iter_constraints().collect();
        let mut compiler = Compiler::new(
            Arc::new(problem),
            CompilationHeuristic::default(),
            &constraints,
        );
        compiler.refine(3, usize::MAX);
        for kind in &compiler.groups {
            group!(kind, |group| {
                for (layer, vector) in group.top_down.iter().chain(&group.bottom_up).enumerate() {
                    assert!(
                        vector.capacity()
                            <= 4 * vector
                                .len()
                                .max(4 * group.width(layer % group.top_down.len()).max(1)),
                        "a vector of layer {} holds {} properties in a capacity of {}",
                        layer % group.top_down.len(),
                        vector.len(),
                        vector.capacity()
                    );
                }
            });
        }
    }
}
