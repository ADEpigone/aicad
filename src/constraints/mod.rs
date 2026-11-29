//! Constraints, and the contract that lets the MDD compiler use them.
//!
//! This page is the reference for anyone who uses a constraint through its traits or adds a new
//! one. The meaning of each constraint and the way it is compiled are in its own module:
//! [`AllDifferent`], [`NotEquals`], [`Sum`], [`Among`], [`AtLeast`], [`Gcc`], [`Regular`],
//! [`Table`] and [`Disjunctive`].
//!
//! # Meaning
//!
//! A constraint restricts the values taken by the variables of its *scope*. It is made of two
//! parts, one trait each:
//!
//! - [`Constraint`] is the constraint itself: its scope, the test
//!   [`is_satisfied`](Constraint::is_satisfied) that defines what it means, its structural key,
//!   and the filtering of the edges of an MDD.
//! - [`Property`] and [`Propagator`] (see the [`propagator`] module) are the state that the
//!   compiler attaches to every node of the MDD for this constraint (plain data), and the
//!   operations the compiler runs on it (methods of the constraint). A property summarises the partial assignments (restricted to the scope)
//!   of the paths that reach the node, or that leave it. What is summarised, and how coarsely, is
//!   the whole design of a constraint: see the table [below](#the-constraints).
//!
//! [`is_satisfied`](Constraint::is_satisfied) is the specification. Everything else is an
//! implementation of it that can be wrong, and the tests of every constraint compare the compiled
//! MDD with it on small instances.
//!
//! # How a constraint is compiled
//!
//! ## Setup
//!
//! [`Compiler::new`](crate::mdd::Compiler::new) receives the constraints to compile.
//!
//! 1. The variables of the MDD are the union of the scopes. A variable that is in no scope has no
//!    layer, and a constraint with an empty scope is never seen by the compilation.
//! 2. The ordering heuristic chooses the order of the layers. It is then repaired so that every
//!    pair of [`precedence_edges`](Constraint::precedence_edges) holds, which is how
//!    [`Regular`] gets its variables in the order of its automaton.
//! 3. [`update_variable_ordering`](Constraint::update_variable_ordering) is called once on every
//!    constraint with the final order, before any property is created. This is when a constraint
//!    learns which layers are its own ([`is_layer_in_scope`](Constraint::is_layer_in_scope) is
//!    meaningless before), and when it can build what depends on the order, as [`Table`] does with
//!    its MDD.
//!
//! ## Properties
//!
//! Every node has, for every constraint, a *top-down* property that summarises the paths from the
//! root to the node and a *bottom-up* one for the paths from the node to the sink. Only the
//! layers in the scope of the constraint count; the others copy the property.
//!
//! - The top-down property of the root is [`empty_property`](Propagator::empty_property), and the
//!   bottom-up property of the sink is
//!   [`empty_property_backward`](Propagator::empty_property_backward): the summary of the empty
//!   path.
//! - Every other property is computed as a **fold**. It starts from
//!   [`identity_property`](Propagator::identity_property), the summary of no path at all, and
//!   absorbs one incident edge at a time: [`update`](Propagator::update) with the parent's
//!   property for the edges above a node, and
//!   [`update_backward`](Propagator::update_backward) with the child's for the edges
//!   below, when the layer of the edge is in the scope; otherwise the edge adds nothing, and the
//!   neighbour's property is absorbed as it is with [`absorb`](Propagator::absorb) (or
//!   [`absorb_backward`](Propagator::absorb_backward)), which is [`merge`](Propagator::merge)
//!   unless the property has parts that only one direction folds. A fold accumulates; it never
//!   overwrites.
//! - The value of an edge reaches a constraint as a *symbol*, what the constraint reads of it (a
//!   bit, a letter of an automaton, whether it is counted), computed once per value of each layer
//!   of the scope with [`symbol`](Propagator::symbol).
//!
//! ## Merging and collapsing
//!
//! To keep a layer under the width limit, the compiler merges two nodes: their properties are
//! combined with [`merge`](Propagator::merge), and the merged node keeps the edges of
//! both. The merged property must describe at least the paths of both, so a merged node accepts
//! more than the nodes it replaces: this is a relaxation.
//!
//! Two nodes whose top-down and bottom-up properties are equal for every constraint (compared
//! with the standard [`PartialEq`] and [`Hash`] of the property types) are collapsed into
//! one without any loss. [`push_order_key`](Propagator::push_order_key) gives the coordinates used
//! by the similarity-based merge heuristic to decide which nodes to merge.
//!
//! ## Edge filtering
//!
//! Once the properties of a layer are up to date, every edge of a layer in the scope of the
//! constraint is given to
//! [`is_assignment_invalid`](Propagator::is_assignment_invalid), with the top-down property of its
//! parent, the bottom-up property of its child and its symbol. If the answer is true the edge is
//! removed, and so are the nodes that this leaves without parent or child.
//!
//! # Laws
//!
//! A constraint is correct if its properties obey the following. They are checked on every
//! constraint by the tests of this module, with no MDD involved.
//!
//! 1. **Merge is a join.** `merge` is idempotent, commutative and associative, and
//!    [`identity_property`](Propagator::identity_property) is neutral for it.
//! 2. **A fold is a merge.** Absorbing two edges with `update` (or `update_backward`) gives the
//!    same property, whatever the order, as merging the properties obtained from each edge alone.
//! 3. **Equality is faithful.** Equal properties have equal hashes, and filter the same edges, so
//!    collapsing them loses nothing. Equality may be finer than the filtering needs, never
//!    coarser.
//! 4. **Filtering is sound.** For an assignment that satisfies the constraint,
//!    [`is_assignment_invalid`](Propagator::is_assignment_invalid) is never true on its edges,
//!    whether the properties come from that single path or from nodes obtained by merging any
//!    number of paths. It may be false on an edge that no solution uses: that is incompleteness,
//!    and the price of a relaxation.
//! 5. **Order keys have a fixed length** and hold finite numbers.
//! 6. **A single path is a single state.** The property of one path, and the empty property of
//!    the root, answer true to [`is_single_state`](Propagator::is_single_state). Merging
//!    two paths in different states gives a property that answers false, unless the constraint
//!    has nothing left to decide (see each module).
//! 7. **Absorbing is a join.** [`absorb`](Propagator::absorb) and
//!    [`absorb_backward`](Propagator::absorb_backward) are idempotent and commutative in the
//!    property absorbed: absorbing the same neighbour twice, or two neighbours in either order,
//!    gives the same property. The compiler relies on it to absorb each neighbour of a node once,
//!    however many edges lead to it.
//!
//! A merged node can remove an edge that one of the nodes it replaces keeps, when that node holds
//! no solution at all: soundness is about solutions, not about every path. The tests also check
//! that, on the properties of a single path, every constraint removes an assignment that violates
//! it.
//!
//! # The constraints
//!
//! | Constraint | State of a node | Merge | Edge removed when | Single state when |
//! |---|---|---|---|---|
//! | [`AllDifferent`] | two bitsets of values: taken on all paths, taken on some path | intersection, union | the value is taken on all paths; a Hall set is full | the two sets are equal |
//! | [`NotEquals`] | bitset of the values of `x` and `y` seen on the paths | union | the other side holds only that value | `x` has one value, or `y` is assigned |
//! | [`Sum`] | interval of the sums | smallest min, largest max | the target is out of the interval (bounds only) | the interval is a point |
//! | [`Among`] | interval of the counts of values of a set | smallest min, largest max | the bounds are out of the interval (bounds only) | the interval is a point |
//! | [`AtLeast`] | the same, capped at the lower bound | smallest min, largest max | the largest count cannot reach the lower bound | the interval is a point |
//! | [`Gcc`] | one interval per bounded value, capped at its lower bound when its upper bound cannot bind | per value | a bound is out of its interval (bounds only) | every interval is a point |
//! | [`Regular`] | bitset of automaton states | union | no state of the parent leads into the child | at most one state |
//! | [`Table`] | sorted set of nodes of the reduced MDD of the tuples | union | no node of the parent leads into a node of the child | at most one node |
//! | [`Disjunctive`] | the two sets of [`AllDifferent`], plus the earliest completion time (top-down) or the latest start time (bottom-up), each as a best and a worst case | as [`AllDifferent`]; smallest best case, largest worst case (reversed bottom-up) | the job is placed already, a job cannot be placed anywhere, or it cannot end in its window | the sets are equal and each time has one case |
//!
//! "Bounds only" means that a count that is inside the interval but not reachable is not
//! detected: a compiled MDD can keep violating paths until nodes are split enough for the
//! intervals to shrink to single values.
//!
//! # Design notes
//!
//! - **Properties are plain data.** A property holds its state and nothing else; the data needed
//!   to fold it (a value map, a transition table, a bound) stays in its constraint, whose methods
//!   do every operation. The compiler stores one property per node, per constraint and per
//!   direction, so the size of a property is the size of the diagram in memory: the counts are
//!   `u32`, the bitsets two words, and no property holds a shared pointer, whose copy would
//!   also cost an atomic operation.
//! - **Domains are read at construction, or not at all.** [`AllDifferent`], [`NotEquals`] and
//!   [`Regular`] number the values of the domains of their scope when they are built; shrinking a
//!   domain afterwards is fine, growing one is not (see each module). The other constraints do not
//!   read domains.
//! - **Constructors panic on a malformed constraint** (a repeated variable, an automaton that
//!   leaves its own states), except [`AllDifferent`] and [`NotEquals`] on a repeated variable,
//!   which are accepted with a warning and have no solution: this lets a learned constraint on an
//!   UNSAT problem be added on the fly and make the compilation conclude.
//! - **[`name`](Constraint::name) is a label** of the logs and metrics: renaming a constraint
//!   changes them. [`as_any`](Constraint::as_any) exists so that code specialised to a kind of
//!   constraint can downcast.
//! - **The set of constraints is closed.** [`ConstraintShapeKey`] is an enum that the arena
//!   matches exhaustively to rebuild a constraint from its key, so a constraint cannot be added
//!   from outside the crate: adding one means editing it, which the checklist below describes.
//!
//! # References
//!
//! The scheme above, a relaxed MDD that is refined by splitting nodes and filtered with local
//! information kept on its nodes, comes from the literature on MDD-based constraint programming.
//! The references that are specific to a constraint are in its module.
//!
//! - H. R. Andersen, T. Hadzic, J. N. Hooker and P. Tiedemann. *A constraint store based on
//!   multivalued decision diagrams.* CP 2007, LNCS 4741, pp. 118-132. The MDD as a relaxed
//!   constraint store of limited width, which is a domain store when the width is one, and the
//!   first propagators on it.
//! - T. Hadzic, J. N. Hooker, B. O'Sullivan and P. Tiedemann. *Approximate compilation of
//!   constraints into multivalued decision diagrams.* CP 2008, LNCS 5202, pp. 448-462. Node
//!   splitting driven by an equivalence test of the partial assignments, which gives the exact
//!   diagram, and its relaxation by a distance between them.
//! - S. Hoda, W.-J. van Hoeve and J. N. Hooker. *A systematic approach to MDD-based constraint
//!   programming.* CP 2010, LNCS 6308, pp. 266-280. Propagators written as a top-down and a
//!   bottom-up information on the nodes, combined along the edges, which is the shape of a
//!   [`Property`].
//! - R. Gentzel, L. Michel and W.-J. van Hoeve. *HADDOCK: a language and architecture for decision
//!   diagram compilation.* CP 2020. The same scheme made generic: states, forward and reverse
//!   transitions, relaxation and transition existence functions as the specification of a
//!   constraint, and construction by a width-one diagram that is split and filtered.
//!
//! # Adding a constraint
//!
//! 1. **Write the module** `src/constraints/<name>.rs`, with the `//!` sections of the existing
//!    ones: *Meaning*, *How it compiles* (*Property update*, *Node merging*, *Edge filtering*),
//!    *Design notes*, *Example*. [`among`](mod@among) is the shortest model to follow. Say what an empty
//!    scope, a repeated variable and a changed domain do.
//! 2. **Implement [`Constraint`] and [`Propagator`]**: the constraint names its property type,
//!    which implements [`Property`], and its symbol type, and implements every operation on the
//!    property. See the [`propagator`] module for the division of work between the two traits. Let the constructor panic on input that cannot mean anything.
//! 3. **Declare it** here (`pub mod` and `pub use`, and the `sealed::Sealed` impls of the
//!    constraint and of its property).
//! 4. **Add a variant to [`ConstraintShapeKey`]** and to [`arity`](ConstraintShapeKey::arity), and
//!    return it from `structural_key`. The key must hold everything the compiled structure
//!    depends on and nothing else, in a canonical form (sort the sets).
//! 5. **Rebuild it in the arena**: add the case to `instantiate_constraint` in `mdd/arena.rs`;
//!    the compiler points at it, since the match is exhaustive.
//! 6. **Wire it into the compiler**: a variant of the `Kind` enum in `mdd/compiler.rs`, a branch
//!    of `build_groups` (both of its matches), and an arm in each match of the `group!` macro.
//! 7. **Expose it**: a function in `modelling`, and the Python binding in `pyaicad` if it is
//!    part of the Python model.
//! 8. **Test it** against `is_satisfied` and a brute-force oracle: the compiled MDD must contain
//!    every solution at every width, and be exact once it is fully refined and propagated. Add
//!    an instance to `test_contract` at the end of this file, which checks the laws above.
//!
//! # Example
//!
//! The compiler's walk can be done by hand. Between two and three of three binary variables must
//! take the value 1; after `x1 = 1` and before `x3 = 0`, the middle variable must be 1.
//!
//! ```
//! use aicad::constraints::{Among, Constraint, Propagator};
//! use aicad::modelling::*;
//! use rustc_hash::FxHashSet;
//!
//! let mut problem = Problem::default();
//! let vars = problem.add_variables(3, vec![0, 1]);
//! let mut among = Among::new(vars.clone(), FxHashSet::from_iter([1]), 2, 3);
//! // The layers are in the order of the variables, so all three are in the scope.
//! among.update_variable_ordering(&vars);
//!
//! // The node reached by x1 = 1, from the root.
//! let mut above = among.identity_property();
//! among.update(&mut above, &among.empty_property(), among.symbol(1));
//!
//! // The node left by x3 = 0, towards the sink.
//! let mut below = among.identity_property();
//! among.update_backward(&mut below, &among.empty_property_backward(), among.symbol(0));
//!
//! // At layer 1, x2 = 0 would leave a single 1, x2 = 1 makes two.
//! assert!(among.is_assignment_invalid(&above, &below, 1, among.symbol(0)));
//! assert!(!among.is_assignment_invalid(&above, &below, 1, among.symbol(1)));
//! ```
#![deny(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]

pub mod all_different;
pub mod among;
pub mod at_least;
mod builders;
pub mod disjunctive;
pub mod gcc;
pub mod not_equals;
pub mod propagator;
pub mod regular;
pub mod sum;
pub mod table;

use std::any::Any;

use crate::modelling::*;

pub use all_different::{AllDifferent, AllDifferentProperty};
pub use among::{Among, AmongProperty};
pub use at_least::{AtLeast, AtLeastProperty};
pub use disjunctive::{Disjunctive, DisjunctiveProperty, DisjunctiveSymbol, SetupTimes};
pub use gcc::{Gcc, GccProperty};
pub use not_equals::{NotEquals, NotEqualsProperty};
pub use regular::{Regular, RegularProperty};
pub use sum::{Sum, SumProperty};
pub use table::{Table, TableProperty};

#[doc(inline)]
pub use propagator::{Propagator, Property};

/// The fold of one edge as the tests write it: by its value, and whether its layer is in the scope
/// (folded with the value's symbol) or not (absorbed). The compiler never needs it: it computes
/// the symbols once and knows the scope of each layer.
#[cfg(test)]
pub(crate) trait TestFolds: Propagator {
    /// Folds into `property` the edge of value `value` above the node, whose parent holds `other`.
    fn fold(
        &self,
        property: &mut Self::Property,
        other: &Self::Property,
        value: isize,
        in_scope: bool,
    ) {
        if in_scope {
            self.update(property, other, self.symbol(value));
        } else {
            self.absorb(property, other);
        }
    }

    /// Folds into `property` the edge of value `value` below the node, whose child holds `other`.
    fn fold_backward(
        &self,
        property: &mut Self::Property,
        other: &Self::Property,
        value: isize,
        in_scope: bool,
    ) {
        if in_scope {
            self.update_backward(property, other, self.symbol(value));
        } else {
            self.absorb_backward(property, other);
        }
    }
}

#[cfg(test)]
impl<C: Propagator> TestFolds for C {}

#[doc(inline)]
pub use crate::modelling::{Constraint, ConstraintShapeKey, SetupRelaxation};
pub use builders::*;

/// Marks the types that may implement [`Property`] and [`Propagator`]: the set of constraints is
/// closed (see [`ConstraintShapeKey`]), and this keeps their property machinery an internal
/// contract that the compiler can rely on.
pub(crate) mod sealed {
    /// Implemented for the nine constraints of the crate and for their nine property types.
    pub trait Sealed {}
}

impl sealed::Sealed for AllDifferent {}
impl sealed::Sealed for Among {}
impl sealed::Sealed for AtLeast {}
impl sealed::Sealed for Disjunctive {}
impl sealed::Sealed for Gcc {}
impl sealed::Sealed for NotEquals {}
impl sealed::Sealed for Regular {}
impl sealed::Sealed for Sum {}
impl sealed::Sealed for Table {}

impl sealed::Sealed for all_different::AllDifferentProperty {}
impl sealed::Sealed for among::AmongProperty {}
impl sealed::Sealed for at_least::AtLeastProperty {}
impl sealed::Sealed for disjunctive::DisjunctiveProperty {}
impl sealed::Sealed for gcc::GccProperty {}
impl sealed::Sealed for not_equals::NotEqualsProperty {}
impl sealed::Sealed for regular::RegularProperty {}
impl sealed::Sealed for sum::SumProperty {}
impl sealed::Sealed for table::TableProperty {}

#[cfg(test)]
mod test_contract {
    //! Tests of the contract itself, run on every constraint. No MDD is
    //! built: the properties are walked by hand, the way the compiler walks them, on a few tiny
    //! instances. What is specific to one constraint is tested in its own module.
    //!
    //! The traits are typed, so the tests dispatch on a small enum that pairs each constraint of
    //! the crate with its property. It is the test-side mirror of what the compiler does with its
    //! `Kind` variants.

    use super::*;
    use deepsize::DeepSizeOf;
    use rustc_hash::{FxHashSet, FxHasher};
    use std::any::TypeId;
    use std::hash::Hash;

    // ----------------------------------------------------------------------------------------
    // The test shim: one property type for all the constraints
    // ----------------------------------------------------------------------------------------

    /// A property of any constraint of the crate, for the tests that walk every constraint
    /// through the same code.
    #[derive(Clone, Debug)]
    enum AnyProperty {
        AllDifferent(AllDifferentProperty),
        Among(AmongProperty),
        AtLeast(AtLeastProperty),
        Disjunctive(DisjunctiveProperty),
        Gcc(GccProperty),
        NotEquals(NotEqualsProperty),
        Regular(RegularProperty),
        Sum(SumProperty),
        Table(TableProperty),
    }

    /// Turns the concrete property of a constraint into an [`AnyProperty`].
    trait IntoAnyProperty {
        fn into_any_property(self) -> AnyProperty;
    }

    macro_rules! into_any_property {
        ($($variant:ident => $ty:ty),* $(,)?) => {
            $(impl IntoAnyProperty for $ty {
                fn into_any_property(self) -> AnyProperty {
                    AnyProperty::$variant(self)
                }
            })*
        };
    }

    into_any_property!(
        AllDifferent => AllDifferentProperty,
        Among => AmongProperty,
        AtLeast => AtLeastProperty,
        Disjunctive => DisjunctiveProperty,
        Gcc => GccProperty,
        NotEquals => NotEqualsProperty,
        Regular => RegularProperty,
        Sum => SumProperty,
        Table => TableProperty,
    );

    impl AnyProperty {
        fn new<P: Property + IntoAnyProperty>(property: P) -> Self {
            property.into_any_property()
        }
    }

    /// Runs `$body` with `$c` bound to the concrete constraint behind `$constraint` and `$p`
    /// (and `$q`) to the concrete properties: the operations on properties are methods of their
    /// constraint.
    macro_rules! with_constraint {
        ($constraint:expr, $a:expr, |$c:ident, $p:ident| $body:expr) => {{
            let any = $constraint.as_any();
            match $a {
                AnyProperty::AllDifferent($p) => {
                    let $c = any.downcast_ref::<AllDifferent>().unwrap();
                    $body
                }
                AnyProperty::Among($p) => {
                    let $c = any.downcast_ref::<Among>().unwrap();
                    $body
                }
                AnyProperty::AtLeast($p) => {
                    let $c = any.downcast_ref::<AtLeast>().unwrap();
                    $body
                }
                AnyProperty::Disjunctive($p) => {
                    let $c = any.downcast_ref::<Disjunctive>().unwrap();
                    $body
                }
                AnyProperty::Gcc($p) => {
                    let $c = any.downcast_ref::<Gcc>().unwrap();
                    $body
                }
                AnyProperty::NotEquals($p) => {
                    let $c = any.downcast_ref::<NotEquals>().unwrap();
                    $body
                }
                AnyProperty::Regular($p) => {
                    let $c = any.downcast_ref::<Regular>().unwrap();
                    $body
                }
                AnyProperty::Sum($p) => {
                    let $c = any.downcast_ref::<Sum>().unwrap();
                    $body
                }
                AnyProperty::Table($p) => {
                    let $c = any.downcast_ref::<Table>().unwrap();
                    $body
                }
            }
        }};
        ($constraint:expr, $a:expr, $b:expr, |$c:ident, $p:ident, $q:ident| $body:expr) => {{
            let any = $constraint.as_any();
            match ($a, $b) {
                (AnyProperty::AllDifferent($p), AnyProperty::AllDifferent($q)) => {
                    let $c = any.downcast_ref::<AllDifferent>().unwrap();
                    $body
                }
                (AnyProperty::Among($p), AnyProperty::Among($q)) => {
                    let $c = any.downcast_ref::<Among>().unwrap();
                    $body
                }
                (AnyProperty::AtLeast($p), AnyProperty::AtLeast($q)) => {
                    let $c = any.downcast_ref::<AtLeast>().unwrap();
                    $body
                }
                (AnyProperty::Disjunctive($p), AnyProperty::Disjunctive($q)) => {
                    let $c = any.downcast_ref::<Disjunctive>().unwrap();
                    $body
                }
                (AnyProperty::Gcc($p), AnyProperty::Gcc($q)) => {
                    let $c = any.downcast_ref::<Gcc>().unwrap();
                    $body
                }
                (AnyProperty::NotEquals($p), AnyProperty::NotEquals($q)) => {
                    let $c = any.downcast_ref::<NotEquals>().unwrap();
                    $body
                }
                (AnyProperty::Regular($p), AnyProperty::Regular($q)) => {
                    let $c = any.downcast_ref::<Regular>().unwrap();
                    $body
                }
                (AnyProperty::Sum($p), AnyProperty::Sum($q)) => {
                    let $c = any.downcast_ref::<Sum>().unwrap();
                    $body
                }
                (AnyProperty::Table($p), AnyProperty::Table($q)) => {
                    let $c = any.downcast_ref::<Table>().unwrap();
                    $body
                }
                _ => unreachable!("properties of two different constraints"),
            }
        }};
    }

    /// Builds a property with the `Propagator` method of the same name on the concrete
    /// constraint, wrapped into an [`AnyProperty`].
    macro_rules! new_property {
        ($constraint:expr, $method:ident($($args:expr),*)) => {
            {
                let constraint: &dyn Constraint = $constraint;
                let constraint = constraint.as_any();
                if let Some(c) = constraint.downcast_ref::<AllDifferent>() {
                    AnyProperty::new(Propagator::$method(c, $($args),*))
                } else if let Some(c) = constraint.downcast_ref::<Among>() {
                    AnyProperty::new(Propagator::$method(c, $($args),*))
                } else if let Some(c) = constraint.downcast_ref::<AtLeast>() {
                    AnyProperty::new(Propagator::$method(c, $($args),*))
                } else if let Some(c) = constraint.downcast_ref::<Disjunctive>() {
                    AnyProperty::new(Propagator::$method(c, $($args),*))
                } else if let Some(c) = constraint.downcast_ref::<Gcc>() {
                    AnyProperty::new(Propagator::$method(c, $($args),*))
                } else if let Some(c) = constraint.downcast_ref::<NotEquals>() {
                    AnyProperty::new(Propagator::$method(c, $($args),*))
                } else if let Some(c) = constraint.downcast_ref::<Regular>() {
                    AnyProperty::new(Propagator::$method(c, $($args),*))
                } else if let Some(c) = constraint.downcast_ref::<Sum>() {
                    AnyProperty::new(Propagator::$method(c, $($args),*))
                } else if let Some(c) = constraint.downcast_ref::<Table>() {
                    AnyProperty::new(Propagator::$method(c, $($args),*))
                } else {
                    unreachable!("unknown constraint kind")
                }
            }
        };
    }

    /// Calls [`Propagator::is_assignment_invalid`] on the concrete constraint and properties.
    macro_rules! invalid {
        ($constraint:expr, $parent:expr, $child:expr, $layer:expr, $assignment:expr) => {{
            let constraint: &dyn Constraint = $constraint;
            let constraint = constraint.as_any();
            let parent = $parent;
            let child = $child;
            if let Some(c) = constraint.downcast_ref::<AllDifferent>() {
                if let (AnyProperty::AllDifferent(p), AnyProperty::AllDifferent(ch)) =
                    (parent, child)
                {
                    Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
                } else {
                    unreachable!("properties of two different constraints")
                }
            } else if let Some(c) = constraint.downcast_ref::<Among>() {
                if let (AnyProperty::Among(p), AnyProperty::Among(ch)) = (parent, child) {
                    Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
                } else {
                    unreachable!("properties of two different constraints")
                }
            } else if let Some(c) = constraint.downcast_ref::<AtLeast>() {
                if let (AnyProperty::AtLeast(p), AnyProperty::AtLeast(ch)) = (parent, child) {
                    Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
                } else {
                    unreachable!("properties of two different constraints")
                }
            } else if let Some(c) = constraint.downcast_ref::<Disjunctive>() {
                if let (AnyProperty::Disjunctive(p), AnyProperty::Disjunctive(ch)) = (parent, child)
                {
                    Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
                } else {
                    unreachable!("properties of two different constraints")
                }
            } else if let Some(c) = constraint.downcast_ref::<Gcc>() {
                if let (AnyProperty::Gcc(p), AnyProperty::Gcc(ch)) = (parent, child) {
                    Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
                } else {
                    unreachable!("properties of two different constraints")
                }
            } else if let Some(c) = constraint.downcast_ref::<NotEquals>() {
                if let (AnyProperty::NotEquals(p), AnyProperty::NotEquals(ch)) = (parent, child) {
                    Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
                } else {
                    unreachable!("properties of two different constraints")
                }
            } else if let Some(c) = constraint.downcast_ref::<Regular>() {
                if let (AnyProperty::Regular(p), AnyProperty::Regular(ch)) = (parent, child) {
                    Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
                } else {
                    unreachable!("properties of two different constraints")
                }
            } else if let Some(c) = constraint.downcast_ref::<Sum>() {
                if let (AnyProperty::Sum(p), AnyProperty::Sum(ch)) = (parent, child) {
                    Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
                } else {
                    unreachable!("properties of two different constraints")
                }
            } else if let Some(c) = constraint.downcast_ref::<Table>() {
                if let (AnyProperty::Table(p), AnyProperty::Table(ch)) = (parent, child) {
                    Propagator::is_assignment_invalid(c, p, ch, $layer, c.symbol($assignment))
                } else {
                    unreachable!("properties of two different constraints")
                }
            } else {
                unreachable!("unknown constraint kind")
            }
        }};
    }

    impl AnyProperty {
        /// The fold of one edge above the node (see `TestFolds::fold`).
        fn update(&mut self, c: &dyn Constraint, other: &Self, value: isize, in_scope: bool) {
            with_constraint!(c, self, other, |c, p, q| c.fold(p, q, value, in_scope));
        }

        /// The fold of one edge below the node (see `TestFolds::fold_backward`).
        fn update_backward(
            &mut self,
            c: &dyn Constraint,
            other: &Self,
            value: isize,
            in_scope: bool,
        ) {
            with_constraint!(c, self, other, |c, p, q| c
                .fold_backward(p, q, value, in_scope));
        }

        /// [`Propagator::merge`]
        fn merge(&mut self, c: &dyn Constraint, other: &Self) {
            with_constraint!(c, self, other, |c, p, q| c.merge(p, q));
        }

        /// [`Propagator::push_order_key`]
        fn order_key(&self, c: &dyn Constraint) -> Vec<f64> {
            let mut key = Vec::new();
            with_constraint!(c, self, |c, p| c.push_order_key(p, &mut key));
            key
        }

        /// [`Propagator::is_single_state`], for the top-down property of a node of `layer`.
        fn is_single_state(&self, c: &dyn Constraint, layer: usize) -> bool {
            with_constraint!(c, self, |c, p| c.is_single_state(p, layer))
        }

        /// The size of the concrete property, as `deep_size_of` reports it.
        fn deep_size(&self) -> usize {
            match self {
                AnyProperty::AllDifferent(p) => p.deep_size_of(),
                AnyProperty::Among(p) => p.deep_size_of(),
                AnyProperty::AtLeast(p) => p.deep_size_of(),
                AnyProperty::Disjunctive(p) => p.deep_size_of(),
                AnyProperty::Gcc(p) => p.deep_size_of(),
                AnyProperty::NotEquals(p) => p.deep_size_of(),
                AnyProperty::Regular(p) => p.deep_size_of(),
                AnyProperty::Sum(p) => p.deep_size_of(),
                AnyProperty::Table(p) => p.deep_size_of(),
            }
        }

        fn hash_of(&self) -> u64 {
            use std::hash::Hasher;
            let mut hasher = FxHasher::default();
            Hash::hash(self, &mut hasher);
            hasher.finish()
        }
    }

    impl PartialEq for AnyProperty {
        fn eq(&self, other: &Self) -> bool {
            match (self, other) {
                (Self::AllDifferent(a), Self::AllDifferent(b)) => a == b,
                (Self::Among(a), Self::Among(b)) => a == b,
                (Self::AtLeast(a), Self::AtLeast(b)) => a == b,
                (Self::Disjunctive(a), Self::Disjunctive(b)) => a == b,
                (Self::Gcc(a), Self::Gcc(b)) => a == b,
                (Self::NotEquals(a), Self::NotEquals(b)) => a == b,
                (Self::Regular(a), Self::Regular(b)) => a == b,
                (Self::Sum(a), Self::Sum(b)) => a == b,
                (Self::Table(a), Self::Table(b)) => a == b,
                _ => false,
            }
        }
    }

    impl Eq for AnyProperty {}

    impl std::hash::Hash for AnyProperty {
        fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
            match self {
                AnyProperty::AllDifferent(p) => p.hash(state),
                AnyProperty::Among(p) => p.hash(state),
                AnyProperty::AtLeast(p) => p.hash(state),
                AnyProperty::Disjunctive(p) => p.hash(state),
                AnyProperty::Gcc(p) => p.hash(state),
                AnyProperty::NotEquals(p) => p.hash(state),
                AnyProperty::Regular(p) => p.hash(state),
                AnyProperty::Sum(p) => p.hash(state),
                AnyProperty::Table(p) => p.hash(state),
            }
        }
    }

    // ----------------------------------------------------------------------------------------
    // Instances
    // ----------------------------------------------------------------------------------------

    /// A constraint on variables `0..domains.len()`, branched in this order (the variable `i` is
    /// at layer `i`), with its ordering already set.
    struct Instance {
        name: &'static str,
        domains: Vec<Vec<isize>>,
        constraint: Box<dyn Constraint>,
        /// `TypeId` of the concrete constraint, which `as_any` must give back.
        type_id: TypeId,
        /// Number of variables in the scope.
        scope_len: usize,
        /// Whether an assignment that violates the constraint is always removed somewhere along
        /// its path when the properties are exact (those of a single path).
        complete: bool,
    }

    impl Instance {
        fn new<C: Constraint + 'static>(
            name: &'static str,
            domains: Vec<Vec<isize>>,
            scope: &[usize],
            make: impl FnOnce(Vec<VariableIndex>, &Problem) -> C,
            complete: bool,
        ) -> Self {
            let mut problem = Problem::default();
            let vars: Vec<VariableIndex> = domains
                .iter()
                .map(|d| problem.add_variable(d.clone()))
                .collect();
            let mut constraint = make(scope.iter().map(|&i| vars[i]).collect(), &problem);
            constraint.update_variable_ordering(&vars);
            Self {
                name,
                domains,
                constraint: Box::new(constraint),
                type_id: TypeId::of::<C>(),
                scope_len: scope.len(),
                complete,
            }
        }

        fn layers(&self) -> usize {
            self.domains.len()
        }
    }

    fn doms(n: usize, d: isize) -> Vec<Vec<isize>> {
        vec![(0..d).collect(); n]
    }

    fn set(values: &[isize]) -> FxHashSet<isize> {
        values.iter().copied().collect()
    }

    /// The automaton "a 1 is never followed by a 0" over {0, 1, 2}.
    fn no_one_then_zero() -> Vec<Vec<Option<usize>>> {
        vec![
            vec![Some(1), Some(2), Some(3)],
            vec![Some(1), Some(2), Some(3)],
            vec![None, Some(2), Some(3)],
            vec![Some(1), Some(2), Some(3)],
        ]
    }

    /// `count` distinct tuples of `arity` values below `values`, drawn with a fixed seed.
    fn table_tuples(arity: usize, values: usize, count: usize, seed: u64) -> Vec<Vec<isize>> {
        let mut rng = Lcg(seed);
        let mut tuples: Vec<Vec<isize>> = vec![];
        while tuples.len() < count {
            let tuple: Vec<isize> = (0..arity).map(|_| rng.below(values) as isize).collect();
            if !tuples.contains(&tuple) {
                tuples.push(tuple);
            }
        }
        tuples
    }

    /// One or two instances of each constraint, some with layers out of their scope.
    fn instances() -> Vec<Instance> {
        let mut instances = vec![
            Instance::new(
                "AllDifferent",
                doms(4, 4),
                &[0, 1, 2, 3],
                AllDifferent::new,
                true,
            ),
            Instance::new(
                "AllDifferent, partial scope",
                doms(5, 3),
                &[0, 1, 3],
                AllDifferent::new,
                true,
            ),
            Instance::new(
                "NotEquals",
                doms(4, 3),
                &[1, 3],
                |v, p| NotEquals::new(v[0], v[1], p),
                true,
            ),
            Instance::new(
                "Among",
                doms(4, 3),
                &[0, 1, 2, 3],
                |v, _| Among::new(v, set(&[1, 2]), 1, 2),
                true,
            ),
            Instance::new(
                "Among, partial scope",
                doms(5, 3),
                &[0, 2, 3, 4],
                |v, _| Among::new(v, set(&[1, 2]), 1, 2),
                true,
            ),
            Instance::new(
                "AtLeast",
                doms(4, 3),
                &[0, 1, 2, 3],
                |v, _| AtLeast::new(v, set(&[1]), 2),
                true,
            ),
            Instance::new(
                "AtLeast, partial scope",
                doms(5, 3),
                &[1, 2, 4],
                |v, _| AtLeast::new(v, set(&[0, 2]), 2),
                true,
            ),
            Instance::new(
                "Gcc",
                doms(4, 3),
                &[0, 1, 2, 3],
                |v, _| Gcc::new(v, vec![(0, 1, 2), (1, 0, 1), (2, 1, 3)]),
                true,
            ),
            Instance::new(
                "Gcc, saturating bounds",
                doms(4, 3),
                &[0, 1, 2, 3],
                |v, _| Gcc::new(v, vec![(0, 1, 4), (1, 0, 4)]),
                true,
            ),
            Instance::new(
                "Gcc, partial scope",
                doms(5, 3),
                &[0, 1, 3, 4],
                |v, _| Gcc::new(v, vec![(0, 1, 2), (1, 1, 1)]),
                true,
            ),
            Instance::new(
                "Sum",
                doms(4, 3),
                &[0, 1, 2, 3],
                |v, p| Sum::new(v, 4, p),
                true,
            ),
            Instance::new(
                "Sum, partial scope",
                doms(5, 3),
                &[0, 1, 3],
                |v, p| Sum::new(v, 3, p),
                true,
            ),
            Instance::new(
                "Regular",
                doms(4, 3),
                &[0, 1, 2, 3],
                |v, p| Regular::new(v, no_one_then_zero(), 0, FxHashSet::from_iter([0, 1, 2]), p),
                true,
            ),
            Instance::new(
                "Table",
                doms(4, 3),
                &[0, 1, 2, 3],
                |v, _| Table::new(v, table_tuples(4, 3, 20, 11)),
                true,
            ),
            Instance::new(
                "Table, partial scope, scope out of order",
                doms(5, 3),
                &[3, 0, 2],
                |v, _| Table::new(v, table_tuples(3, 3, 9, 12)),
                true,
            ),
            Instance::new(
                "Table, one column",
                doms(3, 3),
                &[1],
                |v, _| Table::new(v, vec![vec![0], vec![2]]),
                true,
            ),
            Instance::new(
                "Disjunctive",
                doms(4, 4),
                &[0, 1, 2, 3],
                |v, p| {
                    Disjunctive::new(
                        v,
                        vec![0, 1, 0, 3],
                        vec![9, 6, 12, 14],
                        vec![3, 2, 4, 2],
                        None,
                        None,
                        false,
                        p,
                    )
                },
                true,
            ),
            Instance::new(
                "Disjunctive, with precedences",
                doms(4, 4),
                &[0, 1, 2, 3],
                |v, p| {
                    Disjunctive::new(
                        v,
                        vec![0, 0, 0, 2],
                        vec![12, 12, 12, 14],
                        vec![3, 2, 4, 2],
                        Some(vec![(2, 0), (1, 3)]),
                        None,
                        false,
                        p,
                    )
                },
                true,
            ),
            Instance::new(
                "Disjunctive, padded",
                doms(4, 4),
                &[0, 1, 2, 3],
                |v, p| {
                    Disjunctive::new(
                        v,
                        vec![0, 1, 0],
                        vec![9, 6, 12],
                        vec![3, 2, 4],
                        None,
                        None,
                        true,
                        p,
                    )
                },
                true,
            ),
            Instance::new(
                "Disjunctive, padded, with precedences, partial scope",
                doms(5, 4),
                &[0, 2, 3, 4],
                |v, p| {
                    Disjunctive::new(
                        v,
                        vec![0, 0, 0],
                        vec![9, 7, 9],
                        vec![2, 2, 2],
                        Some(vec![(0, 2)]),
                        None,
                        true,
                        p,
                    )
                },
                true,
            ),
            Instance::new(
                "Disjunctive, partial scope",
                doms(5, 3),
                &[0, 2, 3],
                |v, p| {
                    Disjunctive::new(
                        v,
                        vec![2, 0, 1],
                        vec![9, 5, 6],
                        vec![3, 2, 2],
                        None,
                        None,
                        false,
                        p,
                    )
                },
                true,
            ),
            Instance::new(
                "Regular, partial scope",
                doms(5, 3),
                &[0, 2, 3],
                |v, p| Regular::new(v, no_one_then_zero(), 0, FxHashSet::from_iter([1, 2, 3]), p),
                true,
            ),
        ];
        for relaxation in SetupRelaxation::ALL {
            instances.extend(disjunctive_setup_instances(relaxation));
        }
        instances
    }

    /// The instances of `Disjunctive` with setup times, for one relaxation.
    fn disjunctive_setup_instances(relaxation: SetupRelaxation) -> Vec<Instance> {
        let (full, partial, padded) = match relaxation {
            SetupRelaxation::LastJob => (
                "Disjunctive, with setup times, last job",
                "Disjunctive, with setup times and precedences, partial scope, last job",
                "Disjunctive, padded, with setup times, last job",
            ),
            SetupRelaxation::LastSet => (
                "Disjunctive, with setup times, last set",
                "Disjunctive, with setup times and precedences, partial scope, last set",
                "Disjunctive, padded, with setup times, last set",
            ),
            SetupRelaxation::ArcTimes => (
                "Disjunctive, with setup times, arc times",
                "Disjunctive, with setup times and precedences, partial scope, arc times",
                "Disjunctive, padded, with setup times, arc times",
            ),
        };
        vec![
            Instance::new(
                full,
                doms(4, 4),
                &[0, 1, 2, 3],
                |v, p| {
                    Disjunctive::new(
                        v,
                        vec![0, 0, 1, 2],
                        vec![14, 12, 16, 18],
                        vec![3, 2, 4, 2],
                        None,
                        Some(
                            SetupTimes::new(vec![
                                vec![0, 2, 1, 3],
                                vec![1, 0, 3, 0],
                                vec![2, 1, 0, 2],
                                vec![0, 2, 1, 0],
                            ])
                            .with_relaxation(relaxation),
                        ),
                        false,
                        p,
                    )
                },
                true,
            ),
            Instance::new(
                partial,
                doms(5, 3),
                &[0, 2, 3],
                |v, p| {
                    Disjunctive::new(
                        v,
                        vec![0, 0, 0],
                        vec![9, 7, 9],
                        vec![2, 2, 2],
                        Some(vec![(0, 2)]),
                        Some(
                            SetupTimes::new(vec![vec![0, 1, 2], vec![2, 0, 1], vec![1, 3, 0]])
                                .with_relaxation(relaxation),
                        ),
                        false,
                        p,
                    )
                },
                true,
            ),
            Instance::new(
                padded,
                doms(4, 4),
                &[0, 1, 2],
                |v, p| {
                    Disjunctive::new(
                        v,
                        vec![0, 0, 1],
                        vec![9, 8, 12],
                        vec![2, 2, 3],
                        Some(vec![(1, 2)]),
                        Some(
                            SetupTimes::new(vec![vec![0, 2, 1], vec![1, 0, 3], vec![2, 1, 0]])
                                .with_relaxation(relaxation),
                        ),
                        true,
                        p,
                    )
                },
                true,
            ),
        ]
    }

    // ----------------------------------------------------------------------------------------
    // Walking the properties by hand
    // ----------------------------------------------------------------------------------------

    /// All the assignments of the instance.
    fn assignments(instance: &Instance) -> Vec<Vec<isize>> {
        let mut all: Vec<Vec<isize>> = vec![vec![]];
        for domain in &instance.domains {
            all = all
                .into_iter()
                .flat_map(|prefix| {
                    domain.iter().map(move |&v| {
                        let mut t = prefix.clone();
                        t.push(v);
                        t
                    })
                })
                .collect();
        }
        all
    }

    /// The top-down property of a node reached by the path `prefix`, from the root.
    fn top_down(constraint: &dyn Constraint, prefix: &[isize]) -> AnyProperty {
        let mut property = new_property!(constraint, empty_property());
        for (layer, &value) in prefix.iter().enumerate() {
            let mut next = new_property!(constraint, identity_property());
            next.update(
                constraint,
                &property,
                value,
                constraint.is_layer_in_scope(layer),
            );
            property = next;
        }
        property
    }

    /// The bottom-up property of the node at layer `from`, left by the path `t[from..]`, down to
    /// the sink of an MDD of `t.len()` layers.
    fn bottom_up(constraint: &dyn Constraint, from: usize, t: &[isize]) -> AnyProperty {
        let mut property = new_property!(constraint, empty_property_backward());
        for layer in (from..t.len()).rev() {
            let mut next = new_property!(constraint, identity_property());
            next.update_backward(
                constraint,
                &property,
                t[layer],
                constraint.is_layer_in_scope(layer),
            );
            property = next;
        }
        property
    }

    /// Whether the edge of value `t[layer]` is removed on the path `t`, with exact properties.
    fn removed_at(constraint: &dyn Constraint, t: &[isize], layer: usize) -> bool {
        let parent = top_down(constraint, &t[..layer]);
        let child = bottom_up(constraint, layer + 1, t);
        invalid!(constraint, &parent, &child, layer, t[layer])
    }

    /// A small deterministic generator, to sample the pairs and triples of properties.
    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, bound: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % bound
        }
    }

    /// For each layer `l`, the top-down properties of every prefix of length `l`, plus a few
    /// merges of two of them (relaxed nodes).
    fn top_down_pool(instance: &Instance, rng: &mut Lcg) -> Vec<Vec<AnyProperty>> {
        let c = instance.constraint.as_ref();
        let all = assignments(instance);
        (0..instance.layers())
            .map(|l| {
                let mut pool: Vec<AnyProperty> = all.iter().map(|t| top_down(c, &t[..l])).collect();
                for _ in 0..20 {
                    let mut merged = pool[rng.below(pool.len())].clone();
                    merged.merge(c, &pool[rng.below(pool.len())]);
                    pool.push(merged);
                }
                pool
            })
            .collect()
    }

    /// For each layer `l`, the bottom-up properties of every suffix starting at `l`, plus merges.
    fn bottom_up_pool(instance: &Instance, rng: &mut Lcg) -> Vec<Vec<AnyProperty>> {
        let c = instance.constraint.as_ref();
        let all = assignments(instance);
        (0..=instance.layers())
            .map(|l| {
                let mut pool: Vec<AnyProperty> = all.iter().map(|t| bottom_up(c, l, t)).collect();
                for _ in 0..20 {
                    let mut merged = pool[rng.below(pool.len())].clone();
                    merged.merge(c, &pool[rng.below(pool.len())]);
                    pool.push(merged);
                }
                pool
            })
            .collect()
    }

    /// The merge of two properties, starting from a copy of `a`.
    fn merged(c: &dyn Constraint, a: &AnyProperty, b: &AnyProperty) -> AnyProperty {
        let mut m = a.clone();
        m.merge(c, b);
        m
    }

    // ----------------------------------------------------------------------------------------
    // Filtering is sound, and complete on exact properties
    // ----------------------------------------------------------------------------------------

    #[test]
    fn an_assignment_that_satisfies_the_constraint_is_never_removed() {
        for instance in instances() {
            let c = instance.constraint.as_ref();
            for t in assignments(&instance) {
                if !c.is_satisfied(&t) {
                    continue;
                }
                for layer in (0..instance.layers()).filter(|&l| c.is_layer_in_scope(l)) {
                    assert!(
                        !removed_at(c, &t, layer),
                        "{}: {t:?} satisfies the constraint but its edge at layer {layer} is removed",
                        instance.name
                    );
                }
            }
        }
    }

    #[test]
    fn an_assignment_that_violates_the_constraint_is_removed_somewhere() {
        for instance in instances().into_iter().filter(|i| i.complete) {
            let c = instance.constraint.as_ref();
            let mut violating = 0;
            for t in assignments(&instance) {
                if c.is_satisfied(&t) {
                    continue;
                }
                violating += 1;
                let removed = (0..instance.layers())
                    .filter(|&l| c.is_layer_in_scope(l))
                    .any(|l| removed_at(c, &t, l));
                assert!(
                    removed,
                    "{}: {t:?} violates the constraint and no edge of its path is removed",
                    instance.name
                );
            }
            assert!(violating > 0, "{}: nothing is violated", instance.name);
        }
    }

    #[test]
    fn the_instances_have_both_solutions_and_violations() {
        for instance in instances() {
            let c = instance.constraint.as_ref();
            let all = assignments(&instance);
            let sat = all.iter().filter(|t| c.is_satisfied(t)).count();
            assert!(
                sat > 0 && sat < all.len(),
                "{}: {sat}/{}",
                instance.name,
                all.len()
            );
        }
    }

    // ----------------------------------------------------------------------------------------
    // Merging
    // ----------------------------------------------------------------------------------------

    #[test]
    fn merge_is_a_join() {
        let mut rng = Lcg(1);
        for instance in instances() {
            let c = instance.constraint.as_ref();
            let identity = new_property!(c, identity_property());
            for pool in top_down_pool(&instance, &mut rng)
                .into_iter()
                .chain(bottom_up_pool(&instance, &mut rng))
            {
                for _ in 0..200 {
                    let a = &pool[rng.below(pool.len())];
                    let b = &pool[rng.below(pool.len())];
                    let d = &pool[rng.below(pool.len())];
                    let name = instance.name;
                    assert_eq!(merged(c, a, a), *a, "{name}: not idempotent");
                    assert_eq!(merged(c, a, b), merged(c, b, a), "{name}: not commutative");
                    assert_eq!(
                        merged(c, &merged(c, a, b), d),
                        merged(c, a, &merged(c, b, d)),
                        "{name}: not associative"
                    );
                    assert_eq!(
                        merged(c, a, &identity),
                        *a,
                        "{name}: the identity is not neutral on the right"
                    );
                    assert_eq!(
                        merged(c, &identity, a),
                        *a,
                        "{name}: the identity is not neutral on the left"
                    );
                }
            }
        }
    }

    #[test]
    fn absorbing_is_a_join() {
        let mut rng = Lcg(7);
        for instance in instances() {
            let c = instance.constraint.as_ref();
            let name = instance.name;
            for (pools, backward) in [
                (top_down_pool(&instance, &mut rng), false),
                (bottom_up_pool(&instance, &mut rng), true),
            ] {
                for pool in pools {
                    for _ in 0..200 {
                        let a = &pool[rng.below(pool.len())];
                        let b = &pool[rng.below(pool.len())];
                        let d = &pool[rng.below(pool.len())];
                        // Absorbing is the fold of an edge out of the scope: the value is unused.
                        let absorb = |x: &AnyProperty, y: &AnyProperty| {
                            let mut x = x.clone();
                            if backward {
                                x.update_backward(c, y, 0, false);
                            } else {
                                x.update(c, y, 0, false);
                            }
                            x
                        };
                        assert_eq!(
                            absorb(&absorb(a, b), b),
                            absorb(a, b),
                            "{name}: not idempotent"
                        );
                        assert_eq!(
                            absorb(&absorb(a, b), d),
                            absorb(&absorb(a, d), b),
                            "{name}: not commutative"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn folding_two_parents_is_merging_the_two_folds() {
        let mut rng = Lcg(2);
        for instance in instances() {
            let c = instance.constraint.as_ref();
            let td = top_down_pool(&instance, &mut rng);
            let bu = bottom_up_pool(&instance, &mut rng);
            for layer in 0..instance.layers() {
                for &value in &instance.domains[layer] {
                    for in_scope in [true, false] {
                        for (pool, backward) in [(&td[layer], false), (&bu[layer + 1], true)] {
                            for _ in 0..100 {
                                let a = &pool[rng.below(pool.len())];
                                let b = &pool[rng.below(pool.len())];
                                let fold = |others: &[&AnyProperty]| {
                                    let mut p = new_property!(c, identity_property());
                                    for other in others {
                                        if backward {
                                            p.update_backward(c, other, value, in_scope);
                                        } else {
                                            p.update(c, other, value, in_scope);
                                        }
                                    }
                                    p
                                };
                                let both = fold(&[a, b]);
                                let reversed = fold(&[b, a]);
                                let apart = merged(c, &fold(&[a]), &fold(&[b]));
                                let name = instance.name;
                                assert_eq!(
                                    both, apart,
                                    "{name}: folding two parents differs from merging the folds (layer {layer}, value {value}, in scope {in_scope}, backward {backward})"
                                );
                                assert_eq!(
                                    both, reversed,
                                    "{name}: the fold depends on the order of the parents"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_merged_node_never_removes_an_edge_of_a_satisfying_assignment() {
        // A merged node stands for several prefixes (top-down) and several suffixes (bottom-up).
        // Every satisfying assignment made of one of the prefixes, an edge and one of the
        // suffixes must keep that edge, whatever the number of nodes merged.
        let mut rng = Lcg(3);
        let mut checked = 0;
        let mut removed = 0;
        for instance in instances() {
            let c = instance.constraint.as_ref();
            let all = assignments(&instance);
            for layer in (0..instance.layers()).filter(|&l| c.is_layer_in_scope(l)) {
                for _ in 0..400 {
                    let prefixes: Vec<&Vec<isize>> = (0..1 + rng.below(4))
                        .map(|_| &all[rng.below(all.len())])
                        .collect();
                    let suffixes: Vec<&Vec<isize>> = (0..1 + rng.below(4))
                        .map(|_| &all[rng.below(all.len())])
                        .collect();
                    let mut parent = top_down(c, &prefixes[0][..layer]);
                    for p in &prefixes[1..] {
                        parent.merge(c, &top_down(c, &p[..layer]));
                    }
                    let mut child = bottom_up(c, layer + 1, suffixes[0]);
                    for s in &suffixes[1..] {
                        child.merge(c, &bottom_up(c, layer + 1, s));
                    }
                    for &value in &instance.domains[layer] {
                        let invalid = invalid!(c, &parent, &child, layer, value);
                        removed += usize::from(invalid);
                        for p in &prefixes {
                            for s in &suffixes {
                                let mut t = p[..layer].to_vec();
                                t.push(value);
                                t.extend_from_slice(&s[layer + 1..]);
                                if c.is_satisfied(&t) {
                                    checked += 1;
                                    assert!(
                                        !invalid,
                                        "{}: merging {} prefixes and {} suffixes removes the edge {value} of {t:?} at layer {layer}",
                                        instance.name,
                                        prefixes.len(),
                                        suffixes.len()
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 0 && removed > 0, "the law was never exercised");
    }

    // ----------------------------------------------------------------------------------------
    // Equality and hashing
    // ----------------------------------------------------------------------------------------

    #[test]
    fn equality_is_an_equivalence_and_agrees_with_the_hash() {
        let mut rng = Lcg(4);
        for instance in instances() {
            let pools = top_down_pool(&instance, &mut rng);
            for pool in pools {
                for a in &pool {
                    assert_eq!(a, a, "{}: eq is not reflexive", instance.name);
                    let copy = a.clone();
                    assert_eq!(copy, *a);
                    assert_eq!(copy.hash_of(), a.hash_of());
                }
                for _ in 0..300 {
                    let a = &pool[rng.below(pool.len())];
                    let b = &pool[rng.below(pool.len())];
                    assert_eq!(a == b, b == a, "{}: eq is not symmetric", instance.name);
                    if a == b {
                        assert_eq!(
                            a.hash_of(),
                            b.hash_of(),
                            "{}: equal properties hash differently",
                            instance.name
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn properties_can_be_deduplicated_in_a_hash_set() {
        let mut rng = Lcg(5);
        for instance in instances() {
            let pool = &top_down_pool(&instance, &mut rng)[instance.layers() - 1];
            let mut classes: Vec<&AnyProperty> = vec![];
            for p in pool {
                if !classes.iter().any(|q| **q == *p) {
                    classes.push(p);
                }
            }
            let hashed: std::collections::HashSet<AnyProperty> = pool.iter().cloned().collect();
            assert_eq!(hashed.len(), classes.len(), "{}", instance.name);
        }
    }

    #[test]
    fn equal_properties_filter_alike() {
        // `collapse` replaces nodes with equal properties by one, which is only sound if the
        // properties tell everything the filtering reads.
        let mut rng = Lcg(6);
        let mut pairs = 0;
        for instance in instances() {
            let c = instance.constraint.as_ref();
            let td = top_down_pool(&instance, &mut rng);
            let bu = bottom_up_pool(&instance, &mut rng);
            for layer in (0..instance.layers()).filter(|&l| c.is_layer_in_scope(l)) {
                for (side, pool, other) in [
                    ("parent", &td[layer], &bu[layer + 1]),
                    ("child", &bu[layer + 1], &td[layer]),
                ] {
                    for (i, a) in pool.iter().enumerate() {
                        let Some(b) = pool[..i].iter().find(|b| **b == *a) else {
                            continue;
                        };
                        pairs += 1;
                        for o in other.iter() {
                            for &value in &instance.domains[layer] {
                                let (ra, rb) = if side == "parent" {
                                    (
                                        invalid!(c, a, o, layer, value),
                                        invalid!(c, b, o, layer, value),
                                    )
                                } else {
                                    (
                                        invalid!(c, o, a, layer, value),
                                        invalid!(c, o, b, layer, value),
                                    )
                                };
                                assert_eq!(
                                    ra, rb,
                                    "{}: equal {side} properties filter differently (layer {layer}, value {value})",
                                    instance.name
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(pairs > 0);
    }

    #[test]
    fn a_clone_is_independent_of_the_original() {
        let mut rng = Lcg(7);
        for instance in instances() {
            let c = instance.constraint.as_ref();
            let pool = &top_down_pool(&instance, &mut rng)[instance.layers() / 2];
            for _ in 0..100 {
                let a = &pool[rng.below(pool.len())];
                let b = &pool[rng.below(pool.len())];
                let snapshot = a.clone();
                let mut copy = a.clone();
                copy.merge(c, b);
                copy.update(c, b, instance.domains[0][0], true);
                assert_eq!(
                    *a, snapshot,
                    "{}: changing a clone changed the original",
                    instance.name
                );
            }
        }
    }

    #[test]
    fn order_keys_are_finite_and_have_a_fixed_length() {
        let mut rng = Lcg(8);
        for instance in instances() {
            let c = instance.constraint.as_ref();
            let length = new_property!(c, empty_property()).order_key(c).len();
            for pool in top_down_pool(&instance, &mut rng)
                .into_iter()
                .chain(bottom_up_pool(&instance, &mut rng))
            {
                for p in pool {
                    let key = p.order_key(c);
                    assert_eq!(key.len(), length, "{}", instance.name);
                    assert!(
                        key.iter().all(|x| x.is_finite()),
                        "{}: {key:?}",
                        instance.name
                    );
                }
            }
            assert_eq!(
                new_property!(c, identity_property()).order_key(c).len(),
                length,
                "{}",
                instance.name
            );
        }
    }

    // ----------------------------------------------------------------------------------------
    // The constraint itself
    // ----------------------------------------------------------------------------------------

    #[test]
    fn the_key_has_the_arity_of_the_scope() {
        let mut problem = Problem::default();
        for instance in instances() {
            let c = instance.constraint.as_ref();
            let key = c.structural_key(&problem);
            assert_eq!(key.arity(), instance.scope_len, "{}", instance.name);
            assert_eq!(key.arity(), c.iter_scope().count(), "{}", instance.name);
            // The key of a clone is the same key.
            assert_eq!(dyn_clone::clone_box(c).structural_key(&problem), key);
        }
        // `structural_key` receives a problem but these constraints do not need it to be filled.
        problem.add_variable(vec![0]);
    }

    #[test]
    fn as_any_gives_back_the_concrete_constraint() {
        for instance in instances() {
            assert_eq!(
                instance.constraint.as_any().type_id(),
                instance.type_id,
                "{}",
                instance.name
            );
        }
    }

    #[test]
    fn every_kind_of_constraint_has_its_own_name() {
        let mut names: Vec<&'static str> =
            instances().iter().map(|i| i.constraint.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(
            names,
            vec![
                "AllDifferent",
                "Among",
                "AtLeast",
                "Disjunctive",
                "GCC",
                "Not Equals",
                "Regular",
                "Sum",
                "Table"
            ]
        );
    }

    #[test]
    fn the_scope_is_what_is_satisfied_reads() {
        // Changing a variable outside the scope never changes the answer.
        for instance in instances() {
            let c = instance.constraint.as_ref();
            let scope: Vec<usize> = c.iter_scope().map(|v| v.0).collect();
            for t in assignments(&instance) {
                for outside in (0..instance.layers()).filter(|i| !scope.contains(i)) {
                    for &other in &instance.domains[outside] {
                        let mut u = t.clone();
                        u[outside] = other;
                        assert_eq!(c.is_satisfied(&t), c.is_satisfied(&u), "{}", instance.name);
                    }
                }
            }
        }
    }

    #[test]
    fn layers_in_scope_are_the_layers_of_the_scope_variables() {
        for instance in instances() {
            let c = instance.constraint.as_ref();
            let scope: Vec<usize> = c.iter_scope().map(|v| v.0).collect();
            for layer in 0..instance.layers() {
                assert_eq!(
                    c.is_layer_in_scope(layer),
                    scope.contains(&layer),
                    "{}",
                    instance.name
                );
            }
        }
    }

    #[test]
    fn the_size_of_a_property_is_reported() {
        for instance in instances() {
            assert!(
                new_property!(instance.constraint.as_ref(), identity_property()).deep_size() > 0,
                "{}",
                instance.name
            );
        }
    }

    // ----------------------------------------------------------------------------------------
    // Defaults of the traits
    // ----------------------------------------------------------------------------------------

    /// A property that counts the calls to `update`, to see which method a default calls.
    #[derive(Clone, Debug, deepsize::DeepSizeOf)]
    struct Counter(usize);

    impl super::sealed::Sealed for Counter {}

    impl Property for Counter {}

    impl PartialEq for Counter {
        fn eq(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    impl Eq for Counter {}

    impl std::hash::Hash for Counter {
        fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
            state.write_usize(self.0);
        }
    }

    macro_rules! constraint_with_defaults {
        ($name:ident, { $($extra:item)* }) => {
            #[derive(Clone, deepsize::DeepSizeOf)]
            struct $name;

            impl Constraint for $name {
                fn update_variable_ordering(&mut self, _: &[VariableIndex]) {}
                fn structural_key(&self, _: &Problem) -> ConstraintShapeKey {
                    ConstraintShapeKey::NotEquals
                }
                fn is_layer_in_scope(&self, _: usize) -> bool {
                    true
                }
                fn iter_scope(&self) -> Box<dyn Iterator<Item = VariableIndex> + '_> {
                    Box::new(std::iter::empty())
                }
                fn is_satisfied(&self, _: &[isize]) -> bool {
                    true
                }
                fn name(&self) -> &'static str {
                    stringify!($name)
                }
                fn as_any(&self) -> &dyn Any {
                    self
                }
            }

            impl super::sealed::Sealed for $name {}

            impl Propagator for $name {
                type Property = Counter;
                type Symbol = isize;

                fn symbol(&self, value: isize) -> isize {
                    value
                }
                fn update(&self, property: &mut Counter, _: &Counter, _: isize) {
                    property.0 += 1;
                }
                fn merge(&self, _: &mut Counter, _: &Counter) {}
                fn push_order_key(&self, property: &Counter, out: &mut Vec<f64>) {
                    out.push(property.0 as f64);
                }
                fn is_single_state(&self, _: &Counter, _: usize) -> bool {
                    true
                }

                fn identity_property(&self) -> Counter {
                    Counter(7)
                }
                fn set_identity(&self, property: &mut Counter) {
                    property.0 = 7;
                }
                $($extra)*
                fn is_assignment_invalid(
                    &self,
                    _: &Counter,
                    _: &Counter,
                    _: usize,
                    _: isize,
                ) -> bool {
                    false
                }
            }
        };
    }

    constraint_with_defaults!(OnlyRequired, {});
    constraint_with_defaults!(WithEmpty, {
        fn empty_property(&self) -> Counter {
            Counter(9)
        }
    });

    #[test]
    fn by_default_there_is_no_precedence_requirement() {
        assert!(OnlyRequired.precedence_edges().is_empty());
    }

    #[test]
    fn by_default_the_root_and_the_sink_hold_the_identity() {
        assert_eq!(OnlyRequired.empty_property().0, 7);
        assert_eq!(OnlyRequired.empty_property_backward().0, 7);
    }

    #[test]
    fn by_default_the_sink_holds_the_property_of_the_root() {
        assert_eq!(WithEmpty.empty_property().0, 9);
        assert_eq!(WithEmpty.empty_property_backward().0, 9);
    }

    #[test]
    fn by_default_the_backward_update_is_the_update() {
        let mut property = Counter(0);
        OnlyRequired.update_backward(&mut property, &Counter(0), 3);
        assert_eq!(property.0, 1);
    }

    // ----------------------------------------------------------------------------------------
    // The shape keys
    // ----------------------------------------------------------------------------------------

    #[test]
    fn the_arity_of_every_kind_of_key() {
        let keys = [
            (ConstraintShapeKey::AllDifferent { arity: 5 }, 5),
            (ConstraintShapeKey::NotEquals, 2),
            (
                ConstraintShapeKey::Among {
                    arity: 4,
                    values: vec![1],
                    lb: 0,
                    ub: 2,
                },
                4,
            ),
            (
                ConstraintShapeKey::AtLeast {
                    arity: 3,
                    values: vec![1],
                    lb: 1,
                },
                3,
            ),
            (
                ConstraintShapeKey::Gcc {
                    arity: 6,
                    bounds: vec![(1, 0, 2)],
                },
                6,
            ),
            (
                ConstraintShapeKey::Regular {
                    arity: 7,
                    transitions: vec![vec![Some(0)]],
                    initial_state: 0,
                    accepting_states: vec![0],
                },
                7,
            ),
            (
                ConstraintShapeKey::Sum {
                    arity: 8,
                    target: 3,
                },
                8,
            ),
            (
                ConstraintShapeKey::Disjunctive {
                    arity: 3,
                    release: vec![0, 0, 0],
                    deadline: vec![5, 5, 5],
                    duration: vec![1, 1, 1],
                    precedences: vec![(0, 2)],
                    setup_times: None,
                    setup_relaxation: SetupRelaxation::LastJob,
                    padding: false,
                },
                3,
            ),
            (
                ConstraintShapeKey::Table {
                    arity: 2,
                    tuples: std::sync::Arc::new(vec![vec![0, 1].into_boxed_slice()]),
                },
                2,
            ),
        ];
        for (key, arity) in keys {
            assert_eq!(key.arity(), arity, "{key:?}");
        }
    }

    #[test]
    fn keys_of_different_kinds_are_never_equal() {
        let a = ConstraintShapeKey::AllDifferent { arity: 2 };
        let b = ConstraintShapeKey::Sum {
            arity: 2,
            target: 0,
        };
        assert_ne!(a, b);
        assert_ne!(a, ConstraintShapeKey::NotEquals);
    }

    #[test]
    fn the_property_of_a_single_path_is_a_single_state() {
        for instance in instances() {
            let c = instance.constraint.as_ref();
            assert!(
                new_property!(c, empty_property()).is_single_state(c, 0),
                "{}",
                instance.name
            );
            for tuple in assignments(&instance) {
                for layer in 0..=instance.layers() {
                    assert!(
                        top_down(c, &tuple[..layer]).is_single_state(c, layer),
                        "{}: prefix {:?}",
                        instance.name,
                        &tuple[..layer]
                    );
                }
            }
        }
    }
}
