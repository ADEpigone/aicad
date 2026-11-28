//! The typed contract between a constraint and the compiler: how the compiler stores and folds
//! the properties of a constraint without dynamic dispatch.
//!
//! [`Constraint`] is the public, object-safe face of a constraint:
//! a [`Problem`](crate::modelling::Problem) stores constraints as `Box<dyn Constraint>`, so its methods take and return
//! trait objects. The compiler, which folds and merges a property for every node and every edge,
//! cannot afford that: a boxed property is one heap allocation per fold, and every `update`,
//! `merge` or comparison pays a vtable call and a downcast. This module is the second half of the
//! contract, used only by the compiler: a constraint that implements [`Propagator`] names its own
//! [`Property`] type, and every operation on it is a direct call on the concrete type.
//!
//! # The contract
//!
//! - [`Propagator`] is implemented by a constraint and names `type Property`. It holds what needs
//!   the constraint itself: the constructors of the summary (identity and empty) and the edge
//!   test [`is_assignment_invalid`](Propagator::is_assignment_invalid).
//! - [`Property`] is implemented by the property type. Its methods take and return `&Self`, so
//!   the compiler can fold into a scratch property and swap it into place without allocating, and
//!   equality and hashing are the standard [`PartialEq`] and [`Hash`], which also let properties
//!   be deduplicated in hash-based collections.
//!
//! The laws both must obey (merge is a join, folds are merges, equality is faithful, filtering is
//! sound, ...) are the same as before, and are checked by the tests of
//! [`constraints`](crate::constraints): they are stated there, and everything below refers to
//! them. The traits are sealed: the set of constraints is closed (see
//! [`ConstraintShapeKey`](crate::modelling::ConstraintShapeKey)), so no one outside the crate
//! implements them.
//!
//! # Example
//!
//! The property of [`Sum`](crate::constraints::Sum) is an interval `[min, max]`:
//!
//! ```
//! use aicad::constraints::{Propagator, Property, Sum};
//! use aicad::modelling::*;
//!
//! let mut problem = Problem::default();
//! let vars = problem.add_variables(2, vec![0, 1, 2]);
//! let mut sum = Sum::new(vars.clone(), 2, &problem);
//! sum.update_variable_ordering(&vars);
//!
//! // The property of the path x = 1, folded from the empty property of the root.
//! let root = sum.empty_property();
//! let mut node = sum.identity_property();
//! node.update(&root, 1, true);
//! // Merging a property with itself changes nothing: merge is idempotent.
//! let mut merged = node.clone();
//! merged.merge(&node);
//! assert_eq!(merged, node);
//! ```
use std::hash::Hash;

use crate::modelling::Constraint;

use super::sealed;

/// The state the compiler keeps on a node of the MDD for one constraint, without dynamic
/// dispatch: a summary of the partial assignments of the paths that reach the node (top-down) or
/// leave it (bottom-up), restricted to the scope of the constraint.
///
/// The type is named by its constraint, [`Propagator::Property`], which is why every method takes
/// `&Self`: the compiler folds into one scratch property per constraint and never allocates
/// during a fold. Equality and hashing are the standard [`PartialEq`] and [`Hash`]; equal
/// properties must hash equally, and nodes that hold equal properties for every constraint are
/// collapsed into one (this loses nothing only if equality is faithful, see the laws in the
/// [module documentation](crate::constraints)).
///
/// Implementors must obey the laws of the contract, stated in the
/// [module documentation](crate::constraints) and checked by its tests.
pub trait Property:
    Clone + Eq + Hash + deepsize::DeepSizeOf + Send + Sync + sealed::Sealed
{
    /// Absorbs into `self` one edge above the node: `other` is the top-down property of the
    /// parent and `assignment` the value of the edge. The value is part of the summary only if
    /// `in_scope`, which tells whether the layer of the parent is in the scope; otherwise the
    /// edge adds nothing and `other` is absorbed as it is. Accumulates, never overwrites.
    fn update(&mut self, other: &Self, assignment: isize, in_scope: bool);

    /// Absorbs into `self` one edge below the node: `other` is the bottom-up property of the
    /// child. Defaults to [`update`](Property::update), which is right when the summary does not
    /// depend on the direction.
    fn update_backward(&mut self, other: &Self, assignment: isize, in_scope: bool) {
        self.update(other, assignment, in_scope);
    }

    /// Replaces `self` by a property that describes at least the paths of both. A join:
    /// idempotent, commutative, associative, and neutral on the identity.
    fn merge(&mut self, other: &Self);

    /// Appends to `out` the coordinates that place this property in the state space of its
    /// constraint, used by `MergeHeuristic::StateSimilarity` to merge the nodes that are closest.
    /// Finite numbers, and always the same count for a given constraint. Properties that are
    /// close must be similar; equal ones do not reach the heuristic, since `collapse` merges them
    /// first.
    fn push_order_key(&self, out: &mut Vec<f64>);

    /// True if the property describes a single state of the constraint: all the paths it
    /// summarises lead to the same state. A property in a node resulting from non-interchangeable
    /// paths must return false.
    fn is_single_state(&self) -> bool;
}

/// A constraint seen by the compiler: the typed half of [`Constraint`], which names the property it computes and the
/// operations that need the constraint itself.
///
/// The compiler downcasts each constraint once, when the compilation starts, and from then on
/// calls the concrete methods: no trait object is involved in the folds, merges and comparisons
/// of the properties. See the [module documentation](self) for the division of work between this
/// trait and [`Property`].
pub trait Propagator: Constraint + sealed::Sealed {
    /// The property type this constraint folds on its nodes.
    type Property: Property;

    /// The summary of no path at all: the start of a fold, and the neutral element of
    /// [`merge`](Property::merge).
    fn identity_property(&self) -> Self::Property;

    /// Resets `property` to [`identity_property`](Propagator::identity_property) in place,
    /// keeping any allocated buffer it holds. Called before every fold, on the scratch property
    /// of the constraint.
    fn set_identity(&self, property: &mut Self::Property);

    /// The summary of the empty path, which is the top-down property of the root. Defaults to the
    /// identity, which is right when the empty path summarises to nothing.
    fn empty_property(&self) -> Self::Property {
        self.identity_property()
    }

    /// The summary of the empty path read from the sink, which is the bottom-up property of the
    /// sink. Defaults to [`empty_property`](Propagator::empty_property), which is right when the
    /// two directions are symmetric.
    fn empty_property_backward(&self) -> Self::Property {
        self.empty_property()
    }

    /// True if the edge of value `assignment` at `layer` can be removed, given the top-down
    /// property of its `parent` and the bottom-up property of its `child`. Only called for the
    /// layers in the scope. Must be sound; see the laws in the
    /// [module documentation](crate::constraints).
    fn is_assignment_invalid(
        &self,
        parent: &Self::Property,
        child: &Self::Property,
        layer: usize,
        assignment: isize,
    ) -> bool;
}
