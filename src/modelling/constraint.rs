//! The traits that a constraint implements, and the key that identifies the structure it compiles to.
//!
//! They live in `modelling` because a [`Problem`] stores constraints as `dyn Constraint`; the
//! concrete constraints and the contract that they obey are documented in
//! [`constraints`](crate::constraints), which re-exports everything here.

use super::{Problem, VariableIndex};
use deepsize::DeepSizeOf;
use dyn_clone::DynClone;
use std::any::Any;

/// A constraint on the variables of its scope, and the filtering it does on an MDD.
///
/// See the [module documentation](crate::constraints) for the protocol that the compiler follows and the laws
/// that an implementation must obey.
pub trait Constraint: DeepSizeOf + DynClone + Send + Sync {
    /// Tells the constraint the order of the layers: `order[layer]` is the variable branched at
    /// that layer. Every variable of the scope appears in `order`. Called once, by `Mdd::new`,
    /// before any other method that depends on layers, and before any property is created.
    fn update_variable_ordering(&mut self, order: &[VariableIndex]);
    /// Exact, hashable description of the structure that this constraint compiles to, used as
    /// the key of the arena that shares compiled structures.
    ///
    /// Two constraints with equal keys must compile to the same structure, so the key holds
    /// everything the structure depends on, in a canonical form (sorted sets, for instance), and
    /// nothing that is specific to the variables of the scope. Domains are not part of it: the
    /// arena supplies a nominal domain shared by all the variables.
    fn structural_key(&self, problem: &Problem) -> ConstraintShapeKey;
    /// Pairs `(before, after)` that the variable order must respect.
    ///
    /// Most constraints do not care about the relative order of their scope, and keep the default
    /// empty list. A constraint that reads its scope as a sequence (e.g., `Regular`) needs its variables
    /// to be branched in that sequence. `Mdd::new` collects the pairs of every constraint and
    /// repairs the order of the heuristic to satisfy them, before any
    /// [`update_variable_ordering`](Constraint::update_variable_ordering).
    fn precedence_edges(&self) -> Vec<(VariableIndex, VariableIndex)> {
        vec![]
    }
    /// True if the variable branched at `layer` is in the scope of the constraint.
    fn is_layer_in_scope(&self, layer: usize) -> bool;
    /// The variables of the scope, in the order in which the constraint reads them.
    fn iter_scope(&self) -> Box<dyn Iterator<Item = VariableIndex> + '_>;
    /// True if the constraint holds on `assignment`, which gives a value for every variable of
    /// the problem, indexed by variable. This is the specification of the constraint.
    fn is_satisfied(&self, assignment: &[isize]) -> bool;
    /// Name of the kind of constraint, used as a label in logs and metrics.
    fn name(&self) -> &'static str;
    /// The constraint as [`Any`], to downcast to its concrete type. The compiler uses this, once
    /// per compilation, to store the constraint with the typed property it computes: see
    /// [`Propagator`](crate::constraints::Propagator).
    fn as_any(&self) -> &dyn Any;
}

// Needed so that a `Box<dyn Constraint>` can be cloned.
dyn_clone::clone_trait_object!(Constraint);

/// Exact, hashable description of a constraint's compiled structure: the key of the arena that
/// shares structures between constraints of the same shape.
///
/// What the state of [`Disjunctive`](crate::constraints::Disjunctive) remembers about the job at the
/// open end of the paths of a node, to know the setup time that comes next. It only matters when
/// the constraint has setup times, and it trades the cost of a state against the strength of the
/// relaxed diagrams, which an exact diagram does not need. See the
/// [module of the constraint](mod@crate::constraints::disjunctive) for the details of each one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, deepsize::DeepSizeOf)]
pub enum SetupRelaxation {
    /// One job number per state, or a marker when the paths disagree, in which case the smallest
    /// setup over all the jobs is assumed. The cheapest one, and the default.
    #[default]
    LastJob,
    /// The set of the jobs at the open end, one bit each. When the paths disagree, the smallest
    /// setup over the jobs of the set is assumed.
    LastSet,
    /// One time bound per job at the open end (the arc states of Cire and van Hoeve). The
    /// strongest one, with $O(n)$ numbers per state and $O(n)$ per edge.
    ArcTimes,
}

impl SetupRelaxation {
    /// All the variants.
    pub const ALL: [SetupRelaxation; 3] = [Self::LastJob, Self::LastSet, Self::ArcTimes];

    /// The name that the Python layer uses: `"last_job"`, `"last_set"` or `"arc_times"`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::LastJob => "last_job",
            Self::LastSet => "last_set",
            Self::ArcTimes => "arc_times",
        }
    }

    /// The variant of a name given by [`name`](Self::name), if there is one.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|variant| variant.name() == name)
    }
}

/// A key holds what the structure depends on, apart from the domain (the arena supplies one
/// nominal domain) and the width limit (the arena adds it). Sets are sorted so that constraints
/// declared in a different order share a key. Every variant is rebuilt into a constraint by the
/// arena, which is why the set of constraints is closed; see *Adding a constraint* in the
/// [module documentation](crate::constraints).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConstraintShapeKey {
    /// [`AllDifferent`](crate::constraints::AllDifferent) is defined by the size of its scope.
    AllDifferent {
        /// Number of variables in the scope.
        arity: usize,
    },
    /// [`NotEquals`](crate::constraints::NotEquals) always has two variables.
    NotEquals,
    /// [`Among`](crate::constraints::Among).
    Among {
        /// Number of variables in the scope.
        arity: usize,
        /// The counted values, sorted.
        values: Vec<isize>,
        /// Lower bound of the count.
        lb: usize,
        /// Upper bound of the count.
        ub: usize,
    },
    /// [`AtLeast`](crate::constraints::AtLeast).
    AtLeast {
        /// Number of variables in the scope.
        arity: usize,
        /// The counted values, sorted.
        values: Vec<isize>,
        /// Lower bound of the count.
        lb: usize,
    },
    /// [`Gcc`](crate::constraints::Gcc).
    Gcc {
        /// Number of variables in the scope.
        arity: usize,
        /// The `(value, lower bound, upper bound)` of every bounded value, sorted by value. The
        /// compiled structure does not depend on the order in which the bounds were declared
        /// (it only permutes the slots of the property), so sorting lets two declarations in a
        /// different order share a structure.
        bounds: Vec<(isize, usize, usize)>,
    },
    /// [`Regular`](crate::constraints::Regular).
    Regular {
        /// Number of variables in the scope.
        arity: usize,
        /// The transition table of the automaton, `[state][symbol]`.
        transitions: Vec<Vec<Option<usize>>>,
        /// The initial state.
        initial_state: usize,
        /// The accepting states, sorted.
        accepting_states: Vec<usize>,
    },
    /// [`Table`](crate::constraints::Table).
    Table {
        /// Number of variables in the scope.
        arity: usize,
        /// The tuples, sorted and without duplicates, in the order of the scope. Shared with the
        /// constraint, so that building a key does not copy the table.
        tuples: std::sync::Arc<Vec<Box<[isize]>>>,
    },
    /// [`Disjunctive`](crate::constraints::Disjunctive).
    Disjunctive {
        /// Number of variables in the scope, which is the number of jobs unless there is padding.
        arity: usize,
        /// Release date of each job.
        release: Vec<isize>,
        /// Deadline of each job.
        deadline: Vec<isize>,
        /// Duration of each job.
        duration: Vec<isize>,
        /// The pairs `(i, j)` of jobs, `i` before `j`, sorted and without duplicates.
        precedences: Vec<(usize, usize)>,
        /// The setup times, `n` rows of `n` entries flattened row by row with a zero diagonal,
        /// or `None` if there is none (a matrix with no positive entry is none).
        setup_times: Option<Vec<isize>>,
        /// How the setup times are relaxed; the default when there are no setup times, which
        /// makes it irrelevant.
        setup_relaxation: SetupRelaxation,
        /// Whether the value `n` is a dummy job that pads the end of the sequence. Then the
        /// scope (`arity`) may be shorter or longer than the lists.
        padding: bool,
    },
    /// [`Sum`](crate::constraints::Sum).
    Sum {
        /// Number of variables in the scope.
        arity: usize,
        /// The value of the sum.
        target: isize,
    },
}

impl ConstraintShapeKey {
    /// Returns the arity of the constraint represented by this shape
    pub fn arity(&self) -> usize {
        match self {
            Self::NotEquals => 2,
            Self::AllDifferent { arity }
            | Self::Among { arity, .. }
            | Self::AtLeast { arity, .. }
            | Self::Gcc { arity, .. }
            | Self::Regular { arity, .. }
            | Self::Table { arity, .. }
            | Self::Disjunctive { arity, .. }
            | Self::Sum { arity, .. } => *arity,
        }
    }
}
