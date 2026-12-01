//! Limits on the work of a refinement ([`CompileLimits`]), and why a refinement stopped before its
//! fix point ([`StopReason`]). The semantics are documented on [`CompileLimits`].

use std::time::{Duration, Instant};

/// The limits of one call of [`Compiler::refine_with`](crate::mdd::Compiler::refine_with)
/// or [`Compiler::refine_until`](crate::mdd::Compiler::refine_until):
///
/// - **time**: the wall-clock time since the call started;
/// - **nodes**: the number of nodes of the whole diagram, the root and the sink included.
///
/// When a limit is reached, the refinement stops and says why with a [`StopReason`]. The diagram it
/// leaves is what the refinement had built so far: a valid relaxation (every solution is still a
/// path), cleaned, and with its relaxed flags up to date, exactly as after a refinement that ran to
/// its end with a smaller width. Refining it again continues from there. A refinement asked for an
/// exact diagram (`max_width = usize::MAX`) that stops early therefore returns a relaxed one:
/// [`Mdd::is_exact`](crate::mdd::Mdd::is_exact) tells.
///
/// Without limits, [`CompileLimits::new`], a refinement runs as [`Compiler::refine`](crate::mdd::Compiler::refine)
/// does.
///
/// # How it works
///
/// The limits are checked between two steps of the refinement: after each layer of a sweep (one
/// split, its propagation and the merges back to the width) and after each propagation pass of the
/// settling. A step is never cut in the middle, since the diagram is only consistent between steps.
/// So the time can go over its limit by the length of one step, and the number of nodes by the
/// nodes that one step adds.
///
/// # Design notes
///
/// - **A number of nodes, not of bytes.** The memory of a node depends on the constraints and on
///   the implementation of their properties, so a byte limit would stop the same script at a
///   different point from one version of the crate to the next. A number of nodes is a property of
///   the diagram alone.
/// - **The limits apply to one call.** Each call measures its own time and the diagram as it is,
///   so a refinement in several calls can be given a limit for each.
/// - **Stopping on demand is not a limit.** A caller that wants to stop for its own reasons (a
///   flag set by another thread, Ctrl-C in Python) gives
///   [`Compiler::refine_until`](crate::mdd::Compiler::refine_until) a function that is asked
///   between the same steps; the refinement then stops with [`StopReason::Interrupted`].
///
/// # Example
///
/// ```
/// use aicad::constraints::all_different;
/// use aicad::mdd::{CompileLimits, Compiler, StopReason};
/// use aicad::mdd::heuristics::CompilationHeuristic;
/// use aicad::modelling::Problem;
/// use std::sync::Arc;
/// use std::time::Duration;
///
/// let mut problem = Problem::default();
/// let vars = problem.add_variables(8, (0..8).collect());
/// let constraint = all_different(&mut problem, vars);
/// let mut compiler = Compiler::new(
///     Arc::new(problem),
///     CompilationHeuristic::default(),
///     &[constraint],
/// );
///
/// // The exact diagram has 2^8 nodes: stop well before.
/// let limits = CompileLimits::new()
///     .with_node_limit(50)
///     .with_time_limit(Duration::from_secs(60));
/// let stopped = compiler.refine_with(usize::MAX, usize::MAX, &limits);
/// assert_eq!(stopped, Some(StopReason::NodeLimit));
/// assert!(!compiler.mdd().is_exact());
///
/// // Without limits, the refinement goes on from there to the exact diagram.
/// compiler.refine(usize::MAX, usize::MAX);
/// assert!(compiler.mdd().is_exact());
/// assert_eq!(compiler.mdd().count_solutions().to_string(), "40320");
/// ```
///
/// # Building
///
/// [`new`](Self::new) sets no limit; [`with_time_limit`](Self::with_time_limit) and
/// [`with_node_limit`](Self::with_node_limit) add one each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompileLimits {
    /// The most wall-clock time of the call.
    time: Option<Duration>,
    /// The most nodes of the diagram.
    nodes: Option<usize>,
}

impl CompileLimits {
    /// No limit: the refinement runs to its fix point, or to its number of passes.
    pub fn new() -> Self {
        Self::default()
    }

    /// The same limits, with at most `time` of wall-clock time for the call.
    pub fn with_time_limit(mut self, time: Duration) -> Self {
        self.time = Some(time);
        self
    }

    /// The same limits, with at most `nodes` nodes in the diagram, the root and the sink included.
    ///
    /// # Panics
    ///
    /// If `nodes` is 0: no diagram has fewer than one node, so the limit would always be reached.
    pub fn with_node_limit(mut self, nodes: usize) -> Self {
        assert!(
            nodes >= 1,
            "the node limit must be at least 1: every diagram has a node"
        );
        self.nodes = Some(nodes);
        self
    }

    /// The time limit, if there is one.
    pub fn time_limit(&self) -> Option<Duration> {
        self.time
    }

    /// The node limit, if there is one.
    pub fn node_limit(&self) -> Option<usize> {
        self.nodes
    }

    /// Whether no limit is set.
    pub fn is_unlimited(&self) -> bool {
        self.time.is_none() && self.nodes.is_none()
    }
}

/// Why a refinement stopped before its fix point. See [`CompileLimits`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StopReason {
    /// The time limit was reached.
    TimeLimit,
    /// The diagram had more nodes than the node limit.
    NodeLimit,
    /// The function given to [`Compiler::refine_until`](crate::mdd::Compiler::refine_until) asked
    /// to stop.
    Interrupted,
}

impl std::fmt::Display for StopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            StopReason::TimeLimit => "time limit",
            StopReason::NodeLimit => "node limit",
            StopReason::Interrupted => "interrupted",
        })
    }
}

/// The limits of one call, with what checking them needs: the deadline, computed once, and the
/// function asked whether to stop.
pub(crate) struct Budget<'a, F> {
    /// The node limit.
    nodes: Option<usize>,
    /// When the time is up; `None` without a time limit, or if it is too far to be represented.
    deadline: Option<Instant>,
    /// Asked at each check whether to stop.
    interrupt: &'a mut F,
}

impl<'a, F: FnMut() -> bool> Budget<'a, F> {
    /// The budget of a call that starts now.
    pub(crate) fn start(limits: &CompileLimits, interrupt: &'a mut F) -> Self {
        Self {
            nodes: limits.nodes,
            deadline: limits
                .time
                .and_then(|time| Instant::now().checked_add(time)),
            interrupt,
        }
    }

    /// Why the refinement must stop, for a diagram of `nodes` nodes, or `None` to go on. The
    /// limits are checked first, then the function.
    pub(crate) fn exceeded(&mut self, nodes: usize) -> Option<StopReason> {
        if self.nodes.is_some_and(|limit| nodes > limit) {
            return Some(StopReason::NodeLimit);
        }
        if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return Some(StopReason::TimeLimit);
        }
        if (self.interrupt)() {
            return Some(StopReason::Interrupted);
        }
        None
    }
}
