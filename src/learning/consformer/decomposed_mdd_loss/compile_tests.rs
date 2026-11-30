use super::*;
use crate::constraints::{all_different, among, not_equals, sum};

/// `real_domain_size` is what `problem[variable].domain_size()` used to be before the arena
/// split -- since the group's structure is now compiled against the full nominal
/// `domain_size` regardless of any real narrowing, this builds the same masked weights
/// `crate::learning::consformer::loss::layer_weights_from_probs` does (every real variable
/// here has an unnarrowed `0..domain_size` domain, so the mask is a no-op, but this keeps the
/// test helper honest about what production code actually builds).
fn brute_force_wmc(
    constraint: &CompiledConstraint,
    real_problem: &Problem,
    probs: &[f64],
    domain_size: usize,
) -> f64 {
    let num_layers = constraint.order.len();
    let mut weights = Vec::with_capacity(num_layers);
    for layer in 0..num_layers {
        let variable = constraint.decision_at_layer(layer);
        let mut layer_weights = vec![0.0; domain_size];
        for (raw_value, w) in layer_weights.iter_mut().enumerate() {
            if real_problem[variable].in_domain(raw_value as isize) {
                *w = probs[variable.0 * domain_size + raw_value];
            }
        }
        weights.push(layer_weights);
    }
    crate::mdd::wmc::wmc(constraint, &weights)
}

#[test]
fn compile_constraints_matches_brute_force_for_not_equals() {
    let mut problem = Problem::default();
    let x = problem.add_variable(vec![0, 1, 2]);
    let y = problem.add_variable(vec![0, 1, 2]);
    not_equals(&mut problem, x, y);
    let problem = Arc::new(problem);

    let domain_size = 3;
    let arena = MddArena::new();
    let mdds = compile_constraints(
        &problem,
        &arena,
        &MddCompilationConfig::default(),
        domain_size,
    );
    assert_eq!(mdds.len(), 1);
    assert_eq!(mdds[0].number_layers() - 1, 2);

    let probs: Vec<f64> = vec![
        0.2, 0.5, 0.3, // x
        0.1, 0.3, 0.6, // y
    ];
    let wmc = brute_force_wmc(&mdds[0], &problem, &probs, domain_size);

    let mut brute = 0.0;
    for xv in 0..domain_size {
        for yv in 0..domain_size {
            if xv != yv {
                brute += probs[xv] * probs[domain_size + yv];
            }
        }
    }
    assert!((wmc - brute).abs() < 1e-9, "wmc={wmc} brute={brute}");
}

#[test]
fn compile_constraints_matches_brute_force_for_all_different_permutation() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    all_different(&mut problem, vars.clone());
    let problem = Arc::new(problem);

    let domain_size = 3;
    let arena = MddArena::new();
    let mdds = compile_constraints(
        &problem,
        &arena,
        &MddCompilationConfig::default(),
        domain_size,
    );
    assert_eq!(mdds.len(), 1);
    assert_eq!(mdds[0].number_layers() - 1, 3);

    let probs: Vec<f64> = vec![
        0.5, 0.3, 0.2, // var 0
        0.2, 0.2, 0.6, // var 1
        0.1, 0.4, 0.5, // var 2
    ];
    let wmc = brute_force_wmc(&mdds[0], &problem, &probs, domain_size);

    let mut brute = 0.0;
    for a in 0..domain_size {
        for b in 0..domain_size {
            for c in 0..domain_size {
                if a != b && b != c && a != c {
                    brute += probs[a] * probs[domain_size + b] * probs[2 * domain_size + c];
                }
            }
        }
    }
    assert!((wmc - brute).abs() < 1e-9, "wmc={wmc} brute={brute}");
}

#[test]
fn compile_constraints_matches_brute_force_for_sum() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    sum(&mut problem, vars.clone(), 3);
    let problem = Arc::new(problem);

    let domain_size = 3;
    let arena = MddArena::new();
    let mdds = compile_constraints(
        &problem,
        &arena,
        &MddCompilationConfig::default(),
        domain_size,
    );

    let probs: Vec<f64> = vec![
        0.5, 0.3, 0.2, // var 0
        0.2, 0.2, 0.6, // var 1
        0.1, 0.4, 0.5, // var 2
    ];
    let wmc = brute_force_wmc(&mdds[0], &problem, &probs, domain_size);

    let mut brute = 0.0;
    for a in 0..domain_size {
        for b in 0..domain_size {
            for c in 0..domain_size {
                if a + b + c == 3 {
                    brute += probs[a] * probs[domain_size + b] * probs[2 * domain_size + c];
                }
            }
        }
    }
    assert!((wmc - brute).abs() < 1e-9, "wmc={wmc} brute={brute}");
}

#[test]
fn compile_constraints_matches_brute_force_for_among() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    among(&mut problem, vars.clone(), vec![1, 2], 1, 2);
    let problem = Arc::new(problem);

    let domain_size = 3;
    let arena = MddArena::new();
    let mdds = compile_constraints(
        &problem,
        &arena,
        &MddCompilationConfig::default(),
        domain_size,
    );

    let probs: Vec<f64> = vec![
        0.5, 0.3, 0.2, // var 0
        0.2, 0.2, 0.6, // var 1
        0.1, 0.4, 0.5, // var 2
    ];
    let wmc = brute_force_wmc(&mdds[0], &problem, &probs, domain_size);

    let mut brute = 0.0;
    for a in 0..domain_size {
        for b in 0..domain_size {
            for c in 0..domain_size {
                let count = [a, b, c].iter().filter(|&&v| v == 1 || v == 2).count();
                if (1..=2).contains(&count) {
                    brute += probs[a] * probs[domain_size + b] * probs[2 * domain_size + c];
                }
            }
        }
    }
    assert!((wmc - brute).abs() < 1e-9, "wmc={wmc} brute={brute}");
}

#[test]
fn unsat_constraint_gets_zero_wmc() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1]);
    all_different(&mut problem, vars.clone());
    let problem = Arc::new(problem);

    let domain_size = 2;
    let arena = MddArena::new();
    let mdds = compile_constraints(
        &problem,
        &arena,
        &MddCompilationConfig::default(),
        domain_size,
    );
    let probs: Vec<f64> = vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
    assert_eq!(
        brute_force_wmc(&mdds[0], &problem, &probs, domain_size),
        0.0
    );
}

#[test]
#[should_panic(expected = "out of the nominal")]
fn compile_constraints_panics_when_domain_size_is_too_small() {
    let mut problem = Problem::default();
    let x = problem.add_variable(vec![0, 1, 2]);
    let y = problem.add_variable(vec![0, 1, 2]);
    not_equals(&mut problem, x, y);
    let problem = Arc::new(problem);

    let arena = MddArena::new();
    compile_constraints(&problem, &arena, &MddCompilationConfig::default(), 2);
}

#[test]
fn compiling_many_problems_matches_compiling_each_alone() {
    let mut problems = Vec::new();
    for domain_max in 0isize..40 {
        let mut problem = Problem::default();
        let domain: Vec<isize> = (0..=(domain_max % 5 + 2)).collect();
        let vars = problem.add_variables(3, domain);
        all_different(&mut problem, vars.clone());
        not_equals(&mut problem, vars[0], vars[1]);
        problems.push(Arc::new(problem));
    }
    let domain_size = 7;

    let mut loss_fn = DecomposedMddLoss::new(MddCompilationConfig::default(), domain_size);
    loss_fn.compile(&problems);

    assert_eq!(loss_fn.compiled.len(), problems.len());
    for problem in &problems {
        let expected = compile_constraints(
            problem,
            &MddArena::new(),
            &MddCompilationConfig::default(),
            domain_size,
        );
        let actual = loss_fn.compiled_for(problem);
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert_eq!(a.number_layers(), e.number_layers());
            assert_eq!(a.number_nodes(), e.number_nodes());
            assert_eq!(a.number_edges(), e.number_edges());
        }
    }
}

#[test]
fn a_problem_given_twice_is_compiled_once() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    all_different(&mut problem, vars);
    let problem = Arc::new(problem);

    let mut loss_fn = DecomposedMddLoss::new(MddCompilationConfig::default(), 3);
    loss_fn.compile(&[Arc::clone(&problem), Arc::clone(&problem)]);
    assert_eq!(loss_fn.compiled.len(), 1);
    assert_eq!(loss_fn.compiled_for(&problem).len(), 1);
}

#[test]
#[should_panic(expected = "has not compiled")]
fn scoring_a_problem_that_was_not_prepared_panics() {
    let build = || {
        let mut problem = Problem::default();
        let x = problem.add_variable(vec![0, 1, 2]);
        let y = problem.add_variable(vec![0, 1, 2]);
        not_equals(&mut problem, x, y);
        Arc::new(problem)
    };
    let mut loss_fn = DecomposedMddLoss::new(MddCompilationConfig::default(), 3);
    loss_fn.compile(&[build()]);
    // Equal to the compiled problem, but another `Arc`.
    loss_fn.compiled_for(&build());
}
