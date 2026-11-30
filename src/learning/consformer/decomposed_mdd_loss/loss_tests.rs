use std::sync::Arc;

use burn::backend::ndarray::{NdArray, NdArrayDevice};
use burn::data::dataloader::batcher::Batcher;
use burn::data::dataset::Dataset;

use crate::constraints::{all_different, not_equals};
use crate::mdd::MddArena;
use crate::mdd::arena::MddCompilationConfig;
use crate::modelling::Problem;

use burn::tensor::Int;

use super::*;
use crate::neural::consformer::{ConsFormerBatcher, ConsFormerDataset};

/// Every problem is 3 variables, domain `{0,1,2}`, with an `AllDifferent` over all three and
/// a `NotEquals` over the first two. Generic over the backend so the same builder can be used
/// both with plain `NdArray` (the WMC/loss correctness tests) and `Autodiff<NdArray>` (the
/// gradient-flow tests).
fn two_sample_batch<B: Backend>(
    device: &B::Device,
    mask_fraction: f64,
) -> (ConsFormerBatch<B>, DecomposedMddLoss) {
    let mut problems = Vec::new();
    for _ in 0..2 {
        let mut problem = Problem::default();
        let vars = problem.add_variables(3, vec![0, 1, 2]);
        all_different(&mut problem, vars.clone());
        not_equals(&mut problem, vars[0], vars[1]);
        problems.push(Arc::new(problem));
    }

    let mut loss_fn = DecomposedMddLoss::new(MddCompilationConfig::default(), 3);
    loss_fn.compile(&problems);
    let dataset = ConsFormerDataset::<B>::new(problems, device);
    let samples: Vec<_> = (0..dataset.len())
        .map(|i| dataset.get(i).unwrap())
        .collect();

    let batcher = ConsFormerBatcher {
        mask_fraction,
        destroy: None,
    };
    (batcher.batch(samples, device), loss_fn)
}

fn brute_force_not_equals(probs: &[f64], domain_size: usize) -> f64 {
    let mut brute = 0.0;
    for a in 0..domain_size {
        for b in 0..domain_size {
            if a != b {
                brute += probs[a] * probs[domain_size + b];
            }
        }
    }
    brute
}

fn brute_force_all_different_permutation(probs: &[f64], domain_size: usize) -> f64 {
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
    brute
}

/// Plain per-constraint mean of `-log(wmc+eps)`, matching `sample_loss_and_gradient`'s (now
/// unweighted) reduction -- used by the tests below to build an independently-derived expected
/// value from brute-force/hand-computed `wmc`s.
fn plain_average(wmcs: &[f64]) -> f64 {
    let loss_sum: f64 = wmcs.iter().map(|&wmc| -(wmc + WMC_EPS).ln()).sum();
    loss_sum / (wmcs.len().max(1) as f64)
}

#[test]
fn sample_loss_and_gradient_matches_brute_force_average() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    all_different(&mut problem, vars.clone());
    not_equals(&mut problem, vars[0], vars[1]);
    let problem = Arc::new(problem);

    let mut loss_fn = DecomposedMddLoss::new(MddCompilationConfig::default(), 3);
    loss_fn.compile(&[Arc::clone(&problem)]);
    let mdds = loss_fn.compiled_for(&problem);

    let probs: Vec<f32> = vec![0.2, 0.5, 0.3, 0.1, 0.3, 0.6, 0.4, 0.4, 0.2];
    let (loss, _grad) =
        sample_loss_and_gradient(mdds, &problem, &probs, 3, 3, 0, &Evidence::free(3), false);

    let probs_f64: Vec<f64> = probs.iter().map(|&v| v as f64).collect();
    let not_equals_wmc = brute_force_not_equals(&probs_f64, 3);
    let all_different_wmc = brute_force_all_different_permutation(&probs_f64, 3);
    let expected = plain_average(&[not_equals_wmc, all_different_wmc]);

    assert!(
        (loss - expected).abs() < 1e-6,
        "got {loss} expected {expected}"
    );
}

#[test]
fn sample_loss_and_gradient_matches_finite_differences() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    all_different(&mut problem, vars.clone());
    not_equals(&mut problem, vars[0], vars[1]);
    let problem = Arc::new(problem);

    let mut loss_fn = DecomposedMddLoss::new(MddCompilationConfig::default(), 3);
    loss_fn.compile(&[Arc::clone(&problem)]);
    let mdds = loss_fn.compiled_for(&problem);

    let probs: Vec<f32> = vec![0.2, 0.5, 0.3, 0.1, 0.3, 0.6, 0.4, 0.4, 0.2];
    let (base_loss, grad) =
        sample_loss_and_gradient(mdds, &problem, &probs, 3, 3, 0, &Evidence::free(3), false);

    let eps = 1e-4f32;
    for i in 0..probs.len() {
        let mut bumped = probs.clone();
        bumped[i] += eps;
        let (bumped_loss, _) =
            sample_loss_and_gradient(mdds, &problem, &bumped, 3, 3, 0, &Evidence::free(3), false);
        let finite_diff = (bumped_loss - base_loss) / eps as f64;
        assert!(
            (finite_diff - grad[i] as f64).abs() < 1e-2,
            "index {i}: analytic={} finite_diff={finite_diff}",
            grad[i],
        );
    }
}

#[test]
fn mdd_wmc_loss_averages_per_sample_then_per_batch() {
    let device = NdArrayDevice::default();
    let domain_size = 3;
    let (batch, loss_fn) = two_sample_batch::<NdArray>(&device, 0.0);

    let per_sample_probs: Vec<Vec<f64>> = vec![
        vec![0.2, 0.5, 0.3, 0.1, 0.3, 0.6, 0.4, 0.4, 0.2],
        vec![0.6, 0.3, 0.1, 0.2, 0.2, 0.6, 0.5, 0.25, 0.25],
    ];
    let flat: Vec<f32> = per_sample_probs
        .iter()
        .flatten()
        .map(|&v| v as f32)
        .collect();
    let probs: Tensor<NdArray, 3> =
        Tensor::<NdArray, 1>::from_data(flat.as_slice(), &device).reshape([2, 3, domain_size]);

    let loss = loss_fn.wmc_loss(probs, &batch);
    let loss_value: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];

    let mut expected_per_sample = Vec::new();
    for probs in &per_sample_probs {
        let not_equals_wmc = brute_force_not_equals(probs, domain_size);
        let all_different_wmc = brute_force_all_different_permutation(probs, domain_size);
        expected_per_sample.push(plain_average(&[not_equals_wmc, all_different_wmc]));
    }
    let expected = expected_per_sample.iter().sum::<f64>() / expected_per_sample.len() as f64;

    assert!(
        (loss_value as f64 - expected).abs() < 1e-4,
        "got {loss_value} expected {expected}"
    );
}

/// The custom gradient this loss hands to Burn's autodiff (`mdd_loss_and_gradient`'s
/// sink-to-root chain rule) bypasses Burn's own backward machinery entirely, so this checks it
/// against finite differences of `mdd_wmc_loss` itself -- computed on a plain, non-autodiff
/// `NdArray` backend at perturbed `probs` -- rather than against a second differentiation path
/// through Burn. `mdd_wmc_loss` is deterministic (no `gumbel_softmax` involved -- that's called
/// only by `Loss::loss`, above this function), so this is an exact check, not just a
/// finite/non-zero sanity check.
#[test]
fn mdd_wmc_loss_gradient_matches_finite_differences_via_autodiff() {
    use burn::backend::Autodiff;

    type ADBackend = Autodiff<NdArray>;
    let ad_device = NdArrayDevice::default();
    let plain_device = NdArrayDevice::default();
    let domain_size = 3;

    let (batch_ad, loss_ad) = two_sample_batch::<ADBackend>(&ad_device, 0.0);
    let (batch_plain, loss_plain) = two_sample_batch::<NdArray>(&plain_device, 0.0);

    let flat: Vec<f32> = vec![
        0.2, 0.5, 0.3, 0.1, 0.3, 0.6, 0.4, 0.4, 0.2, 0.6, 0.3, 0.1, 0.2, 0.2, 0.6, 0.5, 0.25, 0.25,
    ];

    let probs_ad: Tensor<ADBackend, 3> =
        Tensor::<ADBackend, 1>::from_data(flat.as_slice(), &ad_device)
            .reshape([2, 3, domain_size])
            .require_grad();
    let loss = loss_ad.wmc_loss(probs_ad.clone(), &batch_ad);
    let grads = loss.backward();
    let grad = probs_ad
        .grad(&grads)
        .expect("probs should have a gradient after backward()");
    let grad_values: Vec<f32> = grad.into_data().to_vec::<f32>().unwrap();

    let base_tensor: Tensor<NdArray, 3> =
        Tensor::<NdArray, 1>::from_data(flat.as_slice(), &plain_device).reshape([
            2,
            3,
            domain_size,
        ]);
    let base_loss_tensor = loss_plain.wmc_loss(base_tensor, &batch_plain);
    let base_loss: f64 = base_loss_tensor.into_data().to_vec::<f32>().unwrap()[0] as f64;

    let eps = 1e-4f32;
    for i in 0..flat.len() {
        let mut bumped = flat.clone();
        bumped[i] += eps;
        let bumped_tensor: Tensor<NdArray, 3> =
            Tensor::<NdArray, 1>::from_data(bumped.as_slice(), &plain_device).reshape([
                2,
                3,
                domain_size,
            ]);
        let bumped_loss_tensor = loss_plain.wmc_loss(bumped_tensor, &batch_plain);
        let bumped_loss: f64 = bumped_loss_tensor.into_data().to_vec::<f32>().unwrap()[0] as f64;
        let finite_diff = (bumped_loss - base_loss) / eps as f64;
        assert!(
            (finite_diff - grad_values[i] as f64).abs() < 1e-2,
            "index {i}: analytic={} finite_diff={finite_diff}",
            grad_values[i],
        );
    }
}

/// Without noise (`gumbel_scale` zero) the loss is a deterministic function of the logits, and
/// with noise (the default) two evaluations of the same logits differ.
#[test]
fn gumbel_scale_zero_makes_the_loss_deterministic() {
    use burn::tensor::Distribution;

    type Plain = NdArray;
    let device = NdArrayDevice::default();
    let (batch, loss_fn) = two_sample_batch::<Plain>(&device, 1.0);
    let logits: Tensor<Plain, 3> =
        Tensor::random([2, 3, 3], Distribution::Uniform(-1.0, 1.0), &device);
    let value = |loss_fn: &DecomposedMddLoss| -> f32 {
        loss_fn
            .loss(logits.clone(), &batch)
            .into_data()
            .to_vec::<f32>()
            .unwrap()[0]
    };

    let noisy = value(&loss_fn);
    assert_ne!(
        noisy,
        value(&loss_fn),
        "the default scale draws fresh noise"
    );

    let loss_fn = loss_fn.with_gumbel_scale(0.0);
    let first = value(&loss_fn);
    assert!(first.is_finite());
    assert_eq!(first, value(&loss_fn), "scale zero draws no noise");
}

/// The loss of fixed logits on a batch of the two problems of `two_sample_batch`, without
/// noise.
fn noiseless_loss(bp_rounds: usize, mask_fraction: f64, skip_infeasible: bool) -> f32 {
    let device = NdArrayDevice::default();
    let (batch, _) = two_sample_batch::<NdArray>(&device, mask_fraction);
    let logits: Tensor<NdArray, 3> = Tensor::from_data(
        [
            [[0.3, -0.2, 0.9], [1.1, 0.0, -0.5], [-0.7, 0.4, 0.2]],
            [[0.0, 0.8, -0.3], [0.5, 0.5, -1.0], [0.2, -0.6, 0.9]],
        ],
        &device,
    );
    let mut loss_fn = DecomposedMddLoss::new(MddCompilationConfig::default(), 3)
        .with_bp_rounds(bp_rounds)
        .with_gumbel_scale(0.0)
        .with_infeasible_constraints_skipped(skip_infeasible);
    loss_fn.compile(&batch.problems);
    loss_fn
        .loss(logits, &batch)
        .into_data()
        .to_vec::<f32>()
        .unwrap()[0]
}

/// With every variable re-predicted every constraint of these problems is satisfiable, so
/// skipping the infeasible ones changes nothing, with or without belief propagation.
#[test]
fn skipping_infeasible_constraints_changes_nothing_when_every_variable_is_re_predicted() {
    for rounds in [0, 2] {
        let all = noiseless_loss(rounds, 1.0, false);
        let skipped = noiseless_loss(rounds, 1.0, true);
        assert!(all > 0.0 && all.is_finite());
        assert_eq!(all, skipped, "bp_rounds={rounds}");
    }
}

/// With every variable kept, a constraint is satisfied (a count of one) or infeasible. Skipping
/// the infeasible ones leaves a loss of about zero, while counting them adds
/// `-ln(WMC_EPS)` for each.
#[test]
fn skipped_constraints_do_not_add_the_loss_of_an_infeasible_count() {
    for rounds in [0, 2] {
        let skipped = noiseless_loss(rounds, 0.0, true);
        let all = noiseless_loss(rounds, 0.0, false);
        assert!(skipped.abs() < 1e-5, "bp_rounds={rounds}: {skipped}");
        assert!(all >= skipped, "bp_rounds={rounds}: {all} < {skipped}");
    }
}

/// The loss counts the rounds of belief propagation of every sample until they are taken.
#[test]
fn the_rounds_of_belief_propagation_are_counted_per_sample_until_taken() {
    let device = NdArrayDevice::default();
    let (batch, loss_fn) = two_sample_batch::<NdArray>(&device, 1.0);
    let logits: Tensor<NdArray, 3> = Tensor::random(
        [2, 3, 3],
        burn::tensor::Distribution::Uniform(-1.0, 1.0),
        &device,
    );
    let plain = <DecomposedMddLoss as Loss<NdArray, _>>::take_bp_rounds(&loss_fn);
    assert_eq!(plain.count(), 0);

    let loss_fn = loss_fn.with_bp_rounds(3).with_gumbel_scale(0.0);
    loss_fn.loss(logits.clone(), &batch);
    loss_fn.loss(logits, &batch);
    let rounds = <DecomposedMddLoss as Loss<NdArray, _>>::take_bp_rounds(&loss_fn);
    assert_eq!(rounds.count(), 4, "two samples, twice");
    assert_eq!(rounds.mean(), Some(3.0));
    let again = <DecomposedMddLoss as Loss<NdArray, _>>::take_bp_rounds(&loss_fn);
    assert_eq!(again.count(), 0, "taking them resets the count");
}

#[test]
#[should_panic(expected = "Gumbel scale")]
fn a_negative_gumbel_scale_is_refused() {
    let _ = DecomposedMddLoss::new(MddCompilationConfig::default(), 3).with_gumbel_scale(-1.0);
}

/// End-to-end through the full `Loss::loss` path (`gumbel_softmax` + `blend_with_current` +
/// `mdd_wmc_loss`): with `logits` requiring grad, `.backward()` should reach `logits` with a
/// finite, non-all-zero gradient of the expected shape. Unlike the test above, this can't be
/// checked against an exact finite-difference value -- `gumbel_softmax` draws fresh noise on
/// every call -- so it's a sanity check that the gradient actually flows end to end, not a
/// correctness check on the custom gradient math itself (that's covered above).
#[test]
fn loss_backpropagates_through_gumbel_and_blend() {
    use burn::backend::Autodiff;
    use burn::tensor::Distribution;

    type ADBackend = Autodiff<NdArray>;

    let device = NdArrayDevice::default();
    let (batch, loss_fn) = two_sample_batch::<ADBackend>(&device, 1.0);

    let logits: Tensor<ADBackend, 3> =
        Tensor::random([2, 3, 3], Distribution::Uniform(-1.0, 1.0), &device).require_grad();

    let loss = loss_fn.loss(logits.clone(), &batch);
    let loss_value: f32 = loss.clone().into_data().to_vec::<f32>().unwrap()[0];
    assert!(
        loss_value.is_finite(),
        "loss should be finite, got {loss_value}"
    );

    let grads = loss.backward();
    let grad = logits
        .grad(&grads)
        .expect("logits should have a gradient after backward()");
    assert_eq!(grad.dims(), [2, 3, 3]);

    let grad_values: Vec<f32> = grad.into_data().to_vec::<f32>().unwrap();
    assert!(
        grad_values.iter().all(|v| v.is_finite()),
        "every gradient entry should be finite"
    );
    assert!(
        grad_values.iter().any(|&v| v != 0.0),
        "gradient should not be identically zero"
    );
}

/// A `NotEquals` constraint both of whose variables are pinned (`var_masks` all false) to the
/// *same* value is unconditionally violated: `wmc = 0` for that MDD regardless of what the
/// network predicts, so `mdd_loss_and_gradient`'s `-log(wmc+eps)`/`-1/(wmc+eps)` genuinely hit
/// their `WMC_EPS` floor rather than some comfortably-nonzero value. This checks the loss and
/// its gradient both stay finite in that regime -- the case `WMC_EPS` exists for.
#[test]
fn loss_stays_finite_when_a_pinned_assignment_violates_a_constraint() {
    use burn::backend::Autodiff;

    type ADBackend = Autodiff<NdArray>;
    let device = NdArrayDevice::default();

    let mut problem = Problem::default();
    let x = problem.add_variable(vec![0, 1, 2]);
    let y = problem.add_variable(vec![0, 1, 2]);
    not_equals(&mut problem, x, y);
    let problem = Arc::new(problem);

    let mut loss_fn = DecomposedMddLoss::new(MddCompilationConfig::default(), 3);
    loss_fn.compile(&[Arc::clone(&problem)]);
    let dataset = ConsFormerDataset::<ADBackend>::new(vec![problem], &device);
    let samples: Vec<_> = (0..dataset.len())
        .map(|i| dataset.get(i).unwrap())
        .collect();
    let batcher = ConsFormerBatcher {
        mask_fraction: 0.0,
        destroy: None,
    };
    let batch = batcher.batch(samples, &device);

    // `mask_fraction = 0.0` above means `var_masks` is all-false, so `blend_with_current`
    // pins every variable to `batch.assignments` regardless of `logits` -- setting both
    // assignments to 0 violates `not_equals(x, y)` unconditionally.
    let assignments: Tensor<ADBackend, 2, Int> =
        Tensor::<ADBackend, 1, Int>::from_data([0i64, 0i64].as_slice(), &device).reshape([1, 2]);
    let batch = ConsFormerBatch {
        assignments,
        ..batch
    };

    let logits: Tensor<ADBackend, 3> = Tensor::zeros([1, 2, 3], &device).require_grad();

    let loss = loss_fn.loss(logits.clone(), &batch);
    let loss_value: f32 = loss.clone().into_data().to_vec::<f32>().unwrap()[0];
    assert!(
        loss_value.is_finite(),
        "loss should be finite, got {loss_value}"
    );
    assert!(
        (loss_value as f64 - (-(WMC_EPS).ln())).abs() < 1e-3,
        "an unconditionally-violated constraint should read back as -log(WMC_EPS), got {loss_value}",
    );

    let grads = loss.backward();
    let grad = logits
        .grad(&grads)
        .expect("logits should have a gradient after backward()");
    let grad_values: Vec<f32> = grad.into_data().to_vec::<f32>().unwrap();
    assert!(
        grad_values.iter().all(|v| v.is_finite()),
        "every gradient entry should be finite even when a constraint is unconditionally violated -- got {:?}",
        grad_values,
    );
}

/// Direct correctness check for the weight-masking fix `layer_weights_from_probs` needs now
/// that `constraint.structure` is compiled with no per-instance domain restriction (see
/// `crate::mdd::arena`'s module doc): a real "given" position (its domain narrowed to a
/// single value, e.g. a Sudoku clue) must have every *other* raw value's weight forced to
/// zero, even though the shared, un-hinted `AllDifferent` structure has a real edge for each
/// of them. Checks both that the masked weight vector itself is a one-hot at the given value,
/// and that `wmc` over those masked weights exactly matches a brute-force count restricted to
/// assignments honouring the given -- i.e. sampling/`wmc`/gradient never actually credits an
/// assignment that uses a masked-out value at the given position.
#[test]
fn layer_weights_from_probs_masks_out_a_given_values_forbidden_domain() {
    let domain_size = 4;
    let mut problem = Problem::default();
    let vars = problem.add_variables(4, (0..domain_size as isize).collect());
    all_different(&mut problem, vars.clone());
    // `vars[0]` is a "given": its real domain is narrowed to a single value, but the shared
    // template below is still compiled over the full nominal domain (no hint baked in).
    crate::modelling::equal(&mut problem, vars[0], 2);
    let problem = Arc::new(problem);

    let arena = MddArena::new();
    let constraint = problem
        .iter_constraints()
        .next()
        .expect("problem must have exactly one constraint");
    let constraint = crate::mdd::arena::compile_constraint(
        &arena,
        &problem,
        constraint,
        &crate::mdd::heuristics::OrderingHeuristic::MinDomMaxLinked,
        &crate::mdd::arena::nominal_domain(domain_size),
        usize::MAX,
        usize::MAX,
    );

    // Uniform raw probabilities everywhere -- if masking didn't happen, every position
    // (including the given's 3 forbidden values) would carry equal, nonzero weight.
    let probs_for_sample: Vec<f32> = vec![0.25; 4 * domain_size];
    let weights = layer_weights_from_probs(&constraint, &problem, &probs_for_sample, domain_size);

    let given_layer = (0..constraint.order.len())
        .find(|&l| constraint.decision_at_layer(l) == vars[0])
        .expect("vars[0] must be in the compiled constraint's scope");
    assert_eq!(
        weights[given_layer],
        vec![0.0, 0.0, 0.25, 0.0],
        "a given position's weight vector must be zero everywhere but its one allowed value"
    );

    let wmc = crate::mdd::wmc::wmc(&constraint, &weights);

    // Brute force: every permutation of {0,1,2,3} over the 4 variables with vars[0] fixed to
    // 2, each weighted 0.25^4 (uniform raw probability at every position).
    let mut brute = 0.0;
    for a in 0..domain_size {
        for b in 0..domain_size {
            for c in 0..domain_size {
                let full = [2usize, a, b, c];
                let vals: std::collections::HashSet<usize> = full.iter().copied().collect();
                if vals.len() == 4 {
                    brute += 0.25f64.powi(4);
                }
            }
        }
    }
    assert!(
        (wmc - brute).abs() < 1e-9,
        "wmc={wmc} brute={brute} -- masked wmc must match assignments honouring the given"
    );
}
/// A problem with an `AllDifferent` over three variables and a `NotEquals` over the first two,
/// compiled.
fn two_constraint_problem() -> (Arc<Problem>, DecomposedMddLoss) {
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    all_different(&mut problem, vars.clone());
    not_equals(&mut problem, vars[0], vars[1]);
    let problem = Arc::new(problem);
    let mut loss_fn = DecomposedMddLoss::new(MddCompilationConfig::default(), 3);
    loss_fn.compile(&[Arc::clone(&problem)]);
    (problem, loss_fn)
}

/// A constraint can be completed when some solution agrees with its kept values: keeping
/// `x2` alone leaves both constraints of the problem satisfiable, keeping `x0 = x1` neither.
#[test]
fn completable_constraints_have_a_solution_that_agrees_with_the_kept_values() {
    let (problem, loss_fn) = two_constraint_problem();
    let mdds = loss_fn.compiled_for(&problem);
    let keeping = |kept: &[(usize, usize)]| Evidence {
        assignment: (0..3)
            .map(|v| ValueIndex(kept.iter().find(|k| k.0 == v).map_or(0, |k| k.1)))
            .collect(),
        decided: (0..3).map(|v| kept.iter().any(|k| k.0 == v)).collect(),
    };
    let completable_count = |evidence: &Evidence| {
        mdds.iter()
            .filter(|c| completable(c, &problem, evidence, 3))
            .count()
    };
    assert_eq!(completable_count(&Evidence::free(3)), 2);
    assert_eq!(completable_count(&keeping(&[(2, 1)])), 2);
    assert_eq!(completable_count(&keeping(&[(0, 1), (1, 1)])), 0);
    assert_eq!(completable_count(&keeping(&[(0, 0), (1, 1)])), 2);
}

const TWO_CONSTRAINT_PROBS: [f32; 9] = [0.2, 0.5, 0.3, 0.1, 0.3, 0.6, 0.4, 0.4, 0.2];

#[test]
fn belief_propagation_changes_the_loss_of_several_constraints() {
    let (problem, loss_fn) = two_constraint_problem();
    let mdds = loss_fn.compiled_for(&problem);
    let free = Evidence::free(3);
    let (plain, _) =
        sample_loss_and_gradient(mdds, &problem, &TWO_CONSTRAINT_PROBS, 3, 3, 0, &free, false);
    let (refined, grad) =
        sample_loss_and_gradient(mdds, &problem, &TWO_CONSTRAINT_PROBS, 3, 3, 1, &free, false);
    assert!(refined.is_finite() && grad.iter().all(|g| g.is_finite()));
    assert!(
        (plain - refined).abs() > 1e-6,
        "the other constraints should change the labels: {plain} vs {refined}"
    );
}

#[test]
fn belief_propagation_changes_nothing_for_a_single_constraint() {
    let mut problem = Problem::default();
    let vars = problem.add_variables(3, vec![0, 1, 2]);
    all_different(&mut problem, vars);
    let problem = Arc::new(problem);
    let mut loss_fn = DecomposedMddLoss::new(MddCompilationConfig::default(), 3);
    loss_fn.compile(&[Arc::clone(&problem)]);
    let mdds = loss_fn.compiled_for(&problem);
    let free = Evidence::free(3);

    let (plain, plain_grad) =
        sample_loss_and_gradient(mdds, &problem, &TWO_CONSTRAINT_PROBS, 3, 3, 0, &free, false);
    for rounds in [1, 5] {
        let (refined, grad) = sample_loss_and_gradient(
            mdds,
            &problem,
            &TWO_CONSTRAINT_PROBS,
            3,
            3,
            rounds,
            &free,
            false,
        );
        assert!((plain - refined).abs() < 1e-9, "{plain} vs {refined}");
        for (a, b) in plain_grad.iter().zip(&grad) {
            assert!((a - b).abs() < 1e-5, "{plain_grad:?} vs {grad:?}");
        }
    }
}

/// The gradient treats the messages of belief propagation as constants, so it is checked
/// against finite differences of the loss with the cavity factors held fixed.
#[test]
fn gradient_through_the_tilt_matches_finite_differences_with_fixed_messages() {
    let (problem, loss_fn) = two_constraint_problem();
    let mdds = loss_fn.compiled_for(&problem);
    let free = Evidence::free(3);
    let factors = sample_cavity_factors(mdds, &problem, &TWO_CONSTRAINT_PROBS, 3, 3, 2, &free).0;

    let total = |probs: &[f32]| -> (f64, Vec<f32>) {
        let mut grad = vec![0.0f32; 9];
        let mut loss = 0.0;
        for (index, constraint) in mdds.iter().enumerate() {
            loss += mdd_loss_and_gradient(
                constraint,
                &problem,
                probs,
                3,
                Some(factors[index].as_slice()),
                &mut grad,
            );
        }
        (loss, grad)
    };
    let (base, grad) = total(&TWO_CONSTRAINT_PROBS);
    let eps = 1e-3f32;
    for i in 0..9 {
        let mut bumped = TWO_CONSTRAINT_PROBS;
        bumped[i] += eps;
        let finite_difference = (total(&bumped).0 - base) / eps as f64;
        assert!(
            (finite_difference - grad[i] as f64).abs() < 1e-2,
            "index {i}: analytic={} finite_diff={finite_difference}",
            grad[i],
        );
    }
}

/// The gradient through the tilt as it was first written, in terms of the labels: with
/// $a = q \odot f$, $A = \sum a$ and $S = \sum q$ the labels are $S a / A$ and
/// $\partial L / \partial q_u = T + S f_u (g_u - T) / A$, $T = \sum_v g_v a_v / A$.
/// Kept as the reference that `prior_gradient` must reproduce.
fn tilt_backward_reference(weights: &[f64], factor: &[f64], grad: &[f64]) -> Vec<f64> {
    let factor = floored(factor);
    let mass: f64 = weights.iter().sum();
    let tilted: Vec<f64> = weights.iter().zip(&factor).map(|(w, f)| w * f).collect();
    let total: f64 = tilted.iter().sum();
    if !(total > 0.0 && total.is_finite()) {
        return grad.to_vec();
    }
    let mean: f64 = grad.iter().zip(&tilted).map(|(g, a)| g * a).sum::<f64>() / total;
    grad.iter()
        .zip(&factor)
        .map(|(g, f)| mean + mass * f * (g - mean) / total)
        .collect()
}

/// Writing the gradient with the messages of belief propagation changes nothing: it equals the
/// first formulation on the gradients of real diagrams, for ordinary and extreme
/// probabilities and for priors that do not sum to one.
#[test]
fn the_gradient_in_belief_propagation_terms_equals_the_tilt_formula() {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    let (problem, loss_fn) = two_constraint_problem();
    let mdds = loss_fn.compiled_for(&problem);
    let mut rng = StdRng::seed_from_u64(11);
    let mut compared = 0;
    for trial in 0..300 {
        let spread = if trial % 2 == 0 { 2.0 } else { 20.0 };
        // With near one-hot probabilities the cavity factors are floored at 1e-12 and the
        // two formulations, which cancel large terms differently, agree to fewer digits.
        let tolerance = if trial % 2 == 0 { 1e-9 } else { 1e-3 };
        let mut probs = Vec::new();
        for _ in 0..3 {
            let logits: Vec<f64> = (0..3).map(|_| rng.random_range(-spread..spread)).collect();
            let largest = logits.iter().copied().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = logits.iter().map(|l| (l - largest).exp()).collect();
            let total: f64 = weights.iter().sum();
            probs.extend(weights.iter().map(|w| (w / total) as f32));
        }
        let free = Evidence::free(3);
        let rounds = 1 + trial % 3;
        let factors = sample_cavity_factors(mdds, &problem, &probs, 3, 3, rounds, &free).0;
        for (index, constraint) in mdds.iter().enumerate() {
            let mut prior = layer_weights_from_probs(constraint, &problem, &probs, 3);
            if trial % 3 == 0 {
                // Probability outside the domain: the prior sums to less than one.
                let kept = rng.random_range(0.3..1.0);
                prior.iter_mut().flatten().for_each(|w| *w *= kept);
            }
            let labels: Vec<Vec<f64>> = prior
                .iter()
                .zip(&factors[index])
                .map(|(w, f)| cavity_labels(w, f))
                .collect();
            let (log_wmc, gradient) = log_wmc_and_gradient(constraint, &labels);
            let log_total = log_add_exp(log_wmc, WMC_EPS.ln());
            let chain = -(log_wmc - log_total).exp();
            for layer in 0..prior.len() {
                let scaled: Vec<f64> = gradient[layer].iter().map(|g| chain * g).collect();
                let reference =
                    tilt_backward_reference(&prior[layer], &factors[index][layer], &scaled);
                let ours = prior_gradient(
                    &prior[layer],
                    &factors[index][layer],
                    &gradient[layer],
                    chain,
                );
                for (a, b) in reference.iter().zip(&ours) {
                    let scale = 1.0 + a.abs().max(b.abs());
                    let relative = (a - b).abs() / scale;
                    assert!(
                        relative < tolerance,
                        "trial {trial}, layer {layer}: {reference:?} vs {ours:?}"
                    );
                    compared += 1;
                }
            }
        }
    }
    assert!(compared > 1000);
}

#[test]
fn wmc_loss_with_belief_propagation_is_finite_and_differs_from_without() {
    let device = NdArrayDevice::default();
    let (batch, loss_fn) = two_sample_batch::<NdArray>(&device, 1.0);
    let flat: Vec<f32> = [0.2, 0.5, 0.3, 0.1, 0.3, 0.6, 0.4, 0.4, 0.2]
        .iter()
        .chain(&[0.6, 0.3, 0.1, 0.2, 0.2, 0.6, 0.5, 0.25, 0.25])
        .copied()
        .collect();
    let probs = || -> Tensor<NdArray, 3> {
        Tensor::<NdArray, 1>::from_data(flat.as_slice(), &device).reshape([2, 3, 3])
    };
    let value = |loss: Tensor<NdArray, 1>| loss.into_data().to_vec::<f32>().unwrap()[0];

    let plain = value(loss_fn.wmc_loss(probs(), &batch));
    let refined = value(loss_fn.with_bp_rounds(3).wmc_loss(probs(), &batch));
    assert!(refined.is_finite());
    assert!((plain - refined).abs() > 1e-6, "{plain} vs {refined}");
}

/// Confident networks give near one-hot probabilities that the other constraints rule out,
/// which must neither collapse the weights of a diagram nor overflow its gradient.
#[test]
fn belief_propagation_keeps_the_loss_and_gradient_finite_for_extreme_probabilities() {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    let (problem, loss_fn) = two_constraint_problem();
    let mdds = loss_fn.compiled_for(&problem);
    let mut rng = StdRng::seed_from_u64(7);
    for trial in 0..200 {
        let mut probs = Vec::new();
        for _ in 0..3 {
            // Logits spread over up to 40 nats: probabilities down to 1e-17 and exact zeros
            // once rounded to f32.
            let logits: Vec<f64> = (0..3).map(|_| rng.random_range(-20.0..20.0)).collect();
            let largest = logits.iter().copied().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = logits.iter().map(|l| (l - largest).exp()).collect();
            let total: f64 = weights.iter().sum();
            probs.extend(weights.iter().map(|w| (w / total) as f32));
        }
        for rounds in [1, 3, 5] {
            let (loss, grad) = sample_loss_and_gradient(
                mdds,
                &problem,
                &probs,
                3,
                3,
                rounds,
                &Evidence::free(3),
                false,
            );
            assert!(
                loss.is_finite() && grad.iter().all(|g| g.is_finite()),
                "trial {trial}, {rounds} rounds: probs {probs:?} gave {loss} and {grad:?}"
            );
        }
    }
}

#[test]
fn log_add_exp_matches_the_direct_sum_and_survives_extremes() {
    assert!((log_add_exp(0.3f64.ln(), 0.2f64.ln()) - 0.5f64.ln()).abs() < 1e-12);
    // A count of exp(-2000) next to the epsilon: the direct sum is just the epsilon.
    assert!((log_add_exp(-2000.0, 1e-6f64.ln()) - 1e-6f64.ln()).abs() < 1e-12);
    assert_eq!(log_add_exp(f64::NEG_INFINITY, 1e-6f64.ln()), 1e-6f64.ln());
}
