//! Compiles a graph-colouring or nurse-scheduling instance into one relaxed MDD and prints one
//! JSON line.
//!
//! Copied into `examples/` of each checked-out commit by `bench_commits.py`, so it only uses the
//! public API that is stable across the compared commits:
//! `Compiler::new(problem, heuristic, &constraints)` and `refine(max_width, max_iterations)`.
//!
//! Usage: compile_bench <instance.gcol> <colours> <max_width> <passes>
//!        compile_bench <instance.nsp> <case.gen> <max_width> <passes>

use std::sync::Arc;
use std::time::Instant;

use aicad::constraints::{among, at_least, gcc, not_equals, regular};
use aicad::mdd::Compiler;
use aicad::mdd::heuristics::CompilationHeuristic;
use aicad::modelling::{Problem, VariableIndex};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 {
        eprintln!(
            "usage: {} <instance.gcol> <colours> <max_width> <passes>\n       \
             {} <instance.nsp> <case.gen> <max_width> <passes>",
            args[0], args[0]
        );
        std::process::exit(2);
    }
    let path = &args[1];
    let max_width: usize = args[3].parse().expect("max_width");
    let passes: usize = args[4].parse().expect("passes");
    let (problem, n, number_constraints) = if path.ends_with(".nsp") {
        nsp_model(path, &args[2])
    } else {
        gcol_model(path, args[2].parse().expect("colours"))
    };
    let constraints: Vec<_> = problem.iter_constraints().collect();
    let problem = Arc::new(problem);

    let start = Instant::now();
    let mut compiler = Compiler::new(problem, CompilationHeuristic::default(), &constraints);
    let built = start.elapsed().as_secs_f64();
    compiler.refine(max_width, passes);
    let total = start.elapsed().as_secs_f64();

    let peak_mb = peak_memory_bytes().map(|b| b as f64 / (1024.0 * 1024.0));
    let mdd = compiler.mdd();
    let nodes: usize = (0..mdd.number_layers()).map(|l| mdd.number_nodes_in_layer(l)).sum();
    let solutions = mdd.count_solutions();
    println!(
        "{{\"n\":{n},\"constraints\":{number_constraints},\"width\":{max_width},\"passes\":{passes},\
         \"build_s\":{built:.6},\"total_s\":{total:.6},\"nodes\":{nodes},\
         \"log2_solutions\":{bits},\"solutions_mod_1e9\":\"{sm}\",\"unsat\":{unsat},\
         \"peak_mb\":{peak}}}",
        bits = solutions.bits(),
        sm = &solutions % 1_000_000_007u64,
        unsat = mdd.is_unsat(),
        peak = peak_mb.map_or("null".to_string(), |mb| format!("{mb:.1}")),
    );
}

/// Graph colouring: one `NotEquals` per edge of the adjacency matrix. Returns the problem, the
/// number of variables and the number of constraints.
fn gcol_model(path: &str, colours: isize) -> (Problem, usize, usize) {
    let text = std::fs::read_to_string(path).expect("cannot read the instance");
    let rows: Vec<Vec<u8>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().map(|v| v.parse().expect("0/1 entry")).collect())
        .collect();
    let n = rows.len();
    let mut problem = Problem::default();
    let vars = problem.add_variables(n, (0..colours).collect());
    let mut count = 0;
    for i in 0..n {
        for j in i + 1..n {
            if rows[i][j] != 0 {
                not_equals(&mut problem, vars[i], vars[j]);
                count += 1;
            }
        }
    }
    (problem, n, count)
}

fn numbers(line: &str) -> Vec<usize> {
    line.split_whitespace().map(|v| v.parse().expect("an integer")).collect()
}

/// Nurse scheduling, as `problems/nsp.py` of cpaior27 builds it for aicad: per nurse an `Among`
/// on the working days, a `Gcc` on the shifts and two `Regular` (consecutive working days,
/// consecutive same shift); per day and shift an `AtLeast` for the coverage.
fn nsp_model(nsp_path: &str, gen_path: &str) -> (Problem, usize, usize) {
    let nsp = std::fs::read_to_string(nsp_path).expect("cannot read the .nsp file");
    let mut lines = nsp.lines().filter(|l| !l.trim().is_empty());
    let header = numbers(lines.next().unwrap());
    let (n, d, s) = (header[0], header[1], header[2]);
    let coverage: Vec<Vec<usize>> = (0..d).map(|_| numbers(lines.next().unwrap())).collect();
    let case = std::fs::read_to_string(gen_path).expect("cannot read the .gen file");
    let case: Vec<Vec<usize>> = case.lines().filter(|l| !l.trim().is_empty()).map(numbers).collect();
    assert_eq!((case[0][0], case[0][1]), (d, s), "the case file does not match the instance");
    let (total_lb, total_ub) = (case[1][0], case[1][1]);
    let (work_lb, work_ub) = (case[2][0], case[2][1]);
    let shift_bounds: Vec<Vec<usize>> = case[3..3 + s].to_vec();

    // Consecutive working days: states 0..=work_ub, the length of the current run.
    let mut work = vec![vec![None; s + 1]; work_ub + 1];
    for (k, row) in work.iter_mut().enumerate() {
        row[0] = (k == 0 || k >= work_lb).then_some(0);
        if k < work_ub {
            for cell in row.iter_mut().skip(1) {
                *cell = Some(k + 1);
            }
        }
    }
    // Consecutive same shift: state 0 is idle, then one chain of states per shift.
    let mut offsets = vec![0; s + 1];
    let mut next = 1;
    for v in 1..=s {
        offsets[v] = next;
        next += shift_bounds[v - 1][1];
    }
    let mut same = vec![vec![None; s + 1]; next];
    same[0][0] = Some(0);
    for v in 1..=s {
        same[0][v] = Some(offsets[v]);
        let (min_v, max_v) = (shift_bounds[v - 1][0], shift_bounds[v - 1][1]);
        for k in 1..=max_v {
            let state = offsets[v] + k - 1;
            same[state][v] = (k < max_v).then_some(state + 1);
            if k >= min_v {
                same[state][0] = Some(0);
                for w in 1..=s {
                    if w != v {
                        same[state][w] = Some(offsets[w]);
                    }
                }
            }
        }
    }

    let mut problem = Problem::default();
    let grid: Vec<Vec<VariableIndex>> =
        (0..n).map(|_| problem.add_variables(d, (0..=s as isize).collect())).collect();
    let shifts: Vec<isize> = (1..=s as isize).collect();
    for row in &grid {
        among(&mut problem, row.clone(), shifts.clone(), total_lb, total_ub);
        let bounds = (1..=s).map(|v| (v as isize, shift_bounds[v - 1][2], shift_bounds[v - 1][3])).collect();
        gcc(&mut problem, row.clone(), bounds);
        regular(&mut problem, row.clone(), work.clone(), 0, (0..work.len()).collect());
        regular(&mut problem, row.clone(), same.clone(), 0, (0..same.len()).collect());
    }
    for day in 0..d {
        let column: Vec<VariableIndex> = grid.iter().map(|row| row[day]).collect();
        for shift in 1..=s {
            let required = coverage[day][shift - 1];
            if required > 0 {
                at_least(&mut problem, column.clone(), vec![shift as isize], required);
            }
        }
    }
    let count = problem.iter_constraints().count();
    (problem, n * d, count)
}

/// Peak resident memory of this process so far, if the platform tells it.
#[cfg(target_os = "linux")]
fn peak_memory_bytes() -> Option<u64> {
    // VmHWM: the high-water mark of the resident set, in kB.
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// Peak resident memory of this process so far (the peak working set).
#[cfg(windows)]
fn peak_memory_bytes() -> Option<u64> {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
    // SAFETY: an all-zero struct of integers is valid; the call fills at most `cb` bytes of it.
    let mut counters: ProcessMemoryCounters = unsafe { std::mem::zeroed() };
    counters.cb = cb;
    // SAFETY: `GetCurrentProcess` returns a pseudo-handle that needs no closing, and `counters`
    // is a live, correctly sized `PROCESS_MEMORY_COUNTERS`.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, cb) };
    (ok != 0).then_some(counters.peak_working_set_size as u64)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn peak_memory_bytes() -> Option<u64> {
    None
}
