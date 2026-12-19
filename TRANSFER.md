# Does sharing a ridge head help a robot learn the next goal?

Use this guide for the opt-in study on research/transfer-coupling. The original four-arm launcher remains the default. Use fresh run names throughout. Keep pilot03 on its original checkout.

## 1. Follow one episode

GR00T stays frozen. At each flow step, its decoder input h goes through a projection z = gθ(h). We add zW to the frozen velocity. Each row of Y is the demonstration flow target minus that frozen prediction. For support features X, solve

    (λI + XᵀX) W = XᵀY,   λ = 1

We differentiate through this solve during practice on goals F–J. The full head uses all sampled support goals. The retained head excludes one. We score both on queries from separate demonstrations. With mean squared vector error L, the objective is

    L_full + (1 − γ)L_retained + γL_masked + β mean ||z W_full − z W_retained||²

The last term uses retained queries. For L_masked we zero selected coordinates of retained queries before multiplying by W_retained. We stop gradients through selection. Default β is 0.1.

| Arm | Practice |
| --- | --- |
| E0 | Freeze the initial projection |
| E3 | Learn with γ = 0 |
| E5 | Rank by gradient specificity |
| E6 | Random dimensions matching E5's mask size at its own episode state |
| E5C | Rank by contribution specificity |
| E5W | Weight contribution specificity by omitted-goal contribution |
| E6C | Random dimensions using the contribution count rule |

For masked arms γ = 0.5. For each goal compute a score per feature j on full-head support rows. The gradient score averages |z_j ∂L_row/∂z_j|. The contribution score averages |z_j| ‖W_j‖₂, the magnitude of that coordinate's output contribution with W fixed. A perfectly fitted row can have zero gradient and a large contribution. Contributions can cancel, so this score alone cannot establish task ownership.

Let u be the omitted goal's score and v the mean over other goals. Rank by u/(u+v+10⁻¹²), multiplied by u for E5W. Allow up to 25% of coordinates with u > 10⁻⁸. Random controls sample uniformly across all coordinates with the corresponding count. Check hidden and gap in practice.jsonl. Compare E5C with E5, E5W, E6C and E3 before attributing a benefit to the ranking.

## 2. Freeze the projection and test sharing

The active sets are ABC → AC → ACD → ACDE → ACD. Add or subtract each goal's pair (XᵀX, XᵀY) and solve again. audit.json records the condition number, relative head error against an independent active-data refit (< 10⁻¹⁰), and mean squared prediction drift on probe rows (< 10⁻¹²). These checks test ridge equivalence given fixed features. GR00T may already know the deleted behavior. Research caches and old checkpoints still contain examples or derived information.

B1 uses the same E5C projection with a separate ridge head per goal and oracle task routing. Deleted goals receive a zero correction. B1 is evaluated inside E5C. This isolates the value of head sharing conditional on that projection.

For D, share AC. For E, share ACD. Compare each shared head to an isolated one using identical nested target demonstration subsets of size 0, 1, 5, 10 and 20 when available. Zero-shot isolated means frozen GR00T alone. The all point uses the original acquisition checkpoint and all target data. Match initial state and flow seed within each pair. Report shared minus isolated success, paired wins and losses. Positive values favor sharing. Check for degraded acquisition and retained success alongside deletion damage. One pilot reset cannot establish a benefit.

## 3. Interpret coupling

In transfer.json we hold out approximately 20% of demonstration IDs per goal, at least one. Offline fits reserve these IDs even for historical goals. Simulator comparisons use all historical rows. Pilot rows are sampled frames, so only full runs represent whole demonstrations.

Let K = λI + AᵀA for baseline rows A. W₀ fits A, W₁ fits A plus rows (X,Y), and (Z,T) are held-out queries. Subtracting the normal equations gives

    K(W₁ − W₀) = Xᵀ(Y − XW₁)
    Δ = Z(W₁ − W₀) = C(Y − XW₁),    C = Z K⁻¹ Xᵀ
    gain = 2 mean ⟨T − ZW₀, Δ⟩ − mean ‖Δ‖²

For acquisition, A is target-only support and X is history. For deletion, A is retained support and X is the removed goal. The deletion change is −Δ. Positive deletion-row gain means including the removed goal helped retained predictions. Coupling is mean squared entries of C, computed by a trace identity. The residual and its direction determine how this translates to error. The code verifies both identities. Coupling is a diagnostic. Compare shift and gain within the same task, budget and split across arms. Offline velocity gain and rollout success can disagree.

## 4. Check on CPU

From a checkout with the CPU dependencies installed, use a new toy path.

    python -m unittest discover -s tests -v
    python -m joint.run toy /tmp/joint-transfer-demo --study --steps 4 --p 16
    cat /tmp/joint-transfer-demo/E5C/transfer.json

The toy run uses synthetic rows. It exercises fitting, deletion and diagnostics. The simulator requires the cluster environments.

## 5. IITG pilot

After the original pilot succeeds, open a separate checkout on the login node. Reuse the prepared scratch data and environments. Do not pull this branch into a running checkout.

    cd ~/VLA
    git clone --single-branch --branch research/transfer-coupling https://github.com/pvd6048/joint-framework-vla.git pranav-transfer
    cd pranav-transfer
    source slurm/env.sh
    test -f "$VLU_DATA_DIR/libero_goal_no_noops_1.0.0_lerobot/READY" && echo READY
    export STUDY=1 BETA=0.1 BATCH=8
    bash slurm/submit.sh transfer01 pilot 1

Confirm READY and 16 planned jobs. Then submit once.

    SUBMIT=1 bash slurm/submit.sh transfer01 pilot 1

If the account quota interrupts submission after at least one accepted job, keep the same exports and run

    WAIT_FOR_SLOTS=1 bash slurm/continue.sh transfer01 pilot 1

The launcher polls every two minutes. Ctrl+C stops the launcher. Submitted jobs remain queued. It stops on failed jobs. Inspect only this tag's job IDs and logs.

    dir="$VLU_STORE/runs/transfer01"
    cat "$dir/jobs.txt"
    sacct -j "$(awk '{print $1}' "$dir/jobs.txt" | paste -sd, -)" -X -o JobID,State,Elapsed,ExitCode

For a timeout, verify the failed job in jobs.txt and check its log and prerequisites. Use bash slurm/retry.sh TAG JOBID HOURS for that stage. Retry cancelled descendants only after their inputs succeed. Reuse the checkout without edits. See IITG_SLURM.md for recovery details.

Once all evaluations succeed, generate the report.

    bash slurm/job.sh transfer01 0 report all 1
    "$MAIN_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["transfer"])' "$dir/s0/results.json"

## 6. Scale only after checking timing and memory

With the same exports, preview the full run. Submit only after checking pilot logs, numerical audits and the E5C extra evaluations.

    bash slurm/submit.sh transferfull01 full 3
    SUBMIT=1 bash slurm/submit.sh transferfull01 full 3

Use the same continue command with transferfull01 full 3 if quota intervenes. After completion run

    for seed in 0 1 2; do bash slurm/job.sh transferfull01 "$seed" report all 50; done

Compare each seed's results.json separately, then average paired gains across seeds. Report the spread across seeds. Resets within a seed share a fitted model.

| Allocation | Jobs | Requested time per job |
| --- | --- | --- |
| Calibration, gpu_small 24 GB | 1 per launch | 1 h |
| Cache, gpu_large 96 GB | 1 per seed | 3 h |
| Fit, gpu_small 24 GB | 7 per seed | 1 h E0, 4 h E3, 5 h each remaining |
| Evaluate, gpu_large 96 GB | 7 per seed | 3 h each except 12 h E5C |

The pilot requests at most 31 small and 33 large slice-hours. Three full seeds request 91 small and 99 large slice-hours across 46 jobs. These sums are requested limits, excluding retries and queueing. Actual runtime is unmeasured. All requests fit the 24/48-hour partition limits. Up to 180 pilot or 9,000 full rollouts per seed plus 20 calibration rollouts per launch. Estimate evaluation time from measured seconds per rollout, allowing for up to 3,000 E5C rollouts per full seed. If needed, extend with a retry within the 48-hour cap. Existing rollout files are skipped.

This study uses the original LIBERO Goal split and projection architecture. A separate LIBERO-90 development split, architecture selection, stratified flow draws and a LoRA/NPO-RT comparator remain follow-up experiments. Keep A–E out of representation and hyperparameter selection.
