# Acquisition with more demonstrations

Does more downstream support help a fixed E5 projection? This is a diagnostic using calibration04. Keep the original policy, normalization, five-step projection, correction strength 1 and ridge penalty fixed. Only the ridge head is refitted. The penalty is fixed in the summed objective, so its effective weight relative to the data shrinks as row count increases.

### Submit on IITG

Run from the login node in the existing repository. No checkout change or second model download is required. The job extracts the selected revision into a private temporary directory, uses the existing environments and writes a separate scratch directory. The original calibration and frozen baseline can keep running.

    cd ~/VLA/pranav-joint
    git fetch origin research/acquisition-curve &&
    export ACQ_REV=$(git rev-parse FETCH_HEAD) &&
    git show "${ACQ_REV}:slurm/acquisition.sbatch" | sbatch

One gpu_small 24 GB slice, 6 CPUs, 32 GB RAM, six-hour wall limit. The limit is a request. Runtime depends on feature throughput and episode duration. The 20 rollouts alone would take roughly 47 minutes at calibration speed. One job handles all tasks. There is no dependency on the frozen job. Check the log using the job ID printed by sbatch.

    tail -f acquire-JOBID.log
    sacct -X -j JOBID -o JobID,State,Elapsed,ExitCode

For a timeout, resubmit the same revision after the first job terminates. Use the hash printed in the initial log as ACQ_REV. A lock prevents simultaneous writers. Completed demonstration records, the completed head bank and individual rollout files are reused. If inputs change, the job refuses to mix incompatible records.

### Method

1. Confirm the calibration metadata, projection hash and action layout. Use the four eligible task-local demo IDs absent from the eight sampled calibration frames with lowest IDs. These overlap the previous diagnostic probes, so reserve them for development only.
2. Randomly order the remaining IDs per task with fixed seeds. The first 1, 5, 10 and 20 IDs form nested support sets. This includes all valid contiguous 16-step windows from each demo. Overlapping windows contribute correlated rows. A long demo contributes more rows.
3. Run frozen GR00T once per window with one flow sample, batch size two. Save each support demo's projected Gram and cross-product matrices, plus held-out features and targets. Each CACHED line represents one demo. Expect 120 such files across five tasks. No auxiliary retraining occurs.
4. Sum statistics and solve the same regularized system for ABC, ACD and ACDE at each budget. A, B and C use ABC, D uses ACD after deletion of B, and E uses ACDE. Measure held-out squared velocity residual summed over seven coordinates, averaged over rows within each demonstration, then equally across demonstrations and tasks. Compare frozen (zero correction), the original eight-frame E5 head, and each new fit on exactly the same rows.
5. Run one LIBERO reset per acquisition task per budget, with matched initial state 0 and the calibration noise seeds. Each fit uses the same correction at all four integration steps. The new job performs 20 rollouts. Missing previous baseline files remain null. One reset per task is a smoke test, with no reliable success-rate inference.

### Read results

    source slurm/env.sh
    cd "$VLU_STORE/runs/acquisition01"
    cat errors.json
    cat paired.json

HELDOUT appears before simulation. Smaller values indicate better prediction on demonstrations. PAIRED lists success and steps. If velocity error falls while all goals still fail, inspect closed-loop trajectories before scaling. If neither metric improves, evaluate whether the representation or base policy needs adaptation. This study cannot identify that cause by itself. Use independent tasks and additional resets for confirmation.
