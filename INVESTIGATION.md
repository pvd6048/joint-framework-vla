# Calibration04 investigation

From the original cluster checkout at commit 4d856d7, fetch the diagnostic commit without switching branches. Pass its exact hash to the job. Only the scheduler log is written. The script expects the current calibration04 cache and E5 fit, plus optional frozen and E5 rollout files.

    cd ~/VLA/pranav-joint
    git fetch origin research/calibration-diagnostics
    export PROBE_REV=$(git rev-parse FETCH_HEAD)
    git show "${PROBE_REV}:slurm/probe.sbatch" | sbatch


CACHE reports the fitted velocity error and then a row-weighted leave-one-demonstration-out score for each scale. Lower is better. The unit of exclusion is an entire demonstration ID, including every token of each sampled chunk. Other active goals remain in the fit. No E5 projection updates occur. ROLLOUT prints available matched outcomes at acquisition.

PROBE reports the maximum absolute difference between raw and decoded expert actions. Check clipping and normalization if appreciable. The four rho values are the ratio of mean correction norm to mean frozen velocity norm on the same uncorrected trajectory, one per integration step. Their magnitude alone does not determine whether an update helps.

ACTION compares four scales (0, 0.1, 0.5, 1), each integrated independently from the same noise, on four new demonstration IDs per goal. The comparison uses one chunk per demo and the first eight commands. Arm error averages absolute differences across the six non-gripper components in dataset units. Gripper disagreement compares command signs after thresholding at 0.5. This is an open-loop check. It cannot establish simulator success, camera alignment in the simulator, or statistical significance. Keep these probes separate from confirmatory evaluation. No benchmark hyperparameters should be selected on A–E.
