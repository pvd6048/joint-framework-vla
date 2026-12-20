# Replay the middle drawer task

This diagnostic uses calibration04 and acquisition01 read-only. It runs two new simulations with the calibration reset 0, seed 6500 and the existing eight-command execution loop. Frozen GR00T runs first without a hook. The second policy uses the E5 projection and n20-A shared ridge weights. We check the projection digest, model metadata and action layout. The expert column is the first held-out A demonstration, recorded separately. Dataset preprocessing removes no-ops, so compare the order of actions and contact, not frame timing against the expert.

From the existing cluster checkout run

    cd ~/VLA/pranav-joint
    git fetch origin research/drawer-replay &&
    export DRAWER_REV=$(git rev-parse FETCH_HEAD) &&
    git show "${DRAWER_REV}:slurm/drawer.sbatch" | sbatch

This job requests one 24 GB MIG slice for up to 45 minutes and runs in a temporary source directory. Inspect drawer-JOBID.log for RECORDED, RESET CHECK and REPLAY COMPLETE. Look in /scratch/ayon.borthakur/VLA/pranav-joint/runs/drawer-JOBID/ for the results.

- comparison.mp4 shows scene and wrist views in three columns at 20 frames per second. A shorter clip holds its last frame and displays ended.
- policies.mp4 omits the expert. frozen.mp4 and n20.mp4 show the individual policies.
- summary.json records the initial image and state equality checks, outcomes and correction call count. If the initial checks differ, inspect the first frames before attributing trajectory differences to the head.
- frozen.json and n20.json contain stepwise state, pre-wrapper commands and slide joint positions when available. Frame zero is the settled observation. The command on row t produced the observation on that row. Gripper command is before simulator sign conversion.

Review whether the hand moves toward the correct drawer, reaches the handle, closes, maintains contact and pulls. Check whether the drawer translates. A single replay can suggest a failure mechanism but cannot estimate a success rate.

For transfer through knowhere, replace JOBID with the actual numeric ID. Run from a knowhere shell

    scp -r ayon.borthakur@gpu.iitg.ac.in:/scratch/ayon.borthakur/VLA/pranav-joint/runs/drawer-JOBID ~/

Then from the Mac on the IITG network

    scp -r pranav@172.16.6.118:drawer-JOBID ~/Downloads/
    open ~/Downloads/drawer-JOBID/comparison.mp4
