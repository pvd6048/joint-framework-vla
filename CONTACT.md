# Middle drawer contact replay

This separate job uses the prior drawer-23527 recordings. It runs the commands through LIBERO's original action wrapper with reset 0, the recorded seed and the same settling sequence. No weights or training files change. The 24 GB allocation uses the established gpu_small queue and renderer setup. The replay itself runs in the simulator environment without GR00T inference.

    cd ~/VLA/pranav-joint
    git fetch origin research/drawer-contact &&
    export CONTACT_REV=$(git rev-parse FETCH_HEAD) &&
    git show "${CONTACT_REV}:slurm/contact.sbatch" | sbatch

Read contact-JOBID.log and runs/contact-JOBID/{frozen,n20}.json in the experiment store. The JSON contains one row per control step plus solver samples at every physics step. CONTACT COMPLETE indicates successful execution. First check matched_within_1mm and the separate maximum deviations in hand XYZ, finger coordinates and middle slide position. The 1 mm tolerance is an engineering check. If exceeded, treat contacts as belonging to a different replay. Even a close replay cannot establish original contact forces exactly.

- nearest_midpoint_mm measures the distance between the midpoint of the two pads and the center of the bar. min_signed_pad_gap_mm gives each pad's minimum surface distance to the bar or its supports when supported by MuJoCo. Negative gaps indicate penetration. The two minima can occur at different times.
- finger_steps counts distinct commands during which a finger registers positive normal force against the middle handle or supports. close_on_contact_steps counts those with raw gripper command below 0.5. bilateral_substeps counts simultaneous positive forces on both fingers. Multiply by dt for total seconds. Examine consecutive samples and drawer movement before inferring a grasp.
- peak_normal_N_by_finger sums the positive normal magnitudes on each finger per substep and takes its peak. peak_point_N gives individual contact-point peaks grouped by cabinet body, part and contacting geometry. Other parts include the drawer front and neighboring drawers. These are simulator forces.
- In the pinned LIBERO cabinet, qpos below -140 mm defines opening. A positive displacement is inward. Geometry identifiers are matched to the three collision boxes from the pinned wooden_cabinet.xml, with explicit failure if identification fails.

Use the previous outcome and recorded commands as the reference. This diagnostic does not test a modified controller. To test a new grip rule, rerun the closed-loop policy so future commands respond to the changed scene.
