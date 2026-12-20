# Matched layer probes for auxiliary LoRA

Run from the cluster checkout. Keep the training branch and AUX_REV as they are.

```bash
cd ~/VLA/pranav-joint
git fetch origin diagnostics/lora-layers &&
export LAYER_REV=$(git rev-parse FETCH_HEAD) &&
git show "$LAYER_REV:slurm/layers.sbatch" | sbatch
```

The batch process extracts the diagnostic revision to temporary storage. It checks the saved 1,000-step adapter from aux-3b074e99b2/train/lora and reads acquisition01 demo splits. The source jobs may keep running. A separate 24 GB slice is requested for up to one hour. Account limits, shared CPU and storage traffic still apply. The log is layers-JOBID.log. Results live under $VLU_STORE/runs/layers-JOBID.

For each task we select 64 held-out chunks, using validation demos on F–J and the acquisition test demos on A–E. The model is in evaluation mode with gradients off. For each batch we reset the flow seed and compare LoRA scaled to zero with its trained scale. We repeat with the next instruction within the same five-task group. State tokens and right padding are excluded from action measurements. This is an offline diagnostic with no ridge correction. These A–E results are exploratory if used to select future layers.

- source.json records revision, adapter hash and action layout. Each task JSON includes sampled rows, replacement task, scores and layer measurements.
- layers.csv contains one row per task and observation point. Relative shift is the Frobenius norm of the paired difference divided by the base norm. CKA distance is one minus centered linear CKA across frames, blank for degenerate features. Pooled image and non-image representations in the frozen backbone and VL norm should remain close to unchanged. The 32 DiT rows also give the average attention update norm divided by input norm over valid action tokens. Decoder input is pooled. Velocity uses all valid coordinates.
- summary.json compares mean squared error per valid action coordinate and RMS velocity change under an instruction swap. Different frame selection and noise preclude direct comparisons with validation.json. Changes in attention or CKA do not establish causal importance or rollout competence.

Run python -m unittest discover -s tests -p test_layers.py locally with PyTorch for synthetic checks.
