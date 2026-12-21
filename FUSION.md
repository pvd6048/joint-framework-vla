# Offline comparison of GR00T representations

Launch from the IITG login shell in the existing clone.

```bash
cd ~/VLA/pranav-joint &&
git fetch origin research/fusion-h2-h3-h5 &&
export FUSION_REV=$(git rev-parse FETCH_HEAD) &&
git show "$FUSION_REV:slurm/fusion.sh" | bash
```

Three independent jobs request one 24 GB slice each, 6 CPUs, 40 GiB host RAM and a two-hour limit per job. H5 fits four projections sequentially within its allocation. Slurm may serialize jobs based on availability and account limits. Each small job uses one billing unit. A four-unit fine-tune cannot overlap them under the shared four-unit cap. The launcher never changes existing jobs or the checkout. Repeat the block with the same revision to resume partial submissions. Each job runs a git archive in a temporary directory. The launcher uses flock on Linux and skips active names and completed groups.

## Design

Use the saved auxiliary LoRA, H0 decoder cache from aux-3b074e99b2/adapted and H1 normalized features from compare-07e1fe6531/multi. Preserve both directories. H3 needs space for an additional copy of H1 features. The code checks matching manifests, adapter digest, feature dimensions and per-task uncorrected losses. It assumes four equal-width DiT blocks in order 12, 26, 28, 31.

* H2 learns five global softmax weights on separate linear projections into 512 channels, including the normalized decoder. GELU and a shared linear layer produce 256 features. Weights alone cannot identify causal importance because map scales can change.
* H3 uses the frozen H0 projection on raw decoder features. Four signed tanh gates conditioned on that decoder multiply independent linear maps of normalized intermediate features. Gates start at zero. The job checks identical frames, demo IDs and residual targets before combining caches, then verifies exact initial H0 parity on a sample. H3 inherits the H0 training budget in addition to its new steps.
* H5-12, H5-26, H5-28 and H5-31 each train the original two-layer projector on one normalized block. H0 is the raw decoder reference.

Each fit uses seed 0, 1,000 F–J E5 episodes, 256 rows per group, learning rate 0.0003 and beta 0.1. A–E use the original 20 training and four evaluation demonstrations per goal. Only the ridge head changes downstream. Lambda is 1. Each fit compares the incremental solution to a fresh solve at all five stream stages. Numerical agreement checks ridge deletion only.

## Read results

```bash
source slurm/env.sh
study="$VLU_STORE/runs/fusion-${FUSION_REV:0:10}"
cat "$study/jobs.txt"
sacct -X -j "$(awk '{print $2}' "$study/jobs.txt" | paste -sd, -),23572" --format=JobID,JobName%20,State,Elapsed,ExitCode
while read -r group id; do tail -4 "$group-$id.log"; done < "$study/jobs.txt"
find "$study" -name summary.json -print -exec cat {} \;
```

Lower macro ridge loss is better. Compare against H0 at 7.61028 and H1 at 7.95591, with shared uncorrected loss 8.13598. Inspect each arm's E5/heldout.json and E5/audit.json. H3 gate norms describe parameters, not average gate activity. This is exploratory model selection on previously used data. Confirm selected variants on fresh demonstrations and matched simulator starts before drawing behavioral conclusions. These jobs run no simulator episodes.
