# Joint Framework VLA — a removable GR00T correction

For the seven-arm study, isolated B1 baseline and paired transfer curves, see [TRANSFER.md](TRANSFER.md). Use a separate checkout and a fresh tag.

Start with this guide. [IITG_SLURM.md](IITG_SLURM.md) covers transfer, setup, submissions, restart and interpretation. [METHOD.md](METHOD.md) walks through the computation. [VALIDATION.md](VALIDATION.md) separates CPU evidence from untested cluster work.

## 1. Understand the smallest example

From this directory run `python3 01_velocity_correction.py`. A target of 0.80 minus a frozen velocity of 0.55 gives a correction of 0.25. The example uses supplied weights. The experiment computes them from demonstrations.

## 2. Run everything that needs no robot assets

Use Python 3.12 on the Mac. The commands below create a fresh CPU environment. Use a new output directory for each synthetic run.

    cd "$HOME/Documents/Joint Framework VLA"
    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-cpu.txt
    python -m unittest discover -s tests -v
    python -m joint.run toy smoke1 --steps 10
    cat smoke1/E5/audit.json
    python -m joint.delete smoke1/E5 smoke1/export_without_D D

If python3.12 is unavailable, the Mac used for validation has a Python 3.12 executable at ~/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3. Use that path in the environment creation command. Do not use this CPU installation for cluster training.

The synthetic run creates ten random datasets, trains three projections plus a fixed control and evaluates the five ridge fits per arm. Use --steps 1000 for the longer numerical test. The export example removes D from the final active A,C,D records. The original research artifacts stay intact. The new head should contain A,C.

## 3. Follow a sample through the source

1. joint/prepare.py derives independent normalization statistics using the first half of each F–J goal's demonstrations.
2. joint/groot.py loads the unmodified checkpoint, checks the zero correction and caches per-token inputs and targets.
3. joint/mathops.py implements projection, saliency, the differentiable Cholesky solves and the outer loss.
4. joint/run.py orchestrates matched practice episodes, freezing, the downstream task stream and independent audits.
5. joint/delete.py exports a new head from saved active records without loading demonstrations.
6. joint/evaluate.py applies each head at every flow step. joint/sim.py runs the LIBERO Python client on the same compute node.
7. joint/report.py reads completed rollouts and computes per-seed contrasts. tests/ contains executable examples.

## 4. Run the actual study

Follow IITG_SLURM.md. Neither setup nor Slurm submission happens when importing the training library. The prepare and simulation modules are executable stage entry points. The study requires the GR00T checkpoint, LIBERO and Linux GPU dependencies. No real rollout outcomes ship with this project.

## Provenance

The vlu/ compatibility modules and setup scripts were adapted from the local VLA Unlearning project at 5193e50ba15e152a5efaea19c1931532b7304259. They supply the task map, LeRobot sample conversion, processor, frozen model loader, policy wrapper, two-environment setup and reset protocol. Use the joint entry points above, not the old standalone node commands. The original folder is unchanged. The NVIDIA repository, weights, LIBERO assets and training data are separate downloads under their upstream terms.
