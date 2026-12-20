# Validation record

## Auxiliary adaptation branch

36 CPU tests passed with python -m unittest discover -s tests -v. The suite includes synthetic LoRA updates and reload, optimizer checkpoint restore, a mock F–J simulator schedule, validation thresholds, saved split checks, adapter selection, mock expert commands and five ridge audits. Bash syntax and Ruff E9/F checks passed. GPU smoke, the extension on GR00T, adapter-only task success and the expert action replay need IITG verification on this revision.

The earlier cluster runs reported zero successes in 20 E5 and 20 frozen checkpoint/task evaluations. Each policy used five distinct task/reset pairs. The 20 acquisition trials across four demo budgets also failed. These runs predate the auxiliary adapter.

## Historical seven-test CPU run

Mac CPU, Python 3.12, PyTorch 2.7.1. The latest torch wheel tried first aborted on this Mac, so use the pinned CPU version. No cluster connection or job submission was performed.

Seven local unittest cases checked deletion, re-addition, duplicate and empty records, the numerical meta-objective and finite differences, whole-demo splits, mock decoder masking and parity, incomplete and matched rollout reporting, four-arm fitting and reload, and the one- and three-seed scheduling plans. Bash syntax and Python compilation were checked separately. A standalone export removing D from E5 also ran locally.

The synthetic data use 12 features and 3 outputs with a common random linear map plus noise. The 256-dimensional projection ran 1,000 episodes for E3/E5/E6. E0 stayed fixed. The maximum discrepancies against independent retained fits across the five checkpoints were as follows.

| Arm | Relative coefficient norm | Mean squared vector drift |
| --- | --- | --- |
| E0 | 8.65e-14 | 1.37e-28 |
| E3 | 2.53e-13 | 3.47e-28 |
| E5 | 9.93e-13 | 1.52e-27 |
| E6 | 7.74e-13 | 9.07e-28 |

These rounded-up values describe numerical agreement only. The synthetic study does not measure robotic skill or establish that E5 outperforms E6. The actual cluster setup, BF16 forward path, normalization generation, EGL, ZMQ, GR00T parity, runtime, memory and LIBERO success rates remain unverified. The pilot is the first real integration test.
