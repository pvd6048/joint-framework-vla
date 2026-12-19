# Lesson log

## Lesson 1 — scalar velocity correction (2026-12-18)

- Ran: `python3 01_velocity_correction.py` (Python 3.11.5, local, no packages)
- Result: all 3 asserts passed, exit code 0. Printed x_t = 0.100, u = 0.800, v₀ = 0.550,
  y = 0.250, zᵀW = 0.250, v = 0.800, x_next = 0.300.
- Not yet done: nothing fitted; W was chosen by hand.
- Open question to the learner: what changes if W = 0?
- Next: Lesson 2 — build X, Y from three toy goals, fit W by a float64 linear solve.
