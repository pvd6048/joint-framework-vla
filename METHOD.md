# From observations to deletion

## 1. Freeze the robot and separate the data

The ten LIBERO-Goal commands are ordered in vlu/tasks.py. A opens the middle drawer, B puts a bowl on the stove, C puts a wine bottle on the cabinet, D opens the top drawer and puts the bowl inside, and E puts a bowl on the cabinet. F–J are plate forward, cheese in bowl, stove on, bowl on plate and bottle on rack. Only F–J train the projection. This split is a proposed implementation choice.

Setup creates the original loader metadata first. joint.prepare copies metadata into runtime/joint_data, links the underlying data and videos, discards copied normalization files in that new view, and filters the pinned statistics routines to auxiliary support episodes. READY lists the original episode IDs. All real jobs use this view. Keep it immutable. Do not train with the original ten-goal normalization if claiming downstream independence. In a full run the first half of complete demonstrations per auxiliary goal supplies support, with the remainder reserved as queries. The tiny pilot subsamples frames before partitioning and serves only as a wiring check.

## 2. Form a supervised residual

    image + language + state + noisy chunk x_t + time t
                          ↓
                frozen GR00T transformer
                          ↓
             decoder input h per action token
                  /                   \
         base decoder v₀         z = Pψ(h)
                  \                   /
                    v = v₀ + zᵀW
                          ↓
         integrate, recompute h, decode and execute

The pinned flow path is x_t = (1−t)ε + ta, so u = a−ε. A demonstration yields y = u−v₀. The signed target cannot be recovered by square-rooting the loss. Instead the decoder hook exposes a detached float32 prediction as a gradient leaf. For valid entries the returned unreduced loss is (v₀−u)². Differentiate the sum only with respect to that leaf and multiply by −1/2. This recovers y while leaving the backbone frozen. The code checks y² against the reported loss, validates seven contiguous coordinates and excludes the leading non-action tokens. A different action layout needs an explicit change.

The LIBERO horizon L counts valid steps. GR00T may generate a longer action block of length H. The loaded processor pads on the right to H and the mask must select exactly the first L steps and seven coordinates. If the decoder has N tokens including context, cache and correct only rows [N − H, N − H + L). Keep the remaining decoder output unchanged. The cache records both lengths and evaluation checks them against the loaded model. Use a fresh tag after changing this layout.

With batch B, horizon L and decoder width m, hidden states have shape B × L × m. Flattening yields BL rows. The stored training cache contains h, y, demo IDs and sampled frame identifiers. Each frame has one noise draw. At inference every flow step recomputes h. The projection is Linear(m,512), GELU, Linear(512,256). Seven outputs give W shape 256 × 7. The action solver, inverse normalization and simulator interface remain with GR00T and the existing policy wrapper. The initial parity check uses identical noise for base and zero-weight inference.

## 3. Solve the shared head

    S_k = X_kᵀX_k            T_k = X_kᵀY_k
    minimize  Σ_k ‖X_kW − Y_k‖²_F + λ‖W‖²_F
    (λI + Σ_k S_k)W = Σ_k T_k

X contains projected feature rows, Y contains correction targets. Differentiating the objective gives the last equation. Positive λ makes its matrix positive definite. Add λ once and use Cholesky in float64. The objective sums support errors, so changing row counts changes the effective regularization. No per-goal weights are added or subtracted.

For rows [1,0], [0,1], [1,1] and targets 1,4,3 with λ=1, the full system uses [[3,1],[1,3]] and [4,7]ᵀ. The answer is [0.625,2.125]ᵀ. Removing the second goal leaves [[3,1],[1,2]] and [4,3]ᵀ, giving [1,1]ᵀ. Run tests/test_method.py through unittest discovery to reproduce this.

## 4. Teach the projection to survive omissions

Each step selects three distinct auxiliary tasks and rotates the omitted position. Sample 256 support and 256 query tokens per goal with replacement from disjoint demonstration groups. E3, E5 and E6 share the same episode seeds. Compute W_F on all support tasks, W_R on the two retained tasks.

For each feature j, average |z_j × 2[(zᵀW_F−y)W_Fᵀ]_j| over support rows of each goal. Divide omitted saliency by omitted plus mean retained saliency plus 1e−12. E5 hides up to 64 high-ratio coordinates with omitted saliency above 1e−8. E6 samples uniformly without replacement using a dedicated generator and the eligible count on its own representation. E3 hides none. The mask is detached. Apply it only on queries. No third head is fitted.

    F = Z W_F       R = Z_R W_R       M = (Z_R ⊙ keep) W_R
    J = L_full + α [(1−γ)L_ret + γL_mask] + βL_shift

Each loss averages squared vector norms over rows. Full uses every query. Retained and masked use retained targets. Shift compares the retained rows of F against R on identical inputs. α=1, β=0.1. γ=0 for E3 and 0.5 for E5/E6. E0 skips practice. The logged gap is the masked increase in full-head error on the omitted task minus the mean increase on retained tasks. A large gap by itself cannot establish robot competence.

Backpropagate through queries AND both solves. For KW=H, differentiating gives K dW = dH−(dK)W. PyTorch handles this through the Cholesky operations. Clip projection gradient norm to 1, then apply AdamW at 0.0003 with its default weight decay. Episode heads are temporary. The numerical teaching test uses a different two-dimensional linear projection, hides one of two coordinates and takes a single SGD step of 0.05. Its J falls from 2.188737 to 1.845610 while shift rises, illustrating the trade-off.

## 5. Downstream stream and correctness

Freeze P before fitting A–E. The five active sets are ABC, AC, ACD, ACDE, ACD. Delete B and E by subtracting their records from both totals and solving again. At every checkpoint independently reproject the active examples, recompute both products without the ledger and use a general linear solve. Fail on relative coefficient error ≥ 1e−6 or mean squared vector discrepancy ≥ 1e−8 on the first up to 512 rows of any seen task. These are numerical probes, not validation accuracy.

Matching the reference requires the same base, projection, preprocessing, λ, row weights and retained draws, independent of deleted examples. The proof applies to the fitted head. Pretrained skills can persist. Retaining original rows, earlier heads and checkpoints for research audits means this experiment does not perform physical data erasure. A real deletion process must separately retire affected caches, checkpoints and backups. The standalone export never modifies its source.

## 6. Interpreting the real evaluation

Test 3, 3, 4, 5 and 5 commands in sequence, including prior omissions. At 50 reset IDs each this yields 1,000 rollouts per arm. Flow sampling is reseeded by training seed, task and reset. Success is the simulator flag. Retained damage is success before deletion minus success after, so positive means damage. The report includes mean and largest drops, B rebound, change on A/C after adding D, and E5 minus each control's mean damage. A negative contrast favors E5 if initial competence is comparable. Compare E5 with E3 for the extra term and E6 for saliency versus random masking. Preserve all seeds. Do not use training fit_error or the small pilot to claim a benefit.
