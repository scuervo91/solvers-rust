# solvers-rust — pensum (indefinite)

Goal: become **prolific in Rust** while learning **numerical methods** (Chapra) and shipping **petroleum / process engineering CLIs**.

Rhythm: **3 sessions / week**, ~60–90 min each. Never skip the Rust day for “just theory.”

| Day | Name | Focus |
| --- | --- | --- |
| **A** | Chapra lab | Read 1 section → implement or harden a solver in this crate |
| **B** | Rust craft | Same code: ownership, traits, errors, tests, benches, API shape |
| **C** | Domain CLI | Apply solvers to a real workflow (material balance, flash, decline, …) |

Mark progress in `PROGRESS.md` (one line per session).

---

## How each session works (always)

1. **Pick** the next unchecked item in the current Phase below.
2. **Write** failing tests first (Chapra textbook numbers / handmade balances).
3. **Implement** until `cargo test` is green.
4. **Log** in `PROGRESS.md`: date · day A/B/C · what shipped · Chapra § · Rust concept.
5. **Stop** when the checkbox is done — don’t binge three phases in one night.

---

## Phase 0 — Foundations (finish if incomplete) ✅ mostly done

- [x] Root-finding library skeleton (`RootResult`, errors, convergence)
- [x] Bracketing: bisection, false position, modified false position
- [x] Open: Newton–Raphson, secant, modified secant, fixed point
- [x] Polynomials helper
- [ ] Day B: unify public API (`solve_root` trait or enum of methods)
- [ ] Day B: property tests + Chapra example table as `tests/fixtures/`
- [ ] Day C: tiny CLI `solvers roots --method newton --expr ...` (or stdin JSON)

---

## Phase 1 — Linear systems (Chapra: linear algebraic equations)

> **Classical dense/direct + stationary iterative methods — Chapra & Canale** (*Numerical Methods for Engineers*, Chapters 9–11; 8th ed. section numbers below).  
> This phase lives in `src/linear/` and covers textbook dense / banded / classical iterative solvers.  
> **Do not** put Krylov methods, CSR, SpMV, sparse LU, Multigrid, or ILU here — those belong to **Phase ∞** (`src/sparse/`, Yousef Saad / reservoir PDE track).

**A — Chapra (Ch. 9–11):** classical dense/direct linear algebra + stationary iterative.

Order after Gauss / **Doolittle** / **Crout** (dense LU variants) — structured & direct solvers next:

| Method | Role / complexity | Typical module |
| --- | --- | --- |
| **Gaussian elimination** | General dense `A x = b` — naive, **partial pivoting**, **scaled partial pivoting** | `src/linear/gauss.rs` (or similar) |
| **Dense LU (Doolittle / Crout) with partial pivoting** | Factor `PA = LU` once; reuse for multiple RHS / determinants; **default fallback** when no specialized structure matches | `src/linear/lu.rs` |
| **Thomas algorithm** (tridiagonal, Chapra §11.1.1) | **`kl = 1`, `ku = 1`** special case of banded LU; **O(n)** time/memory; **no pivoting** — requires **diagonal dominance**; unlocks **Cubic Splines** (§18.6.3) and **1D finite differences** | `src/linear/thomas.rs` |
| **Banded LU with partial pivoting** | Narrow-band coupled systems (`kl` subdiagonals / `ku` superdiagonals — e.g. splines, 1D FD); **O(n · kl · (kl + ku))** time/memory; safe pivoting on the band | `src/linear/banded.rs` |
| **Cholesky** (`A = L Lᵀ`, Chapra §11.1.2) | **Half** the cost/storage of LU; **no pivoting**; requires **SPD** (normal equations, SPD RBFs, FEM stiffness, …) | `src/linear/cholesky.rs` |
| **Matrix inverse & condition number via PLU** (Chapra §10.2–10.3) | Reuse `plu_factor` / `plu_solve` to form `A⁻¹` (solve for identity columns) and diagnose **ill-conditioned** systems (`κ(A)`) | `src/linear/lu.rs` (or `condition.rs`) |
| **Jacobi / Gauss–Seidel / SOR** | Classical **stationary** iterative methods (Chapra); SOR = Successive Over-Relaxation; dense textbook form — not sparse Krylov | `src/linear/iterative.rs` (or similar) |

Also: norms (Chapra) feeding the condition-number path above.

**B — Rust:** `ndarray` layouts, `Result` for singular / non-SPD / non-diagonally-dominant / non-banded matrices, `thiserror` variants, generics over `f64` first then trait `Float` later.

**C — Domain:** **steady material balance** as `A x = b` (species × units).

### Automatic matrix-structure detection & dispatch

Planned component: `src/linear/dispatch.rs` (or a unified `solve` facade) that **inspects** `A` and **dispatches** to the right specialized solver:

| Detected structure | Solver |
| --- | --- |
| Tridiagonal (`kl = 1`, `ku = 1`) + diagonal dominance | Thomas (`thomas.rs`) |
| Banded (`kl`, `ku` known / detected) | Banded LU with partial pivoting (`banded.rs`) |
| Symmetric **positive-definite** | Cholesky (`cholesky.rs`) |
| Sparse / large (Phase ∞) | Sparse direct or Krylov via `src/sparse/` (see Phase ∞) |
| Dense iterative preference (Chapra) | Jacobi / Gauss–Seidel / SOR |
| **No specialized match** | **Fallback: dense LU with partial pivoting** (`lu.rs`) |

Inspection cues (plan-level): density / sparsity pattern, bandwidth `kl`/`ku`, symmetry, diagonal dominance, and (cheap) positive-definiteness hints (e.g. user flag / failed Cholesky → fall through). The facade reports which method was chosen (CLI / logs). Expose `plu_factor` / `plu_solve` so inverse & `κ(A)` reuse the same factorization.

Deliverable crate path:

```text
src/linear/              # Classical dense/direct + stationary iterative (Chapra & Canale, Ch. 9–11)
  gauss.rs               # Gaussian elimination: naive, partial, scaled partial pivoting
  lu.rs                  # Dense LU (Doolittle/Crout) with partial pivoting; plu_factor / plu_solve
  condition.rs           # optional: A⁻¹ + κ(A) via PLU (Chapra §10.2–10.3)
  cholesky.rs            # Cholesky A = L Lᵀ (SPD; half cost/storage of LU)
  banded.rs              # Banded LU with partial pivoting (kl, ku); O(n·kl·(kl+ku))
  thomas.rs              # Thomas tridiagonal = kl=1, ku=1; O(n); unlocks splines / 1D FD
  iterative.rs           # Jacobi / Gauss–Seidel / SOR (classical stationary iterative)
  dispatch.rs            # Structure detection + automatic solver dispatch (→ LU fallback)
bins/mbcli or src/bin/mb.rs
examples/material_balance_mixer.rs
```

CLI sketch (build toward this):

```bash
cargo run --bin mb -- solve --file cases/mixer_two_stream.json
# → component flows out, closure error, method used (dispatch-selected)
```

Case JSON: feeds, specs, unknowns tagged; build `A,b` in Rust; solve; report.

**Done when:** dense LU (partial pivoting) + Thomas + banded LU + Cholesky (SPD) + PLU-based condition path + one classical iterative (Jacobi/GS/SOR) + dispatch fallback path + 2 textbook tests + 1 mixer/separator MB case via CLI.

---

## Phase 2 — Nonlinear systems & recycling (Chapra: nonlinear eqs)

**A:** Newton for systems, Jacobian (analytic + finite difference), successive substitution / Wegstein (process engineering classic).

**B:** Traits `NonlinearSystem { fn residual(&self, x) -> Array1; fn jacobian(...) }`, lifetimes on borrowed specs, avoid clones in hot loops.

**C:** **Recycle material balance** (tear stream + Wegstein/Newton). CLI: `mb recycle --file cases/flash_recycle.json`.

**Done when:** tear-stream example converges; CLI prints iteration history (optional `--trace`).

---

## Phase 3 — Curve fit & data (Chapra: least squares / interpolation)

**A:** Linear regression, polynomial fit, spline or Lagrange (pick one), linearization for exponential/power models.

**B:** Polars for CSV in → `ndarray` for math → tidy report struct; feature-gate heavy deps.

**C:** **Decline curve / production fit** CLI: `fit decline --csv wells.csv --model arps` (exp or hyperbolic simplified).

**Done when:** fit + R² / residuals exported; one real-looking synthetic CSV in `cases/`.

---

## Phase 4 — Integration & ODEs (Chapra: numerical integration, IVPs)

**A:** Trapezoid, Simpson, Romberg; Euler, Heun, RK4; stiff taste (qualitative only).

**B:** Iterator-style integrators, `step()` API, criterion benches for RK4 vs Euler.

**C:** **Tank / accumulator material balance dynamic**: `d(VC)/dt = in − out`. CLI: `mb tank --file cases/tank.yaml --t-end 10 --dt 0.1` → CSV time series.

**Done when:** RK4 tank matches analytic exponential washout case within tol.

---

## Phase 5 — Optimization & VLE lite (Chapra: optimization; domain stretch)

**A:** Golden section, Newton opt, gradient descent / simple Nelder–Mead.

**B:** Feature `opt`, clear separation `solvers_rust::opt` vs domain crates.

**C:** Mini **flash / bubble-T** (Raoult + ideal) as nonlinear solve — or **loss minimization** on MB reconciliation (gross error soft start).

**Done when:** one optimization + one thermo-or-recon CLI subcommand.

---

## Phase 6 — Workspace & “prolific” Rust (ongoing every 4–6 weeks)

Restructure when Phase 2–3 feel cramped:

```text
solvers-rust/           # library: roots, linear, nlin, integrate, ode, fit, opt
mb-cli/                 # material balance workflows
fit-cli/                # decline / regression
py-solvers/             # optional later: PyO3 export for dune/Python
```

Rust themes to rotate on **Day B** forever:

1. Ownership & borrowing in numeric loops  
2. Traits & dyn vs static dispatch  
3. Error design (`thiserror` / `anyhow` only in bins)  
4. Testing: unit, integration, proptest, fixtures  
5. `cargo bench` + criterion  
6. CLI: `clap` derive, exit codes, `--format json`  
7. Serde for cases  
8. Logging / tracing  
9. Feature flags & workspace crates  
10. Unsafe-free SIMD later / `rayon` for embarrassingly parallel cases  
11. Docs.rs-quality module docs  
12. PyO3 bridge (link to your Python stack)

---

## Phase ∞ — Repeat with harder Chapra + harder O&G

After Phase 5, loop:

| Cycle | Chapra depth | Domain CLI |
| --- | --- | --- |
| ∞.1 | PDE intro / finite differences | 1D diffusion / pressure diffusivity toy |
| ∞.2 | Stiff ODEs | CSTR / simple kinetics |
| ∞.3 | Sparse linear | Big MB networks + reservoir grids |
| ∞.4 | Uncertainty | Monte Carlo on MB inputs |
| ∞.5 | Parallel cases | batch CLI over `cases/*.json` |

Each cycle = ~4–6 weeks at 3 days/week.

### Phase ∞.1 / ∞.3 — Sparse solvers & reservoir-simulation PDEs (detail)

Goal: grow from dense Phase-1 linear algebra into **2D & 3D finite-difference** systems — sparse direct, stationary/splitting, and **preconditioned Krylov** — for a **1D→2D→3D pressure-diffusivity** toy (single-phase, then multiphase reservoir simulation). Do the steps **in order**; each depends on the previous.

> **Boundary — Chapra dense vs sparse / PDE**  
> | Layer | Home | Reference | Methods |  
> | --- | --- | --- | --- |  
> | **Classical dense/banded/direct + stationary (textbook)** | `src/linear/` (Phase 1) | **Chapra & Canale**, Ch. 9–11 | Gauss, Doolittle/Crout **LU (partial pivoting)**, **Thomas** (§11.1.1), **banded LU**, **Cholesky** (§11.1.2), **PLU inverse / κ(A)** (§10.2–10.3), dense **Jacobi / GS / SOR**, **dispatch** |  
> | **2D/3D sparse FD solvers** | `src/sparse/` + `src/pde/` (Phase ∞) | Chapra §11.2 / Ch. 29–30 + **Saad** | **ADI** (Thomas line sweeps), GS/SOR as **Multigrid smoothers**, **Sparse LU / Sparse Cholesky** (AMD / nested dissection), **PCG / GMRES / BiCGSTAB** + **ILU(0)/IC(0)**, **GMG/AMG**, **CPR** |  
> Do not mix these: Phase-1 LU/Cholesky/banded/Thomas are *dense or banded factorizations*; Phase-∞ Sparse LU/Cholesky are *sparse direct* with fill-reducing orderings; Phase-∞ ILU(0)/IC(0)/AMG/CPR are *preconditioners* for Krylov methods. Dense Jacobi/GS/SOR live in Phase 1; on 2D/3D grids they reappear mainly as Multigrid smoothers (or simple baselines), not as primary large-scale solvers.

> **Crank–Nicolson is a time-discretization scheme, not a linear solver.**  
> Each CN (or Implicit Euler) step *assembles* a linear system; you then solve that system with Thomas / banded LU (1D, from Phase 1), **ADI** (2D line sweeps via Thomas), sparse direct, or preconditioned Krylov (2D/3D, from `src/sparse/`). Phase-1 **dispatch** may pick the solver automatically when the assembled matrix structure is known.

#### Solver families for 2D & 3D FD (plan overview)

| Family | Methods | Notes |
| --- | --- | --- |
| **Stationary & splitting** (Chapra §11.2, Ch. 29) | Gauss–Seidel, **SOR**, **ADI** | Simple, low memory. **ADI** (Alternating Direction Implicit) sweeps 1D lines with **Thomas**. Today Jacobi / Gauss–Seidel are mainly used as **Multigrid smoothers**. |
| **Sparse direct** | Sparse LU / Sparse Cholesky + fill-reducing ordering (**AMD**, **nested dissection**) | Exact and robust for **2D** and **small 3D** grids; memory/flops scale poorly in 3D. |
| **Preconditioned Krylov** | **PCG** (SPD: diffusion, Poisson, pressure); **GMRES** / **BiCGSTAB** (nonsymmetric: advection–diffusion, multiphase flow, Newton Jacobians) | Built on CSR + SpMV. Preconditioners: **ILU(0) / IC(0)** (baseline), **GMG / AMG** (O(N) mesh-independent), **CPR** (reservoir: AMG on pressure + ILU on coupled system). |

#### Dependency chain (do not skip)

```text
CSR + SpMV
    → Sparse LU / Sparse Cholesky (+ AMD / nested dissection)   [2D / small 3D]
    → PCG (SPD)                   → Jacobi → ILU(0)/IC(0) → GMG/AMG → CPR
    → GMRES (general / nonsymmetric)                          ↗
    → BiCGSTAB (nonsymmetric)                                 ↗
Stationary / splitting on grids
    → GS / SOR (baselines / Multigrid smoothers)
    → ADI (2D: Thomas line sweeps)
FD spatial stencil (1D → 2D → 3D)
    → Explicit / Implicit Euler time steps
    → Crank–Nicolson time steps   (each step → linear solve above)
```

#### Module layout (match existing `src/<topic>/` style)

```text
src/sparse/
  csr.rs          # CsrMatrix storage
  spmv.rs         # sparse matrix–vector multiply
  sparse_lu.rs    # Sparse LU (+ fill-reducing ordering: AMD / nested dissection)
  sparse_chol.rs  # Sparse Cholesky (SPD; same ordering story)
  cg.rs           # PCG — preconditioned Conjugate Gradient (SPD)
  gmres.rs        # GMRES (general / nonsymmetric)
  bicgstab.rs     # BiCGSTAB (nonsymmetric)
  precond/
    jacobi.rs     # diagonal preconditioner
    ilu0.rs       # ILU(0) — incomplete LU, zero fill-in (baseline)
    ic0.rs        # IC(0) — incomplete Cholesky, zero fill-in (SPD baseline)
    gmg.rs        # Geometric Multigrid (optional stretch)
    amg.rs        # Algebraic Multigrid — O(N) mesh-independent convergence
    cpr.rs        # Constrained Pressure Residual (AMG on pressure + ILU on coupled)

src/pde/
  fd1d.rs         # 1D finite-difference diffusivity / pressure
  fd2d.rs         # 2D grid
  fd3d.rs         # 3D grid (after 2D works)
  adi.rs          # ADI splitting — 1D Thomas sweeps (Chapra Ch. 29)
  crank_nicolson.rs   # CN time discretization (assembles A,b per step)
  # explicit_euler.rs / implicit_euler.rs as contrast partners
```

Wire through `src/lib.rs` like `linear`, `root`, etc. Keep PDE assembly separate from solvers — the PDE module *calls* `sparse` / Phase-1 Thomas (or ADI), it does not own PCG/GMRES.

#### Checklist (ordered)

**∞.3a — Sparse foundation** *(depends on: Phase 1 dense/banded comfort — Gauss / LU / Cholesky / banded LU / Thomas in `src/linear/`)*

- [ ] **CSR** (`CsrMatrix`): row pointers, column indices, values; construct from COO or triplets; sanity checks (sorted cols optional but useful)
- [ ] **SpMV**: `y = A * x` (and optionally `Aᵀ x`); this is the kernel every iterative solver needs
- [ ] Day B: zero-copy views where possible; `Result` for dimension mismatch; benches vs dense `ndarray` matvec on a banded test matrix
- [ ] Day C: assemble a sparse incidence / network matrix from a toy MB graph (or a small 1D Laplacian)

**Done when:** SpMV matches dense matvec on a handmade sparse matrix; one criterion bench.

---

**∞.3b — Sparse direct solvers** *(depends on: CSR; Phase 1 LU / Cholesky intuition)*

- [ ] **Sparse LU** and **Sparse Cholesky** (SPD) with fill-reducing ordering — start with **AMD** or **nested dissection**
- [ ] Exact solve path for **2D** and **small 3D** grids; document that memory/flops scale poorly in 3D (motivate Krylov + precond later)
- [ ] Tests: small 2D Laplacian vs dense LU / Cholesky reference; fill / nnz growth report

**Done when:** Sparse Cholesky (or LU) matches a dense reference on a tiny 2D Poisson; one note in `PROGRESS.md` on fill vs natural ordering.

---

**∞.3c — PCG for SPD systems** *(depends on: CSR + SpMV)*

- [ ] **PCG** (preconditioned Conjugate Gradient) for SPD `A x = b` — diffusion, Poisson, single-phase **pressure** / transmissibility
- [ ] Convergence: residual norm, max iters, `thiserror` on non-convergence
- [ ] Tests: Chapra-style small SPD systems + discrete 1D/2D Laplacian (known solution)
- [ ] Day C: solve a steady single-phase pressure system on a tiny grid

**Done when:** PCG recovers the analytic solution of a 1D Poisson/Laplacian test within tol; fails loudly on a nonsymmetric `A` (or document “SPD assumed”).

---

**∞.3d — GMRES for general / nonsymmetric systems** *(depends on: CSR + SpMV; PCG optional but good practice)*

- [ ] **GMRES** for general sparse systems — especially nonsymmetric (Saad); restart (`GMRES(m)`) to bound memory
- [ ] Targets: **advection–diffusion**, multiphase flow, **Newton Jacobians**
- [ ] Same API shape as PCG (tolerance, max iters, restart length `m`, residual history optional `--trace`)
- [ ] Tests: small nonsymmetric textbook systems; contrast with PCG on an SPD case
- [ ] Day B: Arnoldi / Hessenberg storage carefully; avoid needless clones in the Krylov basis

**Done when:** GMRES (or GMRES(m)) solves a nonsymmetric test; residual drops below tol; restart behavior documented.

---

**∞.3e — BiCGSTAB for nonsymmetric systems** *(depends on: CSR + SpMV; PCG/GMRES optional but good practice)*

- [ ] **BiCGSTAB** for nonsymmetric sparse systems (e.g. multiphase with **upwind mobility / transmissibility** → nonsymmetric Jacobian / pressure matrix)
- [ ] Same API shape as PCG / GMRES (tolerance, max iters, residual history optional `--trace`)
- [ ] Tests: small nonsymmetric textbook systems; contrast with PCG (SPD) and GMRES (general) — BiCGSTAB as a low-memory nonsymmetric alternative

**Done when:** BiCGSTAB solves a nonsymmetric test that PCG cannot; residual drops below tol.

---

**∞.3f — Preconditioners** *(depends on: PCG and/or GMRES / BiCGSTAB working unpreconditioned)*

Expand from baseline incomplete factorizations up to reservoir-grade:

- [ ] **Jacobi (diagonal)** first: `M = diag(A)`; left-preconditioned PCG / GMRES / BiCGSTAB
- [ ] **ILU(0) / IC(0)** — Incomplete LU / Incomplete Cholesky, zero fill-in (**baseline** for nonsymmetric / SPD)
- [ ] **Geometric / Algebraic Multigrid (GMG / AMG)** — aim for **O(N)** mesh-independent convergence; Jacobi/GS as **smoothers**
- [ ] **CPR** (Constrained Pressure Residual) for reservoir simulation: **AMG on pressure** + **ILU on the coupled system**
- [ ] Day B: trait `Preconditioner { fn apply(&self, r, z) }` so solvers stay solver-agnostic
- [ ] Day C: same grid, compare iteration counts: none → Jacobi → ILU(0)/IC(0) → AMG → (optional) CPR

**Done when:** ILU(0)/IC(0)+PCG beats plain CG on a stretched/heterogeneous permeability toy by iteration count; AMG (or CPR sketch) documented with a bench table in docs or `PROGRESS.md`.

---

**∞.1a — PDE intro: 1D pressure diffusivity** *(depends on: Phase 4 ODEs helpful; Thomas / banded LU from Phase 1 ideal for 1D)*

- [ ] Finite-difference spatial discretization of the 1D diffusivity / pressure equation
- [ ] Time schemes as **contrasting labels** (Chapra §30.x family):
  - **Explicit Euler** — easy, conditionally stable
  - **Implicit Euler** — unconditionally stable, first-order in time
  - **Crank–Nicolson** — average of explicit & implicit; **second-order in time**, unconditionally stable (Chapra §30.4)
- [ ] Each implicit / CN step: assemble tridiagonal (1D) or banded / sparse (later 2D/3D) system → solve with **Thomas** (`kl=1,ku=1`), **banded LU**, or later sparse / Krylov
- [ ] Optional: route the assembled system through Phase-1 **dispatch** when structure is known
- [ ] Day C: CLI sketch `pde diffusivity --scheme cn --nx 50 --dt 0.1 --t-end 10` → CSV pressure vs x,t

**Done when:** CN 1D run matches a known analytic or manufactured solution better than Explicit Euler at the same Δt (order check); stability demo vs Explicit on a large Δt.

---

**∞.1b — 2D diffusivity / mini reservoir** *(depends on: ∞.1a + ∞.3a–f)*

- [ ] 2D five-point (or similar) stencil → CSR matrix per time step
- [ ] Stationary / splitting baselines: **GS / SOR**; **ADI** with Thomas line sweeps (Chapra Ch. 29)
- [ ] CN or Implicit Euler in time; linear solve via **sparse direct** (small grids) or **PCG + Jacobi/ILU(0)/AMG** (SPD pressure)
- [ ] Optional stretch: upwind transmissibility → nonsymmetric `A` → **GMRES** or **BiCGSTAB** (+ ILU / CPR later)
- [ ] Day C: tiny “well + closed boundary” pressure map; compare schemes / solvers

**Done when:** 2D CN + sparse PCG(+precond) or ADI produces a plausible pressure field; one fixture case under `cases/`.

---

**∞.1c — 3D stretch** *(depends on: ∞.1b)*

- [ ] 3D seven-point stencil → CSR; prefer **Krylov + AMG/CPR** over sparse direct (fill explosion)
- [ ] Optional: CPR-preconditioned GMRES/BiCGSTAB on a coupled toy

**Done when:** one 3D run completes with a preconditioned Krylov method; sparse-direct cost contrast noted in `PROGRESS.md`.

#### Suggested Day A/B/C rhythm for this track

| Day | Focus |
| --- | --- |
| **A** | Saad / Chapra §11.2 / Ch. 29–30 → implement next checklist item + textbook/handmade tests |
| **B** | Traits (`Preconditioner`, solver options, dispatch hooks), errors, benches (SpMV, PCG/GMRES iters vs ILU/AMG/CPR) |
| **C** | Diffusivity CLI or MB-network sparse case; log scheme + solver + iters in `PROGRESS.md` |

---

## Weekly template (copy into calendar)

- **Day A (e.g. Mon):** Chapra §X · implement · tests from book  
- **Day B (e.g. Wed):** Refactor API · docs · benches · clippy/`cargo fmt`  
- **Day C (e.g. Fri):** Domain case + CLI UX · write `cases/…` · short note in `PROGRESS.md`

Miss a day → do a **30‑min Day B** (tests/clippy) so the streak doesn’t die.

---

## North-star projects (creativity targets)

1. **`mb` CLI** — material balance (steady → recycle → dynamic tank)  
2. **`fit` CLI** — decline / lab correlation from CSV  
3. **`flash` CLI** — ideal flash (optional thermo)  
4. **Notebook parity** — same case in Python vs Rust timings (blog for yourself)  
5. **PyO3** — call `solvers_rust` from dune/Python later  

---

## Definition of “prolific”

Not “finished Chapra.” You are prolific when you can, without fear:

- open a new binary crate in the workspace in <15 min  
- express a balance as residuals + pick a solver  
- ship CLI + fixtures + tests the same week  
- read unfamiliar Rust numeric code and change it safely  

---

## References

**Classical dense/banded/direct + stationary iterative (Phase 1 — `src/linear/`):**

- Chapra & Canale — *Numerical Methods for Engineers* (8th ed.): **Ch. 9–11** — Gauss, Doolittle/Crout **LU with partial pivoting**, **Thomas** (§11.1.1; unlocks Cubic Splines §18.6.3 & 1D FD), **banded LU**, **Cholesky** (§11.1.2), **inverse & κ(A) via PLU** (§10.2–10.3), dense **Jacobi / Gauss–Seidel / SOR**  
- Structure-aware **dispatch** (detect density / bandwidth `kl`/`ku` / SPD / diagonal dominance → specialized solver; **fallback = dense LU with partial pivoting**)  
- The Rust Book + *Rust by Example* (Day B ammo)  
- `ndarray` book / docs  
- Optional: Himmelblau / Felder for MB problem ideas; Ahmed or Craft for decline forms  

**2D/3D sparse FD & preconditioned Krylov (Phase ∞ — `src/sparse/` + `src/pde/`):**

- Chapra & Canale — §11.2 / **Ch. 29–30** — stationary & splitting (**GS / SOR / ADI**); FD time schemes incl. Crank–Nicolson  
- Yousef Saad — *Iterative Methods for Sparse Linear Systems* (2nd ed.) — CSR, SpMV, **PCG**, **GMRES**, **BiCGSTAB**, **ILU(0) / IC(0)**  
- Sparse direct: Sparse LU / Sparse Cholesky with fill-reducing orderings (**AMD**, **nested dissection**)  
- Multigrid / reservoir precond: **GMG / AMG** (O(N)); **CPR** (AMG on pressure + ILU on coupled)  
- Trefethen & Bau — *Numerical Linear Algebra*  
- Golub & Van Loan — *Matrix Computations*  

**Reservoir simulation / PDEs (Phase ∞.1):**

- Knut-Andreas Lie — *An Introduction to Reservoir Simulation Using MATLAB/GNU Octave*  
- Optional: Aziz & Settari — *Petroleum Reservoir Simulation*  

