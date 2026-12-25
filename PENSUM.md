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

> **Classical dense/direct + stationary iterative methods — Chapra & Canale** (*Numerical Methods for Engineers*, Chapters 9–11).  
> This phase lives in `src/linear/` and covers textbook dense / banded / classical iterative solvers.  
> **Do not** put Krylov methods, CSR, SpMV, or ILU here — those belong to **Phase ∞** (`src/sparse/`, Yousef Saad).

**A — Chapra (Ch. 9–11):** classical dense/direct linear algebra + stationary iterative:

| Method | Role | Typical module |
| --- | --- | --- |
| **Gaussian elimination** | General dense `A x = b` — naive, **partial pivoting**, **scaled partial pivoting** | `src/linear/gauss.rs` (or similar) |
| **Dense LU with partial pivoting** | Factor `PA = LU` once; reuse for multiple RHS / determinants; **default fallback** when no specialized structure matches | `src/linear/lu.rs` |
| **Cholesky decomposition** | Symmetric **positive-definite** systems (`A = L Lᵀ`); cheaper / more stable than general LU when SPD holds | `src/linear/cholesky.rs` |
| **Banded LU** | Banded systems with `kl` subdiagonals / `ku` superdiagonals (e.g. splines, 1D finite differences); store & factor only the band | `src/linear/banded.rs` |
| **Thomas algorithm** | Tridiagonal special case — **`kl = 1`, `ku = 1`** of banded LU; bridge to 1D FD stencils in Phase ∞ | `src/linear/thomas.rs` |
| **Jacobi / Gauss–Seidel / SOR** | Classical **stationary** iterative methods (Chapra); SOR = Successive Over-Relaxation; not sparse Krylov | `src/linear/iterative.rs` (or similar) |

Also: norms & condition number (Chapra).

**B — Rust:** `ndarray` layouts, `Result` for singular / non-SPD / non-banded matrices, `thiserror` variants, generics over `f64` first then trait `Float` later.

**C — Domain:** **steady material balance** as `A x = b` (species × units).

### Automatic matrix-structure detection & dispatch

Planned component: `src/linear/dispatch.rs` (or a unified `solve` facade) that **inspects** `A` and **dispatches** to the right specialized solver:

| Detected structure | Solver |
| --- | --- |
| Tridiagonal (`kl = 1`, `ku = 1`) | Thomas (`thomas.rs`) |
| Banded (`kl`, `ku` known / detected) | Banded LU (`banded.rs`) |
| Symmetric **positive-definite** | Cholesky (`cholesky.rs`) |
| Sparse / large (Phase ∞) | Sparse Krylov via `src/sparse/` (CG / GMRES / BiCGSTAB + precond) |
| Dense iterative preference (Chapra) | Jacobi / Gauss–Seidel / SOR |
| **No specialized match** | **Fallback: dense LU with partial pivoting** (`lu.rs`) |

Inspection cues (plan-level): density / sparsity pattern, bandwidth `kl`/`ku`, symmetry, and (cheap) positive-definiteness hints (e.g. diagonal dominance / user flag / failed Cholesky → fall through). The facade reports which method was chosen (CLI / logs).

Deliverable crate path:

```text
src/linear/              # Classical dense/direct + stationary iterative (Chapra & Canale, Ch. 9–11)
  gauss.rs               # Gaussian elimination: naive, partial, scaled partial pivoting
  lu.rs                  # Dense LU with partial pivoting (default fallback)
  cholesky.rs            # Cholesky (symmetric positive-definite)
  banded.rs              # Banded LU (kl subdiagonals, ku superdiagonals)
  thomas.rs              # Thomas tridiagonal = banded with kl=1, ku=1 (bridge → 1D PDEs)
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

**Done when:** dense LU (partial pivoting) + Cholesky (SPD) + banded LU (or Thomas) + one classical iterative (Jacobi/GS/SOR) + dispatch fallback path + 2 textbook tests + 1 mixer/separator MB case via CLI.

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

Goal: grow from dense Phase-1 linear algebra into **sparse Krylov solvers** and a **1D→2D pressure-diffusivity** toy — the numerical core of single-phase (then multiphase) reservoir simulation. Do the steps **in order**; each depends on the previous.

> **Boundary — Chapra dense vs Saad sparse**  
> | Layer | Home | Reference | Methods |  
> | --- | --- | --- | --- |  
> | **Classical dense/direct + stationary iterative** | `src/linear/` (Phase 1) | **Chapra & Canale**, Ch. 9–11 | Gauss, dense **LU (partial pivoting)**, **Cholesky**, **banded LU** (`kl`/`ku`; Thomas = `kl=1,ku=1`), **Jacobi / Gauss–Seidel / SOR**, plus **dispatch** |  
> | **Advanced sparse iterative (Krylov)** | `src/sparse/` (Phase ∞.3) | **Yousef Saad**, *Iterative Methods for Sparse Linear Systems* | CSR, SpMV, **CG**, **GMRES**, **BiCGSTAB**, Jacobi / **ILU(0)** preconditioning |  
> Do not mix these: Phase-1 LU/Cholesky/banded LU are *dense or banded factorizations*; Phase-∞ ILU(0) is a *sparse incomplete* preconditioner for Krylov methods. Classical Jacobi/GS/SOR (Phase 1) are *stationary* iterators; CG/GMRES/BiCGSTAB (Phase ∞) are *Krylov* methods on CSR + SpMV.

> **Crank–Nicolson is a time-discretization scheme, not a linear solver.**  
> Each CN (or Implicit Euler) step *assembles* a linear system; you then solve that system with Thomas / banded LU (1D, from Phase 1) or sparse CG / GMRES / BiCGSTAB (2D/3D, from `src/sparse/`). Phase-1 **dispatch** may pick the solver automatically when the assembled matrix structure is known.

#### Dependency chain (do not skip)

```text
CSR + SpMV
    → CG (SPD)                    → Jacobi precond → ILU(0)
    → GMRES (general / nonsymmetric)
    → BiCGSTAB (nonsymmetric)     ↗
FD spatial stencil (1D, then 2D)
    → Explicit / Implicit Euler time steps
    → Crank–Nicolson time steps   (each step → linear solve above)
```

#### Module layout (match existing `src/<topic>/` style)

```text
src/sparse/
  csr.rs          # CsrMatrix storage
  spmv.rs         # sparse matrix–vector multiply
  cg.rs           # Conjugate Gradient (SPD)
  gmres.rs        # GMRES (general / nonsymmetric)
  bicgstab.rs     # BiCGSTAB (nonsymmetric)
  precond/
    jacobi.rs     # diagonal preconditioner
    ilu0.rs       # incomplete LU, zero fill-in

src/pde/
  fd1d.rs         # 1D finite-difference diffusivity / pressure
  fd2d.rs         # 2D grid (optional after 1D works)
  crank_nicolson.rs   # CN time discretization (assembles A,b per step)
  # explicit_euler.rs / implicit_euler.rs as contrast partners
```

Wire through `src/lib.rs` like `linear`, `root`, etc. Keep PDE assembly separate from Krylov solvers — the PDE module *calls* `sparse` (or Phase-1 dispatch for 1D banded/Thomas), it does not own CG/GMRES.

#### Checklist (ordered)

**∞.3a — Sparse foundation** *(depends on: Phase 1 dense/banded comfort — Gauss / LU / Cholesky / banded LU in `src/linear/`)*

- [ ] **CSR** (`CsrMatrix`): row pointers, column indices, values; construct from COO or triplets; sanity checks (sorted cols optional but useful)
- [ ] **SpMV**: `y = A * x` (and optionally `Aᵀ x`); this is the kernel every iterative solver needs
- [ ] Day B: zero-copy views where possible; `Result` for dimension mismatch; benches vs dense `ndarray` matvec on a banded test matrix
- [ ] Day C: assemble a sparse incidence / network matrix from a toy MB graph (or a small 1D Laplacian)

**Done when:** SpMV matches dense matvec on a handmade sparse matrix; one criterion bench.

---

**∞.3b — CG for SPD systems** *(depends on: CSR + SpMV)*

- [ ] **Conjugate Gradient** for symmetric positive-definite `A x = b` (e.g. single-phase pressure / diffusivity with SPD transmissibility)
- [ ] Convergence: residual norm, max iters, `thiserror` on non-convergence
- [ ] Tests: Chapra-style small SPD systems + discrete 1D/2D Laplacian (known solution)
- [ ] Day C: solve a steady single-phase pressure system on a tiny grid

**Done when:** CG recovers the analytic solution of a 1D Poisson/Laplacian test within tol; fails loudly on a nonsymmetric `A` (or document “SPD assumed”).

---

**∞.3c — GMRES for general / nonsymmetric systems** *(depends on: CSR + SpMV; CG optional but good practice)*

- [ ] **GMRES** (Generalized Minimal Residual) for general sparse systems — especially nonsymmetric (Saad); restart (`GMRES(m)`) to bound memory
- [ ] Same API shape as CG (tolerance, max iters, restart length `m`, residual history optional `--trace`)
- [ ] Tests: small nonsymmetric textbook systems; contrast with CG on an SPD case
- [ ] Day B: Arnoldi / Hessenberg storage carefully; avoid needless clones in the Krylov basis

**Done when:** GMRES (or GMRES(m)) solves a nonsymmetric test; residual drops below tol; restart behavior documented.

---

**∞.3d — BiCGSTAB for nonsymmetric systems** *(depends on: CSR + SpMV; CG/GMRES optional but good practice)*

- [ ] **BiCGSTAB** for nonsymmetric sparse systems (e.g. multiphase flow with **upwind mobility / transmissibility** → nonsymmetric Jacobian / pressure matrix)
- [ ] Same API shape as CG / GMRES (tolerance, max iters, residual history optional `--trace`)
- [ ] Tests: small nonsymmetric textbook systems; contrast with CG (SPD) and GMRES (general) — BiCGSTAB as a low-memory nonsymmetric alternative

**Done when:** BiCGSTAB solves a nonsymmetric test that CG cannot; residual drops below tol.

---

**∞.3e — Preconditioners** *(depends on: CG and/or GMRES / BiCGSTAB working unpreconditioned)*

- [ ] **Jacobi (diagonal)** first: `M = diag(A)`; left-preconditioned CG / GMRES / BiCGSTAB
- [ ] Then **ILU(0)** (incomplete LU, zero fill-in) to accelerate on ill-conditioned reservoir grids
- [ ] Day B: trait `Preconditioner { fn apply(&self, r, z) }` so solvers stay solver-agnostic
- [ ] Day C: same grid, compare iteration counts: none → Jacobi → ILU(0)

**Done when:** ILU(0)+CG (or GMRES / BiCGSTAB) beats plain CG on a stretched/heterogeneous permeability toy by iteration count; one bench table in docs or `PROGRESS.md`.

---

**∞.1a — PDE intro: 1D pressure diffusivity** *(depends on: Phase 4 ODEs helpful; Thomas / banded LU from Phase 1 ideal for 1D)*

- [ ] Finite-difference spatial discretization of the 1D diffusivity / pressure equation
- [ ] Time schemes as **contrasting labels** (Chapra §30.x family):
  - **Explicit Euler** — easy, conditionally stable
  - **Implicit Euler** — unconditionally stable, first-order in time
  - **Crank–Nicolson** — average of explicit & implicit; **second-order in time**, unconditionally stable (Chapra §30.4)
- [ ] Each implicit / CN step: assemble tridiagonal (1D) or banded / sparse (later 2D) system → solve with **Thomas** (`kl=1,ku=1`), **banded LU**, or **sparse CG / GMRES**
- [ ] Optional: route the assembled system through Phase-1 **dispatch** when structure is known
- [ ] Day C: CLI sketch `pde diffusivity --scheme cn --nx 50 --dt 0.1 --t-end 10` → CSV pressure vs x,t

**Done when:** CN 1D run matches a known analytic or manufactured solution better than Explicit Euler at the same Δt (order check); stability demo vs Explicit on a large Δt.

---

**∞.1b — 2D diffusivity / mini reservoir** *(depends on: ∞.1a + ∞.3a–e)*

- [ ] 2D five-point (or similar) stencil → CSR matrix per time step
- [ ] CN or Implicit Euler in time; **CG + Jacobi/ILU(0)** for the linear solve (SPD pressure)
- [ ] Optional stretch: upwind transmissibility → nonsymmetric `A` → **GMRES** or **BiCGSTAB**
- [ ] Day C: tiny “well + closed boundary” pressure map; compare schemes

**Done when:** 2D CN + sparse CG(+precond) produces a plausible pressure field; one fixture case under `cases/`.

#### Suggested Day A/B/C rhythm for this track

| Day | Focus |
| --- | --- |
| **A** | Saad chapter (sparse) or Chapra §30 (PDE) → implement next checklist item + textbook/handmade tests |
| **B** | Traits (`Preconditioner`, solver options, dispatch hooks), errors, benches (SpMV, CG/GMRES iters vs precond) |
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

**Classical dense/direct + stationary iterative (Phase 1 — `src/linear/`):**

- Chapra & Canale — *Numerical Methods for Engineers*, **Chapters 9–11** (Gauss elimination & pivoting, dense **LU with partial pivoting**, **Cholesky**, **banded systems** / Thomas as `kl=1,ku=1`, **Jacobi / Gauss–Seidel / SOR**, norms & condition)  
- Structure-aware **dispatch** (detect density / bandwidth `kl`/`ku` / SPD → specialized solver; **fallback = dense LU with partial pivoting**)  
- The Rust Book + *Rust by Example* (Day B ammo)  
- `ndarray` book / docs  
- Optional: Himmelblau / Felder for MB problem ideas; Ahmed or Craft for decline forms  

**Advanced sparse iterative solvers (Phase ∞.3 — `src/sparse/`):**

- Yousef Saad — *Iterative Methods for Sparse Linear Systems* (2nd ed.) — CSR, SpMV, **CG**, **GMRES**, **BiCGSTAB**, Jacobi / **ILU(0)**  
- Trefethen & Bau — *Numerical Linear Algebra*  
- Golub & Van Loan — *Matrix Computations*  

**Reservoir simulation / PDEs (Phase ∞.1):**

- Knut-Andreas Lie — *An Introduction to Reservoir Simulation Using MATLAB/GNU Octave*  
- Optional: Aziz & Settari — *Petroleum Reservoir Simulation*  

