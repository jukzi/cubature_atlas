# GPU Search Code (`code_gpu/`)

PyTorch FP64 GPU-accelerated search programs for large high-degree cubature rules, kept separate from the CPU-only numpy/scipy programs in `code/`. Every solver runs in strict IEEE-754 double precision (`torch.float64`) and supports `--device auto|cuda|cpu`.

All discovered rules are still independently proved with the unmodified CPU interval-arithmetic verifier (`tools/verify_rigorous.py --strict --save`) and checked by `tools/build_atlas.py`.

| File | Purpose |
|---|---|
| `cube_cheb_s6_gpu.py` | PyTorch FP64 GPU-accelerated version of `code/cube_cheb_s6.py` for high odd-degree `S6`-symmetric cube searches. Keeps all 1D Legendre jets, pair-factored contractions, Jacobian assembly, normal-equation GEMM (`J^T J`), cuSOLVER Cholesky solves, geodesic acceleration, Gauss-Newton polish, nullspace min-weight lift, orbit-space L2 weight minimization, and monomial verification on GPU. Supports multi-parameter sweeps (`--angles`, `--r0s`, `--pnorms`, `--node-list`, `--stop-first`, `--stop-any`) and emits standalone single-run reproduce commands. Measured on NVIDIA A100-SXM4-80GB: 25×–41× faster than single-threaded CPU on degrees 47–53 (12.7–13.5 s vs 317–530 s) and >100× faster at degree 57+ (20.4 s vs 2,284 s), finding proven `sym6` PI rules for cube degree 49 (`5,363 = Z`, −11 nodes) and previously unsolved odd degrees 55–69 (`N <= Z`). |
| `cube_cheb_td_gpu.py` | PyTorch FP64 GPU-accelerated version of `code/cube_cheb_td.py` for high even-degree `Td`-symmetric (order 24) cube searches. Runs 1D Legendre jets, pair-factored generic/plane contractions, variable-projection weight initialization, fold-free geodesic-accelerated Cholesky LM, and `ker(J)` manifold inward pulling on GPU, with multi-parameter sweep support (`--extra-unk-list`, `--eps-list`, `--r0s`, `--pnorms`, `--stop-any`). |
| `tetra_orbit_chain_gpu.py` | PyTorch FP64 GPU-accelerated version of `code/tetra_orbit_chain.py` for high-degree symmetric tetrahedron orbit elimination and demotion (`S4`/`A4`/`S3`/`C3`). Packs 3D Jacobi recurrences (`H` and `S`) into batched GPU tensors, builds degree-layer invariant projections via GPU SVD, fuses layer-by-layer projection in `res` and `jac`, vectorizes the orbit-to-Duffy Jacobian contraction, and executes column-scaled projected LM, complete-QR/SVD nullspace extraction, orbit-space L2 weight minimization, and monomial verification on GPU (`--write-atlas-json`). Measured on NVIDIA A100-SXM4-80GB at degree 64 (`A4`, 4,015 invariant equations): nullspace ranking takes 1.7–4.9 s and 6-orbit batch LM solves take 2.2–13.5 s, reducing `CA-T3-64-12673-PI-MPC` to `12,093` nodes (−580 nodes) in 6 minutes. |

## Requirements

- Python 3.9+, `numpy`, `scipy`, and `torch` (with CUDA enabled for GPU acceleration; falls back to CPU via `--device cpu`).
