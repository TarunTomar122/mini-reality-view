# scripts_port: DrivingForward-SF front end on torch 2.x / H200

The splat front end (`scripts/ffgs_chase.py --clean --full-alpha`, DrivingForward-SF) under the modern stack: torch 2.15 / CUDA 13.2, Python 3.11, running on an H200 1g slice (sm_90).
Report and numbers: `runs/realook/port_frontend/REPORT.md` (pulled copy in `pulled/realook/port_frontend/`).

| file | what |
|---|---|
| `setup_modern.sh` | Builds `ext/DrivingForward/.venv-modern` on the login node. torch and the nvidia-* packages are pinned to the main `.venv`. nvcc comes from pip. Rebuilds DrivingForward's own graphdeco `diff-gaussian-rasterization` for sm_75/86/90 from a copy in `ext/DrivingForward/.port-build`; the only source change is `#include <cstdint>`. |
| `port_env.py` | Makes the unchanged DrivingForward model package import under torch 2.x. It vendors the pytorch3d rotation helpers (`shims/`), stubs the training-only data loader if it cannot import, and keeps `torch.load` as in 1.12. |
| `port_frontend.py` | `run`: the exact export tick path, timed per stage like `splat_profile.json`, in either venv, with fp32 / TF32 / fp16 / bf16 variants. `compare`: the equivalence gate (RGB MAE, alpha max error), side-by-side stills and `profile.json`. `selftest`: CPU checks. |
| `ffgs_chase.py`, `live_splat_profile.py`, `stage1_preview.py` | Unchanged copies of `scripts/` (same sha256 as `scripts_realook/`), so the old and new venvs run identical code. |

Launcher: `slurm/realook_port.sh`, with the commands `selftest`, `submit`, `compare` and `cancel`.

Using it from other code: run with `ext/DrivingForward/.venv-modern/bin/python` and call `port_env.prepare(repo)` before constructing `ffgs_chase.SingleFrame`. The rasterizer keeps its name and API (`diff_gaussian_rasterization`), so code written for the old venv also runs here unchanged. That includes `scripts_fast/ffgs_fast.py`, which needs only torch and the rasterizer.
