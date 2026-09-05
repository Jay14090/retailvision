# Troubleshooting

Problems actually hit during development, and what fixed them.

---

## `No matching distribution found for pillow` when installing PyTorch

**Symptom**

```
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
...
ERROR: Could not find a version that satisfies the requirement pillow!=8.3.*,>=5.3.0
       (from torchvision) (from versions: none)
ERROR: No matching distribution found for pillow
```

**Cause**

`--index-url` **replaces** the package index; it does not add one. Every
dependency must then be resolvable from `download.pytorch.org`, which hosts torch
and its CUDA runtime but not general PyPI packages like `pillow`.

**Fix** — install the PyPI-only dependencies first, then torch:

```bash
pip install "pillow>=11,<12" "numpy>=2.1,<3"
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
```

`--extra-index-url https://pypi.org/simple` also works, but it lets pip choose
between two indexes for the same package name — a dependency-confusion foot-gun.
The two-step install is deterministic, so it is what this project uses.

---

## `torch.cuda.is_available()` is False

Run `python scripts/check_gpu.py` — it distinguishes the cases rather than
guessing:

| `torch.version.cuda` | Meaning | Fix |
|---|---|---|
| `None` | A CPU-only build got installed (usually plain `pip install torch` on Windows) | Reinstall from the CUDA index |
| a version, but unavailable | Driver too old, or the GPU is held by another process | Check `nvidia-smi`; update the GeForce driver |

`nvcc` being absent is **not** a problem — PyTorch ships its own CUDA runtime and
does not need the CUDA Toolkit.

---

## CUDA out of memory

This machine has **4 GiB** of VRAM (RTX 3050 Laptop), not 8. In rough order of
what to try:

1. Lower `imgsz` in `config/models.yaml` (640 → 512 → 416).
2. Increase frame skipping — detect every Nth frame.
3. Use a smaller detector (`yolo11s` → `yolo11n`).
4. Reduce the re-ID embedding batch size.
5. Ensure only one model is resident: load, run the stage, release, then load the next.

Do not run detection, pose and re-ID concurrently on this GPU.

---

## `aws sts get-caller-identity` fails

- `NoCredentialsError` → no profile configured. Run `aws configure sso`.
- Expired token → SSO credentials are short-lived. Run `aws sso login --profile retailvision`.
- `AccessDenied` on budgets specifically → IAM access to billing data is off.
  Enable it as root in Account settings. See `docs/aws.md`.

---

## Disk fills up on `C:`

`C:` was 97% full on this machine, so the project, its virtualenv and the pip
cache all live on `D:`. If you see pip filling `C:`, set the cache explicitly:

```powershell
$env:PIP_CACHE_DIR = "D:\study stuff\retailvision\.pipcache"
```
