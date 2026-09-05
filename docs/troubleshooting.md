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

## Large downloads stall mid-transfer

`pip install torch ...` hangs with no output and no progress — the process stays
alive but transfers zero bytes. Seen twice on this machine; it is not slowness.

Small requests to the same host succeed (the PyTorch index returns 200 in ~2s),
so it is the long-lived transfer that dies, not connectivity. Retrying the plain
`pip install` just re-stalls.

**Fix — fetch the wheel with a resumable, stall-aborting loop, then install the
local file:**

```powershell
curl.exe -L -C - -o torch.whl --speed-limit 20000 --speed-time 30 `
         --connect-timeout 30 --retry 3 --retry-delay 5 <wheel-url>
# repeat until the file reaches its full Content-Length, then:
pip install .\torch.whl
```

`-C -` resumes from the last byte; `--speed-limit/--speed-time` abort a transfer
that drops under 20 KB/s for 30s instead of hanging forever.

**Verify before installing** — a stalled download leaves a plausible-looking
partial file:

```python
import zipfile
zipfile.ZipFile("torch.whl").testzip()   # None == intact
```

Also check the byte count matches the server's `Content-Length`.

Expect this again for any large model or dataset download.

## Ultralytics writes weights and datasets outside the project

`ultralytics` keeps global settings in `%APPDATA%\Ultralytics\settings.json`,
covering `weights_dir`, `datasets_dir` and `runs_dir`. On a bare model name such
as `YOLO("yolov8n.pt")` it downloads into `weights_dir`.

Those settings are **global to the user, not per project** — changing them here
would silently reconfigure every other Ultralytics project on this machine. So we
do not touch them. Instead, pass an **absolute path** to the detector
(`YOLO(cfg.paths.model_dir / "yolov8n.pt")`), which bypasses `weights_dir`
entirely and keeps weights under this project's `models/` per `config/app.yaml`.

Worth checking after an `ultralytics` upgrade: the package resets its settings to
defaults, resolved against the current working directory. Run
`python -c "from ultralytics import settings; print(dict(settings))"` and confirm
nothing points at `C:` — that drive is the one with no room (D-001).
