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

## The demo says its fingerprint DIFFERS

`python -m retailvision demo` compares a hash of every stored row with the previous
demo at the same `--limit`, and exits 1 when they differ. On the development machine
two full runs matched (`71830aa85df12938`, under the D-043 zone layout). Since D-043 the
fingerprints are compared only when every `config/*.yaml` is unchanged — an edited zone
file is reported as a new baseline, not a failure. A mismatch under the same
configuration means something changed —
check, in order: `git status` (code or `config/`), whether the rehearsal footage was
regenerated with a different `--seed`/`--seconds`/`--people`, and whether the GPU,
driver or PyTorch build changed. FP16 CUDA kernels are not guaranteed bit-identical
across hardware or driver versions, so on another machine a different fingerprint
can be legitimate — it is still worth knowing (D-035).

## Timings or the test suite are suddenly several times slower

This laptop throttles as it heats. The same configuration has measured 42 then 32 fps
back to back, and the test suite took 46 s cold but 275 s straight after two full demo
runs, with every GPU-bound test slower by a similar factor (D-028). Let it cool, and
only compare timings taken under the same conditions — interleave A/B runs.

## Dashboard: console 404s for `/<Page>/_stcore/health`

Opening a dashboard page by its deep URL (for example
`http://localhost:8501/System_and_Processing`) logs two browser-console 404s for
`_stcore/health` and `_stcore/host-config` requested relative to the page path. The
page still renders completely. It comes from Streamlit's client, not this project;
navigating from the overview page avoids it.

## Dashboard: `KeyError` on a page right after updating the code

Seen in Phase 31: the Zones page raised `KeyError: 'store'` although the tests passed.
Streamlit re-runs a page's script on every load but keeps modules it has already
imported — here `dashboard/components/data.py` — so a server started before the update
served the old `load_run()` to the new page. **Restart the dashboard** (stop
`streamlit run`, start it again). `python -m retailvision demo` reuses a dashboard that
is already running rather than restarting it, so after pulling new code, restart it by
hand.

## A dashboard shows a traceback while `curl` says 200

Streamlit answers HTTP before it runs the page script, so a status code proves
nothing about the page. Check dashboard changes in a real browser (Phase 18 found a
"Cannot operate on a closed database" error this way).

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

## A big download that never stalls but crawls

Different symptom from the stall above, and the fix turned out to be different
too — including in a way that contradicted the first explanation, which is why
that explanation is written down here rather than quietly replaced.

`MOT17Det.zip` is 1.82 GiB from `motchallenge.net`. The transfer never failed,
never timed out and never needed a resume. It simply settled at about
**73 KB/s**, which is six hours.

### What was measured

| When | What | Throughput |
|---|---|---:|
| 20 min into a continuous transfer | that transfer | ~73 KB/s |
| same minute | a fresh ranged request, 8 MiB | ~900 KB/s |
| same minute | four parallel ranged requests, 2 MiB each | ~755 KB/s total |
| after restarting with 32 MiB segments | first segments | 790 KB/s – 1.1 MiB/s |
| 10 minutes later | the segmented transfer | ~77 KB/s |
| same minute | a fresh ranged request, 5 MiB | ~68 KB/s |

### What that does and does not show

Read row three before reaching for a parallel downloader: **four connections
were no faster than one**, so this is not a per-connection bandwidth cap and
splitting the file across workers buys nothing. Roughly 850 KB/s looks like this
link's ceiling.

The first three rows suggested the server penalises a connection the longer it
stays open, and segmenting the download — a fresh `Range` request every 32 MiB —
did produce an immediate 10× improvement. **Then the last two rows arrived and
killed that theory**: ten minutes later a brand-new connection was just as slow
as the old one. Connection age cannot explain a fresh connection being slow.

What is left is a client-level throttle on the host's side that comes and goes,
with a fast allowance that runs out. That is a guess and it is labelled as one:
nothing here measured the server's policy, only its behaviour, and the two are
not the same thing.

**The segmentation is kept anyway.** It is the same resumable `Range` mechanism
the script already used to survive a stall, it costs nothing, and it did help at
least once. It is not a fix, because there is no fix on this host.

### What actually worked: a different host

The frames were fetched from a **Hugging Face mirror** of MOT17 instead, one
JPEG at a time, 32 at once — full link speed, and only the train split, which is
the only half with public ground truth.

Two things made that acceptable rather than expedient, and both are worth
checking before mirroring anything else:

1. **MOT17 is CC BY-NC-SA 3.0**, so redistribution is licensed and a mirror is a
   legitimate copy rather than a tolerated one.
2. **Only the images were mirrored.** The ground truth still comes from
   `motchallenge.net` itself, and the two have to agree for any metric to mean
   anything — frame counts are checked against the official `seqinfo.ini` and
   image dimensions against `imWidth`/`imHeight`. Boxes from one source landing
   correctly on pixels from another is a real check, not a formality.

`python scripts/download_benchmarks.py mot17-frames`, and it is re-runnable: a
frame already on disk is skipped, so an interrupted fetch resumes by being run
again.

## Ultralytics writes weights and datasets outside the project

`ultralytics` keeps global settings in `%APPDATA%\Ultralytics\settings.json`,
covering `weights_dir`, `datasets_dir` and `runs_dir`. On a bare model name such
as `YOLO("yolov8n.pt")` it downloads into `weights_dir`.

Those settings are **global to the user, not per project** — changing them here
would silently reconfigure every other Ultralytics project on this machine. So we
do not touch them. Instead, the detector is handed an **absolute path** —
`DetectorConfig.resolved_weights()` anchors `models.yaml`'s `detector.weights` to the
project root — which bypasses `weights_dir` entirely and keeps weights under this
project's `models/`. (This section used to cite `paths.model_dir`; that key was
removed in Phase 25 because nothing read it.)

Worth checking after an `ultralytics` upgrade: the package resets its settings to
defaults, resolved against the current working directory. Run
`python -c "from ultralytics import settings; print(dict(settings))"` and confirm
nothing points at `C:` — that drive is the one with no room (D-001).
