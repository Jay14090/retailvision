# Configuration

Everything tunable lives in `config/`. Python reads it through one module,
`src/retailvision/config.py`; nothing else in the package parses YAML. Unknown keys
are errors, not silent defaults, so a typo fails at start-up rather than forty
minutes into a run.

| File | Holds | Loader |
|---|---|---|
| `config/app.yaml` | paths, device, log level, VRAM budget, the analytics sample floor | `load_app_config()` |
| `config/cameras.yaml` | cameras, videos, clock offsets, homography points | `load_cameras()` |
| `config/zones.yaml` | floor plan polygons, boundary margin, density grid | `spatial/zones.py` via `load_yaml` |
| `config/employees.yaml` | employee registry and manual assignments | `identity/employee.py` via `load_yaml` |
| `config/pos.yaml` | when a transaction may be attributed to a person | `load_pos_config()` |
| `config/models.yaml` | detector, tracker, re-ID, pose, demographics | `load_models_config()` |
| `config/aws.yaml` | AWS (deferred, D-006) — tolerant of unknown keys | `load_aws_config()` |

Every threshold carries its reasoning next to it in the YAML, and where a value was
measured the comment gives the measurement and the ADR.

## The brief's key names

The brief sketches keys with different names from the ones this project grew over
24 phases. They are not renamed (every ADR, generated document and test refers to
the existing names) and not aliased (two names for one knob is how the drift this
phase removed begins). This is the map, and `tests/test_configuration.py` fails if a
target stops existing.

| Brief key | Here | Note |
|---|---|---|
| `detection.model` | `models.yaml` `detector.weights` | the one-line model change (C-001) |
| `detection.confidence` | `models.yaml` `detector.confidence` | 0.10, measured on MOT17 (D-023) |
| `detection.imgsz` | `models.yaml` `detector.imgsz` | capped at 640 on a 4 GiB card (D-004) |
| `tracking.tracker` | `models.yaml` `tracker.backend` | `bytetrack` \| `iou` (D-024) |
| `reid.similarity_threshold` | `models.yaml` `reid.match_threshold` | 0.55, re-derived on Market-1501 (D-021) |
| `pos.time_window_seconds` | `pos.yaml` `matching` → `max_delay_seconds` | with `min_delay_seconds`: a window has two ends |
| `reid.enabled` | — | **not adopted** (D-033) |

**Why there is no `reid.enabled`.** Journeys, POS association and every customer
metric are keyed on global identities. Turning re-ID off would not skip a stage; it
would redefine "a person" as "one camera's track" and count every shopper seen by
two cameras twice, with nothing on the dashboard to say so. The honest ways to run
without cross-camera matching already exist: configure one camera, or set
`reid.match_threshold` high and read the AMBIGUOUS/new-identity counts it produces.

## What changing a value does

- **Model size:** edit `detector.weights` (e.g. `models/yolo11s.pt`). `l`/`x` scales
  and `imgsz > 640` are refused by the loader, not discovered as an OOM.
- **Re-ID weights:** `reid.onnx_weights`. Only the `onnx-osnet` backend reads it.
- **Logs:** `app.yaml` `paths.log_dir` receives `run-<run_id>.jsonl` from every CLI
  run at DEBUG; `runtime.log_level` sets the console. `retailvision logs` reads the
  same directory by default.
- **VRAM budget:** `runtime.vram_budget_mib`, refused at or above the card's
  4096 MiB. The benchmark verdict and headroom read this value at call time.
- **Rate floor:** `analytics.min_samples_for_a_rate` — the single floor below which
  both the dashboard metrics and the evaluation refuse to print a rate.

## Rules the tests enforce

`tests/test_configuration.py`, added in Phase 25 because each rule was found broken:

1. A code default equals the value in the YAML. `detector.confidence` and
   `detector.batch` still defaulted to what D-023 and D-025 had measured and rejected.
2. Every `app.yaml` key is read by some code. Five were not; `log_dir` and
   `log_level` among them, so no run had written a log since Phase 01.
3. `GPU_TOTAL_MIB`, the VRAM budget and `MIN_FOR_A_RATE` are declared once. Copies
   existed, and one published 596 MiB of headroom the budget does not have.
4. Model code holds no weight-path literals, and only `config.py` parses YAML.
5. Each brief key maps to a loaded key or carries a written reason it does not.
