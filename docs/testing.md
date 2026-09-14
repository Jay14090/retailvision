# Testing

```
pytest                    # everything
pytest -m "not slow"      # skip the tests that decode video or load models
ruff check .
```

Tests that need weights, videos or benchmark data **skip** rather than fail when
those are absent, because none of them is committed. Fetch them with
`python scripts/download_models.py` and `python scripts/make_rehearsal_clip.py`.

## Three levels

| Level | Where | What it runs on |
|---|---|---|
| Unit | one file per module, `tests/test_<module>.py` | plain objects, in-memory SQLite, generated clips of a few frames |
| Integration | `tests/test_pipeline_integration.py::TestVideoToDatabase` | the real pipeline, 50 frames per rehearsal camera, a temporary database |
| End to end | `tests/test_pipeline_integration.py::TestDemoPathEndToEnd` | the same run with the till feed attached, read back through the dashboard's data layer |
| Dashboard under failure | `tests/test_dashboard_resilience.py` | every page run headless (Streamlit AppTest) against a fresh empty store, a corrupt store and a locked store, the zone pages against a broken zone file, and Run Analysis against a malformed assignment — a sentence on screen every time, never a traceback, and never a launched run |

The integration and end-to-end runs use the synthetic rehearsal footage. **It is a
fixture, never a dataset (D-010)**: those tests check that every stage produced
something, that every stored row points at something real, and that no rate is
printed below the sample floor. They say nothing about accuracy, which lives in
`docs/evaluation.md` and is measured on MOT17 and Market-1501.

Both redirect the event store to a temporary file, and one test asserts that the
real `data/processed/retailvision.db` was not touched.

## The brief's list, and where each item is answered

`tests/test_suite_map.py` fails if any entry below stops pointing at a test file
that holds tests.

| Brief item | Tests |
|---|---|
| homography | `test_homography.py` |
| zone detection | `test_zones.py` |
| time windows | `test_ingestion.py` (camera synchronisation), `test_pos_matching.py` (the POS delay window), `test_global_identity.py` (re-ID gap and timing) |
| POS association | `test_pos_matching.py`, `test_pos.py` |
| database writes | `test_database.py` |
| journey construction | `test_journeys.py` |
| analytics | `test_analytics.py`, `test_employee_analytics.py` |
| configuration loading | `test_config.py`, `test_configuration.py` |
| integration: video -> detections -> tracks -> zones -> database | `test_pipeline_integration.py` |
| end-to-end demo | `test_pipeline_integration.py` |

## Guards that are not about one module

- `test_language_guard.py` — no wording that claims movement proves how well
  anyone works.
- `test_runlog.py` — no per-frame console logging in the processor (D-032).
- `test_configuration.py` — every configured key read, defaults equal to the file,
  shared constants declared once (D-033).
- `test_failures.py` — every failure mode the brief names, with the registry that
  generates `docs/failure-handling.md` (D-029).
- `test_demo.py` — the demo run twice must produce the same stored-row fingerprint
  (D-035).

**Timings on this laptop drift with its thermal state (D-028).** The suite measured
46 s cold in Phase 26 and 275 s immediately after two full demo runs, with every
GPU-bound test slower by a similar factor. Compare timings only between runs taken
under the same conditions.

## Keeping the suite fast

No unit test processes a benchmark dataset. Phase 26 measured the suite at 118 s
and found **66 s of it in two tests** that sat out the production 30 s SQLite busy
timeout against a lock that is never released. They test the message, not the
wait, so they now patch the timeout to 0.2 s.
