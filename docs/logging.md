# Logging — two sinks, one vocabulary, and a run you can read afterwards

Phase 24. The writing half of this arrived in Phase 01, because every phase from
03 onward wanted to log and retrofitting structure is worse than starting with
it. What Phase 24 adds is the half that was missing: the log was **written and
never read**, the orchestrator's stages were **announced and never timed**, and
run warnings reached the dashboard while the file recorded their *number* and
none of their sentences.

## Two sinks, because there are two readers

| | console (stderr) | file (`logs/run-<run_id>.jsonl`) |
|---|---|---|
| shape | one compact line | one JSON object per line |
| default level | `INFO` | `DEBUG` |
| read by | a person watching a run | a person asking what happened after it |
| carries | message, and `camera`/`stage`/`duration_ms` when present | every field, including everything passed via `extra=` |

A run touches tens of thousands of frames. Anything logged per frame makes the
console useless and hides the one line that mattered, so per-item detail goes to
`DEBUG` — present in the file, absent from the console.

## The fields the brief asks for

| brief | where it comes from |
|---|---|
| `run_id` | set once by `configure_logging`, attached to every record by a filter |
| `timestamp` | ISO-8601 UTC, on every record |
| `camera` | `extra={"camera": ...}`, or the `camera=` argument to `stage()` |
| `stage` | the `stage()` context manager |
| `message` | the log call |
| `duration` | `duration_ms`, written by `stage()` on **both** paths — success and exception |
| `warnings` | `WARNING` records, **and** a count on the run-complete summary |
| `errors` | `ERROR`/`CRITICAL` records, with the traceback under `error` |

Levels are the standard four: `DEBUG`, `INFO`, `WARNING`, `ERROR`.

## A count is not an account

Before Phase 24 the orchestrator collected run warnings, showed them on the
progress row, and then logged this:

```json
{"message": "run complete", "warnings": 3, ...}
```

The dashboard row is transient and the JSONL is the artefact that outlives the
run — so the thing that survived recorded the number 3 and none of the three
sentences. Each warning is now also emitted as a `WARNING` record carrying its
own text, and the summary keeps its count beside them.

## Every stage is timed

The orchestrator runs eight stages and used to announce each one to the progress
reporter without timing any of them, so a fourteen-minute run left a single line
saying it was complete. `_step()` now does both, and takes its names verbatim
from `progress.STAGES` so the dashboard's stage and the log's stage are one
vocabulary rather than two.

`starting`, `resolving identities` and `done` are markers rather than units of
work — nothing runs between them to time.

**Stage durations are wall-clock and they nest.** A per-camera `process` contains
`embed` and `pose`, so summing stage time double-counts by construction;
`RunLog.duration_ms` is therefore an upper bound on instrumented time, not the
run's length. The honest wall-clock figure is `started` to `ended`.

**These durations are not for comparing configurations.** D-028 established that
this laptop's thermal drift is larger than most effects worth measuring, so a
stage duration from one run says nothing about the same stage in another.
`scripts/benchmark.py` is the tool for comparisons, and it interleaves runs for
exactly this reason.

## Reading a run back

```
retailvision logs                 # every run, newest first, with warning/error counts
retailvision logs 20260912        # one run — a unique prefix is enough
retailvision logs --prune 20      # keep the 20 newest, delete the rest
```

One run in detail reports the stages slowest-first, then every warning and every
error in full. Lines that will not parse are **counted and reported**, never
dropped: a run killed mid-write leaves a truncated final line, and that is
exactly the run somebody opens the log for. Reporting only the readable part
would understate every count above it without saying so.

Retention is by count rather than age, because this prototype runs in bursts — an
age rule deletes a week of work after an idle fortnight, a count rule keeps the
last twenty whatever the calendar says. **Pruning is never automatic.**
`configure_logging` never deletes anything, and a test asserts it: a tool that
silently removes evidence is the wrong tool for a project whose documents are
generated from measurements.

## The console rule is enforced, not just stated

"Do not spam console output with every frame" is a rule about code that does not
exist yet as much as code that does, so it is a test rather than a paragraph.
`tests/test_runlog.py` walks `processor.py`'s syntax tree and fails the build on
any `log.info` or `log.warning` inside a loop that is not behind a `log_every`
gate. `DEBUG` is always allowed — it never reaches the console.

**Phase 23 created this hazard rather than removing it.** Making a failed frame
survivable meant logging one `WARNING` per failure, and a systematically
undecodable video fails *every* frame. Two call sites were found and fixed:

- **frame failures** now write full detail to the file at `DEBUG` and surface one
  console warning in fifty. The run's true total is unaffected — it comes from
  `result.failed_frames`, because rate-limiting a message must never rate-limit
  the arithmetic.
- **rejected crop embeddings** dropped to `DEBUG` outright: the `finally` block
  already warns once with the real total, and two messages for one fact, one of
  them per-item, is the spam itself.
