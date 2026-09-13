"""Renders `docs/benchmarks/pipeline.md` from measured timings. Phase 22.

Generated, never hand-edited, for the reason `report.py` gives about
`docs/evaluation.md`: a throughput figure typed into a document outlives the run
that produced it, and nothing in the repository notices when it does.

The distinction this file exists to hold on to: **Phase 21 asked whether the
answers are right, Phase 22 asks what they cost.** They are separate documents
because they are separate claims, and because a fast wrong answer and a slow
right one are different problems. Nothing here says anything about accuracy, and
`docs/evaluation.md` says nothing about speed.

Every number rendered here came from one laptop. No published figure appears
(C-016), and the GPU, driver, torch build and frame source travel with the table
because a throughput number without them is not evidence of anything.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "Scenario",
    "build_pipeline_report",
    "compose_cost_model",
    "vram_verdict",
]

# The card (a hardware fact, declared once in `config.py`) and the budget, which
# is a CONFIGURED value read from `app.yaml` rather than a second copy of it.
#
# Phase 25 found this module carrying its own `GPU_TOTAL_MIB = 4096` and
# `BUDGET_MIB = 3500` under a comment saying they were "the budget config.py
# refuses to exceed". They were not read from it, and `scripts/benchmark.py`
# carried a third copy which it wrote out under the key `vram_budget_mib` while
# actually holding the CARD TOTAL. That published a headroom of 3954 MiB in
# `docs/benchmarks/pipeline.md` where the budget leaves 3358 — overstated by
# 596 MiB, because a duplicated constant drifted from the one that was correct.
from retailvision.config import GPU_TOTAL_MIB, load_app_config


def budget_mib() -> int:
    """The configured VRAM budget, read at call time, never copied.

    A function rather than a module constant so that editing `app.yaml` changes
    the verdict — which is what a configured value is for, and was the whole
    thing the duplicated literal above quietly prevented.
    """
    try:
        return load_app_config().runtime.vram_budget_mib
    except Exception:  # a report must render without a readable config
        return 3500


# --------------------------------------------------------------------------- #
# The cost model — levers 3, 6, 7 and 8, which are not sweeps
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Scenario:
    """The store the cost model is asked about.

    None of this is measured — it is the shape of a shop, and this project has
    never seen one (D-010). Every field is therefore an ASSUMPTION, declared
    here so the arithmetic downstream can be checked against a reader's own
    store rather than quietly carrying this one.
    """

    video_fps: float = 25.0
    people_in_frame: float = 5.0
    mean_track_seconds: float = 20.0
    employees: float = 1.0
    run_seconds: float = 600.0

    def as_dict(self) -> dict[str, float]:
        return {
            "video_fps": self.video_fps,
            "people_in_frame": self.people_in_frame,
            "mean_track_seconds": self.mean_track_seconds,
            "employees": self.employees,
            "run_seconds": self.run_seconds,
        }


def compose_cost_model(
    *,
    stage_ms: Mapping[str, float],
    knobs: Mapping[str, float],
    scenario: Scenario,
) -> dict[str, Any]:
    """What one second of video costs, from the measured per-unit costs.

    Four of the brief's nine levers — detection frequency, pose frequency,
    re-ID frequency and embedding caching — cannot be swept the way `imgsz` and
    batch size were. They do not change what a unit costs; they change **how
    many units there are**, and how many units there are depends on a shop:
    how many people stand in frame, how long each stays, how many of them work
    there. Sweeping them against the fixture would have measured the fixture's
    five walkers and reported it as a finding.

    So they are composed instead, from the measured per-unit costs and a
    declared `Scenario`. **This is arithmetic, not a measurement**, and it is
    labelled that way wherever it is rendered. What it is good for is the shape
    of the answer: which knob is worth turning, and by how much, before anybody
    spends a run finding out.

    The one result that does not depend much on the scenario is worth stating
    up front. Re-ID caches: a track is embedded `samples_per_track` times in its
    whole life, not once per frame it appears in. That converts a cost that
    grows with how long people stay into one that grows only with how many
    people arrive — and the ratio between the two is the eighth lever's value.
    """
    fps = max(scenario.video_fps, 0.0)
    stride = max(float(knobs.get("frame_stride", 1)) or 1.0, 1.0)
    processed_fps = fps / stride

    detection_ms = processed_fps * float(stage_ms.get("detection", 0.0))
    tracking_ms = processed_fps * float(stage_ms.get("tracking", 0.0))

    # Re-ID. A track is sampled at most `samples_per_track` times, no more often
    # than every `sample_stride` processed frames — so a track that is not
    # around long enough never reaches its quota, and the model has to say so
    # rather than assume the quota is always met.
    reid_quota = max(float(knobs.get("reid_samples_per_track", 0)), 0.0)
    reid_gap = max(float(knobs.get("reid_sample_stride", 1)) or 1.0, 1.0)
    reachable = math.floor(scenario.mean_track_seconds * processed_fps / reid_gap)
    reid_crops_per_track = min(reid_quota, float(max(reachable, 0)))
    tracks_per_second = (
        scenario.people_in_frame / scenario.mean_track_seconds
        if scenario.mean_track_seconds > 0
        else 0.0
    )
    reid_crops_per_second = tracks_per_second * reid_crops_per_track
    reid_ms = reid_crops_per_second * float(stage_ms.get("reid", 0.0))

    # The same stage with the cache removed: every person in every processed
    # frame embedded, which is what "no caching" means here.
    uncached_crops_per_second = scenario.people_in_frame * processed_fps
    uncached_reid_ms = uncached_crops_per_second * float(stage_ms.get("reid", 0.0))

    # Pose. Employee crops only (D-016), quota per employee track, and an
    # employee's track is the shift rather than a visit — so the cost is a
    # fixed number of crops spread over the whole run, not a rate.
    pose_quota = max(float(knobs.get("pose_samples_per_track", 0)), 0.0)
    pose_gap = max(float(knobs.get("pose_sample_stride", 1)) or 1.0, 1.0)
    pose_reachable = math.floor(scenario.run_seconds * processed_fps / pose_gap)
    pose_crops_per_employee = min(pose_quota, float(max(pose_reachable, 0)))
    pose_crops_total = scenario.employees * pose_crops_per_employee
    pose_ms = (
        pose_crops_total * float(stage_ms.get("pose", 0.0)) / scenario.run_seconds
        if scenario.run_seconds > 0
        else 0.0
    )

    total_ms = detection_ms + tracking_ms + reid_ms + pose_ms
    stages = {
        "detection": round(detection_ms, 2),
        "tracking": round(tracking_ms, 2),
        "reid": round(reid_ms, 2),
        "pose": round(pose_ms, 2),
    }
    return {
        "scenario": scenario.as_dict(),
        "knobs": {k: float(v) for k, v in knobs.items()},
        "processed_fps": round(processed_fps, 2),
        "ms_per_second_of_video": stages,
        "total_ms_per_second_of_video": round(total_ms, 2),
        "realtime": total_ms <= 1000.0,
        "realtime_margin": round(1000.0 - total_ms, 2),
        "share": {
            name: (round(100 * value / total_ms, 1) if total_ms else 0.0)
            for name, value in stages.items()
        },
        "reid_cache": {
            "crops_per_track": round(reid_crops_per_track, 2),
            "quota_reached": reid_crops_per_track >= reid_quota > 0,
            "crops_per_second": round(reid_crops_per_second, 2),
            "uncached_crops_per_second": round(uncached_crops_per_second, 2),
            "uncached_ms_per_second_of_video": round(uncached_reid_ms, 2),
            "saving_factor": (
                round(uncached_reid_ms / reid_ms, 1) if reid_ms > 0 else None
            ),
        },
        "pose_budget": {
            "crops_per_employee": round(pose_crops_per_employee, 2),
            "crops_total": round(pose_crops_total, 2),
            "quota_reached": pose_crops_per_employee >= pose_quota > 0,
        },
    }


def vram_verdict(peak_mib: float) -> str:
    """What a peak figure means against a 4 GiB laptop card."""
    if peak_mib <= 0:
        return "not measured on a CUDA device"
    budget = budget_mib()
    if peak_mib >= GPU_TOTAL_MIB:
        return f"**OVER the {GPU_TOTAL_MIB} MiB the card has**"
    if peak_mib >= budget:
        return f"over the {budget} MiB budget, under the {GPU_TOTAL_MIB} MiB ceiling"
    return f"inside the {budget} MiB budget"


def _machine_lines(machine: Mapping[str, Any]) -> list[str]:
    return [
        "## The machine every number came from",
        "",
        "| | |",
        "|---|---|",
        f"| GPU | {machine.get('gpu', 'no CUDA device')} "
        f"({machine.get('gpu_total_mib', '?')} MiB) |",
        f"| torch | {machine.get('torch', '?')} "
        f"(CUDA build {machine.get('torch_cuda_build', '?')}) |",
        f"| Python | {machine.get('python', '?')} |",
        f"| Platform | {machine.get('platform', '?')} |",
        f"| Commit | `{machine.get('git_commit', 'unknown')}` |",
        "",
        "A throughput figure is a claim about a specific card running specific "
        "weights over specific frames. All three are in this document, and none "
        "of them is quoted from anybody else's table (C-016).",
        "",
    ]


def _stages_lines(stages: Mapping[str, Any]) -> list[str]:
    timings = stages.get("timings", [])
    assert isinstance(timings, Sequence)
    lines = [
        "## Per stage",
        "",
        f"**Measured on:** {stages.get('material', 'unknown')}",
        "",
        "| Stage | Configuration | median | p95 | rate | VRAM added | peak | held after |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in timings:
        assert isinstance(row, Mapping)
        unit = row.get("units", "unit")
        lines.append(
            f"| {row.get('stage')} | `{row.get('detail')}` | "
            f"{row.get('median_ms', 0):.2f} ms | {row.get('p95_ms', 0):.2f} ms | "
            f"{row.get('rate_per_second', 0):.1f} {unit}/s | "
            f"{row.get('vram_added_mib', 0):.1f} MiB | "
            f"{row.get('vram_peak_mib', 0):.1f} MiB | "
            f"{row.get('vram_held_after_mib', 0):.1f} MiB |"
        )
    lines.append("")

    notes = [
        f"- **{row.get('stage')}** — {row.get('note')}"
        for row in timings
        if isinstance(row, Mapping) and row.get("note")
    ]
    if notes:
        lines += [*notes, ""]

    lines += [
        "**`VRAM added` is the stage's own cost; `peak` is what the card was "
        "holding while it ran.** They differ because the stages are measured in "
        "one process and `empty_cache()` does not always hand every block back — "
        "a stage that runs after the detector starts life with the detector's "
        "residue already reserved. Charging that residue to the stage would "
        "credit re-ID with memory it never asked for, so the difference is "
        "reported separately rather than folded in.",
        "",
        "**`held after` is the column worth reading twice.** It is what a stage "
        "is still holding once it has finished, and on a 4 GiB card that is the "
        "number that decides whether the next stage fits. A stage that peaks high "
        "and releases is affordable; one that holds is not, however fast it was.",
        "",
        "**Rates are per unit, not per second of video.** A crop rate and a frame "
        "rate are not comparable: one frame produces as many crops as there are "
        "people in it, so a re-ID cost per crop becomes a cost per frame only "
        "after multiplying by a crowd size this table does not assume.",
        "",
    ]
    return lines


def _levers_lines(levers: Mapping[str, Any]) -> list[str]:
    shipped = levers.get("shipped", {})
    assert isinstance(shipped, Mapping)
    rows = levers.get("rows", [])
    assert isinstance(rows, Sequence)

    lines = [
        "## What each lever buys",
        "",
        f"**Measured on:** {levers.get('material', 'unknown')}",
        "",
        "Shipped configuration: "
        + ", ".join(f"`{key}: {value}`" for key, value in shipped.items()),
        "",
        "One change from the shipped configuration per row, never a stack of "
        "them — a row that changed two things could not attribute its effect to "
        "either.",
        "",
    ]

    control = levers.get("control")
    if isinstance(control, Mapping):
        spread = float(control.get("spread_ms", 0) or 0)
        percent = float(control.get("spread_percent", 0) or 0)
        lines += [
            "### 0. The noise floor, measured rather than assumed",
            "",
            "The shipped configuration is run **twice — first and last** — with "
            "every other row in between. Nothing about it changes, so the gap "
            "between those two rows is drift: a laptop GPU that has been busy "
            "for several minutes is not the same instrument it was at the start.",
            "",
            "| | ms/frame |",
            "|---|---:|",
            f"| Control, before any lever moved | {control.get('first_ms', 0):.2f} |",
            f"| Control, after every lever moved | {control.get('last_ms', 0):.2f} |",
            f"| **Spread** | **{spread:.2f} ({percent:.1f}%)** |",
            "",
            f"**Read every row below against ±{spread:.2f} ms.** A lever that moves "
            f"the median by less than {spread:.2f} ms has not been shown to do "
            "anything; it has been shown to be indistinguishable from running the "
            "same code twice. This row exists because the first run of this script "
            "measured the shipped configuration four times without noticing, and "
            "those four rows spanned 53%.",
            "",
        ]

    by_lever: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        assert isinstance(row, Mapping)
        by_lever.setdefault(str(row.get("lever")), []).append(row)

    headings = {
        "imgsz": "### 1. Inference resolution",
        "batch": "### 2. Batching",
        "weights": "### 3. Model size",
        "half": "### 4. Half precision",
    }
    for lever, heading in headings.items():
        group = by_lever.get(lever)
        if not group:
            continue
        lines += [
            heading,
            "",
            "| Value | median ms/frame | fps | peak VRAM | boxes found |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in group:
            shipped_value = shipped.get(
                {"imgsz": "imgsz", "weights": "weights", "half": "half"}.get(lever, "")
            )
            mark = " *(shipped)*" if row.get("value") == shipped_value else ""
            lines.append(
                f"| {row.get('value')}{mark} | {row.get('median_ms_per_frame', 0):.2f} | "
                f"{row.get('frames_per_second') or 0:.1f} | "
                f"{row.get('vram_peak_mib', 0):.1f} MiB | {row.get('detections', 0):,} |"
            )
        lines.append("")

    if by_lever.get("weights"):
        lines += [
            "**The `boxes found` column is not an accuracy column** and must not be "
            "read as one. More boxes is not better; it is only different. What is "
            "right is measured in `docs/evaluation.md` against annotated ground "
            "truth, and a model that finds more boxes here may simply be finding "
            "more wrong ones.",
            "",
        ]

    derived = levers.get("derived", [])
    if isinstance(derived, Sequence) and derived:
        lines += [
            "### 5. Frame sampling",
            "",
            "| Stride | effective ms/frame |",
            "|---:|---:|",
        ]
        for row in derived:
            assert isinstance(row, Mapping)
            lines.append(
                f"| every {row.get('value')} | {row.get('effective_ms_per_frame', 0):.2f} |"
            )
        lines += [
            "",
            "**This table is arithmetic, not a measurement**, and is labelled so "
            "rather than dressed up as a run: a stride of N pays the detector's "
            "cost on one frame in N, exactly. What it cannot show is the cost — "
            "skipping frames changes the motion the tracker sees, and identity "
            "continuity is the thing this project sells. The throughput is free; "
            "the tracking is not.",
            "",
        ]
    return lines


def _residency_lines(residency: Mapping[str, Any]) -> list[str]:
    """Render the model-residency timeline — criterion 3, measured directly.

    This section replaces an arithmetic test that was tried first and was not
    sound: sum what each stage adds to VRAM, compare against the peak of a whole
    run, call them co-resident when the two are close. It produced 72.0 MiB
    against a 74.0 MiB sum and therefore a co-residency finding, on a card whose
    allocator never returns a peak and at a scale where both numbers are tens of
    megabytes out of four thousand. It was measuring the allocator.

    What is rendered instead is the timeline itself: every model announces when
    it takes a handle on weights and when it lets go, and the question becomes
    whether two were ever live at the same instant.
    """
    concurrent = int(residency.get("max_concurrent", 0) or 0)
    overlaps = residency.get("overlaps") or []
    events = residency.get("events") or []
    if not events:
        return []

    lines = [
        "### Do the models load and release, or sit resident together?",
        "",
        "**Measured, not inferred.** Every model wrapper announces when it takes a "
        "handle on its weights and when it lets go, and the run below is the "
        "record of those announcements in order. Co-residency is then a fact "
        "about a timeline — two models were live at the same instant or they "
        "were not — rather than an inference from two VRAM totals.",
        "",
        "An earlier version of this document did make that inference, by summing "
        "what each stage adds and comparing it against the peak of a whole run. "
        "It is recorded here because it looked convincing and was wrong: both "
        "numbers are tens of megabytes on a 4096 MiB card, CUDA's caching "
        "allocator hands freed blocks back to its own pool rather than to the "
        "driver so a peak never falls, and a stage timed after another begins "
        "life holding its predecessor's residue. The two totals came out 3% "
        "apart and the document read that as evidence of the one thing D-004 "
        "forbids.",
        "",
        "| at | stage | event | live afterwards | VRAM held |",
        "|---:|---|---|---|---:|",
    ]
    for event in events:
        if not isinstance(event, Mapping):
            continue
        live = event.get("live") or []
        lines.append(
            f"| {float(event.get('seconds', 0)):.2f} s | `{event.get('stage', '?')}` "
            f"| {event.get('event', '?')} | {', '.join(live) if live else '—'} "
            f"| {float(event.get('held_mib', 0)):.1f} MiB |"
        )

    lines += [
        "",
        f"- Most models live at any one moment: **{concurrent}**",
    ]
    if concurrent == 0:
        lines += [
            "",
            "**No model was loaded at all during this run**, which is not the "
            "criterion passing — it is the measurement failing to observe "
            "anything. An empty timeline and a disciplined one are different "
            "answers and are not collapsed into one here.",
            "",
        ]
        return lines

    if overlaps:
        pairs = "; ".join(", ".join(pair) for pair in overlaps if isinstance(pair, Sequence))
        lines += [
            f"- Stages that were live together: **{pairs}**",
            "",
            "**That is the thing D-004 says must not happen**, and it is a "
            "finding rather than a footnote: on 4096 MiB the pipeline's headroom "
            "is the assumption that only one set of weights is resident, and "
            "this run held two.",
            "",
        ]
    else:
        lines += [
            "- Stages that were live together: **none**",
            "",
            "Each stage released its weights before the next took any, which is "
            "what criterion 3 asks for. The evidence is a list of "
            "counterexamples that came back empty — a passing run produces "
            "nothing at all here, so there is no favourable number to have "
            "read the wrong way.",
            "",
        ]

    # A timeline that never saw a stage has not cleared that stage — it has
    # failed to observe it, and the two must not read the same. Pose is the one
    # this catches in practice: it runs over employee crops only (D-016), so a
    # run with nobody marked as staff never loads it and would otherwise report
    # a clean two-stage timeline as though all three had been checked.
    expected = residency.get("expected_stages") or []
    observed = set(residency.get("stages") or [])
    if isinstance(expected, Sequence):
        absent = [stage for stage in expected if stage not in observed]
        if absent:
            lines += [
                f"**Not observed in this run: {', '.join(f'`{s}`' for s in absent)}.** "
                "That is a gap in the evidence, not a pass. `pose` loads only "
                "when somebody has been marked as staff, because it runs over "
                "employee crops and nothing else (D-016), and the zone "
                "heuristic cannot see the people it targets (D-015) — so a run "
                "without `--assign G0NN=EMP001` never reaches the stage. Rerun "
                "with one to put all three stages on the timeline.",
                "",
            ]

    held = residency.get("held_after_release") or {}
    if isinstance(held, Mapping) and held:
        lines += ["**What the card was still holding once each stage let go:**", ""]
        lines += [f"- `{stage}` — {float(value):.1f} MiB" for stage, value in held.items()]
        lines += [
            "",
            "Not zero, and not expected to be: `empty_cache()` returns blocks to "
            "the allocator's pool, and the pool is what the next stage allocates "
            "out of. It is the reason the arithmetic test above could not work, "
            "and the reason this one does not use VRAM to decide anything.",
            "",
        ]
    return lines


def _endtoend_lines(run: Mapping[str, Any], stages: Mapping[str, Any] | None) -> list[str]:
    peak = float(run.get("vram_peak_mib", 0) or 0)
    lines = [
        "## End to end",
        "",
        f"**Measured on:** {run.get('source', 'unknown')}",
        "",
        "| | |",
        "|---|---|",
        f"| Frames | {run.get('frames', 0):,} over {run.get('cameras', 0)} camera(s) |",
        f"| Wall clock | {run.get('seconds', 0)} s |",
        f"| Throughput | {run.get('frames_per_second') or 0} frames/s |",
        f"| **Peak VRAM** | **{peak:.1f} MiB** of {GPU_TOTAL_MIB} — {vram_verdict(peak)} |",
        # Derived HERE from the measured peak and the configured budget, rather
        # than read from the run's stored `headroom_mib`. A derived number frozen
        # into an artefact keeps whatever constant was current when it was
        # written; this one had kept 4096 and overstated headroom by 596 MiB.
        f"| Headroom | {budget_mib() - peak:.1f} MiB against the "
        f"{budget_mib()} MiB budget |",
        "",
    ]

    # The stage-by-stage claim, checked rather than asserted. A recorded
    # residency timeline answers it directly and wins; the VRAM arithmetic is
    # the fallback for a run made before the timeline existed, and says so.
    residency = run.get("residency")
    if isinstance(residency, Mapping) and residency.get("events"):
        return lines + _residency_lines(residency) + _warning_lines(run)

    if stages:
        timings = stages.get("timings", [])
        assert isinstance(timings, Sequence)
        added = [
            float(row.get("vram_added_mib", row.get("vram_peak_mib", 0)) or 0)
            for row in timings
            if isinstance(row, Mapping)
        ]
        resident = sum(added)
        largest = max(added, default=0.0)
        if resident > 0 and peak > 0:
            lines += [
                "### Do the models load and release, or sit resident together?",
                "",
                "The criterion is that they load and release stage by stage. That is "
                "checkable rather than assertable: if every stage were resident at "
                "once, a whole run would peak at roughly the sum of what each stage "
                "adds. The added column is the right one to sum here — summing the "
                "peaks would count the same residue once per stage.",
                "",
                f"- Sum of what the stages individually add: **{resident:.1f} MiB**",
                f"- Largest single stage: **{largest:.1f} MiB**",
                f"- Peak of a whole run: **{peak:.1f} MiB**",
                "",
                (
                    f"The run peaks at {peak / resident:.0%} of the sum, so they are "
                    "not co-resident."
                    if peak < resident * 0.9
                    else (
                        f"The run peaks at {peak / resident:.0%} of the sum, which is "
                        "close enough to it to suspect they ARE co-resident. That is "
                        "the thing D-004 says must not happen, and it is a finding "
                        "rather than a footnote."
                    )
                ),
                "",
                "**This comparison is indicative, not conclusive, and the reason "
                "is in the two `Measured on` lines above.** The stages were timed "
                "on 1920x1080 real footage and the whole run on the rehearsal "
                "fixture at its own resolution, so the two columns are not the "
                "same experiment. A frame four times smaller needs a smaller "
                "activation buffer, and that difference alone can move the run "
                "peak either side of the sum. What the run peak does settle on "
                "its own is the ceiling question: it is a whole pipeline, every "
                "model it uses included, measured against 4096 MiB.",
                "",
            ]

    return lines + _warning_lines(run)


def _warning_lines(run: Mapping[str, Any]) -> list[str]:
    warnings = run.get("warnings", [])
    if not isinstance(warnings, Sequence) or not warnings:
        return []
    return ["### Warnings the run raised", "", *(f"- {w}" for w in warnings), ""]


def _history_lines(history: Sequence[Any]) -> list[str]:
    """Render the effect of a config edit — criterion 5, as two whole runs.

    A lever table measures a stage. This measures the pipeline, which is a
    different and less flattering number: the stage that a lever speeds up is
    only part of what a run does, so a 2.4x on the detector is never a 2.4x on
    the run. Reporting the stage figure as though it were the run's would be
    the most ordinary way for this document to mislead, so both are here.
    """
    groups = [
        entry
        for entry in history
        if isinstance(entry, Mapping) and isinstance(entry.get("runs"), Sequence)
    ]
    if len(groups) < 2:
        return []

    def samples(entry: Mapping[str, Any], field_name: str) -> list[float]:
        runs = entry.get("runs") or []
        return [
            float(run.get(field_name) or 0)
            for run in runs
            if isinstance(run, Mapping) and run.get(field_name)
        ]

    def median(values: Sequence[float]) -> float:
        ordered = sorted(values)
        if not ordered:
            return 0.0
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2

    groups = [entry for entry in groups if samples(entry, "frames_per_second")]
    if len(groups) < 2:
        return []

    keys = sorted({key for entry in groups for key in (entry.get("config") or {})})
    # Only the settings that actually differ belong in the table; a column that
    # is the same in every row is not what the edit changed.
    changed = [
        key
        for key in keys
        if len({str((entry.get("config") or {}).get(key)) for entry in groups}) > 1
    ]
    if not changed:
        return []

    groups = sorted(groups, key=lambda entry: median(samples(entry, "frames_per_second")))
    baseline = median(samples(groups[0], "frames_per_second"))

    lines = [
        "## What a config edit was worth",
        "",
        "Whole runs of the same pipeline over the same footage on the same "
        "machine, differing by one line of `config/models.yaml`.",
        "",
        "**Medians over repeated runs, and the runs are INTERLEAVED.** This "
        "table cost two designs before it produced a number worth printing, "
        "and both failures are the same fact about the machine. One run of "
        "each configuration gave 28.4 against 31.8 frames per second — until "
        "an unchanged configuration, measured twice, came back 42.3 and 31.8. "
        "Three runs of one configuration back to back then gave 28.5, 19.3, "
        "18.5: not noise around a value but a **steady decay**, because the "
        "laptop heats and throttles. Averaging more runs of a blocked design "
        "cannot fix that — whichever configuration ran second is measured on a "
        "hotter machine, and the drift is larger than any edit here.",
        "",
        "So the runs alternate, one configuration then the other, three times "
        "each. The trend then falls on both equally and the comparison "
        "survives it. **The absolute figures below are lower than this "
        "pipeline's best** for the same reason: they were taken on a "
        "thermally saturated laptop, deliberately, because that is the "
        "condition under which the two configurations can be compared at all.",
        "",
        "| " + " | ".join(changed) + " | runs | median frames/s | spread | peak VRAM |",
        "|" + "---|" * (len(changed) + 4),
    ]
    for entry in groups:
        config = entry.get("config") or {}
        fps = samples(entry, "frames_per_second")
        middle = median(fps)
        spread = (max(fps) - min(fps)) / middle * 100 if middle and len(fps) > 1 else 0.0
        gain = f" ({middle / baseline:.2f}x)" if baseline and entry is not groups[0] else ""
        lines.append(
            "| "
            + " | ".join(f"`{config.get(key)}`" for key in changed)
            + f" | {len(fps)} | {middle:.1f}{gain} "
            + (f"| {spread:.0f}% " if len(fps) > 1 else "| — ")
            + f"| {median(samples(entry, 'vram_peak_mib')):.1f} MiB |"
        )

    best = median(samples(groups[-1], "frames_per_second"))
    worst_spread = max(
        (
            (max(s) - min(s)) / median(s) * 100
            for s in (samples(entry, "frames_per_second") for entry in groups)
            if len(s) > 1 and median(s)
        ),
        default=0.0,
    )
    effect = (best / baseline - 1) * 100 if baseline else 0.0
    lines += [
        "",
        (
            f"**The effect ({effect:.0f}%) is larger than the drift "
            f"({worst_spread:.0f}%), so it is a result.**"
            if effect > worst_spread
            else (
                f"**The effect ({effect:.0f}%) is not larger than the drift "
                f"({worst_spread:.0f}%) and is therefore NOT a result** — the "
                "edit may still be right for the reasons the stage table gives, "
                "but this run cannot be the evidence for it."
            )
        ),
        "",
        "**The run gains less than the stage does, and that is the honest "
        "number.** The lever table above measures the detector alone; a run "
        "also decodes video, tracks, maps to the floor, embeds, resolves "
        "identities and estimates pose, and none of that got faster. A stage "
        "figure quoted as a pipeline figure is the most ordinary way a "
        "document like this one misleads, so both are here and they disagree "
        "on purpose.",
        "",
    ]
    return lines


def _budget_lines(budget: Mapping[str, Any]) -> list[str]:
    """Render the composed cost model — the four levers that are not sweeps."""
    base = budget.get("base")
    if not isinstance(base, Mapping):
        return []
    scenario = base.get("scenario", {})
    assert isinstance(scenario, Mapping)
    stages = base.get("ms_per_second_of_video", {})
    assert isinstance(stages, Mapping)
    share = base.get("share", {})
    assert isinstance(share, Mapping)
    total = float(base.get("total_ms_per_second_of_video", 0) or 0)

    lines = [
        "## What a second of video costs",
        "",
        "**This section is arithmetic over the measured per-unit costs above, "
        "not a separate run.** Four of the brief's levers — detection "
        "frequency, pose frequency, re-ID frequency and embedding caching — do "
        "not change what a unit costs. They change how many units there are, "
        "and how many units there are is a property of a shop rather than of "
        "this laptop: how many people stand in frame, how long each stays, how "
        "many of them work there. Sweeping them against the fixture would have "
        "measured five synthetic walkers and reported it as a finding (D-010).",
        "",
        "So the shop is declared instead, and every number below can be "
        "recomputed against a different one:",
        "",
        "| assumption | value |",
        "|---|---:|",
        f"| Video frame rate | {float(scenario.get('video_fps', 0)):.0f} fps |",
        f"| People in frame | {float(scenario.get('people_in_frame', 0)):.0f} |",
        f"| Mean time a person stays | {float(scenario.get('mean_track_seconds', 0)):.0f} s |",
        f"| Employees | {float(scenario.get('employees', 0)):.0f} |",
        f"| Length of the run | {float(scenario.get('run_seconds', 0)):.0f} s |",
        "",
        "**None of those five is measured.** This project has never seen a "
        "shop, and the fixture is not one.",
        "",
        "### Where the second goes",
        "",
        "| stage | ms per second of video | share |",
        "|---|---:|---:|",
    ]
    for name in ("detection", "tracking", "reid", "pose"):
        lines.append(
            f"| {name} | {float(stages.get(name, 0)):.1f} ms "
            f"| {float(share.get(name, 0)):.0f}% |"
        )
    verdict = (
        f"**{total:.0f} ms of work per second of video** — "
        + (
            f"faster than real time, with {float(base.get('realtime_margin', 0)):.0f} ms "
            "of the second unspent"
            if base.get("realtime")
            else f"slower than real time by {-float(base.get('realtime_margin', 0)):.0f} ms"
        )
    )
    lines += ["", verdict, ""]

    # The finding, derived rather than typed, so it cannot survive a rerun that
    # contradicts it. Which stage dominates decides which levers can matter at
    # all, and on these numbers the answer is not the one the brief's ordering
    # implies.
    ranked = sorted(
        ((float(share.get(name, 0)), name) for name in stages),
        reverse=True,
    )
    if ranked and total:
        top_share, top_name = ranked[0]
        tail = [name for value, name in ranked[1:] if value < 5.0]
        lines += [
            f"**{top_name.capitalize()} is {top_share:.0f}% of the second**, which "
            "decides what the remaining levers can be worth before any of them "
            "is turned. "
            + (
                f"{', '.join(tail)} together account for under "
                f"{sum(value for value, _ in ranked[1:] if value < 5.0):.0f}%, so "
                "a knob that halves one of them cannot move the total by a "
                "figure anybody would notice — and the levers with the sharpest "
                "non-performance costs are exactly those. "
                if tail
                else ""
            )
            + "That is the useful result here: the order to optimise in is not "
            "the order the brief lists, it is the order this table ranks.",
            "",
        ]

    cache = base.get("reid_cache")
    if isinstance(cache, Mapping):
        factor = cache.get("saving_factor")
        lines += [
            "### Lever 8 — caching embeddings",
            "",
            "The cache is not a planned optimisation; it is already how the "
            "stage works, and this is what it is worth. A track is embedded "
            f"**{float(cache.get('crops_per_track', 0)):.0f} times in its whole "
            "life**, not once per frame it appears in, and the running mean "
            "over those samples is also the more stable description (D-014).",
            "",
            "| | crops per second of video | ms per second of video |",
            "|---|---:|---:|",
            f"| As shipped | {float(cache.get('crops_per_second', 0)):.1f} "
            f"| {float(stages.get('reid', 0)):.1f} ms |",
            f"| Every person, every frame | "
            f"{float(cache.get('uncached_crops_per_second', 0)):.1f} "
            f"| {float(cache.get('uncached_ms_per_second_of_video', 0)):.1f} ms |",
            "",
        ]
        if factor:
            dwell = float(scenario.get("mean_track_seconds", 0) or 0)
            lines += [
                f"**{float(factor):.0f}x at this scenario**, and the two rows do "
                "not merely differ in size — they answer to different things. "
                "Uncached, the cost is people-in-frame times the frame rate: it "
                "does not care how long anybody stays, because it pays again "
                "for every frame they are in. Cached, the cost is arrivals "
                "times a quota, so the longer each person stays the fewer "
                "arrive per second and the *cheaper* the stage gets.",
                "",
                f"The saving therefore grows with dwell rather than holding at "
                f"{float(factor):.0f}x: at a {dwell:.0f} s visit it is "
                f"{float(factor):.0f}x, and at {dwell * 2:.0f} s it is about "
                f"{float(factor) * 2:.0f}x. This matters because the uncached "
                f"row is {float(cache.get('uncached_ms_per_second_of_video', 0)):.0f} ms "
                "of work per second of video on its own — the cache is not a "
                "tuning nicety here, it is the difference between a pipeline "
                "that keeps up with its footage and one that does not.",
                "",
            ]
        if not cache.get("quota_reached"):
            lines += [
                "Note that the quota is **not** reached in this scenario — a "
                "person does not stay long enough to be sampled "
                f"`samples_per_track` times, so the stage embeds "
                f"{float(cache.get('crops_per_track', 0)):.0f} crops rather than "
                "its configured maximum. Raising the quota would cost nothing "
                "here and would also buy nothing.",
                "",
            ]

    for key, title, blurb in (
        (
            "frame_stride",
            "Lever 3 — detection frequency (`detector.frame_stride`)",
            "Detection and tracking both scale with it exactly, because both "
            "run per processed frame. What the table cannot show is the cost: "
            "a stride of N gives the tracker N-times-larger gaps to associate "
            "across, and identity continuity is the thing this project sells.",
        ),
        (
            "reid_samples_per_track",
            "Lever 7 — re-ID frequency (`reid.samples_per_track`)",
            "Fewer samples is a cheaper and worse mean. The spike's reason for "
            "averaging at all was that a single crop may have caught somebody "
            "mid-stride or half occluded (D-014), so this knob trades "
            "embedding cost against how representative the identity is — and "
            "this table can only see one of those two.",
        ),
        (
            "pose_samples_per_track",
            "Lever 6 — pose frequency (`activity.samples_per_track`)",
            "The cheapest column here and the one with the sharpest cost. "
            "Activity summaries count SAMPLES, never seconds or shares "
            "(D-016), so halving the samples halves the evidence behind every "
            "employee observation the dashboard shows.",
        ),
    ):
        rows = budget.get(key)
        if not isinstance(rows, Sequence) or not rows:
            continue
        lines += [
            f"### {title}",
            "",
            "| value | ms per second of video | vs shipped |",
            "|---:|---:|---:|",
        ]
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            cost = float(row.get("total_ms_per_second_of_video", 0) or 0)
            marker = " *(shipped)*" if row.get("shipped") else ""
            delta = f"{cost / total:.2f}x" if total else "—"
            lines.append(f"| {row.get('value')}{marker} | {cost:.1f} ms | {delta} |")
        lines += ["", blurb, ""]

    return lines


def build_pipeline_report(data: Mapping[str, Any]) -> str:
    """Render the whole of `docs/benchmarks/pipeline.md`."""
    lines = [
        "# Pipeline performance — measured on this machine",
        "",
        "> Generated by `python scripts/benchmark.py all`. Do not edit by hand.",
        "",
        f"**Generated:** {data.get('generated_at', 'unknown')}",
        "",
        "This document answers **what the pipeline costs**. What it gets *right* is "
        "a separate question with a separate document, `docs/evaluation.md`, and the "
        "two are kept apart on purpose: a fast wrong answer and a slow right one are "
        "different problems, and one table reporting both invites reading a "
        "throughput gain as an improvement.",
        "",
    ]

    machine = data.get("machine")
    if isinstance(machine, Mapping):
        lines += _machine_lines(machine)

    stages = data.get("stages")
    if isinstance(stages, Mapping):
        lines += _stages_lines(stages)

    levers = data.get("levers")
    if isinstance(levers, Mapping):
        lines += _levers_lines(levers)

    budget = data.get("budget")
    if isinstance(budget, Mapping):
        lines += _budget_lines(budget)

    history = data.get("endtoend_history")
    if isinstance(history, Sequence) and not isinstance(history, str):
        lines += _history_lines(history)

    run = data.get("endtoend")
    if isinstance(run, Mapping):
        lines += _endtoend_lines(run, stages if isinstance(stages, Mapping) else None)

    if not any(
        isinstance(data.get(k), Mapping) for k in ("stages", "levers", "budget", "endtoend")
    ):
        lines += [
            "Nothing has been measured yet. Run `python scripts/benchmark.py all`.",
            "",
        ]

    lines += [
        "## What this document does not say",
        "",
        "- **Nothing about accuracy.** A faster configuration is not a better one, "
        "and the `boxes found` column above is a cost signal, not a score.",
        "- **Nothing about a shop.** The end-to-end figure is measured on the "
        "synthetic rehearsal fixture, because it is the only two-camera run that "
        "exists (D-010). It says what the orchestration costs on this laptop.",
        "- **Nothing about anybody else's hardware.** Every figure is from one "
        "RTX 3050 Laptop with 4096 MiB, and would be a different number on a card "
        "that is not that one.",
        "",
    ]
    return "\n".join(lines)
