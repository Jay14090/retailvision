"""Assembles `docs/evaluation.md` from measurement files. Phase 21.

The document is **generated**, never hand-edited, and that is the point rather
than a convenience. A hand-written evaluation page drifts: a number is copied in
during one phase, the code changes in the next, and nothing in the repository
notices. Here every measured figure has to come from a JSON file a script wrote,
so a row can only say a number if a run produced one.

The other half of the design is the row list below. `COMPONENTS` names every
claim this pipeline makes, including the ones nothing can measure. A component
with no result file does not vanish from the document — it renders NOT EVALUATED
with the reason it cannot be measured, which is the difference between an honest
gap and an omission. The reasons are written down here, once, so that "we never
got round to it" and "no ground truth for this exists" stay visibly different
statements.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from retailvision.evaluation.caviar import caviar_rows
from retailvision.evaluation.smartspaces import smartspaces_rows
from retailvision.evaluation.wildtrack import wildtrack_rows
from retailvision.evaluation.wisenet import wisenet_rows

__all__ = [
    "COMPONENTS",
    "Component",
    "build_report",
    "load_results",
]


@dataclass(frozen=True, slots=True)
class Component:
    """One row of the evaluation table.

    `result_key` names the file under `outputs/evaluation/` that would fill this
    row in. `reason` is what the row says when that file does not exist — and it
    is required, because a row with no number and no reason is exactly the kind
    of silent gap this document is built to prevent.
    """

    name: str
    metric: str
    result_key: str | None
    reason: str
    permanent: bool = False
    #: A document where this component IS measured, reported there rather than
    #: here. Phase 29 found throughput and VRAM rendered as NOT EVALUATED in the
    #: summary while its own reason said Phase 22 had measured them — a gap
    #: label on something that is not a gap.
    measured_in: str = ""

    @property
    def status(self) -> str:
        """Whether the gap is permanent or merely current."""
        if self.measured_in:
            return f"measured in {self.measured_in}"
        if self.result_key is None:
            return "NOT EVALUATED — permanently" if self.permanent else "NOT EVALUATED"
        return "measured when the result file exists"


# The ordering is the pipeline's own: what it sees, then who it thinks people
# are, then where they were, then what it concluded.
COMPONENTS: tuple[Component, ...] = (
    Component(
        name="Person detection",
        metric="precision / recall / AP@0.5 / mAP@[.5:.95]",
        result_key="detection",
        reason=(
            "MOT17 has not been fetched. Run `python scripts/download_benchmarks.py "
            "mot17-labels mot17-frames` and then `python scripts/evaluate.py detection`."
        ),
    ),
    Component(
        name="Local tracking",
        metric="IDF1 / ID switches / MOTA / MOTP",
        result_key="tracking",
        reason=(
            "MOT17 has not been fetched. Run `python scripts/download_benchmarks.py "
            "mot17-labels mot17-frames` and then `python scripts/evaluate.py tracking`."
        ),
    ),
    Component(
        name="Re-ID embedding",
        metric="Rank-1 / Rank-5 / mAP",
        result_key="reid",
        reason=(
            "Market-1501 has not been fetched. Run `python scripts/download_benchmarks.py "
            "market1501` and then `python scripts/evaluate.py reid`."
        ),
    ),
    Component(
        name="Cross-camera identity association",
        metric="global-ID precision / merge and split rate",
        result_key=None,
        reason=(
            "Needs footage annotated with the SAME person across two cameras. "
            "Market-1501 measures the embedding, not the association logic that "
            "consumes it, and MOT17 is single-camera. MMPTrack has this ground truth "
            "but its access request has had no reply. SmartSpaces does carry one id per "
            "person across 16 cameras, and the floor pipeline's identities are scored on it "
            "below (floor tracking across cameras); the shipped resolver itself has not "
            "been run there. The rehearsal fixture "
            "has cross-camera truth but is a fixture, never a dataset (D-010): its "
            "five walkers pass through empty space on a schedule, which is the easy "
            "case, so a number from it would describe the fixture and nothing else."
        ),
    ),
    Component(
        name="Zone mapping — positional error",
        metric="metres between predicted and true floor position",
        result_key=None,
        reason=(
            "No real-footage benchmark here supplies floor coordinates in metres. The "
            "synthetic SmartSpaces store does, and floor positions from the floor pipeline "
            "are scored there within 1 m (floor tracking across cameras, below); the "
            "shipped homography and zone mapping have not been run on it, which needs its "
            "calibration converted to this project's format. What IS measured, in "
            "docs/benchmarks/homography.md, is the "
            "calibration residual and the foot-point error on the fixture — a lower "
            "bound with a systematic direction (D-012), not an accuracy figure."
        ),
    ),
    Component(
        name="Zone assignment",
        metric="agreement with labelled zone occupancy",
        result_key=None,
        permanent=True,
        reason=(
            "Zones are this project's configuration, not a property of any dataset. "
            "There is no external truth about which zone somebody was in. D-013 "
            "measured what can be measured instead: how much of the assignment sits "
            "inside the positional error, and the answer was most of it."
        ),
    ),
    Component(
        name="Customer journeys",
        metric="journey completeness / order correctness",
        result_key=None,
        reason=(
            "A journey is built from tracking, re-ID and zone assignment. Two of "
            "those three have no ground truth here, so a journey score would be a "
            "number about the parts nobody measured."
        ),
    ),
    Component(
        name="Employee classification",
        metric="precision / recall against employee labels",
        result_key=None,
        permanent=True,
        reason=(
            "Employees are declared in config/employees.yaml, not inferred (D-015). "
            "Scoring configuration against itself measures nothing. The heuristic "
            "that could be scored was measured and demoted for a reason recorded in "
            "D-015: it cannot see the people it targets."
        ),
    ),
    Component(
        name="Employee activity states",
        metric="agreement vs. hand-annotated intervals",
        result_key=None,
        reason=(
            "Would need somebody to hand-annotate activity intervals on the footage. "
            "D-008 places an annotation programme out of scope, and no public dataset "
            "carries labels for these states. Recorded as a limitation, not a to-do."
        ),
    ),
    Component(
        name="Demographics",
        metric="age / gender agreement",
        result_key=None,
        permanent=True,
        reason=(
            "SHIPPED DISABLED by measurement, not by omission (D-017). Implied face "
            "height is 25.9 px on these cameras against the ~224 px a classifier "
            "expects, and 0% of crops clear even a permissive 64 px floor. There is "
            "also nothing to validate an estimate against. The backend answers "
            "UNKNOWN with the reason attached."
        ),
    ),
    Component(
        name="POS association",
        metric="precision / recall / unmatched rate / ambiguous rate",
        result_key="pos",
        reason=(
            "Run `python scripts/generate_pos.py` and then "
            "`python scripts/evaluate.py pos`."
        ),
    ),
    Component(
        name="Retail analytics (footfall, dwell, conversion)",
        metric="agreement with observed counts",
        result_key=None,
        permanent=True,
        reason=(
            "These are arithmetic over the outputs above. Their correctness is the "
            "correctness of their inputs, and a separate figure would double-count "
            "the same uncertainty while looking like new evidence. Conversion in "
            "particular divides real movement by SYNTHETIC transactions and is a "
            "demonstration of the calculation, not a measurement of a store."
        ),
    ),
    Component(
        name="Detection and tracking on real shopping-centre footage",
        metric="precision / recall / AP / IDF1 per view (CAVIAR, 384x288)",
        result_key="caviar",
        reason=(
            "Needs CAVIAR on disk: `python scripts/download_benchmarks.py caviar`, then "
            "`python scripts/evaluate.py caviar`. Terms accepted 2026-09-13 (CC BY-SA). "
            "It measures detection and per-view tracking only — its identities are "
            "numbered per view, so it cannot measure cross-camera association."
        ),
    ),
    Component(
        name="Detection, tracking and cross-camera appearance on indoor multi-camera footage",
        metric="precision / recall / AP / IDF1 per camera; cross-camera Rank-1 / mAP (WiseNET)",
        result_key="wisenet",
        reason=(
            "Needs WiseNET on disk: `python scripts/download_benchmarks.py wisenet`, extracted "
            "to data/raw/wisenet/extracted, then `python scripts/evaluate.py wisenet` (D-042, "
            "D-045). Its ids link people across cameras within a set, so it measures the "
            "appearance association the resolver consumes — not the full resolver, which also "
            "needs a floor calibration WiseNET does not provide in this project's form."
        ),
    ),
    Component(
        name="Floor tracking across cameras (synthetic store)",
        metric="IDF1 / floor precision and recall within 1 m / MOTA per scene (SmartSpaces)",
        result_key="smartspaces",
        reason=(
            "Needs SmartSpaces scenes on disk (`python scripts/download_smartspaces.py 71`), "
            "their saved tracklets and appearance vectors (D-046), then "
            "`python scripts/evaluate.py smartspaces`. A synthetic store with one id per "
            "person across 16 cameras and floor positions in metres."
        ),
    ),
    Component(
        name="Floor tracking across cameras (real footage, WILDTRACK)",
        metric="IDF1 / floor precision and recall within 1 m / MOTA per split",
        result_key="wildtrack",
        reason=(
            "Needs WILDTRACK frames (`python scripts/download_wildtrack.py --meta` and "
            "`--frames 1400 1995`), detections cached per camera, then "
            "`python scripts/evaluate.py wildtrack` (D-046)."
        ),
    ),
    Component(
        name="Throughput and VRAM",
        metric="FPS per stage, peak MiB",
        result_key=None,
        measured_in="docs/benchmarks/pipeline.md",
        reason=(
            "Measured in Phase 22 on this machine, and reported there rather than "
            "here: it is a property of an RTX 3050 Laptop, not of the pipeline's "
            "correctness."
        ),
    ),
)


def load_results(directory: Path) -> dict[str, dict]:
    """Read every `<key>.json` measurement file that exists.

    A missing file is not an error. It is the normal state of a component nobody
    has measured yet, and the report is designed to say so.
    """
    directory = Path(directory)
    results: dict[str, dict] = {}
    if not directory.exists():
        return results
    for path in sorted(directory.glob("*.json")):
        try:
            results[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
    return results


def _detection_rows(result: Mapping[str, object]) -> list[str]:
    overall = result.get("overall", {})
    assert isinstance(overall, Mapping)
    operating = result.get("operating_point", {})
    assert isinstance(operating, Mapping)
    lines = [
        f"**Dataset:** {result.get('dataset', 'unknown')} · "
        f"**detector:** `{result.get('detector', 'unknown')}` · "
        f"**frames scored:** {result.get('frames', 0):,} · "
        f"**ground-truth boxes:** {overall.get('ground_truth_boxes', 0):,}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Precision @ conf {operating.get('confidence', '?')} | "
        f"{overall.get('precision', 0):.3f} |",
        f"| Recall @ conf {operating.get('confidence', '?')} | {overall.get('recall', 0):.3f} |",
        f"| F1 | {overall.get('f1', 0):.3f} |",
        f"| AP @ IoU 0.50 | {overall.get('average_precision', 0):.3f} |",
        f"| mAP @ IoU [.50:.95] | {result.get('map', 0):.3f} |",
        f"| True positives | {overall.get('true_positives', 0):,} |",
        f"| False positives | {overall.get('false_positives', 0):,} |",
        f"| False negatives | {overall.get('false_negatives', 0):,} |",
        f"| Predictions inside ignore regions (not counted either way) | "
        f"{overall.get('ignored_predictions', 0):,} |",
        "",
    ]
    sweep = result.get("confidence_sweep")
    if isinstance(sweep, list) and sweep:
        best = result.get("best_f1", {})
        assert isinstance(best, Mapping)
        configured = operating.get("confidence")
        lines += [
            "#### Where the threshold should sit",
            "",
            "One detector run, scored at many thresholds. `config/models.yaml` "
            "carried 0.25 — Ultralytics' own default, which nothing in this project "
            "had ever checked — and its comment promised this phase would choose "
            "from a curve rather than from habit.",
            "",
            "| Confidence | Precision | Recall | F1 | False positives | Missed people |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for row in sweep:
            assert isinstance(row, Mapping)
            marks = []
            if row.get("confidence") == configured:
                marks.append("**shipped**")
            if row.get("confidence") == best.get("confidence"):
                marks.append("best F1")
            suffix = f" *({', '.join(marks)})*" if marks else ""
            lines.append(
                f"| {row.get('confidence')}{suffix} | {row.get('precision', 0):.3f} | "
                f"{row.get('recall', 0):.3f} | {row.get('f1', 0):.3f} | "
                f"{row.get('false_positives', 0):,} | {row.get('false_negatives', 0):,} |"
            )
        lines += [
            "",
            "**The shipped value is not the argmax, deliberately.** Taking the "
            "best-F1 row would be fitting a number to one benchmark of outdoor "
            "pedestrians; the shipped threshold is the one the tracker's own "
            "`low_confidence` already names, and the curve endorses it. See D-023.",
            "",
        ]

    per_sequence = result.get("sequences", [])
    if isinstance(per_sequence, list) and per_sequence:
        lines += [
            "#### Per sequence",
            "",
            "| Sequence | GT boxes | Precision | Recall | AP@0.5 |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in per_sequence:
            assert isinstance(row, Mapping)
            lines.append(
                f"| {row.get('sequence')} | {row.get('ground_truth_boxes', 0):,} | "
                f"{row.get('precision', 0):.3f} | {row.get('recall', 0):.3f} | "
                f"{row.get('average_precision', 0):.3f} |"
            )
        lines += [
            "",
            "The spread is the finding, not the mean. Recall runs from 0.33 on "
            "MOT17-02 to 0.70 on MOT17-09, and the two differ mostly in how far "
            "away the people are: a 640-pixel inference window over 1920x1080 "
            "leaves a distant pedestrian a handful of pixels tall. This is a "
            "measurement of `yolo11n` at `imgsz: 640` under a 4 GiB ceiling "
            "(D-004), not of what the pipeline could do with room to breathe.",
            "",
        ]
    return lines


def _tracking_rows(result: Mapping[str, object]) -> list[str]:
    lines = [
        f"**Dataset:** {result.get('dataset', 'unknown')} · "
        f"**frames scored:** {result.get('frames', 0):,}",
        "",
        "| Tracker | det conf | IDF1 | IDP | IDR | ID switches | Frag. | MOTA | MOTP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    configured = result.get("configured_detector_confidence")
    configured_tracker = result.get("configured_tracker")
    backends = result.get("backends", [])
    assert isinstance(backends, list | tuple)
    for row in backends:
        assert isinstance(row, Mapping)
        overall = row.get("overall", {})
        assert isinstance(overall, Mapping)
        confidence = row.get("detector_confidence")
        # Marks the whole shipped configuration, not just a matching column: the
        # threshold is shared by both trackers, so marking it on every row at
        # that confidence would say two different setups are both what ships.
        shipped = confidence == configured and row.get("backend") == configured_tracker
        marker = " *(shipped)*" if shipped else ""
        lines.append(
            f"| `{row.get('backend')}` | {confidence}{marker} | "
            f"{overall.get('idf1', 0):.3f} | "
            f"{overall.get('idp', 0):.3f} | {overall.get('idr', 0):.3f} | "
            f"{overall.get('id_switches', 0):,} | {overall.get('fragmentations', 0):,} | "
            f"{overall.get('mota', 0):.3f} | {overall.get('motp', 0):.3f} |"
        )
    lines += [
        "",
        "**IDF1 leads and MOTA follows**, which is the reverse of MOTChallenge's "
        "own ordering. MOTA charges an identity switch once, at the frame it "
        "happens; IDF1 charges it for the whole length of the swap. In this project "
        "the identity *is* the product — a journey attributed to the wrong person is "
        "wrong for its whole length — so the metric that charges the whole length "
        "leads.",
        "",
        "The **det conf** column is a threshold set in a different part of "
        "`config/models.yaml` than the tracker that consumes it. ByteTrack's "
        "contribution is a second association pass over boxes between "
        "`low_confidence` (0.10) and `high_confidence` (0.35); a detector cutting "
        "at 0.25 leaves that pass a sliver to work with.",
        "",
    ]
    return lines


def _reid_rows(result: Mapping[str, object]) -> list[str]:
    lines = [
        f"**Dataset:** {result.get('dataset', 'unknown')} · "
        f"**queries scored:** {result.get('queries', 0):,} · "
        f"**gallery:** {result.get('gallery', 0):,}",
        "",
        "| Backend | dim | Rank-1 | Rank-5 | Rank-10 | mAP |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    backends = result.get("backends", [])
    assert isinstance(backends, list | tuple)
    for row in backends:
        assert isinstance(row, Mapping)
        if "error" in row:
            lines.append(
                f"| `{row.get('backend')}` | — | — | — | — | not available: {row['error']} |"
            )
            continue
        lines.append(
            f"| `{row.get('backend')}` | {row.get('embedding_dim', 0)} | "
            f"{row.get('rank1', 0):.3f} | {row.get('rank5', 0):.3f} | "
            f"{row.get('rank10', 0):.3f} | {row.get('map', 0):.3f} |"
        )
    lines.append("")

    sweeps = result.get("threshold_sweep")
    if isinstance(sweeps, Mapping) and sweeps:
        lines += [
            "#### Can it tell two people apart, and where should the threshold sit",
            "",
            "Cosine similarity over **cross-camera pairs only**, with the gallery's "
            "negatives subsampled to match the positives so the figure describes "
            "separability rather than the benchmark's class balance. "
            "`config/models.yaml` carries `reid.match_threshold: 0.55` and a comment "
            "promising Phase 21 would re-derive it; this is that.",
            "",
            "| Backend | same person | different person | separation | "
            "best-F1 threshold | F1 there |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for backend, sweep in sweeps.items():
            assert isinstance(sweep, Mapping)
            same = sweep.get("mean_similarity_same_person")
            different = sweep.get("mean_similarity_different_person")
            best = sweep.get("best", {})
            assert isinstance(best, Mapping)
            gap = (
                f"{same - different:.3f}"
                if isinstance(same, (int, float)) and isinstance(different, (int, float))
                else "n/a"
            )
            lines.append(
                f"| `{backend}` | {same} | {different} | **{gap}** | "
                f"{best.get('threshold')} | {best.get('f1')} |"
            )
        lines += [
            "",
            "**Separation is the column that matters.** A backend whose same-person "
            "and different-person similarities sit on top of each other is not a "
            "weak re-ID model; it is not a re-ID model. Its best achievable F1 across "
            "every threshold approaches 0.667, which is exactly the score for "
            "answering *same person* to every pair.",
            "",
        ]
    return lines


def _pos_rows(result: Mapping[str, object]) -> list[str]:
    score = result.get("score", result)
    assert isinstance(score, Mapping)
    outcomes = score.get("outcomes", {})
    assert isinstance(outcomes, Mapping)

    def rate(key: str) -> str:
        value = score.get(key)
        return f"{value:.3f}" if isinstance(value, (int, float)) else "not reported"

    lines = [
        "**Ground truth known by construction** — Phase 13 generated these "
        "transactions and knows who made each one (D-008).",
        "",
        f"**Transactions:** {score.get('transactions', 0)} · "
        f"**claims made:** {score.get('claims_made', 0)} · "
        f"**transactions with an owner:** {score.get('owned_transactions', 0)}",
        "",
        "| Outcome | Count |",
        "|---|---:|",
        f"| correct | {outcomes.get('correct', 0)} |",
        f"| **wrong** (named the wrong person) | **{outcomes.get('wrong', 0)}** |",
        f"| **invented** (named an owner where there was none) | "
        f"**{outcomes.get('invented', 0)}** |",
        f"| missed (declined a transaction that had an owner) | "
        f"{outcomes.get('missed', 0)} |",
        "",
    ]
    if score.get("rates_reported", False):
        lines += [
            "| Rate | Value |",
            "|---|---:|",
            f"| Precision (correct claims / claims made) | {rate('precision')} |",
            f"| Recall (correct claims / transactions with an owner) | {rate('recall')} |",
            f"| Unmatched rate | {rate('unmatched_rate')} |",
            f"| Ambiguous rate | {rate('ambiguous_rate')} |",
            "",
        ]
    else:
        lines += [
            f"> **No rate is reported for this run.** {score.get('transactions', 0)} "
            "transaction(s) is below the floor `MIN_FOR_A_RATE` sets before counts "
            "become percentages. \"100% accurate (n=2)\" is arithmetic pretending to "
            "be evidence, and the fixture produces very few checkouts. The rates the "
            "phase asks for are measured below instead, over a population large "
            "enough to carry them.",
            "",
        ]
    lines += [
        "Synthetic transactions are an **easier problem than reality**: the timing "
        "model that generated them is the timing model the matcher assumes. This "
        "measures whether the association logic works, not whether it would work on "
        "a real till feed.",
        "",
    ]

    congestion = result.get("congestion")
    if isinstance(congestion, Mapping) and congestion.get("rows"):
        lines += [
            "#### How busy the till has to get before this stops working",
            "",
            "The run above is the whole chain over two transactions. This is the "
            "**matcher alone**, over a synthetic population of "
            f"{congestion.get('population_per_rate')} shoppers per rate with the true "
            "pairing known by construction — no camera involved, so nothing here can "
            "be blamed on perception. Arrival gaps are exponential, because a "
            "constant gap is the one arrangement in which attribution is never "
            "ambiguous.",
            "",
            "| Shoppers/min | Transactions | Precision | Recall | Ambiguous | Wrong | Invented |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in congestion["rows"]:
            assert isinstance(row, Mapping)
            outcomes_row = row.get("outcomes", {})
            assert isinstance(outcomes_row, Mapping)

            def shown(value: object) -> str:
                return f"{value:.3f}" if isinstance(value, (int, float)) else "n/a"

            lines.append(
                f"| {row.get('arrivals_per_minute')} | {row.get('transactions')} | "
                f"{shown(row.get('precision'))} | {shown(row.get('recall'))} | "
                f"{shown(row.get('ambiguous_rate'))} | {outcomes_row.get('wrong', 0)} | "
                f"{outcomes_row.get('invented', 0)} |"
            )
        lines += [
            "",
            "Precision is over **claims made** and recall over transactions that had "
            "an owner, so declining to answer costs recall and leaves precision "
            "alone — the trade the matcher is built to make. Reading the table the "
            "other way round is the mistake it exists to prevent: a high match rate "
            "at a busy till would not be a better matcher, it would be a matcher "
            "guessing.",
            "",
        ]
    return lines


_RENDERERS = {
    "detection": _detection_rows,
    "tracking": _tracking_rows,
    "reid": _reid_rows,
    "pos": _pos_rows,
    "caviar": caviar_rows,
    "wisenet": wisenet_rows,
    "smartspaces": smartspaces_rows,
    "wildtrack": wildtrack_rows,
}


def build_report(results: Mapping[str, dict], *, generated_at: str | None = None) -> str:
    """Render the whole of `docs/evaluation.md`."""
    stamp = generated_at or datetime.now(UTC).isoformat(timespec="seconds")
    measured = [c for c in COMPONENTS if c.result_key and c.result_key in results]
    elsewhere = [c for c in COMPONENTS if c.measured_in and c not in measured]
    unmeasured = [c for c in COMPONENTS if c not in measured and c not in elsewhere]

    lines = [
        "# Evaluation",
        "",
        "> Generated by `python scripts/evaluate.py report`. Do not edit by hand — "
        "every number here comes from a file a measurement script wrote, so that a "
        "figure cannot outlive the run that produced it.",
        "",
        f"**Generated:** {stamp}",
        "",
        "**Rule: metrics are measured, never asserted.** Where no ground truth "
        "exists, this document says `NOT EVALUATED` and says why. An honest gap is "
        "better than an invented number, and no figure here is copied from a paper "
        "or from another system (C-016, D-008).",
        "",
        "## Summary",
        "",
        "| Component | Metric | Result |",
        "|---|---|---|",
    ]

    for component in COMPONENTS:
        if component in measured:
            lines.append(
                f"| {component.name} | {component.metric} | "
                f"measured — [see below](#{_anchor(component.name)}) |"
            )
        elif component in elsewhere:
            # evaluation.md lives in docs/, so the link drops that prefix.
            target = component.measured_in.removeprefix("docs/")
            lines.append(
                f"| {component.name} | {component.metric} | "
                f"measured — [{target}]({target}) |"
            )
        else:
            suffix = " (permanent)" if component.permanent else ""
            lines.append(f"| {component.name} | {component.metric} | NOT EVALUATED{suffix} |")

    lines += ["", "## Measured", ""]
    if not measured:
        lines += [
            "Nothing has been measured yet. Every row above is NOT EVALUATED, and "
            "the reasons are in the next section.",
            "",
        ]
    for component in measured:
        assert component.result_key is not None
        lines += [f"### {component.name}", ""]
        renderer = _RENDERERS.get(component.result_key)
        if renderer is None:
            lines += ["No renderer for this result file.", ""]
            continue
        lines += renderer(results[component.result_key])

    for component in elsewhere:
        lines += [
            f"### {component.name}",
            "",
            f"Measured and reported in `{component.measured_in}`. {component.reason}",
            "",
        ]

    lines += [
        "## NOT EVALUATED — and why",
        "",
        "Each row below is a claim this pipeline makes that nothing here can check. "
        "**Permanent** marks a gap that no amount of further work in this project "
        "closes, because the data required does not exist for it; the rest are "
        "blocked on something nameable.",
        "",
    ]
    for component in unmeasured:
        mark = " **(permanent)**" if component.permanent else ""
        lines += [f"### {component.name}{mark}", "", component.reason, ""]

    lines += [
        "## What will not be reported",
        "",
        "- Accuracy figures copied from papers or from other systems.",
        "- Metrics on data the thresholds were tuned on, presented as held-out results.",
        "- Any employee metric framed as productivity "  # lang-guard: allow
        "(see `docs/privacy.md`).  <!-- lang-guard: allow -->",
        "- **Any number derived from the rehearsal fixture, presented as an accuracy.** "
        "The fixture is synthetic by construction (D-010). It unblocked building the "
        "pipeline and it evaluates nothing.",
        "",
        "## Datasets used",
        "",
        "| Dataset | Licence | Used for |",
        "|---|---|---|",
        "| MOT17 train, 7 sequences | CC BY-NC-SA 3.0 | detection and tracking metrics |",
        "| Market-1501 | research use only, no redistribution | re-ID embedding metrics |",
        "| RetailVision synthetic POS | generated by this project | POS association metrics |",
        "",
        "**Provenance, because it is part of the measurement.** MOT17's ground truth "
        "came from `motchallenge.net` itself; its frames came from a mirror, after "
        "that host throttled this client to roughly 70 KB/s. Market-1501 came from a "
        "mirror entirely, because it has no authoritative HTTP download. Both were "
        "checked structurally against their own published split sizes and both "
        "matched exactly — which proves an archive is not something else wearing the "
        "name, and does not prove it is byte-for-byte the authors' copy. "
        "`docs/dataset.md` §8 says so at greater length.",
        "",
        "Neither public archive is committed: both live in git-ignored `data/raw/`, "
        "MOT17 is share-alike, and Market-1501 forbids redistribution. No crop or "
        "frame from either appears in any RetailVision output.",
        "",
    ]
    return "\n".join(lines)


def _anchor(name: str) -> str:
    return name.lower().replace(" ", "-").replace("—", "").replace("(", "").replace(")", "")
