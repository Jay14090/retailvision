"""Phase 22 tests: the cost report, and the arithmetic it is allowed to do.

A benchmark cannot be unit-tested against a right answer — the right answer is
whatever this laptop happens to do today. So nothing here asserts a millisecond.
What is testable is everything *around* the number, and that is where a
performance document goes wrong:

- a peak attributed to the stage that merely ran after the one that allocated it;
- a division dressed up as a measurement;
- a throughput table quietly read as an accuracy table;
- a VRAM figure that has floated over the ceiling without the document saying so.

Each of those gets a test, because each of them is a claim the document makes
rather than a number it reports.
"""

from __future__ import annotations

import importlib.util
import sys

import pytest

from retailvision.config import project_root
from retailvision.evaluation.performance import (
    GPU_TOTAL_MIB,
    budget_mib,
    build_pipeline_report,
    vram_verdict,
)

ROOT = project_root()


def _load_benchmark():
    """Import the script by path — `scripts/` is not an installed package."""
    path = ROOT / "scripts" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("benchmark", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("benchmark", module)
    spec.loader.exec_module(module)
    return module


bench = _load_benchmark()


# --------------------------------------------------------------------------- #
# Timing: percentiles, rates, and what a stage may be charged for
# --------------------------------------------------------------------------- #


class TestTiming:
    def test_median_and_p95_come_from_the_samples(self):
        timing = bench.Timing(
            stage="detection",
            detail="test",
            units="frame",
            count=5,
            per_unit_ms=[10.0, 10.0, 10.0, 10.0, 100.0],
        )
        assert timing.median_ms == 10.0
        # The point of keeping a p95 at all: the stutter the mean would hide.
        assert timing.p95_ms == 100.0
        assert timing.rate == pytest.approx(100.0)

    def test_an_unmeasured_stage_reports_zero_rather_than_dividing_by_zero(self):
        timing = bench.Timing(stage="pose", detail="test", units="crop", count=0)
        assert timing.median_ms == 0.0
        assert timing.p95_ms == 0.0
        assert timing.rate == 0.0

    def test_a_stage_is_charged_only_for_what_it_added(self):
        """The bug this exists to stop: re-ID credited with the detector's residue.

        Stages run in one process and `empty_cache()` does not always hand every
        block back, so a stage that runs second starts with the first one's
        memory already reserved. Charging that to it would make a CPU-only
        backend look like it wants 40 MiB of a 4 GiB card.
        """
        timing = bench.Timing(
            stage="re-ID embedding",
            detail="onnx-osnet",
            units="crop",
            count=8,
            per_unit_ms=[1.0],
            vram_baseline_mib=42.0,
            vram_peak_mib=42.0,
        )
        assert timing.vram_added_mib == 0.0
        assert timing.as_dict()["vram_peak_mib"] == 42.0
        assert timing.as_dict()["vram_added_mib"] == 0.0

    def test_added_never_goes_negative(self):
        """`empty_cache()` between the baseline and the peak can free more than
        the stage takes. A negative allocation is not a finding, it is noise."""
        timing = bench.Timing(
            stage="tracking",
            detail="bytetrack",
            units="frame",
            count=1,
            vram_baseline_mib=64.0,
            vram_peak_mib=10.0,
        )
        assert timing.vram_added_mib == 0.0


class TestTimeUnits:
    def test_cost_is_attributed_per_item_not_per_call(self):
        """A batch of 4 that takes 40 ms is 10 ms per frame, on both axes.

        Without this a batched row would look four times slower than a single
        one and batching would read as a regression.
        """
        calls: list[int] = []

        def work(chunk):
            calls.append(len(chunk))

        per_unit = bench.time_units(work, list(range(8)), batch=4)
        assert calls == [4, 4]
        assert len(per_unit) == 8

    def test_a_ragged_final_batch_is_still_attributed(self):
        per_unit = bench.time_units(lambda chunk: None, list(range(7)), batch=4)
        assert len(per_unit) == 7


# --------------------------------------------------------------------------- #
# The verdict a peak figure gets, against a card that has 4096 MiB
# --------------------------------------------------------------------------- #


class TestVramVerdict:
    def test_nothing_measured_says_so_rather_than_passing(self):
        assert "not measured" in vram_verdict(0.0)

    def test_inside_the_budget(self):
        assert "inside" in vram_verdict(budget_mib() - 1)

    def test_over_the_budget_but_under_the_ceiling_is_not_silently_fine(self):
        verdict = vram_verdict(budget_mib() + 1)
        assert "over the" in verdict
        assert str(budget_mib()) in verdict

    def test_over_the_card_is_shouted(self):
        assert "**OVER" in vram_verdict(GPU_TOTAL_MIB + 1)

    def test_the_budget_comes_from_config_not_from_a_copy_of_it(self):
        """Phase 25. The verdict must follow `app.yaml`, not a literal.

        This module used to carry `BUDGET_MIB = 3500` beside a comment saying it
        was the budget `config.py` refuses to exceed. It was never read from
        there, so editing the configured budget moved the guard and left the
        verdict behind.
        """
        from retailvision.config import load_app_config

        assert budget_mib() == load_app_config().runtime.vram_budget_mib


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


def _payload(**overrides) -> dict:
    data = {
        "generated_at": "2026-09-12T00:00:00+00:00",
        "machine": {
            "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU",
            "gpu_total_mib": 4096,
            "torch": "2.9.1+cu126",
            "torch_cuda_build": "12.6",
            "python": "3.13.0",
            "platform": "Windows-11",
            "git_commit": "abc1234",
        },
        "stages": {
            "material": "MOT17 MOT17-04 — REAL footage",
            "timings": [
                {
                    "stage": "detection",
                    "detail": "yolo11n, batch 1",
                    "units": "frame",
                    "median_ms": 20.0,
                    "p95_ms": 25.0,
                    "rate_per_second": 50.0,
                    "vram_baseline_mib": 0.0,
                    "vram_added_mib": 100.0,
                    "vram_peak_mib": 100.0,
                    "vram_held_after_mib": 0.0,
                    "note": "a note that must survive into the document",
                },
                {
                    "stage": "re-ID embedding",
                    "detail": "onnx-osnet, batch 8",
                    "units": "crop",
                    "median_ms": 15.0,
                    "p95_ms": 18.0,
                    "rate_per_second": 66.7,
                    "vram_baseline_mib": 42.0,
                    "vram_added_mib": 0.0,
                    "vram_peak_mib": 42.0,
                    "vram_held_after_mib": 42.0,
                },
            ],
        },
        "levers": {
            "material": "MOT17 MOT17-04 — REAL footage",
            "shipped": {"weights": "yolo11n.pt", "imgsz": 640, "half": True},
            "rows": [
                {
                    "lever": "imgsz",
                    "value": 640,
                    "median_ms_per_frame": 20.0,
                    "frames_per_second": 50.0,
                    "vram_peak_mib": 100.0,
                    "detections": 1234,
                },
                {
                    "lever": "weights",
                    "value": "yolo11s.pt",
                    "median_ms_per_frame": 40.0,
                    "frames_per_second": 25.0,
                    "vram_peak_mib": 200.0,
                    "detections": 2345,
                },
            ],
            "derived": [
                {"lever": "frame_stride", "value": 2, "effective_ms_per_frame": 10.0},
            ],
        },
        "endtoend": {
            "frames": 1600,
            "cameras": 2,
            "seconds": 60.0,
            "frames_per_second": 26.7,
            "vram_peak_mib": 60.0,
            "headroom_mib": 4036.0,
            "warnings": ["one camera dropped a frame"],
            "source": "the synthetic rehearsal fixture (D-010)",
        },
    }
    data.update(overrides)
    return data


class TestReport:
    def test_every_section_renders(self):
        report = build_pipeline_report(_payload())
        for heading in (
            "## The machine every number came from",
            "## Per stage",
            "## What each lever buys",
            "## End to end",
            "## What this document does not say",
        ):
            assert heading in report

    def test_nothing_measured_says_nothing_rather_than_zero(self):
        report = build_pipeline_report({"generated_at": "now"})
        assert "Nothing has been measured yet" in report
        assert "## Per stage" not in report

    def test_the_machine_travels_with_the_numbers(self):
        """A throughput figure without the card it ran on is not evidence."""
        report = build_pipeline_report(_payload())
        assert "RTX 3050 Laptop GPU" in report
        assert "2.9.1+cu126" in report
        assert "abc1234" in report

    def test_a_stage_note_survives_into_the_document(self):
        report = build_pipeline_report(_payload())
        assert "a note that must survive into the document" in report

    def test_added_and_peak_are_both_shown_and_distinguished(self):
        report = build_pipeline_report(_payload())
        assert "VRAM added" in report
        assert "`VRAM added` is the stage's own cost" in report

    def test_the_shipped_configuration_is_marked(self):
        report = build_pipeline_report(_payload())
        assert "640 *(shipped)*" in report

    def test_the_box_count_is_disclaimed_as_not_an_accuracy_column(self):
        """The one misreading this table invites, refused in the table itself."""
        report = build_pipeline_report(_payload())
        assert "not an accuracy column" in report

    def test_frame_sampling_is_labelled_arithmetic_not_a_measurement(self):
        report = build_pipeline_report(_payload())
        assert "arithmetic, not a measurement" in report

    def test_a_run_that_fits_says_so_against_the_real_ceiling(self):
        report = build_pipeline_report(_payload())
        assert f"60.0 MiB** of {GPU_TOTAL_MIB}" in report
        assert "inside the" in report

    def test_a_run_over_the_card_is_not_reported_as_a_pass(self):
        data = _payload()
        data["endtoend"] = {**data["endtoend"], "vram_peak_mib": 5000.0}
        report = build_pipeline_report(data)
        assert "**OVER the 4096 MiB the card has**" in report

    def test_warnings_the_run_raised_are_shown(self):
        report = build_pipeline_report(_payload())
        assert "one camera dropped a frame" in report


class TestCoResidency:
    """D-004's claim — models load and release — checked, not asserted."""

    def test_a_run_well_under_the_sum_is_reported_as_not_co_resident(self):
        report = build_pipeline_report(_payload())
        assert "not co-resident" in report

    def test_a_run_near_the_sum_is_reported_as_a_finding(self):
        data = _payload()
        # Stages add 100 + 0; a run peaking at 100 is the whole sum.
        data["endtoend"] = {**data["endtoend"], "vram_peak_mib": 100.0}
        report = build_pipeline_report(data)
        assert "suspect they ARE co-resident" in report
        assert "a finding" in report

    def test_the_sum_is_of_what_stages_add_not_of_their_peaks(self):
        """Summing peaks would count one stage's residue once per later stage.

        The fixture's two stages add 100 and 0 MiB but peak at 100 and 42. A
        report that summed peaks would claim 142 MiB of models exist.
        """
        report = build_pipeline_report(_payload())
        assert "**100.0 MiB**" in report
        assert "142.0 MiB" not in report


# --------------------------------------------------------------------------- #
# The residency timeline — the replacement for the arithmetic above
# --------------------------------------------------------------------------- #


def _residency(**overrides):
    """A payload whose end-to-end run carries a recorded residency timeline."""
    data = _payload()
    data["endtoend"] = {
        **data["endtoend"],
        "residency": {
            "max_concurrent": 1,
            "stages": ["detector", "reid", "pose"],
            "expected_stages": ["detector", "reid", "pose"],
            "overlaps": [],
            "held_after_release": {"detector": 48.0},
            "events": [
                {"stage": "detector", "event": "load", "seconds": 0.1,
                 "held_mib": 66.0, "live": ["detector"]},
                {"stage": "detector", "event": "release", "seconds": 1.0,
                 "held_mib": 48.0, "live": []},
            ],
            **overrides,
        },
    }
    return data


class TestResidencyTimeline:
    """Criterion 3 answered by a record of loads and releases, not by division."""

    def test_a_recorded_timeline_replaces_the_vram_arithmetic(self):
        """Both cannot appear: one of them is known to be unsound here."""
        report = build_pipeline_report(_residency())
        assert "Measured, not inferred" in report
        assert "suspect they ARE co-resident" not in report
        assert "Sum of what the stages individually add" not in report

    def test_the_abandoned_test_is_explained_rather_than_deleted(self):
        """A method that looked convincing and was wrong is worth keeping."""
        report = build_pipeline_report(_residency())
        assert "caching allocator" in report

    def test_no_overlap_is_reported_as_the_criterion_holding(self):
        report = build_pipeline_report(_residency())
        assert "Stages that were live together: **none**" in report

    def test_an_overlap_is_reported_as_a_finding(self):
        report = build_pipeline_report(
            _residency(max_concurrent=2, overlaps=[["detector", "pose"]])
        )
        assert "detector, pose" in report
        assert "must not happen" in report

    def test_a_stage_that_never_loaded_is_a_gap_not_a_pass(self):
        """Pose only runs when somebody is staff (D-015, D-016)."""
        report = build_pipeline_report(_residency(stages=["detector", "reid"]))
        assert "Not observed in this run" in report
        assert "`pose`" in report
        assert "not a pass" in report

    def test_an_empty_timeline_is_not_a_pass_either(self):
        report = build_pipeline_report(_residency(max_concurrent=0, stages=[]))
        assert "No model was loaded at all" in report
        assert "not the criterion passing" in report

    def test_held_after_release_is_explained_rather_than_alarming(self):
        report = build_pipeline_report(_residency())
        assert "returns blocks to the allocator's pool" in report


# --------------------------------------------------------------------------- #
# The cost model — arithmetic, and therefore testable against a right answer
# --------------------------------------------------------------------------- #

STAGE_MS = {"detection": 20.0, "tracking": 2.0, "reid": 13.0, "pose": 4.0}
KNOBS = {
    "frame_stride": 1,
    "reid_samples_per_track": 8,
    "reid_sample_stride": 12,
    "pose_samples_per_track": 24,
    "pose_sample_stride": 10,
}


def _model(scenario=None, **knobs):
    from retailvision.evaluation.performance import Scenario, compose_cost_model

    return compose_cost_model(
        stage_ms=STAGE_MS,
        knobs={**KNOBS, **knobs},
        scenario=scenario or Scenario(),
    )


class TestCostModel:
    """Unlike a benchmark, this HAS a right answer — so it is asserted on."""

    def test_detection_is_the_frame_rate_times_the_frame_cost(self):
        # 25 fps x 20 ms. Nothing subtle; the point is that nothing else creeps in.
        assert _model()["ms_per_second_of_video"]["detection"] == pytest.approx(500.0)

    def test_frame_stride_divides_detection_and_tracking_exactly(self):
        one, two = _model(), _model(frame_stride=2)
        for stage in ("detection", "tracking"):
            assert two["ms_per_second_of_video"][stage] == pytest.approx(
                one["ms_per_second_of_video"][stage] / 2
            )

    def test_the_shares_account_for_the_whole_second(self):
        model = _model()
        assert sum(model["share"].values()) == pytest.approx(100.0, abs=0.2)

    def test_realtime_is_decided_against_one_second_of_work(self):
        from retailvision.evaluation.performance import Scenario

        assert _model()["realtime"] is True
        crowded = _model(scenario=Scenario(people_in_frame=200, mean_track_seconds=2))
        assert crowded["realtime"] is False
        assert crowded["realtime_margin"] < 0


class TestEmbeddingCaching:
    """Lever 8. The claim the document makes about it has to hold."""

    def test_caching_costs_a_quota_per_track_not_a_crop_per_frame(self):
        cache = _model()["reid_cache"]
        # 5 people / 20 s dwell = 0.25 tracks a second, 8 crops each.
        assert cache["crops_per_second"] == pytest.approx(2.0)
        assert cache["uncached_crops_per_second"] == pytest.approx(125.0)

    def test_the_uncached_cost_does_not_depend_on_how_long_people_stay(self):
        """It pays again for every frame somebody is in, so dwell is irrelevant."""
        from retailvision.evaluation.performance import Scenario

        brief = _model(scenario=Scenario(mean_track_seconds=10))
        long = _model(scenario=Scenario(mean_track_seconds=40))
        assert (
            brief["reid_cache"]["uncached_ms_per_second_of_video"]
            == long["reid_cache"]["uncached_ms_per_second_of_video"]
        )

    def test_the_cached_cost_falls_as_people_stay_longer(self):
        """The document says the saving GROWS with dwell. It has to be true.

        This is here because the first version of that paragraph said the
        opposite — that the uncached cost grows with dwell — which is wrong in
        a way no benchmark run would ever have caught.
        """
        from retailvision.evaluation.performance import Scenario

        brief = _model(scenario=Scenario(mean_track_seconds=20))
        long = _model(scenario=Scenario(mean_track_seconds=40))
        assert long["ms_per_second_of_video"]["reid"] == pytest.approx(
            brief["ms_per_second_of_video"]["reid"] / 2
        )
        assert long["reid_cache"]["saving_factor"] > brief["reid_cache"]["saving_factor"]

    def test_a_quota_a_short_visit_cannot_reach_is_reported_as_unreached(self):
        """A person who leaves before the eighth sample is not embedded eight times."""
        from retailvision.evaluation.performance import Scenario

        model = _model(scenario=Scenario(mean_track_seconds=1.0))
        cache = model["reid_cache"]
        assert cache["crops_per_track"] < KNOBS["reid_samples_per_track"]
        assert cache["quota_reached"] is False


class TestPoseBudget:
    """Lever 6. Employee crops only, so its cost is a total rather than a rate."""

    def test_pose_costs_a_fixed_number_of_crops_over_a_whole_run(self):
        from retailvision.evaluation.performance import Scenario

        short = _model(scenario=Scenario(run_seconds=300))
        long = _model(scenario=Scenario(run_seconds=600))
        # Same crops, spread over twice the video: half the per-second cost.
        assert long["pose_budget"]["crops_total"] == short["pose_budget"]["crops_total"]
        assert long["ms_per_second_of_video"]["pose"] == pytest.approx(
            short["ms_per_second_of_video"]["pose"] / 2
        )

    def test_pose_scales_with_the_number_of_employees_only(self):
        from retailvision.evaluation.performance import Scenario

        one = _model(scenario=Scenario(employees=1))
        four = _model(scenario=Scenario(employees=4))
        assert four["ms_per_second_of_video"]["pose"] == pytest.approx(
            one["ms_per_second_of_video"]["pose"] * 4
        )


class TestBudgetReport:
    """What the rendered section is allowed to claim."""

    def _rendered(self):
        data = _payload()
        data["budget"] = {
            "base": _model(),
            "frame_stride": [
                {"value": 1, "shipped": True, "total_ms_per_second_of_video": 592.0},
                {"value": 2, "shipped": False, "total_ms_per_second_of_video": 309.0},
            ],
        }
        return build_pipeline_report(data)

    def test_it_says_plainly_that_it_is_arithmetic(self):
        report = self._rendered()
        assert "arithmetic over the measured per-unit costs above, not a separate run" in report

    def test_every_assumption_is_declared_as_unmeasured(self):
        report = self._rendered()
        assert "None of those five is measured" in report
        assert "never seen a shop" in report

    def test_the_dominant_stage_is_named_rather_than_left_to_the_reader(self):
        report = self._rendered()
        assert "Detection is 8" in report
        assert "the order to optimise in is not" in report


# --------------------------------------------------------------------------- #
# The config edit, and the drift that nearly drowned it
# --------------------------------------------------------------------------- #


def _history(fast=(22.6, 21.9, 23.2), slow=(17.6, 17.7, 19.2)):
    data = _payload()
    data["endtoend_history"] = [
        {
            "config": {"weights": "yolo11n.pt", "imgsz": 640, "batch": 1},
            "frames": 1250,
            "runs": [
                {"frames_per_second": v, "seconds": 70.0, "vram_peak_mib": 138.0,
                 "measured_at": f"2026-09-12T10:0{i}:00+00:00"}
                for i, v in enumerate(slow)
            ],
        },
        {
            "config": {"weights": "yolo11n.pt", "imgsz": 640, "batch": 8},
            "frames": 1250,
            "runs": [
                {"frames_per_second": v, "seconds": 55.0, "vram_peak_mib": 142.0,
                 "measured_at": f"2026-09-12T10:1{i}:00+00:00"}
                for i, v in enumerate(fast)
            ],
        },
    ]
    return data


class TestConfigEditReport:
    """Criterion 5: a tuning change is a config edit whose effect is recorded."""

    def test_the_two_configurations_are_compared_on_medians(self):
        report = build_pipeline_report(_history())
        assert "What a config edit was worth" in report
        assert "1.28x" in report

    def test_only_the_setting_that_changed_becomes_a_column(self):
        """`imgsz` was the same in both runs, so it is not what was measured."""
        report = build_pipeline_report(_history())
        section = report.split("What a config edit was worth")[1].split("## ")[0]
        assert "| batch |" in section
        assert "imgsz" not in section

    def test_an_effect_smaller_than_the_drift_is_refused_as_a_result(self):
        """The guard that matters — a gain inside the noise is not a gain.

        The fast configuration's own runs span more than the gap between the
        two medians, which is exactly the situation this laptop produced twice
        before the design was changed.
        """
        report = build_pipeline_report(_history(fast=(18.0, 30.0, 22.6)))
        assert "NOT a result" in report
        assert "cannot be the evidence" in report

    def test_the_interleaved_design_is_stated_not_assumed(self):
        report = build_pipeline_report(_history())
        assert "INTERLEAVED" in report
        assert "throttles" in report

    def test_a_single_run_of_each_is_not_enough_to_render_a_comparison(self):
        data = _history(fast=(22.6,), slow=(17.6,))
        report = build_pipeline_report(data)
        # One run each still renders — with no spread column to hide behind.
        section = report.split("What a config edit was worth")[1].split("## ")[0]
        assert "| — |" in section

    def test_one_configuration_alone_is_not_a_comparison(self):
        data = _payload()
        data["endtoend_history"] = [_history()["endtoend_history"][0]]
        assert "What a config edit was worth" not in build_pipeline_report(data)

    def test_the_pipeline_gain_is_not_quoted_as_the_stage_gain(self):
        report = build_pipeline_report(_history())
        assert "The run gains less than the stage does" in report
