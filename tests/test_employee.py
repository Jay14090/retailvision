"""Phase 09 tests: the employee registry.

The code is short and the tests are long, deliberately. The failure this phase
can produce is not a crash — it is a shopper labelled staff, given activity
states in Phase 10, and appearing in Phase 17's analytics as a described person
who never worked here. So most of what is asserted below is about *labelling*:
that a guess arrives marked as a guess, that "we could not tell" never decays
into "they were a customer", and that the prototype warning cannot be quietly
deleted.
"""

from __future__ import annotations

import pytest

from retailvision.config import ConfigError
from retailvision.identity.employee import (
    PROTOTYPE_ASSUMPTION,
    EmployeeRecord,
    EmployeeRegistry,
    load_employee_registry,
)
from retailvision.schemas import GlobalIdentity


def registry(**overrides) -> EmployeeRegistry:
    employees = overrides.pop(
        "employees",
        [
            EmployeeRecord(
                employee_id="EMP001",
                name="Cashier",
                initialization_zone="EmployeeArea",
                shift_start=0.0,
                shift_end=100.0,
            )
        ],
    )
    return EmployeeRegistry(employees, **overrides)


def identity(global_id: str, first_seen: float = 5.0) -> GlobalIdentity:
    return GlobalIdentity(
        global_id=global_id,
        camera_id="cam02",
        local_track_id=1,
        first_seen=first_seen,
        last_seen=first_seen + 10,
    )


class TestNothingIsCertain:
    """Phase 09's fourth acceptance criterion, tested rather than promised."""

    def test_a_heuristic_match_is_not_certain(self) -> None:
        match = registry().identify("G001", first_zone="EmployeeArea", first_seen=5.0)
        assert match.is_employee
        assert not match.is_certain
        assert match.confidence < 0.5

    def test_even_a_manual_assignment_is_not_presented_as_certain(self) -> None:
        """A person's assertion is as good as that person — and still not a
        measurement this system made."""
        r = registry()
        match = r.assign("G001", "EMP001")
        assert match.is_employee
        assert match.is_asserted_by_a_human
        assert not match.is_certain

    def test_a_heuristic_match_carries_the_prototype_warning(self) -> None:
        match = registry().identify("G001", first_zone="EmployeeArea", first_seen=5.0)
        assert PROTOTYPE_ASSUMPTION in match.reason

    def test_the_warning_names_both_directions_the_guess_fails_in(self) -> None:
        assert "not necessarily staff" in PROTOTYPE_ASSUMPTION
        assert "need not start there" in PROTOTYPE_ASSUMPTION

    def test_the_shipped_config_carries_the_warning_too(self) -> None:
        """In code, in config and in the UI — so it cannot be dropped from one."""
        from retailvision.config import config_dir

        text = (config_dir() / "employees.yaml").read_text(encoding="utf-8")
        assert "PROTOTYPE ASSUMPTION" in text


class TestManualAssignmentWins:
    def test_a_runtime_assignment_overrides_the_heuristic(self) -> None:
        r = registry()
        r.assign("G001", "EMP001")
        match = r.identify("G001", first_zone="Grocery", first_seen=5.0)
        assert match.method == "manual"
        assert match.employee_id == "EMP001"

    def test_a_configured_assignment_overrides_the_heuristic(self) -> None:
        r = registry(
            employees=[
                EmployeeRecord(
                    employee_id="EMP009",
                    initialization_zone="EmployeeArea",
                    global_id="G042",
                )
            ]
        )
        match = r.identify("G042", first_zone="Entrance")
        assert match.method == "manual"
        assert match.employee_id == "EMP009"

    def test_assigning_an_unknown_employee_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="unknown employee_id"):
            registry().assign("G001", "NOBODY")


class TestTheHeuristic:
    def test_starting_in_the_employee_area_suggests_staff(self) -> None:
        match = registry().identify("G001", first_zone="EmployeeArea", first_seen=5.0)
        assert match.employee_id == "EMP001"
        assert match.method == "initialization_zone"

    def test_starting_anywhere_else_is_a_customer(self) -> None:
        match = registry().identify("G001", first_zone="Grocery", first_seen=5.0)
        assert not match.is_employee
        assert "treated as a customer" in match.reason

    def test_being_outside_the_expected_shift_lowers_confidence(self) -> None:
        on = registry().identify("G001", first_zone="EmployeeArea", first_seen=5.0)
        off = registry().identify("G001", first_zone="EmployeeArea", first_seen=5000.0)
        assert off.confidence < on.confidence
        assert "outside the expected shift" in off.reason

    def test_two_employees_sharing_a_zone_is_admitted_not_hidden(self) -> None:
        """Silently picking one would look like knowledge."""
        r = registry(
            employees=[
                EmployeeRecord(employee_id="EMP001", initialization_zone="EmployeeArea"),
                EmployeeRecord(employee_id="EMP002", initialization_zone="EmployeeArea"),
            ]
        )
        match = r.identify("G001", first_zone="EmployeeArea", first_seen=5.0)
        assert "was not determined" in match.reason

    def test_a_missing_shift_window_does_not_delete_an_employee(self) -> None:
        r = registry(
            employees=[
                EmployeeRecord(employee_id="EMP001", initialization_zone="EmployeeArea")
            ]
        )
        assert r.identify("G001", first_zone="EmployeeArea", first_seen=99999.0).is_employee


class TestUnclassifiable:
    """D-015: the people this heuristic targets are the ones it cannot see."""

    def test_a_position_outside_the_store_is_not_filed_as_a_customer(self) -> None:
        match = registry().identify(
            "G001", first_zone="OUTSIDE", first_seen=5.0, position_off_plan=True
        )
        assert match.method == "unclassifiable"
        assert not match.is_employee
        assert "behind a counter" in match.reason
        assert "NOT being recorded as a customer" in match.reason

    def test_no_floor_position_at_all_is_also_unclassifiable(self) -> None:
        match = registry().identify("G001", first_zone=None, first_seen=5.0)
        assert match.method == "unclassifiable"

    def test_a_manual_assignment_still_wins_over_unclassifiable(self) -> None:
        r = registry()
        r.assign("G001", "EMP001")
        match = r.identify("G001", first_zone=None, position_off_plan=True)
        assert match.method == "manual"


class TestDisabled:
    def test_everybody_is_a_customer_when_identification_is_off(self) -> None:
        r = registry(enabled=False)
        match = r.identify("G001", first_zone="EmployeeArea", first_seen=5.0)
        assert not match.is_employee
        assert "disabled" in match.reason


class TestLabelling:
    def test_label_stamps_identities_and_returns_the_matches(self) -> None:
        r = registry()
        identities = [identity("G001"), identity("G002")]
        matches = r.label(identities, {"G001": "EmployeeArea", "G002": "Grocery"})
        assert identities[0].is_employee and identities[0].employee_id == "EMP001"
        assert not identities[1].is_employee
        assert set(matches) == {"G001", "G002"}

    def test_off_plan_identities_are_passed_through(self) -> None:
        r = registry()
        identities = [identity("G001")]
        matches = r.label(identities, {"G001": "OUTSIDE"}, off_plan={"G001"})
        assert matches["G001"].method == "unclassifiable"

    def test_one_identity_seen_on_two_cameras_is_decided_once(self) -> None:
        r = registry()
        both = [identity("G001"), identity("G001")]
        both[1].camera_id = "cam01"
        matches = r.label(both, {"G001": "EmployeeArea"})
        assert len(matches) == 1
        assert all(i.employee_id == "EMP001" for i in both)


class TestShiftParsing:
    def test_seconds_are_taken_literally(self) -> None:
        from retailvision.identity.employee import _parse_shift

        assert _parse_shift(90, "shift_start", "EMP001", None) == 90.0

    def test_a_clock_time_without_a_recording_start_is_refused(self) -> None:
        """Reading "09:00" as 9 seconds would be catastrophic and invisible."""
        from retailvision.identity.employee import _parse_shift

        with pytest.raises(ConfigError, match="recording_started_at"):
            _parse_shift("09:00", "shift_start", "EMP001", None)

    def test_a_clock_time_is_anchored_to_the_recording_start(self) -> None:
        from datetime import datetime

        from retailvision.identity.employee import _parse_shift

        started = datetime(2026, 9, 6, 9, 0, 0)
        assert _parse_shift("09:30", "shift_start", "EMP001", started) == 1800.0

    def test_nonsense_is_refused_with_the_value_quoted(self) -> None:
        from datetime import datetime

        from retailvision.identity.employee import _parse_shift

        with pytest.raises(ConfigError, match="tea break"):
            _parse_shift("tea break", "shift_start", "EMP001", datetime(2026, 9, 6))


class TestConfiguration:
    def test_the_shipped_registry_loads(self) -> None:
        r = load_employee_registry()
        assert r.enabled
        assert r.employee_ids

    def test_a_missing_registry_treats_everybody_as_a_customer(
        self, tmp_path, monkeypatch
    ) -> None:
        """Silently inventing employees would be the unsafe default."""
        root = tmp_path / "project"
        (root / "config").mkdir(parents=True)
        monkeypatch.setenv("RETAILVISION_ROOT", str(root))
        r = load_employee_registry()
        assert not r.enabled
        assert len(r) == 0

    def test_duplicate_employee_ids_are_refused(self, tmp_path, monkeypatch) -> None:
        root = tmp_path / "project"
        (root / "config").mkdir(parents=True)
        (root / "config" / "employees.yaml").write_text(
            "employees:\n  - employee_id: EMP001\n  - employee_id: EMP001\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("RETAILVISION_ROOT", str(root))
        with pytest.raises(ConfigError, match="duplicate employee_id"):
            load_employee_registry()

    def test_two_employees_cannot_share_a_manual_global_id(
        self, tmp_path, monkeypatch
    ) -> None:
        root = tmp_path / "project"
        (root / "config").mkdir(parents=True)
        (root / "config" / "employees.yaml").write_text(
            "employees:\n"
            "  - employee_id: EMP001\n    global_id: G001\n"
            "  - employee_id: EMP002\n    global_id: G001\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("RETAILVISION_ROOT", str(root))
        with pytest.raises(ConfigError, match="One person cannot be two employees"):
            load_employee_registry()

    def test_an_unrecognised_recording_start_is_refused(
        self, tmp_path, monkeypatch
    ) -> None:
        root = tmp_path / "project"
        (root / "config").mkdir(parents=True)
        (root / "config" / "employees.yaml").write_text(
            "recording_started_at: yesterday\nemployees: []\n", encoding="utf-8"
        )
        monkeypatch.setenv("RETAILVISION_ROOT", str(root))
        with pytest.raises(ConfigError, match="not a recognised date"):
            load_employee_registry()
