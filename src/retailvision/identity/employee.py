"""Who works here. Phase 09.

The code in this module is short. The care in it is almost entirely about
labelling, because the failure mode is not a crash — it is a shopper who gets
called an employee, has activity states attached to them in Phase 10, and turns
up in Phase 17's staffing analytics as a described person who never worked here.

Two mechanisms, deliberately unequal:

- **Manual assignment.** A human watched the footage and said global id G003 is
  Priya. That is an assertion by a person; the system records it as one, with
  `method="manual"`, and never re-derives it.
- **Initialization zone.** The person's first zone was the employee area, so
  they are probably staff. This is a **prototype assumption** and it is wrong in
  both directions: whoever stands behind the till is not necessarily staff, and
  an employee need not start there. It is used, it is labelled everywhere its
  result appears, and its confidence is deliberately below 0.5.

The brief requires that identification not rest *solely* on "whoever starts
behind the cashier". It does not: manual assignment always wins, the heuristic
is one clearly-marked fallback, and the shift window is a second independent
check that can demote it.

Nothing here returns a bare boolean. `EmployeeMatch` always carries the method,
the confidence and a human-readable reason, so no consumer can accidentally
treat a guess as a fact — the only way to get `is_employee` is to also receive
how sure that is and why.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from retailvision.config import ConfigError, load_yaml
from retailvision.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from retailvision.schemas import GlobalIdentity

__all__ = [
    "PROTOTYPE_ASSUMPTION",
    "EmployeeMatch",
    "EmployeeRecord",
    "EmployeeRegistry",
    "load_employee_registry",
]

log = get_logger(__name__)

# The exact phrase that must travel with every heuristic identification. Defined
# once, asserted by the test suite, and rendered by the dashboard — so it cannot
# be dropped from the UI without a test failing.
PROTOTYPE_ASSUMPTION = (
    "PROTOTYPE ASSUMPTION: identified by starting zone, which is a guess. "
    "Whoever stands in the employee area is not necessarily staff, and staff "
    "need not start there."
)


@dataclass(frozen=True, slots=True)
class EmployeeRecord:
    """One person on the payroll, as configuration describes them."""

    employee_id: str
    name: str = ""
    initialization_zone: str | None = None
    shift_start: float | None = None  # seconds from the start of the recording
    shift_end: float | None = None
    global_id: str | None = None  # manual assignment, when a human has made one

    def on_shift(self, when: float) -> bool:
        """Is `when` (scene seconds) inside this employee's expected shift?

        An unset window means unknown, and unknown is treated as "yes" rather
        than "no": a missing shift time should not silently delete an employee
        from the analysis.
        """
        if self.shift_start is not None and when < self.shift_start:
            return False
        return not (self.shift_end is not None and when > self.shift_end)


@dataclass(frozen=True, slots=True)
class EmployeeMatch:
    """The result of asking "does this person work here?".

    Deliberately never a bare boolean. `is_employee` cannot be obtained without
    also receiving `confidence`, `method` and `reason`, which is what stops a
    downstream stage from rendering a guess as a fact.
    """

    employee_id: str | None
    confidence: float
    method: str  # manual | initialization_zone | none
    reason: str

    @property
    def is_employee(self) -> bool:
        return self.employee_id is not None

    @property
    def is_asserted_by_a_human(self) -> bool:
        """True only for manual assignment. Everything else is inference."""
        return self.method == "manual"

    @property
    def is_certain(self) -> bool:
        """Always False.

        Not an oversight and not a placeholder. The brief requires that nothing
        in the output present employee identity as certain, and a manual
        assignment is a person's assertion — reliable as that person, and still
        not something this system measured.
        """
        return False


class EmployeeRegistry:
    """The configured employees, and the rules for recognising them."""

    def __init__(
        self,
        employees: Sequence[EmployeeRecord],
        *,
        enabled: bool = True,
        confidence: dict[str, float] | None = None,
    ) -> None:
        self.employees = list(employees)
        self.enabled = enabled
        self.confidence = {
            "manual": 1.0,
            "initialization_zone": 0.4,
            "initialization_zone_outside_shift": 0.2,
        } | (confidence or {})
        self._by_global_id = {
            e.global_id: e for e in self.employees if e.global_id is not None
        }
        self._assigned: dict[str, str] = {}  # runtime manual assignments

    # -- manual assignment -------------------------------------------------- #

    def assign(self, global_id: str, employee_id: str) -> EmployeeMatch:
        """Record a human's assertion that this person is that employee.

        The brief requires a GlobalID to be assignable to an employee by hand.
        This is that, and it takes precedence over every heuristic — a person who
        watched the footage knows more than a rule about starting zones.
        """
        known = {e.employee_id for e in self.employees}
        if employee_id not in known:
            raise ConfigError(
                f"unknown employee_id {employee_id!r}; config/employees.yaml "
                f"defines {sorted(known)}"
            )
        self._assigned[global_id] = employee_id
        log.info(
            "employee assigned by hand",
            extra={"global_id": global_id, "employee_id": employee_id},
        )
        return self._manual_match(employee_id, global_id, source="assigned at runtime")

    def _manual_match(self, employee_id: str, global_id: str, *, source: str) -> EmployeeMatch:
        return EmployeeMatch(
            employee_id=employee_id,
            confidence=self.confidence["manual"],
            method="manual",
            reason=(
                f"{employee_id} was assigned to {global_id} by a person ({source}). "
                "This is a human's assertion, not a measurement by this system."
            ),
        )

    # -- identification ----------------------------------------------------- #

    def identify(
        self,
        global_id: str,
        *,
        first_zone: str | None = None,
        first_seen: float = 0.0,
        position_off_plan: bool = False,
    ) -> EmployeeMatch:
        """Decide whether one global identity is an employee, and say how sure.

        Order matters and is the whole point: a manual assignment is consulted
        first and returned unconditionally, so the heuristic can never overrule
        a person who has actually looked.

        `position_off_plan` says the person's floor position landed outside the
        store. That is not an exotic case here — it is the *signature of standing
        behind a counter*, which is what employees do. See D-015: the bottom of a
        detection box is only the person's feet when their feet are visible, and
        a till hides them, so the estimate lands metres beyond the back wall.
        Such a person is reported unclassifiable rather than quietly filed as a
        customer, because "we could not tell" and "they are a shopper" are
        different answers and only one of them is true.
        """
        if not self.enabled:
            return EmployeeMatch(
                None, 0.0, "none", "employee identification is disabled in configuration"
            )

        employee_id = self._assigned.get(global_id)
        if employee_id is not None:
            return self._manual_match(employee_id, global_id, source="assigned at runtime")

        record = self._by_global_id.get(global_id)
        if record is not None:
            return self._manual_match(
                record.employee_id, global_id, source="config/employees.yaml"
            )

        if position_off_plan:
            return EmployeeMatch(
                None, 0.0, "unclassifiable",
                f"{global_id}'s floor position fell outside the store, which is the "
                "signature of somebody standing behind a counter with their feet "
                "hidden — exactly where employees stand (D-015). The starting-zone "
                "heuristic cannot classify them either way, and they are NOT being "
                "recorded as a customer. Assign them by hand if they are staff.",
            )

        if first_zone is None:
            return EmployeeMatch(
                None, 0.0, "unclassifiable",
                f"{global_id} has no starting zone — no floor position could be "
                "computed for their first sighting — so the zone heuristic cannot "
                "run. Not classified either way.",
            )

        candidates = [
            e for e in self.employees
            if e.initialization_zone and e.initialization_zone == first_zone
        ]
        if not candidates:
            return EmployeeMatch(
                None, 0.0, "none",
                f"{global_id} started in {first_zone}, which is not any employee's "
                "initialization zone; treated as a customer",
            )

        on_shift = [e for e in candidates if e.on_shift(first_seen)]
        if on_shift:
            record = on_shift[0]
            confidence = self.confidence["initialization_zone"]
            note = ""
        else:
            record = candidates[0]
            confidence = self.confidence["initialization_zone_outside_shift"]
            note = (
                f" Seen at {first_seen:.1f} s, outside the expected shift, which "
                "lowers the confidence further — though a shift written down wrong "
                "is more likely than a customer behind the till."
            )

        if len(candidates) > 1:
            # Two employees expected in the same zone: the heuristic cannot tell
            # them apart, and saying which is arbitrary. It picks the first and
            # says so, because silently choosing would look like knowledge.
            note += (
                f" {len(candidates)} employees share the initialization zone "
                f"{first_zone}, so which one this is was not determined; "
                f"{record.employee_id} is the first configured."
            )

        return EmployeeMatch(
            employee_id=record.employee_id,
            confidence=confidence,
            method="initialization_zone",
            reason=(
                f"{global_id} first appeared in {first_zone}, the initialization zone "
                f"for {record.employee_id}.{note} {PROTOTYPE_ASSUMPTION}"
            ),
        )

    def label(
        self,
        identities: Iterable[GlobalIdentity],
        first_zones: dict[str, str | None] | None = None,
        off_plan: set[str] | None = None,
    ) -> dict[str, EmployeeMatch]:
        """Identify a whole run's global identities. Returns {global_id: match}.

        Also stamps `is_employee` and `employee_id` onto the identities
        themselves, since `GlobalIdentity` carries those fields — but the match,
        with its confidence and reason, is what callers should render.
        """
        zones = first_zones or {}
        matches: dict[str, EmployeeMatch] = {}
        for identity in identities:
            match = matches.get(identity.global_id)
            if match is None:
                match = self.identify(
                    identity.global_id,
                    first_zone=zones.get(identity.global_id),
                    first_seen=identity.first_seen,
                    position_off_plan=identity.global_id in (off_plan or set()),
                )
                matches[identity.global_id] = match
            identity.is_employee = match.is_employee
            identity.employee_id = match.employee_id
        return matches

    # -- access ------------------------------------------------------------- #

    def get(self, employee_id: str) -> EmployeeRecord | None:
        return next((e for e in self.employees if e.employee_id == employee_id), None)

    def __len__(self) -> int:
        return len(self.employees)

    @property
    def employee_ids(self) -> list[str]:
        return [e.employee_id for e in self.employees]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def _parse_shift(
    value: object, field: str, employee_id: str, recording_started_at: datetime | None
) -> float | None:
    """Accept seconds from the recording's start, or a clock time.

    A clock time needs to know when the recording started, and video time knows
    nothing about the hour of the day. Rather than guess, an unanchored clock
    time is rejected with the reason — silently reading "09:00" as 9 seconds
    would be catastrophic and invisible.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if recording_started_at is None:
        raise ConfigError(
            f"config/employees.yaml: {employee_id}.{field} is the clock time "
            f"{text!r}, but `recording_started_at` is not set. Video time starts "
            "at zero and knows nothing about the hour of the day, so a clock time "
            "cannot be placed on it. Set `recording_started_at`, or give the "
            "shift in seconds from the start of the recording."
        )
    for pattern in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%H:%M:%S", "%H:%M"):
        try:
            parsed = datetime.strptime(text, pattern)
        except ValueError:
            continue
        if pattern.startswith("%H"):
            parsed = recording_started_at.replace(
                hour=parsed.hour, minute=parsed.minute, second=parsed.second
            )
        return (parsed - recording_started_at).total_seconds()
    raise ConfigError(
        f"config/employees.yaml: {employee_id}.{field} = {text!r} is not a number "
        "of seconds or a recognised clock time (HH:MM, HH:MM:SS, or a full "
        "date and time)"
    )


def load_employee_registry(name: str = "employees") -> EmployeeRegistry:
    """Build the registry from `config/employees.yaml`.

    A missing file is not fatal: a run with no registry treats everybody as a
    customer, which is the safe default. Silently inventing employees would not
    be.
    """
    try:
        data = load_yaml(name)
    except ConfigError:
        log.warning(
            "no employee registry - everybody is treated as a customer",
            extra={"config": f"config/{name}.yaml"},
        )
        return EmployeeRegistry([], enabled=False)

    started_at = None
    raw_start = data.get("recording_started_at")
    if raw_start:
        for pattern in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                started_at = datetime.strptime(str(raw_start).strip(), pattern)
                break
            except ValueError:
                continue
        if started_at is None:
            raise ConfigError(
                f"config/{name}.yaml: recording_started_at = {raw_start!r} is not a "
                "recognised date and time (YYYY-MM-DD HH:MM[:SS])"
            )

    employees: list[EmployeeRecord] = []
    seen: set[str] = set()
    for i, entry in enumerate(data.get("employees") or []):
        if "employee_id" not in entry:
            raise ConfigError(f"config/{name}.yaml: employee #{i} has no employee_id")
        employee_id = str(entry["employee_id"])
        if employee_id in seen:
            raise ConfigError(
                f"config/{name}.yaml: duplicate employee_id {employee_id!r}. Employee "
                "metrics are aggregated per id, so two records sharing one would "
                "silently merge two people's figures."
            )
        seen.add(employee_id)
        employees.append(
            EmployeeRecord(
                employee_id=employee_id,
                name=str(entry.get("name", "")),
                initialization_zone=(
                    str(entry["initialization_zone"])
                    if entry.get("initialization_zone")
                    else None
                ),
                shift_start=_parse_shift(
                    entry.get("shift_start"), "shift_start", employee_id, started_at
                ),
                shift_end=_parse_shift(
                    entry.get("shift_end"), "shift_end", employee_id, started_at
                ),
                global_id=(str(entry["global_id"]) if entry.get("global_id") else None),
            )
        )

    assigned = [e for e in employees if e.global_id]
    duplicates = {e.global_id for e in assigned} - {None}
    if len(assigned) != len(duplicates):
        raise ConfigError(
            f"config/{name}.yaml: two employees are manually assigned the same "
            "global_id. One person cannot be two employees."
        )

    registry = EmployeeRegistry(
        employees,
        enabled=bool(data.get("enabled", True)),
        confidence=data.get("confidence"),
    )
    log.info(
        "employee registry loaded",
        extra={
            "employees": len(registry),
            "manually_assigned": len(assigned),
            "enabled": registry.enabled,
        },
    )
    return registry
