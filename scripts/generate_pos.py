"""Generate the synthetic POS feed. Phase 13.

Run:  python scripts/generate_pos.py
      python scripts/generate_pos.py --seed 7 --limit 300

Transactions are generated for the people the pipeline actually saw reach a
checkout, so their timing lines up with the footage rather than floating free of
it. The true pairing is written alongside the CSV, and that is the point: it is
the only ground truth this project has, and it is what lets Phase 21 score
Phase 14's association honestly (D-008).

Runs the pipeline first, because the transactions have to attach to real
journeys. With `--from-journeys` it reads `outputs/journeys.json` instead, which
is faster when the journeys have not changed.
"""

from __future__ import annotations

import argparse
import json
import sys

from retailvision.config import load_app_config, project_root
from retailvision.pos.simulator import POSSimulator, write_transactions
from retailvision.utils.console import use_utf8_stdout

ROOT = project_root()


def journeys_from_pipeline(limit: int):
    from retailvision.pipeline.processor import (
        build_customer_journeys,
        identify_employees,
        process_cameras,
    )

    results, resolver = process_cameras(limit=limit)
    _, employees = identify_employees(results, resolver)
    return build_customer_journeys(results, resolver, employees)


def journeys_from_file():
    """Rebuild just enough of a journey to generate against.

    Deliberately minimal: the simulator needs the checkout time, the dwell per
    zone and whether the person is staff. Reconstructing a full `Journey` from
    JSON would duplicate Phase 12's logic and let the two drift apart.
    """
    from retailvision.analytics.journeys import Journey, ZoneVisit

    path = load_app_config().paths.output_dir / "journeys.json"
    if not path.exists():
        raise SystemExit(
            f"No journeys at {path}. Run `python -m retailvision identify` first, "
            "or drop --from-journeys to run the pipeline here."
        )
    journeys = []
    for row in json.loads(path.read_text(encoding="utf-8")):
        checkout = row.get("checkout")
        visits = []
        if checkout:
            visits.append(
                ZoneVisit(
                    zone_id=checkout["zone_id"],
                    entered_at=float(checkout["entered_at"]),
                    exited_at=float(checkout["entered_at"]) + 1.0,
                )
            )
        journey = Journey(
            journey_id=row["journey_id"],
            global_id=row["global_id"],
            visits=visits,
            is_employee=bool(row.get("is_employee")),
            _checkout_zones=frozenset({checkout["zone_id"]} if checkout else set()),
        )
        journeys.append(journey)
    return journeys


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260906)
    parser.add_argument("--limit", type=int, default=0, help="frames per camera")
    parser.add_argument(
        "--from-journeys",
        action="store_true",
        help="read outputs/journeys.json instead of re-running the pipeline",
    )
    args = parser.parse_args(argv)

    journeys = (
        journeys_from_file() if args.from_journeys else journeys_from_pipeline(args.limit)
    )
    buyers = [j for j in journeys if j.reached_checkout and not j.is_employee]
    print(
        f"{len(journeys)} journey(s), {len(buyers)} of them reached a checkout "
        "and are eligible to buy something"
    )
    if not buyers:
        print(
            "\nNobody was observed at a checkout, so no transaction can be attached to\n"
            "a real person. Generating transactions anyway would produce a ground truth\n"
            "that describes nothing — which is worse than an empty file.",
            file=sys.stderr,
        )
        return 1

    simulator = POSSimulator(seed=args.seed)
    transactions, truth = simulator.generate(journeys)

    directory = load_app_config().paths.pos_dir
    csv_path, truth_path = write_transactions(
        transactions, truth, directory, seed=args.seed
    )

    attributed = sum(1 for t in truth if t.global_id)
    print(
        f"{len(transactions)} transaction(s): {attributed} attributable to an "
        f"observed person, {len(transactions) - attributed} belonging to nobody the "
        "system saw"
    )
    print(f"Wrote {csv_path}")
    print(f"Wrote {truth_path}  <- the ground truth Phase 21 scores against")
    print(
        "\nThese are SYNTHETIC. No external retail dataset was used, even for "
        "distributions,\nand nothing here is a feed from a real till."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
