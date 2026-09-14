"""Compare zone layouts against the rehearsal fixture's ground truth. Post-roadmap (D-043).

Run:  python scripts/compare_zone_layouts.py            # the stored `demo` run
      python scripts/compare_zone_layouts.py --run RUN_ID

D-013 measured that the zones as first drawn were smaller than the position error
and named the lever — fewer, larger zones — without ever pulling it. This script is
the measurement that decides whether pulling it helps, and it is kept so the answer
can be re-derived rather than remembered.

**Method.** Every stored floor-position sample of a run is matched to the nearest
true person at the same scene time (`rehearsal_truth.json` gives each walker's
position as a closed-form function of time — `scripts/make_rehearsal_clip.py`). A
sample further than `MATCH_RADIUS_M` from every true person is left out and
counted: it is an estimate with nobody near it. For each layout the true position
and the estimated position are each assigned a zone, and the two are compared.

**What it measures and what it does not.** Agreement between the zone a person was
in and the zone the pipeline would say — on SYNTHETIC footage (D-010). That is a
design check on a layout, not an accuracy figure for any real floor, and it is
labelled as such in the generated report. Agreement also rises trivially as zones
merge (one zone covering the floor would agree 100% and say nothing), so the
per-zone rows and the zone count are part of the answer, not an appendix.

**No split is tuned.** The candidate layout's boundaries sit at aisle centres —
halfway between the shelf rows and the shelf columns the fixture draws — and the
sweep around them is reported to show how much the choice matters, not to pick the
best-scoring line.

Writes `outputs/evaluation/zone_layouts.json` and `docs/benchmarks/zone-layouts.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
for candidate in (str(ROOT / "src"), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from retailvision.config import load_app_config, load_yaml  # noqa: E402
from retailvision.utils.console import use_utf8_stdout  # noqa: E402

TRUTH = ROOT / "data" / "videos" / "rehearsal_truth.json"
RESULT = ROOT / "outputs" / "evaluation" / "zone_layouts.json"
DOC = ROOT / "docs" / "benchmarks" / "zone-layouts.md"

#: A stored estimate further than this from every true person is not matched.
#: Twice the ~1 m p95 foot-point error (D-012): far enough to keep ordinary error,
#: near enough that a phantom is not credited to whoever happens to be closest.
MATCH_RADIUS_M = 2.0
MARGIN_M = 1.0

Layout = list[tuple[str, int, Polygon]]


def _box(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


#: The layout D-013 measured, frozen here so the comparison survives the config
#: moving on. Identical to config/zones.yaml before D-043.
PREVIOUS_D013: Layout = [
    ("Entrance", 0, _box(0.0, 0.0, 12.0, 1.0)),
    ("Electronics", 0, _box(0.5, 1.0, 4.8, 3.4)),
    ("Clothing", 0, _box(6.5, 1.0, 10.8, 3.4)),
    ("Grocery", 0, _box(0.5, 3.8, 4.8, 6.2)),
    ("Accessories", 0, _box(6.5, 3.8, 10.8, 6.2)),
    ("Checkout", 10, _box(4.2, 6.0, 8.0, 6.9)),
    ("EmployeeArea", 10, _box(3.8, 6.9, 8.4, 8.0)),
]


def tiling(row_split_y: float, aisle_split_x: float) -> Layout:
    """The four departments tile the floor, meeting at the given aisle lines."""
    return [
        ("Entrance", 0, _box(0.0, 0.0, 12.0, 1.0)),
        ("Electronics", 0, _box(0.0, 1.0, aisle_split_x, row_split_y)),
        ("Clothing", 0, _box(aisle_split_x, 1.0, 12.0, row_split_y)),
        ("Grocery", 0, _box(0.0, row_split_y, aisle_split_x, 8.0)),
        ("Accessories", 0, _box(aisle_split_x, row_split_y, 12.0, 8.0)),
        ("Checkout", 10, _box(4.2, 6.0, 8.0, 6.9)),
        ("EmployeeArea", 10, _box(3.8, 6.9, 8.4, 8.0)),
    ]


def configured_layout() -> Layout:
    document = load_yaml("zones")
    return [
        (str(z["zone_id"]), int(z.get("priority", 0)), Polygon([tuple(p) for p in z["points"]]))
        for z in document["zones"]
    ]


def _walker(person: dict):
    points = person["waypoints"]
    legs = [math.dist(points[i], points[(i + 1) % len(points)]) for i in range(len(points))]
    loop = sum(legs)

    def at(seconds: float) -> tuple[float, float]:
        travelled = (person["phase_m"] + seconds * person["speed_mps"]) % loop
        for i, leg in enumerate(legs):
            if travelled <= leg:
                a, b = points[i], points[(i + 1) % len(points)]
                f = travelled / leg if leg else 0.0
                return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
            travelled -= leg
        return (points[0][0], points[0][1])

    return at


def assign(layout: Layout, xy: tuple[float, float]) -> tuple[str, float]:
    """Same rule as spatial.zones.ZoneMap.assign: highest priority wins."""
    point = Point(xy)
    hits = [
        (priority, zone_id, poly)
        for zone_id, priority, poly in layout
        if poly.intersects(point)
    ]
    if not hits:
        return "OUTSIDE", 0.0
    _, zone_id, poly = max(hits, key=lambda hit: hit[0])
    return zone_id, float(poly.exterior.distance(point))


@dataclass(frozen=True, slots=True)
class Pair:
    true_xy: tuple[float, float]
    estimate_xy: tuple[float, float]
    match_distance_m: float


def matched_pairs(run_id: str) -> tuple[list[Pair], int]:
    from retailvision.storage.database import open_database

    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    walkers = [_walker(p) for p in truth["people"]]
    with open_database(load_app_config().paths.database) as database:
        rows = database.query(
            "SELECT timestamp, x_m, y_m FROM position_samples WHERE run_id = ?", (run_id,)
        )
    pairs = []
    for row in rows:
        t, estimate = row["timestamp"], (row["x_m"], row["y_m"])
        distance, true_xy = min((math.dist(w(t), estimate), w(t)) for w in walkers)
        if distance <= MATCH_RADIUS_M:
            pairs.append(Pair(true_xy, estimate, distance))
    return pairs, len(rows)


def score(layout: Layout, pairs: list[Pair]) -> dict[str, object]:
    per_zone: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    confusion: Counter[tuple[str, str]] = Counter()
    agree = assigned_outside = in_zone = beyond = 0
    for pair in pairs:
        true_zone, _ = assign(layout, pair.true_xy)
        estimated_zone, edge = assign(layout, pair.estimate_xy)
        hit = true_zone == estimated_zone
        agree += hit
        per_zone[true_zone][0] += hit
        per_zone[true_zone][1] += 1
        if estimated_zone == "OUTSIDE":
            assigned_outside += 1
        else:
            in_zone += 1
            beyond += edge > MARGIN_M
        if not hit:
            confusion[(true_zone, estimated_zone)] += 1
    interior = {}
    for zone_id, _, poly in layout:
        shrunk = poly.buffer(-MARGIN_M)
        interior[zone_id] = 0.0 if shrunk.is_empty else round(shrunk.area / poly.area, 3)
    n = len(pairs)
    return {
        "zones": len(layout),
        "agreement": round(agree / n, 4) if n else None,
        "assigned_outside": round(assigned_outside / n, 4) if n else None,
        "in_zone_beyond_margin": round(beyond / in_zone, 4) if in_zone else None,
        "per_true_zone": {z: {"agree": a, "n": t} for z, (a, t) in sorted(per_zone.items())},
        "trustworthy_interior": interior,
        "top_confusions": [
            {"true": t, "estimated": e, "count": c} for (t, e), c in confusion.most_common(6)
        ],
    }


def render(result: dict[str, object]) -> str:
    lines = [
        "# Zone layouts against the fixture's ground truth",
        "",
        "> Generated by `python scripts/compare_zone_layouts.py`. Do not edit by hand.",
        "> **SYNTHETIC FIXTURE (D-010).** A design check on zone layouts, not an accuracy",
        "> figure for any real floor. Decision: D-043.",
        "",
        f"Run `{result['run_id']}`: {result['matched']} of {result['samples']} stored floor "
        f"samples matched to a true person within {MATCH_RADIUS_M} m "
        f"(median match distance {result['median_match_m']} m).",
        "",
        "| Layout | Zones | Agreement | Assigned OUTSIDE | In-zone beyond 1 m |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in result["layouts"].items():
        lines.append(
            f"| {name} | {row['zones']} | {row['agreement']:.3f} | "
            f"{row['assigned_outside']:.1%} | {row['in_zone_beyond_margin']:.1%} |"
        )
    for name, row in result["layouts"].items():
        lines += ["", f"## {name}", "", "| True zone | Agree | Of | Trustworthy interior |",
                  "|---|---:|---:|---:|"]
        interior = row["trustworthy_interior"]
        for zone, counts in row["per_true_zone"].items():
            share = interior.get(zone)
            lines.append(
                f"| {zone} | {counts['agree']} | {counts['n']} | "
                f"{'—' if share is None else f'{share:.0%}'} |"
            )
        confusions = ", ".join(
            f"{c['true']}→{c['estimated']} ({c['count']})" for c in row["top_confusions"]
        )
        lines += ["", f"Most common disagreements: {confusions or 'none'}."]
    lines += [
        "",
        "## Sensitivity of the tiling to where its lines are drawn",
        "",
        "| Row split y (m) | Aisle split x (m) | Agreement | Assigned OUTSIDE |",
        "|---:|---:|---:|---:|",
    ]
    for row in result["sweep"]:
        lines.append(
            f"| {row['row_split_y']} | {row['aisle_split_x']} | {row['agreement']:.3f} | "
            f"{row['assigned_outside']:.1%} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    use_utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="demo", help="stored run id (default: demo)")
    args = parser.parse_args(argv)

    if not TRUTH.exists():
        print(f"  {TRUTH} is missing. Fix: python scripts/make_rehearsal_clip.py")
        return 1
    pairs, samples = matched_pairs(args.run)
    if not pairs:
        print(f"  run {args.run!r} has no floor samples near a true person — nothing to score")
        return 1

    distances = sorted(p.match_distance_m for p in pairs)
    layouts = {
        "previous (D-013)": score(PREVIOUS_D013, pairs),
        "configured (config/zones.yaml)": score(configured_layout(), pairs),
    }
    sweep = []
    for row_split in (2.5, 3.0, 3.5):
        for aisle_split in (5.0, 5.6, 6.2):
            scored = score(tiling(row_split, aisle_split), pairs)
            sweep.append(
                {
                    "row_split_y": row_split,
                    "aisle_split_x": aisle_split,
                    "agreement": scored["agreement"],
                    "assigned_outside": scored["assigned_outside"],
                }
            )
    result = {
        "run_id": args.run,
        "samples": samples,
        "matched": len(pairs),
        "median_match_m": round(distances[len(distances) // 2], 3),
        "match_radius_m": MATCH_RADIUS_M,
        "layouts": layouts,
        "sweep": sweep,
        "warning": "synthetic fixture (D-010): a design check, not an accuracy figure",
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    DOC.write_text(render(result), encoding="utf-8")
    for name, row in layouts.items():
        print(f"  {name}: agreement {row['agreement']:.3f}, assigned OUTSIDE "
              f"{row['assigned_outside']:.1%}")
    print(f"  wrote {RESULT.relative_to(ROOT)} and {DOC.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
