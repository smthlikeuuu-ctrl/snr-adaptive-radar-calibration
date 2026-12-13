"""Compare a reproduced independent test with the packaged paper results."""

import argparse
import json
import math
from pathlib import Path


REFERENCE = Path(__file__).resolve().parents[1] / "refine-logs" / "R010C" / "results.json"
REFERENCES = ("handcrafted", "rule_adaptive")
GROUPS = ("low", "mid_high")
ABSOLUTE_TOLERANCE = 1e-6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Path to the reproduced results.json")
    args = parser.parse_args()
    baseline = json.loads(REFERENCE.read_text(encoding="utf-8"))
    reproduced = json.loads(args.results.read_text(encoding="utf-8"))
    if reproduced["status"] != "completed" or reproduced["decision"] != baseline["decision"]:
        raise SystemExit("The independent-test decisions do not match the paper.")

    for partition in ("multipath", "clean"):
        expected = baseline[partition]["conditions"]
        observed = reproduced[partition]["conditions"]
        keys = ("nominal_snr_db", "reflections_per_edge", "affected_edges")
        expected_grid = [tuple(case[key] for key in keys) for case in expected]
        observed_grid = [tuple(case[key] for key in keys) for case in observed]
        if observed_grid != expected_grid:
            raise SystemExit(f"The condition grid differs for {partition}.")

    for group in GROUPS:
        expected = baseline["multipath"][group]["learned_adaptive_minus_reference"]
        observed = reproduced["multipath"][group]["learned_adaptive_minus_reference"]
        for reference in REFERENCES:
            result = observed[reference]
            actual = (result["mean_delta_deg"], *result["ci95_deg"])
            target = (expected[reference]["mean_delta_deg"], *expected[reference]["ci95_deg"])
            if not all(
                math.isclose(a, b, rel_tol=0, abs_tol=ABSOLUTE_TOLERANCE)
                for a, b in zip(actual, target, strict=True)
            ):
                raise SystemExit(f"The {group} contrast against {reference} differs from the paper.")
            mean, lower, upper = actual
            print(f"{group:8} {reference:12} {mean:+.6f} [{lower:+.6f}, {upper:+.6f}] degrees")


if __name__ == "__main__":
    main()
