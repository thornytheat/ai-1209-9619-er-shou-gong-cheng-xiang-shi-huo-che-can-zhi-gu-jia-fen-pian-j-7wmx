"""Pure coverage and admission adjudication helpers for split-batch sessions."""

from typing import Iterable, Sequence, Tuple

from .contracts import AdmissionPolicy, CoverageSnapshot


def normalize_regions(regions: Iterable[str]) -> Tuple[str, ...]:
    """Strip, de-duplicate (preserve order), and drop empty region codes."""
    cleaned: list[str] = []
    for region in regions or ():
        text = str(region).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return tuple(cleaned)


def build_coverage(
    expected_regions: Sequence[str],
    arrived_regions: Iterable[str],
    min_region_coverage: float = 1.0,
) -> CoverageSnapshot:
    """Compute cumulative coverage against the expected regional manifest."""
    expected = normalize_regions(expected_regions)
    arrived_set = {str(r).strip() for r in arrived_regions if str(r).strip()}
    arrived = tuple(r for r in sorted(arrived_set))
    if not expected:
        return CoverageSnapshot(
            expected_regions=(),
            arrived_regions=arrived,
            missing_regions=(),
            coverage_ratio=1.0,
            complete=True,
        )
    missing = tuple(r for r in expected if r not in arrived_set)
    ratio = (len(expected) - len(missing)) / len(expected)
    complete = ratio + 1e-12 >= float(min_region_coverage)
    return CoverageSnapshot(
        expected_regions=expected,
        arrived_regions=arrived,
        missing_regions=missing,
        coverage_ratio=ratio,
        complete=complete,
    )


def adjudicate_active_lot(
    policy: AdmissionPolicy,
    coverage: CoverageSnapshot,
) -> Tuple[str, str]:
    """Return ``(status, reason)`` for one mask==1 lot under the policy."""
    if coverage.complete or policy.ledger_before_coverage:
        if coverage.complete:
            return "ADMITTED", "COVERAGE_READY"
        return "ADMITTED", "LEDGERED_BEFORE_COVERAGE"
    missing = ",".join(coverage.missing_regions)
    return "HELD", f"COVERAGE_INCOMPLETE:{missing}"
