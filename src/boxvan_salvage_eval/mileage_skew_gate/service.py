"""Tampered-odometer detection, bounded attenuation, and stale rule fence."""

import math
import statistics
from typing import List, Optional, Sequence

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.depreciation_accum.contracts import AccumState
from boxvan_salvage_eval.odometer_pad_mask.contracts import ScaledLotFeature
from boxvan_salvage_eval.salvage_shard_fold.contracts import SalvageFoldResult

from .contracts import (
    GatedLotAdjustment,
    SkewAssessment,
    SkewGateReport,
    StaleDepreciationFenceError,
)


class MileageSkewGate:
    """Protects salvage valuation cohorts against odometer tampering and stale rules."""

    MIN_ATTENUATION = 0.15

    def __init__(self, min_monthly_km: float = 450.0, max_monthly_km: float = 18000.0) -> None:
        self._min_monthly_km = float(min_monthly_km)
        self._max_monthly_km = float(max_monthly_km)

    def verify_version_fence(
        self,
        active_rule: DepreciationRule,
        active_lock_rev: int,
        fold_result: SalvageFoldResult,
        accum_state: Optional[AccumState] = None,
    ) -> None:
        """Enforce strict rule_version and lock_rev alignment across downstream modules."""
        if fold_result.rule_version != active_rule.version_id:
            raise StaleDepreciationFenceError(
                f"Fold rule_version={fold_result.rule_version} != active={active_rule.version_id}"
            )
        if fold_result.lock_rev != active_lock_rev:
            raise StaleDepreciationFenceError(
                f"Fold lock_rev={fold_result.lock_rev} != active={active_lock_rev}"
            )
        if accum_state is not None:
            if accum_state.rule_version != active_rule.version_id:
                raise StaleDepreciationFenceError(
                    f"Accumulator rule_version={accum_state.rule_version} != active={active_rule.version_id}"
                )
            if accum_state.lock_rev != active_lock_rev:
                raise StaleDepreciationFenceError(
                    f"Accumulator lock_rev={accum_state.lock_rev} != active={active_lock_rev}"
                )

    def evaluate_mileage_skew(
        self,
        features: Sequence[ScaledLotFeature],
        rule: DepreciationRule,
        lock_rev: int,
    ) -> SkewGateReport:
        """Detect odometer tampering / extreme mileage outliers and apply smooth attenuation."""
        ordered = sorted(features, key=lambda f: f.canonical_key)
        for feat in ordered:
            if feat.rule_version != rule.version_id:
                raise StaleDepreciationFenceError(
                    f"Feature {feat.lot_id} bound to {feat.rule_version}, expected {rule.version_id}"
                )

        active = [f for f in ordered if f.mask == 1]
        rates = [self._km_per_month(f) for f in active]

        if not rates:
            empty_assessment = SkewAssessment(
                active_count=0,
                median_km_per_month=0.0,
                mad_km_per_month=0.0,
                tampered_count=0,
                extreme_outlier_count=0,
            )
            masked_adjustments = tuple(self._zero_adjustment(f) for f in ordered)
            return SkewGateReport(
                rule_version=rule.version_id,
                lock_rev=lock_rev,
                assessment=empty_assessment,
                adjustments=masked_adjustments,
                attenuated_total_salvage_cny=0.0,
            )

        median_rate = float(statistics.median(rates))
        abs_devs = [abs(r - median_rate) for r in rates]
        mad_rate = float(statistics.median(abs_devs))
        denom = max(mad_rate * 1.4826, median_rate * 0.15, 1.0)

        adjustments: List[GatedLotAdjustment] = []
        tampered_count = 0
        outlier_count = 0
        attenuated_vals: List[float] = []

        for feat in ordered:
            if feat.mask == 0:
                adjustments.append(self._zero_adjustment(feat))
                continue

            rate = self._km_per_month(feat)
            robust_z = (rate - median_rate) / denom
            weight, reason = self._compute_attenuation(
                feat=feat,
                rate=rate,
                robust_z=robust_z,
                skew_threshold=rule.skew_threshold,
            )
            if reason == "SUSPECTED_ROLLBACK":
                tampered_count += 1
            elif reason == "EXTREME_MILEAGE_OUTLIER":
                outlier_count += 1

            adj_cny = feat.estimated_salvage_cny * weight
            if not math.isfinite(adj_cny):
                adj_cny = 0.0
            attenuated_vals.append(adj_cny)
            adjustments.append(
                GatedLotAdjustment(
                    lot_id=feat.lot_id,
                    region_code=feat.region_code,
                    shard_id=feat.shard_id,
                    mask=1,
                    km_per_month=rate,
                    robust_z=robust_z,
                    attenuation_weight=weight,
                    adjusted_salvage_cny=adj_cny,
                    flagged_reason=reason,
                )
            )

        assessment = SkewAssessment(
            active_count=len(active),
            median_km_per_month=median_rate,
            mad_km_per_month=mad_rate,
            tampered_count=tampered_count,
            extreme_outlier_count=outlier_count,
        )
        return SkewGateReport(
            rule_version=rule.version_id,
            lock_rev=lock_rev,
            assessment=assessment,
            adjustments=tuple(adjustments),
            attenuated_total_salvage_cny=math.fsum(attenuated_vals),
        )

    def _compute_attenuation(
        self,
        feat: ScaledLotFeature,
        rate: float,
        robust_z: float,
        skew_threshold: float,
    ) -> tuple[float, str]:
        if feat.age_months >= 12 and rate < self._min_monthly_km:
            ratio = max(0.0, rate / max(self._min_monthly_km, 1.0))
            weight = max(self.MIN_ATTENUATION, min(0.65, 0.20 + 0.45 * ratio))
            return weight, "SUSPECTED_ROLLBACK"

        abs_z = abs(robust_z)
        if rate > self._max_monthly_km or abs_z > skew_threshold:
            excess = max(0.0, abs_z - skew_threshold)
            weight = max(self.MIN_ATTENUATION, 1.0 / (1.0 + 0.5 * excess + max(0.0, rate / self._max_monthly_km - 1.0)))
            return weight, "EXTREME_MILEAGE_OUTLIER"

        return 1.0, "NORMAL"

    @staticmethod
    def _km_per_month(feat: ScaledLotFeature) -> float:
        effective_months = max(1, feat.age_months)
        return feat.odometer_km / float(effective_months)

    @staticmethod
    def _zero_adjustment(feat: ScaledLotFeature) -> GatedLotAdjustment:
        return GatedLotAdjustment(
            lot_id=feat.lot_id,
            region_code=feat.region_code,
            shard_id=feat.shard_id,
            mask=0,
            km_per_month=0.0,
            robust_z=0.0,
            attenuation_weight=0.0,
            adjusted_salvage_cny=0.0,
            flagged_reason="MASKED_ZERO",
        )
