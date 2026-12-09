"""Anchor-shifted cohort statistics and zero-contribution masked feature scaler."""

import math
from decimal import Decimal, localcontext
from typing import Sequence, Tuple

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.fleet_lot_ingest.contracts import MaskedLotSlot

from .contracts import CohortMileageStats, ScaledLotFeature, ScalingBatchOutput


class OdometerPadScaler:
    """Computes variance-guarded odometer scaling with strict zeroing for masked slots."""

    def __init__(self, variance_epsilon: float = 1e-12) -> None:
        self._variance_epsilon = max(1e-18, float(variance_epsilon))

    def compute_cohort_stats(self, slots: Sequence[MaskedLotSlot]) -> CohortMileageStats:
        """Compute exact anchor-shifted mileage mean and variance over mask==1 slots only."""
        ordered_active = sorted(
            (s for s in slots if s.mask == 1),
            key=lambda s: s.canonical_key,
        )
        masked_count = sum(1 for s in slots if s.mask == 0)
        active_count = len(ordered_active)

        if active_count == 0:
            return CohortMileageStats(
                active_count=0,
                masked_count=masked_count,
                anchor_km=0.0,
                mean_km=0.0,
                variance_km2=0.0,
                std_km=0.0,
                zero_variance_guarded=True,
            )

        with localcontext() as ctx:
            ctx.prec = 34
            anchor = Decimal(str(ordered_active[0].odometer_clean_km))
            deltas = [Decimal(str(s.odometer_clean_km)) - anchor for s in ordered_active]
            n_dec = Decimal(active_count)
            mean_delta = sum(deltas, Decimal("0")) / n_dec
            mean_dec = anchor + mean_delta

            if active_count < 2:
                return CohortMileageStats(
                    active_count=active_count,
                    masked_count=masked_count,
                    anchor_km=float(anchor),
                    mean_km=float(mean_dec),
                    variance_km2=0.0,
                    std_km=0.0,
                    zero_variance_guarded=True,
                )

            sq_sum = Decimal("0")
            for delta in deltas:
                diff = delta - mean_delta
                sq_sum += diff * diff

            var_dec = sq_sum / n_dec
            variance = max(0.0, float(var_dec))
            guarded = variance <= self._variance_epsilon
            std_val = 0.0 if guarded else math.sqrt(variance)

            return CohortMileageStats(
                active_count=active_count,
                masked_count=masked_count,
                anchor_km=float(anchor),
                mean_km=float(mean_dec),
                variance_km2=0.0 if guarded else variance,
                std_km=std_val,
                zero_variance_guarded=guarded,
            )

    def scale_lots(
        self,
        slots: Sequence[MaskedLotSlot],
        rule: DepreciationRule,
        lock_rev: int = 1,
        stats_override: CohortMileageStats | None = None,
    ) -> ScalingBatchOutput:
        """Scale all slots into salvage feature vectors; masked slots are strictly zeroed."""
        stats = stats_override if stats_override is not None else self.compute_cohort_stats(slots)
        features: list[ScaledLotFeature] = []

        for slot in sorted(slots, key=lambda s: s.canonical_key):
            if slot.mask == 0:
                features.append(
                    ScaledLotFeature(
                        lot_id=slot.lot_id,
                        region_code=slot.region_code,
                        shard_id=slot.shard_id,
                        rule_version=rule.version_id,
                        mask=0,
                        odometer_km=0.0,
                        age_months=0,
                        axle_count=slot.axle_count,
                        box_volume_m3=0.0,
                        reserve_price_cny=0.0,
                        odometer_z=0.0,
                        depreciation_factor=0.0,
                        salvage_logit=0.0,
                        estimated_salvage_cny=0.0,
                    )
                )
                continue

            z_odo = self._safe_z_score(slot.odometer_clean_km, stats)
            dep_factor, logit, est_cny = self._score_active_lot(slot, z_odo, rule)
            features.append(
                ScaledLotFeature(
                    lot_id=slot.lot_id,
                    region_code=slot.region_code,
                    shard_id=slot.shard_id,
                    rule_version=rule.version_id,
                    mask=1,
                    odometer_km=slot.odometer_clean_km,
                    age_months=slot.age_months,
                    axle_count=slot.axle_count,
                    box_volume_m3=slot.box_volume_m3,
                    reserve_price_cny=slot.reserve_price_cny,
                    odometer_z=z_odo,
                    depreciation_factor=dep_factor,
                    salvage_logit=logit,
                    estimated_salvage_cny=est_cny,
                )
            )

        return ScalingBatchOutput(
            rule_version=rule.version_id,
            lock_rev=lock_rev,
            stats=stats,
            features=tuple(features),
        )

    def _safe_z_score(self, odometer_km: float, stats: CohortMileageStats) -> float:
        if stats.zero_variance_guarded or stats.std_km <= 0.0:
            return 0.0
        with localcontext() as ctx:
            ctx.prec = 34
            diff = Decimal(str(odometer_km)) - Decimal(str(stats.mean_km))
            return float(diff / Decimal(str(stats.std_km)))

    def _score_active_lot(
        self,
        slot: MaskedLotSlot,
        z_odo: float,
        rule: DepreciationRule,
    ) -> Tuple[float, float, float]:
        dep_factor, volume_bonus, est_cny = self.estimate_residual(slot, rule)
        logit = math.log(max(dep_factor, 1e-12)) + volume_bonus - 0.12 * z_odo
        return dep_factor, logit, est_cny

    def estimate_residual(
        self,
        slot: MaskedLotSlot,
        rule: DepreciationRule,
    ) -> Tuple[float, float, float]:
        """Compute the cohort-independent residual price components.

        The estimated salvage CNY depends only on the lot's own odometer/age/axle/
        volume and the pinned rule — never on cohort mean/variance — so split-batch
        stable quotes are identical to the 齐批 whole-batch ``score_fp``.  The cohort
        z-score only enters the ranking logit.
        """
        mileage_10k = slot.odometer_clean_km / 10000.0
        axle_factor = 1.0 + 0.05 * max(0, slot.axle_count - 2)
        decay_exp = (
            rule.mileage_decay_rate * mileage_10k
            + rule.axle_age_penalty * slot.age_months * axle_factor
        )
        decay_exp = min(decay_exp, 40.0)
        dep_factor = rule.base_salvage_ratio * math.exp(-decay_exp)
        volume_bonus = 0.08 * math.log1p(slot.box_volume_m3)
        est_cny = slot.reserve_price_cny * dep_factor * (1.0 + 0.02 * volume_bonus)
        return dep_factor, volume_bonus, est_cny
