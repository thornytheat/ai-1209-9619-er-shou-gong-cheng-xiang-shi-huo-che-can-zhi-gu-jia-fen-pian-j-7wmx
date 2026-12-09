"""Deterministic gradient accumulation, L2 norm clipping, and rollback reset."""

import math
from decimal import Decimal, localcontext
from typing import Dict, Iterable, List, Sequence, Tuple

from boxvan_salvage_eval.auction_wal_db.contracts import DepreciationRule
from boxvan_salvage_eval.salvage_shard_fold.contracts import RankedLotResult, SalvageFoldResult

from .contracts import (
    AccumState,
    GradientContribution,
    StaleRuleVersionError,
    StepUpdateResult,
)


class DepreciationAccumulator:
    """Accumulates order-invariant ranking gradients with version fencing and clipping."""

    def __init__(self, rule: DepreciationRule, lock_rev: int = 1) -> None:
        self._rule = rule
        self._lock_rev = lock_rev
        self._step_count = 0
        self._params = (
            float(rule.base_salvage_ratio),
            float(rule.mileage_decay_rate),
            float(rule.axle_age_penalty),
        )
        self._pending: Dict[Tuple[str, str, str], GradientContribution] = {}

    def state(self) -> AccumState:
        """Return immutable snapshot of current accumulator binding and parameters."""
        return AccumState(
            rule_version=self._rule.version_id,
            lock_rev=self._lock_rev,
            step_count=self._step_count,
            pending_count=len(self._pending),
            params=self._params,
        )

    def reset_for_rule(self, rule: DepreciationRule, lock_rev: int) -> None:
        """Discard stale pending gradients and rebind accumulator after rule rollback."""
        self._rule = rule
        self._lock_rev = lock_rev
        self._step_count = 0
        self._params = (
            float(rule.base_salvage_ratio),
            float(rule.mileage_decay_rate),
            float(rule.axle_age_penalty),
        )
        self._pending.clear()

    def compute_lot_gradient(
        self,
        ranked_lot: RankedLotResult,
        rule_version: str,
        lock_rev: int,
    ) -> GradientContribution:
        """Compute deterministic per-lot ranking gradient; masked lots yield zero."""
        self._check_version(rule_version, lock_rev)
        if ranked_lot.mask == 0:
            return GradientContribution(
                lot_id=ranked_lot.lot_id,
                region_code=ranked_lot.region_code,
                shard_id=ranked_lot.shard_id,
                rule_version=rule_version,
                lock_rev=lock_rev,
                grad_vec=(0.0, 0.0, 0.0),
            )
        target_ratio = min(
            1.0,
            max(0.05, ranked_lot.estimated_salvage_cny / max(1.0, ranked_lot.estimated_salvage_cny + 50000.0)),
        )
        residual = ranked_lot.ranking_weight - target_ratio * 0.1
        g0 = residual * 0.5
        g1 = residual * math.tanh(ranked_lot.salvage_logit) * 0.25
        g2 = residual * (1.0 / (1.0 + abs(ranked_lot.salvage_logit))) * 0.15
        return GradientContribution(
            lot_id=ranked_lot.lot_id,
            region_code=ranked_lot.region_code,
            shard_id=ranked_lot.shard_id,
            rule_version=rule_version,
            lock_rev=lock_rev,
            grad_vec=(g0, g1, g2),
        )

    def accumulate_lot(self, contrib: GradientContribution) -> None:
        """Buffer a single lot gradient keyed canonically for micro-batch equivalence."""
        self._check_version(contrib.rule_version, contrib.lock_rev)
        if contrib.grad_vec == (0.0, 0.0, 0.0):
            return
        self._pending[contrib.canonical_key] = contrib

    def accumulate_fold(self, fold_result: SalvageFoldResult) -> int:
        """Accumulate all active lots from a regional fold result."""
        self._check_version(fold_result.rule_version, fold_result.lock_rev)
        added = 0
        for lot in fold_result.ranked_lots:
            if lot.mask == 0:
                continue
            contrib = self.compute_lot_gradient(
                lot,
                rule_version=fold_result.rule_version,
                lock_rev=fold_result.lock_rev,
            )
            self.accumulate_lot(contrib)
            added += 1
        return added

    def retract_lot_ids(self, lot_ids: Iterable[str]) -> int:
        """Remove pending gradients belonging to retracted shards before step flush."""
        target_ids = set(lot_ids)
        keys_to_drop = [k for k, v in self._pending.items() if v.lot_id in target_ids]
        for key in keys_to_drop:
            del self._pending[key]
        return len(keys_to_drop)

    def flush_step(self) -> StepUpdateResult:
        """Reduce buffered gradients in canonical order, clip norm, decay LR, and step."""
        ordered_items = [self._pending[k] for k in sorted(self._pending)]
        count = len(ordered_items)
        if count == 0:
            eff_lr = self._effective_lr(self._step_count)
            return StepUpdateResult(
                rule_version=self._rule.version_id,
                lock_rev=self._lock_rev,
                step_index=self._step_count,
                applied_lot_count=0,
                raw_norm=0.0,
                clipped_norm=0.0,
                effective_lr=eff_lr,
                clipped=False,
                raw_grad=(0.0, 0.0, 0.0),
                applied_grad=(0.0, 0.0, 0.0),
                updated_params=self._params,
            )

        raw_grad = self._sum_gradients_decimal(ordered_items, count)
        raw_norm = math.sqrt(sum(g * g for g in raw_grad))
        clip_limit = self._rule.clip_norm
        if raw_norm > clip_limit and raw_norm > 0.0:
            scale = clip_limit / raw_norm
            applied_grad = (
                raw_grad[0] * scale,
                raw_grad[1] * scale,
                raw_grad[2] * scale,
            )
            clipped_norm = clip_limit
            clipped = True
        else:
            applied_grad = raw_grad
            clipped_norm = raw_norm
            clipped = False

        eff_lr = self._effective_lr(self._step_count)
        new_params = (
            max(0.05, min(1.0, self._params[0] - eff_lr * applied_grad[0])),
            max(0.0, self._params[1] - eff_lr * applied_grad[1] * 0.01),
            max(0.0, self._params[2] - eff_lr * applied_grad[2] * 0.01),
        )
        self._params = new_params
        self._step_count += 1
        self._pending.clear()

        return StepUpdateResult(
            rule_version=self._rule.version_id,
            lock_rev=self._lock_rev,
            step_index=self._step_count,
            applied_lot_count=count,
            raw_norm=raw_norm,
            clipped_norm=clipped_norm,
            effective_lr=eff_lr,
            clipped=clipped,
            raw_grad=raw_grad,
            applied_grad=applied_grad,
            updated_params=new_params,
        )

    def _effective_lr(self, step_idx: int) -> float:
        return self._rule.lr_step / (1.0 + self._rule.lr_decay * step_idx)

    def _check_version(self, rule_version: str, lock_rev: int) -> None:
        if rule_version != self._rule.version_id or lock_rev != self._lock_rev:
            raise StaleRuleVersionError(
                f"Accumulator bound to ({self._rule.version_id}, rev={self._lock_rev}), "
                f"rejected ({rule_version}, rev={lock_rev})"
            )

    @staticmethod
    def _sum_gradients_decimal(
        items: Sequence[GradientContribution],
        count: int,
    ) -> Tuple[float, float, float]:
        with localcontext() as ctx:
            ctx.prec = 34
            acc0 = Decimal("0")
            acc1 = Decimal("0")
            acc2 = Decimal("0")
            for item in items:
                acc0 += Decimal(str(item.grad_vec[0]))
                acc1 += Decimal(str(item.grad_vec[1]))
                acc2 += Decimal(str(item.grad_vec[2]))
            denom = Decimal(count)
            return (float(acc0 / denom), float(acc1 / denom), float(acc2 / denom))
