"""Order-invariant regional shard reducer and stabilized ranking weight calculator."""

import hashlib
import json
import math
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Iterable, List, Sequence, Tuple

from boxvan_salvage_eval.odometer_pad_mask.contracts import ScaledLotFeature

from .contracts import (
    FP_SCALE,
    RankedLotResult,
    SalvageFoldResult,
    ShardFoldPartial,
    ShardRuleMismatchError,
)


class SalvageShardFolder:
    """Folds scaled box-van lot features deterministically across shards and batch sizes."""

    def fold_partial(
        self,
        features: Sequence[ScaledLotFeature],
        shard_tag: str = "DEFAULT",
    ) -> ShardFoldPartial:
        """Reduce a micro-batch or regional shard into an associative partial summary."""
        if not features:
            return ShardFoldPartial(
                shard_tag=shard_tag,
                rule_version="",
                lock_rev=0,
                active_count=0,
                masked_count=0,
                total_salvage_fp=0,
                max_logit=float("-inf"),
                active_features=(),
                masked_features=(),
            )

        rule_versions = {f.rule_version for f in features}
        if len(rule_versions) > 1:
            raise ShardRuleMismatchError(f"Mixed rule versions in partial: {sorted(rule_versions)}")
        rule_version = next(iter(rule_versions))

        active = sorted((f for f in features if f.mask == 1), key=lambda f: f.canonical_key)
        masked = sorted((f for f in features if f.mask == 0), key=lambda f: f.canonical_key)

        total_fp = 0
        max_logit = float("-inf")
        for feat in active:
            total_fp += self._quantize_fp(feat.estimated_salvage_cny)
            if feat.salvage_logit > max_logit:
                max_logit = feat.salvage_logit

        return ShardFoldPartial(
            shard_tag=shard_tag,
            rule_version=rule_version,
            lock_rev=1,
            active_count=len(active),
            masked_count=len(masked),
            total_salvage_fp=total_fp,
            max_logit=max_logit,
            active_features=tuple(active),
            masked_features=tuple(masked),
        )

    def merge_partials(
        self,
        partials: Sequence[ShardFoldPartial],
        rule_version: str,
        lock_rev: int,
    ) -> SalvageFoldResult:
        """Merge shard partials in canonical key order and normalize ranking weights."""
        non_empty = [p for p in partials if p.active_count > 0 or p.masked_count > 0]
        for part in non_empty:
            if part.rule_version and part.rule_version != rule_version:
                raise ShardRuleMismatchError(
                    f"Partial {part.shard_tag} bound to {part.rule_version}, expected {rule_version}"
                )

        all_active: List[ScaledLotFeature] = []
        all_masked: List[ScaledLotFeature] = []
        for part in non_empty:
            all_active.extend(part.active_features)
            all_masked.extend(part.masked_features)

        all_active.sort(key=lambda f: f.canonical_key)
        all_masked.sort(key=lambda f: f.canonical_key)

        if not all_active:
            ranked_empty = tuple(
                RankedLotResult(
                    lot_id=f.lot_id,
                    region_code=f.region_code,
                    shard_id=f.shard_id,
                    mask=0,
                    salvage_logit=0.0,
                    ranking_weight=0.0,
                    weight_fp=0,
                    estimated_salvage_cny=0.0,
                    score_fp=0,
                )
                for f in all_masked
            )
            digest = self._compute_digest(rule_version, 0, 0, ())
            return SalvageFoldResult(
                rule_version=rule_version,
                lock_rev=lock_rev,
                active_count=0,
                masked_count=len(all_masked),
                total_salvage_cny=0.0,
                total_salvage_fp=0,
                log_partition=0.0,
                digest_sha256=digest,
                ranked_lots=ranked_empty,
            )

        weights, log_partition = self._stabilized_weights([f.salvage_logit for f in all_active])

        total_fp = 0
        ranked_active: List[RankedLotResult] = []
        for feat, weight in zip(all_active, weights):
            score_fp = self._quantize_fp(feat.estimated_salvage_cny)
            weight_fp = self._quantize_fp(weight)
            total_fp += score_fp
            ranked_active.append(
                RankedLotResult(
                    lot_id=feat.lot_id,
                    region_code=feat.region_code,
                    shard_id=feat.shard_id,
                    mask=1,
                    salvage_logit=feat.salvage_logit,
                    ranking_weight=weight,
                    weight_fp=weight_fp,
                    estimated_salvage_cny=feat.estimated_salvage_cny,
                    score_fp=score_fp,
                )
            )

        ranked_masked = [
            RankedLotResult(
                lot_id=f.lot_id,
                region_code=f.region_code,
                shard_id=f.shard_id,
                mask=0,
                salvage_logit=0.0,
                ranking_weight=0.0,
                weight_fp=0,
                estimated_salvage_cny=0.0,
                score_fp=0,
            )
            for f in all_masked
        ]

        combined = sorted(
            ranked_active + ranked_masked,
            key=lambda r: (r.region_code, r.shard_id, r.lot_id),
        )
        digest = self._compute_digest(
            rule_version,
            len(ranked_active),
            total_fp,
            tuple((r.lot_id, r.weight_fp, r.score_fp) for r in ranked_active),
        )
        total_cny = float(Decimal(total_fp) / Decimal(FP_SCALE))

        return SalvageFoldResult(
            rule_version=rule_version,
            lock_rev=lock_rev,
            active_count=len(ranked_active),
            masked_count=len(ranked_masked),
            total_salvage_cny=total_cny,
            total_salvage_fp=total_fp,
            log_partition=log_partition,
            digest_sha256=digest,
            ranked_lots=tuple(combined),
        )

    def fold_all(
        self,
        features: Sequence[ScaledLotFeature],
        rule_version: str,
        lock_rev: int = 1,
    ) -> SalvageFoldResult:
        """Convenience single-pass fold producing identical output to multi-partial merge."""
        partial = self.fold_partial(features, shard_tag="FULL")
        return self.merge_partials([partial], rule_version=rule_version, lock_rev=lock_rev)

    def _stabilized_weights(self, logits: Sequence[float]) -> Tuple[List[float], float]:
        """Compute max-shifted exponential weights resistant to overflow and underflow."""
        max_val = max(logits)
        with localcontext() as ctx:
            ctx.prec = 34
            shifted_exps: List[Decimal] = []
            for val in logits:
                delta = val - max_val
                exp_val = 0.0 if delta < -700.0 else math.exp(delta)
                shifted_exps.append(Decimal(str(exp_val)))
            denom = sum(shifted_exps, Decimal("0"))
            if denom <= Decimal("0"):
                uniform = 1.0 / len(logits)
                return [uniform for _ in logits], max_val
            weights = [float(x / denom) for x in shifted_exps]
            log_z = max_val + math.log(float(denom))
            return weights, log_z

    @staticmethod
    def quantize_fp(value: float) -> int:
        """Quantize a CNY/weight float to the FP_SCALE fixed-point integer (half-even)."""
        with localcontext() as ctx:
            ctx.prec = 34
            dec = Decimal(str(value)) * Decimal(FP_SCALE)
            return int(dec.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))

    @staticmethod
    def _quantize_fp(value: float) -> int:
        return SalvageShardFolder.quantize_fp(value)

    @staticmethod
    def _compute_digest(
        rule_version: str,
        active_count: int,
        total_fp: int,
        lot_tuples: Iterable[Tuple[str, int, int]],
    ) -> str:
        payload = json.dumps(
            {
                "rule_version": rule_version,
                "active_count": active_count,
                "total_fp": total_fp,
                "lots": list(lot_tuples),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
