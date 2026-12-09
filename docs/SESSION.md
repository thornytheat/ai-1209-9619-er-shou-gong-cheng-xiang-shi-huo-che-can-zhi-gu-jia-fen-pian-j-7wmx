# 分批估价会话：断点续跑、准入裁决与齐批一致性 (`SESSION.md`)

本文档描述 `boxvan_salvage_eval/batch_session/` 在既有分片归约与 WAL 账本之上新增的
**多片区分批到达会话层**，对应任务场景中的七条验收链。所有持久化均落在 `auction_wal_db`
的同一个 SQLite WAL 库中，纯标准库实现。

## 1. 领域对象与持久化状态

| 表 | 作用 | 关键幂等键 |
| --- | --- | --- |
| `valuation_sessions` | 一场拍卖估价会话：截止时间、片区覆盖清单、准入策略、钉扎范围、规则快照、状态 `OPEN/COMPLETE` | `session_id` |
| `session_batches` | 每次到达的批次：服务端单调 `arrival_seq`、钉住的 `rule_version/lock_rev`、裁决 JSON | `(session_id, batch_id)` |
| `session_lots` | 会话内每一条拍品的**原始记录 JSON**、掩码/原因、裁决状态、稳定残值 `quote_score_fp`、权威权重 `quote_weight_fp` | `(session_id, lot_id)` |
| `session_progress` | 齐批终态：规则版本、步号、生效拍品数、参数向量、摘要、`finalized` 标记 | `session_id` |
| `lot_ledger`（扩展列） | 既有报价台账，新增 `session_id / ranking_scope / ranking_authoritative` 与 `(session_id, lot_id)` 复合索引 | `idempotency_key + lot_id` |
| `accum_checkpoints` | 齐批折旧检查点 `session-<sid>-accum`，参与既有版本回滚隔离 | `checkpoint_id` |

批次提交与齐批终态各自是单个 `BEGIN IMMEDIATE` 事务；同一连接上的会话写事务由
`AuctionWalLedger` 内的 `RLock` 串行化，多进程/多连接则由 SQLite WAL 写锁与
`busy_timeout` + 有限重试保护。

## 2. 七条验收链的实现映射

1. **中断后重启不重跑**：批次事务原子落库；进程重启后用同一文件库构造新的
   `AuctionWalLedger + BatchSessionEngine`，`resume_session` 读回已提交批次与计数；
   以相同 `batch_id` 重新 `submit_batch` 命中 `session_batches` 主键，直接回放存储的
   裁决回执，不做任何计算或写入。
2. **乱序分批与整批一致**：每批原始记录持久化；`finalize_session` 从 `session_lots`
   还原全部原始拍品，运行与一次性整批完全相同的
   `ingest → 全局锚点统计 → scale → fold_all → accumulate/flush` 管线。
   `score_fp` 来自与队列无关的残值公式（`OdometerPadScaler.estimate_residual`），
   `weight_fp` 来自全队列 logit 的最大值偏移稳定 softmax；因此
   `(lot_id, score_fp, weight_fp)` 映射、SHA-256 摘要与权重降序排序逐位一致
   （`tests/test_batch_session_acceptance.py` 与 `fuzz` 随机试验锁定）。
3. **台账与折旧进度只生效一次**：早期稳定报价以稳定键
   `session:<sid>:batch:<bid>` 写入 `lot_ledger`，拍品主键去重；齐批在同一事务内
   `executemany` 对账权重（已入账行 UPDATE、严格策略下 HELD 拍品以
   `session:<sid>:final` 补插），并写 `session_progress.finalized=1` 与检查点。
   重复 `finalize`/重启后再 `finalize` 走只读回放路径，返回存储签名，不再产生
   台账行、不再推进步号（`step_count` 恒为 1，参数等于单次整批步更新）。
4. **并发换版只认一版规则**：`pin_scope="session"`（默认）在建场时快照规则参数，
   整场所有批次使用同一版本；`pin_scope="batch"` 在每个批次接入瞬间读取当前生效规则
   并保存完整快照（`valuation_sessions.rule_snapshot_json` 或
   `depreciation_rules` 历史版本）。批次内全部拍品与台账行携带同一 `rule_version`，
   提交不依赖“当前仍为激活版本”的 CAS，因此换版提交与批次提交并发时，已钉扎批次
   仍原子落账且不混版；换版后的新批次自然使用新版本。齐批一致性只在**同版集合**上
   要求（任务原文“与同版整批一致”）。
5. **缺片与准入裁决**：`AdmissionPolicy(expected_regions, min_region_coverage,
   ledger_before_coverage)` 由系统逐拍裁决：
   - 未来时间窗 → `QUARANTINED`；空位/缺里程/非法字段 → `MASKED`（零贡献）；
   - 有效拍品在覆盖未达标且 `ledger_before_coverage=False` 时 → `HELD`，不进台账；
   - 覆盖达标，或策略允许先报稳定价 → `ADMITTED`，立即入账队列无关的 `score_fp`，
     但早期行 `weight_fp=0 / ranking_scope=BATCH_STABLE`，**不发布缺片全局排序**；
   - 齐批 `finalize` 满足覆盖门槛（或显式 `force=True`）后，所有有效拍品获得权威
     权重与排序，HELD 拍品在终态事务中补入账。覆盖不足且未 force 时
     `finalize` 抛 `SessionNotCompleteError`（HTTP 映射 409）并列出缺失片区。
6. **齐批一致（同版）**：见第 2 条；`run` 场景分别用“随机乱序切块”和“按片区分批”
   两种切法与 dep-v1 整批对拍。
7. **万条性能 ≤ 两倍**：`run_split_vs_whole_benchmark(10_000, 32)` 以相同确定性
   数据、单核、无 tracing 开销计时，并用 `tracemalloc` 独立轮次测峰值；乱序分批
   归约（共享全局矩 + 每批 partial + 树合并）相对整批的实测比值约
   **时间 1.05–1.15×、峰值内存 ≈ 1.0×**，且摘要/定点映射/排序/步参数全部相同。
   另提供 `run_durable_session_benchmark` 度量含 SQLite/JSON 持久化与重启对账的
   端到端开销（仅信息性，不参与 2× 算法探针裁决）。

## 3. HTTP 端点（在既有路由上扩展）

| 方法路径 | 载荷要点 | 说明 |
| --- | --- | --- |
| `POST /api/sessions/create` | `session_id, valuation_cutoff_ts, expected_regions?, policy?, pin_scope?, rule_version?` | 创建或幂等重开会话 |
| `POST /api/sessions/submit` | `session_id, batch_id, lots[], idempotency_key?, rule_version?` | 提交一批并返回逐拍裁决与覆盖快照 |
| `POST /api/sessions/resume` | `session_id` | 重启后恢复：已提交批次、计数、覆盖、终态回放 |
| `POST /api/sessions/finalize` | `session_id, rule_version?, force?` | 齐批权威归约、台账对账、折旧步一次提交 |
| `POST /api/split/bench` | `items, split_batches, seed?` | 分批 vs 整批 2× 性能/一致性探针 |

错误映射：`SessionNotFoundError → 404`，`SessionNotCompleteError/SessionStateError/
OptimisticLockError → 409`，参数错误 → 400。`GET /routes` 已列出全部路由。

## 4. CLI

```bash
# 完整叙事验收（文件库 + 进程内“断连→新连接重启”+ 线程并发换版 + 10k 性能门）
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli run [--items 240] [--split-batches 8] \
    [--bench-items 10000] [--db-path PATH] [--seed 2611]
# 随机乱序/策略/重试对抗
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli fuzz --trials 16 --items 90
# 万条分批/整批比值探针
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli split-bench --items 10000 --split-batches 32
# 对既有文件库做会话恢复查询
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli resume-session --db-path PATH --session-id SID
```

`run` 退出码为 0 当且仅当全部检查通过（JSON 中 `ok/all_passed=true`，`checks` 逐项
可审计）；`fuzz` 与 `split-bench` 同理以 `all_passed/passed` 决定退出码。

## 5. 与既有版本回滚隔离的关系

会话齐批检查点 `session-<sid>-accum` 与 `primary-accum` 一样写入 `accum_checkpoints`，
规则发布/回滚会把非目标版本或全部 ACTIVE 检查点置为 `STALE`；会话批次自身钉扎的
历史规则行仍保留在 `depreciation_rules`（发布新版本使用新 `version_id`，不覆盖
旧参数），因此“换版瞬间在途批次按旧版完整入账”与“回滚后旧版梯度/分片状态拒绝
混用”两条不变量同时成立：前者是已提交报价的版本审计事实，后者约束的是后续累计与
跨模块合并。
