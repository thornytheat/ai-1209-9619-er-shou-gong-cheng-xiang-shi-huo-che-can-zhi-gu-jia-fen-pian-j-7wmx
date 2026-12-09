# 系统架构设计 (`DESIGN.md`)

## 1. 模块边界与严格有向无环依赖（DAG）

系统拆分为七个物理独立的业务子包，跨模块仅允许通过各自公开契约（`contracts.py`）、服务门面（`service.py`）与包入口（`__init__.py`）交互，禁止任何循环依赖或跨模块穿透内部实现：

```text
auction_wal_db  <──────────────────────────────────────┐
      ▲                                                │
      │ (DepreciationRule / 锁修订 / 账本状态)          │
fleet_lot_ingest ──> odometer_pad_mask ──> salvage_shard_fold ──> depreciation_accum ──> mileage_skew_gate
      ▲                    ▲                     ▲                      ▲                     ▲
      └────────────────────┴─────────────────────┴──────────────────────┴─────────────────────┴── lot_parity_bench
```

### 各子包职责说明

- **`auction_wal_db`**：SQLite WAL 模式持久化账本，管理折旧参数版本表、全局乐观锁修订号（`wal_lock_state`）、幂等键账本（`lot_ledger`）及梯度累计检查点（`accum_checkpoints`）。所有写事务均通过 `BEGIN IMMEDIATE` 与 `expected_lock_rev` 执行并发保护。
- **`fleet_lot_ingest`**：区域拍品接入与微批切片器。校验拍位状态、缺失里程与未来开拍时间戳，对无效或超时空位生成零掩码与隔离清单，并为有效拍品附带标准排序主键。
- **`odometer_pad_mask`**：车龄与里程特征缩放器。采用锚点移位两遍法计算稳健均值与方差，结合零贡献掩码屏蔽空位与缺失值，对单样本或常量队列返回安全零偏置特征，并绑定 `DepreciationRule` 折旧参数输出基础残值对数分值。
- **`salvage_shard_fold`**：跨片区确定性残值归约器。先按 `(region_code, shard_id, lot_id)` 升序整理，再利用高精度定点十进制（`Decimal` 量化至 `10^-9`）与精确浮点累加执行多片区树形归约，同时应用最大值偏移稳定的概率归一化输出残值排序权重。
- **`depreciation_accum`**：残值排序梯度累积器。绑定 `(rule_version, lock_rev)` 标记，支持逐条/微批累积后按标准键序执行 L2 范数裁剪与步长衰减更新，若检测到版本或锁修订不一致则立即阻断并触发重置。
- **`mileage_skew_gate`**：调表里程离群衰减门控与版本栅栏。基于队列稳健中位数绝对偏差与月均里程下限检测异常调表记录，平滑压缩异常权重，并核验分片汇总与数据库激活规则的一致性。
- **`lot_parity_bench`**：多模式一致性验证与内存性能探针。比较单条、微批、全量、随机乱序与分片归约输出是否零偏差，利用 `tracemalloc` 校验大批量流式处理时的线性内存特征。

## 2. 事务状态机与跨模块版本回滚联动

1. **规则发布与回滚**：当 `auction_wal_db` 执行规则回滚（例如从 `dep-v2` 回退至 `dep-v1`）时，事务在 `BEGIN IMMEDIATE` 内将 `active_version` 更新为 `dep-v1`，递增 `lock_rev`，并将所有非目标版本的 `accum_checkpoints` 置为 `STALE`。
2. **下游状态隔离**：`odometer_pad_mask`、`salvage_shard_fold`、`depreciation_accum` 与 `mileage_skew_gate` 均强制携带 `rule_version` 与 `lock_rev` 令牌。回滚后任何残留在内存中的旧版本累计梯度或分片中间态都会被 `mileage_skew_gate` 与 `depreciation_accum` 拒绝合并，强制基于回滚后的规则重建。
3. **迟到分片撤回重算**：当某片区发现延迟到达的瑕疵记录或重传分片时，`auction_wal_db.retract_shard` 将原分片记录标为 `RETRACTED` 并返回撤回摘要，使聚合层仅对现存 `APPLIED` 记录重算，确保总和与幂等重放精确无误。

## 3. 分批会话状态机与续跑裁决（`batch_session`）

`batch_session` 位于编排层，依赖既有 `fleet_lot_ingest / odometer_pad_mask / salvage_shard_fold / depreciation_accum / mileage_skew_gate / auction_wal_db`，不被任何下层模块反向依赖：

```text
create_session(OPEN, 钉扎规则快照/覆盖清单/AdmissionPolicy)
   └─ submit_batch × N
        ├─ 接入掩码/未来窗口隔离
        ├─ 批次内钉住单一 (rule_version, lock_rev) 快照
        ├─ 覆盖快照 + 逐拍裁决 ADMITTED / HELD / MASKED / QUARANTINED
        └─ 单事务写 session_batches/session_lots + lot_ledger 稳定报价（批次键幂等）
   └─ resume_session（新进程/新连接读回全部已提交状态，重复批次直接回放）
   └─ finalize_session（齐批）
        ├─ 从 session_lots 原始 JSON 还原全量拍品，运行与整批相同的全局管线
        ├─ 单事务对账 session_lots 权威权重、lot_ledger 权重、session_progress、accum_checkpoints
        └─ COMPLETE（finalized=1）；重复 finalize/重启仅回放，折旧步与台账不再生效
```

并发换版时，`pin_scope="session"` 使整场会话绑定建场规则；`pin_scope="batch"` 使每个在途批次绑定接入瞬间的生效版本，批次事务不校验“当前激活版本”，从而保证同批单版本且换版不打断在途入账。准入策略把“能否先报价”（与队列无关的定点残值）与“能否发布权威排序”（必须齐批全局 softmax）分离，由系统显式裁决并随回执返回。性能探针 `run_split_vs_whole_benchmark` 以万条乱序分批对拍整批，锁定耗时与峰值内存各 ≤ 2×。
