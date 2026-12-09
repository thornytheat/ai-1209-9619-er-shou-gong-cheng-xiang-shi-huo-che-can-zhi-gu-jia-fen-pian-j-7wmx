> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 二手工程厢式货车残值估价分片聚合引擎 (`boxvan_salvage_eval`)

面向二手商用工程厢式货车交易检索与估价排序的多片区拍卖特征分片聚合系统，基于 Python 3.11 标准库构建，无第三方依赖。

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli demo
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli bench --items 400
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli fault-replay

# 2b. Full split-batch acceptance replay (crash/restart, exactly-once, admission,
#     concurrent version pinning, 齐批 parity, and the 10k <=2x perf gate)
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli run
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli fuzz --trials 16
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli split-bench --items 10000

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli serve --host 0.0.0.0 --port 8000
```

## 核心能力

- **流拍空位与缺失里程零贡献掩码**：自动识别流拍空位（`UNSOLD_PAD`）、缺失里程（负值/空值/非有限数）及未来窗口拍卖记录，严格屏蔽其对均值、方差、梯度与分片累计值的贡献。
- **次序无关分片归约与微批/合批一致**：通过标准主键排序与高精度定点数/补偿求和，保证逐条、微批、合批、任意乱序与多片区树形归约下的残值排序权重与校验摘要完全一致。
- **极端数值稳定护栏**：提供大偏移锚点移位方差、常量/空桶零除保护、以及最大对数偏移稳定的排序概率归一化，防止溢流或相消误差。
- **调表异常门控与陈旧状态隔离**：对疑似里程回拨的异常车辆执行平滑衰减而不污染同车龄队列分布，并对过期折旧参数版本实施硬栅栏拦截。
- **SQLite WAL 账本与版本回滚**：基于 `PRAGMA journal_mode=WAL` 与 `BEGIN IMMEDIATE` 乐观锁实现幂等去重、迟到分片撤回重算，以及折旧规则版本回滚的跨模块联动隔离。
- **分批会话、断点续跑与系统准入裁决**：`batch_session` 子包把多片区拍品按乱序批次持久化到 SQLite（`valuation_sessions / session_batches / session_lots / session_progress`）。中断后用同一库重新打开引擎即可 `resume`，已提交批次按 `(session_id, batch_id)` 回放、绝不重跑；台账按稳定批次键与拍品主键去重，齐批终态在单个事务内对账并只应用一次折旧步。每批在接入瞬间钉住唯一折旧规则版本快照，并发换版不会让同批报价混用规则；`AdmissionPolicy` 按片区覆盖清单逐拍裁决 `ADMITTED / HELD / MASKED / QUARANTINED`，缺片时只入账与队列无关的稳定残值报价，全局排序权重仅在齐批后权威发布。齐批后乱序分批的 `score_fp / weight_fp / SHA-256 / 排序` 与同版整批逐位一致；`run` 与 `split-bench` 内置万条单核耗时/峰值内存 ≤ 整批两倍的对拍探针。

## 目录结构

```text
config/defaults.json                    默认折旧参数与分片阈值配置
docs/SPEC.md                            数据契约、数值不变量与接口规范
docs/DESIGN.md                          分片聚合架构、DAG 边界与事务状态机设计
src/boxvan_salvage_eval/
  fleet_lot_ingest/                     片区拍卖批次接入、空位掩码与时间窗口护栏
  odometer_pad_mask/                    里程/车龄特征缩放、零贡献掩码与方差稳定器
  salvage_shard_fold/                   跨片区残值特征归约与次序无关排序权重计算
  depreciation_accum/                   残值排序梯度累积、范数裁剪与步长衰减
  mileage_skew_gate/                    调表异常衰减门控与折旧版本一致性栅栏
  auction_wal_db/                       SQLite WAL 规则账本、乐观锁与撤回回滚引擎（含分批会话持久化表）
  batch_session/                        乱序分批会话、断点续跑、准入裁决、版本钉扎与齐批对拍/性能探针
  lot_parity_bench/                     乱序/分片一致性校验与内存/吞吐基准探针
  coordinator.py                        端到端估价与规则版本协同编排器（含分批会话门面）
  http_api.py                           标准库 ThreadingHTTPServer 诊断与估价服务
  cli.py                                命令行入口（demo / run / fuzz / bench / split-bench / fault-replay / serve）
  tests/                                  全模块独立单元测试、CLI/HTTP 集成测试与分批会话验收测试
```

## 分批会话工作流（断点续跑 / 准入裁决 / 齐批一致）

```python
from boxvan_salvage_eval.coordinator import SalvageEvaluationCoordinator
from boxvan_salvage_eval.batch_session import AdmissionPolicy

coord = SalvageEvaluationCoordinator(db_path="/data/auction.sqlite3")  # 文件库即可跨进程重启
sid = "AUCTION-20261209-01"
coord.sessions.create_session(
    sid, valuation_cutoff_ts=1_900_000_000,
    expected_regions=["华东-宁波", "华北-沧州", "华南-佛山", "西南-成都"],
    policy=AdmissionPolicy(min_region_coverage=1.0, ledger_before_coverage=True),
    pin_scope="session",          # 整场钉住建场时的规则版本；pin_scope="batch" 则每批钉当时生效版本
)
# 每个片区/微批到达时提交（batch_id 必须稳定，重试即幂等回放）：
receipt = coord.sessions.submit_batch(sid, region_lots, batch_id="REGION-HD")
# 中断后新进程重新构造 coordinator，再恢复并继续提交剩余批次：
state = coord.sessions.resume_session(sid)
final = coord.sessions.finalize_session(sid)   # 齐批：全局重算 + 台账对账 + 折旧步只生效一次
```

- `POST /api/sessions/create|submit|resume|finalize` 与 `POST /api/split/bench` 暴露同一能力；
- `python -m boxvan_salvage_eval.cli run` 以文件 SQLite 重放完整故障链并输出 23 项裁决（`ok/all_passed`），
  `fuzz` 做随机乱序/策略/重试对抗，`split-bench --items 10000` 输出分批 vs 整批的耗时/峰值内存比值与逐位一致性。
- 详细状态机与不变量见 [docs/SESSION.md](docs/SESSION.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## 快速运行

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行标准演示流程
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli demo

# 运行 O(N) 吞吐与内存基准测试
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli bench --items 500

# 运行并发冲突、迟到分片撤回与版本回滚故障重放
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli fault-replay

# 启动 HTTP 服务（容器内端口 8000，宿主机映射 18378）
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli serve --host 0.0.0.0 --port 8000
```

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18378` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18378/healthz
docker compose down --remove-orphans -v
```
