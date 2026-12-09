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

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m boxvan_salvage_eval.cli serve --host 0.0.0.0 --port 8000
```

## 核心能力

- **流拍空位与缺失里程零贡献掩码**：自动识别流拍空位（`UNSOLD_PAD`）、缺失里程（负值/空值/非有限数）及未来窗口拍卖记录，严格屏蔽其对均值、方差、梯度与分片累计值的贡献。
- **次序无关分片归约与微批/合批一致**：通过标准主键排序与高精度定点数/补偿求和，保证逐条、微批、合批、任意乱序与多片区树形归约下的残值排序权重与校验摘要完全一致。
- **极端数值稳定护栏**：提供大偏移锚点移位方差、常量/空桶零除保护、以及最大对数偏移稳定的排序概率归一化，防止溢流或相消误差。
- **调表异常门控与陈旧状态隔离**：对疑似里程回拨的异常车辆执行平滑衰减而不污染同车龄队列分布，并对过期折旧参数版本实施硬栅栏拦截。
- **SQLite WAL 账本与版本回滚**：基于 `PRAGMA journal_mode=WAL` 与 `BEGIN IMMEDIATE` 乐观锁实现幂等去重、迟到分片撤回重算，以及折旧规则版本回滚的跨模块联动隔离。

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
  auction_wal_db/                       SQLite WAL 规则账本、乐观锁与撤回回滚引擎
  lot_parity_bench/                     乱序/分片一致性校验与内存/吞吐基准探针
  coordinator.py                        端到端估价与规则版本协同编排器
  http_api.py                           标准库 ThreadingHTTPServer 诊断与估价服务
  cli.py                                命令行入口（demo / bench / fault-replay / serve）
tests/                                  全模块独立单元测试与 CLI/HTTP 集成测试
```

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
