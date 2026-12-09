# 数据契约与数值规范 (`SPEC.md`)

## 1. 拍卖拍品输入契约 (`AuctionLotRecord`)

| 字段名 | 类型 | 说明 | 边界与异常处理 |
| --- | --- | --- | --- |
| `lot_id` | `str` | 拍品唯一编号（如 `HZ-BV-202604-001`） | 空字符串视为无效空位，掩码置 `0` |
| `region_code` | `str` | 区域拍卖片区代码（如 `华东-宁波`、`华北-沧州`） | 参与标准归约主键 `(region_code, shard_id, lot_id)` |
| `shard_id` | `str` | 分片标识 | 参与分片归约与迟到分片撤回索引 |
| `axle_count` | `int` | 车轴数量（常见 `2/3/4` 轴商用厢车） | `<= 0` 时限制为有效最小轴数 `2` |
| `box_volume_m3` | `float` | 货厢容积（立方米） | 非有限数或 `<= 0` 时置掩码 `0` |
| `odometer_km` | `float \| None` | 表显行驶里程（公里） | `None`、负值、`NaN`/`Inf` 视为缺失里程，掩码置 `0` |
| `age_months` | `int` | 车辆上牌车龄（月） | `< 0` 视为无效字段 |
| `reserve_price_cny` | `float` | 评估底价（人民币元） | `<= 0` 或非有限数视为流拍空位，掩码置 `0` |
| `auction_ts` | `int` | 拍卖开拍/成交时间戳（秒） | 大于 `valuation_cutoff_ts` 的记录被时间窗口护栏隔离 |
| `slot_status` | `str` | 拍位状态（`ACTIVE` / `UNSOLD_PAD` / `MISSING_MILEAGE`） | 非 `ACTIVE` 一律掩码置 `0` |

## 2. 折旧规则版本契约 (`DepreciationRule`)

- `version_id`: 规则版本标识（如 `dep-v1`、`dep-v2`）。
- `base_salvage_ratio`: 基准残值率（`0 < r <= 1`）。
- `mileage_decay_rate`: 里程折旧系数（按万公里衰减）。
- `axle_age_penalty`: 月度车龄与多轴工况折减系数。
- `skew_threshold`: 异常里程偏差门控阈值（用于识别调表车辆）。
- `clip_norm`: 排序梯度 L2 范数裁剪上限。
- `lr_step` / `lr_decay`: 残值排序迭代步长与衰减因子。

## 3. 数值不变量与一致性要求

1. **流拍空位与缺失里程零贡献**：掩码 `mask=0` 的记录不得改变有效样本数 `active_count`、里程均值、方差、残值评分累计和以及梯度向量。
2. **未来拍卖窗口隔离**：任何 `auction_ts > valuation_cutoff_ts` 的记录必须在接入层拦截隔离，禁止进入特征统计与排序权重计算。
3. **跨模式与次序无关一致**：同一有效拍品集合在逐条流式、微批切片、全量合批、随机乱序及多分片归约模式下，残值总分（`Decimal` 定点精度 `10^-9`）、排序概率权重及 SHA-256 摘要必须严格一致。
4. **大偏移与零方差稳定**：当里程存在 `1e9` 量级基础偏移或全片区里程完全相同时，均值/方差计算不得出现相消负方差或除零异常；排序权重归一化必须承受 `+1000` 与 `-1000` 极端对数分值而不产生 `NaN`/`Inf`。
5. **异常里程平滑衰减**：明显低于同车龄合理月均行驶里程下限的疑似调表记录，应触发衰减因子压缩其对队列权重的影响，同时保持总和有限且无数值震荡。
6. **版本回滚与锁并发一致性**：通过 `BEGIN IMMEDIATE` 核验 `expected_lock_rev`；回滚规则版本后，所有基于旧版本累计的梯度检查点与分片结果均被标记为过期，跨模块拒绝混用。

## 4. HTTP 诊断与业务端点

- `GET /healthz`：服务存活与 SQLite WAL 状态检查。
- `GET /routes`：列出当前暴露的全部 HTTP 路由清单。
- `GET /api/rules`：查询当前生效折旧规则版本、锁修订号与历史版本列表。
- `POST /api/lots/evaluate`：提交多片区厢式货车拍品批次，返回分片聚合残值评分、排序权重与落账回执。
- `POST /api/rules/rollback`：在指定 `expected_lock_rev` 下回滚折旧规则版本并清理过期累计状态。
- `POST /api/parity/verify`：对指定拍品集合执行逐条/微批/合批/乱序一致性核验与明细输出。
