# tutor_match_ab 数据契约、公式与状态码规范

## 1. 核心数据契约

### 1.1 家长陪练推荐请求 (`LessonMatchRequest`)
| 字段 | 类型 | 约束 | 说明 |
|---|---|---|---|
| `request_id` | `str` | 非空 | 单次推荐请求唯一标识 |
| `family_id` | `str` | 非空 | 琴童家庭标识，分桶主键 |
| `instrument` | `str` | 支持 `piano`/`violin`/`guzheng`/`drums`（中文别名自动映射） | 陪练乐器类型 |
| `exam_grade` | `int` | `1..8`（允许 OOD 透传至增益评估拒判） | 考级级别 |
| `lesson_slot` | `str` | 如 `weekday_evening` / `weekend_morning` / `weekend_afternoon` | 预约课时段 |
| `eval_time_utc` | `str` | 带时区 ISO-8601（如 `2026-12-06T08:00:00Z`） | 分流生效判定时刻 |

### 1.2 正交实验层规则 (`ExperimentRule`)
| 字段 | 类型 | 约束 | 说明 |
|---|---|---|---|
| `rule_id` | `str` | 同层唯一 | 规则唯一编号 |
| `experiment_id` | `str` | 非空 | 所属实验编号 |
| `layer_id` | `str` | 非空 | 所属正交层标识 |
| `priority` | `int` | 数值越大优先级越高 | 同层冲突显式仲裁优先级 |
| `slot_start`, `slot_end` | `int` | `0 <= slot_start < slot_end <= 10000` | 左闭右开槽位区间 `[slot_start, slot_end)` |
| `start_utc`, `end_utc` | `datetime` | 时区感知 UTC，`start_utc < end_utc` | 严格半开生效时间窗 `[start_utc, end_utc)` |
| `control_variant` | `str` | 须存在于 `arms` | 熔断回切目标控制组 |

### 1.3 分流裁决单 (`RoutingDecisionReceipt`)
- `request_id`、`family_id`、`config_version`、`config_hash`
- `layer_assignments`: 每个正交层的命中实验、命中变体、分桶号、是否处于熔断回切态
- `conflict_audit`: 被优先级压制的互斥规则与时间窗重叠告警列表
- `window_overlaps`: 同层槽位与时间窗交叠详情

## 2. 数学公式与数值容差

### 2.1 SHA-256 盐值分桶
$$\text{bucket} = \text{uint64\_be}\big(\text{SHA256}(\text{salt} + \text{":"} + \text{family\_id} + \text{":"} + \text{instrument})[0:8]\big) \bmod 10000$$

### 2.2 样本比例失配（SRM）皮尔逊卡方检验
对 $K$ 个实验组，总曝光 $N = \sum_{i=1}^{K} O_i$，期望流量占比 $p_i$（$\sum p_i = 1, p_i > 0$），期望曝光 $E_i = N \cdot p_i$：
$$\chi^2 = \sum_{i=1}^{K} \frac{(O_i - E_i)^2}{E_i}, \quad df = K - 1, \quad p = Q\left(\frac{df}{2}, \frac{\chi^2}{2}\right)$$
- 容差要求：$\sum p_i$ 允许绝对误差 $10^{-6}$；卡方 p 值与标准分布绝对误差 $< 10^{-6}$。
- 判定规则：当 $p < \alpha_{\text{srm}}$（默认 `0.001`）触发 SRM 告警；当 $p < \alpha_{\text{critical}}$（默认 `0.0001`）允许触发自动熔断。

### 2.3 Welford 单趟在线均值与方差
对观测序列 $x_1, \dots, x_n$，先以共享参考 $r$（优先取控制组首个观测）作平移 $x'_k = x_k - r$，再在 $x'_k$ 上递推：
$$\delta_k = x'_k - \mu_{k-1}, \quad \mu_k = \mu_{k-1} + \frac{\delta_k}{k}, \quad \delta'_k = x'_k - \mu_k, \quad M_{2,k} = M_{2,k-1} + \delta_k \delta'_k$$
样本方差 $s^2 = \max(0, M_{2,n} / (n - 1))$（$n \ge 2$），总体方差 $\sigma^2 = \max(0, M_{2,n} / n)$。报告均值 $\mu = r + \mu_n$。
- 平移在 Sterbenz 区间内为精确运算，故整体评分平移至极端量级（如 $+10^5$..$+10^{12}$）时方差与交叉臂 z 分数保持一致；跨臂 z 分数使用共享参考下的偏差均值差，避免大数相消。
- 容差要求：在基准偏移 $10^5$ 下，计算方差与无偏移真值的相对误差 $< 10^{-7}$；全常量序列方差精确为 `0.0` 且不产生除零异常。
- 内存要求：十万条评分的单趟计算峰值内存不超过 2MB（不含调用方持有的原始输入序列，因计算过程不做任何 O(n) 复制/排序/物化）。

### 2.4 平移 LogSumExp 与温度校准 Softmax
给定 logits $z_1, \dots, z_m$ 与温度 $T > 0$，令 $c = \max_j (z_j / T)$：
$$\text{LSE}_T(z) = c + \ln\left(\sum_{j=1}^{m} \exp\left(\frac{z_j}{T} - c\right)\right), \quad \text{softmax}_T(z)_i = \exp\left(\frac{z_i}{T} - \text{LSE}_T(z)\right)$$
- 容差要求：输入绝对值达 $500$ 时全部输出有限浮点数，$\left|\sum_i \text{softmax}_T(z)_i - 1.0\right| < 10^{-12}$。

## 3. 状态码与熔断状态机

### 3.1 护栏统计状态码
| 状态码 | 含义 |
|---|---|
| `OK` | 统计指标正常，无 SRM 且无空桶 |
| `EMPTY_EXPERIMENT_ALL_ZERO` | 全部实验组曝光均为 0，跳过卡方检验 |
| `EMPTY_ARM_ZERO_IMPRESSIONS` | 存在至少一个零曝光组，标记空桶且不发生 0/0 除法 |
| `SRM_MISMATCH_DETECTED` | 卡方检验 $p < \alpha_{\text{srm}}$，流量分配偏离预期 |
| `CONSTANT_SERIES_ZERO_VARIANCE` | 退课率或指标序列方差为 0，标准差保护生效 |
| `INVALID_EXPECTED_RATIO` | 期望流量占比存在非正数或和不为 1 |

### 3.2 退课熔断状态机 (`CLOSED` -> `OPEN` -> `HALF_OPEN` -> `CLOSED`)
- `CLOSED`：正常放量。若实验组试听退课率超过 `max_dropout_rate`、较控制组抬升超过 `max_dropout_lift_abs`、投诉率超阈值或发生严重 SRM，立即跃迁至 `OPEN` 并生成 `RollbackVoucher`（强制回切至 `control_variant`）。
  - 若遥测携带 `instrument_breakdown` 分乐种明细，则即使整体聚合退课率/抬升未超阈值，只要单一乐种退课恶化也会触发 `INSTRUMENT_DROPOUT_BREACH`，避免等整实验报警而放过已恶化的乐种。
- 回切范围由系统裁定（`RollbackVoucher.scope`）：
  - `SRM_CRITICAL_BREACH` 属于全实验流量分配故障，裁定为 `EXPERIMENT`（整臂回切）。
  - 若分乐种明细能隔离出恶化乐种且仍有健康乐种，裁定为 `INSTRUMENTS`，仅回切 `scope_instruments` 中的乐种，避免少量退课就全量回切挤掉稀缺师资。
  - 无可用明细、或所有乐种皆恶化时回退为 `EXPERIMENT`。
  - 凭证的 `control_variant` 以活动配置中该实验规则声明的控制组为准（与遥测不一致时校正并记录 `CONTROL_VARIANT_RECONCILED_TO_CONFIG`），确保凭证与实际派师去向一致。
- 每张凭证记录 `evidence_fingerprint`（支撑本次回切的证据摘要）。
- `OPEN`：实验流量按候选范围回切控制组。仅当 `eval_time_utc >= opened_at_utc + cooldown_seconds` 才允许进入 `HALF_OPEN`。
- `HALF_OPEN`：以 `half_open_probe_ratio` 试探流量复检；连续健康检查达 `half_open_success_required` 次恢复 `CLOSED`，若再次超标立即重新跃迁至 `OPEN`。
- 证据撤回：对某实验撤回证据后，OPEN 状态失去全部实证支撑即回落 `CLOSED` 并清除回切凭证（`EVIDENCE_RETRACTED_HOLD`）；同一 `evidence_fingerprint` 的退课证据撤回后不得再据此回切，必须有新证据才能再次熔断。撤回不会撤销其他仍有实证的回切。
- 并发切版：回切提交与证据撤回均在乐观锁下重试，遇到 `STALE_VERSION_CONFLICT` 后基于最新版本重放，仍有实证的回切不因并发发布而失效。

### 3.3 增益评估与 OOD 状态码
| 状态码 | 含义 |
|---|---|
| `CALIBRATED_OK` | 在分布包络内，已完成温度校准与置信度估计 |
| `OOD_REJECTED` | 触发 OOD 拒判（原因码含 `OOD_UNSUPPORTED_INSTRUMENT`、`OOD_GRADE_OUT_OF_RANGE`、`OOD_LOW_SAMPLE_SIZE`、`OOD_NON_FINITE_LOGIT`），回落安全控制组 |

### 3.4 配置发版与持久层错误码
- `STALE_VERSION_CONFLICT`：`BEGIN IMMEDIATE` 乐观锁检测到 `expected_version != current_version`，写入被拒绝并回滚。
- `STORAGE_FALLBACK_TEMPDIR`：主存储或导出路径不可写，已降级至系统临时目录并保留完整功能。
