# tutor_match_ab 系统工程设计

## 1. 背景与业务目标

在线乐器陪练平台的师资推荐同时运行多组召回、重排与试听课时段策略实验。由于家长试听转化对教学匹配度高度敏感，实验系统需要同时解决五个核心工程问题：
1. 同一琴童家庭在同一互斥流量层内只能命中唯一实验，且跨正交层（如师资重排层与试听排课层）相互独立。
2. 当运营或算法配置出现槽位重叠、时间窗交叠或规则列表乱序时，分流裁决必须保持确定性与可审计性。
3. 实时监控实验流量是否出现样本比例失配（SRM）及试听退课率、家长投诉率异常波动，在大基数偏移或零曝光桶场景下保持数值稳定。
4. 试听退课率飙升或 SRM 严重失配时，通过有限状态机自动熔断实验并签发一键回切原控制组的凭证，支持冷却后半开探针恢复。
5. 实验配置发版与熔断回切在并发写入下保持强一致（乐观锁），并保证新配置哈希即时穿透所有下游缓存。

## 2. 模块架构与依赖方向

系统采用严格无环（DAG）的 7 子包分层结构，跨模块仅允许导入目标模块的 `contracts.py`、`service.py` 或 `__init__.py`，禁止穿透私有计算文件：

```text
core.exp_wal_store (SQLite WAL 乐观锁 + 原子 JSON 落盘 + 只读回退)
   ▲
   ├── exp_state_registry (M6: 版本化配置发版、回切持久化、config_hash 广播失效)
   ├── lesson_req_router  (M1: 家长/琴童请求规范化与 SHA-256 盐值分桶)
   ├── srm_guardrail_stat (M3: 皮尔逊卡方 SRM 检验、Welford 方差与空桶防护)
   │
   ├── ortho_layer_matrix (M2 -> M1.contracts, M6.contracts: 互斥槽位优先级仲裁与半开 UTC 时间窗)
   ├── dropout_breaker    (M4 -> M3.contracts, M6.contracts: 熔断状态机与控制组回切凭证)
   ├── uplift_cal_eval    (M5 -> M1.contracts: 完课率增益评估、平移 Softmax 与 OOD 拒判)
   │
   └── ab_decision_ledger (M7 -> M1..M6.contracts, core: 哈希绑定缓存与审计快照原子导出)
```

入口层由 `cli.py` 与 `server.py` 组合上述服务，构成完整的离线命令行演示与在线 HTTP API 服务。

## 3. 核心算法与数值稳定性设计

### 3.1 确定性分桶与规则顺序无关仲裁
- `lesson_req_router` 使用 `SHA-256(f"{layer_salt}:{family_id}:{instrument}")` 取前 8 字节大端无符号整数对 `bucket_space=10000` 取模，保证同一家庭在同一实验层稳定落桶，而不同 `layer_salt` 保持正交无关。
- `ortho_layer_matrix` 先对规则执行严格半开 UTC 时间窗过滤 `start_utc <= eval_time_utc < end_utc`，并检测同层槽位区间与时间窗同时相交的冲突对；随后按显式元组 `(-priority, rule_id)` 排序，使结果与输入规则排列顺序完全无关，所有被压制规则记入 `conflict_audit`。

### 3.2 SRM 卡方检验与 Welford 在线方差
- `srm_guardrail_stat` 对全零曝光或单个零曝光实验组返回显式状态码（`EMPTY_EXPERIMENT_ALL_ZERO` / `EMPTY_ARM_ZERO_IMPRESSIONS`），避免 `0/0` 除零异常。
- 卡方上尾 p 值由纯 Python 标准库实现：自由度 $k=1$ 采用 `math.erfc(math.sqrt(chi2 / 2.0))`，高自由度采用正则化上不完全伽马函数 $Q(k/2, \chi^2/2)$（小参数用级数展开，大参数用 Lentz 连分式收敛）。
- 退课率/投诉指标方差采用 Welford 单趟在线递推，先以控制组首个观测为共享参考平移观测值再递推，对带有 $10^5$ 乃至更高量级偏移的观测序列不发生相消精度损失，且跨臂 z 分数使用偏差均值差以保持一致；对全常量序列直接识别零方差并输出 `CONSTANT_SERIES_ZERO_VARIANCE`。整个计算过程零 O(n) 复制/排序，十万条评分的计算峰值内存受控在 2MB 以内（不含原始输入）。
- `dropout_breaker` 依据遥测中的 `instrument_breakdown` 分乐种归属，由系统裁定回切范围：严重 SRM 全臂回切，否则仅回切真正退课恶化的乐种（保留健康乐种的稀缺师资）；分乐种明细也支持在整体聚合未报警时提前捕捉单一乐种恶化。凭证的 `control_variant` 以活动配置规则声明为准，保证凭证与实际派师去向一致；凭证绑定 `evidence_fingerprint`，证据撤回后同一证据不得再作为回切依据。

### 3.3 增益评估、极端得分平移与 OOD 拒判
- `uplift_cal_eval` 在计算多师资候选组的完课率增益分布时，对 logits 执行最大值平移 `m = max(logits)` 后再计算 LogSumExp 与温度缩放 Softmax，在 $\pm 500$ 极端打分下无上溢或下溢。
- 对超出支持乐器集合（钢琴/小提琴/古筝/架子鼓）、考级范围（1–8 级）或样本量不足最小阈值的输入返回 `OOD_REJECTED` 拒判结果，并回落至安全控制组。

## 4. 一致性、缓存失效与只读容错

- `core/exp_wal_store.py` 启用 SQLite WAL 模式并在 `BEGIN IMMEDIATE` 事务内校验 `expected_version == current_version`，过期版本的发版或熔断回切会直接回滚并抛出 `StaleConfigVersionError`。熔断回切的提交与证据撤回在遇到并发版本冲突时基于最新版本重放，保证仍有实证的回切不因并发切版而失效。
- 每次发版或熔断回切均基于规范化排序 JSON 计算新 `config_hash`，由 `exp_state_registry` 广播至 `ortho_layer_matrix`、`dropout_breaker` 与 `ab_decision_ledger` 三个模块清空旧缓存，且所有缓存键显式绑定 `config_hash`。
- 若目标数据库目录或导出目录不可写（例如只读挂载或路径被普通文件阻断），存储层自动回退至 `tempfile.gettempdir()` 下的隔离目录并标记降级原因，保证服务持续可用；所有 JSON 审计文件通过临时文件 `fsync` + `os.replace` 原子写入。

## 5. 可观测性与部署方式

- CLI 提供 `demo`、`degraded`、`route`、`guardrail`、`publish`、`rollback`、`audit` 七个子命令，输出标准 JSON 载荷便于脚本验证。
- HTTP 服务基于 `http.server.ThreadingHTTPServer`，暴露健康检查、路由清单、分流、护栏评估、发版、回切与审计快照接口，容器通过 `python:3.11-slim` 零额外安装直接启动。
