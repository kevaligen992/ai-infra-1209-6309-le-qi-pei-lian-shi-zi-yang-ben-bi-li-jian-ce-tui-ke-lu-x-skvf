> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# tutor_match_ab — 乐器陪练师资推荐互斥实验分流与退课熔断服务

`tutor_match_ab` 是面向乐器在线陪练场景（钢琴、小提琴、古筝、架子鼓，覆盖 1–8 级考级进度）的师资推荐 A/B 实验分流、正交互斥槽位仲裁、样本比例失配（SRM）检验与试听退课自动熔断系统。系统完全基于 Python 3.11 标准库实现，无第三方包依赖，可直接以 CLI 或 HTTP 服务运行。

## 核心能力与模块划分

系统拆分为 7 个职责独立的业务子包与轻量存储/入口层：

| 子包 | 职责 |
|---|---|
| `lesson_req_router` | 琴童乐器、考级级别与课时段请求解析、字段校验与 SHA-256 盐值确定性哈希分桶 |
| `ortho_layer_matrix` | 正交实验层与互斥槽位冲突仲裁（显式优先级排序、规则顺序无关）与严格半开 UTC 时间窗校验 |
| `srm_guardrail_stat` | 样本比例失配（SRM）皮尔逊卡方检验、退课率/投诉率 Welford 单趟方差计算与空实验桶保护 |
| `dropout_breaker` | 试听退课率飙升与 SRM 失配自动熔断状态机、原控制组一键回切凭证与半开冷却恢复门禁 |
| `uplift_cal_eval` | 师资推荐完课率增益评估、平移 LogSumExp/Softmax 稳定计算、温度校准与分布外（OOD）拒判 |
| `exp_state_registry` | SQLite WAL `BEGIN IMMEDIATE` 乐观锁实验配置发版、熔断回切持久化与 `config_hash` 广播失效 |
| `ab_decision_ledger` | 分流裁决单、SRM 报警凭证与熔断回切审计快照哈希绑定缓存及原子 JSON 导出 |

## 目录结构

```text
.
├── configs/                 # 默认正交实验层配置与退课护栏阈值规则
├── docs/                    # 工程设计文档 (DESIGN.md) 与契约规范 (SPEC.md)
├── sample_data/             # 乐器陪练实验层、家长请求及异常退课监控样本
├── src/tutor_match_ab/      # 核心源码（core 持久层 + 7 个业务子包 + CLI + HTTP 服务）
└── tests/                   # 7 个模块独立单测与端到端集成测试
```

## 快速运行

### 1. 运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 运行 CLI 演示与异常降级场景

```bash
# 标准全流程演示（分流 -> 护栏检验 -> 增益校准 -> 发版与缓存失效 -> 审计导出）
PYTHONPATH=src python3 -m tutor_match_ab.cli demo

# 退课飙升、空实验桶、时间窗重叠与分布外请求的降级熔断演示
PYTHONPATH=src python3 -m tutor_match_ab.cli degraded
```

### 3. 启动 HTTP 服务

```bash
PYTHONPATH=src python3 -m tutor_match_ab.server --host 0.0.0.0 --port 8000
```

或使用 Docker Compose（宿主机映射 `18909:8000`）：

```bash
docker compose up --build
```

## HTTP 接口一览

- `GET /healthz`：服务健康检查与当前生效 `config_hash`、配置版本号
- `GET /routes`：列出当前暴露的 API 路由与已注册实验层摘要
- `POST /api/ab/route`：执行家长陪练师资推荐请求的正交实验分流与冲突审计
- `POST /api/ab/guardrail`：执行 SRM 卡方检验、退课方差分析、增益校准及退课熔断判定
- `POST /api/ab/publish`：基于乐观锁版本号发布新实验层配置并触发跨模块缓存失效
- `POST /api/ab/rollback`：触发或应用退课熔断控制组回切凭证并刷新全局配置哈希
- `GET /api/audit/ledger`：获取当前配置哈希绑定的分流裁决与熔断回切审计快照

## 环境变量

参见 `.env.example`，常用变量包括 `TUTOR_AB_HOST`、`TUTOR_AB_PORT`、`TUTOR_AB_DB_PATH`、`TUTOR_AB_EXPORT_DIR`、`TUTOR_AB_CONFIG_DIR`。
