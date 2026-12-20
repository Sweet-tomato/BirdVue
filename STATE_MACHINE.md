# 识别流水线状态机说明

本服务是**确定性状态机（固定 DAG）**，不是 ReAct／Agent：没有模型自主规划、没有多轮工具循环。`BIRD_REVIEW_ENABLED=1` 时每个事件严格只调用一次豆包（open-set 当前为单链路注入，不做第二次复核）。所谓“记忆”只是单个任务内的 state 对象与落盘文件，跨任务不参与推理。

## 1. 状态流转

```mermaid
stateDiagram-v2
    [*] --> ACCEPTED: POST /v1/jobs（鉴权/ready/队列未满）
    ACCEPTED --> DOWNLOADING: worker 取任务
    DOWNLOADING --> SELECTING: 1–3 帧落盘成功
    SELECTING --> LOCAL_ANALYSIS: 选出最佳帧并确定送审帧序
    LOCAL_ANALYSIS --> LOCAL_ONLY: BIRD_REVIEW_ENABLED=0（仅本地输出）
    LOCAL_ANALYSIS --> REVIEWING: BIRD_REVIEW_ENABLED=1（API 强制复核）
    REVIEWING --> POST_GUARD: 豆包返回
    POST_GUARD --> COMPLETED: 输出过滤通过
    POST_GUARD --> FILTERED: outputFilter 命中脏结果
    LOCAL_ONLY --> COMPLETED
    DOWNLOADING --> FAILED
    LOCAL_ANALYSIS --> FAILED: 本地模型异常
    REVIEWING --> COMPLETED: 豆包异常降级为 uncertain 报告
    COMPLETED --> [*]
    FILTERED --> [*]
    FAILED --> [*]
```

对外可见 status：受理返回 `reviewing`，worker 执行中为 `processing`；终态为 `done`（轮询响应体 `status=ok`）、`error` 或 `filtered`。`filtered` 轮询返回 HTTP 422 `dirty_result`，不发送回调。任务元数据默认保留 `BIRD_JOB_TTL_SECONDS=3600` 秒；过期后轮询 404，磁盘文件仍按 `BIRD_RETENTION_DAYS`（默认 30 天）保留。

## 2. 状态明细

| 状态 | 关键动作 | 驻留数据（本任务记忆） | 失败/回退 |
|---|---|---|---|
| ACCEPTED | 校验鉴权、`/health/ready`、队列容量；落盘 `request.json`，入队 | `requestId`、URL 列表、`submit`（含 `deviceId`/`eventId`/`capturedAt`/`location`）、headers | 401/503/429 |
| DOWNLOADING | 逐帧下载：SSRF 校验并固定公网 IP、≤10MB、JPEG/PNG/WebP 探测、总下载时限 | `paths` | 下载失败 → FAILED |
| SELECTING | 逐帧 YOLOX 检测；检出帧优先，按检测分×清晰度×面积选主帧，其余帧按权重排序 | `bestImageIndex`、帧序、`frameDetections` 缓存 | — |
| LOCAL_ANALYSIS | YOLO 聚焦 → BioCLIP 全词表打分 → 多帧 `score_mean`（当前配置）→ 地理硬过滤 → 细粒度细节视图（当前配置未启用）→ 原型图库 → 候选合并 → open-set 池 → 复核短名单 → 场景路由 → 风险判定 | `local_result`：`globalBioCLIP`/`risk`/`geographicPrior`/`frameFusion`/`frameGate` | 模型异常 → FAILED |
| LOCAL_ONLY | `BIRD_REVIEW_ENABLED=0` 的异步路径：只产出本地 Top5 与性状，`decisionSource=local_only` | — | — |
| REVIEWING | `review_prepared`：open-set 单链路注入 1 个短名单外候选后，**一次性**调用豆包裁决；普通鸟帧最多送 2 帧，intruder passthrough 最多送 3 帧 | `prepared`（三帧检测元数据、送审图像/特写、候选、性状） | 异常 → `vlmStatus=error` 的 uncertain 报告（不是 FAILED） |
| POST_GUARD | 视觉共识守卫（`visualConsensusGuard.enabled=false` 默认关闭）；open-set 采纳/拒绝；`outputFilter` 判断；清空属/科级或低置信 Unknown 的名称 | `doubao.review`、`doubao.openSetEscape`、`frameGate` | 守卫不通过按原决策降级；脏结果 → FILTERED |
| COMPLETED | 组装顶层 14 字段 + `report` 28 字段 + 3 个附加字段 + `meta`；落盘 `result.json`；可选回调 | 最终结果 + 中文 `中间结果` | 回调失败重试（默认 3 次） |
| FILTERED | `outputFilter` 命中；只写 `filtered.json`，不写 `result.json`，不回调；轮询 422 | `dirtyReasons` | — |
| FAILED | 写 `error` 字段，保留 `local` 中间态 | — | — |

> 同步 `/v1/identify` 不经过任务队列：`BIRD_REVIEW_ENABLED=1` 时同样强制复核；`BIRD_REVIEW_ENABLED=0` 时走 `classify(review_mode="off")`，可得到 `local_direct` 或 `local_risk_refusal`，与异步的 `local_only` 不完全相同（见审查报告，待统一）。

## 3. 分支守卫（guards）

**是否复核**（`assess_risk`）——任一阻塞项成立即 `needsReview=true`：

- `scene_*`（场景路由非鸟）、`target_not_detected`、`detection_unreliable`（检测分 < 0.1）
- `bird_incomplete_or_clipped`（裁切边 > 1）
- `original_focus_conflict`（原图/裁剪视图 Top1 不一致）
- `taxonomy_coverage_cross_family_conflict`（当前配置 `blockOnCrossFamilyConflict=false`，关闭）
- `margin_threshold_not_calibrated`、`candidate_margin_below_calibrated_threshold`

> 当前 `localDecision.marginThreshold=0.05`（20261121 批次实测标定：对例 margin p50=0.093，错例 p50=0.048）。质量分门禁已废弃，`qualityScore` 仅作观测。**注意：HTTP API 在 `BIRD_REVIEW_ENABLED=1` 时直接传 `review_mode="on"`，因此每个事件都会强制复核；`local_direct` 与 `review.defaultMode=auto` 目前只被 CLI/`classify` 使用，生产 API 不走本地直通。**

**复核路径内的分支**：

- 当前配置 `forceCandidate=true`、`forceAllowsUnknown=true`：schema 决策为 `candidate` / `reject_all` / `no_bird` / `thief`；`genus`/`family` 仍由程序兼容处理，但正常不会由 schema 产出。
- 候选排名越界/缺少 `candidateRank` 会降级为 `reject_all`；`candidateRank` 非空但类型非法会报错。
- open-set：`confirmationMode=single_pass_shortlist`，从 BioCLIP 候选池注入最多 1 个短名单外候选；`allowConfidentProposal=true` 时 VLM 可在 `outsideCandidates` 提案，程序用 AviList 校验；提案还必须通过头可见、冲突≤支持、至少 1 个物种特异支持、证据非空去重等可见证据门；`proposalMinimumConfidence=0.45`、`proposalMaximumBioCLIPRank=10`、vagrant/geo bypass 证据门槛默认 3。采纳后保留模型报告的 confidence，**当前没有 0.5/0.4 封顶**；`decisionSource=doubao_open_set_escape_review` 时 `outputFilter.exemptOpenSetEscape` 仅豁免 `low_confidence_species`（person、非鸟名等仍检查）。
- 地理先验：当前 `filterMode=hard`、`maxBonus=0.0`。设备传合法 WGS84 且命中覆盖范围、**关联模型 registry 后的有效本地池** ≥`minPoolSpecies`（20）且 ≥`review.maxCandidates`（5）时，候选检索**硬过滤**为本地池，open-set pool 也只保留本地物种；否则中性回退为全量候选。旧 `region` 软加分默认 OFF，与地理硬过滤是两套机制。VLM 看到坐标与过滤说明，可走 `outsideCandidates` 绕过；只有本地池外 vagrant 提案审计 `geoFilterBypassed=true`。
- 帧门禁：`minimumFrameScore=0.05`；有鸟帧才送 VLM。普通 `bird_frames` 最多送 2 帧（主帧 + 检测分最强的另一帧）；`intruder_passthrough`（松鼠/蛇/鼠等提示）送全部帧（最多 3 帧）。所有帧都低于阈值且无偷吃贼提示时跳过 VLM，返回 `No Bird` 或 `Unknown Bird`；`outputFilter.dropNoBirdFrames=false` 时保留事件，不整条丢弃。

## 4. 输出过滤（`outputFilter`）

- `person=true` 且 `dropPersonAlways=true`：整条丢弃（同步 422；异步 `filtered`，不回调）。
- 物种级结果 `confidence < 0.5`：整条丢弃（`low_confidence_species`）。
- `thief` 必须带具体动物布尔且 `confidence ≥ 0.5`，否则 `thief_without_animal_flag` / `low_confidence_thief` 丢弃。
- 非鸟动物名（squirrel/snake/rat/...）解析不到 AviList：`non_bird_name` 丢弃；真实鸟名（如 `Squirrel Cuckoo`）保留。
- 属/科级结果：保留事件，清空 `report.name`/`report.categories` 和顶层 `commonName`/`scientificName`（不是丢弃）。
- 低置信 `Unknown`/`Unknown Bird`：保留事件并清空名称；`No Bird` 保留，不因低置信丢弃。
- `No Bird` 不整条丢弃；只有 `dropNoBirdFrames=true` 且 `decisionSource=local_detection_gate_no_bird` 时返回 `no_bird_frames`。
- `openSetEscape` 豁免：`decisionSource=doubao_open_set_escape_review` 时仅跳过 `low_confidence_species`；person、非鸟名、偷吃贼检查仍生效。

## 5. 可观测性

- 日志：`request_received`、`best_frame`、`local_ready`、`result_ready`、`result_fetch`、`dirty_result_filtered`、`job_failed`、`callback_attempt_failed`。
- 落盘：`data/jobs/YYYY/MMDD/<requestId>/{request.json,frame*.jpg,result.json|filtered.json|error.json}`；保留 `BIRD_RETENTION_DAYS`（默认 30 天）。
- 响应：顶层 14 字段 + `report`（28 业务字段 + `birdCount`/`birdBox`/`bestImageIndex`）+ `meta`；同步/异步轮询完成态另附可选 `中间结果`（中文审计，含完整 local/doubao），回调只发英文最终结果、不含 `中间结果`。
- 任务状态：默认 `memory`（单 worker）；`sqlite`/`redis` 只共享可序列化元数据，`prepared` 与队列仍在进程内。状态 TTL 默认 1 小时，与磁盘保留 30 天不同。
- 崩溃回收：独立的 `_reap_loop` 默认每 60 秒把超过 `BIRD_STALE_JOB_SECONDS`（默认 900 秒）未更新的非终态任务标为 `error`；`_cleanup_jobs` 只清理终态任务。

## 6. 边界与取舍

- 不引入 LangGraph／ReAct：任务有界，动态规划无收益；单事件一次 VLM 是时延与契约的前提。
- 不引入 LangSmith/Langfuse：本服务只有一次外部模型调用且已有请求级日志与落盘审计；接入还需把图片与文本外发到第三方，隐私与合规成本大于收益。若后续真要评测，优先在本地用 `data/jobs` 回放 + 离线脚本跑混淆矩阵/选择性精确率。
- 多 worker 扩容前需补共享队列/原子 claim/租约/outbox；当前只共享状态元数据，崩溃任务只标 error 不重跑。详见 `audit/2026-12-19-code-architecture-review.md`。
