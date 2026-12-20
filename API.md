# Bird Identification Service API

服务地址示例：`http://<server-ip>:8000`。所有接口返回 JSON，统一鉴权头：

```http
Authorization: Bearer <BIRD_API_KEY>
```

`/openapi.json`、`/docs`、`/redoc` 与业务接口共用同一把 key；`/health/*` 保持公开。

## 1. 健康检查

```http
GET /health/live
GET /health/ready
```

`ready` 返回 `{"status":"ready"}` 后再提交识别请求；模型加载中返回 503。

## 2. 异步提交（业务主线）

### 请求

```http
POST /v1/jobs
Content-Type: application/json
Authorization: Bearer <BIRD_API_KEY>
```

请求体（调用方 Java 契约；`deviceId`/`eventId`/`capturedAt` 类型不限，服务端只校验、不改写，完成态原样回显到顶层）：

```json
{
  "files": [
    "https://cdn.example.com/evt-0001/frame0.jpg",
    "https://cdn.example.com/evt-0001/frame1.jpg",
    "https://cdn.example.com/evt-0001/frame2.jpg"
  ],
  "deviceId": "BV4G266701000015",
  "eventId": 1013488,
  "capturedAt": 1794450432666
}
```

也兼容纯 URL 数组：`["https://cdn.example.com/evt-0001/frame0.jpg"]`。

- 1–3 个公网 `http/https` 图片 URL，第一个是主帧，其余是同一事件的连续帧。
- 单张 ≤10 MB，格式 JPEG/PNG/WebP。
- 服务端做 SSRF 防护：拒绝私网、环回、链路本地地址；下载失败体现在轮询结果的 `error` 字段。

#### 可选 location（按经纬度硬过滤候选池）

```json
{
  "files": ["https://cdn.example.com/evt-0001/frame0.jpg"],
  "capturedAt": "2026-05-01T08:00:00+08:00",
  "location": {"latitude": 22.5, "longitude": 114.0}
}
```

现场设备还可能把坐标放在下列字段（服务端都兼容）：

```json
{
  "gpsFence": "{\"latitude\":22.58303269793829,\"longitude\":113.9343140112498,\"radius\":50}",
  "attachment": "{\"moonphase\":\"FULL_MOON\",\"latitude\":\"22.5828\",\"longitude\":\"113.93482\",\"batteryPower\":71,\"timestamp\":1795491998414}"
}
```

- 服务端按 `location` > `gpsFence` > `attachment` 的顺序取第一个可解析的坐标；值支持数字、数字字符串、JSON 字符串、双重编码的 JSON 字符串，也支持放在 `deviceInfo` 对象内。
- WGS84 经纬度；`capturedAt` 建议 ISO-8601 字符串（有月份分布的资产才使用月份权重，毫秒时间戳只走全年权重；当前合并资产是全年成员）。
- 传了合法坐标且落在资产覆盖内：BioCLIP 只对地理网格内的本地鸟种计算候选，Top5 / margin / 复核短名单全部只来自本地鸟种；`meta.geographicPrior.hardFiltering=true`，`meta.geographicPrior.filter` 给出 `cellId` / `poolSpecies` / `maskedSpecies` / `allowedInRegistry` / `effectivePoolSpecies` / `reason`。
- 覆盖范围（当前配置注记）：中国 3° 网格 293 格 + 北美 3° 网格 180 格 + 美国 CONUS 1° 网格 1455 格；重叠时取最小面积网格，等面积重叠中性回退。范围外、坐标非法、资产原始池小于 `minPoolSpecies`（默认 20）或**关联到模型 registry 后的有效本地池**小于 `minPoolSpecies`/`review.maxCandidates` 时**中性回退**，行为与不传 location 完全一致，不发 422。
- 豆包复核会收到设备坐标与“候选池已按本地鸟类过滤”的说明；若图像明显不是本地鸟，豆包可以在 `outsideCandidates` 中提出池外物种，程序校验 AviList 后仍可采纳。审计字段 `review.openSetProposal.geoFilterBypassed` 与 `meta.openSetEscape.geoFilterBypassed` 仅在提案属于本地池外（vagrant）且启用了硬过滤时为 true；本地池内但不在短名单的提案不算 geo bypass。
- 每个提案必须带 `confidence`（0–1）：低于 `openSetEscape.proposalMinimumConfidence`（当前 0.45）直接拒绝（`proposal_confidence_below_threshold`）。提案还必须通过与普通候选相同的可见证据门：头可见、冲突数不超过支持数、至少 1 个物种特异支持；证据字符串必须非空且去重（`empty_or_invalid_evidence`）。
- 提案物种在本地候选池内时，还必须排在本地 BioCLIP 前 `openSetEscape.proposalMaximumBioCLIPRank`（当前 10）名，否则以 `proposal_outside_bioclip_top_rank` 拒绝；不在本地池内的外地鸟/迷鸟走 vagrant 路径，不走排名门槛，但要求至少 `openSetEscape.proposalVagrantMinEvidence`（3）条可见证据和高置信度。注意：`openSetCandidatePool` 已按硬过滤后的本地池裁剪，非本地物种不再占据池内 rank。
- 采纳后保留模型报告的 confidence（当前没有 0.5/0.4 封顶；历史封顶已移除），且 `outputFilter.exemptOpenSetEscape=true` 时不再被低置信度物种规则丢弃（person 仍先判）。
- 完成态顶层保持 14 个业务字段；同步/轮询另附可选 `中间结果`。`location` 不回显到顶层；生效摘要见 `meta.geographicPrior`（`enabled`/`applied`/`reason`/`filterMode`/`hardFiltering`/`filter` 等）。

#### 结果质量过滤（outputFilter）

服务端返回前会执行 `outputFilter`，规则见 `config/pipeline_config.json` 的 `outputFilter`。当前默认配置为 `dropPersonAlways=true`、`dropNoBirdFrames=false`、`exemptOpenSetEscape=true`、`lowConfidenceSpeciesThreshold=0.5`、`unknownConfidenceThreshold=0.4`。

**整条丢弃（同步 422 `dirty_result`；异步 `filtered` + 轮询 422，不回调、不写 `result.json`，只写 `filtered.json`）**：

| 规则 | 条件 |
|---|---|
| `person_present` | `report.person=true` 且 `dropPersonAlways=true`；在 open-set 豁免之前判断，所有结果类型都丢弃 |
| `no_bird_frames` | 仅当 `dropNoBirdFrames=true` 且 `meta.decisionSource=local_detection_gate_no_bird`；当前默认 false，因此无鸟事件保留并返回 `No Bird`/`Unknown Bird` |
| `non_bird_name` | name 命中非鸟动物词表（按英文词边界/中文子串），且能明确解析为 AviList 非鸟；registry 不可用时保持中性，不误丢 |
| `thief_without_animal_flag` | `name=thief`/`偷吃贼`，但 squirrel/raccoon/rattus/snake/opossum 全不为 true |
| `low_confidence_thief` | 带动物 flag 的非鸟结果 confidence 低于 `lowConfidenceThiefThreshold`（未配置时回退 `lowConfidenceSpeciesThreshold=0.5`） |
| `low_confidence_species` | 物种级结果 confidence < `lowConfidenceSpeciesThreshold`（0.5）；缺失/非法 confidence 按 0 处理 |

**保留事件但清空名称（不是 422，也不是丢弃）**：

- `meta.review.decision` 为 `genus`/`family`：清空 `report.name`/`report.categories` 及顶层 `commonName`/`scientificName`。
- `Unknown`/`Unknown Bird` 且 confidence < `unknownConfidenceThreshold`（0.4，含缺失/非法 confidence）：清空名称；`No Bird` 始终保留，不因低置信丢弃。

**豁免**：`meta.decisionSource=doubao_open_set_escape_review` 且 `exemptOpenSetEscape=true` 时，仅跳过 `low_confidence_species` 置信度门槛；person、非鸟名、偷吃贼等检查仍然生效。真实鸟名（如 `Squirrel Cuckoo`、`Cattle Egret`）解析到 AviList 后不会被 `non_bird_name` 误杀。

命中整条丢弃时，`detail = {"code": "dirty_result", "reasons": [{rule, name, confidence, threshold}]}`（无阈值字段的规则只带 `rule`/`name`）。

#### 帧级鸟检测预过滤（frameGate）

服务端先用 YOLOX 鸟检测器逐帧打分，只把**检测到鸟的帧**发给豆包。普通 `bird_frames` 路径最多送 **2 帧**（主帧 + 检测分最强的另一帧）；只有 `intruder_passthrough` 路径会送全部帧（最多 3 帧）：

| 情况 | 行为 |
|---|---|
| 3 帧都有鸟 | 送 2 帧（主帧 + 检测分最强的另一帧）；第 3 帧的检测分仍写入文本上下文 |
| 只有 1–2 帧有鸟 | 只传有鸟的帧，提示词按实际帧数标注 |
| 3 帧都没有鸟，且无偷吃贼提示 | 不调用豆包，返回 `No Bird` 或 `Unknown Bird`；仅当 `outputFilter.dropNoBirdFrames=true` 时才按 `no_bird_frames` 丢弃（当前默认 false，保留事件） |
| 3 帧无鸟，但场景路由提示松鼠/蛇/老鼠等偷吃贼 | 仍然传全部帧（最多 3 帧）给豆包；豆包判断是偷吃贼时 `decision=thief`、`animalType` 填类别、`name/categories=thief` |

配置：`frameGate.enabled`、`frameGate.minimumFrameScore`（默认 0.05）、`frameGate.squirrelMinimumScore`（默认 0.15）、`frameGate.squirrelMargin`（默认 0.05）、`frameGate.intruderMinimumScore`（其它偷吃贼，默认 0.21；`intruderMinimumScores` 可给 snake/opossum 单独设 0.26）、`frameGate.intruderMargin`（默认 0.08）、`frameGate.allowSquirrel`（当前同时控制所有偷吃贼透传）。阈值越低越不容易漏偷吃贼，但会多花豆包调用。

送审帧序号映射：`meta.frameGate.sentIndexes` 记录 VLM 实际看到的处理序下标；`report.bestImageIndex` 按 `sentIndexes[primaryFrameIndex-1]` 再映射回原始上传顺序，避免 gated 子集下指向未送审帧。

#### 字段说明（2026-12-20）

- `report` 恢复为 28 字段，顶层恢复为 14 字段（含 `bird`）。
- VLM schema 暴露全部 28 字段，且 28 个字段全部必填；无法判断时用 `Unknown`/`8000`/空数组，不得省略。
- 性别、年龄、羽色、健康、标签由模型按可见证据填写（可为默认值）；`rarity/rarityReason`、`flock`、`bird/animal` 等布尔由程序补全。
- `healthStatus` 枚举：8000=外观健康、8001=外观病态、8002=外观受伤、8003=外观应激；服务会把 `healthStatus` 与 `healthDescription`/`healthIssues` 做一致性校正，正常描述强制 8000。
- `animal` 表示除鸟和偷吃贼以外的其它小动物；纯鸟结果 `animal=false`。
- 同框规则：鸟与松鼠/蛇/鼠/浣熊/负鼠同框时主结果仍为鸟，但对应布尔置 true；鸟与猫/狗等其它小动物同框时 `animal=true`。
- `confidence` 定义为“结果可信度”，不是物种相似度：物种结果看定种信心；`Unknown Bird` 看“有鸟但无法鉴定”这个结论的信心；`No Bird`/`thief` 看判断本身的信心。
- 偷吃贼由 `review.decision=thief` + `review.animalType`（squirrel/snake/rat/raccoon/opossum）驱动；程序置 `name/categories=thief`、`bird=false`、`animal=false` 和对应的动物布尔。`meta.review.animalType` 回传该类别。
- name 只允许四类：候选常用名、`Unknown Bird`、`No Bird`、`thief`；其它值由程序覆盖。
- 没有具体动物布尔时 `thief_without_animal_flag` 丢弃；`confidence` <0.5 由 `low_confidence_thief` 丢弃。
- `person=true` 按 `person_present` **整条丢弃**（同步 422 / 异步 `filtered`），不会返回；`open-set` 豁免也不绕过 person。
- `No Bird` 保留，不整条丢弃；`Unknown Bird` 置信度 < 0.4 时保留事件并清空名称；属/科级结果同样保留事件并清空名称。

#### 音频识别（独立服务）

本接口只处理图片，不接受 `audioUrls`（传入会被忽略）。听音识鸟是独立服务，见第 7 节。

```bash
curl -X POST http://<server-ip>:8000/v1/jobs \
  -H "Authorization: Bearer <BIRD_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '["https://cdn.example.com/evt-0001/frame0.jpg"]'
```

### 提交响应（202）

```json
{
  "requestId": "305cf7d055524e708b0ba2cae008d4af",
  "status": "reviewing",
  "local": null,
  "resultUrl": "/v1/results/305cf7d055524e708b0ba2cae008d4af",
  "pollAfterMs": 2000
}
```

### 回调推送（可选）

提交时传 `callbackUrl`（对象体字段，或纯数组时用 `?callbackUrl=` 查询参数），任务进入终态后服务端主动 POST 最终结果，业务侧无需轮询：

```json
{
  "files": ["https://cdn.example.com/evt-0001/frame0.jpg"],
  "deviceId": "BV4G266701000015",
  "eventId": 1013488,
  "callbackUrl": "https://biz.example.com/api/bird/callback"
}
```

回调请求头：

| Header | 说明 |
|---|---|
| `X-Bird-Request-Id` | 对应 `requestId`，用于幂等去重 |
| `X-Bird-Event` | `job.done` 或 `job.error` |
| `X-Bird-Signature` | `sha256=<hex>`，对原始 body 用 `BIRD_CALLBACK_SECRET` 做 HMAC-SHA256；未配置密钥时不发送 |

- 回调完成态 body = 顶层 14 字段 + `report` + `meta`，**不含** `中间结果`（该中文审计块只在同步响应与轮询完成态追加）；轮询/同步 body 与回调 body 的差异仅为可选的 `中间结果`。失败态回调 body 为 `{"requestId": "...", "status": "error", "error": "..."}`。
- 仅接受公网 `http/https` 回调地址，私网/环回地址返回 400 `invalid_callback_url`（内网回调需服务端显式开启 `BIRD_CALLBACK_ALLOW_PRIVATE=1`）。
- 失败重试：默认最多 3 次、指数退避（5s/10s），单次超时 10s；可用 `BIRD_CALLBACK_MAX_ATTEMPTS`、`BIRD_CALLBACK_TIMEOUT_SECONDS` 调整。业务侧请按 `requestId` 做幂等。
- 回调与轮询并存，任一通道拿到结果即可。
- 回调当前是进程内 `asyncio.Task`，重启会丢失未送达回调，且 worker 丢失后被 `reap` 标为 `error` 的任务不会补发回调；只依赖回调的业务方必须保留轮询兜底。生产建议配置 `BIRD_CALLBACK_SECRET`，接收方按 `X-Bird-Request-Id` 幂等去重。

## 3. 轮询结果

```http
GET /v1/results/{requestId}
```

处理中：

```json
{"requestId": "305cf7d055524e708b0ba2cae008d4af", "status": "processing",
 "frameCount": 1, "local": {"top5": ["..."], "scene": {"route": "bird"}}, "error": null}
```

处理中轮询还会带 `headers`（已剔除鉴权类字段）、`imageUrls` 和提交时的扩展字段；`done` 轮询/回调只保留完成态契约字段，不再回显这些提交辅助信息。

完成态（`status` 为 `ok`）：

```json
{
  "requestId": "9a2186faf8c0455ebf11081729a34e8d",
  "status": "ok",
  "deviceId": "feeder-001",
  "eventId": "probe-apipost-002",
  "capturedAt": null,
  "frameCount": 1,
  "latencyMs": 32601,
  "canIdentify": true,
  "bird": true,
  "scientificName": "Acridotheres tristis",
  "commonName": "Common Myna",
  "confidence": 0.95,
  "report": {
    "qualityScore": 100,
    "canIdentify": true,
    "describe": "Medium-sized myna perched on a building ledge…",
    "categories": "Acridotheres tristis",
    "alias": "",
    "name": "Common Myna",
    "gender": "Unknown",
    "age": "Unknown",
    "plumage": "Unknown",
    "healthStatus": 8000,
    "healthIssues": [],
    "healthDescription": "No visible signs of injury, sickness, or distress.",
    "rarity": "Unknown",
    "rarityReason": "No calibrated local abundance data was supplied.",
    "colorTags": [2006, 2007, 2002, 2009],
    "patternTags": [5007, 5013],
    "shapeTags": [3004, 3022, 3028],
    "behaviorTags": [4011],
    "flock": false,
    "bird": true,
    "person": false,
    "squirrel": false,
    "raccoon": false,
    "rattus": false,
    "snake": false,
    "opossum": false,
    "animal": false,
    "birdCount": 1,
    "birdBox": [0.184933, 0.265561, 0.778336, 0.958251],
    "bestImageIndex": 0,
    "confidence": 0.95
  },
  "meta": {
    "decisionSource": "doubao_forced_review",
    "reviewMode": "on",
    "reviewTrigger": "forced",
    "latencyMs": 32601,
    "qualityScore": 100,
    "sceneRoute": "bird",
    "top5": ["Acridotheres tristis", "Acridotheres javanicus", "Acridotheres fuscus",
             "Acridotheres albocinctus", "Manorina melanocephala"],
    "review": {"decision": "candidate", "candidateRank": 5, "confidence": null},
    "traits": {"status": "applied", "count": 3, "clausesKept": 9,
               "clausesDroppedOffPool": 11, "slotsOmittedOffPool": 1},
    "knowledgeGraph": {"applied": false},
    "usage": {"input_tokens": 5079, "output_tokens": 2189, "total_tokens": 7268},
    "vlmStatus": "ok",
    "error": null
  }
}
```

字段说明：

- 顶层 `deviceId`/`eventId`/`capturedAt` 原样回显提交值，缺失时为 `null`；`frameCount` 为提交帧数。
- `scientificName` 取 `report.categories`，`commonName` 取 `report.name`，`confidence` 取 `report.confidence`。
- `report` = 28 个业务字段 + `birdCount` + `birdBox` + `bestImageIndex`，顺序即契约顺序；顺序为 `birdCount` → `birdBox` → `bestImageIndex` → `confidence`。
- `birdBox` 为主帧中主鸟检测框，归一化 `[x1, y1, x2, y2]`，相对主帧宽高（0–1）；无检测框时为空数组。
- `birdCount` 由 VLM 的 `review.birdCount` 决定：按事件去重后的鸟只数，同一只鸟多帧只算 1，不按检测框计数。
- VLM 未返回有效 `birdCount` 时为空（0），不再回退到检测框计数，避免把框数当鸟数。
- `bestImageIndex` 是原始上传顺序的 0 基下标。
- 优先采用 VLM `review.primaryFrameIndex`（1 基处理顺序）映射回原始顺序；缺失或越界时回退到本地主帧权重：`检测分 × (0.45 + 0.30×清晰度归一 + 0.25×面积归一)`，全部无检测框时取 Laplacian 方差最大帧。
- 多帧候选融合当前配置为 `score_mean`：主候选库/补充候选库的 baseline 分数按各帧相似度取均值；额外帧仍做检测并参与帧门禁。`primary_frame`/`embedding_max` 仍是代码支持的模式，但当前配置不是它们。原型图库检索使用 `fusion.image_embedding`（`score_mean` 下仍是逐维 max 的融合向量），场景路由/`viewConsistency` 使用主帧；`frameFusion` 记录 `mode`/`frames`/`embeddedFrames`。
- 单帧检出多只鸟时，本地 BioCLIP 只使用主鸟裁剪图，不再融合整图 embedding；`meta.frameGate` 之外可在本地审计里看到 `birdCount`/`multipleBirds`。
- `meta` 为复核过程信息：`decisionSource`/`reviewMode`/`reviewTrigger` 说明判定路径，`traits` 为候选性状子句统计，`geographicPrior` 为地理先验摘要（未传/非法 location 时通常为 `enabled=true` 但 `applied=false`、`reason=missing_or_invalid_wgs84_location` 的对象，不是 `null`），`usage` 为豆包 token 用量，`vlmStatus` 为 `ok`/`error`/`skipped`。
- 同步 `/v1/identify` 与轮询 `done` 响应另附顶层可选字段 `中间结果`：它是 `meta` 全量审计的中文呈现（含完整 local/doubao 中间态），不参与业务判定；回调 body 不含该字段。该块可能包含服务器本地路径与较长的审计内容，调用方不要把它当作业务契约字段。
- `meta.review` 额外回传 `animalType` 与 `openSetProposal`（提案被采纳时）；`meta.openSetEscape` 是 open-set 审计的紧凑摘要（`approved`/`reason`/`geoFilterBypassed`/`acceptedCandidate` 等）；完整记录仍在 `中间结果` 与落盘的 `result.json`。
- 失败时 `status` 为 `error`，错误信息在 `error` 字段。

## 4. 同步识别（仅调试）

```http
POST /v1/identify
```

请求体、鉴权与 `/v1/jobs` 完全相同（对象或纯数组），返回与轮询完成态相同的结构，但会占用一次请求的连接直到识别结束（全链路约 30–40s），业务侧请使用异步接口。

## 5. 错误码

| HTTP | 含义 |
|---|---|
| 400 | 数组为空或超过 3 个 URL（`expect_1_to_3_urls`）；回调地址非法或非公网（`invalid_callback_url`） |
| 401 | 缺少或错误的 Bearer key |
| 404 | `job_not_found`，requestId 不存在或已过期 |
| 422 | JSON 解析失败或不是字符串数组 |
| 429 | 当前 worker 的任务队列已满（默认 64，不含已取出正在处理的 8 个 worker），稍后重试；多 worker 时容量为每 worker 一份 |
| 503 | 服务加载中，稍后重试 |

## 6. 持久化与日志

- 任务目录：`data/jobs/YYYY/MMDD/<requestId>/`，含 `request.json`、图片与 `result.json`（或 `filtered.json`/`error.json`），保留 `BIRD_RETENTION_DAYS`（默认 30）天，每小时巡检整批清理。
- 运行日志：`logs/api.log` 按日切分，保留 30 天。
- 任务状态默认 `memory`（仅当前进程）；设置 `BIRD_STATE_BACKEND=sqlite|redis` 时只共享可序列化元数据，`prepared` 与队列仍在进程内。任务元数据默认保留 `BIRD_JOB_TTL_SECONDS=3600` 秒（过期轮询 404），磁盘结果保留 30 天；重启后未完成任务不会自动续跑，超过 `BIRD_STALE_JOB_SECONDS`（默认 900 秒）未更新会被标为 `error`（不补发回调）。

## 7. 音频识别服务（独立端口 8001）

听音识鸟与图片识别**完全分离**：两个独立进程、独立端口、独立模型加载，互不读取对方输入，也不合并结果。

```http
POST /v1/audio/identify
Content-Type: application/json
Authorization: Bearer <BIRD_API_KEY>
```

请求体（只接受音频，不接受图片）：

```json
{"audioUrls": ["https://cdn.example.com/evt-0001/audio0.wav"]}
```

- 恰好 1 条公网 `http/https` 音频 URL，≤20 MB；格式 WAV/FLAC/OGG/MP3（AAC/M4A 需先转码）。超过 `audio.maxSeconds`（60 秒）的音频会截断到前 60 秒解码/识别，**不是拒绝**；解码前先按帧数上限读取，避免压缩文件展开占用大量内存。
- BirdNET v2.4 逐 3 秒窗识别；YAMNet 先过滤人声、车流/引擎、风声/雨声、宠物叫声，再叠加谱特征门控。BirdNET v2.4 的 6K 标签同时包含非鸟类别（Dog/Engine/Fireworks 等），服务默认按 AviList taxonomy 过滤（`audio.requireTaxonomyMatch=true`），只返回可映射的鸟种；关闭该开关时保留原始候选并标记 `taxonomyMatched=false`。
- 同步返回，不进入图片任务队列：

```json
{
  "requestId": "b3f1c0d2e4a6490c8f7d6e5a4b3c2d1e",
  "status": "ok",
  "top5": [
    {"scientificName": "Pica pica", "commonName": "Eurasian Magpie",
     "confidence": 0.9527, "taxonomyMatched": true, "windows": [[0.0, 3.0]]}
  ],
  "acceptedWindows": 4,
  "totalWindows": 20,
  "acceptedRatio": 0.2,
  "noiseSummary": {},
  "noiseDominant": null,
  "model": "BirdNET_GLOBAL_6K_V2.4_Model_FP16",
  "latencyMs": 1432
}
```

- `status` 取值：`ok`（有鸟声候选）、`noise_only`（只有人声/车流/风/宠物等噪音）、`no_bird_signal`（无有效鸟声）。
- `noiseDominant` 为占主导的噪音类别：`human`/`pet`/`vehicle`/`wind_water`/`media_tools`。
- 健康检查：`GET /health/live`、`/health/ready`、`/health/state`。
- 错误码：`400 invalid_audio_url` / `audio_download_failed` / `invalid_audio`（魔数通过但解码失败）/ `expect_1_audio_url`，`401 unauthorized`，`503 service_loading`。
- 结果落盘：`data/audio/YYYY/MMDD/<requestId>/{request.json,audio0.*,result.json}`，按 `BIRD_RETENTION_DAYS` 清理。

```bash
curl -X POST http://<server-ip>:8001/v1/audio/identify \
  -H "Authorization: Bearer <BIRD_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"audioUrls": ["https://cdn.example.com/evt-0001/audio0.wav"]}'
```
