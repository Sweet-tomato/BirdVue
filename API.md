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
- WGS84 经纬度；`capturedAt` 建议 ISO-8601 字符串（月份权重按事件时间计算，毫秒时间戳只走全年权重）。
- 传了合法坐标且落在资产覆盖内：BioCLIP 只对 3° 网格内的本地鸟种计算候选，Top5 / margin / 复核短名单全部只来自本地鸟种；`meta.geographicPrior.hardFiltering=true`，`meta.geographicPrior.filter` 给出 `cellId` / `poolSpecies` / `maskedSpecies` / `reason`。
- 覆盖范围：中国 + 北美，473 格（东经 70–140 北纬 15–55，以及北美）。范围外、坐标非法、本地池小于 `minPoolSpecies`（默认 20）时**中性回退**，行为与不传 location 完全一致，不发 422。
- 豆包复核会收到设备坐标与“候选池已按本地鸟类过滤”的说明；若图像明显不是本地鸟，豆包可以在 `outsideCandidates` 中提出池外物种，程序校验 AviList 后仍可采纳，审计字段 `review.openSetProposal.geoFilterBypassed=true`、`meta.openSetEscape.geoFilterBypassed=true`。
- 每个提案必须带 `confidence`（0–1）：低于 `openSetEscape.proposalMinimumConfidence`（当前 0.6）直接拒绝（`proposal_confidence_below_threshold`）。
- 提案物种在本地候选池内时，还必须排在本地 BioCLIP 前 `openSetEscape.proposalMaximumBioCLIPRank`（当前 10）名，否则以 `proposal_outside_bioclip_top_rank` 拒绝；不在本地池内的外地鸟/迷鸟走 vagrant 路径，不走排名门槛，但要求至少 `openSetEscape.proposalVagrantMinEvidence`（3）条可见证据和高置信度。
- 采纳后的结果即使置信度被封顶到 0.5（推翻候选 0.4），也不会再被低置信度脏数据规则丢弃（`outputFilter.exemptOpenSetEscape=true`）。
- 完成态顶层保持 14 字段业务契约，`location` 不回显到顶层；生效摘要见 `meta.geographicPrior`（`enabled`/`applied`/`reason`/`filterMode`/`hardFiltering`/`filter` 等）。

#### 结果质量过滤（outputFilter）

服务端返回前会丢弃下列“脏结果”，规则见 `config/pipeline_config.json` 的 `outputFilter`：

| 规则 | 条件 | 默认阈值 |
|---|---|---|
| `non_bird_name` | 返回的 name 是非鸟动物英文名（snake/rat/thief 等），且解析不到 AviList 鸟类；偷吃贼结果例外保留（`name=thief`） | 词表 `nonBirdNameTerms` / `allowedAnimalNames` |
| `low_confidence_thief` | `name=thief` 且 confidence < `thiefMinimumConfidence`（默认 0.5） | 阈值 `thiefMinimumConfidence` |
| `thief_without_animal_flag` | `name=thief` 但 squirrel/raccoon/rattus/snake/opossum 全不为 true | 无 |
| `low_confidence_species` | 物种级结果 confidence 低于阈值 | `< 0.5` |
| `low_confidence_unknown` | `Unknown` / `Unknown Bird` 结果 confidence 低于阈值 | `< 0.4` |
| `no_bird_result` | 结果为 `No Bird`，整条丢弃（`dropNoBirdResults`） | — |
| `high_confidence_genus` | `Uncertain <属> species` 属级结果 confidence 达到阈值 | `>= 0.5` |

`Unknown Bird` 置信度 < 0.4 会丢弃；`No Bird` 由 `no_bird_result` 整条丢弃；偷吃贼结果（`name=thief`）必须至少一个动物布尔为 true 且 confidence ≥0.5；真实鸟名（如 `Squirrel Cuckoo`）能解析到 AviList，不会被 `non_bird_name` 误杀。

命中时：

- 同步 `POST /v1/identify`：返回 **422**，`detail = {"code": "dirty_result", "reasons": [{rule, name, confidence, threshold}]}`。
- 异步 `POST /v1/jobs`：任务状态记为 `filtered`，**不发送 callbackUrl 回调**；`GET /v1/results/{id}` 返回 422 + 同样的 `dirty_result` 原因。
- 命中结果不会写 `result.json`，只写 `filtered.json` 供排查。

#### 帧级鸟检测预过滤（frameGate）

服务端先用 YOLOX 鸟检测器逐帧打分，只把**检测到鸟的帧**发给豆包（1–3 帧）：

| 情况 | 行为 |
|---|---|
| 3 帧都有鸟 | 传 3 帧 |
| 只有 1–2 帧有鸟 | 只传有鸟的帧，提示词按实际帧数标注 |
| 3 帧都没有鸟 | 不调用豆包，事件按 `outputFilter.dropNoBirdFrames` 丢弃（同步 422 `no_bird_frames`，异步 `filtered` 不回调） |
| 3 帧无鸟，但场景路由提示松鼠/蛇/老鼠等偷吃贼 | 仍然传帧给豆包；豆包判断是偷吃贼时 `decision=thief`、`animalType` 填类别、`name/categories=thief`（松鼠阈值 `0.15/0.05`，其它类别 `0.21/0.08`） |

配置：`frameGate.enabled`、`frameGate.minimumFrameScore`（默认 0.05）、`frameGate.squirrelMinimumScore`（默认 0.15）、`frameGate.squirrelMargin`（默认 0.05）、`frameGate.intruderMinimumScore`（其它偷吃贼，默认 0.21）、`frameGate.intruderMargin`（默认 0.08）。阈值越低越不容易漏偷吃贼，但会多花豆包调用。

#### 字段说明（2026-12-11）

- `report` 恢复为 28 字段，顶层恢复为 14 字段（含 `bird`）。
- VLM schema 暴露全部 28 字段，且 28 个字段全部必填；无法判断时用 `Unknown`/`8000`/空数组，不得省略。
- 性别、年龄、羽色、健康、标签由模型按可见证据填写（可为默认值）；`rarity/rarityReason`、`flock`、`bird/animal` 等布尔由程序补全。
- `healthStatus` 枚举：8000=外观健康、8001=外观病态、8002=外观受伤、8003=外观应激；服务会把 `healthStatus` 与 `healthDescription`/`healthIssues` 做一致性校正，正常描述强制 8000。
- `animal` 表示除鸟和偷吃贼以外的其它小动物；纯鸟结果 `animal=false`。
- 同框规则：鸟与松鼠/蛇/鼠/浣熊/负鼠同框时主结果仍为鸟，但对应布尔置 true；鸟与猫/狗等其它小动物同框时 `animal=true`。
- `confidence` 定义为“结果可信度”，不是物种相似度：物种结果看定种信心；`Unknown Bird` 看“有鸟但无法鉴定”这个结论的信心；`No Bird`/`thief` 看判断本身的信心。
- 偷吃贼由 `review.decision=thief` + `review.animalType`（squirrel/snake/rat/raccoon/opossum）驱动；程序置 `name/categories=thief`、`bird=false`、`animal=false` 和对应的动物布尔。
- name 只允许四类：候选常用名、`Unknown Bird`、`No Bird`、`thief`；其它值由程序覆盖。
- 没有具体动物布尔时 `thief_without_animal_flag` 丢弃；`confidence` <0.5 由 `low_confidence_thief` 丢弃。
- `person` 只返回不丢弃。
- `No Bird` 仍然整条丢弃；`Unknown Bird` 置信度 < 0.4 丢弃；`person` 只返回不丢弃。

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

- 完成态 body 与轮询完成态完全一致（顶层关联字段 + `report` 28 字段 + `meta`）；失败态 body 为 `{"requestId": "...", "status": "error", "error": "..."}`。
- 仅接受公网 `http/https` 回调地址，私网/环回地址返回 400 `invalid_callback_url`（内网回调需服务端显式开启 `BIRD_CALLBACK_ALLOW_PRIVATE=1`）。
- 失败重试：默认最多 3 次、指数退避（5s/10s），单次超时 10s；可用 `BIRD_CALLBACK_MAX_ATTEMPTS`、`BIRD_CALLBACK_TIMEOUT_SECONDS` 调整。业务侧请按 `requestId` 做幂等。
- 回调与轮询并存，任一通道拿到结果即可。

## 3. 轮询结果

```http
GET /v1/results/{requestId}
```

处理中：

```json
{"requestId": "305cf7d055524e708b0ba2cae008d4af", "status": "processing",
 "frameCount": 1, "local": {"top5": ["..."], "scene": {"route": "bird"}}, "error": null}
```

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
- 多帧候选融合为 `primary_frame`：本地 BioCLIP 只用主帧，额外帧仍做检测并参与帧门禁，但不参与本地 embedding；避免不同帧的多只鸟混合特征，同时不丢帧。
- 单帧检出多只鸟时，本地 BioCLIP 只使用主鸟裁剪图，不再融合整图 embedding；`meta.frameGate` 之外可在本地审计里看到 `birdCount`/`multipleBirds`。
- `meta` 为复核过程信息：`decisionSource`/`reviewMode`/`reviewTrigger` 说明判定路径，`traits` 为候选性状子句统计，`geographicPrior` 为地理先验摘要（未传 location 时为 `null`），`usage` 为豆包 token 用量，`vlmStatus` 为 `ok`/`error`/`skipped`。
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
| 429 | 任务队列已满（64），稍后重试 |
| 503 | 服务加载中，稍后重试 |

## 6. 持久化与日志

- 任务目录：`data/jobs/YYYY/MMDD/<requestId>/`，含 `request.json`、图片与 `result.json`，保留 `BIRD_RETENTION_DAYS`（默认 30）天，每小时巡检整批清理。
- 运行日志：`logs/api.log` 按日切分，保留 30 天。
- 任务状态在内存中，进程重启会丢失未完成任务；识别结果请业务侧按 requestId 自行落库。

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

- 恰好 1 条公网 `http/https` 音频 URL，≤20 MB、≤60 秒，格式 WAV/FLAC/OGG/MP3（AAC/M4A 需先转码）。
- BirdNET v2.4 逐 3 秒窗识别；YAMNet 先过滤人声、车流/引擎、风声/雨声、宠物叫声，再叠加谱特征门控。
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
- 错误码：`400 invalid_audio_url` / `audio_download_failed` / `expect_1_audio_url`，`401 unauthorized`，`503 service_loading`。
- 结果落盘：`data/audio/YYYY/MMDD/<requestId>/{request.json,audio0.*,result.json}`，按 `BIRD_RETENTION_DAYS` 清理。

```bash
curl -X POST http://<server-ip>:8001/v1/audio/identify \
  -H "Authorization: Bearer <BIRD_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"audioUrls": ["https://cdn.example.com/evt-0001/audio0.wav"]}'
```

