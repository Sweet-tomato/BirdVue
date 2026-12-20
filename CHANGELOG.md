# bird_service 变更记录

> 历史迭代版本不再保留本地副本，完整代码与演进过程以本仓库 git 提交历史为准。
> 追溯方式：`git log --oneline`、`git show <commit>`、`git log -p -- <path>`。

## 2026-12-20 逻辑/架构审计修复（文档对齐 + 关键边界）

背景：对识别主链路、异步任务、回调、音频服务与文档做一次只读审计，并用不依赖模型权重的最小用例复现问题。完整审查与 case 矩阵见 `audit/2026-12-19-code-architecture-review.md`、`audit/2026-12-19-edge-cases.md`。

- 任务生命周期：`filtered` 纳入终态；新增独立 `_reap_loop`（默认 60 秒）与 `BIRD_STALE_JOB_SECONDS`（默认 900），与 `BIRD_JOB_TTL_SECONDS` 分离；`_cleanup_jobs` 只删除终态任务；启动 reap 不再等满 1 小时；`_worker` 的 store 读取移入 try/finally，读失败不再杀死 worker。
- 音频服务：`BIRD_PERSIST_ENABLED=0` 时下载前建目录；补鉴权中间件（401 优先于 body 422，`/docs`/`/openapi.json` 同图片服务）；解码失败返回 400 `invalid_audio`；`BIRD_RETENTION_DAYS<=0` 与图片一致表示禁用清理；`start_audio.sh` 不再硬编码 `/root/venv/bin/uvicorn`。
- BirdNET 适配：按官方 v2.4 `ScientificName_CommonName` 解析标签；默认 `requireTaxonomyMatch=true` 过滤 Dog/Engine 等非鸟类别；解码前按 `maxSeconds` 限帧，避免压缩音频展开占满内存。
- 安全：非 ASCII `Authorization` 返回 401 而非 500；请求头脱敏覆盖 `X-ApiKey`/`X-AccessToken`/`X-Forwarded-Authorization` 等连写/转发形式；SSRF 显式拒绝 NAT64/6to4/Teredo 前缀；`start_service.sh` 阻止 `BIRD_WORKERS>1` + `memory` 后端启动。
- 识别逻辑：地理硬过滤改用有效 registry 池校验，`effectivePoolSpecies` 不足时中性回退；open-set pool 只保留本地物种并重排 rank；`meta.geographicPrior` 合并为一致的 hard 状态并暴露 `filter`/`filterMode`；修复 `primaryFrameIndex` 在 gated 子集下映射到未送审帧的问题；`_cached_focus` 缺 `focusMeta` 时回退重新检测；`frameFusion` 在 `primary_frame` 也输出。
- VLM/输出过滤：健康描述改为否定感知 + 词边界，`No visible signs of injury...` 不再被判 8002；confident proposal 复用头可见/冲突/诊断支持门，证据去重非空，`geoFilterBypassed` 仅对 vagrant 提案为 true，override 后清空 `review.candidateRank`；非候选带 rank、越界 rank 改为降级/忽略而非整条 uncertain；`forceAllowsUnknown=false` 不再删除冲突门；非鸟词按词边界匹配，registry 不可用时保持中性；open-set 豁免收窄到置信度；Unknown 缺 confidence 清名；`visualConsensusGuard` 兼容 `acceptedCandidate`。
- 契约与文档：`_final_result` 增加 `meta.openSetEscape`、`meta.review.animalType/openSetProposal`；同步/轮询 `中间结果` 与回调差异写入 API.md；重写 API.md 的 outputFilter/frameGate/地理覆盖/提案阈值/多帧/持久化/音频章节；STATE_MACHINE/README/PRODUCTION/config note/service.env.example 与当前配置对齐；CHANGELOG 补记 12-17/12-18 的演进。
- 新增测试：`test_audio_contract.py`、`test_api_hardening.py`、`test_geographic_hard_filter.py`、`test_vlm_contract_hardening.py`，并扩展 `test_state_store.py`、`test_api_contract.py`、`test_report_completion.py`、`test_output_filter.py`、`test_confident_proposal.py`。完整命令与结果见审计报告；模型资产仍缺失，相关 13 项提案测试保持 skip。

## 2026-12-18 拆分 analyze_local 并为中间结果增加中文说明

- 将 `analyze_local` 拆成按阶段函数，保持判定逻辑与最终报告不变。
- 落盘和同步/轮询响应新增顶层 `中间结果`（固定中文对照），回调仍发英文最终结果；补充事件帧组装回归测试。

## 2026-12-17 识别流水线升级（原型图库、三帧融合与报告重构）

- 启用图像原型图库候选注入并与地理过滤配合；多帧候选改为 `score_mean`，调整帧门禁与 No Bird 返回。
- 重构报告生成与输出过滤，新增家养白化变异例外、同属参考对比校验模块；新增/调整测试。

## 2026-12-11 健康状态码与描述一致性

- 明确 `healthStatus` 映射：8000 健康、8001 病态、8002 受伤、8003 应激。
- 新增 `normalize_health_status`：异常状态但描述正常且无 issue 时改回 8000；正常状态但描述含受伤/病态/应激词时改对应状态码；8000 时清空 `healthIssues`。
- 提示词补充数字映射和一致性要求。
- 实测事件 `05d8f0…` 的 `healthStatus=8001` + 正常描述，归一化为 8000。
- 新增 3 个单测；全套 161 个测试通过。

## 2026-12-11 修复额外帧未参与检测/门禁

- `primary_frame` 融合模式此前直接跳过额外帧，导致 frame1/2 没有检测分数，帧门禁只放行主帧，VLM 也收不到它们。
- 新增 `detect_frame_focus`：额外帧仍做检测并生成 `frameFocus`，只是不编码 embedding、不参与候选融合。
- 实测事件 `05d8f0…`：门禁从 `indexes=[0]` 变为 `[0,1,2]`，scores `[0.198,0.4622,0.1318]`，VLM 收到 3 张原图后输出 `Palm Warbler` 0.8，不再选 Striped Pipit。
- 全套 158 个测试通过。

## 2026-12-11 提示词优先输出鸟名 + 单事件帧隔离

- 调整提示词：部分特征不可观察不再等于否定所有候选；只有可见特征主动否定所有候选时才 `reject_all`。
- 强制复核模式删除“优先拒选”倾向；Unknown Bird 不再给高置信度奖励，避免成为默认兜底。
- 提示词不再枚举原图/特写张数，只声明所有图片来自同一事件。
- 新增 `assert_same_event_frames`：不同事件目录的帧直接报 `cross_event_frames`，保证一个事件只传自己的图。
- 实测事件 `05d8f0…`：之前输出 Unknown Bird，现在输出候选 `Striped Pipit`，confidence 0.6。
- 新增事件隔离测试；全套 158 个测试通过。

## 2026-12-11 birdCount 缺失时为空

- 删除 birdCount 回退到本地检测框计数的逻辑；VLM 未返回有效值时输出 0。
- 遵循“字段不降级、为空就好”：不把检测框数量伪装成鸟只数。
- 全套 156 个测试通过。

## 2026-12-11 返回 birdBox 坐标

- `create_focus_view` 记录主检测框归一化坐标 `boxNorm` 和原始宽高。
- `report` 新增 `birdBox`，位于 `birdCount` 与 `bestImageIndex` 之间；格式 `[x1,y1,x2,y2]`，相对主帧宽高（0–1），无框时 `[]`。
- 实测事件 `680c…`：像素框 `[89,170,374,613]`，输出 `birdBox=[0.184933,0.265561,0.778336,0.958251]`。
- 更新契约顺序测试；全套 156 个测试通过。

## 2026-12-11 confidence 定义改为“结果可信度”

- 提示词从“物种鉴定置信度”改为“本次结果可信度”：物种结果看定种信心；`Unknown Bird` 看“有鸟但无法鉴定”这个结论的信心；`No Bird`/`thief` 看判断本身的信心。
- 明确 Unknown Bird 不因物种相似度低被压分；鸟清晰但关键特征遮挡可给 0.7–0.95。
- 实测事件 `680c…`：`reject_all` + `name=Unknown Bird`，confidence 从 0.3 提升到 0.85，不再被 `low_confidence_unknown` 丢弃。
- 过滤阈值不变（物种 <0.5、Unknown <0.4），但含义按结果可信度解释。

## 2026-12-11 birdCount 改为豆包按事件计数

- `review` 新增必填 `birdCount`（0–50），提示词要求按事件去重：同一只鸟多帧只算 1，不按检测框计数。
- API `report.birdCount` 优先取 `review.birdCount`；缺失或非法时回退主帧检测框计数。
- 实测事件 `680c…`：`review.birdCount=1`，`report.birdCount=1`。
- 契约测试增加 VLM birdCount 用例；全套 155 个测试通过。

## 2026-12-11 返回 JSON 增加 birdCount

- `RESULT_FIELD_ORDER` 在 `bestImageIndex` 前插入 `birdCount`，`_order_result` 始终输出（默认 0）。
- `_final_result` 从 `meta.local.birdFocus.birdCount` 取值写入 report；主帧不同检测框数量。
- 实测响应 `birdCount=1`，report 末尾顺序为 `birdCount, bestImageIndex, confidence`。
- 更新契约测试字段顺序；全套 154 个测试通过。

## 2026-12-11 多鸟场景：主帧单框融合，避免 embedding 混合

- 检测新增 `count_distinct_detections`，`create_focus_view` 输出 `birdCount`/`multipleBirds`。
- 单帧多鸟：BioCLIP 只使用主鸟裁剪图 embedding（`focus_weight=1.0`），不再融合含两只鸟的整图。
- 多帧多鸟：`multiFrame.candidateFusion` 改为 `primary_frame`，额外帧只送 VLM，不参与本地候选 embedding。
- 实测：普通鸟事件 `birdCount=1`；松鼠事件检出 2 个框 → `multipleBirds=true`，走主裁剪图。
- 新增检测单测适配；全套 154 个测试通过。

## 2026-12-11 同框动物布尔

- 鸟与松鼠/蛇/鼠/浣熊/负鼠同框：主结果仍是鸟，但对应具体布尔置 true；程序也从 `review.animalType` 兜底置位。
- 鸟与猫/狗等其它小动物同框：保留模型设置的 `animal=true`，不再被 `complete_report` 强制改 false。
- 纯鸟结果仍 `animal=false`；`thief` 结果仍 `animal=false`。
- 删除 `reject_all + animalType` 自动改判 thief 的兜底，避免鸟为主结果时被误改成 thief。
- 新增单测；全套 154 个测试通过。历史数据里没有找到鸟+松鼠同框样本，未做实拍验证。

## 2026-12-11 animal 语义收敛为“其它小动物”

- `animal` 只表示除鸟和偷吃贼以外的其它小动物；鸟、`Unknown Bird`、`thief` 结果一律 `animal=false`。
- `complete_report`、`enforce_candidate_decision`、本地 `uncertain_report` 三处同步改为 false。
- 提示词增加 animal 语义说明；偷吃贼仍由 squirrel/raccoon/rattus/snake/opossum 具体布尔表示。
- 实测：myna 事件 `bird=true, animal=false`；松鼠事件 `bird=false, animal=false, squirrel=true`。
- 全套 153 个测试通过。

## 2026-12-11 VLM 主帧与 bestImageIndex 同步

- `review` 新增必填 `primaryFrameIndex`（1–3，1 基处理顺序），提示词要求模型填主要依据的事件帧。
- API 新增 `frameOrder` 映射：VLM 选帧映射回原始上传顺序，覆盖 `report.bestImageIndex`；缺失或越界回退本地加权主帧。
- 多鸟不同个体时，返回的 `bestImageIndex` 与 VLM 实际依据的帧一致。
- 实测：事件 `680c…` frame_order `[2,0,1]`、VLM primary=1 → bestImageIndex=2；松鼠事件 primary=1 → bestImageIndex=0。
- 新增 `tests/test_primary_frame.py` 3 个用例；全套 153 个测试通过。

## 2026-12-11 decision 增加 thief/animalType，name 收敛为四类

- `review.decision` 新增 `thief`，`review.animalType` 新增 squirrel/snake/rat/raccoon/opossum/unknown，且为必填。
- 程序按 decision 统一生成 name：candidate/genus/family 用候选名；reject_all → Unknown Bird；no_bird → No Bird；thief → thief。
- 删除 describe 关键词兜底和模型自由写 name 的逻辑；动物布尔由 animalType 映射。
- name 只允许四类：候选常用名、Unknown Bird、No Bird、thief。
- 提示词合并为一套四类结果映射，删除“只填关键字段”和全字段并存的旧说明。
- 实测：myna 事件 `reject_all/unknown` → Unknown Bird 0.3，按 low_confidence_unknown 丢弃；松鼠事件 `thief/squirrel` → thief 0.99，squirrel=true，正常保留。
- 全套 150 个测试通过。

## 2026-12-11 偷吃贼必须带具体动物布尔

- `complete_report` 不再对所有 `thief` 置 `squirrel=true`，改为按 `describe` 关键词置 squirrel/raccoon/rattus/snake/opossum；只置 `animal=true`。
- 新增过滤规则 `thief_without_animal_flag`：`thief` 但五个具体动物布尔都不为 true 时丢弃。
- `enforce_candidate_decision` 的偷吃贼保留改为只在 `decision=reject_all` 时生效；describe 只描述鸟、无动物关键词时改回 `Unknown Bird`。
- 修复 `Squirrel Cuckoo` 这类真实鸟名被偷吃贼规则误伤：先解析 AviList，解析成功走物种规则。
- 实测：myna 事件 → `Unknown Bird`，按 `low_confidence_unknown` 丢弃；松鼠事件 → `thief`，`squirrel=true`，正常保留。
- 新增 2 个单测；全套 150 个测试通过。

## 2026-12-11 模型全部字段必填 + 偷吃贼兜底

- `boss_schema` 的 `required` 改为全部 28 字段；提示词要求性别/年龄/羽色/健康/标签必须输出，无法判断用 Unknown/8000/空数组。
- 新增偷吃贼兜底：`name=thief` 但 `describe` 出现 bird/feather/beak/wing/plumage 时改回 `Unknown Bird`。
- 新增 `outputFilter.thiefMinimumConfidence`（默认 0.5），低置信 thief 被 `low_confidence_thief` 丢弃。
- 实测事件 `680c18…`（myna）：模型原判 thief 0.3，被兜底改为 Unknown Bird，再按 low_confidence_unknown 丢弃；标签/健康字段正常输出。
- 新增 2 个单测；全套 148 个测试通过。

## 2026-12-11 主帧选择改为检测分×清晰度加权

背景：旧逻辑 `检测分 × 框面积` 会让“大而糊”的帧或误检大框胜出。

- 新增 `_frame_selection_weight`：`检测分 × (0.45 + 0.30×清晰度归一 + 0.25×面积归一)`，检测分为主项。
- 主帧仍从有检测框的帧里选；全部无检测框时回退到 Laplacian 方差最大。
- 日志增加 sharpness/weight 字段；`bestImageIndex` 仍为原始上传顺序的 0 基下标。
- 新增 `tests/test_best_frame.py` 3 个用例；全套 146 个测试通过。
- 实测事件 `fef514…` 选出 `bestImageIndex=2`，内部帧序为 `frame2, frame0, frame1`。

## 2026-12-11 模型 schema 恢复全部 28 字段

- `boss_schema` 暴露全部 28 个 report 字段（类型/enum/上限与契约一致），核心必填仍为 8 个字段。
- 恢复 TAG_GUIDE，模型可输出性别、年龄、羽色、健康、四组标签；程序补全稀有度、flock、bird/animal 等布尔。
- 实测普通事件输出 28 字段，标签 `[2009,2007,2002,2006]`、`[5017,5011,5004]`、`[3021,3005,3027]`，health 8000。
- 新增 schema/可选字段单测；全套 143 个测试通过。

## 2026-12-11 不再按 person 丢弃事件

背景：业务确认过滤逻辑只看“有鸟/有小动物/空画面”，人像不应导致事件被丢。

- `output_filter` 删除 `person_present` 规则，`person` 只作为结果字段返回。
- 有鸟+有人、鸟+小动物+人等情况正常输出；`No Bird`、低置信 `Unknown Bird` 的过滤不变。
- 配置删除 `outputFilter.dropPersonAlways`；`test_output_filter` 改为断言 person 不丢弃；全套测试通过。

## 2026-12-11 输出字段恢复 28，模型只填关键字段

背景：上一版把 `report` 精简到 21 字段，业务侧需要原来的 28 字段契约；同时希望减少模型输出负担。

改动：

- `report` 恢复 28 字段、顶层恢复 14 字段（含 `bird`）。
- VLM schema 只要求 8 个关键字段：`qualityScore`、`canIdentify`、`describe`、`categories`、`alias`、`name`、`person`、`confidence`；提示词删除 TAG_GUIDE 并说明其余字段由程序补全。
- 新增 `complete_report()`：补默认值，并按结果名推导 `bird`/`animal`；`thief` 结果置 `bird=false`、`animal=true`、`squirrel=true`。
- local-only 路径恢复 `bird`/`animal` 字段；API 顶层恢复 `bird`。
- 新增 `tests/test_report_completion.py` 4 个用例；全套 143 个测试通过。
- 实测：普通事件 28 字段、`bird=true`；偷吃贼事件 `name=thief`、`bird=false`、`animal=true`、`squirrel=true`。

## 2026-12-11 帧门禁：偷吃贼提示时发送全部帧

背景：同一事件里鸟检测框可能只出现在部分帧，偷吃贼在另一帧且无检测；旧逻辑只传有检测的帧，可能漏掉偷吃贼。

- `frame_gate_decision` 调整为：只要 intruder/squirrel hint 成立，就发送该事件的**全部帧**（1–3 帧），不再只发检测帧。
- VLM 图像内容仍以原图为主，裁剪图只是补充；原图不会被裁剪替换。
- 新增单测覆盖“鸟检测 + 偷吃贼提示”混合场景；全套 139 个测试通过。

## 2026-12-11 偷吃贼识别扩展到蛇/鼠等：统一 name=thief

- 场景路由新增 snake/rat/raccoon/opossum 文本提示，帧门禁取各类别最高分作为 intruder hint。
- 门禁阈值分两档：松鼠 0.15/0.05，其它偷吃贼 0.21/0.08；配置项 `intruderMinimumScore`、`intruderMargin`。
- VLM 提示词从“松鼠”扩展为“松鼠、蛇、老鼠等偷吃贼”，统一输出 `name/categories=thief`，`canIdentify=false`。
- 实测 50 松鼠 + 105 无鸟事件：新阈值下松鼠放行 43/50；无鸟事件误提示 12/105（只多花豆包调用，结果仍由 VLM 判 No Bird 后丢弃）。
- 蛇/老鼠没有历史正样本，召回率未验证；阈值先用 0.21/0.08 压误报。

## 2026-12-11 松鼠输出名改为 thief

- VLM 遇到只有松鼠/偷吃贼的画面时，`name` 和 `categories` 都输出 `thief`（`canIdentify=false`），不再用 `Squirrel`。
- 提示词、松鼠放行提示、`presenceStatus` 判定和 `outputFilter.allowedAnimalNames` 同步更新；`thief`/`Squirrel`/`偷吃贼` 都放行。
- 实测松鼠事件 `8d3ceae…`：输出 `name=thief, categories=thief, canIdentify=false`，未被脏数据规则丢弃。

## 2026-12-11 输出契约精简：删除 7 个动物布尔，松鼠走 name

背景：输出里保留 `bird`/`animal`/`squirrel`/`raccoon`/`rattus`/`snake`/`opossum` 七个布尔意义不大；业务只需要判断是否有人，以及鸟名/松鼠名。

改动：

- `report` 从 28 字段减为 21：删除上述 7 个布尔，保留 `person` 和 `flock`；顶层从 14 字段减为 13（去掉 `bird`）。
- 松鼠（偷吃贼）改由 VLM 直接写 `name`/`categories = "Squirrel"`，`canIdentify=false`；提示词增加松鼠规则，`outputFilter.allowedAnimalNames` 保留该结果。
- `person=true` 仍然整条丢弃；`No Bird` 仍然整条丢弃；`Unknown Bird` 置信度 < 0.4 丢弃。
- `presenceStatus` 改为按 name/canIdentify 判定，不再依赖 `bird` 布尔；`sanitize_report`/`enforce_candidate_decision` 同步去掉旧字段逻辑。
- `test_api_contract`、`test_golden_decision`、`test_output_filter` 更新；全套 138 个单测通过。

## 2026-12-11 No Bird 结果整条丢弃

背景：No Bird 结果仍然回传服务端，业务侧只需要有鸟/有动物的有效结果。

改动：

- `pipeline/output_filter.py` 新增 `no_bird_result` 规则：结果为 `No Bird` 时整条丢弃（配置 `outputFilter.dropNoBirdResults=true`）。
- 与帧门禁的 `no_bird_frames` 叠加：无检测事件先被门禁跳过豆包，有检测但豆包判 No Bird 的事件再被本规则丢弃。
- `API.md` 规则表更新；`tests/test_output_filter.py` 增加到 10 个相关用例，全套 137 个单测通过。

## 2026-12-10 按优先级收尾：rubric 对齐、槽位哈希重排、提示词瘦身

背景：置信度 rubric 与过滤阈值口径不一致；单次注入候选固定落在最后一个槽位；提示词长度没有实测数据。

改动：

- 置信度 rubric 对齐过滤器：部分支持改为 0.5–0.7，证据不足改为 0.1–0.4，并注明低于 0.5 的物种结论会被下游过滤。
- 单次注入扩展列表改为按 stableId FNV 哈希重排后再编号，注入候选不再固定第 5 槽，与“稳定哈希、无位置偏置”的提示词一致。
- 提示词瘦身（同一事件实测）：
  - confident-proposal 模式下不再注入 second-pass 的 challenge 候选列表和“需要二次确认”规则（这段指令与当前语义冲突），省 1,742 字符；
  - 候选 JSON 去掉模型用不到的 stableId/familyEnglishName，省约 375 字符；
  - 总字符数 12,859 → 8,633（-32.9%），同一事件识别结果不变（Palm Warbler 0.7）。
- 新增 `prompt_size` 日志（各段字符数 + 总数），后续可按数据继续裁剪。

## 2026-12-10 复核提示词与逻辑收尾修复

背景：审计复核链路时列出的提示词/逻辑问题，逐项收尾。

改动：

- `outsideCandidates` 从 schema required 列表移除：模型漏字段不再导致整次校验失败，缺失时按“无提案”处理。
- `observedFeatureEvidence` 的 `minItems` 改为跟随 `proposalMinimumVisibleFeatures`（2），与程序门槛对齐。
- 提示词允许不可观察特征 `detail` 为空字符串，减少遮挡场景虚构细节的压力。
- challenge 提示不再暴露候选来源（`sources`），与“scores hidden”保持一致。
- 多帧提示注入实际原图/特写数量（1–3 帧），不再写死“最多 3 张”。
- 单帧事件也追加松鼠放行提示（之前只有多帧分支有）。
- API `meta` 增加 `frameGate`（门禁原因、逐帧分数、发送帧索引），便于排查。
- 删除死配置 `frameGate.dropWhenNoBird`（实际由 `outputFilter.dropNoBirdFrames` 控制）。
- 更新 `test_api_contract` 的 `META_KEYS`；全套 136 个单测通过。

## 2026-12-10 B 提案改为置信度门槛，迷鸟单独放行

背景：B 提案没有自己的置信度字段，程序只能按证据条数/排名收，再用 0.5/0.4 封顶输出；封顶后又被低置信度脏数据规则丢弃，等于白做。要求：允许豆包提池外物种，但置信度够高才放行；本地池外的迷鸟要保住。

改动：

- `outsideCandidates` schema 增加必填 `confidence`（0–1），提示词要求按真实信心打分，并说明低于 `proposalMinimumConfidence`（0.6）会被拒。
- `accept_confident_proposal` 新增置信度门槛：`proposal_confidence_below_threshold`；输出置信度改为基于提案置信度封顶。
- 排名门槛改为**只作用于本地候选池内**的提案：池内物种需排本地 BioCLIP 前 10；本地池外物种按迷鸟路径处理，跳过排名门槛，但要求至少 3 条可见证据（`proposalVagrantMinEvidence`），审计记录 `rankScope=vagrant`。
- 脏数据过滤增加 `outputFilter.exemptOpenSetEscape=true`：已采纳的 open-set 结果不再被 `low_confidence_species` 二次丢弃（person/非鸟名规则仍然生效）。
- 配置新增 `proposalMinimumConfidence=0.6`、`proposalVagrantMinEvidence=3`、`exemptOpenSetEscape=true`；`API.md` 同步说明；新增/更新 5 个单测，全套 136 个通过。

## 2026-12-10 Unknown Bird 低置信度也丢弃

背景：`Unknown Bird` 结果 confidence 0.25 仍会传回服务端；它被通用名规则豁免，不在原来的低置信度过滤范围内。

改动：

- `pipeline/output_filter.py` 新增 `low_confidence_unknown`：`Unknown` / `Unknown Bird` 且 confidence < `unknownConfidenceThreshold` 时丢弃；`No Bird` 保持豁免。
- `config/pipeline_config.json` 新增 `outputFilter.unknownConfidenceThreshold=0.5`；`API.md` 规则表补一行。
- 新增 2 个单测，全套 133 个单测通过。

## 2026-12-10 修复 local_direct 置信度恒为 0.0

背景：重跑报告里 `local_direct` 的物种结果 confidence 全是 0.0，被新加的 `low_confidence_species` 规则误判为脏数据丢弃。

原因：`local_identified_report` 只读 `calibration.selectedPrecision`，而配置里只有 `targetPrecision`，取不到就落到 0.0；62 个重跑事件里有 18 个 local_direct 因此被误丢。

改动：

- `pipeline/bird_cli.py`：`selectedPrecision` 缺失时回退 `targetPrecision`，本地直通置信度恢复 0.95。
- `config/pipeline_config.json`：`localDecision.calibration.selectedPrecision=0.95` 显式写出。
- 新增 `tests/test_local_confidence.py` 3 个用例；全套 131 个单测通过。

修复后重跑数据里脏数据从 23 条降到约 6 条（剩余为 4 条 open-set 推翻候选封顶 0.4、1 条豆包低置信、1 条 person）。

## 2026-12-10 松鼠（偷吃贼）事件放行

背景：帧级鸟检测门禁会把松鼠访问事件直接丢掉。检测器只认鸟（松鼠不在 COCO 类里），但场景路由有松鼠提示，原阈值 0.5 太高，实测历史松鼠事件 squirrelScore 只有 0.14–0.24。

改动：

- `frame_gate_decision` 增加 `squirrelHint`：无鸟检测但 `squirrelScore ≥ 0.15` 且领先 `birdScore ≥ 0.05` 时，仍传全部帧给豆包，`reason=squirrel_passthrough`；豆包提示词追加“检测器未发现鸟，请如实填写 squirrel/animal 字段”。
- 配置新增 `frameGate.squirrelMinimumScore=0.15`、`frameGate.squirrelMargin=0.05`、`frameGate.allowSquirrel=true`。
- 实测（50 松鼠事件 / 105 无鸟事件 / 50 物种事件）：0.15 阈值下松鼠事件 44/50 被提示放行，另有 41/50 本来就被检测器误报为鸟而通过；无鸟事件误放行 4/105；物种事件 0 误触发。
- 测试新增 3 个用例，全套 128 个单测通过。

## 2026-12-10 帧级鸟检测预过滤：只把有鸟的帧传给豆包

背景：YOLOX 原始输出是 COCO 80 类，但代码只解码鸟类；历史 No Bird 事件里仍有大量豆包调用。要求先用检测器判断哪帧有鸟，只传有鸟的帧，没鸟的事件不调豆包。

改动：

- `pipeline/bird_cli.py` 新增 `frame_gate_decision()`：按 `frameGate.minimumFrameScore`（默认 0.05）逐帧判定，返回应发送的帧索引；`classify` / `prepare_local` 只把命中的帧（1–3 帧）传给豆包。
- 三帧都无检测时跳过豆包，`decisionSource=local_detection_gate_no_bird`，并在 `meta.frameGate` 记录逐帧分数。
- `pipeline/doubao_report.py`：`event_images` 校验从“必须 3 帧”放宽到 1–3 帧。
- `pipeline/output_filter.py` + `outputFilter.dropNoBirdFrames`：无鸟事件整条丢弃（同步 422 `no_bird_frames`，异步 `filtered` 不回调）。
- `config/pipeline_config.json` 新增 `frameGate`；`API.md` 增加说明；新增 `tests/test_frame_gate.py` 5 个用例、过滤规则 1 个用例，全套 125 个单测通过。

抽样评估（200 个历史事件）：No Bird/Unknown 事件中 80% 三帧均无检测，跳过豆包；有物种结论的事件中 96% 至少一帧有检测，阈值 0.05 下约 4% 会被误丢。

## 2026-12-10 本地图像质量分重写与权重标定

背景：旧 `local_quality_score` 把检测分计入 `completeness` 和 `angle` 两次，`angle` 实际等于检测分、没有姿态信息；权重手调未标定。

改动：

- `pipeline/bird_cli.py` 重写 `local_quality_score`：`detection 25`（只计一次）、`clarity 25`、`exposure 15`、`completeness 15`（裁剪边惩罚）、`distance 20`（鸟占画面比例，单调到 `occupancyTarget=0.3`）；删除伪 `angle` 与重复计权。
- 权重和阈值移到 `config/pipeline_config.json` 的 `localQuality`，权重合计必须为 100，支持后续标定。
- 标定：取 300 张带真值评测图（150 train / 150 holdout），对 5 个分量做网格搜索；最终权重 holdout AUC **0.736**，旧公式 **0.740**，基本持平，但去掉了重复计权与伪 `angle`。
- 新增 `tests/test_local_quality.py` 8 个用例；全套 119 个单测通过。

说明：该分只是复核参考分，不参与结果过滤；对外返回的 `qualityScore` 仍是豆包自评，两者不要混用。

## 2026-12-10 结果过滤扩展：person=true 与非鸟英文名整条丢弃

背景：画面里有人（person=true）的事件、以及豆包把松鼠/蛇等非鸟动物英文名当作 name 返回的结果，不应再回传业务端。

改动：

- `pipeline/output_filter.py` 新增两条规则：
  - `person_present`：`report.person is True` 时整条丢弃，不论物种结果；
  - `non_bird_name`：name 含 squirrel/snake/rat/mouse/raccoon/opossum/thief 等非鸟词，且解析不到 AviList 鸟类时丢弃；能解析的真实鸟名（如 `Squirrel Cuckoo`）保留。
- `config/pipeline_config.json`：`outputFilter.dropPersonAlways=true`，词表可用 `nonBirdNameTerms` 覆盖。
- `API.md` 更新规则表；`tests/test_output_filter.py` 扩到 10 个用例。

历史数据影响：`person=true` 共 7,556 条（No Bird 7,436、Unknown Bird 75、带物种结论 45）今后整体丢弃；当前数据没有 name 为松鼠/蛇的样本，`non_bird_name` 暂不命中。

## 2026-12-10 B 提案限制本地 BioCLIP Top10

背景：B 通路（豆包自报 `outsideCandidates`）此前可提任意 AviList 物种，容易被屏幕翻拍、幻视或相似种带偏。要求：B 提案物种必须落在本地 BioCLIP 前 10 名才可通过。

改动：

- `config/pipeline_config.json`：新增 `openSetEscape.proposalMaximumBioCLIPRank=10`（0 表示关闭限制）。
- `pipeline/doubao_report.py`：
  - `open_set_escape_settings` 解析并校验 `proposalMaximumBioCLIPRank`（0–100）。
  - `accept_confident_proposal` 新增 `proposal_maximum_rank` / `bioclip_rank_by_id`；解析出的物种在本地 `openSetCandidatePool` 中的 rank 超过上限（或不在池内）时，以 `proposal_outside_bioclip_top_rank` 拒绝，拒绝记录带 `bioCLIPRank`。
  - `create_boss_report` 从 `local_result.globalBioCLIP.openSetCandidatePool` 构建 stableId→rank 映射并传入；采纳后 `review.openSetProposal` 与 `acceptedCandidate` 记录 `bioCLIPRank`。
- `API.md`：补充提案 rank 门槛说明。
- 测试：新增 3 个 rank 门禁用例；修正 `test_confident_proposal` 的报告质量分夹具与 `test_api_contract` 的 `META_KEYS`（`localQualityScore`，对齐运行中的 API 字段），全套 101 个单测通过。

## 2026-11-25 设备经纬度多格式兼容

背景：现场设备上报的坐标不在顶层 `location`，实际出现在两处：`gpsFence`（`{"latitude":22.58303269793829,"longitude":113.9343140112498,"radius":50}`）和 `attachment`（`{"moonphase":"FULL_MOON","batteryPower":71,"latitude":"22.5828","longitude":"113.93482","timestamp":1795491998414}`），值是数字/字符串/JSON 字符串混杂，导致地理硬过滤一直拿不到坐标、中性回退。

改动：

- `api/_common.py`：新增 `normalize_location()`。按 `location` > `gpsFence` > `attachment` 顺序取第一个可解析坐标；支持 dict、JSON 字符串、双重编码 JSON、数字与数字字符串；也支持把这些字段放在 `deviceInfo` 对象内。
- `api/bird_frames_service.py`：`_build_observation` 改用 `normalize_location`，输出契约保持不变（`source=device`、坐标为 float），坐标直接从 `gpsFence`/`attachment` 取到时同样进入硬过滤。
- `pipeline/geographic_prior.py`：`valid_location` 兼容数字字符串形式的经纬度。
- `API.md`：补充 `gpsFence` / `attachment` 示例、解析优先级与 `deviceInfo` 说明。
- 新增 `tests/test_location_normalization.py` 12 个用例；全套 87 个单测通过。

## 2026-11-25 性能与健壮性收尾（分支 optimize/perf-security 续）

改动：

- `pipeline/bird_cli.py`：`infer_birds` 的 YOLOX 输出解码由逐行 Python 循环改为 numpy 向量化（分数 float32 相乘、坐标 float64，与原实现逐位一致），NMS 保持不变。
- `pipeline/doubao_report.py`：豆包调用对 5xx/超时/网络错误重试一次（`DOUBAO_MAX_ATTEMPTS`，默认 2），超时改读 `review.timeoutSeconds` 配置或 `DOUBAO_TIMEOUT_SECONDS`，不再硬编码 120s；`_FIELDS_ASSET_PATH` 去掉 `/root/bird_service` 硬编码，默认按仓库相对路径解析，可用 `BIRD_FIELDS_ASSET` 覆盖。
- `api/bird_frames_service.py`：请求头回显增加敏感词过滤（key/token/secret/auth/credential/session/signature），调用方凭证不再随结果回传并落盘；`reap_stale` 挂入每小时 retention 循环，worker 中途崩溃的 job 会被标记为 error 而非永远卡住。
- `pipeline/audio_cli.py`：YAMNet 噪声门加载失败时输出 warning，不再静默降级。
- `tests/`：需要模型资产的用例（AviList registry、地理网格）加 `skipUnless` 守卫；新增 `.github/workflows/tests.yml` CI。
- 评审跟进：`reap_stale` 改走 `run_in_threadpool`（sqlite/redis 同步 I/O）；YOLOX 解码抽为 `_decode_yolox` 并修正 NaN 语义（`np.fmax/fmin`、`~(scores < threshold)` 与原 Python `max/min`、`score < threshold` 逐位一致）；新增 `tests/test_yolox_decode.py` 新旧解码等价回归（含 NaN/inf）与 `tests/test_header_filter.py`；`service.env.example` 补 `DOUBAO_TIMEOUT_SECONDS`/`DOUBAO_MAX_ATTEMPTS`/`BIRD_FIELDS_ASSET`。

验证：合并后 `pytest tests/` 87 passed / 11 skipped（缺模型资产的用例按预期跳过），`py_compile` 通过。

## 2026-11-25 并发与轮询优化（分支 optimize/perf-security 续）

背景：上一步去掉重复 YOLO 后，独占锁仍把所有 BioCLIP 编码串行化；结果查询默认长轮询 75 秒，高并发下占用连接。

改动：

- `pipeline/bird_cli.py`：`_MODEL_LOCK` 缩到只保护 `cv2.dnn.Net.setInput/forward`；BioCLIP 编码改用 `_MODEL_SEMAPHORE`，并发度由 `BIRD_MODEL_CONCURRENCY` 控制，默认 4。
- `api/bird_frames_service.py`：`BIRD_RESULT_LONGPOLL_SECONDS` 默认 75 → 15，未完成即返回当前状态。
- `config/service.env.example`：补充两个新参数。
- `tests/test_boundary_and_detection_cache.py`：新增编码并发信号量回归测试。

验证：80 个单测运行，新增用例全通过，剩余 11 个失败与基线一致（缺模型资产）。`python -m compileall -q api pipeline` 通过。

风险：并发编码会提高 CPU 占用，核数少时把 `BIRD_MODEL_CONCURRENCY` 设为 1~2；长轮询缩短后“只轮询一次”的调用方需改为继续轮询或使用 `callbackUrl`。

## 2026-11-25 边界安全与重复检测优化（分支 optimize/perf-security）

背景：公网 URL 校验后再次 DNS 解析存在 rebinding 风险；选帧与本地分析对同一帧重复跑 YOLO，且全局模型锁下重复推理进一步压低吞吐。

改动：

- `api/_common.py`：鉴权改 `hmac.compare_digest`；新增 `resolve_public_ip()` 与 `build_public_opener()`，校验后固定 IP 建连，禁用代理与重定向，Host/SNI 仍用原域名。
- `api/bird_frames_service.py`、`api/bird_audio_service.py`：图片/音频下载与公网回调改用固定 IP opener；选帧阶段返回逐帧 focus 缓存。
- `pipeline/bird_cli.py`：`detect_frame_scores(include_focus=True)` 返回 focus 与完整元数据；`_cached_focus()` 让 `analyze_local`/`encode_frame_embedding`/`prepare_local`/`classify` 复用检测结果，同一帧不再跑两遍 YOLO。

验证：新增 `tests/test_boundary_and_detection_cache.py` 4 个用例；79 个单测中新增用例全通过，剩余 11 个失败与基线完全一致（缺地理网格/AviList 注册表等模型资产）。`python -m compileall -q api pipeline` 通过。

风险：图片/音频下载不再跟随 3xx；依赖重定向的图片 URL 需改直链。

## 2026-11-25 地理硬过滤下的开放提案（撤销 fe81654 的禁用）

背景：硬过滤后豆包既看不到坐标、也不允许提案，本地池没有真鸟（迷鸟、屏幕/远程直播画面）时无法救回。要求豆包能看到经纬度、保留开放提案能力。

改动：

- 撤销 `fe81654` 的“过滤生效即禁用提案”；`pipeline/doubao_report.py` 提案分支恢复，并把 `geo_filter_applied` 传入 `accept_confident_proposal`。
- 系统提示词：过滤生效时向豆包提供设备坐标（latitude/longitude）、所在 3° 网格与本地池物种数，并说明“图像明显不是本地鸟时可提 `outsideCandidates`，纯本地鸟种取舍不要提案”。
- `accept_confident_proposal` 新增 `geo_filter_applied` 参数：绕过地理过滤时证据门槛提高到 `proposalGeoBypassMinEvidence`（默认 3 条）；采纳后写 `review.openSetProposal.geoFilterBypassed=true` 与 `meta.openSetEscape.geoFilterBypassed=true`。
- `config/pipeline_config.json` 新增 `openSetEscape.proposalGeoBypassMinEvidence=3`。
- 文档：README、API.md、PRODUCTION.md 更新。

验证：北京坐标 + 显示器播放事件（`8027e6d6`）：豆包在 notes 中识别出“显示器播放画面”，一次判 `no_bird`，一次提出池外 Hair-crested Drongo 但质量分 40 被 50 分质量门拒绝；新增 2 个单测（绕过标记、证据门槛），75 个单测通过。

风险：豆包可能借提案绕过地理过滤给出非本地物种（屏幕图容易误提案），靠证据门槛 + AviList 校验 + 置信度封顶抑制；上线后需监控 `geoFilterBypassed=true` 的采纳频率。

## 2026-11-25 地理先验：按经纬度硬过滤候选池（P0）

背景：设备上传经纬度后，应把 BioCLIP25 的候选范围收窄到附近鸟种，Top5 只排本地鸟，减少外地近似种误命中，再交给豆包复核。

改动：

- `pipeline/geographic_prior.py`：新增 `allowed_species()`。`filterMode=hard` 时读取 3° 网格资产，返回所在格的物种集合；无坐标、覆盖范围外、或池小于 `minPoolSpecies` 时返回 `None` 中性回退。
- `pipeline/bird_cli.py`：`analyze_local` 在相似度计算后按允许集合把主候选/补充候选分数 mask 为 -1.0，Top5、margin、风险门、复核短名单全部只基于本地鸟种；`meta.geographicPrior` 增加 `filterMode`、`hardFiltering`、`filter{applied,reason,cellId,poolSpecies,maskedSpecies}` 摘要。
- `config/pipeline_config.json`：`geographicPrior.enabled=true`、`filterMode=hard`、`minPoolSpecies=20`、`maxBonus=0`（不再叠加旧的软加分）。
- 文档：README、PRODUCTION、API.md 同步更新 location 语义。

验证：北京坐标（39.9042, 116.4074）命中 cell `W115_S39`，pool 552 种，mask 掉 10,057 种；白头鹎样张 Top5 全部变为北京常见鸟且 top1 不变；无 location、(0,0)、minPoolSpecies 过大均中性回退；新增 `tests/test_geographic_filter.py` 6 个用例，73 个单测通过。

风险：资产只覆盖中国+北美；若设备在覆盖外则不生效。屏幕/远程直播画面不要传 `location`——用 `8027e6d6`（显示器里的极乐鸟）传北京坐标验证过：Top5 会被强制换成本地鸟种，正确鸟种被过滤掉。

## 2026-11-24 开放物种提案（豆包自报物种）

背景：`d709a2bf` 的豆包复核判定“画面是雀类，不是任何果鸠候选”，候选池里没有该物种，旧逻辑只能 `reject_all` 输出 Unknown。用户要求：豆包很确定时，允许它输出自己的答案。

改动：

- `config/pipeline_config.json` 的 `openSetEscape` 新增：`allowConfidentProposal=true`、`proposalMinimumVisibleFeatures=2`、`proposalMinimumQuality=50`、`proposalConfidenceCap=0.5`。
- `pipeline/bird_cli.py`：新增 `resolve_species_entry`，用 AviList 注册表把英文常用名 / 双名法学名解析成物种条目（缓存一次加载）。
- `pipeline/doubao_report.py`：开关打开时，schema 允许 `outsideCandidates` 填任意物种名，提示词增加“证据充分才可提案”的规则；首轮决策为 `reject_all|genus|family` 时，若提案能解析到 AviList 条目、带 ≥2 项可见证据和至少 1 个被否定的候选槽位，则直接采纳（仍为单次豆包调用），置信度封顶 0.5，并记录 `review.openSetProposal` 与 `meta.openSetEscape`（reason=`confident_proposal_accepted`）。提案未通过时保持原逻辑。

验证：`d709a2bf` 输出 Gouldian Finch（`Chloebia gouldiae`），`decisionSource=doubao_open_set_escape_review`；`8027e6d6` 回归仍为 Black Sicklebill；60 个单测通过。

风险：靠 AviList 解析、证据条数与置信度封顶抑制幻觉，但“豆包自报物种”本质上未做二次独立确认；Gouldian Finch 的真值仍未经你确认。

### 补充（同日晚）：允许提案推翻首轮候选

背景：prompt_lab 样本 `b4eeb6c6` 的用户真值是 Jungle Myna（`Acridotheres fuscus`），豆包在一次回放里首轮选了 Great Myna（`Acridotheres grandis`）、同时在 `outsideCandidates` 提出 Jungle Myna，但旧逻辑只在 `reject_all|genus|family` 时采纳提案，正确提案被丢弃。

改动：

- `config/pipeline_config.json` 新增：`proposalOverrideCandidate=true`、`proposalOverrideMinEvidence=3`、`proposalOverrideConfidenceCap=0.4`。
- `pipeline/doubao_report.py` 的 `accept_confident_proposal`：首轮 `candidate` 时也可采纳提案，条件为——提案解析到 AviList、证据 ≥3 条、`contradictedCandidateRanks` 包含首轮所选槽位号、且提案与首轮候选同科（避免跨科幻觉顶替，如把夜鹭换成椋鸟）。采纳后置信度封顶 0.4，`review.openSetProposal.overrodeCandidate` 记录被替换的首轮候选，`meta.openSetEscape.reason=confident_proposal_overrode_candidate`。
- 提示词补充：首轮候选仍明显不符时，允许提案并在 `contradictedCandidateRanks` 里写明该候选槽位号。

验证：新增 `tests/test_confident_proposal.py` 7 个用例（同科提案推翻、跨科拒绝、未否定所选槽位拒绝、证据不足拒绝、reject_all 跨科采纳、无法解析拒绝、开关关闭保留候选），全套 67 个单测通过。注：`b4eeb6c6` 线上复跑两次豆包都直接选 Great Myna、未再提案，因此推翻路径暂时只有单测覆盖，没有线上命中记录。

## 2026-11-24 复核输入修复（P0+P1）

问题：11-23 事件 `8027e6d6` 真值为 Black Sicklebill（`Epimachus fastosus`，本地候选第 4），链路误判成 Magnificent Riflebird。根因是送审输入缺图——主帧按清晰度选中了没有鸟的 frame0；事件帧分支只发 frame0 原图 + 一张仅覆盖颈背蓝绿羽毛的紧贴裁剪，frame1、frame2 原图根本没送；豆包只看到一片羽毛，只能给 `body_color`，其余七项不可观察。

改动：

- `api/bird_frames_service.py`：`_select_best_frame` 改为检测优先——逐帧检测，检出分/面积最高的帧作主帧，全部未检出才退回清晰度；`/v1/identify` 与后台 worker 都传入 runtime。附带影响：`bestImageIndex` 语义变为"检测最优帧"。
- `pipeline/bird_cli.py`：新增 `detect_frame_scores`；`_tight_crop` 边距 4%→18%；`_event_frame_crops` 跳过置信度 <0.35 的检测框（宁可发原图，不发误导性局部裁剪）。
- `pipeline/doubao_report.py`：事件帧送审改为发送全部原图（最多 3 张）+ 最多 2 张高置信特写，提示词同步改为"先独立观察每张原图与特写，再跨帧合并证据"。

验证：该事件重跑，主帧选为 frame2，豆包观察到长弯镰刀喙并选中 Black Sicklebill（`Epimachus fastosus`）；60 个单测通过；服务重启后 `/health/ready` 200。

## 2026-11-24 资产整理（第四阶段）

- 资料目录归并：`bird_service_archive/` → `assets/archive/`，`prompt_lab/` → `assets/prompt_lab/`；`PROJECTS.md` 更新为新布局。
- 删除：临时脚本 `inspect*.sh`、`cleanup3.sh`；空目录 `.venvs`；`.history`、`.lesshst`；`BirdNET-Pi-main.rar`（与解压目录重复）与 `BirdNET-Pi-main/`（第三方参考项目，音频链路只用 `models/birdnet` 的 tflite）。
- 保留：`bird_service/`、`assets/archive/bird_service.zip`（唯一模型兜底）、`venv/`（systemd 与启动脚本写死路径）、IDE 与系统目录。

## 2026-11-24 资产整理（第三阶段）

原则：落后版本不保留本地副本，迭代过程写清楚；能合并的文档合并。

### 文档合并

- `README.md` 重写为唯一入口：修正 `openSetEscape`（实际 `true`）与 `marginThreshold`（实际 `0.05`）的过期描述，补音频服务、CPU-only 现状、`birdctl` 运维方式。
- `PRODUCTION.md` 重写为当前运行手册，并入原 `PROD_VALIDATION.md` 的验证结论与数字；删除 `PROD_VALIDATION.md`。
- 删除 `config/doubao.env.example`：与 `config/service.env.example` 重复，且其中的 `ARK_API_KEY` 写法代码已不支持。

### 历史副本

- 删除 `bird_service_archive/` 下 `bird_service_opt_test/`、`bird_service_prod_test/`、`dead_code_20261111/`、`checksums/`、`CHANGE_20261111_P0/`、`ORGANIZE_LOG.md`；仅保留 `bird_service.zip`（3.2G，11-09 原始交付包，唯一含模型权重的兜底副本）。
- 删除 `bird_service_backups/`（源码快照 tar.gz、manifest、旧 `doubao_report.py.bak_1745`）；代码与提示词迭代已在 git 历史与 `prompt_lab/`。
- 原归档要点：2026-11-11 将 opt/prod 两份测试副本（167 + 153 个文件）sha256 校验通过后归档；`dead_code_20261111/` 收拢 `Dockerfile`、`Dockerfile.cpu`、`docker-compose.yml`、`README.txt`、`BUNDLE_FILES.json`、项目内 `.venv`、`start_service.sh.bak`、`rollout_service.log`，主因生产已切 systemd。
- 原 P0 变更要点：systemd 守护 + Bearer 鉴权上线，启动方式由 `nohup` 改为 systemd，新增 `config/service.env`（600）与 `deploy/bird-service.service`；回滚到无鉴权手工启动的步骤见该次提交。

### 提示词

- 删除 `bird_service_prompt_opt` worktree 与分支 `prompt-opt-cn`：分支停在 `50d9b3e` 之后 1 个提交，其「提示词中文化并精简」已由 `7b4ac72` 落地生产。
- `prompt_lab/` 保留为提示词实验记录（`EXPERIMENTS.md` + 原始 jsonl）：
  - 主线：v0 基线 84.9% → v1 `b8bcd69` 87.5% → v2 `7b4ac72` 85.7%，p50 -10.0%，输出 tok -6.2%。
  - 归因：提速来自输出限字，不是中文化；图片 token 占输入约 55%，文本瘦身收益天花板 <2%。
  - 定种意愿：E3（qualityScore≥80 强制定种）上生产；`forceAllowsUnknown=false` 会使精度崩到 57.1%，已否决。
  - 推理档位：`DOUBAO_REASONING_EFFORT=minimal` 上生产后豆包段 p50 -37.5%、端到端 p50 -25%，精度无统计差异。
  - 精度上限在本地候选池（Top5 硬上限），提示词层面已无低风险增益空间。

### 性状包与模型资产

- 删除 `text_overrides/` 下 4 个 `.bak` 旧版本；版本迭代：v5 原始（json 340K + npz 2.6M）→ pre_v6（337K + 2.6M）→ 当前 v5 扩展（3.8M + 37M，覆盖约 9k 物种，配套字段包 `common_birds_fields_v1.json`）。
- 当前性状包与 `.npz`、`models/geographic/`、`config/region_priors.json` 均为主链路资产，保留。
- `models/onnx/e19/`（3.0G）保留：文档化的可选编码器后端，生产默认 `BIRD_ENCODER=torch`。

## 2026-11-24 /root 资料整理（第二阶段）

按"只清一次性资料，不动主链路资产"原则清理 `/root`，合计释放约 5.5 GB。

保留的主链路资产：`models/bioclip25/birds/text_overrides/`（性状子句包及历史版本）、`models/geographic/` 与 `config/region_priors.json`（GPS 先验）、`models/onnx/e19/`（ONNX 图像编码器）、`deploy/fetch_gbif_distribution.py`、`deploy/build_geographic_asset.py`、`bird_service_prompt_opt/`（prompt-opt-cn 分支）、`prompt_lab/`（提示词实验数据）、`bird_service_archive/`、`bird_service_backups/`、`BirdNET-Pi-main*`。

### 已删除的一次性实验与结果

脚本已纳入提交 `7b1087f`，内容可通过 `git show 7b1087f:experiments/20261121/<文件名>` 查看。

| 路径 | 大小 | 说明 |
|---|---|---|
| `bird_batch_20261121/` | 407M | 1200 事件批量评测图与脚本 |
| `garbage_se_b/`、`garbage_se.onnx` | 699M | 垃圾检测训练实验（含 .venv） |
| `loadtest_20261121/` | 44K | 压测产物；`tests/loadtest.py` 已入库 |
| `小模型链路处理结果_20261121.{html,xlsx,zip}` | 15M | 一次性评测结果 |
| `豆包检出结果_20261123*.xlsx` | 15M | 一次性排查数据 |
| `bird_pipeline_state_machine.{html,excalidraw}` | 3.4M | 状态机导出图；`STATE_MACHINE.md` 已入库 |
| `yolo_crop_variants.jpg`、`proto_experiment.log`、`整理代码清理冗余脚本.md` | 320K | 实验残留与对话导出 |
| `/root/.cache/pip` | 4.4G | pip 缓存 |
| `/root/.venvs/report` | 49M | 旧报告 venv |
| `/root/.trae-html-share-packages` | 5.4M | IDE 共享包缓存 |

### 仓库内删除

- `USAGE.md`：写死 `/opt/bird_service` 的通用安装说明，与 `README.md` 重复。

## 2026-11-24 代码清理

- 将 `/root` 下 11 个一次性实验脚本纳入提交 `064362e`（内容仅存于 git 历史），随后从工作区与本地删除。
- 移除 `pipeline/taxonomy_registry.py` 中无生产引用的 `raw_candidate_rows`、`find_by_scientific_name`。
- 将 `/root` 下 11 个实验数据文件（缓存/结果/对话导出）纳入提交 `7de04f5`，随后从工作区与本地删除。

### 已删除的一次性脚本

内容可通过 `git show 064362e:experiments/20261123/<文件名>` 查看。

| 脚本 | 用途 |
|---|---|
| `build_trait_pack_v6.py` | 基于 DongNiao 对照语料扩展 text_overrides 性状包（约 9k 物种） |
| `update_trait_pack.py` | 新增山雀类 tier-D 性状行并改写 Tufted Titmouse 性状文本 |
| `build_fields_asset.py` | 从抽取缓存生成 `common_birds_fields_v1.json`（含 QC 门槛） |
| `extract_fields.py` | 通过豆包批量抽取易混物种的 8 项形态字段 |
| `fix_comparative_fields.py` | 规范化比较级字段值并复用字段 QC 门槛 |
| `fix_javan_myna.py` | Javan Myna 单物种数据修正 |
| `proto_analysis_v2.py` | 提示词原型实验结果分析 |
| `proto_experiment.py` | 提示词原型批量实验 |
| `render_prompt.py` | 提示词渲染 |
| `screen_test.py` | 屏幕四宫格切图并跑本地链路 |
| `screen_e2e.py` | 四帧本地 + 豆包复核端到端验证 |

### 已删除的实验数据文件

内容可通过 `git show 7de04f5:experiments/artifacts/<文件名>` 查看（Netron 文件名含空格，需加引号）。

| 文件 | 用途 |
|---|---|
| `proto_experiment_cache.json` | 原型检索实验的向量缓存，用于断点续跑 |
| `proto_experiment_results.json` | 原型检索实验汇总结果（easy/hard 分组命中率） |
| `proto_analysis_v2.json` | 对原型实验结果的二次分析（分物种、分一致/分歧子集） |
| `field_extract_cache.jsonl` | 豆包批量抽取形态字段的逐物种缓存 |
| `field_fix_cache.jsonl` | 比较级字段规范化的处理缓存 |
| `screen_recapture_result.json` | 屏幕四帧本地 + 豆包复核端到端结果 |
| `screen_recapture_result.pre_fields.json` | 性状包更新前的同项结果对照 |
| `doubao_prompt_example.json` | 豆包复核接口请求样例（json_schema、temperature 等） |
| `Netron SiLU split vs CBS BN GL_*.json` | 3 份 CodeBuddy 对话导出，记录 Netron 中 SiLU split 与 CBS BN GL 结构对比 |

## 迭代历史

| 提交 | 说明 |
|---|---|
| `6d8120b` | 建立 bird_service 生产代码 git 基线 |
| `4ae9a8f` | systemd 托管与 Bearer 鉴权 |
| `a4c2c4d` | 新增标准库压测脚本 `tests/loadtest.py` |
| `7d5e9ce` | `/v1/jobs` 立即返回 202，本地阶段移入后台 worker |
| `29c588a` | 模型部署端输出字段与按日分层持久化存储 |
| `50d9b3e` | 归档无引用文件至 `bird_service_archive/dead_code_20261111` |
| `b8bcd69` | 优化豆包复核决策策略并固定 temperature=0 |
| `7b4ac72` | 豆包提示词中文化并精简输出 |
| `98b5aa0` | 回调推送 + 出参嵌套结构重构 + 候选提取统一入口 |
| `fe08189` | 开启 open-set 单链路候选注入 + GPS 地理先验接线 |
| `54f5032` | 修正 location 完成态回显说明，顶层保持 14 字段契约 |
| `da655aa` | 上线 GBIF 网格地理先验 + GPS 软加分生效 |
| `cad1070` | 补充识别流水线状态机说明（确定性 DAG，非 Agent） |
| `1e15431` | 默认推理档位改为 minimal、输出上限 2048 |
| `d37e896` | 新增独立声学识别服务并校准本地决策阈值 |
| `064362e` | 记录 2026-11-23 一次性实验脚本（仅供历史追溯） |
| `7de04f5` | 记录一次性实验数据文件（仅供历史追溯） |
| `7b1087f` | 记录 2026-11-21 批量评测、压测与垃圾检测实验脚本（仅供历史追溯） |
| `afc45ce` | 删除重复 USAGE.md，更新 CHANGELOG（第二阶段） |
