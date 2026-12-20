# 代码重构 Agent

DSH agent preset bundle：`code-refactor`，在 agent 选择器中显示为「代码重构」。本目录是独立 bundle，不属于 `bird_service` 业务代码。

## 用途

在**不改变外部可观察行为**的前提下改进代码结构。它不是"顺手修 bug"的 agent：行为变更被明确排除在范围外，只作为发现项上报。

核心是一个基线优先的循环：

1. 固定范围，并写清这里什么算"可观察行为"（公开 API、返回值、抛出的异常、落盘文件、被依赖的日志、DB/网络调用）。
2. **动手前**先跑现有检查做基线，记录工作目录、命令、退出码、通过/失败/跳过计数。没有可用基线就先补特征化测试（characterization test），再不行就停下来说明不可验证。
3. 一次只做一个具名重构，小到能单独 review 和回滚。
4. 最小改动，不顺手格式化、不顺手改名、不顺手修 bug。
5. 重跑**同一组**命令，和基线数字对比；新增失败就回退或修掉，不做解释性放行。
6. 重复到目标达成，或下一步会改变行为为止。
7. 出报告：结构改了什么、行为刻意保持不变、命令与退出码、以及所有无法验证的部分。

## 硬边界

- 只改结构不改行为；bug 修复、有语义影响的性能改动、新功能、API 破坏都算越界，只上报不动手。
- **没有行为基线就不改代码。**
- 不部署、不重启服务、不做迁移、不碰生产数据或密钥、不改生产配置。
- 不 commit / branch / push / reset / checkout / stash / clean，除非用户在该会话明确要求。
- 不把没跑过的检查说成通过；一律写「未验证」并说明卡在哪。跳过的测试算覆盖缺口，不算通过。

## 使用

1. DSH 新建会话，agent 选择「代码重构」。
2. 给出重构目标和范围，例如：

   > 把 `pipeline/output_filter.py` 里重复的三段阈值判断合并成一个函数，行为不能变。

3. 它会先找并运行覆盖该范围的检查建立基线，再分步改，每步重跑同一组命令。

### 由会话 agent 调用

安装后同时注册 `code_refactor` 工具，任何会话可委派给独立的重构子 agent：

```text
调用 code_refactor：把 X 模块的重复逻辑合并，行为保持不变。
```

子 agent 继承父会话的模型路由和工作目录，但不继承父会话上下文，所以 `prompt` 里要写清范围、目标和已知的检查命令。

## 结构

| 文件 | 作用 |
|---|---|
| `cordis.patch.yml` | 只用 `insert` 追加两条：`tool-code-refactor`（Host 级委派工具）和 `preset-code-refactor`（预设） |
| `skills/refactor-loop/SKILL.md` | 常驻只显示摘要；正文是 core loop、硬边界和 reference 路由 |
| `skills/refactor-loop/references/baseline.md` | 怎么找/跑基线，没测试时怎么办 |
| `skills/refactor-loop/references/catalog.md` | 各类重构的不变量与陷阱、每步通用规则、停下来的条件 |
| `skills/refactor-loop/references/reporting.md` | 报告结构与诚实性规则 |

常驻上下文只有短 persona（约 200 字）+ skill 摘要；runbook 和各类重构细节按需加载，不塞进 persona。

工具边界给的是完整写工具（重构要改代码），约束靠 persona 和 skill 的硬边界，不是系统级沙箱。没有 `subagent`、没有 goal 工具、没有 web 工具。

## 已验证（2026-12-20，DSH 0.3.0-rc.4）

验证全程在临时隔离 `DSH_HOME`（`%TEMP%\refactor-agent-verify-*`）里做，**没有装进 desktop profile**，没有改动现有会话、预设或插件状态，也没有碰任何服务。

- 在隔离 profile（模板 `headless`）里 `pnpm link` 安装本 bundle：`Done in 1.3s`，退出码 0。
- `dsh rfverify --dump-config` 退出码 0，共 490 行；bundle 层解析出 `tool-code-refactor`（`toolName: code_refactor`、`agentPreset: code-refactor`）和 `preset-code-refactor`（`id: code-refactor`、显示名「代码重构」、`order: 12`）。
- **纯追加验证**：与不含本 bundle 的对照 profile（`rfbase`，同样 413 行基线）逐行比对，差异 77 行全部是新增（`=>`），移除/修改（`<=`）为 **0**。即本 bundle 不覆盖 `agent-team`、`subagent` 等任何已有行。
- `customSkillDirs` 的 `!!js` 表达式按运行时同样方式求值：解析到 `refactor-agent/skills`，`exists=true`，含 `refactor-loop`。
- skill frontmatter 可解析：`name` 与目录名一致，description 315 字符，三个 reference 都被 `SKILL.md` 引用，校验 `BAD=0`。
- id/工具名/order 冲突检查：`tool-code-refactor`、`preset-code-refactor`、`code-refactor`、`code_refactor`、`order: 12` 与 desktop profile 现有条目（`preset-bird-*`、`preset-code-conclusion-reviewer`、`code_conclusion_review`、order 6–11）均无冲突。

## 未验证

- **真实模型下的重构质量**：隔离 profile 没有凭据（不复制密钥），没有跑过真实子 agent，所以没有验证它是否真的会先建基线、会不会偷偷改行为、报告是否诚实。这是最该先补的一项。
- **安装到 desktop profile 后的效果**：未安装，所以 agent 选择器里的显示名、实际工具列表、`code_refactor` 工具在真实会话中的可用性都未验证。
- 本 bundle 未声明 `engines.dsh` 之外的运行时依赖，但也未在 0.3.0-rc.4 以外的版本上试过。
- skill 的渐进式加载是否真的只在需要时才读 reference，未经真实会话观察。

## 下一步

1. 用一个真实、低风险的重构任务试跑（建议拿一个已有完整测试覆盖的纯函数模块），检查它是否先跑基线、是否分步、报告里的退出码是否真实。
2. 确认效果后再决定是否装进 desktop profile。安装是 profile 级改动，会影响该 profile 的所有会话（多一个 agent 选项），需用户明确同意。
3. 若发现它倾向于顺手改行为或跳过基线，优先改 `skills/refactor-loop/` 下的 runbook 与 reference，而不是把细节堆回 persona。
