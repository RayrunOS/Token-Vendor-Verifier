# GLM-5.3 Vendor Verifier

参考 [MoonshotAI/Kimi-Vendor-Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier) 的思路与测试组织方式，针对 **智谱 GLM-5.3** 的供应商 / 中转站 / 自部署端点做契约、能力、缓存、Token 计量与身份核验的独立工具。

- 纯 Python 标准库实现（Python ≥ 3.10），**零第三方依赖**，`git clone` 后即可运行。
- 覆盖 GLM-5.3 与 Kimi K3 的差异点：强制思考、`reasoning_effort` 仅 `low/high/max`、`thinking.type=disabled` 必须报错、`stream_options.chunk_include_usage`、`prompt_tokens_details.cached_tokens`、`completion_tokens_details.reasoning_tokens`、`tool_stream`、Responses / Anthropic Messages 协议等。
- 内置 `mock://official` 与 `mock://relay` 两个本地模拟端点，无需 API Key 即可演示和回归测试。
- 支持 Markdown / JSON 报告、按维度评分、降级规则、可选官方对照基线。

> 本项目与 MoonshotAI / 智谱官方无关，测试规则基于公开文档整理，仅用于端点质量核验。

## 参考的官方 GLM-5.3 契约

依据（2026-12 抓取）：

- GLM-5.3 模型页：<https://docs.bigmodel.cn/cn/guide/models/text/glm-5.3> / <https://docs.z.ai/guides/llm/glm-5.3>
- 对话补全 API 参考（OpenAPI schema）：<https://docs.bigmodel.cn/api-reference/模型-api/对话补全>
- 深度思考：<https://docs.bigmodel.cn/cn/guide/capabilities/thinking>
- 思考模式（交错 / 保留式思考）：<https://docs.bigmodel.cn/cn/guide/capabilities/thinking-mode>
- 流式消息（`stream_options.chunk_include_usage`）：<https://docs.bigmodel.cn/cn/guide/capabilities/streaming>
- 工具调用：<https://docs.bigmodel.cn/cn/guide/capabilities/function-calling>、工具流式输出：<https://docs.bigmodel.cn/cn/guide/capabilities/stream-tool>
- 上下文缓存：<https://docs.bigmodel.cn/cn/guide/capabilities/cache>
- 结构化输出：<https://docs.bigmodel.cn/cn/guide/capabilities/struct-output>
- Response API 兼容：<https://docs.bigmodel.cn/cn/guide/develop/responses/introduction>
- Claude API 兼容：<https://docs.bigmodel.cn/cn/guide/develop/claude/introduction>

GLM-5.3 关键契约（与 Kimi K3 最大的不同）：

| 项目 | GLM-5.3 官方契约 |
| --- | --- |
| 思考开关 | **始终开启**，`thinking.type` 仅支持 `enabled`，传 `disabled` 应报错 |
| 思考强度 | `reasoning_effort` 仅 `low` / `high` / `max`（默认 `max`）；其他取值（`medium`/`xhigh`/`minimal`/`none` 等）应报错 |
| 采样参数 | `temperature` ∈ [0, 1]（默认 1.0）、`top_p` ∈ [0.01, 1]（默认 0.95）、`do_sample` 布尔；文档未声明 `n` / `presence_penalty` / `frequency_penalty` / `max_completion_tokens` |
| 输出上限 | `max_tokens` 1 ~ 131072；`max_tokens` 预算包含思考 token |
| 工具调用 | `tools` 最多 128 个；函数名 `^[a-zA-Z0-9_-]{1,64}$`；`tool_choice` 默认且仅支持 `auto`；支持 `tool_stream` 流式参数 |
| 上下文缓存 | 隐式自动缓存，命中体现在 `usage.prompt_tokens_details.cached_tokens`；建议公共前缀 > 8K token |
| 流式 | SSE + `data: [DONE]`；`delta.reasoning_content` 与 `delta.content` 分开；最终 chunk 带 `usage`；`stream_options.chunk_include_usage=true` 支持逐块累计 usage |
| 用量明细 | `usage.prompt_tokens_details.cached_tokens`、`usage.completion_tokens_details.reasoning_tokens` |
| 结构化输出 | `response_format.type` 仅 `text` / `json_object`（GLM-5.3 文档未声明 `json_schema`） |
| 停止词 | `stop` 为字符串数组，最多 4 个 |
| 协议 | Chat Completions（`/api/paas/v4`）、Responses（`/api/v1`）、Anthropic Messages（`/api/anthropic`） |
| 错误结构 | `{"error": {"code": "...", "message": "..."}}` |

## 快速开始

要求 Python ≥ 3.10。无需安装依赖：

```bash
cd glm53-vendor-verifier

# 1) 无需 API Key，先用内置 mock 预览完整流程
python3 verify.py --demo official --preset quick
python3 verify.py --demo relay --preset standard        # 故意作恶的中转 mock，演示检出效果

# 2) 检测真实端点
python3 verify.py \
  --base-url https://relay.example.com/v1 \
  --api-key sk-xxx \
  --model glm-5.3 \
  --preset standard \
  --json-report report.json \
  --markdown-report report.md

# 3) 可选：配置官方对照基线（Token 计量比值、缓存对照、确定性用例对照）
python3 verify.py \
  --base-url https://relay.example.com/v1 --api-key sk-xxx \
  --baseline-base-url https://open.bigmodel.cn/api/paas/v4 --baseline-api-key sk-yyy \
  --preset standard
```

也可以通过 `pip install -e .` 安装命令 `glm53-verify` / `glm53-verify-params`（安装需要本地已有 setuptools，离线环境直接用根目录脚本即可）。

### 独立参数预检（对应 KVV `verify_params.py`）

```bash
python3 verify_params.py --model glm-5.3 \
  --base-url https://relay.example.com/v1 --api-key sk-xxx

python3 verify_params.py --demo official       # 演示：全部通过
python3 verify_params.py --demo relay          # 演示：检出大量未拒绝的非法参数
```

`verify_params.py` 只运行 `params` 分组的 accept / reject 用例，输出风格与 KVV `verify_params.py` 类似，退出码 0 表示全部通过。

### 环境变量

复制 `.env.example` 为 `.env`（`.env` 会被自动加载，不覆盖已有环境变量）：

| 变量 | 说明 |
| --- | --- |
| `GLM53_BASE_URL` | 目标 Base URL，默认 `https://open.bigmodel.cn/api/paas/v4` |
| `GLM53_API_KEY` | 目标 API Key（也兼容 `ZAI_API_KEY` / `ZHIPUAI_API_KEY`） |
| `GLM53_MODEL` | 模型名，默认 `glm-5.3` |
| `GLM53_BASELINE_BASE_URL` | 官方对照基线 Base URL（可选） |
| `GLM53_BASELINE_API_KEY` | 官方对照基线 API Key（可选，默认复用 `GLM53_API_KEY`） |
| `GLM53_BASELINE_MODEL` | 官方对照基线模型名（可选，默认同 `GLM53_MODEL`） |

## 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--base-url` | `$GLM53_BASE_URL` 或智谱官方 | 目标 API Base URL（支持 `mock://official` / `mock://relay`） |
| `--api-key` | `$GLM53_API_KEY` 等 | 目标 API Key |
| `--model` | `glm-5.3` | 目标模型名 |
| `--preset` | `standard` | `quick` / `params` / `contract` / `standard` / `full` / `benchmark` |
| `--only` | — | 只运行逗号分隔的用例 ID / ID 前缀 / 分组名，如 `params.thinking,quality` |
| `--skip` | — | 跳过逗号分隔的用例 / 分组 |
| `--baseline-base-url` / `--baseline-api-key` / `--baseline-model` | — | 官方对照基线（可选） |
| `--responses-url` / `--anthropic-url` | 自动推导 | 覆盖协议端点 URL |
| `--demo official\|relay` | — | 使用内置 mock（不访问网络） |
| `--seed` | 随机 | 随机种子（影响随机题目与部分探测值） |
| `--timeout` | `300` | 单次请求超时秒数 |
| `--retries` | `2` | 429 / 5xx / 网络错误重试次数 |
| `--pace` | `0` | 相邻请求最小间隔秒数 |
| `--cache-wait` | `3.0` | 缓存首次写入后的等待秒数（官方缓存异步生效） |
| `--cache-prefix-tokens` | `9000` | 缓存检查长前缀目标 token 数（官方建议 > 8K） |
| `--long-context-tokens` | `32000` | 长上下文检查目标 token 数；可设为 `1000000` 验证 1M 窗口（费用较高） |
| `--strict-protocols` | 关闭 | 协议端点不存在时判失败（默认跳过） |
| `--strict` | 关闭 | 警告也视为失败（影响退出码） |
| `--json-report` / `--json` | — | 导出 JSON 报告路径 |
| `--markdown-report` / `--markdown` | — | 导出 Markdown 报告路径 |
| `--list` | — | 列出全部用例（带 `*` 为 quick 预设包含的用例） |
| `--quiet` | 关闭 | 不逐条打印进度 |
| `--version` | — | 打印版本号 |

退出码：`0` 无失败（`--strict` 时也不允许警告）；`1` 存在失败/错误用例；`2` 配置或参数错误。

## 预设

| 预设 | 分组 | 说明 |
| --- | --- | --- |
| `quick` | 12 个精选用例 | 低消耗冒烟检查：参数契约、思考、工具、JSON、流式、身份、算术 |
| `params` | `params` | 只做参数与思考契约预检（同 `verify_params.py`） |
| `contract` | `params` + `features` + `stream` | 完整 API 契约与 GLM-5.3 专项能力 |
| `standard`（默认） | `contract` + `cache` + `metering` + `identity` + `quality` | 供应商验收主流程 |
| `full` | `standard` + `longcontext` + `protocols` | 全量检查（含长上下文与三协议） |
| `benchmark` | `quality` + `identity` + `longcontext` | 轻量能力评估（不测接口契约） |

## 检测项

### 1. `params` 参数与思考契约（KVV `tests/params/` 对应）

- `params.request.baseline`：最小合法请求（`thinking=enabled`, `reasoning_effort=low`）结构完整
- 合法值接受：`temperature=1.0`、`top_p=0.95`、`do_sample=false`、`thinking.type=enabled`、`reasoning_effort=low/high/max`
- 非法值拒绝（HTTP 400）：
  - `temperature=1.5` / `-0.1`；`top_p=1.5` / `0`
  - **`thinking.type=disabled`**（GLM-5.3 强制思考，必须拒绝）
  - `thinking.type="adaptive"`（非法枚举）
  - **`reasoning_effort` = `medium` / `xhigh` / `none` / `minimal` / `ultra`**（GLM-5.3 仅支持 low/high/max）
  - `max_tokens=0` / `-1` / `131073`
  - 未知模型 `glm-5.3-unknown-probe`（400/404，防止任意模型名透传替换）
- 兼容性探测（警告级，不硬判失败）：`stop` 超过 4 项、`n` / `presence_penalty` / `frequency_penalty` / `max_completion_tokens` 是否被接受、过短 `request_id`

### 2. `features` GLM-5.3 专项能力（KVV `tests/k3_features/` 对应）

- `reasoning_content` 非空返回；`usage.completion_tokens_details.reasoning_tokens` 上报
- `reasoning_effort` 三档均返回思考内容，`max` 档思考量应高于 `low`
- 保留式 / 交错式思考：`thinking.clear_thinking=false` 多轮回传历史 `reasoning_content` 并正确回忆编号
- 工具调用：`tool_choice=auto` 返回结构化 `tool_calls`，参数符合 JSON Schema 且城市/单位正确
- 流式工具调用：`tool_stream=true` + `stream=true` 时按 chunk 返回并重组 `tool_calls`
- 工具闭环 + 交错思考：第 2 轮回传 `reasoning_content` 与 `role=tool` 结果，最终回答包含工具结果编号
- 畸形 / 越界工具定义拒绝：非法字符工具名、65 字符工具名、缺少 `function.name`、缺少 `function` 均应 400；64 字符工具名应被接受；超过 128 个工具（警告级）
- `tool_choice` 仅 `auto` 兼容性探测：`required` / `none` 若被接受记为警告
- `response_format={"type":"json_object"}` 返回合法且符合期望结构的 JSON；非法 `type` 应 400；`json_schema` 探测（GLM-5.3 未声明，官方拒绝为合规，接受则警告，接受但不执行 schema 则失败）
- `stop` 停止序列生效（停止符之后内容被截断）
- `max_tokens=16` 输出预算生效：`finish_reason=length`，`completion_tokens <= 16`

### 3. `stream` 流式与接口契约

- `stream.sse.format`：SSE chunk 结构、`delta`、`finish_reason` 枚举（`stop/length/tool_calls/sensitive/network_error/model_context_window_exceeded`）、`data: [DONE]`、`id`/`model`
- `stream.reasoning_then_content`：流式 `reasoning_content` 增量存在且先于 `content`
- `stream.usage.final`：最终 chunk 顶层 `usage` 完整，`total = prompt + completion`（仅出现在 `choices[].usage` 时警告）
- `stream.usage.details`：`cached_tokens`、`reasoning_tokens` 明细
- `stream.chunk_include_usage`：`stream_options.chunk_include_usage=true` 逐块返回累计 usage（仅最终块时警告，回退则失败）
- `rest.response.shape` / `rest.usage.nonstream`：非流式响应结构与 usage 完整性

### 4. `cache` 上下文缓存

- `cache.implicit_hit`：约 9K token 长系统前缀预热后，换用户问题再次请求，`prompt_tokens_details.cached_tokens > 0`（可等待并重试一次；配置基线时与官方对照，官方命中而中转未命中 → 最高 C）
- `cache.prompt_tokens_stable`：命中缓存前后 `prompt_tokens` 应基本不变（大幅缩小 → 疑似只上报未缓存部分）
- `cache.prefix_sensitivity`：全新随机前缀不应报告大额 `cached_tokens`（防止伪造缓存命中）
- `cache.stream_hit`：流式请求的最终 usage 正确上报缓存命中

### 5. `metering` Token 计量

- `metering.repeat_stable`：两次相同请求 `prompt_tokens` 一致（>5% 警告，>20% 失败并降级 C）
- `metering.length_scaling`：附加约 500 / 1500 token 填充后 `prompt_tokens` 单调增长且增量成比例
- `metering.baseline_ratio`：配置官方基线后对比三次请求的 `vendor/official prompt_tokens` 比值，应在 0.9~1.1（超 0.85~1.15 失败并降级 C）

### 6. `identity` 身份特征

- `identity.response_model`：响应 `model` 字段应指向 `glm-5.3` / 含 `glm`
- `identity.request_id`：响应顶层 `request_id` 字段与回显
- `identity.self_report`：模型自述应指向智谱 / GLM；若指向其他厂商且未提及 GLM/智谱 → 失败并**降级到 D**
- `identity.error_envelope`：错误响应是否为智谱 `error.code + error.message` 结构（OpenAI 风格记警告作为网关指纹）

### 7. `quality` 能力质量（绝对判定，随机生成）

- `quality.math.arithmetic`：三道随机加减乘（结果为 3 个逗号分隔数字）
- `quality.counting.exact`：随机字符串中目标字母精确计数
- `quality.logic.order`：随机身高比较关系（传递推理）求最高者
- `quality.instruction.exact`：system 指令要求精确输出随机令牌
- `quality.code.output`：预测一段随机输入 Python 代码的输出
- `quality.multiturn.recall`：多轮会话记忆随机编号
- `quality.baseline_agreement`（可选）：与官方基线在确定性用例上对照，官方通过而中转未通过 → 失败

### 8. `longcontext` 长上下文

- `longcontext.needle_retrieval`：生成目标 token 数的随机长文档，在 15% / 50% / 85% 深度插入 3 个随机校验码（`LC-XXXXXX`），要求按顺序找回。`finish_reason=model_context_window_exceeded` 或校验码缺失时失败（若上报 `prompt_tokens` 接近完整输入 → 降级 C；若只上报远低于目标的 token 数则不额外降级）

### 9. `protocols` 协议兼容

- `protocols.responses.basic`：`POST /api/v1/responses`，校验 `object=response`、`status=completed`、`output` 文本、`usage.input_tokens/output_tokens`
- `protocols.responses.stream`：SSE 事件含 `response.output_text.delta` 与 `response.completed`；不要求 `[DONE]`（智谱文档明确不发送）
- `protocols.messages.basic`：Anthropic Messages 兼容端点（`x-api-key`），校验 `type=message`、`content[]` 文本块、`usage.input_tokens/output_tokens`
- `protocols.messages.stream`：含 `message_start` / `content_block_delta` / `message_stop` 事件
- 端点返回 404/405/501 时默认标记为**跳过**；加 `--strict-protocols` 则判失败

## 与 Kimi-Vendor-Verifier 的对应关系

| KVV 组件 | 本工具对应 | 说明 |
| --- | --- | --- |
| `verify_params.py` | `verify_params.py` / `params` 分组 | GLM-5.3 没有“固定 temperature/top_p”要求，改为校验范围约束、强制思考、effort 枚举、模型名白名单等 |
| `tests/params/` | `checks/params.py` | 另加 `thinking.type=disabled` 必须拒绝、`reasoning_effort` 非法值必须拒绝 |
| `tests/k3_features/`（thinking_effort / dynamic_tools / tool_choice / response_format / stop / tokenization_groundtruth） | `checks/features.py` | 对应 `reasoning_effort` 三档、保留式思考、工具调用 + `tool_stream` + 工具闭环、`json_object` / `json_schema` 探测、`stop`、`max_tokens` 预算 |
| `tests/toolcall_reject_cases/` | `features.tool.*_rejected` | 缺少 `function.name` / `function`、非法字符工具名、超长工具名均应 400 |
| `tests/tool_call_json_schema/` | `features.tool.auto_call` / `tool.stream` | 使用内置轻量 JSON Schema 校验器校验 `function.arguments`（不依赖 `jsonschema`） |
| `tests/prompt_tokens/` | `metering.*` | 无公开 GLM tokenizer 期望常量，改为自洽性（重复稳定、长度缩放）+ 可选官方基线对照 |
| 官方 benchmark（OCRBench / MMMU / BEAM / DeepSWE / ToolCall bench） | `quality` + `longcontext` | GLM-5.3 仅文本，不含视觉 benchmark；提供随机化确定性能力用例与长上下文校验码，且可配置官方基线对照 |
| `kimi_model.py` / inspect-ai 集成 | `glm53_verifier/client.py` | 零依赖 HTTP/SSE 客户端，直接覆盖 Chat Completions、Responses、Anthropic Messages 三种协议 |

## 评分与降级规则

维度权重：

| 维度 | 权重 |
| --- | ---: |
| 参数与思考契约 | 15% |
| GLM-5.3 专项能力 | 20% |
| 流式与接口契约 | 10% |
| 上下文缓存 | 10% |
| Token 计量 | 10% |
| 身份特征 | 5% |
| 能力质量 | 20% |
| 长上下文 | 5% |
| 协议兼容 | 5% |

- 通过 = 1 分，警告 = 0.5 分，失败/错误 = 0 分；跳过不计入得分，未执行任何用例的维度从总分权重中剔除并重新归一化。
- 等级：A ≥ 90；B ≥ 80；C ≥ 65；D < 65。
- 降级规则（最终等级不超过以下上限）：
  - 任一 `params` 用例失败 → 最高 **C**
  - 接受 `thinking.type=disabled` / 非法 `reasoning_effort` / 未知模型名 / 范围外参数 → 最高 **C**
  - `response.model` 字段明显不是 GLM → 最高 **C**
  - 模型自述指向其他厂商 → 最高 **D**（疑似模型替换）
  - 相同请求 `prompt_tokens` 偏差 > 20%，或缓存命中后 `prompt_tokens` 变化 > 20% → 最高 **C**
  - 官方基线缓存命中而中转未命中 → 最高 **C**
  - 与官方基线 `prompt_tokens` 比值超出 0.85~1.15 → 最高 **C**
  - 长上下文校验码未找回且仍按完整输入上报 token → 最高 **C**
  - 失败/错误用例占比 ≥ 30% → 最高 **C**；≥ 50% → 最高 **D**

## 内置 Mock

`--demo official` / `--base-url mock://official` 启动本地 `127.0.0.1` 临时服务（实现 Chat Completions、Responses、Anthropic Messages），行为贴近 GLM-5.3 文档，预期得分 100 / A（未配置基线时两个基线用例跳过）。

`--demo relay` / `--base-url mock://relay` 是故意作恶的中转：

- 接受 `thinking.type=disabled`、非法 `reasoning_effort`、越界 `temperature` / `top_p`、未知模型名、非法 `response_format`、畸形工具定义
- 不上报 `completion_tokens_details.reasoning_tokens`，`cached_tokens` 恒为 0
- `prompt_tokens` 在 0.5x / 0.75x 之间抖动，与官方基线严重不符
- 使用 OpenAI 风格错误结构
- 自述为 “DeepSeek-V3”，算术 / 计数 / 逻辑 / 代码 / 多轮答案故意出错

预期得分约 38.5 / D，可用于演示检出能力与回归测试。

## 局限

- 基于公开文档与统计推断，**不能证明**端点链路直连官方，也不能发现“只在特定时间/提示词下降级”的作弊方式，建议不同时间复测。
- 参数边界（如 `stop` maxItems=4、`request_id` minLength=6、超过 128 个工具、未文档化 OpenAI 参数）以兼容性探测方式处理：官方实现可能忽略而非 400，因此这些用例接受时只记警告，不硬判失败。
- `json_schema` 输出与部分 Responses / Anthropic 参数未在 GLM-5.3 文档中声明：`json_schema` 以探测方式处理（拒绝合规，接受为警告，接受但不执行 schema 为失败）。
- 不同供应商的 GLM tokenizer / chat template 可能略有差异，`metering.baseline_ratio` 允许 ±10%（最宽 ±15%）；无官方基线时仅做自洽性检查，无法量化真实 token 偏差。
- 上下文缓存受账户配额、缓存时间窗口与网关透传影响；一次未命中不代表永久不支持，工具已内置等待与一次重试，仍建议间隔复测。
- 长上下文默认 32K token，设置 `--long-context-tokens 1000000` 可验证 1M 窗口，但请求体约 3.6 MB、费用较高。
- 质量用例为随机化确定性题目（非完整官方 benchmark），适合快速判断模型是否明显降级或被替换；如需论文级精度请结合官方 benchmark 数据。

## 目录结构

```text
glm53-vendor-verifier/
├── verify.py                     # 主 CLI 入口
├── verify_params.py              # 独立参数约束验证（KVV verify_params.py 对应）
├── glm53_verifier/
│   ├── client.py                 # 零依赖 HTTP / SSE 客户端（Chat/Responses/Anthropic）
│   ├── checks/
│   │   ├── base.py               # CheckContext / Outcome / CheckSpec
│   │   ├── params.py             # 参数与思考契约
│   │   ├── features.py           # GLM-5.3 专项能力
│   │   ├── stream.py             # SSE / REST 契约
│   │   ├── cache.py              # 隐式上下文缓存
│   │   ├── metering.py           # Token 计量
│   │   ├── identity.py           # 模型身份 / 错误结构
│   │   ├── quality.py            # 随机化能力断言
│   │   ├── longcontext.py        # 长上下文校验码
│   │   └── protocols.py          # Responses / Anthropic Messages
│   ├── mock.py                   # mock://official / mock://relay
│   ├── schema.py                 # 轻量 JSON Schema 校验器
│   ├── scoring.py                # 评分、等级与降级规则
│   ├── report.py                 # Markdown / JSON 报告
│   ├── runner.py                 # 顺序执行与异常捕获
│   ├── cli.py / param_cli.py     # 命令行实现
│   └── util.py
├── tests/                        # unittest（内置 mock 端到端 + 单元测试）
├── pyproject.toml
├── .env.example
└── README.md
```

## 自测

```bash
python3 -m unittest discover -s tests -v
```

测试全部基于本地 mock，不访问外网，约数秒完成（包含官方 mock 全量 75 项与作恶 relay mock 检出断言）。

## License

MIT
