# 第 2 章：Agent Looping 与模型适配层

本章沿着一条真实调用链解释：用户输入如何变成一次或多次模型请求，Responses API 与 Chat Completions API 怎样被统一，模型输出又如何推动工具执行和回合结束。这里不把“模型客户端”当成黑盒，而是说明它与 AgentLoop 的明确边界。

## 2.1 先建立四层心智模型

Agent harness 的模型调用分成四层：

```mermaid
flowchart LR
    L[AgentLoop<br/>决定为什么调用] --> D[ModelRequest / ModelResponse<br/>领域对象]
    D --> A[OpenAIModelClient<br/>协议适配]
    A --> P[Responses 或 Chat Completions<br/>供应商接口]
    P --> A
    A --> C[统一流事件]
    C --> L
```

四层职责不能混在一起：

| 层 | 负责 | 不负责 |
|---|---|---|
| AgentLoop | 组装上下文、判断继续或结束、执行工具、重试和降级 | 拼供应商专用 HTTP 结构 |
| 领域对象 | 定义统一请求、统一响应、工具调用和 token 用量 | 网络连接与业务决策 |
| 模型适配器 | 把两种 API 翻译成同一种流事件 | 判断任务是否完成、决定工具能否执行 |
| 供应商 API | 生成文本、推理内容和工具调用 | Session 持久化与权限审批 |

如果 Loop 直接依赖某家 SDK 的 chunk 类型，切换 API 模式时，工具解析、流式展示、终止判断和测试都要重写。当前设计用一层稳定领域协议隔离这种变化。

## 2.2 turn、step、tool call 的准确含义

- **turn**：一次用户任务的完整运行周期。它从 `turn.started` 开始，以 completed、incomplete、interrupted 或 failed 之一结束。
- **step**：一次模型采样，加上该采样产生的全部工具调用及其结果闭环。
- **tool call**：模型输出的一条结构化 `function_call`。同一步可有多条。

```text
Session：一次会话，包含多个 turn
└─ Turn：一次用户任务的完成，包含多个 step
   ├─ Step 1：一个执行步骤，模型返回 read_file → 写回读取结果
   ├─ Step 2：一个执行步骤，模型返回 apply_patch、search → 并发执行并保序写回
   └─ Step 3：一个执行步骤，模型不再调用工具 → 返回最终答复
```

PyHarness 因而是交错式 ReAct，而不是先生成完整计划再照表执行的 Plan-and-Execute。模型每一步只决定下一组动作，执行结果会成为下一步的新证据。

## 2.3 统一模型请求 ModelRequest

AgentLoop 不构造某个 API 的参数字典，而是生成 `ModelRequest`：

| 字段 | 内容 | 来源 |
|---|---|---|
| `model` | 当前模型标识 | `SessionConfig.model` |
| `instructions` | Agent 身份、模型 profile、权限规范和运行时权限元数据 | 提示词装配器 |
| `history` | runtime context 与规范化后的当前模型 Surface | `_model_history()` |
| `tools` | 本 step 冻结的工具 schema 列表 | ToolRegistry 的 model view |
| `parallel_tool_calls` | 是否允许模型一次返回多调用 | 默认 true；专项任务可关闭 |

这里的 `history` 不是事件日志。它只包含当前投影后、规范化后、允许模型看见的项；压缩前的旧表层、审计事件、turn 状态等不会自动进入请求。

## 2.4 每个 step 怎样构造真实请求

每一步按固定顺序执行：

```mermaid
flowchart TD
    A[读取安全边界上的 steering] --> B[检查取消]
    B --> C[装配 effective instructions]
    C --> D[冻结工具 model view]
    D --> E[记录 request.header]
    E --> F[拼 runtime context + Session Surface]
    F --> G[物化本地图片]
    G --> H{完整信封超过阈值?}
    H -->|是| I[压缩后重建]
    H -->|否| J[生成 ModelRequest]
    I --> J
    J --> K[记录 step.started]
    K --> L[调用模型适配器]
```

几个顺序细节很重要：

1. 工具列表先冻结，模型看见的工具集合与稍后允许派发的集合是同一版本。
2. `request.header` 在采样前记录；相同内容不会重复落盘。
3. 压缩判断估算完整信封，而不是只计算聊天历史；系统提示词、工具 schema、运行时上下文和图片都占窗口。
4. `step.started` 保存本步使用的请求头序号与 Surface 来源序号，因此以后能追溯“模型究竟看了哪一版上下文”。

## 2.5 模型 Surface 怎样进入请求

`_model_history()` 的逻辑是：

```text
最近 request.header.runtime_context
+ Session.context.model_input()
→ normalize_history
→ materialize_local_images
→ ModelRequest.history
```

runtime context 每次请求都放在 Surface 前面，但不追加进长期聊天历史。这样环境、项目指令、Skill 清单和记忆提示可以随 turn 更新，而不会在每一步重复永久写入消息列表。

Session Surface 会先经过 `normalize_history`。它要维护函数调用与函数结果的合法配对，避免把悬空或结构不合法的历史直接交给模型端点。

## 2.6 本地图片为何分“持久化形态”和“请求形态”

图片进入 Session 时只保存稳定描述：相对路径、MIME、字节数、SHA-256 和 detail，不保存 Base64。真正采样前才读取文件并转成 `input_image` 数据 URL。

```text
事件流中的 local_image
  path + size + sha256 + media_type
          │ 每次请求前重新校验
          ▼
临时 ModelRequest 中的 input_image
  data:image/png;base64,...
```

这样做解决三类问题：

- Base64 不会让 `.session.jsonl` 膨胀数倍；
- 恢复后能检测图片是否被替换；
- 路径必须留在 workspace，且扩展名、文件头、大小和摘要都必须匹配。

模型明确不支持图片时，附件会变成一条明确文本说明。模型能力未知时允许真实探测；若供应商以 400、404、415、422 或图像相关错误拒绝，请求会被统一转换成 `VisionUnsupportedError`，写入 guard 消息后以纯文本历史重试一次，模型不得猜图。

## 2.7 ModelClient 的最小协议

AgentLoop 只要求客户端实现一个能力：

```text
stream(ModelRequest) -> 异步产生统一事件
```

统一流事件只有三类核心形状：

| 事件 | 主要字段 | 用途 |
|---|---|---|
| `delta` | `kind`、`delta` | 实时展示文本或推理增量 |
| `item.started` / `item.completed` | `item` | 形成完整消息项或函数调用项 |
| `completed` | `response_id`、`end_turn`、`usage` | 结束本次采样 |

这使 FakeModelClient 与真实 OpenAIModelClient 对 Loop 来说完全同形。离线测试不需要启动网络，也能验证多步、工具和终止行为。

## 2.8 Responses API 适配路径

Responses 模式直接映射统一领域结构：

```text
ModelRequest.model              → model
ModelRequest.instructions       → instructions
ModelRequest.history            → input
ModelRequest.tools              → tools
parallel_tool_calls             → parallel_tool_calls
stream=True                     → 流式响应
```

供应商事件再被归一化：

| Responses 事件 | PyHarness 事件 |
|---|---|
| `response.output_text.delta` | output text `delta` |
| `response.reasoning_text.delta` | reasoning `delta` |
| `response.reasoning_summary_text.delta` | reasoning summary `delta` |
| `response.output_item.added` | `item.started` |
| `response.output_item.done` | `item.completed` |
| `response.completed` | `completed` |
| `response.incomplete` | `completed(end_turn=false)` |
| `response.failed` / `error` | 抛出异常 |

Responses 原生 item 会尽量原样保留，因此 assistant message、function_call、推理内容等可直接进入统一历史。

## 2.9 Chat Completions 适配路径

Chat Completions 不接受 Responses 风格 history，所以适配器必须先转换消息：

| Responses 风格输入 | Chat Completions 形态 |
|---|---|
| `instructions` | 首条 `system` message |
| user/system message | 同角色 message |
| developer message | `system` message |
| assistant message | assistant message，可保留 `reasoning_content` |
| 连续 `function_call` items | 合并进一条 assistant 的 `tool_calls` |
| `function_call_output` | role=`tool`，带 `tool_call_id` |
| `input_image` | user content 中的 `image_url` |

工具 schema 也从 Responses 风格：

```text
{name, description, parameters}
```

转为 Chat 风格：

```text
{type: function, function: {name, description, parameters}}
```

流式返回时，文本片段被累积为 assistant message；`reasoning_content`、`reasoning`、`thinking_content` 三种兼容字段统一收集；分散在多个 chunk 中的工具名称、call id 和 arguments 按 index 拼接，最终生成标准 `function_call` item。

Chat Completions 只有在 `finish_reason == length` 时明确产生 `end_turn=false`；正常结束得到 `None`。`None` 表示端点没有显式提供该字段，不等于 false。

## 2.10 collect_response 怎样聚合流

`collect_response` 一边把每个事件交给 UI/EventBus，一边形成 `ModelResponse`：

- output text delta 拼成 `output_text`；
- 每个 `item.completed` 追加到 `items`；
- completed 更新 response id、token usage 和 end_turn；
- 如果端点没有文本 delta，再从 assistant message 的 `output_text` 内容块回收文字。

最终统一响应包含：

| 字段 | 含义 |
|---|---|
| `items` | 可写入 Session 的完整模型输出项 |
| `output_text` | 便于 CLI 展示和 turn 最终输出的拼接文本 |
| `response_id` | 供应商响应标识 |
| `usage` | input/output/total tokens |
| `end_turn` | true、false 或 unknown |

## 2.11 工具调用解析为何不直接崩溃

`ModelResponse.tool_calls` 扫描 `items` 中的 `function_call`，把 arguments JSON 解成字典。若参数不是合法 JSON、不是对象或工具名为空，它不会让整个回合立即异常，而是形成带 `parse_error` 的 ToolCall。

工具管线随后把它转换成结构化失败结果，再交回模型修正。这样“模型生成了一次坏参数”是可恢复的业务错误，不会被误当成 Harness 崩溃。

call id 的优先级是 `call_id → id → call_<index>`，确保每个输出都能与工具结果配对。

## 2.12 模型输出写回与工具闭环

采样成功后：

```mermaid
flowchart TD
    R[ModelResponse] --> H[assistant.output 写入全部 items]
    H --> Q{有 function_call?}
    Q -->|有| X[并发执行工具]
    X --> O[按原 calls 顺序生成 function_call_output]
    O --> P[tool.results 落盘]
    P --> S[step.completed]
    S --> N[下一个 step]
    Q -->|无| E[检查终止条件]
```

模型输出必须先落盘，工具才允许执行。若工具有不可逆副作用，checkpoint 又会确认此前 canonical event 已经持久化。这样崩溃后至少知道模型发起过什么调用。

同一步多个工具用并发任务执行，但 `asyncio.gather` 的结果顺序仍与输入 calls 顺序一致。随后 `zip(calls, results)` 生成对应结果，不能按工具完成时间乱序，否则 call id 与结果语义会错配。

## 2.13 一个 turn 何时真正结束

“没有工具调用”只是必要条件，不是唯一条件。该 step 还要依次通过三道检查：

1. `commentary_only` 必须为 false。所有 assistant message 都标记 `phase=commentary` 时继续采样。
2. `end_turn` 不能明确为 false。注意 `None` 表示未知，允许进入下一项判断。
3. steering 队列必须为空。未处理的用户插话不能被最终答复越过。

全部满足时，以本 step 的 `output_text` 完成 turn。若模型只返回空文字且没有工具，当前实现仍可能结束为空答复；模型 profile 和 guard 用于降低这种情况，但 Harness 没有虚构一个“任务完成字段”。

```mermaid
flowchart TD
    A[无工具调用] --> B{commentary_only?}
    B -->|是| N[继续下一step]
    B -->|否| C{end_turn is False?}
    C -->|是| N
    C -->|否| D{有待处理steering?}
    D -->|是| N
    D -->|否| E[turn.completed]
```

## 2.14 steering 为什么只能在安全边界插入

回合运行中收到的新输入先进入 `asyncio.Queue`，不会立刻追加消息。Loop 只在“上一批工具结果已经全部写回”后排空队列。

错误顺序：

```text
assistant function_call
user steering          ← 插进调用与结果之间
function_call_output
```

正确顺序：

```text
assistant function_call
function_call_output
user steering
下一次模型采样
```

多条 steering 在安全边界依次写成 `steering.message`。它们位于当前 Surface 尾部，而不是插回某条旧消息之后。

## 2.15 模型错误的三层处理

### 普通瞬时错误

按 `model_retries` 使用指数退避重试。重试异常会保留原类型，不包成丢失状态码的 RetryError。

### 上下文溢出

溢出不会进行无意义的普通重试。Loop 写 `step.retrying(reason=context_overflow)`，执行一次压缩，确认输入确实缩小后重建 ModelRequest，再重试一次。

### 视觉不支持

缓存模型为 text-only，写入 vision guard，把图片降级成文本说明，再以同一 turn 重试。它与网络错误、上下文溢出分开处理。

## 2.16 max_steps、取消与异常终态

- 循环用完 `max_steps`：`turn.incomplete`，保留最近非空文本和说明。
- 用户中断：协作式 cancel event 与 task cancellation 同时工作，最终写 `turn.interrupted`。
- 未处理异常：写 `turn.failed`，保留错误字符串和已有输出。
- 正常结束：写 token usage 与 `turn.completed`。

无论终态是什么，turn 都应有明确封口；若进程在封口前被杀，下一次可写恢复会补 `turn.interrupted`。

## 2.17 模型配置与能力探测

模型连接来自 `.env` 与进程环境：

| 变量 | 含义 | 默认/兼容 |
|---|---|---|
| `OPENAI_API_KEY` | API Key | 兼容 `OPENAI_APIKEY` |
| `OPENAI_BASE_URL` | OpenAI 兼容根地址 | 兼容 `OPENAI_URL`；自动去掉 `/chat/completions`、`/responses` |
| `OPENAI_MODEL` | 非交互启动的推荐模型 | 交互模式仍从服务端列表选择 |
| `PYHARNESS_API_MODE` | `responses` 或 `chat_completions` | 默认 chat_completions |
| `PYHARNESS_VISION` | `auto/on/off` | 会被 ModelSettings 解析校验；当前 CLI 创建 Session 时固定传 auto，因此不能覆盖本次 Session 的实际模式 |
| `PYHARNESS_VISION_MODELS` | 逗号分隔 glob | 显式声明支持视觉 |
| `PYHARNESS_TEXT_ONLY_MODELS` | 逗号分隔 glob | 显式声明纯文本 |

视觉 auto 的判断顺序是：配置 glob → 模型目录声明 → 已缓存探测结果 → 名称启发式 → unknown。unknown 不会武断拒绝，而是允许端点回答。

模型列表支持分页，最多读取 100 页，按 id 去重并进行不区分大小写排序；空列表是启动错误。

## 2.18 完整 Loop 伪代码

```text
acquire session lock
start turn and append user message
build runtime context

for step in 1..max_steps:
    drain steering only if previous tool batch is closed
    check cancellation
    instructions = assemble instructions
    tool_view = freeze visible tools
    record request header if changed
    history = runtime_context + normalized current surface
    materialize images for this request only
    compact if full request reaches pressure threshold
    record step started with exact surface coordinates
    response = sample with retry, overflow recovery, vision fallback
    append assistant items

    if response has tool calls:
        execute concurrently under tool pipeline
        append outputs in original call order
        record step completed
        continue

    record step completed
    if commentary-only or explicit not-ended or pending steering:
        continue
    finish turn completed
    return

finish turn incomplete
```

## 2.19 阅读源码的推荐顺序

1. `src/model/responses.py`：先认识领域对象。
2. `src/model/client.py`：看两种 API 怎样归一化。
3. `src/model/images.py`：理解图片的双形态。
4. `src/agent/loop.py`：跟踪 `_run_turn`、采样包装和终止判断。
5. `src/agent/context.py` 与 `src/context/normalize.py`：理解模型 Surface。
6. `src/agent/session.py`：确认每个关键状态怎样落成事件。

## 2.20 本章结论

模型适配层解决“不同 API 怎样说同一种语言”，AgentLoop 解决“下一步该做什么”。Loop 永远面对统一 ModelRequest、ModelResponse 和流事件；Responses 与 Chat Completions 的结构差异、推理字段差异、工具 chunk 拼接和图片格式转换都被限制在适配器内部。正是这条边界，使工具系统、事件溯源、测试与终止逻辑不需要随供应商协议一起变化。
