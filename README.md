# MiniLLM-Engine

从 0 手写的大语言模型推理引擎（学习项目，持续开发中）。

目标是吃透 vLLM 的两项核心设计——**PagedAttention（分页 KV 缓存）** 与 **Continuous Batching（连续批处理）**，最终做出一个能同时服务多个请求、并对外暴露 OpenAI 兼容接口的小推理引擎。

当前进度：**单请求端到端生成、流式输出（SSE）、OpenAI 兼容 HTTP 服务都已跑通**；**批策略已抽象成可插拔的 `Batching` 接口**，静态批处理与连续批处理各有一份实现；**分页 KV 存储（`PagedKVCache`）与手写 attention（`PagedAttention`）刚刚落地，但还是一条独立支路，没有接进 `Engine`**。decode 组合批所需的 `merge_batch_kv_cache` 仍未实现，这是当前整条批处理链路的断点。

## 架构

```
        OpenAI SDK / curl
              │  POST /v1/chat/completions
              ▼
      server/api.py  ──▶ Detokenizer（增量解码，流式输出）
              │
              ▼
           Engine ──▶ Batching（抽象接口）
              │            ├─ StaticBatching
              │            └─ ContinuousBatching
              │  add_request / step / generate / generate_stream
              │  prepare_batch_inputs / get_last_token_logits
              │  prepare_decode_attention_mask / prepare_decode_position_ids
              ▼
        Scheduler ──▶ BlockManager（物理块分配）
         │     │            │
         │     └────────────┴──▶ BlockTable（请求 → 物理块）
         ▼
    ModelRunner（prefill / decode 批前向）◀──▶ HF past_key_values（当前唯一在用的 KV 路径）
         │
         ▼
      Sampler（greedy / random / top-k / top-p）

  独立支路（代码已写完，尚未接入 Engine）：
        KVCache（分页存储 + 有效位图）
              ▲
        PagedKVCache（块级读写 / 增量分配）
              ▲
        PagedAttention（手写 MHA / MQA / GQA attention）
```

数据流：`Engine.add_request` 先 tokenize 得到 `prompt_token_ids` 与 `attention_mask`，封装成 `Request` 交给 `Scheduler` 排队。`Engine.step` 不再自己调 `Scheduler.schedule()`，而是先向注入的 `Batching` 实现要一批请求（`self.batching.batch_schedule()`）：

- **连续批处理（`ContinuousBatching`）**：先筛掉上一批里已不在运行队列的请求，保住仍在跑的；算出空位 `batch_size - len(current_batch)` 交给 `scheduler.schedule(free_size)` 补新请求；再把运行队列里尚未入批的请求填进剩余空位。一个请求跑完后，同一 step 里空出的位置马上能被新请求接手。
- **静态批处理（`StaticBatching`）**：只要当前批里还有 RUNNING 的请求就原样返回，整批跑完才重新组批——用来做对照。

拿到这一批后，`step` 按 `is_prefill` 拆成两组：

- **prefill 组**：`prepare_batch_inputs` 按批内最长 prompt 补齐后堆成 `[batch, seq]`，一次前向拿到整批 logits，用 `attention_mask.sum(-1) - 1` 取出每个请求最后一个有效位置的 logits；再从 `outputs.past_key_values` 里按 `valid_len` 裁掉 padding 部分，逐请求存进 `Engine.kv_cache`。
- **decode 组**：`get_input_ids` 取每个请求的最后一个 token 拼成 `[batch, 1]`，`prepare_decode_attention_mask` / `prepare_decode_position_ids` 现算 mask 与位置，再把各请求自己的 `past_key_values` 拼成一个 batch 送入前向——这一步即 `merge_batch_kv_cache`，**尚未实现**。

采样后各自 `append_token`，命中 EOS 或达到 `max_tokens` 就走 `finish_request` 释放块并清掉 KV 条目。

流式路径走 `Engine.generate_stream`：每产出一个 token 就交给 `Detokenizer` 增量解码，只把新增文本作为事件吐出，再由 `server/api.py` 包装成 `chat.completion.chunk` 的 SSE。

## 目录结构

```
engine/
├── model/
│   ├── loader.py         # HF 权重 + tokenizer 加载（fp16 / cuda）
│   └── runner.py         # ModelRunner：prepare_input / forward，并缓存模型结构参数
├── cache/
│   ├── kv_cache.py       # 分页 KV 存储 + 有效位图（按 layer/block/offset 读写）
│   ├── block_table.py    # 逻辑块表：request_id → 物理块 id 列表
│   ├── block_manager.py  # 物理块分配器：free / used 集合
│   ├── paged_kv_cache.py # 在 KVCache 之上做块级读写 + 按 token 增量分配（未接入）
│   └── paged_attention.py# 手写 attention：MHA / MQA / GQA + kv head 映射（未接入）
├── scheduler/
│   ├── scheduler.py      # 队列、块计算、admit_request / schedule(n) / 释放
│   ├── batching.py       # Batching 抽象基类：batch_schedule()
│   ├── static_batching.py    # 整批跑完才重组批（对照实现）
│   └── continuous_batching.py# 完成即补位，按 batch_size 滚动（主路径）
├── request.py            # 请求状态机（含 ERROR 态）+ finish_reason / error_reason
├── sampling/
│   └── sampler.py        # greedy / random / top-k / top-p 采样
├── detokenizer.py        # 增量解码：把逐 token 输出拼成不重复的文本增量
├── server/
│   ├── __main__.py       # 命令行入口（--model / --device / --dtype / --host / --port）
│   ├── api.py            # FastAPI 应用：/v1/chat/completions（含 SSE 流式）
│   └── schemas.py        # OpenAI 兼容的请求 / 响应 / chunk 模型
└── engine.py             # 引擎主循环 + 批输入准备 + prefill / decode 批前向
tests/
├── test_engine.py        # 端到端推理冒烟脚本（构造签名已与 Engine 脱节）
└── test_model_runner.py  # 早期 prefill / decode 脚本（接口已过期）
benchmarks/               # 吞吐 / 延迟 / 显存（待实现）
examples/                 # 用法示例（待实现）
```

## 模块状态

已完成：

- [x] `ModelLoader`：HF 权重与 tokenizer 加载，统一 fp16 + CUDA
- [x] `ModelRunner`：prefill / decode，`past_key_values` 透传，`inference_mode` 下前向；构造时缓存 `num_attention_heads` / `num_key_value_heads` / `hidden_size` / `head_dim` / `num_hidden_layers`
- [x] `Request`：`WAITING → RUNNING → FINISHED / ABORTED / ERROR` 状态机，`finish_reason` / `error_reason` 内聚到 Request
- [x] `KVCache`：分页读写 + 有效位图，越界与读未写入位置均抛错
- [x] `BlockManager`：物理块 allocate / free，块不足抛 `MemoryError`
- [x] `BlockTable`：请求到物理块的映射，拒绝重复添加同一物理块；新增 `remove_block` 支持单块回收
- [x] `PagedKVCache`：在 `KVCache` 之上做块级读写，`allocate_blocks` 按 token 数**只补差额**，支持 `free_request` / `reset_request` / 读回整段 KV
- [x] `PagedAttention`：手写 attention，自动判定 MHA / MQA / GQA，`get_kv_head_index` 完成 query head → kv head 映射
- [x] `Scheduler`：waiting / running 双队列；`admit_request` 单请求准入（判 ABORTED、判容量、分配块、`start()`）；`schedule(n)` 最多放行 n 个；`abort_request` 支持主动取消
- [x] `Batching` 抽象基类 + `StaticBatching` / `ContinuousBatching` 两份实现，在 `Engine` 里可插拔
- [x] `Sampler`：greedy / random / top-k / top-p 四种策略，已由 `Engine.step` 调用
- [x] `Engine`：`add_request` / `step` / `generate` / `generate_stream`，单请求端到端生成可跑通
- [x] `Detokenizer`：按 token 增量解码，遇到不完整字节对（以替换字符 U+FFFD 结尾）先压住、等 `flush()` 补齐
- [x] `server`：FastAPI + `/v1/chat/completions`，支持非流式与 SSE 流式、`stream_options.include_usage`
- [x] 批输入准备：`prepare_batch_inputs`（按 `padding_side` 补齐并堆批）、`get_last_token_logits`、`prepare_decode_attention_mask`、`prepare_decode_position_ids`

部分完成：

- [~] 连续批处理：调度侧（批次保持、完成即补位、`batch_size` 上限）已实现；但 decode 组依赖的 `merge_batch_kv_cache` 还没写，链路到此为止
- [~] 分页 KV 与手写 attention：`PagedKVCache` / `PagedAttention` 各自能独立构建和调用，但 `Engine.step` 一次都没用过它们，KV 仍走 HF 的 `past_key_values`
- [~] `Scheduler` 的块数预估：仍按 `ceil((prompt_len + max_tokens) / block_size)` 预留最坏情况，滚动批处理下会明显压低并发度

待实现：

- [ ] `Engine.merge_batch_kv_cache`：把各请求的 `past_key_values` 拼成批内统一张量（当前只有调用、没有定义）
- [ ] 把 `PagedKVCache` + `PagedAttention` 接进 `Engine.step`，让分页缓存真正参与前向计算
- [ ] per-step 的 token budget 与抢占：现在只按请求数（`batch_size`）限流，没有按 token 预算控制
- [ ] 采样参数打通到请求边界
- [ ] 单元测试补齐（`test_kv_cache.py`、`test_scheduler.py`、`test_concurrency.py` 目前为空），以及 `PagedKVCache` / `PagedAttention` 的单测
- [ ] 修好 `test_model_runner.py`（仍调用已不存在的 `runner.load_model()`）
- [ ] 对照测试（vs 参考实现，比对 greedy 输出一致性）
- [ ] Benchmark：吞吐、TTFT、显存占用

## 快速开始

依赖已全部声明在 `pyproject.toml`（torch / torchvision / torchaudio 走 `pytorch-cu134` 索引，另有 transformers、accelerate、fastapi、pydantic、uvicorn），Python 3.11+（见 `.python-version`）：

```bash
uv sync
```

**方式一：起 HTTP 服务**（当前唯一完整可用的跑法）

```bash
uv run python -m engine.server --model "D:/Develop/Models/Qwen3-0.6B" --device cuda --dtype float16 --port 8000
```

`--dtype` 可选 `float16` / `float32` / `bfloat16`，`--host` 默认 `0.0.0.0`。服务启动时在 lifespan 里一次性构建好 ModelRunner、KVCache、BlockManager、BlockTable、Scheduler、`ContinuousBatching(batch_size=16)`、Sampler 和 Engine，之后每个请求复用同一个 Engine。

非流式：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
```

流式：

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"你好"}],"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

服务端会先用 `tokenizer.apply_chat_template(..., add_generation_prompt=True)` 把 messages 渲染成 prompt，请求体里的 `messages` 因此支持 system / user / assistant / tool 等 role。

**方式二：端到端脚本**（需先按「已知事项」修好构造参数）

```bash
uv run python tests/test_engine.py
```

需要 GPU 和一份 HF 格式的小模型权重。脚本里写死了 `model_path`（默认 `D:\Develop\Models\Qwen3-0.6B`）以及 KV 形状参数（`num_layers=28`、`num_kv_heads=8`、`head_dim=64`，对应 Qwen3-0.6B），换模型时要一起改。

> 注意：受「已知事项」前两条影响，当前 commit 上 `tests/test_engine.py` 会因 `Engine` 缺 `batching` 参数直接抛 `TypeError`；即使补上，请求走到第一个 decode step 也会因缺少 `merge_batch_kv_cache` 报 `AttributeError`。相比之下 HTTP 服务路径的构造是正确的。

## 设计说明

**KVCache 布局**
物理 KV 内存一次性预分配为 `(num_layers, num_blocks, block_size, num_kv_heads, head_dim)`，key / value 各一份。`cache_valid` 是 `(num_layers, num_blocks, block_size)` 的布尔位图，按 token 槽位标记是否已写入；写入前清位、写入后置位，读到未写入的槽位直接抛错。`reset_block` 只清位图、不搬数据，块归还后即可复用——块分配因此不必关心层和头，只做纯粹的槽位簿记。

**PagedKVCache：把「块」变回「token」**
`KVCache` 只认 `(layer, block_id, offset)`，调用方却只知道「这是第几个 token」。`PagedKVCache` 就是这层翻译：`token_position // block_size` 得到逻辑块下标，`% block_size` 得到块内偏移，再经 `BlockTable` 查到物理块 id。`allocate_blocks(request_id, num_tokens)` 的关键是**只补差额**——先用 `ceil(num_tokens / block_size)` 算出应需块数，减去已有块数，才向 `BlockManager` 申请。所以 `write_token` 在每写一个 token 时调它也不会重复吃块，块是随生成逐步长出来的，而不是开跑就按 `max_tokens` 占满。`free_request` 的顺序是「清位图 → 删映射 → 还块」，先清位再还块，避免还回去的脏块被下一个请求读到旧数据。

**PagedAttention：手写 attention 与 GQA 映射**
`__post_init__` 里从 `ModelRunner` 读出 `num_attention_heads` / `num_key_value_heads` / `head_dim`，据此算出 `groups = num_attention_heads // num_key_value_heads`，并按 `groups` 与 kv head 数把模型归类成 MHA（`groups == 1`）、MQA（`num_key_value_heads == 1`）、GQA（其余）。`get_kv_head_index` 就是 GQA 的核心一行：多个 query head 共享同一个 kv head，第 i 个 query head 用第 `i // groups` 个 kv head。计算本身是标准流程——`q @ k.T * scale` → softmax → `@ v`，`scale = 1 / sqrt(head_dim)`。它存在的意义不是性能，而是把「分页读取 + 多头映射」这条链路显式写出来，为后续替换 HF 的 attention 打底。

**BlockManager**
`free_block` / `used_block` 两个集合管理物理块。`allocate(n)` 在空闲块不足时抛 `MemoryError`；`free(block_ids)` 要求传入的块都在已使用集合中，避免重复归还把块「超卖」。返回 list 而非 set，保证块顺序稳定、便于与 BlockTable 的追加顺序对应。

**BlockTable**
请求到物理块 id 列表的映射。同一请求内重复添加同一物理块会被拒绝——这是分页复用的不变量：一个请求的块序列里不能自我重叠。`remove_block` 支持单块回收，块列表空了就把整个请求从表里摘掉。

**Request 状态机**
`WAITING → RUNNING → FINISHED / ABORTED / ERROR`。只有 RUNNING 状态允许追加 token：对 WAITING 追加说明调度流有问题，对 FINISHED / ABORTED / ERROR 追加会污染已结束的序列，都直接抛错。是否结束由 `Request.is_finished(token, eos_token)` 统一判断：命中 EOS 置 `finish_reason="stop"`，达到 `max_tokens` 置 `"length"`。块容量不足时调度器调 `request.error()` 把请求标成 ERROR 并写 `error_reason`，与用户主动取消的 ABORTED 区分开。

**Scheduler**
`waiting_queue` / `running_queue` 两个 deque，职责收敛为「准入 + 记账」：`admit_request` 处理单个请求——已 ABORTED 直接拒；所需块数超过总容量就标 ERROR 拒；空闲块不够就拒（不分配）；够就 `allocate` + 写 `BlockTable` + `start()` + 进运行队列。`schedule(n)` 在其上做批量放行，最多 n 个，用 `max_times = len(waiting) + 100` 的上限防止「全都分配不到」时死循环。把「放行几个」交给上层批策略决定，是连续批处理能滚动补位的前提。

**Batching：从静态到连续**
`Batching` 是只有一个方法 `batch_schedule()` 的抽象基类，`Engine` 只依赖这个接口（构造时注入），所以批策略随时可替换、也可拿来对照。

`StaticBatching`：只要 `current_batch` 里还有 RUNNING 的请求就原样返回整批，等全部结束才清空重排。吞吐上限就是「最慢的那个请求」，实现简单、行为可预期。

`ContinuousBatching`：每一步都重新对齐批次——先剔除已不在 `running_queue` 的请求，保住还在跑的；再按 `batch_size - len(current_batch)` 向 `Scheduler.schedule(n)` 要新请求；最后把 `running_queue` 里还没进批的请求补进剩余空位。关键在于「完成一个、立刻补一个」：请求结束腾出的位置在同一 step 就能被等待队列的请求顶上。`batch_size` 在 `server/api.py` 里设为 16。

**Engine：批输入准备**
批处理最难的不是「拼 batch」，而是让 padding 不污染结果。`prepare_batch_inputs` 以批内最长 prompt 为基准补齐：`padding_side` 为 `left` 时 pad 在前、mask 是 `[0…0, 1…1]`；否则 pad 在后、mask 是 `[1…1, 0…0]`。`get_last_token_logits` 据此取位置——left padding 下有效 token 挤在序列末尾，直接取 `logits[:, -1, :]`；right padding 下按 `attention_mask.sum(-1) - 1` 逐行取。prefill 的 KV 也要按同样规则裁：left padding 取 `[:, :, -valid_len:, :]`，right padding 取 `[:, :, :valid_len, :]`。这几处必须共用同一套 padding 约定，否则 logits 和 KV 会错位。

**Engine：decode 组批**
decode 阶段每个请求只送一个 token，但历史长度各不相同，所以 mask 要按批内最大长度统一：先把各请求的历史长度（从 `kv_cache[id][0][0].shape[2]` 读出）对齐，短的前面补 0、末尾接一个 1 表示当前 token；`position_ids` 取各自的 `seq_len`，保证不同长度的请求在同一批里位置编码仍然正确。最后要把各请求的 `past_key_values` 拼成一个批内张量送入前向——这一步即 `merge_batch_kv_cache`，目前尚未实现。

**流式输出与增量解码**
流式不能每个 token 都整段重新 decode 后发出去，否则会重复且产生大量无效字符。`Detokenizer` 记录已解码的全量文本和已发出的文本，`push(token_id)` 只返回「新解码结果比已发出部分多出来的那一段」，`flush()` 在结束时把尾部残差补齐。解码结果若以替换字符（U+FFFD）结尾，说明当前 token 只给出了多字节字符的前半段字节，此时先不推、也不推进 `emitted_text`，等下一个 token 补齐后再发。

**OpenAI 兼容服务层**
`schemas.py` 用 pydantic 定义请求与响应模型，`api.py` 只做协议转换和 SSE 拼装，业务全部委托给 `Engine`。流式响应遵循 OpenAI 的 chunk 顺序：先一个只含 `role` 的 delta，随后若干 `content` delta，最后一个带 `finish_reason` 的空 delta，若开了 `include_usage` 再补一个只带 `usage` 的 chunk。

## Roadmap

1. 补上 `merge_batch_kv_cache`，让 decode 组批真正跑通（当前连续批处理跑不完一整轮）
2. 把 `PagedKVCache` + `PagedAttention` 接进 `Engine.step`，用分页 KV 替换 HF 的 `past_key_values`
3. 把 `PagedAttention.forward` 的 Python 循环改成批量张量运算，否则接进去会比现在还慢
4. per-step 的 token budget 与抢占式调度，取代「只按请求数限流」
5. 采样参数打通到请求边界（HTTP 的 `temperature` / `top_p` 一路传到 `Sampler.sample`）
6. 块数预估改为按需增量分配，不再按 `max_tokens` 预留最坏情况
7. 补齐单测 + 对照测试 + Benchmark（吞吐 / TTFT / 显存）
8. Server 层去掉硬编码：模型名、KV 形状都改成从模型配置里读

## 已知事项

- **`Engine.merge_batch_kv_cache` 仍然只有调用、没有定义**（`engine/engine.py:199`，全仓库无实现）：decode 组批在这一步会抛 `AttributeError`。批处理链路只能走到 prefill，任何请求进入第二个 step 就会失败。这是当下第一优先级。
- **`PagedKVCache` / `PagedAttention` 尚未接入主链路**：全仓库 grep 下来，这两个类只在 `paged_attention.py` 内部互相引用，`Engine`、`Scheduler`、`server/api.py` 都没有 import 它们；`engine/cache/__init__.py` 也只导出了 `BlockManager` / `BlockTable` / `KVCache`。也就是说新写的分页 attention 目前是纯旁路代码，跑 `Engine.step` 时根本不会执行。
- **`PagedAttention.forward` 是三重 Python 循环**：外层遍历 query position，中层遍历 attention head，内层 `read_kv` 又对每个 token 位置逐次 `read_kvcache`（每次一次 GPU→CPU 逻辑跳转）。prefill 阶段第 p 个位置要重读前 p 个 token 的 KV，整体是 O(n²) 次小块读取——即便接进引擎，性能也会远差于现在反调的 HF 前向。必须改写成按 block 批量 gather 才对。
- **`PagedAttention.__post_init__` 会覆盖构造参数**：`num_attention_heads` / `num_key_value_heads` / `head_dim` / `scale` / `groups` / `attention_type` 都声明成必填字段，但 `__post_init__` 立刻从 `model_runner` 重算并覆盖。传错值不会报错、只会被静默丢掉，字段应改为 `field(init=False)` 或直接做成属性。
- **`PagedKVCache.read_token` 越界时静默返回 `None`**：当 `logical_block >= len(block_ids)` 时不抛错，直接返回 `None`；而 `read_kvcache` 和 `read_request_kv` 在同类情况下都是抛 `ValueError`。调用方拿到 `None` 后再去解包会报一个与真实原因无关的错，风格不一致。
- **`tests/test_engine.py` 已与 `Engine` 脱节**：`Engine` 现在把 `batching` 作为必填 dataclass 字段（位置在 `scheduler` 之后），而脚本仍只传 `model_runner` / `scheduler`，会直接抛 `TypeError: missing required argument 'batching'`。
- **`engine/scheduler/` 缺 `__init__.py`**：包里只有 `scheduler.py` / `batching.py` / `static_batching.py` / `continuous_batching.py` 四个文件。Python 3 会把它当命名空间包，`from .scheduler.scheduler import ...` 目前能跑，但打包（wheel 不收录命名空间包）或静态检查时会出问题。
- **`request.error` 仍是方法不是字段**：`Request` 里有 `error()` 方法与 `error_reason` 字段，但 `engine/engine.py:237` 和 `:258` 仍写 `raise RuntimeError(request.error)`，抛出的是方法对象而非错误文本，异常时看不到真实原因。
- **传入的 `position_ids` 会被覆盖**：`ModelRunner.forward` 开头无条件重算了一遍 `position_ids`，紧接着的 `if position_ids is None` 成了死代码。`Engine.prepare_decode_position_ids` 算好的结果因此被丢弃——批内长度不一时位置编码会错。
- **padding 约定是隐式依赖**：`ModelLoader.load_tokenizer` 没有设置 `padding_side`，而 Qwen 的 `tokenizer_config.json` 里没有这个字段，实际会回落到 HF 默认的 `right`。引擎里 left / right 两套分支都还在，但只有 right 会被走到；换一个自带 `padding_side="left"` 的 tokenizer，`prepare_input` 与 `prepare_batch_inputs` 的行为就会不一致。
- **`temperature` 仍是「通而不达」**：`Engine.step` 把 temperature 传给 `Sampler.sample`，但 `strategy` 始终取默认的 `"greedy"`，而 greedy 分支根本不看 temperature；`server/api.py` 也没从请求体里往下传。实际永远是 greedy。
- **批处理只按请求数限流**：`ContinuousBatching` 用 `batch_size`（16）控制批大小，没有考虑每条请求的 token 长度差异，也就是缺少 vLLM 的 token budget 机制。
- **两套 KV 表示尚未打通**：`KVCache` 是 `(layers, blocks, block_size, kv_heads, head_dim)`，HF 的 `past_key_values` 是 `(layers, 2, batch, kv_heads, seq, head_dim)`，两者只在「prefill 后切片存一份」这种粗粒度上并行存在，没有转换层。
- 块数按 `ceil((prompt_len + max_tokens) / block_size)` 预留最坏情况，滚动补位时一个请求会长期占着它可能用不完的块，压制并发。
- **server 里有硬编码**：响应里的 `model` 字段固定写成 `"Qwen3-0.6B"`，KV 的 `num_layers=28` / `num_kv_heads=8` / `head_dim=64` 与 `num_blocks=128` / `block_size=16` 也是写死的，换模型必须改代码。
- `ModelRunner` 把整个模型跑在 `device` 上，`attention_mask` 每步都在 CPU / GPU 间搬运，后续可优化。
- `tests/test_model_runner.py` 是重构前写的，调用的 `runner.load_model()` 已不存在，目前无法运行。
- `benchmarks/`、`examples/` 仍是空文件。

## License

MIT
