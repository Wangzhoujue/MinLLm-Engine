# MiniLLM-Engine

从 0 手写的大语言模型推理引擎（学习项目，持续开发中）。

目标是吃透 vLLM 的两项核心设计——**PagedAttention（分页 KV 缓存）** 与 **Continuous Batching（连续批处理）**，最终做出一个能同时服务多个请求、并对外暴露 OpenAI 兼容接口的小推理引擎。

## 当前进度

**端到端链路已经跑通。** 自研 attention 通过 transformers 的 `AttentionInterface` 注册成 `minillm` backend 接管模型前向，KV 全部落在 `PagedKVCache` 上；`Engine` 把一批请求的 token 压平成一条长序列、以 `batch_size=1` 送进模型，靠 `seq_lens` 在 attention 层切回各自请求；`server/api.py` 从模型 config 读形状、按需拼装全部组件后对外提供 `/v1/chat/completions`。

最近一轮（`db0bcd8`）做的是收尾与加固：解开了 `PagedAttention` ↔ `ModelRunner` 的构造循环依赖，补齐 `PagedKVCache` 的装配，删掉了废弃的 `model/models/qwen3.py` 支线和 `BlockTable` 死代码，加了多 EOS token 支持、请求取消接口、流式断连清理，以及 `Scheduler` 在块不足时把请求正确标成 ERROR——此前那种「分配不到块就原地空转」的挂死问题因此消失。

## 架构

```
        OpenAI SDK / curl
              │  POST /v1/chat/completions
              │  POST /v1/requests/{id}/cancel
              ▼
      server/api.py  ──▶ Detokenizer（增量解码，SSE 流式）
              │  run_in_threadpool 隔离阻塞推理
              ▼
           Engine ──▶ Batching（抽象接口）
              │            ├─ StaticBatching
              │            └─ ContinuousBatching
              │  create_request / step / generate / stream_request
              │  prepare_flatten_batch / get_flatten_last_token_logits
              │  _requests 注册表 + RLock（支持按 id 取消）
              ▼
        Scheduler ──▶ PagedKVCache ──▶ BlockTable（请求 → 物理块）
              │            │                │
              │            ▼                ▼
              │         KVCache        BlockManager（物理块分配）
              │      （分页存储 + 有效位图）
              ▼
     ModelRunner ──▶ transformers AttentionInterface
         │                注册名 "minillm"
         │                     │
         │                     ▼
         │             minillm_attention_forward
         │                     │  ContextVar 取 request_ids / seq_lens / history_lengths
         │                     ▼
         │               PagedAttention（MHA / MQA / GQA）
         │                     │  按 seq_lens 切请求、写 KV、读回历史、算 attention
         ▼                     ▼
      Sampler           PagedKVCache
```

## 数据流

`Engine.add_request` 先 tokenize 得到 `prompt_token_ids`，封装成 `Request` 交给 `Scheduler` 排队，同时登记进 `Engine._requests`（取消接口靠这张表按 id 找回请求）。`Engine.step` 不自己调 `Scheduler.schedule()`，而是先向注入的 `Batching` 实现要一批请求：

- **连续批处理（`ContinuousBatching`）**：先筛掉上一批里已不在运行队列的请求，保住仍在跑的；算出空位 `batch_size - len(current_batch)` 交给 `scheduler.schedule(free_size)` 补新请求；再把运行队列里尚未入批的请求填进剩余空位。一个请求跑完，同一步里空出的位置马上能被新请求接手。
- **静态批处理（`StaticBatching`）**：只要当前批里还有 RUNNING 的请求就原样返回，整批跑完才重新组批——用来做对照。

拿到这一批后，`prepare_flatten_batch` 把每条请求**压平成一条 token 流**：prefill 请求送整段 prompt、`history_length` 记 0；decode 请求只送最后一个 token、`history_length` 记 `prompt_len + len(output) - 1`。所有 token 沿最后一维拼成 `[1, total_tokens]`，同时留下 `seq_lens` 记录每段多长、`history_lengths` 记录每段从第几个位置开始。

这条扁平序列以 `batch_size=1` 送进模型，transformers 调回 `minillm` backend 时会校验 `batch_size == 1` 且 `seq_len == sum(seq_lens)`，然后把 `[1, H, T, D]` 转成 `[T, H, D]` 交给 `PagedAttention`。**切分回各请求这一步发生在 attention 层内部**：`PagedAttention.forward` 按 `seq_lens` 逐段取出 Q/K/V，把这一层新算出的 K/V 写进该请求的分页缓存，再把整段历史读回来算 attention。模型以 `use_cache=False` 前向，因此不产生 `past_key_values`——分页缓存是唯一的 KV 载体。

## 目录结构

```
engine/
├── model/
│   ├── loader.py            # HF config / 权重 / tokenizer 加载，可透传 attn_implementation
│   └── runner.py            # ModelRunner：建 PagedAttention、注册 backend、prepare_input / forward
├── attention/
│   ├── paged_attention.py   # 手写 attention：按请求切分 + MHA / MQA / GQA + causal mask
│   └── backends/
│       ├── minillm_backend.py # 把 PagedAttention 包成 HF attention backend
│       └── context.py         # ContextVar 传递 request_ids / seq_lens / history_lengths
├── cache/
│   ├── kv_cache.py          # 分页 KV 存储 + 有效位图（按 layer/block/offset 读写）
│   ├── block_table.py       # 逻辑块表：request_id → 物理块 id 列表
│   ├── block_manager.py     # 物理块分配器：free / used 集合
│   └── paged_kv_cache.py    # 在 KVCache 之上做块级读写 + 按 token 增量分配
├── scheduler/
│   ├── scheduler.py         # 队列、准入、块记账、释放
│   ├── batching.py          # Batching 抽象基类：batch_schedule()
│   ├── static_batching.py   # 整批跑完才重组批（对照实现）
│   └── continuous_batching.py # 完成即补位，按 batch_size 滚动（主路径）
├── request.py               # 请求状态机 + finish_reason / error_reason
├── sampling/
│   └── sampler.py           # greedy / random / top-k / top-p 采样
├── detokenizer.py           # 增量解码：把逐 token 输出拼成不重复的文本增量
├── server/
│   ├── __main__.py          # 命令行入口（model / device / dtype / host / port / num_blocks / block_size）
│   ├── api.py               # FastAPI：装配组件、/v1/chat/completions、取消接口、SSE 流式
│   └── schemas.py           # OpenAI 兼容的请求 / 响应 / chunk 模型
└── engine.py                # 引擎主循环：扁平化批次 + 采样 + 状态推进 + 取消
tests/
├── test_engine.py           # 端到端冒烟脚本（构造签名仍是迁移前的，见「已知事项」）
└── test_model_runner.py     # 早期 prefill / decode 脚本（接口已过期）
benchmarks/                  # 吞吐 / 延迟 / 显存（待实现）
examples/                    # 用法示例（待实现）
```

## 模块状态

已完成：

- [x] `ModelLoader`：`load_config()` / `load_model(attn_implementation=...)` / `load_tokenizer()`，形状参数直接来自模型 config，不再写死
- [x] `ModelRunner`：先读 config 拿到头数、层数、`head_dim`，自己构造 `PagedAttention`，再注册 `minillm` backend 并以 `attn_implementation="minillm"` 加载模型——**构造顺序不再有循环依赖**
- [x] **多 EOS 支持**：`_collect_eos_token_ids()` 合并 tokenizer 与 `generation_config` 的 eos id 并去重，`Request.is_finished` 接受单个 int 或列表
- [x] `ModelRunner.forward(input_ids, request_ids, seq_lens, history_lengths)`：按 `history_length` 逐段续 `position_ids` 保证 RoPE 连续，`use_cache=False`，进出 attention 层用 `set_attention_context` / `reset_attention_context` 配对
- [x] **attention backend 注册链路**：`create_minillm_attention_backend` 把 `[B, H, T, D]` 转成 `[T, H, D]` 转调 `PagedAttention.forward`，并校验 batch size、`seq_len == sum(seq_lens)`、`request_id` 唯一性、输出维度
- [x] **`PagedAttention`**：按 `seq_lens` 切分请求，逐请求写 KV、读回历史、构造带偏移的 causal mask（`tril` + `diagonal=history_length`）后完成 `q @ k.T * scale → softmax → @ v`；MHA / MQA / GQA 由 `groups` 与 kv head 数自动判定
- [x] `Request`：`WAITING → RUNNING → FINISHED / ABORTED / ERROR` 状态机，`finish_reason` / `error_reason` 内聚到 Request
- [x] `KVCache`：分页读写 + 有效位图，越界与读未写入位置均抛错
- [x] `BlockManager`：物理块 allocate / free，块不足抛 `MemoryError`
- [x] `BlockTable`：请求到物理块的映射，拒绝重复添加同一物理块（`remove_block` 死代码已随 `db0bcd8` 清除）
- [x] `PagedKVCache`：`allocate_blocks` 按 token 数**只补差额**；`write_tokens` / `read_tokens` 处理「第几个 token」到「哪个块哪个槽」的翻译；`read_tokens(0)` 返回空张量；`is_over_size` 做容量前置判断
- [x] `Scheduler`：以 `PagedKVCache` 为唯一依赖；`admit_request` 判 ABORTED、判容量、分配块、`start()`；**块不足时把请求标成 ERROR 并写入 `error_reason`**，不再留在队列里空转；`schedule(n)` 用 `max_times` 上限防死循环；`abort_request` 覆盖运行队列 / 等待队列 / 已结束三种位置
- [x] `Batching` 抽象基类 + `StaticBatching` / `ContinuousBatching`，在 `Engine` 里可插拔；`StaticBatching` 返回前也会把非 RUNNING 的残留剔除
- [x] **`Engine` 扁平化批次**：`prepare_flatten_batch` 拼 token 流并产出 `seq_lens` / `history_lengths`，`get_flatten_last_token_logits` 按 `seq_lens` 切回每请求最后一位
- [x] **并发与取消**：`Engine._lock`（RLock）串行化 `step`；`_requests` 注册表支持按 `request_id` 取消；`abort_request` 返回是否命中
- [x] `Sampler`：greedy / random / top-k / top-p 四种策略；`temperature` 允许 0 且 `== 0` 时退化为 greedy，`top_k` / `top_p` 的取值校验收紧
- [x] `Detokenizer`：按 token 增量解码，遇到不完整字节对（以替换字符 U+FFFD 结尾）先压住、等 `flush()` 补齐
- [x] **OpenAI 兼容服务层**：`api.py` 从 config 推导 `num_layers` / `num_kv_heads` / `head_dim`，按需创建 `KVCache`、`BlockManager`、`BlockTable`、`PagedKVCache`、`Scheduler`、`ModelRunner`；阻塞推理走 `run_in_threadpool`；流式响应在 `finally` 里 `generator.close()` 并对未完成请求发 abort，客户端断连不会泄漏生成器
- [x] **取消接口**：`POST /v1/requests/{request_id}/cancel`；流式响应头带 `X-Request-Id`，非流式响应体带 `request_id`，便于调用方拿 id 取消

部分完成：

- [~] **采样参数贯通**：`Sampler` 侧已经完备，`Engine.generate` / `stream_request` 也已经把 `temperature` / `strategy` 传下去，但 `server/api.py` 调用时把 `strategy` 硬编码成 `"greedy"`，而 greedy 分支不看 temperature——HTTP 侧实际拿到的效果仍是确定性输出
- [~] **连续批处理**：调度侧（批次保持、完成即补位、`batch_size` 上限）已实现，但只按请求数限流，没有 token budget
- [~] **错误通道**：`Scheduler` 与 `Request` 侧已经能正确标记 ERROR 并带原因，但 `Engine.step` 在标记之后仍会 `raise` 把原始异常抛给调用方，`generate` 又靠轮询状态判断，两条路径并存

待实现：

- [ ] 把 `tests/test_engine.py`、`tests/test_model_runner.py` 迁移到当前接口
- [ ] 把 `PagedAttention` 的逐位置 / 逐 head 循环改成按 block 批量 gather 的张量运算
- [ ] per-step 的 token budget 与抢占，取代「只按请求数限流」
- [ ] 采样参数真正打通到请求边界（`api.py` 透传 `strategy`，把 `top_k` / `top_p` 加进 `ChatCompletionRequest`）
- [ ] 单元测试补齐（`test_kv_cache.py`、`test_scheduler.py`、`test_concurrency.py` 目前为空），以及 `PagedKVCache` / `PagedAttention` / attention backend 的单测
- [ ] 对照测试（vs 参考实现，比对 greedy 输出一致性）
- [ ] Benchmark：吞吐、TTFT、显存占用

## 快速开始

依赖已全部声明在 `pyproject.toml`（torch / torchvision / torchaudio 走 `pytorch-cu134` 索引，另有 transformers、accelerate、fastapi、pydantic、uvicorn），Python 3.11+（见 `.python-version`）。`transformers` 版本要足够新，`AttentionInterface` 与 `attn_implementation` 自定义 backend 依赖它：

```bash
uv sync
```

需要 GPU 和一份 HF 格式的小模型权重。下面的命令都假设权重在 `D:/Develop/Models/Qwen3-0.6B`。

**方式一：起 HTTP 服务**

```bash
uv run python -m engine.server --model "D:/Develop/Models/Qwen3-0.6B" --device cuda --dtype float16 --port 8000
```

`--dtype` 可选 `float16` / `float32` / `bfloat16`；`--host` 默认 `0.0.0.0`；`--num_blocks` 默认 128、`--block_size` 默认 16，这两个直接决定 KV 池大小——块越多能并发的请求越多，占的显存也越大。服务启动时在 lifespan 里读 config、一次性构建全部组件，之后每个请求复用同一个 Engine。

非流式：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"你好"}],"max_tokens":64}'
```

流式（响应头里的 `X-Request-Id` 就是取消要用的 id）：

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"你好"}],"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

取消一个正在跑的请求：

```bash
curl -X POST http://127.0.0.1:8000/v1/requests/3/cancel
```

服务端会先用 `tokenizer.apply_chat_template(..., add_generation_prompt=True)` 把 messages 渲染成 prompt，因此 `messages` 支持 system / user / assistant / tool 等 role。

**方式二：端到端脚本**（需先按「已知事项」第一条迁移接口）

```bash
uv run python tests/test_engine.py
```

## 设计说明

**KVCache 布局**
物理 KV 内存一次性预分配为 `(num_layers, num_blocks, block_size, num_kv_heads, head_dim)`，key / value 各一份。`cache_valid` 是 `(num_layers, num_blocks, block_size)` 的布尔位图，按 token 槽位标记是否已写入；写入前清位、写入后置位，读到未写入的槽位直接抛错。`reset_block` 只清位图、不搬数据，块归还后即可复用——块分配因此不必关心层和头，只做纯粹的槽位簿记。

**PagedKVCache：把「块」变回「token」**
`KVCache` 只认 `(layer, block_id, offset)`，调用方却只知道「这是第几个 token」。`PagedKVCache` 就是这层翻译：`token_position // block_size` 得到逻辑块下标，`% block_size` 得到块内偏移，再经 `BlockTable` 查到物理块 id。`allocate_blocks(request_id, num_tokens)` 的关键是**只补差额**——先用 `ceil(num_tokens / block_size)` 算出应需块数，减去已有块数，才向 `BlockManager` 申请。所以 `write_tokens` 每步调它也不会重复吃块，块是随生成逐步长出来的，而不是开跑就按 `max_tokens` 占满。`free_request` 的顺序是「清位图 → 删映射 → 还块」，先清位再还块，避免还回去的脏块被下一个请求读到旧数据。

**PagedAttention：按请求切分与 GQA 映射**
头数、`head_dim`、`groups` 都由 `ModelRunner` 从 config 读出后显式传入，`PagedAttention` 不再反过来依赖 `runner` 对象——这是解开构造循环的关键一步。`__post_init__` 只负责按 `groups` 与 kv head 数把模型归类成 MHA（`groups == 1`）、MQA（`num_key_value_heads == 1`）、GQA（其余）。`get_kv_head_index` 是 GQA 的核心一行：多个 query head 共享同一个 kv head，第 i 个 query head 用第 `i // groups` 个 kv head。

`forward` 的前半段是纯粹的切分与校验：按 `seq_lens` 从扁平张量里逐段取出该请求的 Q/K/V，`torch.tril(torch.ones(num_tokens, num_tokens + history), diagonal=history)` 生成带偏移的 causal mask——`diagonal` 取 `history` 让第 p 个 query 正好能看到前 `history + p` 个 key。后半段写入并读回：`write_tokens` 把本层 K/V 落到分页缓存，`read_tokens` 把「历史 + 当前」整段读回来，再逐位置、逐 head 完成 `q @ k.T * scale → softmax → @ v`。返回值统一是 `[T, H, D]`，由 backend 补回 batch 维。

**用 AttentionInterface 接管 HF 的 attention**
不想 fork transformers，也不想改模型源码，所以走官方扩展点：`ModelRunner` 里调 `AttentionInterface.register("minillm", minillm_backend)`，再用 `from_pretrained(..., attn_implementation="minillm")` 加载模型，HF 就会把每一层的 attention 调用转给我们的函数。注册的闭包持有同一个 `PagedAttention` 实例，块表因此在整个模型里是共享的——每层只是往同一份缓存的不同 layer 切片上写。

**为什么用 ContextVar 传 request 元数据**
HF 的 attention backend 签名是固定的 `(module, query, key, value, attention_mask, dropout, scaling)`，没有位置再塞 `request_ids` / `seq_lens` / `history_lengths`。硬塞进 `kwargs` 要改调用方，改模型代码；用 `contextvars.ContextVar` 则在 `ModelRunner.forward` 里 `set`、在 backend 里 `get`，结束时 `reset` 回原 token。它天然按调用栈生效，不需要全局变量，也不会在并发协程间串味。

**flatten batch：把一批请求压成一条序列**
HF 的 attention 契约是 `[B, H, T, D]`，而分页 attention 需要知道「哪几个 token 属于哪个请求」。两种接法：一是把每个请求补成等长、凑成真 batch，代价是 padding 会白白算 attention，且 padding token 的位置对 RoPE 不友好；二是把整批压平成一条长序列、`batch_size` 恒为 1，用 `seq_lens` 在 backend 里切回去。这里选了后者——不产生任何 padding，`history_lengths` 又能让每条请求的 `position_ids` 从自己的历史长度开始，RoPE 的位置是连续的。代价是 backend 里必须校验 `seq_len == sum(seq_lens)`，并且 `batch_size != 1` 直接报错。

**BlockManager**
`free_block` / `used_block` 两个集合管理物理块。`allocate(n)` 在空闲块不足时抛 `MemoryError`；`free(block_ids)` 要求传入的块都在已使用集合中，避免重复归还把块「超卖」。返回 list 而非 set，保证块顺序稳定、便于与 BlockTable 的追加顺序对应。

**BlockTable**
请求到物理块 id 列表的映射。同一请求内重复添加同一物理块会被拒绝——这是分页复用的不变量：一个请求的块序列里不能自我重叠。块列表空了就把整个请求从表里摘掉。

**Request 状态机**
`WAITING → RUNNING → FINISHED / ABORTED / ERROR`。只有 RUNNING 状态允许追加 token：对 WAITING 追加说明调度流有问题，对 FINISHED / ABORTED / ERROR 追加会污染已结束的序列，都直接抛错。是否结束由 `Request.is_finished(token, eos_tokens)` 统一判断：命中任意一个 EOS 置 `finish_reason="stop"`，达到 `max_tokens` 置 `"length"`。EOS 可能不止一个（Qwen 系列就有多个结束符），所以 `ModelRunner` 在加载后会把 tokenizer 与 `generation_config` 里的 eos id 合并去重，再交给这里判断。

**Scheduler**
`waiting_queue` / `running_queue` 两个 deque，职责收敛为「准入 + 记账」，依赖只有 `PagedKVCache` 一个。`admit_request` 处理单个请求——已 ABORTED 直接拒；`is_over_size` 判定所需块数超过总容量就标 ERROR 拒；空闲块不够（`allocate_blocks` 抛 `MemoryError`）也标 ERROR 并写明原因，不再原地重排队。这一点很重要：早先版本块不足时只是返回 False 把请求放回队列，而 `Engine.generate` 又是轮询状态推进的，结果就是一个永远分配不到块的请求会让调用方无限等待——现在它会被明确判死并带出原因。`schedule(n)` 在其上做批量放行，最多 n 个，用 `max_times = len(waiting) + 100` 的上限防止「全都分配不到」时死循环。

**Batching：从静态到连续**
`Batching` 是只有一个方法 `batch_schedule()` 的抽象基类，`Engine` 只依赖这个接口（构造时注入），所以批策略随时可替换、也可拿来对照。

`StaticBatching`：只要 `current_batch` 里还有 RUNNING 的请求就原样返回整批，等全部结束才清空重排。吞吐上限就是「最慢的那个请求」，实现简单、行为可预期。

`ContinuousBatching`：每一步都重新对齐批次——先剔除已不在 `running_queue` 的请求，保住还在跑的；再按 `batch_size - len(current_batch)` 向 `Scheduler.schedule(n)` 要新请求；最后把 `running_queue` 里还没进批的请求补进剩余空位。关键在于「完成一个、立刻补一个」。`batch_size` 在 `server/api.py` 里设为 16。

**Engine：扁平化批输入与采样推进**
`prepare_flatten_batch` 同时决定三件事：送哪些 token、每段多长、每段从哪个位置开始。prefill 请求送整段 prompt、`history_length = 0`；decode 请求只送 `output_token_ids[-1]`、`history_length = prompt_len + len(output) - 1`——这个减一是关键，新 token 的位置应当紧接在上一个 token 之后，否则 RoPE 会重复同一个位置。`get_flatten_last_token_logits` 再按 `seq_lens` 把 `[1, total, vocab]` 切回每请求最后一位，交给 `Sampler` 采样一个 token，追加后判断是否结束：结束就 `finish_request`（释放块并置 FINISHED），否则把 `is_prefill` 翻成 False，下一轮按 decode 走。

`step` 全程持有 `RLock`：推理是阻塞调用，而取消接口可能从另一个线程进来，必须保证「批次组好之后、状态推进之前」不会被并发改写。取消走 `_requests` 注册表按 id 找回请求，再从对应队列里摘掉并释放块；已经结束或从未存在的 id 返回 False。

**流式输出与增量解码**
流式不能每个 token 都整段重新 decode 后发出去，否则会重复且产生大量无效字符。`Detokenizer` 记录已解码的全量文本和已发出的文本，`push(token_id)` 只返回「新解码结果比已发出部分多出来的那一段」，`flush()` 在结束时把尾部残差补齐。解码结果若以替换字符 U+FFFD 结尾，说明当前 token 只给出了多字节字符的前半段字节，此时先不推、也不推进 `emitted_text`，等下一个 token 补齐后再发。

**OpenAI 兼容服务层**
`schemas.py` 用 pydantic 定义请求与响应模型，`api.py` 只做协议转换和 SSE 拼装，业务全部委托给 `Engine`。阻塞的推理调用统一包在 `run_in_threadpool` 里，避免卡住事件循环——这也是取消能生效的前提：请求在后台线程里跑，事件循环才有机会处理断开与取消。流式响应遵循 OpenAI 的 chunk 顺序：先一个只含 `role` 的 delta，随后若干 `content` delta，最后一个带 `finish_reason` 的空 delta，若开了 `include_usage` 再补一个只带 `usage` 的 chunk，末尾 `data: [DONE]`。

生成的收尾放在 `finally` 里：无论正常结束、客户端断开还是异常，都会先 `generator.close()` 让引擎侧走完清理，再对仍处于 WAITING / RUNNING 的请求发 abort。客户端断开时 `request.is_disconnected()` 会让生成器直接返回，块也因此被释放，不会一直占到 `max_tokens` 用完。

## Roadmap

1. 把 `tests/` 下两个脚本迁移到当前接口，让它们重新能跑
2. 把 `PagedAttention.forward` 的逐位置 / 逐 head 循环改成按 block 批量 gather，否则推理会比 HF 原生前向慢得多
3. per-step 的 token budget 与抢占式调度，取代「只按请求数限流」
4. 采样参数真正打通到请求边界：`api.py` 透传 `strategy`，`ChatCompletionRequest` 补 `top_k` / `top_p`
5. 补齐单测 + 对照测试 + Benchmark（吞吐 / TTFT / 显存）
6. 去掉 server 层剩余的硬编码（响应里的模型名）
7. 补 `engine/scheduler/`、`engine/attention/backends/` 的 `__init__.py`，让打包和静态检查不再报命名空间包

## 已知事项

- **两个测试脚本仍是迁移前的接口**：`tests/test_engine.py:19` 构造 `ModelRunner` 只传 `model_path` / `device` / `dtype`（现在缺必填的 `paged_kv_cache`），`:47` 用 `Scheduler(kv_cache=..., block_table=..., block_manager=...)`（现在只接受 `paged_kv_cache`），`:54` 构造 `Engine` 缺 `batching`，`:77` 还引用已删除的 `engine.kv_cache`。`tests/test_model_runner.py:6` 同样是 `ModelRunner(Modelpath)`，`:7` / `:8` 调的 `runner.load_model()` / `load_tokenizer()` 已移到 `ModelLoader` 上，`:21` 的 `forward(input_ids, attention_mask)` 是旧签名。
- **`temperature` 仍到不了采样器**：`engine/server/api.py:133` 把 `strategy` 硬编码成 `"greedy"` 再传给 `Engine.generate`，而 `Sampler.sample` 的 greedy 分支直接 `argmax`、完全不看 temperature。`schemas.py` 里虽然有 `temperature` 字段并已放宽到 `ge=0`，但它目前对输出没有影响。
- **`Engine.step` 标记错误后又抛出**：`engine/engine.py:105` 捕获异常后先给本批请求置 ERROR、释放块，`:113` 又 `raise` 把原始异常抛给调用方；而 `generate` / `stream_request` 是靠轮询 `request.status` 判断成败的。两条错误通道并存，调用方拿到的是异常还是状态取决于走哪条路径。
- **`PagedAttention` 的逐位置 / 逐 head 循环**：`engine/attention/paged_attention.py:111` 起外层遍历 query position、内层遍历 attention head，每个 (position, head) 组合做一次标量 matmul。读 KV 本身是每请求每层一次（`read_tokens` 在 position 循环外），但 prefill 一段 512 token 的序列就要发起 `512 × H` 次小算子调用，实际会被 kernel 启动开销拖垮。
- **容量判断用最坏情况**：`engine/cache/paged_kv_cache.py:83` 的 `is_over_size` 按 `prompt_len + max_tokens` 估算所需块数，超过总块数就直接拒。实际分配（`allocate_blocks`）是按需增量的，但这个前置判断会让长 `max_tokens` 的请求被过早拒掉——`max_tokens` 只是一个上界，绝大多数请求用不完。
- **批处理只按请求数限流**：`ContinuousBatching` 用 `batch_size`（16）控制批大小，没有考虑各请求的 token 长度差异，也就缺少 vLLM 的 token budget 机制。16 条长 prompt 同时进来时，扁平化后的序列会非常长，显存压力全压在单步上。
- **`Request.attention_mask` 已不参与前向**：`Engine.add_request` 仍在算它并挂到请求上，但 `ModelRunner.forward` 的签名里没有 `attention_mask`，扁平化批次也不产生 padding，这个字段目前是死数据。
- **server 里还有硬编码**：`engine/server/api.py:104` 把响应里的 `model` 固定写成 `"Qwen3-0.6B"`，请求里传什么模型名都不会被采纳。KV 形状已经改成从 config 读（`:25` 起），只剩这一处。
- **两个包缺 `__init__.py`**：`engine/scheduler/`、`engine/attention/backends/` 都只有 `.py` 文件。Python 3 会当命名空间包，import 目前能跑，但打包（wheel 不收录命名空间包）或静态检查时会出问题。
- **`api.py:102` 用 `object` 当变量名**：`object = "chat.completion"` 遮蔽了内置类型 `object`。当前作用域里没别处用到内置 `object`，所以不影响运行，但属于应当改名的隐患。
- **`benchmarks/`、`examples/` 仍是空文件**；`tests/test_kv_cache.py`、`test_scheduler.py`、`test_concurrency.py` 也是空文件。
- **换行符已统一为 CRLF**（`db0bcd8`），但仓库里没有 `.gitattributes` 约束，不同平台 clone 后仍可能产生无意义的整文件 diff。

## License

MIT
