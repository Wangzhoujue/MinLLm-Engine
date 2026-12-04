# MiniLLM-Engine

从 0 手写的大语言模型推理引擎（学习项目，持续开发中）。

目标是吃透 vLLM 的两项核心设计——**PagedAttention（分页 KV 缓存）** 与 **Continuous Batching（连续批处理）**，最终做出一个能同时服务多个请求、并对外暴露 OpenAI 兼容接口的小推理引擎。

## 当前进度

引擎主链路已经接通。`5395c59` 把自研 `PagedAttention` 通过 transformers 的 `AttentionInterface` 注册成名为 `minillm` 的 attention backend，`fcbef61`（V1 — Continuous Batching 完成）又把 `Engine` 整个重写成**扁平化批次**：一批请求的 token 拼成一条长序列、以 `batch_size=1` 送进模型，靠 `seq_lens` 在 attention 层切回各自请求，每个请求的 KV 都走 `PagedKVCache`。这一轮同时删掉了名存实亡的 `merge_batch_kv_cache` 调用，修掉了 `PagedAttention.forward` 的返回值 bug。

**但服务层还没通电**：`server/api.py` 仍按旧签名构造 `ModelRunner` 和 `Scheduler`，且从没创建过 `PagedKVCache`，服务一启动就 `TypeError`；两个测试脚本同样是旧接口。更根本的问题在构造时机——`PagedAttention.__post_init__` 需要 `model_runner` 才能读出头数，而 `ModelRunner.__init__` 又要求先有 `paged_attention`，两者互为前置，谁都没法先建。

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
              │  prepare_flatten_batch / get_flatten_last_token_logits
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

`Engine.add_request` 先 tokenize 得到 `prompt_token_ids`，封装成 `Request` 交给 `Scheduler` 排队。`Engine.step` 不自己调 `Scheduler.schedule()`，而是先向注入的 `Batching` 实现要一批请求：

- **连续批处理（`ContinuousBatching`）**：先筛掉上一批里已不在运行队列的请求，保住仍在跑的；算出空位 `batch_size - len(current_batch)` 交给 `scheduler.schedule(free_size)` 补新请求；再把运行队列里尚未入批的请求填进剩余空位。一个请求跑完，同一步里空出的位置马上能被新请求接手。
- **静态批处理（`StaticBatching`）**：只要当前批里还有 RUNNING 的请求就原样返回，整批跑完才重新组批——用来做对照。

拿到这一批后，`prepare_flatten_batch` 把每条请求**压平成一条 token 流**：prefill 请求送整段 prompt、`history_length` 记 0；decode 请求只送最后一个 token、`history_length` 记 `prompt_len + len(output) - 1`。所有 token 沿最后一维拼成 `[1, total_tokens]`，同时留下 `seq_lens` 记录每段多长、`history_lengths` 记录每段从第几个位置开始。

这条扁平序列以 `batch_size=1` 送进模型，transformers 调回 `minillm` backend 时会校验 `batch_size == 1` 且 `seq_len == sum(seq_lens)`，然后把 `[1, H, T, D]` 转成 `[T, H, D]` 交给 `PagedAttention`。**切分回各请求这一步发生在 attention 层内部**：`PagedAttention.forward` 按 `seq_lens` 逐段取出 Q/K/V，把这一层新算出的 K/V 写进该请求的分页缓存，再把整段历史读回来算 attention。模型以 `use_cache=False` 前向，因此不产生 `past_key_values`——分页缓存是唯一的 KV 载体。

## 目录结构

```
engine/
├── model/
│   ├── loader.py            # HF 权重 + tokenizer 加载，可透传 attn_implementation
│   ├── runner.py            # ModelRunner：注册 attention backend、prepare_input / forward
│   └── models/
│       └── qwen3.py         # Qwen3Attention 适配层（早期支线，已废弃，见「已知事项」）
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
│   ├── __main__.py          # 命令行入口（--model / --device / --dtype / --host / --port）
│   ├── api.py               # FastAPI 应用：/v1/chat/completions（含 SSE 流式）
│   └── schemas.py           # OpenAI 兼容的请求 / 响应 / chunk 模型
└── engine.py                # 引擎主循环：扁平化批次 + 采样 + 状态推进
tests/
├── test_engine.py           # 端到端冒烟脚本（构造签名与当前接口不符）
└── test_model_runner.py     # 早期 prefill / decode 脚本（接口已过期）
benchmarks/                  # 吞吐 / 延迟 / 显存（待实现）
examples/                    # 用法示例（待实现）
```

## 模块状态

已完成：

- [x] `ModelLoader`：HF 权重与 tokenizer 加载，`load_model(attn_implementation=...)` 可把自研 attention 注入模型
- [x] `ModelRunner`：构造时把 `minillm` backend 注册进 `transformers.AttentionInterface`；`forward(input_ids, request_ids, seq_lens, history_lengths)` 用 `set_attention_context` / `reset_attention_context` 把本批元数据交给 attention 层，`use_cache=False`，`position_ids` 按 `history_length` 逐段续上，保证 RoPE 跨步连续
- [x] **attention backend 注册链路**：`create_minillm_attention_backend` 把 `[B, H, T, D]` 的 Q/K/V 转成 `[T, H, D]`，转调 `PagedAttention.forward`，并校验 batch size、`seq_len == sum(seq_lens)`、`request_id` 唯一性、输出维度
- [x] **attention context 传递**：用 `contextvars.ContextVar` 存 `request_ids` / `seq_lens` / `history_lengths`，不必把这些 per-request 元数据塞进 `model.forward` 签名，也不必改 HF 模型代码
- [x] **`PagedAttention`**：按 `seq_lens` 切分请求，逐请求写 KV、读回历史、构造 causal mask（`tril` + `diagonal=history_length`）后完成 `q @ k.T * scale → softmax → @ v`；MHA / MQA / GQA 由 `groups` 与 kv head 数自动判定，`get_kv_head_index = query_head_index // groups`
- [x] `Request`：`WAITING → RUNNING → FINISHED / ABORTED / ERROR` 状态机，`finish_reason` / `error_reason` 内聚到 Request
- [x] `KVCache`：分页读写 + 有效位图，越界与读未写入位置均抛错
- [x] `BlockManager`：物理块 allocate / free，块不足抛 `MemoryError`
- [x] `BlockTable`：请求到物理块的映射，拒绝重复添加同一物理块
- [x] `PagedKVCache`：`allocate_blocks` 按 token 数**只补差额**；`write_tokens` / `read_tokens` 处理「第几个 token」到「哪个块哪个槽」的翻译；`read_tokens(0)` 返回空张量；`is_over_size` 做容量前置判断
- [x] `Scheduler`：以 `PagedKVCache` 为唯一依赖；`admit_request` 判 ABORTED、判容量、分配块、`start()`；`schedule(n)` 最多放行 n 个，用 `max_times` 上限防死循环；`release_request` 统一处理 waiting / running 两种位置
- [x] `Batching` 抽象基类 + `StaticBatching` / `ContinuousBatching`，在 `Engine` 里可插拔
- [x] **`Engine` 扁平化批次**：`prepare_flatten_batch` 拼 token 流并产出 `seq_lens` / `history_lengths`，`get_flatten_last_token_logits` 按 `seq_lens` 切回每请求最后一位；`Engine.kv_cache` 与 `merge_batch_kv_cache` 已随旧路径删除
- [x] `Sampler`：greedy / random / top-k / top-p 四种策略，已由 `Engine.step` 调用
- [x] `Detokenizer`：按 token 增量解码，遇到不完整字节对（以替换字符 U+FFFD 结尾）先压住、等 `flush()` 补齐

部分完成：

- [~] **`Engine` 与 `ModelRunner`**：签名已经对齐（`forward(input_ids, request_ids, seq_lens, history_lengths)`），`Engine.step` 也按新语义传参，但 error 分支与流式分支里还有两处旧写法
- [~] **服务层**：`schemas.py` 与 `/v1/chat/completions` 的协议转换、SSE 拼装写完了，但 `api.py` 的装配代码还停在旧接口，且没创建 `PagedKVCache`
- [~] **连续批处理**：调度侧（批次保持、完成即补位、`batch_size` 上限）已实现，但只按请求数限流，没有 token budget
- [~] `Qwen3Attention` 适配层：`engine/model/models/qwen3.py` 写了另一条「继承式」改造路线（直接替换 `Qwen3Attention` 模块），但全仓库没有任何地方 import 它，且 `batch_size != 1` 时直接 `NotImplementedError`——目前是废弃支线

待实现：

- [ ] 让 `server/api.py` 能真正启动：补 `paged_attention` 构造、改用 `Scheduler(paged_kv_cache=...)`、自己创建 `PagedKVCache`
- [ ] 拆掉 `PagedAttention` ↔ `ModelRunner` 的构造循环（建议先建模型、再按 `model.config` 建 `PagedAttention`）
- [ ] 把 `PagedAttention` 的逐位置 / 逐 head 循环改成按 block 批量 gather 的张量运算
- [ ] per-step 的 token budget 与抢占，取代「只按请求数限流」
- [ ] 采样参数打通到请求边界（`strategy` / `top_p` 一路传到 `Sampler.sample`）
- [ ] 单元测试补齐（`test_kv_cache.py`、`test_scheduler.py`、`test_concurrency.py` 目前为空），以及 `PagedKVCache` / `PagedAttention` / attention backend 的单测
- [ ] 对照测试（vs 参考实现，比对 greedy 输出一致性）
- [ ] Benchmark：吞吐、TTFT、显存占用

## 快速开始

依赖已全部声明在 `pyproject.toml`（torch / torchvision / torchaudio 走 `pytorch-cu134` 索引，另有 transformers、accelerate、fastapi、pydantic、uvicorn），Python 3.11+（见 `.python-version`）。`transformers` 版本要足够新，`AttentionInterface` 与 `attn_implementation` 自定义 backend 依赖它：

```bash
uv sync
```

需要 GPU 和一份 HF 格式的小模型权重。下面的命令都假设权重在 `D:/Develop/Models/Qwen3-0.6B`。

**方式一：起 HTTP 服务**（目标形态，当前需先按「已知事项」前两条修好装配代码）

```bash
uv run python -m engine.server --model "D:/Develop/Models/Qwen3-0.6B" --device cuda --dtype float16 --port 8000
```

`--dtype` 可选 `float16` / `float32` / `bfloat16`，`--host` 默认 `0.0.0.0`。服务启动时在 lifespan 里一次性构建 `ModelRunner`、`PagedKVCache`、`Scheduler`、`ContinuousBatching(batch_size=16)`、`Sampler` 和 `Engine`，之后每个请求复用同一个 Engine。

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

服务端会先用 `tokenizer.apply_chat_template(..., add_generation_prompt=True)` 把 messages 渲染成 prompt，因此 `messages` 支持 system / user / assistant / tool 等 role。

**方式二：端到端脚本**（构造参数同样待修）

```bash
uv run python tests/test_engine.py
```

脚本里写死了 `model_path`（默认 `D:\\Develop\\Models\\Qwen3-0.6B`）以及 KV 形状参数（`num_layers=28`、`num_kv_heads=8`、`head_dim=64`，对应 Qwen3-0.6B），换模型时要一起改。

> 注意：当前 commit 上服务与脚本都还起不来。`ModelRunner.__init__` 要求 `paged_attention` 且 `Scheduler.__init__` 要求 `paged_kv_cache`，而 `api.py` / `test_engine.py` 都还只传 `model_path` / `device` / `dtype` 与 `kv_cache` / `block_table` / `block_manager`，会在启动阶段抛 `TypeError`。

## 设计说明

**KVCache 布局**
物理 KV 内存一次性预分配为 `(num_layers, num_blocks, block_size, num_kv_heads, head_dim)`，key / value 各一份。`cache_valid` 是 `(num_layers, num_blocks, block_size)` 的布尔位图，按 token 槽位标记是否已写入；写入前清位、写入后置位，读到未写入的槽位直接抛错。`reset_block` 只清位图、不搬数据，块归还后即可复用——块分配因此不必关心层和头，只做纯粹的槽位簿记。

**PagedKVCache：把「块」变回「token」**
`KVCache` 只认 `(layer, block_id, offset)`，调用方却只知道「这是第几个 token」。`PagedKVCache` 就是这层翻译：`token_position // block_size` 得到逻辑块下标，`% block_size` 得到块内偏移，再经 `BlockTable` 查到物理块 id。`allocate_blocks(request_id, num_tokens)` 的关键是**只补差额**——先用 `ceil(num_tokens / block_size)` 算出应需块数，减去已有块数，才向 `BlockManager` 申请。所以 `write_tokens` 每步调它也不会重复吃块，块是随生成逐步长出来的，而不是开跑就按 `max_tokens` 占满。`free_request` 的顺序是「清位图 → 删映射 → 还块」，先清位再还块，避免还回去的脏块被下一个请求读到旧数据。

**PagedAttention：按请求切分与 GQA 映射**
`__post_init__` 里从 `ModelRunner` 读出 `num_attention_heads` / `num_key_value_heads` / `head_dim`，据此算出 `groups = num_attention_heads // num_key_value_heads`，并按 `groups` 与 kv head 数把模型归类成 MHA（`groups == 1`）、MQA（`num_key_value_heads == 1`）、GQA（其余）。`get_kv_head_index` 就是 GQA 的核心一行：多个 query head 共享同一个 kv head，第 i 个 query head 用第 `i // groups` 个 kv head。

`forward` 的前半段是纯粹的切分与校验：按 `seq_lens` 从扁平张量里逐段取出该请求的 Q/K/V，`torch.tril(torch.ones(num_tokens, num_tokens + history), diagonal=history)` 生成带偏移的 causal mask——`diagonal` 取 `history` 让第 p 个 query 正好能看到前 `history + p` 个 key。后半段写入并读回：`write_tokens` 把本层 K/V 落到分页缓存，`read_tokens` 把「历史 + 当前」整段读回来，再逐位置、逐 head 完成 `q @ k.T * scale → softmax → @ v`。返回值统一是 `[T, H, D]`，由 backend 补回 batch 维。

**用 AttentionInterface 接管 HF 的 attention**
不想 fork transformers，也不想改模型源码，所以走官方扩展点：`ModelRunner.__init__` 里调 `AttentionInterface.register("minillm", minillm_backend)`，再用 `AutoModelForCausalLM.from_pretrained(..., attn_implementation="minillm")` 加载模型，HF 就会把每一层的 attention 调用转给我们的函数。注册的闭包持有同一个 `PagedAttention` 实例，块表因此在整个模型里是共享的——每层只是往同一份缓存的不同 layer 切片上写。

**为什么用 ContextVar 传 request 元数据**
HF 的 attention backend 签名是固定的 `(module, query, key, value, attention_mask, dropout, scaling)`，没有位置再塞 `request_ids` / `seq_lens` / `history_lengths`。硬塞进 `kwargs` 要改调用方，改模型代码；用 `contextvars.ContextVar` 则在 `ModelRunner.forward` 里 `set`、在 backend 里 `get`，结束时 `reset` 回原 token。它天然按调用栈生效，不需要全局变量，也不会在并发协程间串味。

**flatten batch：把一批请求压成一条序列**
HF 的 attention 契约是 `[B, H, T, D]`，而分页 attention 需要知道「哪几个 token 属于哪个请求」。两种接法：一是把每个请求补成等长、凑成真 batch，代价是 padding 会白白算 attention，且 padding token 的位置对 RoPE 不友好；二是把整批压平成一条长序列、`batch_size` 恒为 1，用 `seq_lens` 在 backend 里切回去。这里选了后者——不产生任何 padding，`history_lengths` 又能让每条请求的 `position_ids` 从自己的历史长度开始，RoPE 的位置是连续的。代价是 backend 里必须校验 `seq_len == sum(seq_lens)`，并且 `batch_size != 1` 直接报错。

**BlockManager**
`free_block` / `used_block` 两个集合管理物理块。`allocate(n)` 在空闲块不足时抛 `MemoryError`；`free(block_ids)` 要求传入的块都在已使用集合中，避免重复归还把块「超卖」。返回 list 而非 set，保证块顺序稳定、便于与 BlockTable 的追加顺序对应。

**BlockTable**
请求到物理块 id 列表的映射。同一请求内重复添加同一物理块会被拒绝——这是分页复用的不变量：一个请求的块序列里不能自我重叠。块列表空了就把整个请求从表里摘掉。

**Request 状态机**
`WAITING → RUNNING → FINISHED / ABORTED / ERROR`。只有 RUNNING 状态允许追加 token：对 WAITING 追加说明调度流有问题，对 FINISHED / ABORTED / ERROR 追加会污染已结束的序列，都直接抛错。是否结束由 `Request.is_finished(token, eos_token)` 统一判断：命中 EOS 置 `finish_reason="stop"`，达到 `max_tokens` 置 `"length"`。

**Scheduler**
`waiting_queue` / `running_queue` 两个 deque，职责收敛为「准入 + 记账」，依赖只有 `PagedKVCache` 一个。`admit_request` 处理单个请求——已 ABORTED 直接拒；`is_over_size` 判定所需块数超过总容量就标 ERROR 拒；空闲块不够（`allocate_blocks` 抛 `MemoryError`）就拒且不留下半分配状态；够就分配块、`start()`、进运行队列。`schedule(n)` 在其上做批量放行，最多 n 个，用 `max_times = len(waiting) + 100` 的上限防止「全都分配不到」时死循环。把「放行几个」交给上层批策略决定，是连续批处理能滚动补位的前提。

**Batching：从静态到连续**
`Batching` 是只有一个方法 `batch_schedule()` 的抽象基类，`Engine` 只依赖这个接口（构造时注入），所以批策略随时可替换、也可拿来对照。

`StaticBatching`：只要 `current_batch` 里还有 RUNNING 的请求就原样返回整批，等全部结束才清空重排。吞吐上限就是「最慢的那个请求」，实现简单、行为可预期。

`ContinuousBatching`：每一步都重新对齐批次——先剔除已不在 `running_queue` 的请求，保住还在跑的；再按 `batch_size - len(current_batch)` 向 `Scheduler.schedule(n)` 要新请求；最后把 `running_queue` 里还没进批的请求补进剩余空位。关键在于「完成一个、立刻补一个」。`batch_size` 在 `server/api.py` 里设为 16。

**Engine：扁平化批输入与采样推进**
`prepare_flatten_batch` 同时决定三件事：送哪些 token、每段多长、每段从哪个位置开始。prefill 请求送整段 prompt、`history_length = 0`；decode 请求只送 `output_token_ids[-1]`、`history_length = prompt_len + len(output) - 1`——这个减一是关键，新 token 的位置应当紧接在上一个 token 之后，否则 RoPE 会重复同一个位置。`get_flatten_last_token_logits` 再按 `seq_lens` 把 `[1, total, vocab]` 切回每请求最后一位，交给 `Sampler` 采样一个 token，追加后判断是否结束：结束就 `finish_request`（释放块并置 FINISHED），否则把 `is_prefill` 翻成 False，下一轮按 decode 走。

**流式输出与增量解码**
流式不能每个 token 都整段重新 decode 后发出去，否则会重复且产生大量无效字符。`Detokenizer` 记录已解码的全量文本和已发出的文本，`push(token_id)` 只返回「新解码结果比已发出部分多出来的那一段」，`flush()` 在结束时把尾部残差补齐。解码结果若以替换字符 U+FFFD 结尾，说明当前 token 只给出了多字节字符的前半段字节，此时先不推、也不推进 `emitted_text`，等下一个 token 补齐后再发。

**OpenAI 兼容服务层**
`schemas.py` 用 pydantic 定义请求与响应模型，`api.py` 只做协议转换和 SSE 拼装，业务全部委托给 `Engine`。流式响应遵循 OpenAI 的 chunk 顺序：先一个只含 `role` 的 delta，随后若干 `content` delta，最后一个带 `finish_reason` 的空 delta，若开了 `include_usage` 再补一个只带 `usage` 的 chunk，末尾 `data: [DONE]`。

## Roadmap

1. 让服务真正启动：`api.py` 补 `paged_attention`、改用 `Scheduler(paged_kv_cache=...)`、自己创建 `PagedKVCache`
2. 拆掉 `PagedAttention` 与 `ModelRunner` 的构造循环依赖（先加载模型，再按 `model.config` 构造 `PagedAttention`）
3. 把 `PagedAttention.forward` 的逐位置 / 逐 head 循环改成按 block 批量 gather，否则接进引擎后推理会比 HF 原生前向慢得多
4. 清理为旧 KV 路径服务的残留代码：`models/qwen3.py` 这条废弃支线、`Request.attention_mask` 这个已不参与前向的字段
5. per-step 的 token budget 与抢占式调度，取代「只按请求数限流」
6. 采样参数打通到请求边界（HTTP 的 `temperature` / `top_p` / `strategy` 一路传到 `Sampler.sample`）
7. 补齐单测 + 对照测试 + Benchmark（吞吐 / TTFT / 显存）
8. Server 层去掉硬编码：模型名、KV 形状都改成从模型配置里读

## 已知事项

- **`PagedAttention` 与 `ModelRunner` 互为构造前置**：`engine/attention/paged_attention.py:19` 的 `__post_init__` 要从 `self.model_runner` 读 `num_attention_heads` / `num_key_value_heads` / `head_dim`，而 `engine/model/runner.py:14` 的 `__init__` 又要求先传入 `paged_attention`。两者谁都无法先建，这正是 `server/api.py` 迟迟没改过来的根因。建议把 `num_attention_heads` 等改为构造后注入，或让 `PagedAttention` 从 `model.config` 直接读。
- **`server/api.py` 仍按旧接口装配，服务必崩**：`engine/server/api.py:27` 构造 `ModelRunner(model_path=..., device=..., dtype=...)` 缺 `paged_attention`；`:54` 构造 `Scheduler(kv_cache=..., block_table=..., block_manager=...)`，而 `Scheduler` 现在只接受 `paged_kv_cache`（`engine/scheduler/scheduler.py:11`）；整个 `lifespan` 里从没创建过 `PagedKVCache`。三步都会 `TypeError`。
- **`PagedAttention.__post_init__` 会覆盖构造参数**：`num_attention_heads` / `num_key_value_heads` / `head_dim` / `scale` / `groups` / `attention_type` 都声明成必填字段，但 `__post_init__` 立刻重算并覆盖。传错值不会报错、只会被静默丢掉，字段应改为 `field(init=False)` 或做成属性。
- **`Engine.step` 的异常分支会二次抛错**：`engine/engine.py:96` 调 `request.error()` 置 ERROR 状态并写 `error_reason`，这是对的；但 `:100` 的 `raise` 会把原始异常继续抛给调用方，而 `generate()` 又靠轮询状态判断，两条错误通道并存。另外 `engine/engine.py:144`（`generate_stream` 的 ABORTED 分支）仍写 `raise RuntimeError(request.error)`——`error` 是方法不是字段，抛出的是方法对象。
- **`temperature` 仍是「通而不达」**：`Engine.step` 把 temperature 传给了 `Sampler.sample`，但没传 `strategy`，恒取默认的 `"greedy"`，而 greedy 分支根本不看 temperature；`server/api.py` 也没从请求体往下传。实际永远是 greedy。
- **`Request.attention_mask` 已不参与前向**：`Engine.add_request` 仍在算它并挂到请求上，但 `ModelRunner.forward` 的签名里没有 `attention_mask`，扁平化批次也不产生 padding，这个字段目前是死数据。
- **`PagedAttention` 的逐位置 / 逐 head 循环**：`engine/attention/paged_attention.py:144` 起外层遍历 query position、内层遍历 attention head，每个 (position, head) 组合做一次标量 matmul。读 KV 本身是每请求每层一次（`read_tokens` 在 position 循环外），但 prefill 一段 512 token 的序列就要发起 `512 × H` 次小算子调用，实际会被 kernel 启动开销拖垮，远慢于 HF 原生前向。
- **三个包缺 `__init__.py`**：`engine/scheduler/`、`engine/attention/backends/`、`engine/model/models/` 都只有 `.py` 文件。Python 3 会当命名空间包，import 目前能跑，但打包（wheel 不收录命名空间包）或静态检查时会出问题。
- **`Qwen3Attention` 是未接入的废弃支线**：`engine/model/models/qwen3.py` 全仓库没有任何 import（只有自身定义与 docstring 提到），且 `batch_size != 1` 时直接抛 `NotImplementedError`。真正生效的是 `attention/backends/minillm_backend.py` 那条注册路线，这个文件要么接入要么删掉，留着容易误导。
- **批处理只按请求数限流**：`ContinuousBatching` 用 `batch_size`（16）控制批大小，没有考虑各请求的 token 长度差异，也就缺少 vLLM 的 token budget 机制。
- **容量判断用最坏情况**：`engine/cache/paged_kv_cache.py:83` 的 `is_over_size` 按 `prompt_len + max_tokens` 估算所需块数，超过总块数就直接拒。实际分配（`allocate_blocks`）是按需增量的，但这个前置判断会让长 `max_tokens` 的请求被过早拒掉。
- **请求可能卡在 WAITING 空转**：`Engine.generate` 是 `while status in ("WAITING", "RUNNING")` 轮询，若请求一直分配不到块、`step()` 又因为没有可执行请求而直接返回，这个循环不会退出、也不会报错，表现为挂死。
- **`tests/test_engine.py` 与当前接口三处不符**：`:19` 构造 `ModelRunner` 缺 `paged_attention`、`:47` 构造 `Scheduler` 用旧 kwargs、`:54` 构造 `Engine` 缺 `batching`、`:77` 还引用已被删除的 `engine.kv_cache`。
- **`tests/test_model_runner.py` 是重构前写的**：`:6` 构造 `ModelRunner(Modelpath)` 缺 `paged_attention`，`:7` / `:8` 调用的 `runner.load_model()` / `load_tokenizer()` 已不存在（这两个方法在 `ModelLoader` 上），`:21` 的 `forward(input_ids, attention_mask)` 也是旧签名。
- **server 里有硬编码**：`engine/server/api.py:98` 把响应里的 `model` 固定写成 `"Qwen3-0.6B"`，KV 的 `num_layers=28` / `num_kv_heads=8` / `head_dim=64` 与 `num_blocks=128` / `block_size=16` 也是写死的（`:39` 起），换模型必须改代码。
- **padding 约定是隐式依赖**：`ModelLoader.load_tokenizer` 没有设置 `padding_side`，Qwen 的 `tokenizer_config.json` 里也没有这个字段，实际回落到 HF 默认的 `right`。当前扁平化批次不产生 padding，这个问题被绕开了，但一旦回到真 batch 就会重新暴露。
- `benchmarks/`、`examples/` 仍是空文件；`tests/test_kv_cache.py`、`test_scheduler.py`、`test_concurrency.py` 也是空文件。

## License

MIT
