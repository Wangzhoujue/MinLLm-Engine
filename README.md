# MiniLLM-Engine

从 0 手写的大语言模型推理引擎（学习项目，持续开发中）。

目标是吃透 vLLM 的两项核心设计——**PagedAttention（分页 KV 缓存）** 与 **Continuous Batching（连续批处理）**，最终做出一个能同时服务多个请求、并对外暴露 OpenAI 兼容接口的小推理引擎。

当前进度：**注意力已经换成自研实现**——5395c59 把 `PagedAttention` 通过 transformers 的 `AttentionInterface` 注册成名为 `minillm` 的 attention backend，模型以 `attn_implementation="minillm"` 加载，前向里的 QKV 落盘与 attention 计算全部由自研代码接管，KV 不再经过 HF 的 `past_key_values`。**但这次改动同时改了 `ModelRunner` 的构造签名与前向签名，而 `Engine`、`server/api.py`、`tests/` 都还按旧签名调用，端到端链路目前是断的**：服务启动即 `TypeError`（缺 `paged_attention`），批处理侧仍缺 `merge_batch_kv_cache`。也就是说，这条新链路"零件都装上了，但还没通电"。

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
              ▼
        Scheduler ──▶ BlockManager（物理块分配）
         │     │            │
         │     └────────────┴──▶ BlockTable（请求 → 物理块）
         ▼
    ModelRunner ──▶ transformers AttentionInterface
         │               注册名 "minillm"
         │                    │
         │                    ▼
         │            minillm_attention_forward
         │                    │  经 ContextVar 取 request_ids / history_lengths
         │                    ▼
         │              PagedAttention ──▶ PagedKVCache ──▶ KVCache
         │              （MHA / MQA / GQA）  （块级读写）    （分页存储 + 有效位图）
         ▼
      Sampler（greedy / random / top-k / top-p）
```

数据流：`Engine.add_request` 先 tokenize 得到 `prompt_token_ids` 与 `attention_mask`，封装成 `Request` 交给 `Scheduler` 排队。`Engine.step` 不自己调 `Scheduler.schedule()`，而是先向注入的 `Batching` 实现要一批请求（`self.batching.batch_schedule()`）：

- **连续批处理（`ContinuousBatching`）**：先筛掉上一批里已不在运行队列的请求，保住仍在跑的；算出空位 `batch_size - len(current_batch)` 交给 `scheduler.schedule(free_size)` 补新请求；再把运行队列里尚未入批的请求填进剩余空位。一个请求跑完，同一 step 里空出的位置马上能被新请求接手。
- **静态批处理（`StaticBatching`）**：只要当前批里还有 RUNNING 的请求就原样返回，整批跑完才重新组批——用来做对照。

拿到这一批后按 `is_prefill` 分成两组，prefill 组按批内最长 prompt 补齐、一次前向拿到整批 logits，decode 组每个请求只送一个 token。**注意力本身在 `ModelRunner.forward` 里被 transformers 回调到 `minillm` backend**：backend 从 `ContextVar` 里取出本批的 `request_ids` 与每个请求的 `history_lengths`，逐个请求把这一层新算出的 K/V 写进 `PagedKVCache`，再把整段历史 KV 读回来算 attention。模型以 `use_cache=False` 前向，因此不再产生 `past_key_values`——分页缓存成了唯一的 KV 载体。

## 目录结构

```
engine/
├── model/
│   ├── loader.py            # HF 权重 + tokenizer 加载，可透传 attn_implementation
│   ├── runner.py            # ModelRunner：注册 attention backend、prepare_input / forward
│   └── models/
│       └── qwen3.py         # Qwen3Attention 适配层（手写改造版，尚未接入，见「已知事项」）
├── attention/
│   ├── paged_attention.py   # 手写 attention：MHA / MQA / GQA + kv head 映射
│   └── backends/
│       ├── minillm_backend.py # 把 PagedAttention 包成 HF attention backend 并注册
│       └── context.py         # ContextVar 传递 request_ids / history_lengths
├── cache/
│   ├── kv_cache.py          # 分页 KV 存储 + 有效位图（按 layer/block/offset 读写）
│   ├── block_table.py       # 逻辑块表：request_id → 物理块 id 列表
│   ├── block_manager.py     # 物理块分配器：free / used 集合
│   └── paged_kv_cache.py    # 在 KVCache 之上做块级读写 + 按 token 增量分配
├── scheduler/
│   ├── scheduler.py         # 队列、块计算、admit_request / schedule(n) / 释放
│   ├── batching.py          # Batching 抽象基类：batch_schedule()
│   ├── static_batching.py   # 整批跑完才重组批（对照实现）
│   └── continuous_batching.py # 完成即补位，按 batch_size 滚动（主路径）
├── request.py               # 请求状态机（含 ERROR 态）+ finish_reason / error_reason
├── sampling/
│   └── sampler.py           # greedy / random / top-k / top-p 采样
├── detokenizer.py           # 增量解码：把逐 token 输出拼成不重复的文本增量
├── server/
│   ├── __main__.py          # 命令行入口（--model / --device / --dtype / --host / --port）
│   ├── api.py               # FastAPI 应用：/v1/chat/completions（含 SSE 流式）
│   └── schemas.py           # OpenAI 兼容的请求 / 响应 / chunk 模型
└── engine.py                # 引擎主循环 + 批输入准备 + prefill / decode 组批
tests/
├── test_engine.py           # 端到端推理冒烟脚本（构造签名已与 Engine / ModelRunner 脱节）
└── test_model_runner.py     # 早期 prefill / decode 脚本（接口已过期）
benchmarks/                  # 吞吐 / 延迟 / 显存（待实现）
examples/                    # 用法示例（待实现）
```

## 模块状态

已完成：

- [x] `ModelLoader`：HF 权重与 tokenizer 加载，`load_model(attn_implementation=...)` 可把自研 attention 注入模型
- [x] `ModelRunner`：构造时把 `minillm` backend 注册进 `transformers.AttentionInterface`，以 `attn_implementation="minillm"` 加载模型；`forward` 通过 `set_attention_context` / `reset_attention_context` 把本批元数据交给 attention 层，`use_cache=False`
- [x] **attention backend 注册链路**：`create_minillm_attention_backend` 把 `[B, H, T, D]` 的 Q/K/V 拆成逐请求视图，转调 `PagedAttention.forward`，并校验 batch size、序列长度、`request_id` 数量与唯一性
- [x] **attention context 传递**：用 `contextvars.ContextVar` 存 `request_ids` / `history_lengths`，不必把这些 per-request 元数据塞进 `model.forward` 的签名，也不必改 HF 模型代码
- [x] `Request`：`WAITING → RUNNING → FINISHED / ABORTED / ERROR` 状态机，`finish_reason` / `error_reason` 内聚到 Request
- [x] `KVCache`：分页读写 + 有效位图，越界与读未写入位置均抛错
- [x] `BlockManager`：物理块 allocate / free，块不足抛 `MemoryError`
- [x] `BlockTable`：请求到物理块的映射，拒绝重复添加同一物理块
- [x] `PagedKVCache`：在 `KVCache` 之上做块级读写，`allocate_blocks` 按 token 数**只补差额**，支持 `free_request` / `reset_request` / 读回整段 KV；已从 `engine.cache` 导出
- [x] `Scheduler`：waiting / running 双队列；`admit_request` 单请求准入（判 ABORTED、判容量、分配块、`start()`）；`schedule(n)` 最多放行 n 个；`abort_request` 支持主动取消
- [x] `Batching` 抽象基类 + `StaticBatching` / `ContinuousBatching` 两份实现，在 `Engine` 里可插拔
- [x] `Sampler`：greedy / random / top-k / top-p 四种策略，已由 `Engine.step` 调用
- [x] `Engine`：`add_request` / `step` / `generate` / `generate_stream`，单请求生成流程完整
- [x] `Detokenizer`：按 token 增量解码，遇到不完整字节对（以替换字符 U+FFFD 结尾）先压住、等 `flush()` 补齐
- [x] `server`：FastAPI + `/v1/chat/completions`，支持非流式与 SSE 流式、`stream_options.include_usage`
- [x] 批输入准备：`prepare_batch_inputs`（按 `padding_side` 补齐并堆批）、`get_last_token_logits`、`prepare_decode_attention_mask`、`prepare_decode_position_ids`

部分完成：

- [~] **`PagedAttention`**：GQA 映射与 `q @ k.T * scale → softmax → @ v` 的主干写完了，但 `forward` 里返回值的变量名写错（`output` / `outputs`），多 head 时必抛 `AttributeError`；且三重 Python 循环，性能远不及 HF 前向
- [~] **新 attention 链路与引擎的对接**：attention 层已经换血，但 `Engine.step` / `server/api.py` / `tests` 还按旧签名调用 `ModelRunner`，实际跑不起来
- [~] `Qwen3Attention` 适配层：`engine/model/models/qwen3.py` 写了另一条「继承式」改造路线（直接替换 `Qwen3Attention` 模块），但全仓库没有任何地方 import 它，且 `batch_size != 1` 时直接 `NotImplementedError`——目前是废弃支线
- [~] 连续批处理：调度侧（批次保持、完成即补位、`batch_size` 上限）已实现；decode 组依赖的 `merge_batch_kv_cache` 还没写
- [~] `Scheduler` 的块数预估：仍按 `ceil((prompt_len + max_tokens) / block_size)` 预留最坏情况，滚动批处理下会明显压低并发度

待实现：

- [ ] 把 `Engine` / `server/api.py` / `tests` 全部对齐新的 `ModelRunner` 签名（构造补 `paged_attention`，前向改成 `request_ids` / `history_lengths`）
- [ ] 修掉 `Engine.merge_batch_kv_cache` 的悬空调用——换成新的分页路径后它应当直接消失
- [ ] 修 `PagedAttention.forward` 的返回值 bug，并把它改成按 block 批量 gather 的张量运算
- [ ] per-step 的 token budget 与抢占：现在只按请求数（`batch_size`）限流，没有按 token 预算控制
- [ ] 采样参数打通到请求边界（`temperature` / `top_p` 一路传到 `Sampler.sample`）
- [ ] 单元测试补齐（`test_kv_cache.py`、`test_scheduler.py`、`test_concurrency.py` 目前为空），以及 `PagedKVCache` / `PagedAttention` / attention backend 的单测
- [ ] 对照测试（vs 参考实现，比对 greedy 输出一致性）
- [ ] Benchmark：吞吐、TTFT、显存占用

## 快速开始

依赖已全部声明在 `pyproject.toml`（torch / torchvision / torchaudio 走 `pytorch-cu134` 索引，另有 transformers、accelerate、fastapi、pydantic、uvicorn），Python 3.11+（见 `.python-version`）。注意 `transformers` 版本要足够新，`AttentionInterface` 与 `attn_implementation` 自定义 backend 依赖它：

```bash
uv sync
```

**方式一：起 HTTP 服务**（目标形态，当前需先按「已知事项」前两条修好构造与签名）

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

**方式二：端到端脚本**（需先修好构造参数）

```bash
uv run python tests/test_engine.py
```

需要 GPU 和一份 HF 格式的小模型权重。脚本里写死了 `model_path`（默认 `D:\Develop\Models\Qwen3-0.6B`）以及 KV 形状参数（`num_layers=28`、`num_kv_heads=8`、`head_dim=64`，对应 Qwen3-0.6B），换模型时要一起改。

> 注意：当前 commit 上这条链路是断的。`ModelRunner.__init__` 现在要求传入 `paged_attention`，而 `server/api.py` 与 `tests/test_engine.py` 都还只传 `model_path` / `device` / `dtype`，会在启动阶段抛 `TypeError`；即便补上，`Engine.step` 传给 `forward` 的仍是旧的 `past_key_values` / `position_ids` 位置参数，与新的 `request_ids` / `history_lengths` 语义不符。

## 设计说明

**KVCache 布局**
物理 KV 内存一次性预分配为 `(num_layers, num_blocks, block_size, num_kv_heads, head_dim)`，key / value 各一份。`cache_valid` 是 `(num_layers, num_blocks, block_size)` 的布尔位图，按 token 槽位标记是否已写入；写入前清位、写入后置位，读到未写入的槽位直接抛错。`reset_block` 只清位图、不搬数据，块归还后即可复用——块分配因此不必关心层和头，只做纯粹的槽位簿记。

**PagedKVCache：把「块」变回「token」**
`KVCache` 只认 `(layer, block_id, offset)`，调用方却只知道「这是第几个 token」。`PagedKVCache` 就是这层翻译：`token_position // block_size` 得到逻辑块下标，`% block_size` 得到块内偏移，再经 `BlockTable` 查到物理块 id。`allocate_blocks(request_id, num_tokens)` 的关键是**只补差额**——先用 `ceil(num_tokens / block_size)` 算出应需块数，减去已有块数，才向 `BlockManager` 申请。所以 `write_tokens` 在每写一批 token 时调它也不会重复吃块，块是随生成逐步长出来的，而不是开跑就按 `max_tokens` 占满。`free_request` 的顺序是「清位图 → 删映射 → 还块」，先清位再还块，避免还回去的脏块被下一个请求读到旧数据。

**PagedAttention：手写 attention 与 GQA 映射**
`__post_init__` 里从 `ModelRunner` 读出 `num_attention_heads` / `num_key_value_heads` / `head_dim`，据此算出 `groups = num_attention_heads // num_key_value_heads`，并按 `groups` 与 kv head 数把模型归类成 MHA（`groups == 1`）、MQA（`num_key_value_heads == 1`）、GQA（其余）。`get_kv_head_index` 就是 GQA 的核心一行：多个 query head 共享同一个 kv head，第 i 个 query head 用第 `i // groups` 个 kv head。`forward` 先把本层的 K/V 通过 `write_tokens` 写进分页缓存，再用 `read_tokens` 读回整段历史，然后对每个 query position 构造 causal mask 并完成 `q @ k.T * scale → softmax → @ v`。

**用 AttentionInterface 接管 HF 的 attention**
不想 fork transformers，也不想改模型源码，所以走官方扩展点：`ModelRunner.__init__` 里调 `AttentionInterface.register("minillm", minillm_backend)`，再用 `AutoModelForCausalLM.from_pretrained(..., attn_implementation="minillm")` 加载模型，HF 就会把每一层的 attention 调用转给我们的函数。注册的闭包持有同一个 `PagedAttention` 实例，块表因此在整个模型里是共享的。

**为什么用 ContextVar 传 request 元数据**
HF 的 attention backend 签名是固定的 `(module, query, key, value, attention_mask, dropout, scaling)`，没有位置再塞 `request_id` 和 `history_length`。硬塞进 `kwargs` 要改调用方，改模型代码；用 `contextvars.ContextVar` 则在 `ModelRunner.forward` 里 `set`、在 backend 里 `get`，结束时 `reset` 回原 token。它天然按调用栈生效，不需要全局变量，也不会在并发协程间串味。

**BlockManager**
`free_block` / `used_block` 两个集合管理物理块。`allocate(n)` 在空闲块不足时抛 `MemoryError`；`free(block_ids)` 要求传入的块都在已使用集合中，避免重复归还把块「超卖」。返回 list 而非 set，保证块顺序稳定、便于与 BlockTable 的追加顺序对应。

**BlockTable**
请求到物理块 id 列表的映射。同一请求内重复添加同一物理块会被拒绝——这是分页复用的不变量：一个请求的块序列里不能自我重叠。块列表空了就把整个请求从表里摘掉。

**Request 状态机**
`WAITING → RUNNING → FINISHED / ABORTED / ERROR`。只有 RUNNING 状态允许追加 token：对 WAITING 追加说明调度流有问题，对 FINISHED / ABORTED / ERROR 追加会污染已结束的序列，都直接抛错。是否结束由 `Request.is_finished(token, eos_token)` 统一判断：命中 EOS 置 `finish_reason="stop"`，达到 `max_tokens` 置 `"length"`。

**Scheduler**
`waiting_queue` / `running_queue` 两个 deque，职责收敛为「准入 + 记账」：`admit_request` 处理单个请求——已 ABORTED 直接拒；所需块数超过总容量就标 ERROR 拒；空闲块不够就拒（不分配）；够就 `allocate` + 写 `BlockTable` + `start()` + 进运行队列。`schedule(n)` 在其上做批量放行，最多 n 个，用 `max_times = len(waiting) + 100` 的上限防止「全都分配不到」时死循环。把「放行几个」交给上层批策略决定，是连续批处理能滚动补位的前提。

**Batching：从静态到连续**
`Batching` 是只有一个方法 `batch_schedule()` 的抽象基类，`Engine` 只依赖这个接口（构造时注入），所以批策略随时可替换、也可拿来对照。

`StaticBatching`：只要 `current_batch` 里还有 RUNNING 的请求就原样返回整批，等全部结束才清空重排。吞吐上限就是「最慢的那个请求」，实现简单、行为可预期。

`ContinuousBatching`：每一步都重新对齐批次——先剔除已不在 `running_queue` 的请求，保住还在跑的；再按 `batch_size - len(current_batch)` 向 `Scheduler.schedule(n)` 要新请求；最后把 `running_queue` 里还没进批的请求补进剩余空位。关键在于「完成一个、立刻补一个」。`batch_size` 在 `server/api.py` 里设为 16。

**Engine：批输入准备**
批处理最难的不是「拼 batch」，而是让 padding 不污染结果。`prepare_batch_inputs` 以批内最长 prompt 为基准补齐：`padding_side` 为 `left` 时 pad 在前、mask 是 `[0…0, 1…1]`；否则 pad 在后、mask 是 `[1…1, 0…0]`。`get_last_token_logits` 据此取位置——left padding 下有效 token 挤在序列末尾，直接取 `logits[:, -1, :]`；right padding 下按 `attention_mask.sum(-1) - 1` 逐行取。这几处必须共用同一套 padding 约定，否则 logits 会错位。

**流式输出与增量解码**
流式不能每个 token 都整段重新 decode 后发出去，否则会重复且产生大量无效字符。`Detokenizer` 记录已解码的全量文本和已发出的文本，`push(token_id)` 只返回「新解码结果比已发出部分多出来的那一段」，`flush()` 在结束时把尾部残差补齐。解码结果若以替换字符（U+FFFD）结尾，说明当前 token 只给出了多字节字符的前半段字节，此时先不推、也不推进 `emitted_text`，等下一个 token 补齐后再发。

**OpenAI 兼容服务层**
`schemas.py` 用 pydantic 定义请求与响应模型，`api.py` 只做协议转换和 SSE 拼装，业务全部委托给 `Engine`。流式响应遵循 OpenAI 的 chunk 顺序：先一个只含 `role` 的 delta，随后若干 `content` delta，最后一个带 `finish_reason` 的空 delta，若开了 `include_usage` 再补一个只带 `usage` 的 chunk。

## Roadmap

1. 修通 `ModelRunner` 与 `Engine` / `server/api.py` / `tests` 的签名错位，让新建的分页 attention 链路真正跑起来
2. 修掉 `PagedAttention.forward` 的返回值 bug（`output` / `outputs` 混用），补最小单测锁住形状
3. 清理为旧 KV 路径服务的死代码：`merge_batch_kv_cache` 的调用、`Engine.kv_cache` 里存 `past_key_values` 的分支、`models/qwen3.py` 这条废弃支线
4. 把 `PagedAttention.forward` 的三重循环改成按 block 批量 gather 的张量运算，否则接进去会比现在还慢
5. per-step 的 token budget 与抢占式调度，取代「只按请求数限流」
6. 采样参数打通到请求边界（HTTP 的 `temperature` / `top_p` 一路传到 `Sampler.sample`）
7. 块数预估改为按需增量分配，不再按 `max_tokens` 预留最坏情况
8. 补齐单测 + 对照测试 + Benchmark（吞吐 / TTFT / 显存）
9. Server 层去掉硬编码：模型名、KV 形状都改成从模型配置里读

## 已知事项

- **`ModelRunner` 构造签名已变，调用方没跟上**：`engine/model/runner.py:16` 的 `__init__(self, model_path, paged_attention, device="cuda", dtype=torch.float16)` 里 `paged_attention` 是必填位置参数，但 `engine/server/api.py:27` 与 `tests/test_engine.py:19` 仍按 `model_path` / `device` / `dtype` 三个关键字构造，服务一启动就 `TypeError: missing 1 required positional argument: 'paged_attention'`。这是当下第一优先级。
- **`ModelRunner.forward` 签名已变，`Engine` 仍按旧参传**：新签名是 `forward(input_ids, attention_mask, request_ids, history_lengths, position_ids=None)`，而 `engine/engine.py:168` 只传两个参数、`:200` 仍传 `(input_ids, attention_mask, past_key_values, position_ids)`——`past_key_values` 会被当成 `request_ids` 塞进 `set_attention_context`，`position_ids` 会被当成 `history_lengths`，语义完全错位。
- **`Engine.merge_batch_kv_cache` 仍然只有调用、没有定义**（`engine/engine.py:199`，全仓库无实现）：任何请求走到 decode 分支都会抛 `AttributeError`。换成新的分页路径后这个方法本不该再存在，应当在重构中删掉调用。
- **`PagedAttention.forward` 返回值变量名写错**：`engine/attention/paged_attention.py:118` 写的是 `output=torch.stack(head_outputs)`，下一行却判断 `outputs.shape[0] == 1`——`outputs` 是第 92 行初始化的空 list，没有 `.shape`。只要 `num_tokens == 1`（即 decode 阶段），这里必抛 `AttributeError: 'list' object has no attribute 'shape'`；多 token 的 prefill 则直接落到 `return outputs`（空 list）。
- **`PagedAttention.forward` 只保留最后一个位置的输出**：`head_outputs` 在 query 循环内部重新初始化，循环结束后 stack 的只是最后一个 query position 的各 head 结果。multi-token prefill 的正确返回值应是 `[T, H, D]`，现在拿不到。
- **`Qwen3Attention` 是未接入的废弃支线**：`engine/model/models/qwen3.py` 全仓库没有任何 import，且 `batch_size != 1` 时直接抛 `NotImplementedError("当前 PagedAttention 尚未实现多 Request Batch")`。真正生效的是 `attention/backends/minillm_backend.py` 那条注册路线，这个文件要么接入要么删掉，留着容易误导。
- **`use_cache=False` 但 `Engine` 还在读 `outputs.past_key_values`**：`engine/model/runner.py:81` 明确关掉了 HF 的 KV 回传，而 `engine/engine.py:176` 与 `:223` 仍在 `for k_v in outputs.past_key_values` 上切片存 KV。即便签名对齐，这两处也会拿到 `None` 直接炸。整套 `Engine.kv_cache`（`dict` 存 HF `past_key_values`）在新链路下已经过时。
- **三个包缺 `__init__.py`**：`engine/scheduler/`、`engine/attention/backends/`、`engine/model/models/` 都只有 `.py` 文件。Python 3 会当命名空间包，import 目前能跑，但打包（wheel 不收录命名空间包）或静态检查时会出问题。
- **`PagedAttention.__post_init__` 会覆盖构造参数**：`num_attention_heads` / `num_key_value_heads` / `head_dim` / `scale` / `groups` / `attention_type` 都声明成必填字段，但 `__post_init__` 立刻从 `model_runner` 重算并覆盖。传错值不会报错、只会被静默丢掉，字段应改为 `field(init=False)` 或直接做成属性。
- **attention 路径仍是逐 token 的 Python 循环**：`minillm_backend` 逐 batch、逐层调用 `PagedAttention.forward`，后者外层遍历 query position、中层遍历 attention head，每次 `read_tokens` 还对每个 token 位置逐次 `read_kvcache`。prefill 第 p 个位置要重读前 p 个 token，整体 O(n²) 次小块读取——接进引擎后性能会明显差于原来的 HF 前向，必须改成按 block 批量 gather。
- **`request.error` 仍是方法不是字段**：`Request` 里有 `error()` 方法与 `error_reason` 字段，但 `engine/engine.py:237` 和 `:258` 仍写 `raise RuntimeError(request.error)`，抛出的是方法对象而非错误文本。
- **padding 约定是隐式依赖**：`ModelLoader.load_tokenizer` 没有设置 `padding_side`，而 Qwen 的 `tokenizer_config.json` 里没有这个字段，实际会回落到 HF 默认的 `right`。引擎里 left / right 两套分支都还在，但只有 right 会被走到。
- **`temperature` 仍是「通而不达」**：`Engine.step` 把 temperature 传给 `Sampler.sample`，但 `strategy` 始终取默认的 `"greedy"`，而 greedy 分支根本不看 temperature；`server/api.py` 也没从请求体里往下传。实际永远是 greedy。
- **批处理只按请求数限流**：`ContinuousBatching` 用 `batch_size`（16）控制批大小，没有考虑每条请求的 token 长度差异，也就是缺少 vLLM 的 token budget 机制。
- 块数按 `ceil((prompt_len + max_tokens) / block_size)` 预留最坏情况，滚动补位时一个请求会长期占着它可能用不完的块，压制并发。
- **server 里有硬编码**：响应里的 `model` 字段固定写成 `"Qwen3-0.6B"`，KV 的 `num_layers=28` / `num_kv_heads=8` / `head_dim=64` 与 `num_blocks=128` / `block_size=16` 也是写死的，换模型必须改代码。
- **`tests/test_engine.py` 与 `Engine` 脱节**：`Engine` 现在把 `batching` 作为必填 dataclass 字段，脚本仍只传 `model_runner` / `scheduler`，会抛 `TypeError`。
- `ModelRunner` 把整个模型跑在 `device` 上，`attention_mask` 每步都在 CPU / GPU 间搬运，后续可优化。
- `tests/test_model_runner.py` 是重构前写的，调用的 `runner.load_model()` 已不存在，目前无法运行。
- `benchmarks/`、`examples/` 仍是空文件。

## License

MIT
