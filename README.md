# MiniLLM-Engine

从 0 手写的大语言模型推理引擎（学习项目，持续开发中）。

目标是吃透 vLLM 的两项核心设计——**PagedAttention（分页 KV 缓存）** 与 **Continuous Batching（连续批处理）**，最终做出一个能同时服务多个请求、并对外暴露 OpenAI 兼容接口的小推理引擎。

当前进度：**单请求端到端生成、流式输出（SSE）、OpenAI 兼容 HTTP 服务都已跑通**；**静态批处理（static batching）的骨架已经落地**——调度器可以一次放行多个请求，`Engine.step` 把运行中的请求按 prefill / decode 分成两组，各自做一次批量前向。尚未完成的是：decode 侧的批内 KV 拼接（`merge_batch_kv_cache` 还没有实现，见「已知事项」）、真正的连续批处理，以及让自研 `KVCache` 参与 attention。

## 架构

```
        OpenAI SDK / curl
              │  POST /v1/chat/completions
              ▼
      server/api.py  ──▶ Detokenizer（增量解码，流式输出）
              │
              ▼
           Engine
              │  add_request / step / generate / generate_stream
              │  prepare_batch_inputs / get_last_token_logits
              │  prepare_decode_attention_mask / prepare_decode_position_ids
              ▼
        Scheduler ──▶ BlockManager(物理块分配)
         │     │            │
         │     └────────────┴──▶ BlockTable(请求 → 物理块)
         ▼
    ModelRunner(prefill batch / decode batch) ◀──▶ KVCache(分页 KV 存储)
         │
         ▼
      Sampler(greedy / random / top-k / top-p)
```

数据流：`Engine.add_request` 先 tokenize 得到 `prompt_token_ids` 与 `attention_mask`，封装成 `Request` 交给 `Scheduler` 排队。`Engine.step` 先调 `Scheduler.schedule()`——这一步会遍历当前等待队列，把所有「块够用」的请求一次性放行到运行队列（块不够就原地轮转，所需块数超过总容量则直接标成 `ERROR`）。随后取出运行队列里的全部请求，按 `is_prefill` 拆成两组：

- **prefill 组**：`prepare_batch_inputs` 按批内最长 prompt 补齐后堆成 `[batch, seq]`，一次前向拿到整批 logits，用 `attention_mask.sum(-1) - 1` 取出每个请求最后一个有效位置的 logits；再从 `outputs.past_key_values` 里按 `valid_len` 裁掉 padding 部分，逐请求存进 `Engine.kv_cache`。
- **decode 组**：`get_input_ids` 取每个请求的最后一个 token 拼成 `[batch, 1]`，`prepare_decode_attention_mask` / `prepare_decode_position_ids` 现算 mask 与位置，再把各请求自己的 `past_key_values` 拼成一个 batch 送入前向。

采样后各自 `append_token`，命中 EOS 或达到 `max_tokens` 就走 `finish_request` 释放块并清掉 KV 条目。

流式路径走 `Engine.generate_stream`：每产出一个 token 就交给 `Detokenizer` 增量解码，只把新增的文本片段作为事件吐出，再由 `server/api.py` 包装成 `chat.completion.chunk` 的 SSE。

## 目录结构

```
engine/
├── model/
│   ├── loader.py         # HF 权重 + tokenizer 加载（fp16 / cuda）
│   └── runner.py         # ModelRunner：prepare_input / forward（past_key_values + position_ids）
├── cache/
│   ├── kv_cache.py       # 分页 KV 存储 + 有效位图
│   ├── block_table.py    # 逻辑块表：request_id → 物理块 id 列表
│   └── block_manager.py  # 物理块分配器：free / used 集合
├── request.py            # 请求状态机（含 ERROR 态）+ finish_reason / error_reason
├── scheduler.py          # 批量放行、块计算与分配、结束 / 取消释放
├── sampling/
│   └── sampler.py        # greedy / random / top-k / top-p 采样
├── detokenizer.py        # 增量解码：把逐 token 的输出拼成不重复的文本增量
├── server/
│   ├── __main__.py       # 命令行入口（--model / --device / --dtype / --host / --port）
│   ├── api.py            # FastAPI 应用：/v1/chat/completions（含 SSE 流式）
│   └── schemas.py        # OpenAI 兼容的请求 / 响应 / chunk 模型
└── engine.py             # 引擎主循环 + 批输入准备 + prefill / decode 批前向
tests/
├── test_engine.py        # 端到端推理冒烟脚本（可用）
└── test_model_runner.py  # 早期 prefill / decode 脚本（接口已过期）
benchmarks/               # 吞吐 / 延迟 / 显存（待实现）
examples/                 # 用法示例（待实现）
```

## 模块状态

已完成：

- [x] `ModelLoader`：HF 权重与 tokenizer 加载，统一 fp16 + CUDA
- [x] `ModelRunner`：prefill / decode，`past_key_values` 透传，`inference_mode` 下前向
- [x] `Request`：`WAITING → RUNNING → FINISHED / ABORTED / ERROR` 状态机，`finish_reason` / `error_reason` 都内聚到 Request 自己身上
- [x] `KVCache`：分页读写 + 有效位图，越界与读未写入位置均抛错
- [x] `BlockManager`：物理块 allocate / free，块不足抛 `MemoryError`
- [x] `BlockTable`：请求到物理块的映射，拒绝重复添加同一物理块
- [x] `Scheduler`：waiting / running 双队列；`schedule()` 一次遍历等待队列批量放行；`abort_request` 支持主动取消
- [x] `Sampler`：greedy / random / top-k / top-p 四种策略，已由 `Engine.step` 调用
- [x] `Engine`：`add_request` / `step` / `generate`，单请求端到端生成可跑通
- [x] `Detokenizer`：按 token 增量解码，遇到不完整字节对（解码结果以替换字符 U+FFFD 结尾）先压住，等 `flush()` 补齐
- [x] `Engine.generate_stream`：以生成器形式逐步产出文本增量与 token 计数
- [x] `server`：FastAPI + `/v1/chat/completions`，支持非流式与 SSE 流式、`stream_options.include_usage`
- [x] 批输入准备：`prepare_batch_inputs`（按 `padding_side` 补齐并堆批）、`get_last_token_logits`、`prepare_decode_attention_mask`、`prepare_decode_position_ids`

部分完成：

- [~] 静态批处理：调度器已能批量放行，`step()` 已按 prefill / decode 分组做批量前向；但 decode 组依赖的 `merge_batch_kv_cache` 还没实现，见「已知事项」
- [~] `Scheduler` 的块数预估：仍按 `ceil((prompt_len + max_tokens) / block_size)` 预留最坏情况，批处理下会明显低估可并发的请求数

待实现：

- [ ] `Engine.merge_batch_kv_cache`：把各请求的 `past_key_values` 拼成批内统一张量（当前只有调用、没有定义）
- [ ] 真正的连续批处理：目前一个 step 只能做「一次 prefill 批 + 一次 decode 批」，还没有 per-step 的 token budget、抢占与 in-flight 插队
- [ ] 把自研 `KVCache` 接入前向计算：KV 仍走 HF 的 `past_key_values`，分页缓存只做分配与释放
- [ ] 采样参数打通到请求边界
- [ ] 单元测试补齐（`test_kv_cache.py`、`test_scheduler.py`、`test_concurrency.py` 目前为空）
- [ ] 修好 `test_model_runner.py`（仍调用已不存在的 `runner.load_model()`）
- [ ] 对照测试（vs 参考实现，比对 greedy 输出一致性）
- [ ] Benchmark：吞吐、TTFT、显存占用

## 快速开始

依赖已全部声明在 `pyproject.toml`（torch / torchvision / torchaudio 走 `pytorch-cu134` 索引，另有 transformers、accelerate、fastapi、pydantic、uvicorn），Python 3.11+（见 `.python-version`）：

```bash
uv sync
```

**方式一：端到端脚本**

```bash
uv run python tests/test_engine.py
```

这是当前最直接的冒烟测试：**需要 GPU 和一份 HF 格式的小模型权重**。脚本里写死了 `model_path`（默认 `D:\Develop\Models\Qwen3-0.6B`）以及 KV 形状参数（`num_layers=28`、`num_kv_heads=8`、`head_dim=64`，对应 Qwen3-0.6B），换模型时要一起改。运行后会打印生成结果，以及 waiting / running 队列长度、free / used 块数、KV 缓存条目数，可直接用来检查资源是否泄漏。

**方式二：起 HTTP 服务**

```bash
uv run python -m engine.server --model "D:/Develop/Models/Qwen3-0.6B" --device cuda --dtype float16 --port 8000
```

`--dtype` 可选 `float16` / `float32` / `bfloat16`，`--host` 默认 `0.0.0.0`。服务启动时在 lifespan 里一次性构建好 ModelRunner、KVCache、BlockManager、BlockTable、Scheduler、Sampler 和 Engine，之后每个请求复用同一个 Engine。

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

> 注意：受「已知事项」第一条影响，当前 commit 上请求走完 prefill 后的第一个 decode step 会因缺少 `merge_batch_kv_cache` 而报 `AttributeError`。冒烟脚本能否跑通，取决于你本地是否已经补上了这个方法。

## 设计说明

**KVCache 布局**
物理 KV 内存一次性预分配为 `(num_layers, num_blocks, block_size, num_kv_heads, head_dim)`，key / value 各一份。`cache_valid` 是 `(num_layers, num_blocks, block_size)` 的布尔位图，按 token 槽位标记是否已写入；写入前清位、写入后置位，读到未写入的槽位直接抛错。`reset_block` 只清位图、不搬数据，块归还后即可复用——块分配因此不必关心层和头，只做纯粹的槽位簿记。

**BlockManager**
`free_block` / `used_block` 两个集合管理物理块。`allocate(n)` 在空闲块不足时抛 `MemoryError`；`free(block_ids)` 要求传入的块都在已使用集合中，避免重复归还把块「超卖」。返回的是 list 而非 set，保证块顺序稳定、便于与 BlockTable 的追加顺序对应。

**BlockTable**
请求到物理块 id 列表的映射。同一请求内重复添加同一物理块会被拒绝——这是分页复用的不变量：一个请求的块序列里不能自我重叠。

**Request 状态机**
`WAITING → RUNNING → FINISHED / ABORTED / ERROR`。只有 RUNNING 状态允许追加 token：对 WAITING 追加说明调度流有问题，对 FINISHED / ABORTED / ERROR 追加会污染已结束的序列，都直接抛错。这一版把「是否结束」收进了 `Request.is_finished(token, eos_token)`：命中 EOS 时置 `finish_reason="stop"`，达到 `max_tokens` 置 `"length"`，退出原因与状态判断在同一处产生，避免引擎侧两套分支打架。块容量不足时调度器调 `request.error()` 把请求标成 ERROR 并写 `error_reason`，这是「不可恢复失败」，与用户主动取消的 ABORTED 区分开。

**Scheduler**
`waiting_queue` / `running_queue` 两个 deque。`schedule()` 不再只放行一个请求：它先记下当前等待队列长度 `n`，然后循环 `n` 次，对队首请求依次判断——已 ABORTED 的直接丢弃；所需块数超过总容量（不可恢复）就出队并标记 ERROR；块不够则 `popleft` 后 `append` 回队尾，让后面的小请求有机会先上；块够就分配并 `start()` 进运行队列。这种「一次调度尽可能填满」的做法是静态批处理的基础。`get_next_requests()` 直接返回运行队列的列表快照用于组批；`finish_request` / `release_request` 先释放块再切状态，避免释放失败时状态已不可回滚。

**Sampler**
`sample()` 按 `strategy` 分发到四种实现：`greedy` 直接 argmax；`random` 用 `logits / temperature` 后 softmax，再 `multinomial` 采样；`top-k` 先 `topk` 取前 k 个，其余位置置 `-inf` 再走随机采样；`top-p`（核采样）按概率降序累积，把累积概率超过 p 的位置屏蔽，但强制保留最高概率项（`remove_mask[..., 0] = False`，用 `...` 以便同时兼容一维与二维 logits），避免阈值过小时整行被清空。非法策略、`temperature <= 0`、`top_k` 非正整数、`top_p` 越界都会直接抛 `ValueError`。

**Engine：批输入准备**
批处理最难的不是「拼 batch」，而是让 padding 不污染结果。`prepare_batch_inputs` 以批内最长 prompt 为基准补齐：`padding_side` 为 `left` 时 pad 在前、mask 是 `[0…0, 1…1]`；否则 pad 在后、mask 是 `[1…1, 0…0]`。`get_last_token_logits` 据此取位置——left padding 下有效 token 都挤在序列末尾，直接取 `logits[:, -1, :]`；right padding 下要按 `attention_mask.sum(-1) - 1` 逐行取。prefill 的 KV 也要按同样规则裁：left padding 取 `[:, :, -valid_len:, :]`，right padding 取 `[:, :, :valid_len, :]`，把 pad 槽位扔掉后再单独存起来。这几处必须共用同一套 padding 约定，否则 logits 和 KV 会错位。

**Engine：decode 组批**
decode 阶段每个请求只送一个 token，但历史长度各不相同，所以 mask 要按批内最大长度统一：先把各请求的历史长度（从 `kv_cache[id][0][0].shape[2]` 读出）对齐，短的前面补 0、末尾接一个 1 表示当前 token；`position_ids` 取各自的 `seq_len`，保证不同长度的请求在同一批里位置编码仍然正确。最后要把各请求的 `past_key_values` 拼成一个批内张量送入前向——这一步即 `merge_batch_kv_cache`，目前尚未实现。

**Engine：单请求路径**
`generate()` 用 `while request.status in ("WAITING", "RUNNING")` 自旋推进，返回 `(文本, finish_reason, prompt_tokens, completion_tokens)` 四元组，恰好够拼一个 OpenAI 响应。

**流式输出与增量解码**
流式不能每个 token 都整段重新 decode 后发出去，否则会重复且产生大量无效字符。`Detokenizer` 记录已解码的全量文本和已发出的文本，`push(token_id)` 只返回「新解码结果比已发出部分多出来的那一段」，`flush()` 在结束时把尾部残差补齐。这一版还加了不完整字节对保护：解码结果若以替换字符（U+FFFD）结尾，说明当前 token 只给出了多字节字符的前半个字节，此时先不推、也不推进 `emitted_text`，等下一个 token 补齐后再发，避免把乱码推到前端。

**OpenAI 兼容服务层**
`schemas.py` 用 pydantic 定义了请求与响应模型（`ChatCompletionRequest` / `ChatCompletionResponse` / `ChatCompletionChunk` 等），`api.py` 只做协议转换和 SSE 拼装，业务全部委托给 `Engine`。这样 HTTP 层可替换、可单测，引擎本身不依赖 Web 框架。流式响应遵循 OpenAI 的 chunk 顺序：先一个只含 `role` 的 delta，随后若干 `content` delta，最后一个带 `finish_reason` 的空 delta，若开了 `include_usage` 再补一个只带 `usage` 的 chunk。

## Roadmap

1. 补上 `merge_batch_kv_cache`，让 decode 组批真正跑通
2. 从静态批处理走向连续批处理：per-step 的 token budget、in-flight 插队、抢占
3. 自研 `KVCache` 接入 attention，替换 HF 的 `past_key_values`
4. 采样参数打通到请求边界（HTTP 的 `temperature` / `top_p` 一路传到 `Sampler.sample`）
5. 块数预估改为按需增量分配，不再按 `max_tokens` 预留最坏情况
6. Server 层去掉硬编码：模型名、KV 形状都改成从模型配置里读
7. 对照测试 + Benchmark（吞吐 / TTFT / 显存）

## 已知事项

- **`Engine.merge_batch_kv_cache` 只有调用、没有定义**（`engine/engine.py:203`，全仓库无实现）：decode 组批在这一步会抛 `AttributeError`。也就是说当前 commit 的批处理只能在 prefill 阶段成立，任何请求走到第二个 step 就会失败。这是当下最该先补的一块。
- **`request.error` 已被改名**：`Request` 里现在只有 `error_reason` 字段和 `error()` 方法，但 `engine/engine.py:241` 和 `:262` 仍写 `raise RuntimeError(request.error)`，拿到的是方法对象而非错误信息，异常时看不到真实原因。
- **传入的 `position_ids` 会被覆盖**：`ModelRunner.forward` 开头无条件重算了一遍 `position_ids`，紧接着的 `if position_ids is None` 成了死代码。`Engine.prepare_decode_position_ids` 算好的结果因此被丢弃——批内长度不一时位置编码会错。
- **padding 约定变成隐式依赖**：`ModelLoader.load_tokenizer` 不再设置 `padding_side = "left"`，而 Qwen 的 `tokenizer_config.json` 里没有这个字段，实际会回落到 HF 默认的 `right`。引擎里 left / right 两套分支都还在，但只有 right 会被走到；一旦换一个自带 `padding_side="left"` 的 tokenizer，`prepare_input` 与 `prepare_batch_inputs` 的行为就会不一致。
- **`temperature` 仍是「通而不达」**：`Engine.step` 把 temperature 传给了 `Sampler.sample`，但 `strategy` 始终取默认的 `"greedy"`，而 greedy 分支根本不看 temperature；`server/api.py` 也没从请求体里往下传。实际永远是 greedy。
- **静态批处理 ≠ 连续批处理**：一个 step 里只做「一次 prefill 批 + 一次 decode 批」，新请求要等下一次 `schedule()` 才能进入；没有 token budget、没有抢占、也没有「请求完成即刻腾出位置给新请求」的机制。
- 自研 `KVCache` 仍只做块簿记，真正的 KV 数据还在 HF 的 `past_key_values` 里，显存不受分页管理。
- 块数按 `ceil((prompt_len + max_tokens) / block_size)` 预留最坏情况，批处理下并发度被严重低估：一个 `max_tokens=512` 的短问答会占掉它可能永远用不完的块。
- **server 里有硬编码**：响应里的 `model` 字段固定写成 `"Qwen3-0.6B"`，KV 的 `num_layers=28` / `num_kv_heads=8` / `head_dim=64` 与 `num_blocks=128` / `block_size=16` 也是写死的，换模型必须改代码。
- `ModelRunner` 把整个模型跑在 `device` 上，`attention_mask` 每步都在 CPU / GPU 间搬运，后续可优化。
- `tests/test_model_runner.py` 是重构前写的，调用的 `runner.load_model()` 已不存在，目前无法运行；`tests/test_engine.py` 里也还多此一举地单独 `new` 了一次 `ModelLoader` 并重复加载权重。
- `benchmarks/`、`examples/` 仍是空文件。

## License

MIT
