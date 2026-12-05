
import uuid
import time
from fastapi import FastAPI,Request
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager
from starlette.concurrency import run_in_threadpool

from engine.engine import Engine
from engine.sampling import Sampler
from engine.model.loader import ModelLoader
from engine.scheduler.scheduler import Scheduler
from engine.scheduler.continuous_batching import ContinuousBatching
from engine.model.runner import ModelRunner
from engine.cache.kv_cache import KVCache
from engine.cache.paged_kv_cache import PagedKVCache
from engine.cache.block_manager import BlockManager
from engine.cache.block_table import BlockTable
from .schemas import ChatCompletionRequest,ChatCompletionMessage,ChatCompletionChoice,UsageInfo,ChatCompletionResponse,ChatCompletionDelta,ChatCompletionChunkChoice,ChatCompletionChunk

def create_app(model_path, device, dtype, num_blocks=128, block_size=16,strategy="greedy"):
    @asynccontextmanager
    async def lifespan(app: FastAPI):

        cfg = ModelLoader(model_path, device, dtype).load_config()

        num_layers = cfg.num_hidden_layers
        num_kv_heads = cfg.num_key_value_heads
        head_dim = getattr(cfg, "head_dim", None) or (
            cfg.hidden_size // cfg.num_attention_heads
        )

        kv_cache = KVCache(
            num_blocks=num_blocks,
            block_size=block_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )

        # 物理块数必须与 KVCache 一致
        block_manager = BlockManager(num_block=num_blocks)
        block_table = BlockTable()
        #初始化Paged KV Cache
        paged_kv_cache=PagedKVCache(
            block_manager=block_manager,
            block_table=block_table,
            kv_cache=kv_cache,
        )

        # 初始化 Scheduler
        scheduler = Scheduler(
            paged_kv_cache=paged_kv_cache
        )

        # 初始化 ModelRunner
        model_runner = ModelRunner(
            model_path=model_path,
            paged_kv_cache=paged_kv_cache,
            device=device,
            dtype=dtype
        )

        #初始化 ContinuousBatching
        continuousBatching=ContinuousBatching(
            scheduler=scheduler,
            batch_size=16
        )

        # 初始化 Sampler
        sampler=Sampler()

        # 初始化 Engine
        engine = Engine(
            model_runner=model_runner,
            scheduler=scheduler,
            batching=continuousBatching,
            sampler=sampler
        )

        app.state.engine = engine

        print("服务启动")

        yield
        # 服务关闭时执行
        print("服务关闭")
    app = FastAPI(lifespan=lifespan)
    
    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest, http_request: Request):
        engine = http_request.app.state.engine
        prompt = engine.model_runner.tokenizer.apply_chat_template(
        request.messages,
        tokenize=False,
        add_generation_prompt=True
        )

        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        object = "chat.completion"
        created = int(time.time())
        model_name = "Qwen3-0.6B"

        if request.stream:
            include_usage = bool(
                request.stream_options and request.stream_options.include_usage
            )
            request_obj = await run_in_threadpool(
                engine.create_request, prompt, request.max_tokens
            )
            return StreamingResponse(
                stream_response(
                    engine, request_obj, http_request,
                    response_id, created, model_name,
                    temperature=request.temperature,
                    include_usage=include_usage
                ),
                media_type="text/event-stream",
                headers={"X-Request-Id": str(request_obj.request_id)}
            )

        else:
            request_obj = await run_in_threadpool(
                engine.create_request, prompt, request.max_tokens
            )
            outputs, finish_reason, prompt_tokens, completion_tokens = await run_in_threadpool(
                engine.generate,
                prompt,
                request.max_tokens,
                request.temperature,
                "greedy",
                request_obj,
            )
        total_tokens = prompt_tokens + completion_tokens
        choices = [
        ChatCompletionChoice(
            index=0,
            message=ChatCompletionMessage(
                role="assistant",
                content=outputs
            ),
            finish_reason=finish_reason
        )
        ]   

        usage = UsageInfo(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens
        )
        chat_completion_response=ChatCompletionResponse(
                                                        id=response_id,
                                                        object=object,
                                                        created=created,
                                                        model=model_name,
                                                        choices=choices,
                                                        usage=usage,
                                                        request_id=request_obj.request_id
                                                        )
        return chat_completion_response

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel_request(request_id: int, http_request: Request):
        engine = http_request.app.state.engine
        cancelled = await run_in_threadpool(engine.abort_request, request_id)
        return {"request_id": request_id, "cancelled": bool(cancelled)}

    async def stream_response(engine, request_obj, http_request, response_id, created,
                             model_name, temperature=1.0, strategy=strategy,
                             include_usage=False):
        prompt_tokens = int(request_obj.prompt_token_ids.numel())
        completion_tokens = 0
        finish_reason = None
        _exhausted = object()

        def _advance(generator):
            try:
                return next(generator)
            except StopIteration:
                return _exhausted

        def make_chunk(delta_content=None, role=None, fr=None, usage=None, no_choices=False):
            if no_choices:
                return ChatCompletionChunk(
                    id=response_id, created=created, model=model_name,
                    choices=[], usage=usage
                )
            return ChatCompletionChunk(
                id=response_id, created=created, model=model_name,
                choices=[ChatCompletionChunkChoice(
                    index=0,
                    delta=ChatCompletionDelta(role=role, content=delta_content),
                    finish_reason=fr,
                )],
            )

        generator = engine.stream_request(request_obj, temperature, strategy)
        try:
            chunk = make_chunk(role="assistant")
            yield f"data: {chunk.model_dump_json()}\n\n"

            while True:
                if await http_request.is_disconnected():
                    return

                event = await run_in_threadpool(_advance, generator)
                if event is _exhausted:
                    break

                completion_tokens = event["completion_tokens"]

                if event["text"] is None:
                    finish_reason = event["finish_reason"]
                    continue

                chunk = make_chunk(delta_content=event["text"])
                yield f"data: {chunk.model_dump_json()}\n\n"
        finally:
            # 客户端断开 / 消费方提前退出 / 异常都走这里。
            # 未启动的生成器不会响应 close() 的 GeneratorExit，所以这里显式兜底。
            await run_in_threadpool(generator.close)
            if request_obj.status in ("WAITING", "RUNNING"):
                await run_in_threadpool(engine.abort_request, request_obj.request_id)

        chunk = make_chunk(fr=finish_reason)
        yield f"data: {chunk.model_dump_json()}\n\n"

        if include_usage:
            usage = UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            )
            chunk = make_chunk(usage=usage, no_choices=True)
            yield f"data: {chunk.model_dump_json()}\n\n"

        yield "data: [DONE]\n\n"

    return app







