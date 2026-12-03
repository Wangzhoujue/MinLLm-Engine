
from contextvars import ContextVar

# 当前 Batch 的请求 ID
_request_ids = ContextVar("request_ids", default=None)

# 当前 Batch 中每个请求的历史 KV 长度
_history_lengths = ContextVar("history_lengths", default=None)


def set_attention_context(request_ids, history_lengths):
    request_token = _request_ids.set(request_ids)
    history_token = _history_lengths.set(history_lengths)

    return request_token, history_token


def get_attention_context():
    return (
        _request_ids.get(),
        _history_lengths.get(),
    )


def reset_attention_context(tokens):
    request_token, history_token = tokens

    _request_ids.reset(request_token)
    _history_lengths.reset(history_token)