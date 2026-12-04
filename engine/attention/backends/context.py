
from contextvars import ContextVar

# 当前 Batch 的请求 ID
_request_ids = ContextVar("request_ids", default=None)

# 当前 Batch 中每个请求的历史 KV 长度
_history_lengths = ContextVar("history_lengths", default=None)

#当前 Batch 中各请求的长度
_seq_lens_ = ContextVar("seq_lens", default=None)


def set_attention_context(request_ids, history_lengths,seq_lens):
    request_token = _request_ids.set(request_ids)
    history_token = _history_lengths.set(history_lengths)
    seq_len_token = _seq_lens_.set(seq_lens)

    return request_token, history_token,seq_len_token


def get_attention_context():
    return (
        _request_ids.get(),
        _history_lengths.get(),
        _seq_lens_.get(),
    )


def reset_attention_context(tokens):
    request_token, history_token , seq_lens_token = tokens

    _request_ids.reset(request_token)
    _history_lengths.reset(history_token)
    _seq_lens_.reset(seq_lens_token)