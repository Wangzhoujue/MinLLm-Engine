import torch
from math import sqrt
from transformers import AttentionInterface
from engine.attention.backends.minillm_backend import (
    create_minillm_attention_backend
)
from engine.attention.backends.context import (
    set_attention_context,
    reset_attention_context,
)
from engine.model.loader import ModelLoader
from engine.attention import PagedAttention


class ModelRunner():
    def __init__(self, model_path, paged_kv_cache, device="cuda", dtype=torch.float16):
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.model = None
        self.tokenizer = None


        self.loader = ModelLoader(self.model_path, self.device, self.dtype)
        cfg = self.loader.load_config()

        self.num_attention_heads = cfg.num_attention_heads
        self.num_key_value_heads = cfg.num_key_value_heads
        self.hidden_size = cfg.hidden_size
        self.head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
        self.num_hidden_layers = cfg.num_hidden_layers

        self.paged_attention = PagedAttention(
            paged_kv_cache=paged_kv_cache,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            scale=1 / sqrt(self.head_dim),
            groups=self.num_attention_heads // self.num_key_value_heads,
        )

        minillm_backend = create_minillm_attention_backend(
            self.paged_attention
        )

        AttentionInterface.register(
            "minillm",
            minillm_backend,
        )

        self.model = self.loader.load_model(
            attn_implementation="minillm"
        )
        self.tokenizer = self.loader.load_tokenizer()
        self.eos_token_ids = self._collect_eos_token_ids()

    def _collect_eos_token_ids(self):
        ids = []

        tok_eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(tok_eos, int):
            ids.append(tok_eos)
        elif isinstance(tok_eos, (list, tuple)):
            ids.extend(tok_eos)

        gen_cfg = getattr(self.model, "generation_config", None)
        gen_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        if isinstance(gen_eos, int):
            ids.append(gen_eos)
        elif isinstance(gen_eos, (list, tuple)):
            ids.extend(gen_eos)

        seen, result = set(), []
        for i in ids:
            if i not in seen:
                seen.add(i)
                result.append(i)
        return result

    def prepare_input(self,prompt):
        if self.tokenizer is not None:
            data=self.tokenizer(prompt,
                                return_tensors="pt",
                                padding=True)
            prepared_input=data["input_ids"].to(self.device)
            attention_mask=data["attention_mask"].to(self.device)
            return prepared_input,attention_mask
        raise RuntimeError("分词器尚未加载。")

    
    def forward(self,input_ids,request_ids,seq_lens,history_lengths):
        if self.model is None:
            raise RuntimeError("模型尚未加载。")

        if len(request_ids)!=len(seq_lens):
            raise ValueError("request_ids 和 seq_lens 数量不一致")

        if len(request_ids) != len(history_lengths):
            raise ValueError("request_ids 和 history_lengths 数量不一致")

        if sum(seq_lens) != input_ids.numel():
            raise ValueError("seq_lens 总长度与 input_ids 不一致")

        position_ids=torch.cat([
            torch.arange(history_length,
                         history_length+seq_len,
                         device=input_ids.device)
            for seq_len,history_length in zip(seq_lens,history_lengths)
        ]).unsqueeze(0)
    
        context_tokens = set_attention_context(
            request_ids,
            history_lengths,
            seq_lens
        )

        try:
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids.to(self.device),
                    position_ids=position_ids.to(self.device),
                    use_cache=False,
                    return_dict=True,
                )

            return outputs

        finally:
            reset_attention_context(context_tokens)
