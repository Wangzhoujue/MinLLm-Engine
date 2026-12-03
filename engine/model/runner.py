import torch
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
from engine.cache import PagedKVCache


class ModelRunner():
    def __init__(self, model_path, paged_attention, device="cuda", dtype=torch.float16):
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.model = None
        self.tokenizer = None
        self.paged_attention = paged_attention


        minillm_backend = create_minillm_attention_backend(
            self.paged_attention
        )

        AttentionInterface.register(
            "minillm",
            minillm_backend,
        )


        self.loader = ModelLoader(self.model_path, self.device, self.dtype)
        self.model = self.loader.load_model(
            attn_implementation="minillm"
        )
        self.tokenizer = self.loader.load_tokenizer()


        self.num_attention_heads = self.model.config.num_attention_heads
        self.num_key_value_heads = self.model.config.num_key_value_heads
        self.hidden_size = self.model.config.hidden_size
        self.head_dim = self.model.config.head_dim
        self.num_hidden_layers = self.model.config.num_hidden_layers


    def prepare_input(self,prompt):
        if self.tokenizer is not None:
            data=self.tokenizer(prompt,
                                return_tensors="pt",
                                padding=True)
            prepared_input=data["input_ids"].to(self.device)
            attention_mask=data["attention_mask"].to(self.device)
            return prepared_input,attention_mask
        raise RuntimeError("分词器尚未加载。")

    
    def forward(self,input_ids,attention_mask,request_ids,history_lengths,position_ids=None,):
        if self.model is None:
            raise RuntimeError("模型尚未加载。")


        if position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 0)


        context_tokens = set_attention_context(
            request_ids,
            history_lengths,
        )

        try:
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                    return_dict=True,
                )

            return outputs

        finally:
            reset_attention_context(context_tokens)
