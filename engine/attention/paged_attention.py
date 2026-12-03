
import torch
from math import sqrt,ceil
from dataclasses import dataclass
from ..cache.paged_kv_cache import PagedKVCache
from ..model.runner import ModelRunner

@dataclass
class PagedAttention:
    paged_kv_cache:PagedKVCache
    model_runner:ModelRunner
    num_attention_heads:int
    num_key_value_heads:int
    head_dim:int
    scale:float
    groups:int
    attention_type:str


    def __post_init__(self):
        self.num_attention_heads=self.model_runner.num_attention_heads
        self.num_key_value_heads=self.model_runner.num_key_value_heads
        self.head_dim=self.model_runner.head_dim
        self.scale=1/sqrt(self.head_dim)
        self.groups=self.num_attention_heads//self.num_key_value_heads

        if self.groups==1:
            self.attention_type="MHA"
        elif self.num_key_value_heads==1:
            self.attention_type="MQA"
        else:self.attention_type="GQA"

    def get_kv_head_index(self,query_head_index):
        if (type(query_head_index) is not int or not 0 <= query_head_index < self.num_attention_heads):
            raise ValueError("query_head_index 不合法")
        return query_head_index//self.groups


    def get_block_table(self,request_id):
        return self.paged_kv_cache.get_request_blocks(request_id)


    def read_kv(self, request_id, layer, kv_length):
        block_ids = self.get_block_table(request_id)
        block_size = self.paged_kv_cache.kv_cache.block_size

        if kv_length > len(block_ids) * block_size:
            raise ValueError("请求分配的 Block 不足以读取指定数量的 Token")

        keys = []
        values = []

        for token_position in range(kv_length):
            logical_block = token_position // block_size
            offset = token_position % block_size

            physical_block = block_ids[logical_block]

            key, value = self.paged_kv_cache.kv_cache.read_kvcache(
                layer, physical_block, offset
            )

            keys.append(key)
            values.append(value)

        return torch.stack(keys), torch.stack(values)

    
    def compute_attention(self, query, keys, values, query_head_index,mask=None):
        kv_head = self.get_kv_head_index(query_head_index)

        attention_score = query @ keys[:, kv_head, :].T * self.scale
        if mask is not None:
            attention_score=attention_score.masked_fill(mask==0,float("-inf"))
        attention_weights = torch.softmax(attention_score, dim=-1)

        output = attention_weights @ values[:, kv_head, :]

        return output


    def forward(self, query,key,value, request_id, layer, history_length=0):    #[T,num_head,h_dim]
        if query.dim() == 2:
            query = query.unsqueeze(0)

        elif query.dim() != 3:
            raise ValueError("query 维度不合法")

        num_tokens=query.shape[0]
        self.paged_kv_cache.write_tokens(request_id,history_length,layer,key,value)
        keys, values = self.paged_kv_cache.read_tokens(request_id, layer,num_tokens+history_length)
        outputs = []
        if num_tokens>1:
            causal_mask = torch.tril(torch.ones(num_tokens,num_tokens+history_length),diagonal=history_length)
        if num_tokens==1:
            causal_mask = None
        for query_position in range(num_tokens):
            head_outputs = []

            for query_head_index in range(self.num_attention_heads):
                if causal_mask is not None:
                    output = self.compute_attention(
                        query[query_position, query_head_index],
                        keys,
                        values,
                        query_head_index,
                        mask=causal_mask[query_position]
                    )
                else:
                    output = self.compute_attention(
                        query[query_position, query_head_index],
                        keys,
                        values,
                        query_head_index,
                        )

                head_outputs.append(output)
            outputs.append(torch.stack(head_outputs))
        outputs=torch.stack(outputs)
        if outputs.shape[0] == 1:
            return outputs.squeeze(0)

        return outputs
