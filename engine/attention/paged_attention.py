
import torch
from math import sqrt,ceil
from dataclasses import dataclass
from ..cache.paged_kv_cache import PagedKVCache

@dataclass
class PagedAttention:
    paged_kv_cache:PagedKVCache
    model_runner:object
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


    def forward(self, query,key,value, request_ids, layer,seq_lens,history_lengths=0):    #[T_total,num_head,h_dim]
        batch_size = len(request_ids)

        if batch_size == 0:
            raise ValueError("Batch 不能为空")

        if len(seq_lens) != batch_size:
            raise ValueError("request_ids 和 seq_lens 数量不一致")

        if len(history_lengths) != batch_size:
            raise ValueError("request_ids 和 history_lengths 数量不一致")

        # 2. 检查请求 ID
        if len(set(request_ids)) != batch_size:
            raise ValueError("Batch 中存在重复 request_id")

        # 3. 检查序列长度
        if any(not isinstance(length, int) or length <= 0 for length in seq_lens):
            raise ValueError("seq_lens 必须是正整数")

        if any(not isinstance(length, int) or length < 0 for length in history_lengths):
            raise ValueError("history_lengths 必须是非负整数")

        # 4. 检查 Q/K/V 维度
        if query.dim() != 3 or key.dim() != 3 or value.dim() != 3:
            raise ValueError("Q/K/V 必须是三维 Tensor")

        if query.shape[0] != key.shape[0] or query.shape[0] != value.shape[0]:
            raise ValueError("Q/K/V Token 数量不一致")

        if key.shape != value.shape:
            raise ValueError("K/V 形状不一致")

        # 5. 检查 Token 总数
        total_tokens = sum(seq_lens)

        if query.shape[0] != total_tokens:
            raise ValueError(
                f"Token 数量不匹配: query={query.shape[0]}, seq_lens总和={total_tokens}"
            )

        # 6. 检查 Attention Head 维度
        if query.shape[2] != key.shape[2]:
            raise ValueError("Q/K 的 head_dim 不一致")

        if query.shape[1] % key.shape[1] != 0:
            raise ValueError("Query Heads 必须是 KV Heads 的整数倍")

        outputs = []
        offset=0
        for index,seq_len in enumerate(seq_lens):

            q=query[offset:offset+seq_len]
            k=key[offset:offset+seq_len]
            v=value[offset:offset+seq_len]

            num_tokens=seq_len
            self.paged_kv_cache.write_tokens(request_ids[index],history_lengths[index],layer,k,v)
            keys, values = self.paged_kv_cache.read_tokens(request_ids[index], layer,num_tokens+history_lengths[index])
            if num_tokens>1:
                causal_mask = torch.tril(torch.ones(num_tokens,num_tokens+history_lengths[index]),diagonal=history_lengths[index]).to(self.model_runner.device)
            if num_tokens==1:
                causal_mask = None
            for query_position in range(num_tokens):
                head_outputs = []

                for query_head_index in range(self.num_attention_heads):
                    if causal_mask is not None:
                        output = self.compute_attention(
                            q[query_position, query_head_index],
                            keys,
                            values,
                            query_head_index,
                            mask=causal_mask[query_position]
                        )
                    else:
                        output = self.compute_attention(
                            q[query_position, query_head_index],
                            keys,
                            values,
                            query_head_index,
                            )

                    head_outputs.append(output)
                outputs.append(torch.stack(head_outputs))
            offset+=seq_len
        outputs=torch.stack(outputs)

        return outputs
