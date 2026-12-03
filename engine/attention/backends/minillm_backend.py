
import torch
from transformers import AttentionInterface
from engine.attention.paged_attention import PagedAttention
from engine.attention.backends.context import get_attention_context

def create_minillm_attention_backend(paged_attention: PagedAttention,):
    def minillm_attention_forward(module,query,key,value,attention_mask=None,dropout=0.0,scaling=None,**kwargs,):
        """
        HF Attention Backend

        query: [B, H, T, D]
        key:   [B, Hkv, T, D]
        value: [B, Hkv, T, D]

        return:
            attn_output: [B, T, H, D]
            attn_weights: None
        """

        batch_size, num_heads, seq_len, head_dim = query.shape
        if key.shape[0] != batch_size or value.shape[0] != batch_size:
            raise ValueError("Q/K/V 的 Batch Size 不一致")

        if key.shape[2] != seq_len or value.shape[2] != seq_len:
            raise ValueError("Q/K/V 的序列长度不一致")
        
        request_ids, history_lengths = get_attention_context()  

        if request_ids is None or history_lengths is None:
            raise ValueError(
                "必须提供 request_ids 和 history_lengths"
            )

        if len(request_ids) != batch_size:
            raise ValueError("request_ids 数量与 Batch Size 不一致")

        if len(history_lengths) != batch_size:
            raise ValueError("history_lengths 数量与 Batch Size 不一致")

        if len(set(request_ids)) != batch_size:
            raise ValueError("同一个 Batch 中不能出现重复 request_id")

        layer_idx = module.layer_idx

        outputs = []

        for batch_idx in range(batch_size):

            request_id = request_ids[batch_idx]
            history_length = history_lengths[batch_idx]


            q = query[batch_idx].transpose(0, 1).contiguous()
            k = key[batch_idx].transpose(0, 1).contiguous()
            v = value[batch_idx].transpose(0, 1).contiguous()

            output = paged_attention.forward(
                query=q,
                key=k,
                value=v,
                request_id=request_id,
                layer=layer_idx,
                history_length=history_length,
            )

            if output.dim() == 2:
                output = output.unsqueeze(0)

            if output.shape != (seq_len, num_heads, head_dim):
                raise ValueError(
                    f"PagedAttention 输出维度错误: {output.shape}"
                )

            outputs.append(output)

        attn_output = torch.stack(outputs, dim=0)

        return attn_output, None

    return minillm_attention_forward



