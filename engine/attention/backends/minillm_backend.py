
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
        
        request_ids, history_lengths , seq_lens= get_attention_context()  

        if request_ids is None or history_lengths is None or seq_lens is None:
            raise ValueError(
                "必须提供 request_ids 、 history_lengths和seq_lens"
            )

        if len(seq_lens) != len(request_ids):
            raise ValueError("seq_lens 与 request_ids 数量不一致")

        if len(history_lengths) != len(seq_lens):
            raise ValueError("history_lengths 与 seq_lens 数量不一致")

        if len(set(request_ids)) != len(request_ids):
            raise ValueError("同一个 Batch 中不能出现重复 request_id")

        if batch_size != 1:
            raise ValueError(
                f"flatten 后 batch_size 必须为 1，实际为 {batch_size}"
                "（多个请求应拼成一条长序列，用 seq_lens 切分）"
            )

        if seq_len != sum(seq_lens):
            raise ValueError(
                f"flatten 后 token 数不一致: query={seq_len}, sum(seq_lens)={sum(seq_lens)}"
            )
        layer_idx = module.layer_idx

        outputs = []


        #Q,K,V:[B,H,T,D]
    
        q = query[0].transpose(0, 1).contiguous()
        k = key[0].transpose(0, 1).contiguous()
        v = value[0].transpose(0, 1).contiguous()

        #Q,K,V:[T_total,H,D]
    
        output = paged_attention.forward(
            query=q,
            key=k,
            value=v,
            request_ids=request_ids,
            layer=layer_idx,
            seq_lens=seq_lens,
            history_lengths=history_lengths,
        )

        #output:[T_total,H,D]

        if output.shape != (
            query.shape[2],
            query.shape[1],
            query.shape[3],
        ):
            raise ValueError(
                f"PagedAttention 输出维度错误: {output.shape}"
            )
    
    
        attn_output = output.unsqueeze(0)

        #[B,T,H,D]

        return attn_output, None

    return minillm_attention_forward



