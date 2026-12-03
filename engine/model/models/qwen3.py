
import torch
import torch.nn as nn

from engine.attention import PagedAttention


class Qwen3Attention(nn.Module):
    """
    Qwen3 Attention 适配层。

    复用 Hugging Face Qwen3Attention 的权重，
    使用自定义 PagedAttention 完成 KV Cache 和 Attention 计算。
    """

    def __init__(self, hf_attn, paged_attention: PagedAttention):
        super().__init__()

        self.hf_attn = hf_attn
        self.paged_attention = paged_attention

        self.num_attention_heads = hf_attn.config.num_attention_heads
        self.num_key_value_heads = hf_attn.config.num_key_value_heads
        self.head_dim = hf_attn.config.head_dim

        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        hidden_states,
        position_embeddings,
        request_id,
        layer,
        history_length=0,
    ):
        """
        hidden_states: [B, T, hidden_size]
        position_embeddings: (cos, sin)
        """

        batch_size, seq_len, _ = hidden_states.shape

        if batch_size != 1:
            raise NotImplementedError(
                "当前 PagedAttention 尚未实现多 Request Batch"
            )

        # 1. Q/K/V Projection
        q = self.hf_attn.q_proj(hidden_states)
        k = self.hf_attn.k_proj(hidden_states)
        v = self.hf_attn.v_proj(hidden_states)

        # 2. Reshape Heads
        q = q.reshape(
            batch_size,
            seq_len,
            self.num_attention_heads,
            self.head_dim,
        )

        k = k.reshape(
            batch_size,
            seq_len,
            self.num_key_value_heads,
            self.head_dim,
        )

        v = v.reshape(
            batch_size,
            seq_len,
            self.num_key_value_heads,
            self.head_dim,
        )

        # 3. Q/K RMSNorm
        q = self.hf_attn.q_norm(q)
        k = self.hf_attn.k_norm(k)

        # 4. 应用 RoPE
        cos, sin = position_embeddings

        # Q/K: [B, T, H, D]
        # RoPE 的最后一维与 Qwen3 的 head_dim 对齐
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # 5. 调用 PagedAttention
        # 当前仅支持 B=1
        q = q.squeeze(0).transpose(0, 1)
        k = k.squeeze(0).transpose(0, 1)
        v = v.squeeze(0).transpose(0, 1)

        attn_output = self.paged_attention.forward(
            query=q,
            key=k,
            value=v,
            request_id=request_id,
            layer=layer,
            history_length=history_length,
        )

        # 6. 合并 Attention Heads
        if attn_output.dim() == 2:
            attn_output = attn_output.unsqueeze(0)

        attn_output = attn_output.reshape(
            1,
            seq_len,
            self.num_attention_heads * self.head_dim,
        )

        # 7. Output Projection
        output = self.hf_attn.o_proj(attn_output)

        return output
