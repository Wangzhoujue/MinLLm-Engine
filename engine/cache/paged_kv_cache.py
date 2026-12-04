

import torch
from math import ceil
from dataclasses import dataclass,field
from .block_table import BlockTable
from .block_manager import BlockManager
from.kv_cache import KVCache

@dataclass
class PagedKVCache:

    block_manager:BlockManager
    block_table:BlockTable
    kv_cache:KVCache


    def allocate_blocks(self,request_id, num_tokens):
        if request_id  in self.block_table.block_table:
            current_blocks=self.block_table.get_blocks(request_id)
        else:
            current_blocks=[]
        required_blocks=ceil(num_tokens/self.kv_cache.block_size)
        new_blocks=required_blocks-len(current_blocks)
        if new_blocks ==0:
            return
        elif new_blocks<0:
            raise ValueError(f"{new_blocks}小于零，数值不合法。")
        block_ids=self.block_manager.allocate(new_blocks)
        for block_id in block_ids:
            self.block_table.add_block(request_id,block_id)

    def free_request(self,request_id):
        if request_id  not in self.block_table.block_table:
            return
        block_ids = self.block_table.get_blocks(request_id)
        self.reset_request(request_id)
        self.block_table.remove_request(request_id)
        self.block_manager.free(block_ids)

    def write_tokens(self,request_id, start_position, layer, keys, values):
        num_tokens=keys.shape[0]+start_position
        self.allocate_blocks(request_id,num_tokens)
        block_ids=self.block_table.get_blocks(request_id)
        for i,(key,value) in enumerate(zip(keys,values)):
            start_block=(start_position+i)//self.kv_cache.block_size
            offset=(start_position+i)%self.kv_cache.block_size
            self.kv_cache.write_kvcache(layer,block_ids[start_block],offset,key,value)

    def read_tokens(self,request_id, layer, num_tokens):
        if type(num_tokens) is not int or num_tokens < 0:
            raise ValueError("num_tokens 必须是非负整数")
        block_ids=self.block_table.get_blocks(request_id)
        if num_tokens > len(block_ids) * self.kv_cache.block_size:
            raise ValueError("请求分配的 Block 不足以读取指定数量的 Token")
        keys=[]
        values=[]
        for token_position in range(num_tokens):
            logical_block=token_position//self.kv_cache.block_size
            offset=token_position%self.kv_cache.block_size
            key,value=self.kv_cache.read_kvcache(layer,block_ids[logical_block],offset)
            keys.append(key)
            values.append(value)
        if num_tokens == 0:
            shape = (0, self.kv_cache.num_kv_heads, self.kv_cache.head_dim)
            return (
                torch.empty(shape, dtype=self.kv_cache.dtype, device=self.kv_cache.device),
                torch.empty(shape, dtype=self.kv_cache.dtype, device=self.kv_cache.device)
            )
        
        return torch.stack(keys),torch.stack(values)


    def reset_request(self,request_id):
        block_ids=self.block_table.get_blocks(request_id)
        for block_id in block_ids:
            self.kv_cache.reset_block(block_id)

    def get_request_blocks(self,request_id):

        return self.block_table.get_blocks(request_id)

    def is_over_size(self,request):
        return ceil((request.prompt_token_ids.shape[-1]+request.max_tokens)/self.kv_cache.block_size)>self.block_manager.num_block


        
