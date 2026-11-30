
from math import ceil
from collections import deque
from dataclasses import dataclass, field
from ..request import Request
from ..cache import BlockManager, BlockTable, KVCache


@dataclass
class Scheduler:
    kv_cache:KVCache
    block_table:BlockTable
    block_manager:BlockManager
    waiting_queue:deque[Request]=field(default_factory=deque)
    running_queue:deque[Request]=field(default_factory=deque)


    def add_request(self,request):
        if request.status != "WAITING":
            raise ValueError(f"请求{request.request_id}不处于WAITING状态。")
        if any(req.request_id==request.request_id  for req in self.waiting_queue):
            raise ValueError(f"请求{request.request_id}已存在于waiting队列。")
        if any(req.request_id==request.request_id  for req in self.running_queue):
            raise ValueError(f"请求{request.request_id}已存在于running队列。")
        self.waiting_queue.append(request)

    def calculate_num_blocks(self, request):
            return ceil((request.prompt_token_ids.shape[-1]+request.max_tokens)/self.kv_cache.block_size)

    def admit_request(self, request):
        if request.status == "ABORTED":
            return False

        need=self.calculate_num_blocks(request)
        if need > self.block_manager.num_block:
            request.error()
            request.error_reason = "所需 KV Cache Block 数量超过总容量。"
            return False

        if need> len(self.block_manager.free_block):
            return False
                   
        try:
            block_ids=self.block_manager.allocate(need)
            for block_id in block_ids:
                self.block_table.add_block(request.request_id,block_id)
            request.start()
        except MemoryError:
            return  False
        self.running_queue.append(request)
        return True

    def schedule(self,n):
        admitted_count=0
        max_times=len(self.waiting_queue)+100
        times=0
        while admitted_count<n and times<max_times:
            if not self.waiting_queue:
                return
            if self.waiting_queue[0].status == "ABORTED":
                self.waiting_queue.popleft()
                times+=1
                continue
            request=self.waiting_queue.popleft()
            admitted=self.admit_request(request)
            if not admitted and request.status!="ERROR":
                self.waiting_queue.append(request)
                times+=1
                continue
            elif admitted==True:
                admitted_count+=1
            times+=1
        
            
           

    def get_next_request(self):
        request=self.running_queue.popleft()
        self.running_queue.append(request)
        return request

    def get_next_requests(self):
        return list(self.running_queue)

    def _release_running_request(self, request):
        block_ids=self.block_table.get_blocks(request.request_id)
        for block_id in block_ids:
            self.kv_cache.reset_block(block_id)
        self.block_manager.free(block_ids)
        self.block_table.remove_request(request.request_id)
        self.running_queue.remove(request)

    def release_request(self, request):
        if request.status=="WAITING" and any(req.request_id==request.request_id  for req in self.waiting_queue):
            self.waiting_queue.remove(next(req for req in self.waiting_queue if req.request_id == request.request_id))
        elif request.status=="RUNNING" and any(req.request_id==request.request_id  for req in self.running_queue):
            self._release_running_request(request)
        elif request.status=="ABORTED":
            if any(req.request_id==request.request_id  for req in self.waiting_queue):
                self.waiting_queue.remove(request)
            if any(req.request_id==request.request_id  for req in self.running_queue):
                self._release_running_request(request)

    def finish_request(self,request):
        if request.status == "RUNNING"and any(req.request_id==request.request_id  for req in self.running_queue):
            self.release_request(request)
            request.finish()
        else: raise ValueError("请求状态不合法。") 

    def abort_request(self,request):
        if any(req.request_id==request.request_id  for req in self.running_queue) :
            request.abort()
        if any(req.request_id==request.request_id  for req in self.waiting_queue):
            request.abort()
            self.release_request(request)



