
from math import ceil
from collections import deque
from dataclasses import dataclass, field
from ..request import Request
from ..cache import PagedKVCache


@dataclass
class Scheduler:
    paged_kv_cache:PagedKVCache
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



    def admit_request(self, request):
        if request.status == "ABORTED":
            return False
        if self.paged_kv_cache.is_over_size(request):
            request.error()
            request.error_reason = "所需 KV Cache Block 数量超过总容量。"
            return False      
        request_id=request.request_id   
        num_tokens=request.prompt_token_ids.numel()+len(request.output_token_ids)     
        try:
            self.paged_kv_cache.allocate_blocks(request_id,num_tokens)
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
        

    def get_next_requests(self):
        return list(self.running_queue)

    def _release_running_request(self, request):
        self.running_queue.remove(request)
        self.paged_kv_cache.free_request(request.request_id)

    def release_request(self, request):
        rid = request.request_id
        in_waiting = any(req.request_id == rid for req in self.waiting_queue)
        in_running = any(req.request_id == rid for req in self.running_queue)

        if in_waiting:
            self.waiting_queue = type(self.waiting_queue)(
                r for r in self.waiting_queue if r.request_id != rid)
            return

        if in_running:
            idx = next(i for i, r in enumerate(self.running_queue) if r.request_id == rid)
            self.running_queue.remove(self.running_queue[idx])
            self.paged_kv_cache.free_request(rid)

    def finish_request(self,request):
        if request.status == "RUNNING"and any(req.request_id==request.request_id  for req in self.running_queue):
            self.release_request(request)
            request.finish()
        else: raise ValueError("请求状态不合法。") 

    def abort_request(self,request):
        if any(req.request_id==request.request_id  for req in self.running_queue):
            request.abort()
            self.release_request(request)
        if any(req.request_id==request.request_id  for req in self.waiting_queue):
            request.abort()
            self.release_request(request)



