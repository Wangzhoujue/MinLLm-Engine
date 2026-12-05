
import torch
import threading

from dataclasses import dataclass, field
from .model import ModelRunner
from .scheduler.scheduler import Scheduler
from .request import Request
from .scheduler.batching import Batching
from .sampling import Sampler
from .detokenizer import Detokenizer

@dataclass
class Engine:
    model_runner:ModelRunner
    scheduler:Scheduler
    batching:Batching
    sampler: Sampler = field(default_factory=Sampler)
    request_counter:int=0
    _lock: object = field(default_factory=threading.RLock, init=False, repr=False, compare=False)
    _requests: dict = field(default_factory=dict, init=False, repr=False)

    @property
    def has_unfinished_requests(self):
        return bool(self.scheduler.waiting_queue or self.scheduler.running_queue)

    def add_request(self,prompt,max_tokens):
        prompt_ids,attention_mask=self.model_runner.prepare_input(prompt)
        prompt_ids = prompt_ids.to(self.model_runner.device)
        attention_mask = attention_mask.to(self.model_runner.device) 
        request=Request(self.request_counter,prompt,max_tokens,prompt_ids,attention_mask)
        self._requests[request.request_id] = request 
        self.scheduler.add_request(request)
        self.request_counter+=1
        return request

    def abort_request(self, request_id):
        with self._lock:
            request = self._requests.get(request_id)
            if request is None:
                return False
            self.scheduler.abort_request(request)
            self._requests.pop(request_id, None)
            return True


    def get_flatten_last_token_logits(self, logits, seq_lens): #->[batch_size, vocab_size]
        offset=0
        last_token_logits=[]
        for seq_len in seq_lens:
            logit=logits[:,offset:offset+seq_len,:]
            last_token_logits.append(logit[0][-1])
            offset+=seq_len

        return last_token_logits


    def prepare_flatten_batch(self, requests):
        seq_lens=[]
        input_ids=[]
        request_ids=[]
        history_lengths=[]

        for request in requests:
            
            request_ids.append(request.request_id)

            if request.is_prefill:
                input_ids.append(request.prompt_token_ids)
                seq_lens.append(request.prompt_token_ids.shape[-1])
                history_lengths.append(0)
            else:
                input_ids.append(torch.tensor(
                    [[request.output_token_ids[-1]]],
                    dtype=request.prompt_token_ids.dtype,
                    device=request.prompt_token_ids.device,
                ))
                seq_lens.append(1)
                history_lengths.append(request.prompt_token_ids.shape[-1]+len(request.output_token_ids)-1)

        input_ids=torch.cat(input_ids,dim=-1)
        
        return input_ids, request_ids, seq_lens, history_lengths
            

    def step(self,temperature=None,strategy="greedy"):
        with self._lock:
            batch = self.batching.batch_schedule()
            requests=[]

            for request in batch:
                if request.status in ("ABORTED", "FINISHED", "ERROR"):
                    self.scheduler.release_request(request)
                    self._requests.pop(request.request_id, None)
                    continue
                requests.append(request)
            if not requests:
                return

            input_ids, request_ids, seq_lens, history_lengths=self.prepare_flatten_batch(requests)

            try:
                outputs = self.model_runner.forward(
                    input_ids, request_ids, seq_lens, history_lengths)
            except Exception as exc:
                for request in requests:
                    if request.status in ("RUNNING",):
                        request.error()
                        request.error_reason = f"{type(exc).__name__}: {exc}"
                for request in requests:
                    self.scheduler.release_request(request)
                    self._requests.pop(request.request_id, None)
                raise
            last_tokens=self.get_flatten_last_token_logits(outputs.logits,seq_lens)

            temperature = 1.0 if temperature is None else temperature
            for request,last_token in zip(requests,last_tokens):
                if request.status != "RUNNING": 
                    continue
                next_token = self.sampler.sample(last_token,temperature=temperature,strategy=strategy)

                request.append_token(next_token.item())

                if request.is_finished(next_token.item(),self.model_runner.eos_token_ids):
                    self.scheduler.finish_request(request)
                    self._requests.pop(request.request_id, None)
                else:
                    request.is_prefill = False



    def generate(self,prompt,max_tokens,temperature=None,strategy="greedy",request=None):
        if request is None:
            request=self.add_request(prompt,max_tokens)
        try:
            while request.status in ("WAITING", "RUNNING"):
                self.step(temperature,strategy)
            if request.status == "ERROR":
                raise RuntimeError(request.error_reason or "请求执行失败")
            if request.status == "ABORTED":
                raise RuntimeError(request.error_reason or "请求已取消")
            outputs=self.model_runner.tokenizer.decode(request.output_token_ids,
                                                    skip_special_tokens=True)
            return outputs,request.finish_reason,request.prompt_token_ids.shape[-1],len(request.output_token_ids)
        finally:
            self._requests.pop(request.request_id, None)

    def create_request(self,prompt,max_tokens):
        return self.add_request(prompt,max_tokens)

    def stream_request(self,request,temperature=None,strategy="greedy"):
        try:
            yield from self._stream_request_body(request,temperature,strategy)
        finally:
            if request.status in ("WAITING", "RUNNING"):
                self.abort_request(request.request_id)
            self._requests.pop(request.request_id, None)

    def _stream_request_body(self,request,temperature,strategy):
        detokenizer=Detokenizer(self.model_runner.tokenizer)
        num_token=0
        while request.status in ("WAITING", "RUNNING"):
            self.step(temperature,strategy)
            if len(request.output_token_ids)<=num_token:continue
            token=request.output_token_ids[num_token:]
            num_token+=len(token)
            for token_id in token:
                text=detokenizer.push(token_id)
                if text:
                    yield {"text": text,
                           "completion_tokens": len(request.output_token_ids),
                           "finish_reason": None}
        if request.status == "ABORTED":
            raise RuntimeError(request.error_reason or "请求已取消")
        if request.status == "ERROR":
            raise RuntimeError(request.error_reason or "请求执行失败")
        text=detokenizer.flush()
        if text:
            yield {"text": text, "finish_reason": None}
        yield {"text": None,
               "completion_tokens": len(request.output_token_ids),
               "finish_reason": request.finish_reason}




            







