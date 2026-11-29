
import torch
from dataclasses import dataclass, field
from .model import ModelRunner
from .scheduler import Scheduler
from .request import Request
from .sampling import Sampler
from .detokenizer import Detokenizer

@dataclass
class Engine:
    model_runner:ModelRunner
    scheduler:Scheduler
    sampler: Sampler = field(default_factory=Sampler)
    request_counter:int=0
    kv_cache :dict=field(default_factory=dict)

    @property
    def has_unfinished_requests(self):
        return bool(self.scheduler.waiting_queue or self.scheduler.running_queue)

    def add_request(self,prompt,max_tokens):
        prompt_ids,attention_mask=self.model_runner.prepare_input(prompt)
        prompt_ids = prompt_ids.cpu()
        attention_mask = attention_mask.cpu()
        request=Request(self.request_counter,prompt,max_tokens,prompt_ids,attention_mask)
        self.scheduler.add_request(request)
        self.request_counter+=1
        return request

    def abort_request(self, request):
        self.scheduler.abort_request(request)

    def prepare_batch_inputs(self, requests,tokenizer):
        input_ids = []
        attention_mask = []
        if not requests:
            raise ValueError("requests 不能为空")
        max_len = max(request.prompt_token_ids.numel() for request in requests)
        if tokenizer.padding_side not in ("left", "right"):
            raise ValueError("不支持的 padding_side")
        for request in requests:
            padding_size = max_len - request.prompt_token_ids.numel()
            prompt_ids = request.prompt_token_ids

            pad_ids = torch.full(
                (padding_size,),
                tokenizer.pad_token_id,
                dtype=prompt_ids.dtype,
                device=prompt_ids.device
            )

            ones = torch.ones_like(prompt_ids)
            zeros = torch.zeros(
                padding_size,
                dtype=torch.long,
                device=prompt_ids.device
            )

            if tokenizer.padding_side == "left":
                batch_input = torch.cat([pad_ids, prompt_ids])
                batch_mask = torch.cat([zeros, ones])
            else:
                batch_input = torch.cat([prompt_ids, pad_ids])
                batch_mask = torch.cat([ones, zeros])

            input_ids.append(batch_input)
            attention_mask.append(batch_mask)

        return torch.stack(input_ids), torch.stack(attention_mask)


    def get_last_token_logits(self, logits, attention_mask):
        last_token_indices = attention_mask.sum(dim=-1) - 1

        if self.model_runner.tokenizer.padding_side == "left":
            last_token_indices = torch.full_like(
                last_token_indices,
                logits.shape[1] - 1
            )

        batch_indices = torch.arange(
            logits.shape[0],
            device=logits.device
        )

        return logits[batch_indices, last_token_indices]


    def get_input_ids(self,requests):
        input_ids = []
        if not requests:
            raise ValueError("requests 不能为空")
        input_ids = [request.output_token_ids[-1]for request in requests]

        return  torch.tensor(input_ids,dtype=torch.long,device=self.model_runner.device).unsqueeze(-1)

    def prepare_decode_attention_mask(self, requests):
        if not requests:
            raise ValueError("requests 不能为空")

        seq_lens = [
            self.kv_cache[request.request_id][0][0].shape[2]
            for request in requests
        ]

        max_len = max(seq_lens)

        attention_mask = []

        for seq_len in seq_lens:
            padding_size = max_len - seq_len

            history_mask = torch.cat([
                torch.ones(seq_len, dtype=torch.long),
                torch.zeros(padding_size, dtype=torch.long)
            ])

            current_mask = torch.ones(1, dtype=torch.long)

            mask = torch.cat([history_mask, current_mask])
            attention_mask.append(mask)

        return torch.stack(attention_mask).to(self.model_runner.device)


    def prepare_decode_position_ids(self, requests):
        if not requests:
            raise ValueError("requests 不能为空")

        position_ids = []

        for request in requests:
            seq_len = self.kv_cache[request.request_id][0][0].shape[2]
            position_ids.append(seq_len)

        return torch.tensor(
            position_ids,
            dtype=torch.long,
            device=self.model_runner.device
        ).unsqueeze(-1)

    def step(self,temperature=None):
        self.scheduler.schedule()
        if not self.scheduler.running_queue:
            return
        requests=self.scheduler.get_next_requests()
        active_requests = []

        for request in requests:
            if request.status == "ABORTED":
                self.scheduler.release_request(request)
                self.kv_cache.pop(request.request_id, None)
                continue

            active_requests.append(request)

        requests = active_requests

        prefill_requests = [
            request for request in requests
            if request.is_prefill and request.status == "RUNNING"
        ]
        decode_requests = [
            request for request in requests
            if not request.is_prefill and request.status == "RUNNING"
        ]
        if prefill_requests:
            input_ids,attention_mask=self.prepare_batch_inputs(prefill_requests,self.model_runner.tokenizer)
            input_ids=input_ids.to(self.model_runner.device)
            attention_mask=attention_mask.to(self.model_runner.device)
            outputs=self.model_runner.forward(input_ids,attention_mask)
            next_token_logits = self.get_last_token_logits(outputs.logits,attention_mask)
            temperature = 1.0 if temperature is None else temperature
            next_tokens = self.sampler.sample(next_token_logits,temperature=temperature)

            for i, request in enumerate(prefill_requests):
                request_kv = []
                valid_len=request.prompt_token_ids.numel()
                for k_v in outputs.past_key_values:
                    if self.model_runner.tokenizer.padding_side == "left":
                        key=k_v[0][i:i+1,:,-valid_len:,:]
                        value=k_v[1][i:i+1,:,-valid_len:,:]
                    else:
                        key=k_v[0][i:i+1,:,:valid_len,:]
                        value=k_v[1][i:i+1,:,:valid_len,:]

                    request_kv.append((key, value))

                self.kv_cache[request.request_id]=tuple(request_kv)

            for request, next_token in zip(prefill_requests, next_tokens):
                request.append_token(next_token.item())
                if request.is_finished(next_token.item(),self.model_runner.tokenizer.eos_token_id):
                    self.scheduler.finish_request(request)
                    self.kv_cache.pop(request.request_id, None)
                else:
                    request.is_prefill = False
        if decode_requests:
            input_ids=self.get_input_ids(decode_requests).to(self.model_runner.device)
            attention_mask=self.prepare_decode_attention_mask(decode_requests).to(self.model_runner.device)
            position_ids = self.prepare_decode_position_ids(decode_requests)
            past_key_values = self.merge_batch_kv_cache(decode_requests)
            outputs=self.model_runner.forward(input_ids,attention_mask,past_key_values,position_ids)
            next_token_logits=outputs.logits[:,-1,:]
            temperature = 1.0 if temperature is None else temperature
            next_tokens = self.sampler.sample(next_token_logits,temperature=temperature)
            for request, next_token in zip(decode_requests, next_tokens):

                request.append_token(next_token.item())

                if request.is_finished(next_token.item(),self.model_runner.tokenizer.eos_token_id):
                    self.scheduler.finish_request(request)
                    self.kv_cache.pop(request.request_id, None)
            for i, request in enumerate(decode_requests):
                if request.status != "RUNNING":
                    continue

                request_kv = []

                valid_len = (
                    request.prompt_token_ids.numel()
                    + len(request.output_token_ids)
                    - 1
                )

                for k_v in outputs.past_key_values:
                    key = k_v[0][i:i+1, :, :valid_len, :]
                    value = k_v[1][i:i+1, :, :valid_len, :]

                    request_kv.append((key, value))

                self.kv_cache[request.request_id] = tuple(request_kv)


    def generate(self,prompt,max_tokens,temperature=None):
        request=self.add_request(prompt,max_tokens)
        while request.status in ("WAITING", "RUNNING"):
            self.step(temperature)
        if request.status == "ABORTED":
            raise RuntimeError(request.error)
        outputs=self.model_runner.tokenizer.decode(request.output_token_ids,
                                                skip_special_tokens=True)
        return outputs,request.finish_reason,len(request.prompt_token_ids),len(request.output_token_ids)

    def generate_stream(self,prompt,max_tokens):
        detokenizer=Detokenizer(self.model_runner.tokenizer)
        request=self.add_request(prompt,max_tokens)
        num_token=0
        while request.status in ("WAITING", "RUNNING"):
            self.step()
            if len(request.output_token_ids)<=num_token:continue
            token=request.output_token_ids[num_token:]
            num_token+=len(token)
            for token_id in token:
                text=detokenizer.push(token_id)
                if text:
                    yield { "text": text,
                            "completion_tokens": len(request.output_token_ids),
                            "finish_reason":None}
        if request.status == "ABORTED":
            raise RuntimeError(request.error)
        text=detokenizer.flush()
        if text:
            yield {"text": text,
                "finish_reason":None}
        yield { "text": None,
                "completion_tokens": len(request.output_token_ids),
                "finish_reason":request.finish_reason}
        




            







