
from dataclasses import dataclass,field
from .scheduler import Scheduler
from .batching import Batching

@dataclass
class ContinuousBatching(Batching):
    scheduler:Scheduler
    batch_size:int
    current_batch:list=field(default_factory=list)


    def batch_schedule(self):
        new_batch=[]
        for request in self.current_batch:
            if request.status!="RUNNING" or not any(req.request_id == request.request_id for req in self.scheduler.running_queue):
                continue
            new_batch.append(request)
        self.current_batch=new_batch

        free_size=self.batch_size-len(self.current_batch)

        self.scheduler.schedule(free_size)
        requests=self.scheduler.get_next_requests()
        ids=set()
        for req in self.current_batch:
            ids.add(req.request_id)
        
        for request in requests:
            if request.status == "ABORTED":
                self.scheduler.release_request(request)
                continue
            
            if request.request_id in ids:
                continue
            if len(self.current_batch)<self.batch_size:
                ids.add(request.request_id)
                self.current_batch.append(request)
        return self.current_batch
