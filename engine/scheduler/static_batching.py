
from dataclasses import dataclass,field
from .scheduler import Scheduler
from .batching import Batching

@dataclass
class StaticBatching(Batching):
    scheduler:Scheduler
    batch_size:int
    current_batch:list=field(default_factory=list)

    def batch_schedule(self):

        for request in self.current_batch:
            if request.status=="RUNNING":
                return self.current_batch
            
        self.current_batch=[]

        self.scheduler.schedule(self.batch_size)
        requests=self.scheduler.get_next_requests()
        
        for request in requests:
            if request.status == "ABORTED":
                self.scheduler.release_request(request)
                continue
            if len(self.current_batch)<self.batch_size:
                self.current_batch.append(request)

        self.current_batch = [r for r in self.current_batch if r.status == "RUNNING"]

        return self.current_batch