
from abc import abstractmethod,ABC

class Batching(ABC):
    @abstractmethod
    def batch_schedule(self):
        pass