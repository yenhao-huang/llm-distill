from abc import ABC, abstractmethod
from typing import Any, List, Tuple

from lib.schemas import StudentInput


class BaseFinetune(ABC):
    @abstractmethod
    def load_model_tokenizer(self) -> Tuple[Any, Any]:
        pass

    @abstractmethod
    def load_data(self, samples: List[StudentInput]) -> Any:
        pass

    @abstractmethod
    def finetune(self) -> Any:
        pass
