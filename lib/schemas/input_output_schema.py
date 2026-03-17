from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


Modality = Literal["text", "image"]


@dataclass
class TeacherInput:
    id: str
    question: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    image: Optional[str] = None  # image_path


@dataclass
class TeacherResponse:
    id: str
    question: str
    output: str
    metdata: Dict[str, Any] # model, n_tokens, latency...
    image: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StudentInput:
    instruction: str
    label: str
    image: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StudentResponse:
    id: str
    output: str
    model: str
    tokens: int = 0
    latency: float = 0.0
    raw: Dict[str, Any] = field(default_factory=dict)
