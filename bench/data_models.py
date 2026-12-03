import uuid
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class Request:
    unique_id: uuid.UUID
    prompt: str
    metadata: Dict[str, Any]