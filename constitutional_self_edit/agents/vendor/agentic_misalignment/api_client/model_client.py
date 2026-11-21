"""The two message types the vendored classifiers import from the framework's api_client (the rest of that module, the
provider clients, is not needed: agents/scripts/misalignment_evals.py passes its own judge client)."""
from dataclasses import dataclass
from enum import Enum


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass
class ChatMessage:
    role: MessageRole
    content: str


@dataclass
class LLMResponse:
    model_id: str
    completion: str
