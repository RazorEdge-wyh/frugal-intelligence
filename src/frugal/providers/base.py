"""Provider abstraction.

Every provider MUST report its token usage through the supplied ``TokenLedger``.
A method that bypasses the ledger is considered a bug, not an optimisation.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..accounting import TokenLedger
from ..types import CAPABILITIES, ModelResponse, Price, Task


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class ModelProfile:
    """Latent capability vector + token/cost characteristics of a model."""

    model_id: str
    capabilities: dict[str, float] = field(default_factory=dict)
    price: Price = field(default_factory=Price)
    input_tokens_base: int = 40
    output_tokens_base: int = 90
    verbosity: float = 1.0            # multiplier on generated tokens
    confidence_noise: float = 0.10    # router calibration error
    verify_bias: float = 0.0          # extra verification ability

    def capability(self, name: str) -> float:
        return float(self.capabilities.get(name, 0.0))

    def with_capabilities(self) -> dict[str, float]:
        return {c: self.capability(c) for c in CAPABILITIES}


class ModelProvider(ABC):
    def __init__(self, profile: ModelProfile) -> None:
        self.profile = profile

    @property
    def model_id(self) -> str:
        return self.profile.model_id

    @property
    def price(self) -> Price:
        return self.profile.price

    @abstractmethod
    def generate(
        self,
        prompt: str,
        ledger: TokenLedger,
        *,
        task: Task | None = None,
        stage: str = "model",
        max_tokens: int = 512,
        temperature: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> ModelResponse:
        """Generate a response and record ALL tokens in ``ledger``."""

    def verify(
        self,
        candidate: str,
        task: Task,
        ledger: TokenLedger,
        *,
        meta: dict[str, Any] | None = None,
    ) -> tuple[bool, float]:
        """Optional provider-native verification; defaults to unsupported."""
        raise NotImplementedError("provider does not support native verification")
