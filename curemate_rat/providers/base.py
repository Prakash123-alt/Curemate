"""
CureMate RAT — Provider ABC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every LLM backend implements this interface so the engine stays
provider-agnostic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from curemate_rat.models import FinalAssessment, ThinkStep


class BaseLLMProvider(ABC):
    """Abstract base for all LLM providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name (used in ``RATResult.provider_used``)."""

    @abstractmethod
    async def think(
        self,
        system_prompt: str,
        user_message: str,
        *,
        iteration: int,
        timeout: float,
    ) -> ThinkStep:
        """Run one *think* iteration and return a structured ``ThinkStep``.

        Args:
            system_prompt: System-level instruction for the model.
            user_message:  The assembled context + evidence so far.
            iteration:     1-based iteration number.
            timeout:       Maximum seconds to wait.

        Raises:
            RATProviderError: On network / auth / rate-limit failures.
            RATTimeoutError:  If the call exceeds *timeout*.
            RATParseError:    If the response cannot be parsed.
        """

    @abstractmethod
    async def assess(
        self,
        system_prompt: str,
        user_message: str,
        *,
        timeout: float,
    ) -> FinalAssessment:
        """Produce the final assessment after all iterations.

        Args:
            system_prompt: System-level instruction.
            user_message:  Full accumulated context + evidence.
            timeout:       Maximum seconds to wait.

        Raises:
            RATProviderError / RATTimeoutError / RATParseError
        """
