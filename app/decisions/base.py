"""The seam between the reranker and a decision model.

An :class:`~app.llm.base.LlmClient` writes text that has to be parsed. A decision model
instead answers fixed multiple-choice questions about a shared context and returns a
probability per option, so there is nothing to parse and no answer outside the options.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from pydantic import Field

from app.decisions.types import ChoiceAnswer, ChoiceQuestion
from app.llm.base import ModelConfig
from app.llm.errors import LlmInvocationError
from app.observability import traced_observation, update_observation

DEFAULT_DECISION_MODEL = "gemini-decision-2"


class DecisionConfig(ModelConfig):
    """Resolved decision-model selection (``Settings.decision``)."""

    MODEL_ENV: ClassVar[str] = "RERANKER_DECISION_MODEL"
    API_KEY_ENV: ClassVar[str] = "RERANKER_DECISION_API_KEY"

    provider: str = Field(default="gemini", description="Provider serving the decision model.")
    model: str = Field(
        default=DEFAULT_DECISION_MODEL, description="Model id, e.g. `gemini-decision-2`."
    )


class DecisionClient(ABC):
    """One configured decision model. Shared across threads, like an ``LlmClient``.

    Implementations raise :class:`~app.llm.errors.LlmConfigurationError` for anything a retry
    cannot fix and :class:`~app.llm.errors.LlmInvocationError` for a failed call.
    """

    def __init__(self, config: DecisionConfig) -> None:
        self.config = config

    @property
    def model(self) -> str:
        return self.config.model

    def decide(
        self, context: str, questions: list[ChoiceQuestion], *, purpose: str
    ) -> list[ChoiceAnswer]:
        """One answer per question, in order; recorded as a generation named ``purpose``."""
        with traced_observation(
            name=purpose,
            as_type="generation",
            input={"context": context, "questions": [q.model_dump() for q in questions]},
            model=self.model,
            metadata={"purpose": purpose, "provider": self.config.provider},
        ) as generation:
            try:
                answers = self._decide(context, questions, purpose=purpose)
                if len(answers) != len(questions):
                    raise LlmInvocationError(
                        f"{self.config.describe()}[{purpose}] answered {len(answers)} of "
                        f"{len(questions)} questions"
                    )
            except Exception as e:
                update_observation(
                    generation, level="ERROR", status_message=f"{type(e).__name__}: {e}"
                )
                raise
            update_observation(generation, output=[a.model_dump() for a in answers])
        return answers

    @abstractmethod
    def _decide(
        self, context: str, questions: list[ChoiceQuestion], *, purpose: str
    ) -> list[ChoiceAnswer]:
        """Ask the model; answers in question order."""

    def close(self) -> None:  # noqa: B027 — intentional no-op default, not required to override
        """Release sockets / clients."""
