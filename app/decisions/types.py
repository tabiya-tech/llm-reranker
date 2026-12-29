"""Questions put to a decision model and the answers it gives. No IO."""

from __future__ import annotations

from pydantic import Field

from app.domain_base import DomainModel


class ChoiceQuestion(DomainModel):
    """One multiple-choice question about the shared context."""

    instructions: str = Field(description="The question itself.")
    options: dict[str, str] = Field(description="Option id → what choosing it means.")


class ChoiceAnswer(DomainModel):
    """The model's answer to one :class:`ChoiceQuestion`."""

    choice: str = Field(description="Option id with the highest probability.")
    probabilities: dict[str, float] = Field(description="Option id → probability; sums to ~1.")
