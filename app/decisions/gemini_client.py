"""Gemini's Decisions API (``client.decisions.create``)."""

from __future__ import annotations

from google import genai
from google.genai import types as genai_types
from google.genai.decisions import CreateDecisionResponse

from app.decisions.base import DecisionClient, DecisionConfig
from app.decisions.types import ChoiceAnswer, ChoiceQuestion
from app.llm.errors import LlmConfigurationError, LlmInvocationError
from app.observability import report_usage

# With an API key the Decisions API is only served on v1beta; the SDK's default is v1.
DECISIONS_API_VERSION = "v1beta"

# Most questions the API takes in one request; longer lists are split.
MAX_QUESTIONS_PER_REQUEST = 1000

# Bad key, no access, unknown model: a retry cannot fix these.
_CONFIGURATION_STATUSES = frozenset({401, 403, 404})


class GeminiDecisionClient(DecisionClient):
    """Decisions over the Google GenAI SDK, which also does the transient-failure retries."""

    def __init__(self, config: DecisionConfig) -> None:
        super().__init__(config)
        config.require_model()
        self._sdk = self._build_sdk(config)

    @staticmethod
    def _build_sdk(config: DecisionConfig) -> genai.Client:
        return genai.Client(
            api_key=config.require_api_key(env_hint="GEMINI_API_KEY"),
            http_options=genai_types.HttpOptions(
                api_version=DECISIONS_API_VERSION,
                timeout=int(config.timeout_s * 1000) if config.timeout_s > 0 else None,
                retry_options=genai_types.HttpRetryOptions(attempts=config.max_attempts),
            ),
        )

    def _decide(
        self, context: str, questions: list[ChoiceQuestion], *, purpose: str
    ) -> list[ChoiceAnswer]:
        answers: list[ChoiceAnswer] = []
        input_tokens = 0
        for start in range(0, len(questions), MAX_QUESTIONS_PER_REQUEST):
            response = self._create(
                context, questions[start : start + MAX_QUESTIONS_PER_REQUEST], purpose
            )
            answers.extend(_answers_in_order(response, purpose))
            input_tokens += getattr(response.usage, "total_input_tokens", None) or 0
        report_usage({"input": input_tokens, "output": 0})
        return answers

    def _create(
        self, context: str, questions: list[ChoiceQuestion], purpose: str
    ) -> CreateDecisionResponse:
        try:
            return self._sdk.decisions.create(
                model=self.model,
                input=[{"type": "text", "text": context}],
                questions={
                    str(i): {
                        "type": "choice",
                        "instructions": q.instructions,
                        "criteria": q.options,
                    }
                    for i, q in enumerate(questions)
                },
            )
        except Exception as e:
            if getattr(e, "status_code", None) in _CONFIGURATION_STATUSES:
                raise LlmConfigurationError(
                    f"Decision model {self.model!r} is not usable with this key: {e}. "
                    f"Check RERANKER_DECISION_MODEL and RERANKER_DECISION_API_KEY."
                ) from e
            raise LlmInvocationError(
                f"Gemini Decisions API error [{purpose}] ({type(e).__name__}): {e}"
            ) from e

    def close(self) -> None:
        self._sdk.close()


def _answers_in_order(response: CreateDecisionResponse, purpose: str) -> list[ChoiceAnswer]:
    """Answers by question index. A filtered input comes back with no answers, not an HTTP error."""
    block = getattr(response.prompt_feedback, "block_reason", None)
    if block:
        raise LlmInvocationError(f"Gemini Decisions[{purpose}] prompt was blocked ({block}).")
    answers = response.answers or {}
    out: list[ChoiceAnswer] = []
    for _, a in sorted(answers.items(), key=lambda kv: int(kv[0])):
        if a.type != "choice":
            raise LlmInvocationError(f"Gemini Decisions[{purpose}] returned a {a.type!r} answer.")
        probabilities = {k: float(p) for k, p in a.probabilities.items()}
        out.append(ChoiceAnswer(choice=a.choice, probabilities=probabilities))
    return out
