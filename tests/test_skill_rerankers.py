"""``AbstractReranker`` and its two implementations: chosen by env, same input, same result shape."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from app.decisions import ChoiceAnswer, ChoiceQuestion, DecisionClient, DecisionConfig
from app.decisions.gemini_client import GeminiDecisionClient
from app.job_context import build_job_description_context
from app.job_ranking import get_job_ranking_service
from app.job_ranking.get_job_ranking_service import build_job_ranking_service_factory
from app.job_ranking.prompts.repository import PromptRepository
from app.job_ranking.skill_ranker.decision_step import DecisionReranker
from app.job_ranking.skill_ranker.llm_step import LLMReranker
from app.job_ranking.skill_ranker.parser import DecisionAnswerParser, SkillRankerResponseParser
from app.job_ranking.skill_ranker.prompt import DecisionPromptBuilder, SkillRankerPromptBuilder
from app.job_ranking.skill_ranker.step import AbstractReranker
from app.llm import LlmConfigurationError, LlmInvocationError, build_traced_llm_client
from app.observability.testing import in_memory_tracing
from tests.ranking_fakes import classified_doc, empty_taxonomy
from tests.test_pipeline_integration import ScriptedLlmClient
from utils.classifier_linked_entities import EscoSkillCandidate

pytestmark = pytest.mark.unit

_SCRIPTED = {
    "TARGET_COUNTRY": "kenya",
    "RERANKER_LLM_CLIENT_CLASS": "tests.test_pipeline_integration:ScriptedLlmClient",
    "RERANKER_LLM_MODEL": "scripted-model-v1",
}


def _answer(essential: float, optional: float, discard: float) -> ChoiceAnswer:
    p = {"essential": essential, "optional": optional, "discard": discard}
    return ChoiceAnswer(choice=max(p, key=lambda k: p[k]), probabilities=p)


class FakeDecisionClient(DecisionClient):
    """Answers each question from ``answers``, or ``essential`` to everything."""

    def __init__(self, config: DecisionConfig, answers: list[ChoiceAnswer] | None = None):
        super().__init__(config)
        self.answers = answers
        self.calls: list[tuple[str, list[ChoiceQuestion]]] = []
        self.closed = False

    def _decide(
        self, context: str, questions: list[ChoiceQuestion], *, purpose: str
    ) -> list[ChoiceAnswer]:
        self.calls.append((context, questions))
        if self.answers is not None:
            return self.answers
        return [_answer(0.8, 0.1, 0.1)] * len(questions)

    def close(self) -> None:
        self.closed = True


class TestSelection:
    def test_default_is_the_llm(self, make_settings):
        s = make_settings(GEMINI_API_KEY="k")
        assert s.reranker_skill_ranker == "llm"
        assert s.skill_ranker is s.llm

    def test_decision_and_its_model_come_from_env(self, make_settings):
        s = make_settings(
            GEMINI_API_KEY="k",
            RERANKER_SKILL_RANKER=" Decision ",
            RERANKER_DECISION_MODEL="gemini-decision-9",
            RERANKER_LLM_TIMEOUT_S="30",
            RERANKER_LLM_MAX_ATTEMPTS="2",
        )
        assert s.skill_ranker is s.decision
        d = s.decision
        assert (d.model, d.api_key) == ("gemini-decision-9", "k")
        assert (d.timeout_s, d.max_attempts) == (30, 2)
        assert s.llm.model == "gemini-2.5-flash"

    def test_decision_defaults_and_own_key(self, make_settings):
        s = make_settings(GEMINI_API_KEY="k", RERANKER_DECISION_API_KEY="own")
        assert (s.decision.model, s.decision.api_key) == ("gemini-decision-2", "own")

    def test_unknown_value_is_rejected(self, make_settings):
        with pytest.raises(ValidationError, match="RERANKER_SKILL_RANKER|reranker_skill_ranker"):
            make_settings(RERANKER_SKILL_RANKER="desicion")

    def test_missing_key_fails_at_startup(self, make_settings):
        s = make_settings(**_SCRIPTED, RERANKER_SKILL_RANKER="decision")
        with pytest.raises(LlmConfigurationError, match="RERANKER_DECISION_API_KEY"):
            build_job_ranking_service_factory(s, build_traced_llm_client(s.llm))


def test_both_rerankers_get_the_same_job_and_skills(make_settings):
    s = make_settings(**_SCRIPTED)
    ctx = build_job_description_context(classified_doc(), settings=s)
    taxonomy = empty_taxonomy().model_copy(update={"skill_desc_by_esco": {"id-1": "Write code."}})
    candidates = [EscoSkillCandidate(label="Python", uri="u1", esco_uuid="ID-1")]
    templates = PromptRepository().load(s)
    ScriptedLlmClient.calls = []
    decisions = FakeDecisionClient(s.decision)
    rerankers: list[AbstractReranker] = [
        LLMReranker(
            build_traced_llm_client(s.llm),
            SkillRankerPromptBuilder(templates, s),
            SkillRankerResponseParser(),
            taxonomy,
        ),
        DecisionReranker(
            decisions, DecisionPromptBuilder(templates), DecisionAnswerParser(), taxonomy
        ),
    ]

    llm_result, decision_result = (r.run(ctx, candidates) for r in rerankers)

    assert llm_result.mapped == decision_result.mapped
    llm_prompt = ScriptedLlmClient.calls[0][1]
    ((context, (question,)),) = decisions.calls
    for text in ("Software Engineer", "Build and maintain backend services", "3 years"):
        assert text in llm_prompt and text in context
    for text in ("Python", "Write code."):
        assert text in llm_prompt and text in question.instructions
    assert set(question.options) == {"essential", "optional", "discard"}


def test_decision_answers_become_lists_ordered_by_probability():
    candidates = [
        EscoSkillCandidate(label=label, uri=f"u-{label}", esco_uuid=f"id-{label}")
        for label in ("maybe", "must", "no", "probably", "surely")
    ]
    answers = [
        _answer(0.0, 0.6, 0.4),
        _answer(0.6, 0.4, 0.0),
        _answer(0.1, 0.1, 0.8),
        _answer(0.2, 0.7, 0.1),
        _answer(0.9, 0.1, 0.0),
    ]

    result = DecisionAnswerParser().parse(answers, candidates)

    assert result.essential == ["surely", "must"]
    assert result.optional == ["probably", "maybe"]
    assert result.mapped.essential_skills_uuids == ["id-surely", "id-must"]
    assert result.mapped.optional_uris == ["u-probably", "u-maybe"]
    raw = json.loads(result.raw_response)
    assert raw[2] == {"label": "no", **answers[2].model_dump()}


def test_a_uri_offered_twice_is_kept_once():
    twice = [EscoSkillCandidate(label=label, uri="u") for label in ("a", "b")]
    result = DecisionAnswerParser().parse([_answer(1, 0, 0), _answer(0, 1, 0)], twice)
    assert (result.essential, result.optional) == (["a"], [])


@pytest.mark.integration
def test_pipeline_with_the_decision_reranker(make_settings, monkeypatch):
    s = make_settings(**_SCRIPTED, RERANKER_SKILL_RANKER="decision", GEMINI_API_KEY="k")
    built: list[FakeDecisionClient] = []

    def _client(config: DecisionConfig) -> FakeDecisionClient:
        built.append(FakeDecisionClient(config))
        return built[-1]

    monkeypatch.setattr(get_job_ranking_service, "GeminiDecisionClient", _client)
    ScriptedLlmClient.calls = []
    services = build_job_ranking_service_factory(s, build_traced_llm_client(s.llm))

    ranked = services.get(s).rank(classified_doc()).ranked_document

    assert ranked is not None
    assert [sk.label for sk in ranked.llm_classified_skills.essential] == ["Python"]
    assert [p for p, _ in ScriptedLlmClient.calls] == ["job_attributes"]
    meta = ranked.llm_reranker_meta
    assert meta.skill_ranker_model == "gemini-decision-2"
    assert meta.job_attributes_model == "scripted-model-v1"
    services.close()
    assert built[0].closed


def test_decisions_are_traced_and_a_short_reply_is_an_error():
    client = FakeDecisionClient(DecisionConfig(), answers=[_answer(1, 0, 0)])
    question = ChoiceQuestion(instructions="?", options={"essential": "e"})
    with in_memory_tracing() as spans:
        client.decide("ctx", [question], purpose="skill_ranker")
        with pytest.raises(LlmInvocationError, match="answered 1 of 2"):
            client.decide("ctx", [question, question], purpose="skill_ranker")
        recorded = spans.all()
    assert [span.name for span in recorded] == ["skill_ranker"] * 2
    levels = [span.attributes.get("langfuse.observation.level") for span in recorded]
    assert levels[1] == "ERROR" and levels[0] != "ERROR"


class TestGeminiDecisionClient:
    """The SDK seam, with ``decisions.create`` replaced."""

    def _client(self, monkeypatch, create) -> GeminiDecisionClient:
        client = GeminiDecisionClient(DecisionConfig(api_key="k", timeout_s=30, max_attempts=2))
        monkeypatch.setattr(
            client, "_sdk", SimpleNamespace(decisions=SimpleNamespace(create=create))
        )
        return client

    @staticmethod
    def _reply(questions: dict[str, Any], block: str | None = None) -> SimpleNamespace:
        # Reversed: the API does not promise to answer in question order.
        answers = {
            k: SimpleNamespace(
                type="choice", choice=q["instructions"], probabilities={"a": 1}
            )
            for k, q in reversed(list(questions.items()))
        }
        return SimpleNamespace(
            answers=None if block else answers,
            prompt_feedback=SimpleNamespace(block_reason=block) if block else None,
            usage=SimpleNamespace(total_input_tokens=7),
        )

    def test_http_options(self):
        config = DecisionConfig(api_key="k", timeout_s=30, max_attempts=2)
        options = GeminiDecisionClient(config)._sdk._api_client._http_options
        assert (options.api_version, options.timeout) == ("v1beta", 30000)
        assert options.retry_options is not None and options.retry_options.attempts == 2

    def test_long_lists_are_split_and_stay_in_order(self, monkeypatch):
        sizes: list[int] = []

        def create(*, model, input, questions):
            sizes.append(len(questions))
            return self._reply(questions)

        questions = [ChoiceQuestion(instructions=str(i), options={"a": "A"}) for i in range(1001)]
        answers = self._client(monkeypatch, create).decide("ctx", questions, purpose="p")
        assert sizes == [1000, 1]
        assert [a.choice for a in answers] == [str(i) for i in range(1001)]

    def test_blocked_prompt(self, monkeypatch):
        client = self._client(monkeypatch, lambda **k: self._reply(k["questions"], "safety"))
        with pytest.raises(LlmInvocationError, match="blocked"):
            client.decide("c", [ChoiceQuestion(instructions="q", options={"a": "A"})], purpose="p")

    @pytest.mark.parametrize(
        ("status", "error"), [(404, LlmConfigurationError), (400, LlmInvocationError)]
    )
    def test_error_translation(self, monkeypatch, status, error):
        class ApiError(Exception):
            status_code = status

        def create(**_):
            raise ApiError("boom")

        client = self._client(monkeypatch, create)
        with pytest.raises(error, match="boom"):
            client.decide("c", [ChoiceQuestion(instructions="q", options={"a": "A"})], purpose="p")
