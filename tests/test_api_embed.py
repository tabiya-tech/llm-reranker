"""``POST /embed`` end to end, with the embedding client stubbed."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
from app.job_embedding import get_job_embedding_service
from app.job_embedding.client import EmbeddingClient
from app.job_embedding.service import JobEmbeddingService
from app.job_embedding.whitening_repository import WhiteningArtifactRepository
from app.job_ranking import get_job_ranking_service
from tests.ranking_fakes import FixedRankers, build_ranking_service

_DIM = 3072


class _FakeEmbeddingClient(EmbeddingClient):
    def __init__(self, fail: bool = False):
        self.texts: list[str] = []
        self._fail = fail

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._fail:
            raise RuntimeError("quota")
        self.texts.extend(texts)
        return np.tile(np.arange(1, _DIM + 1, dtype=np.float64), (len(texts), 1))


def _serve(monkeypatch, make_settings, client: EmbeddingClient | None, **env: str) -> None:
    settings = make_settings(GEMINI_API_KEY="dummy", **env)
    # The API's lifespan builds the ranking services; they are not under test here.
    ranking = build_ranking_service(settings)
    monkeypatch.setattr(
        get_job_ranking_service,
        "build_job_ranking_service_factory",
        lambda _settings, _llm: FixedRankers(ranking),
    )
    service = JobEmbeddingService(settings, client, WhiteningArtifactRepository())
    monkeypatch.setattr(get_job_embedding_service, "_job_embedding_service_singleton", service)


@pytest.fixture
def served(make_settings, monkeypatch):
    fake = _FakeEmbeddingClient()
    _serve(monkeypatch, make_settings, fake)
    return fake


@pytest.fixture
def http(served):
    with TestClient(api.app) as c:
        yield c


_DOCUMENT = {
    "job_id": "j1",
    "llm_classified_skills": {
        "essential": [{"label": "bake goods"}, {"label": "Bake goods"}],
        "optional": [{"label": "sell products"}],
    },
    "title": "Baker",
}


class TestEmbed:
    def test_embeds_the_skill_labels(self, http, served):
        # GIVEN a ranked job with essential and optional skills
        # WHEN it is embedded
        response = http.post("/embed", json=_DOCUMENT)

        # THEN the vector is the L2-normalised embedding of the deduplicated labels, joined with " | "
        assert response.status_code == 200
        body = response.json()
        assert served.texts == ["bake goods | sell products"]
        assert len(body["job_embedding"]) == _DIM
        assert sum(x * x for x in body["job_embedding"]) == pytest.approx(1.0)
        # AND whitening is off by default, so there is no raw vector and no whitening block
        assert body["raw_embedding"] is None
        assert body["llm_reranker_meta"]["embedding"]["model"] == "gemini-embedding-001"
        assert body["llm_reranker_meta"]["embedding"]["dim"] == _DIM
        assert "whitening" not in body["llm_reranker_meta"]["embedding"]

    def test_a_document_that_already_has_an_embedding_is_embedded_again(self, http, served):
        # GIVEN a ranked_jobs document that already carries a (stale) job_embedding
        # WHEN it is embedded
        response = http.post("/embed", json={**_DOCUMENT, "job_embedding": [0.0] * _DIM})

        # THEN the answer is the new vector, not the old one
        assert response.status_code == 200
        assert response.json()["job_embedding"] != [0.0] * _DIM

    def test_a_job_without_skills_still_gets_a_vector(self, http, served):
        # GIVEN a ranked job with no skills
        # WHEN it is embedded
        response = http.post("/embed", json={"job_id": "j2"})

        # THEN the blank text is embedded, as the batch does
        assert response.status_code == 200
        assert served.texts == [" "]

    def test_rejects_a_body_that_is_not_a_document(self, http):
        response = http.post("/embed", json={"llm_classified_skills": "bake"})

        assert response.status_code == 422
        assert "llm_classified_skills" in response.json()["detail"]

    @pytest.mark.parametrize(
        "skills",
        [
            {"essential": 17, "optional": []},
            {"essential": [{"uri": "x"}], "optional": []},
            {"essential": ["bake goods"], "optional": []},
        ],
    )
    def test_rejects_malformed_skill_entries(self, http, served, skills):
        # GIVEN skills that are not lists of objects with a label
        # WHEN they are embedded THEN it is a 422 and nothing is embedded
        response = http.post("/embed", json={"llm_classified_skills": skills})

        assert response.status_code == 422
        assert served.texts == []

    def test_extra_keys_on_skills_are_accepted(self, http, served):
        skills = {"essential": [{"label": "bake goods", "uri": "u"}], "discarded": []}
        response = http.post("/embed", json={"llm_classified_skills": skills})

        assert response.status_code == 200
        assert served.texts == ["bake goods"]


class TestEmbedUnavailable:
    def test_503_without_a_client(self, make_settings, monkeypatch):
        # GIVEN no GEMINI_API_KEY (so no client)
        _serve(monkeypatch, make_settings, None)

        # WHEN a job is embedded THEN it is a 503, not a document without a vector
        with TestClient(api.app) as c:
            response = c.post("/embed", json=_DOCUMENT)
        assert response.status_code == 503
        assert response.json() == {"detail": "Job embedding unavailable."}

    def test_503_when_the_embedding_call_fails(self, make_settings, monkeypatch):
        _serve(monkeypatch, make_settings, _FakeEmbeddingClient(fail=True))

        with TestClient(api.app) as c:
            response = c.post("/embed", json=_DOCUMENT)
        assert response.status_code == 503

    def test_503_when_switched_off(self, make_settings, monkeypatch):
        _serve(
            monkeypatch, make_settings, _FakeEmbeddingClient(), RERANKER_ENABLE_JOB_EMBEDDING="0"
        )

        with TestClient(api.app) as c:
            response = c.post("/embed", json=_DOCUMENT)
        assert response.status_code == 503

    def test_503_when_the_call_fails_and_errors_are_fatal(self, make_settings, monkeypatch):
        # GIVEN fail-fast is on, so attach() raises instead of swallowing the error
        _serve(
            monkeypatch,
            make_settings,
            _FakeEmbeddingClient(fail=True),
            RERANKER_FAIL_ON_JOB_EMBEDDING_ERROR="1",
        )

        # WHEN a job is embedded THEN it is still the documented 503
        with TestClient(api.app) as c:
            response = c.post("/embed", json=_DOCUMENT)
        assert response.status_code == 503
        assert response.json() == {"detail": "Job embedding unavailable."}
