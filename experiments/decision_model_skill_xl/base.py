"""Settings, paths and the Vertex AI connection shared by the scripts. Everything local comes from environment variables."""

import logging
import os
import sys
from pathlib import Path

import dotenv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
dotenv.load_dotenv = lambda *a, **k: False  # app.config would otherwise load the repo's own .env
logging.disable(logging.WARNING)
os.environ.update(
    {
        "TARGET_COUNTRY": "zambia",
        "RERANKER_ENABLE_TRACING": "0",
        "RERANKER_ENABLE_LLM3": "0",  # occupation skills off
        "RERANKER_OVERLAP_LLM1_LLM2": "1",  # skill sorting and job attributes in parallel
        "CLASSIFIED_LINKED_ENTITY_TYPES": "occupation,skill",
        "CLASSIFIED_LINKED_ENTITY_MIN_SIMILARITY": "0.60",
        "CLASSIFIED_LINKED_ENTITY_MIN_SIMILARITY_STRICT": "1",
        "CLASSIFIED_LINKED_ENTITY_LABEL_DEDUPE_TYPES": "occupation,skill",
        "OCCUPATION_SKILL_RELATION_OCCUPATION_TYPES": "escooccupation",
        "OCCUPATION_RELATION_LOOKUP": "esco_uuid_bridge",
        "OCCUPATION_RELATION_ESCO_FALLBACK": "1",
        "GEMINI_API_KEY": "unused-vertex",  # the calls go through Vertex AI
    }
)
from app.llm.providers.gemini import GeminiLlmClient


def path_setting(name: str) -> Path:
    """A required path from the environment (see README.md)."""
    if not os.environ.get(name):
        raise SystemExit(f"Set {name}; see README.md")
    return Path(os.environ[name]).expanduser()


def vertex_client():
    from google import genai
    from google.genai import types
    from google.oauth2 import service_account

    cred = service_account.Credentials.from_service_account_file(
        str(path_setting("GOOGLE_APPLICATION_CREDENTIALS")),
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    return genai.Client(
        vertexai=True,
        project=cred.project_id,
        location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
        credentials=cred,
        # attempts=1: the SDK's hidden retries are off, so every failed request is counted
        http_options=types.HttpOptions(
            timeout=300000, retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )


class VertexLlm(GeminiLlmClient):
    """The reranker's own Gemini client (config, schema, retries); only the connection differs."""

    def _reset_client(self):
        pass
