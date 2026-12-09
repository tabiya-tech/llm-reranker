"""LLM Reranker — Infra Stack

Deploys:
  - Secret Manager references (MONGODB_URI, GEMINI_API_KEY)
  - Cloud Run Job (llm-reranker) for batch processing
  - Cloud Run Service (llm-reranker-api) for single-document HTTP API

Note: the Cloud Run Job sends all outbound traffic through the job pipeline's Cloud NAT,
so it reaches MongoDB Atlas from one static IP. The NAT, its network and subnet are
created by the scraper's IaC stack (scraper/iac/infra/static_egress.py); deploy that
stack first.

Note: Artifact Registry is shared with the scraper and managed by the scraper's
IaC stack. This stack references images by URI only.

Required Pulumi config:
  tabiya-horizon-reranker-infra:project                — GCP project ID
  tabiya-horizon-reranker-infra:region                 — GCP region (default: us-central1)
  tabiya-horizon-reranker-infra:rerankerImage          — Job image URI (injected by CI)
  tabiya-horizon-reranker-infra:rerankerServiceImage   — Service image URI (injected by CI)
  tabiya-horizon-reranker-infra:mongodbSecretId        — Secret ID for MONGODB_URI (default: MONGODB_URI)
  tabiya-horizon-reranker-infra:geminiSecretId         — Secret ID for GEMINI_API_KEY (default: GEMINI_API_KEY)

  # Job env / resources
  tabiya-horizon-reranker-infra:enableLlm3                            — "0" or "1" (default: 0)
  tabiya-horizon-reranker-infra:parallelWorkers                       — int as string (default: 4)
  tabiya-horizon-reranker-infra:overlapLlm1Llm2                       — "0" or "1" (default: 1)
  tabiya-horizon-reranker-infra:classifiedLinkedEntityLabelDedupeTypes — comma list (default: occupation,skill)
  tabiya-horizon-reranker-infra:enableJobEmbedding                    — "0" or "1" (default: 1)
  tabiya-horizon-reranker-infra:concatWhiteningEnabled                — "0" or "1" (default: 0)
  tabiya-horizon-reranker-infra:concatWhiteningPath                   — artifact path (default: resources/concat_whitening_gemini.npz)
  tabiya-horizon-reranker-infra:concatWhiteningRequired               — "0" or "1" (default: 1)
  tabiya-horizon-reranker-infra:jobMemory                             — default: 2Gi
  tabiya-horizon-reranker-infra:jobCpu                                — default: 1000m
  tabiya-horizon-reranker-infra:jobTimeout                            — default: 14400s
  tabiya-horizon-reranker-infra:jobMaxRetries                         — default: 3
  tabiya-horizon-reranker-infra:egressNetwork     — VPC of the pipeline NAT (default: job-pipeline-egress-network)
  tabiya-horizon-reranker-infra:egressSubnetwork  — its subnet (default: job-pipeline-egress-subnet)
                                                  Set both to "none" to deploy the job without static egress.

  # Optional: extra env vars baked into the Cloud Run Job (map of name -> value).
  # Country and language selection normally arrive as per-execution overrides from the
  # GCP Workflow (TARGET_COUNTRY, MONGODB_DATABASE), so one image serves every country
  # and every language. Use this only for a stack that should default to one country,
  # e.g. an Argentina-only stack:
  #   tabiya-horizon-reranker-infra:extraEnv:
  #     TARGET_COUNTRY: argentina
  #     MONGODB_DATABASE: ArgentinaJobs_V2
  # TARGET_COUNTRY=argentina already implies RERANKER_LANGUAGE=es (and with it the whole
  # resources/es/ pack); set RERANKER_LANGUAGE explicitly only to break that pairing.
  # Unset (the default) leaves the deployed job unchanged.
  tabiya-horizon-reranker-infra:extraEnv                              — default: {}

  # Optional: secret-backed env vars for the Cloud Run Job (map of env name -> secret
  # reference, "<secretId>" or "<secretId>:<version>"). Use this for credentials, which
  # must not sit in Pulumi config as plaintext. Its main use is a non-Gemini reranker
  # model: RERANKER_LLM_PROVIDER / RERANKER_LLM_MODEL go in extraEnv, the key here:
  #   tabiya-horizon-reranker-infra:extraSecrets:
  #     RERANKER_LLM_API_KEY: RERANKER_LLM_API_KEY
  # The secret must already exist in this project and be readable by the job's service
  # account. Unset (the default) leaves the deployed job unchanged.
  tabiya-horizon-reranker-infra:extraSecrets                          — default: {}

  # Service resources
  tabiya-horizon-reranker-infra:serviceMemory                         — default: 4Gi
  tabiya-horizon-reranker-infra:serviceCpu                            — default: 2
  tabiya-horizon-reranker-infra:serviceTimeoutSeconds                 — default: 3600
  tabiya-horizon-reranker-infra:serviceContainerConcurrency           — default: 4
  tabiya-horizon-reranker-infra:serviceMaxScale                       — default: 10
  tabiya-horizon-reranker-infra:serviceContainerPort                  — default: 8080
  tabiya-horizon-reranker-infra:serviceStartupProbePeriodSeconds      — default: 240
  tabiya-horizon-reranker-infra:serviceStartupProbeTimeoutSeconds     — default: 240
"""

from secrets import get_secret_references

import pulumi
from cloud_run_job import create_reranker_job
from cloud_run_service import create_reranker_service

config = pulumi.Config()
project = config.require("project")
region = config.get("region") or "us-central1"
reranker_image = config.require("rerankerImage")
reranker_service_image = config.require("rerankerServiceImage")

mongodb_secret_id = config.get("mongodbSecretId") or "MONGODB_URI"
gemini_secret_id = config.get("geminiSecretId") or "GEMINI_API_KEY"

enable_llm3 = config.get("enableLlm3") or "0"
parallel_workers = config.get("parallelWorkers") or "4"
overlap_llm1_llm2 = config.get("overlapLlm1Llm2") or "1"
classified_linked_entity_label_dedupe_types = (
    config.get("classifiedLinkedEntityLabelDedupeTypes") or "occupation,skill"
)
enable_job_embedding = config.get("enableJobEmbedding") or "1"
concat_whitening_enabled = config.get("concatWhiteningEnabled") or "0"
concat_whitening_path = config.get("concatWhiteningPath") or "resources/concat_whitening_gemini.npz"
concat_whitening_required = config.get("concatWhiteningRequired") or "1"

extra_env = config.get_object("extraEnv") or {}
extra_secrets = config.get_object("extraSecrets") or {}

job_memory = config.get("jobMemory") or "2Gi"
job_cpu = config.get("jobCpu") or "1000m"
job_timeout = config.get("jobTimeout") or "14400s"
job_max_retries = int(config.get("jobMaxRetries") or "3")

# Created by the scraper stack; see the module docstring.
egress_network = config.get("egressNetwork") or "job-pipeline-egress-network"
egress_subnetwork = config.get("egressSubnetwork") or "job-pipeline-egress-subnet"
if "none" in (egress_network, egress_subnetwork):
    egress_network = egress_subnetwork = None

service_memory = config.get("serviceMemory") or "4Gi"
service_cpu = config.get("serviceCpu") or "2"
service_timeout_seconds = int(config.get("serviceTimeoutSeconds") or "3600")
service_container_concurrency = int(config.get("serviceContainerConcurrency") or "4")
service_max_scale = int(config.get("serviceMaxScale") or "10")
service_container_port = int(config.get("serviceContainerPort") or "8080")
service_startup_probe_period_seconds = int(config.get("serviceStartupProbePeriodSeconds") or "240")
service_startup_probe_timeout_seconds = int(
    config.get("serviceStartupProbeTimeoutSeconds") or "240"
)

secrets = get_secret_references(
    project=project,
    mongodb_secret_id=mongodb_secret_id,
    gemini_secret_id=gemini_secret_id,
)

reranker_job = create_reranker_job(
    project=project,
    region=region,
    reranker_image=reranker_image,
    mongodb_uri_secret=secrets["mongodb_uri"],
    gemini_api_key_secret=secrets["gemini_api_key"],
    enable_llm3=enable_llm3,
    parallel_workers=parallel_workers,
    overlap_llm1_llm2=overlap_llm1_llm2,
    classified_linked_entity_label_dedupe_types=classified_linked_entity_label_dedupe_types,
    enable_job_embedding=enable_job_embedding,
    concat_whitening_enabled=concat_whitening_enabled,
    concat_whitening_path=concat_whitening_path,
    concat_whitening_required=concat_whitening_required,
    memory=job_memory,
    cpu=job_cpu,
    timeout=job_timeout,
    max_retries=job_max_retries,
    extra_env=extra_env,
    extra_secrets=extra_secrets,
    egress_network=egress_network,
    egress_subnetwork=egress_subnetwork,
)
pulumi.export("rerankerJobName", reranker_job.name)

reranker_service = create_reranker_service(
    project=project,
    region=region,
    reranker_service_image=reranker_service_image,
    gemini_api_key_secret=secrets["gemini_api_key"],
    memory=service_memory,
    cpu=service_cpu,
    timeout_seconds=service_timeout_seconds,
    container_concurrency=service_container_concurrency,
    max_scale=service_max_scale,
    container_port=service_container_port,
    startup_probe_period_seconds=service_startup_probe_period_seconds,
    startup_probe_timeout_seconds=service_startup_probe_timeout_seconds,
)
pulumi.export("rerankerServiceName", reranker_service.name)
pulumi.export("rerankerServiceUrl", reranker_service.uri)
