"""Cloud Run Job definition for the llm-reranker batch worker.

All configuration is parameterized via Pulumi config — nothing is hardcoded.
The image URI is injected by CI with the commit SHA tag at deploy time.

Per-country settings (``TARGET_COUNTRY``, ``MONGODB_DATABASE``) and the language
(``RERANKER_LANGUAGE``, which selects the ``resources/<lang>/`` pack and defaults from the
country) are deliberately **not** baked in as named parameters: one deployed image serves
every country and every language, and the GCP Workflow supplies them as env overrides on
each execution. ``extra_env`` exists for the cases where a stack wants a baked-in default —
see ``extraEnv`` in ``__main__.py``.

``extra_secrets`` is the same idea for values that must not sit in Pulumi config as
plaintext. Its reason to exist is the configurable reranker model: selecting a
non-Gemini provider takes plain env vars (``RERANKER_LLM_PROVIDER``,
``RERANKER_LLM_MODEL``, …), but that provider's API key belongs in Secret Manager.
"""

from typing import Mapping, Optional

import pulumi_gcp as gcp


def create_reranker_job(
    project: str,
    region: str,
    reranker_image: str,
    mongodb_uri_secret: gcp.secretmanager.Secret,
    gemini_api_key_secret: gcp.secretmanager.Secret,
    enable_llm3: str,
    parallel_workers: str,
    overlap_llm1_llm2: str,
    classified_linked_entity_label_dedupe_types: str,
    enable_job_embedding: str,
    concat_whitening_enabled: str,
    concat_whitening_path: str,
    concat_whitening_required: str,
    memory: str,
    cpu: str,
    timeout: str,
    max_retries: int,
    extra_env: Optional[Mapping[str, str]] = None,
    extra_secrets: Optional[Mapping[str, str]] = None,
    egress_network: Optional[str] = None,
    egress_subnetwork: Optional[str] = None,
):
    # Names this function already sets — from Secret Manager or a dedicated Pulumi
    # config key. Neither extra_env nor extra_secrets may shadow them.
    reserved = frozenset(
        {
            "MONGODB_URI",
            "GEMINI_API_KEY",
            "RERANKER_ENABLE_LLM3",
            "RERANKER_PARALLEL_WORKERS",
            "RERANKER_OVERLAP_LLM1_LLM2",
            "CLASSIFIED_LINKED_ENTITY_LABEL_DEDUPE_TYPES",
            "RERANKER_ENABLE_JOB_EMBEDDING",
            "RERANKER_CONCAT_WHITENING_ENABLED",
            "RERANKER_CONCAT_WHITENING_PATH",
            "RERANKER_CONCAT_WHITENING_REQUIRED",
        }
    )

    envs = [
        gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
            name="MONGODB_URI",
            value_source=gcp.cloudrunv2.JobTemplateTemplateContainerEnvValueSourceArgs(
                secret_key_ref=gcp.cloudrunv2.JobTemplateTemplateContainerEnvValueSourceSecretKeyRefArgs(
                    secret=mongodb_uri_secret.secret_id,
                    version="latest",
                ),
            ),
        ),
        gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
            name="GEMINI_API_KEY",
            value_source=gcp.cloudrunv2.JobTemplateTemplateContainerEnvValueSourceArgs(
                secret_key_ref=gcp.cloudrunv2.JobTemplateTemplateContainerEnvValueSourceSecretKeyRefArgs(
                    secret=gemini_api_key_secret.secret_id,
                    version="latest",
                ),
            ),
        ),
        gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
            name="RERANKER_ENABLE_LLM3",
            value=enable_llm3,
        ),
        gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
            name="RERANKER_PARALLEL_WORKERS",
            value=parallel_workers,
        ),
        gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
            name="RERANKER_OVERLAP_LLM1_LLM2",
            value=overlap_llm1_llm2,
        ),
        gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
            name="CLASSIFIED_LINKED_ENTITY_LABEL_DEDUPE_TYPES",
            value=classified_linked_entity_label_dedupe_types,
        ),
        gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
            name="RERANKER_ENABLE_JOB_EMBEDDING",
            value=enable_job_embedding,
        ),
        gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
            name="RERANKER_CONCAT_WHITENING_ENABLED",
            value=concat_whitening_enabled,
        ),
        gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
            name="RERANKER_CONCAT_WHITENING_PATH",
            value=concat_whitening_path,
        ),
        gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
            name="RERANKER_CONCAT_WHITENING_REQUIRED",
            value=concat_whitening_required,
        ),
    ]

    # Appended last, and only for non-empty values, so an unset extraEnv leaves the
    # deployed job byte-for-byte identical to before this option existed.
    for name, value in sorted((extra_env or {}).items()):
        if not str(name).strip() or value is None or not str(value).strip():
            continue
        if name in reserved:
            raise ValueError(
                f"extraEnv may not override {name!r} — it is set from Secret Manager or "
                "a dedicated Pulumi config key."
            )
        envs.append(gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(name=name, value=str(value)))

    # Secret-backed env vars: value is "<secretId>" or "<secretId>:<version>". Like
    # extraEnv, an unset extraSecrets leaves the deployed job unchanged. The secret must
    # already exist in this project and be readable by the job's service account — this
    # references it, it does not create it.
    declared_extra_env = {str(n).strip() for n in (extra_env or {})}
    for name, ref in sorted((extra_secrets or {}).items()):
        env_name = str(name).strip()
        secret_ref = str(ref or "").strip()
        if not env_name or not secret_ref:
            continue
        if env_name in reserved:
            raise ValueError(
                f"extraSecrets may not override {env_name!r} — it is set from Secret "
                "Manager or a dedicated Pulumi config key."
            )
        if env_name in declared_extra_env:
            raise ValueError(
                f"{env_name!r} is declared in both extraEnv and extraSecrets — pick one, "
                "so it is unambiguous whether the value comes from config or Secret Manager."
            )
        secret_id, _, version = secret_ref.partition(":")
        envs.append(
            gcp.cloudrunv2.JobTemplateTemplateContainerEnvArgs(
                name=env_name,
                value_source=gcp.cloudrunv2.JobTemplateTemplateContainerEnvValueSourceArgs(
                    secret_key_ref=gcp.cloudrunv2.JobTemplateTemplateContainerEnvValueSourceSecretKeyRefArgs(
                        secret=secret_id.strip(),
                        version=(version.strip() or "latest"),
                    ),
                ),
            )
        )

    # All outbound traffic leaves through the pipeline's Cloud NAT, so MongoDB Atlas sees
    # one static IP. The network and subnet belong to the scraper stack; refer to them by
    # name, in this project and region.
    vpc_access = None
    if egress_network and egress_subnetwork:
        vpc_access = gcp.cloudrunv2.JobTemplateTemplateVpcAccessArgs(
            network_interfaces=[
                gcp.cloudrunv2.JobTemplateTemplateVpcAccessNetworkInterfaceArgs(
                    network=f"projects/{project}/global/networks/{egress_network}",
                    subnetwork=f"projects/{project}/regions/{region}/subnetworks/{egress_subnetwork}",
                )
            ],
            egress="ALL_TRAFFIC",
        )

    job = gcp.cloudrunv2.Job(
        "llm-reranker",
        project=project,
        location=region,
        name="llm-reranker",
        template=gcp.cloudrunv2.JobTemplateArgs(
            task_count=1,
            template=gcp.cloudrunv2.JobTemplateTemplateArgs(
                max_retries=max_retries,
                timeout=timeout,
                vpc_access=vpc_access,
                containers=[
                    gcp.cloudrunv2.JobTemplateTemplateContainerArgs(
                        image=reranker_image,
                        resources=gcp.cloudrunv2.JobTemplateTemplateContainerResourcesArgs(
                            limits={"cpu": cpu, "memory": memory},
                        ),
                        envs=envs,
                    )
                ],
            ),
        ),
        launch_stage="GA",
    )

    return job
