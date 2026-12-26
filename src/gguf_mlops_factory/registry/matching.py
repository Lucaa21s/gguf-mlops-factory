"""Correlate catalog evidence without treating model declarations as build measurements."""

import json
from typing import Any

from gguf_mlops_factory.core.contracts import RegistryQuery

Row = dict[str, Any]


def _eligible_profiles(
    profiles: list[Row], query: RegistryQuery, artifact: Row | None
) -> list[Row]:
    eligible = []
    for profile in profiles:
        scoped_id = profile["artifact_id"]
        measured = bool(profile["measured"])
        if artifact is not None:
            if profile["quant_type"] != artifact["quant_type"]:
                continue
            if scoped_id is not None and scoped_id != artifact["artifact_id"]:
                continue
            if scoped_id is None and measured:
                # Unknown build identity cannot prove a registered artifact's memory fit.
                continue
        elif scoped_id is not None:
            continue
        if query.quant_types and profile["quant_type"] not in query.quant_types:
            continue
        context = profile["context_size"]
        if query.min_context is not None and (
            (context is None and measured)
            or (context is not None and context < query.min_context)
        ):
            continue
        if query.gpu_name is not None and (
            profile["gpu_name"] is None
            or profile["gpu_name"].casefold() != query.gpu_name.casefold()
        ):
            continue
        eligible.append(
            profile | {
                "measured": measured,
                "evidence_scope": "artifact" if scoped_id is not None else "model_quant",
            }
        )
    return eligible


def _resource_matches(profile: Row, query: RegistryQuery) -> bool:
    return bool(
        (not query.measured_vram_only or profile["measured"])
        and (query.max_vram_mb is None or profile["estimated_vram_mb"] <= query.max_vram_mb)
    )


def _evaluation_matches(artifact: Row, query: RegistryQuery) -> bool:
    protocol = artifact["protocol"] or {}
    return bool(
        (query.max_mean_kld is None or (
            artifact["mean_kld"] is not None and artifact["mean_kld"] <= query.max_mean_kld
        ))
        and (query.min_same_top_p_pct is None or (
            artifact["same_top_p_pct"] is not None
            and artifact["same_top_p_pct"] >= query.min_same_top_p_pct
        ))
        and (query.eval_file_sha256 is None or (
            protocol.get("eval_file_sha256") == query.eval_file_sha256
        ))
        and (query.baseline_sha256 is None or (
            protocol.get("base_gguf_sha256") == query.baseline_sha256
        ))
        and (query.eval_context_size is None or (
            protocol.get("context_size") == query.eval_context_size
        ))
        and (query.evaluation_status is None or artifact["eval_status"] == query.evaluation_status)
    )


def _needs_evaluation(query: RegistryQuery) -> bool:
    return any(value is not None for value in (
        query.max_mean_kld, query.min_same_top_p_pct, query.eval_file_sha256,
        query.baseline_sha256, query.eval_context_size, query.evaluation_status,
    ))


def _minimum(profiles: list[Row], measured: bool) -> int | None:
    return min(
        (int(p["estimated_vram_mb"]) for p in profiles if p["measured"] == measured),
        default=None,
    )


def match_model(
    model: Row, artifacts: list[Row], profiles: list[Row], query: RegistryQuery
) -> Row | None:
    """Match concrete artifact/evaluation/profile tuples or an explicit model declaration."""
    model["modalities"] = json.loads(model.pop("modalities_json"))
    model["available_quants"] = json.loads(model.pop("available_quants_json"))
    for flag in ("tool_calling", "structured_output", "embeddings"):
        model[flag] = bool(model[flag])
    model["capability_scope"] = "model_declaration"
    model["registered_quants"] = sorted(
        {item["quant_type"] for item in artifacts if item["quant_type"] is not None}
    )
    needs_eval = _needs_evaluation(query)
    needs_resource = (
        query.max_vram_mb is not None or query.measured_vram_only or query.gpu_name is not None
    )
    needs_artifact = (
        query.require_registered_artifact
        or needs_eval
        or query.build_id is not None
        or query.model_revision is not None
        or query.build_validation_status is not None
    )
    matched_artifacts: list[Row] = []
    relevant_profiles: dict[int, Row] = {}
    matched_profiles: dict[int, Row] = {}
    matched_quants: set[str] = set()
    if artifacts:
        model["match_scope"] = "registered_artifacts"
        # Each joined row describes one specific evaluation (or its absence).
        # Never combine quality metrics across evaluations or builds.
        for artifact in artifacts:
            if query.quant_types and artifact["quant_type"] not in query.quant_types:
                continue
            if query.build_id is not None and artifact["build_id"] != query.build_id:
                continue
            if (
                query.model_revision is not None
                and artifact["model_revision"] != query.model_revision
            ):
                continue
            if (
                query.build_validation_status is not None
                and artifact["build_status"] != query.build_validation_status
            ):
                continue
            raw_protocol = artifact.pop("protocol_json")
            artifact["protocol"] = json.loads(raw_protocol) if raw_protocol is not None else None
            artifact["manifest_available"] = bool(artifact["manifest_available"])
            if needs_eval and (
                artifact["eval_id"] is None or not _evaluation_matches(artifact, query)
            ):
                continue
            eligible = _eligible_profiles(profiles, query, artifact)
            qualifying = [p for p in eligible if _resource_matches(p, query)]
            if needs_resource and not qualifying:
                continue
            artifact["matching_resource_profiles"] = qualifying
            matched_artifacts.append(artifact)
            if artifact["quant_type"] is not None:
                matched_quants.add(artifact["quant_type"])
            relevant_profiles.update({p["profile_id"]: p for p in eligible})
            matched_profiles.update({p["profile_id"]: p for p in qualifying})
        if not matched_artifacts:
            return None
    else:
        if needs_artifact:
            return None
        model["match_scope"] = "model_declaration"
        declared = set(model["available_quants"])
        if query.quant_types:
            declared.intersection_update(query.quant_types)
            if not declared:
                return None
        eligible = _eligible_profiles(profiles, query, None)
        if query.quant_types:
            eligible = [p for p in eligible if p["quant_type"] in declared]
        qualifying = [p for p in eligible if _resource_matches(p, query)]
        if needs_resource and not qualifying:
            return None
        if needs_resource:
            matched_quants = {p["quant_type"] for p in qualifying}
            eligible = [p for p in eligible if p["quant_type"] in matched_quants]
        else:
            matched_quants = declared
        relevant_profiles = {p["profile_id"]: p for p in eligible}
        matched_profiles = {p["profile_id"]: p for p in qualifying}

    model["matching_artifacts"] = matched_artifacts
    model["matching_quants"] = sorted(matched_quants)
    model["matching_resource_profiles"] = list(matched_profiles.values())
    model["min_estimated_vram_mb"] = _minimum(list(relevant_profiles.values()), False)
    model["min_measured_vram_mb"] = _minimum(list(relevant_profiles.values()), True)
    return model
