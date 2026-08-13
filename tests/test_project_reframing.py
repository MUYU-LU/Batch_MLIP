from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import yaml

PROJECT = Path("research/project")


def _load_yaml(name: str):
    return yaml.safe_load((PROJECT / name).read_text(encoding="utf-8"))


def test_evidence_registry_covers_every_experiment_once():
    with (PROJECT / "evidence_registry.csv").open(
        newline="",
        encoding="utf-8",
    ) as handle:
        rows = list(csv.DictReader(handle))

    registered = [row["experiment"] for row in rows]
    experiment_dirs = sorted(
        path.name for path in Path("experiments").iterdir() if path.is_dir()
    )
    assert len(registered) == len(set(registered))
    assert sorted(registered) == experiment_dirs

    assert {row["evidence_status"] for row in rows} <= {
        "accepted_v1_prior",
        "validated_component",
        "benchmark_reference",
        "negative_result",
        "mixed_result",
        "superseded",
        "candidate",
    }
    assert {row["transfer_use"] for row in rows} <= {
        "mechanism_prior",
        "frozen_baseline",
        "action_exclusion",
        "protocol_only",
    }


def test_v1_baseline_binds_the_shipped_refill_policy():
    baseline = _load_yaml("baseline_v1.yaml")
    policy = baseline["provenance"]["refill_policy"]
    payload = Path(policy["path"]).read_bytes()
    experiment_dirs = sorted(
        path.name for path in Path("experiments").iterdir() if path.is_dir()
    )
    experiment_fingerprint = hashlib.sha256(
        "\n".join(experiment_dirs).encode("utf-8")
    ).hexdigest()

    assert baseline["baseline_id"] == "atombit-omc-csp-v1"
    assert baseline["status"] == "frozen"
    assert (
        baseline["provenance"]["implementation_commit"]
        == "6b86516530d4768d85a56d77e5deaba8acde23df"
    )
    assert hashlib.sha256(payload).hexdigest() == policy["sha256"]
    assert baseline["provenance"]["experiment_directory_count"] == len(
        experiment_dirs
    )
    assert (
        baseline["provenance"]["experiment_directory_names_sha256"]
        == experiment_fingerprint
    )
    assert baseline["objective"]["memory_safety_fraction"] == 0.85
    assert not baseline["automatic_decisions"]["multi_device"]["refill"]
    assert not baseline["automatic_decisions"]["external_baseline_dispatch"][
        "automatic_mps_fallback"
    ]


def test_chemical_transfer_protocol_uses_parent_level_splits():
    protocol = _load_yaml("chemical_transfer.yaml")
    split = protocol["parent_level_split_per_domain"]

    assert protocol["parent_selection"]["target_per_domain"] == 200
    assert split["training"] + split["validation"] + split["test"]["total"] == 200
    assert (
        split["test"]["interpolation"]
        + split["test"]["chemical_cluster_ood"]
        == split["test"]["total"]
    )
    assert split["descendants_must_remain_with_parent"]
    assert not protocol["fairness_contract"][
        "old_experiment_timing_labels_allowed_for_fit"
    ]
    assert not protocol["planner_modes"]["zero_shot_transfer"][
        "separate_timing_pilot"
    ]


def test_atombit_public_api_acceptance_binds_capacity_refinement():
    path = Path(
        "experiments/atombit-omc-csp-public-api-acceptance-v1/"
        "results/acceptance-summary.json"
    )
    summary = json.loads(path.read_text(encoding="utf-8"))

    assert summary["status"] == "pass"
    assert summary["decision"] == "accept_atombit_omc_csp_public_api_v1"
    assert summary["capacity_policy"]["policy_id"] == (
        "omc-csp-atombit-h100-capacity-v2"
    )
    assert summary["capacity_policy"]["minimum_memory_growth_margin"] == 1.3
    assert summary["small_pool"]["all_gates_passed"]
    assert summary["large_pool"]["all_gates_passed"]
    assert summary["small_pool"]["converged_count"] == 64
    assert summary["large_pool"]["converged_count"] == 2048
    assert summary["refinement"]["numerical_gates_passed"]
    assert not summary["refinement"]["memory_gate_passed"]


def test_mace_public_api_acceptance_binds_exact_contract():
    path = Path(
        "experiments/mace-omc-csp-public-api-acceptance-v1/"
        "results/acceptance-result.json"
    )
    result = json.loads(path.read_text(encoding="utf-8"))

    assert result["status"] == "pass"
    assert result["decision"] == "accept_public_omc_csp_workflow_v1"
    assert result["contract"]["model"] == "MACE-OFF23-Small"
    assert result["contract"]["model_dtype"] == "torch.float64"
    assert result["workload"]["pool_size"] == 2048
    assert result["workload"]["unique_sources"] == 2048
    assert result["execution"]["convergence_rate"] >= 0.99
    assert result["scheduling"]["capacity_planning"]["policy_id"] == (
        "omc-csp-mace-off23-small-h100-capacity-cached-expandable-v1"
    )
    assert result["scheduling"]["probe"]["model_forward_count"] == 0
    assert result["memory"]["peak_reserved_fraction"] <= 0.85
    assert all(result["gates"].values())
