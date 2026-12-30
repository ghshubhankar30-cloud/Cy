"""Dataset registry for the 12 MedMNIST 2D benchmarks used in CycliST (Ch. 8).

Uses an explicit flag-to-domain mapping (never string stripping) so
``organamnist`` maps to ``organ_a`` rather than ``organa``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# Explicit mapping from MedMNIST official flag -> internal domain key.
DOMAIN_MAP: Dict[str, str] = {
    "pathmnist": "path",
    "chestmnist": "chest",
    "dermamnist": "derma",
    "octmnist": "oct",
    "pneumoniamnist": "pneumonia",
    "retinamnist": "retina",
    "breastmnist": "breast",
    "bloodmnist": "blood",
    "organamnist": "organ_a",
    "organcmnist": "organ_c",
    "organsmnist": "organ_s",
    "tissuemnist": "tissue",
}

DOMAIN_TO_FLAG: Dict[str, str] = {v: k for k, v in DOMAIN_MAP.items()}

ALL_DOMAINS: List[str] = list(DOMAIN_MAP.values())


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata specification for one MedMNIST 2D dataset."""

    domain_key: str
    medmnist_flag: str
    display_name: str
    num_classes: int
    task: str  # "multi-class" | "multi-label" | "binary" | "ordinal"
    medmnist_task: str  # Expected task string in medmnist.INFO[flag]["task"]
    num_channels: int  # Native channel count in MedMNIST
    python_class: str  # Class name in medmnist package


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "path": DatasetSpec(
        domain_key="path",
        medmnist_flag="pathmnist",
        display_name="PathMNIST",
        num_classes=9,
        task="multi-class",
        medmnist_task="multi-class",
        num_channels=3,
        python_class="PathMNIST",
    ),
    "chest": DatasetSpec(
        domain_key="chest",
        medmnist_flag="chestmnist",
        display_name="ChestMNIST",
        num_classes=14,
        task="multi-label",
        medmnist_task="multi-label, binary-class",
        num_channels=1,
        python_class="ChestMNIST",
    ),
    "derma": DatasetSpec(
        domain_key="derma",
        medmnist_flag="dermamnist",
        display_name="DermaMNIST",
        num_classes=7,
        task="multi-class",
        medmnist_task="multi-class",
        num_channels=3,
        python_class="DermaMNIST",
    ),
    "oct": DatasetSpec(
        domain_key="oct",
        medmnist_flag="octmnist",
        display_name="OCTMNIST",
        num_classes=4,
        task="multi-class",
        medmnist_task="multi-class",
        num_channels=1,
        python_class="OCTMNIST",
    ),
    "pneumonia": DatasetSpec(
        domain_key="pneumonia",
        medmnist_flag="pneumoniamnist",
        display_name="PneumoniaMNIST",
        num_classes=2,
        task="binary",
        medmnist_task="binary-class",
        num_channels=1,
        python_class="PneumoniaMNIST",
    ),
    "retina": DatasetSpec(
        domain_key="retina",
        medmnist_flag="retinamnist",
        display_name="RetinaMNIST",
        num_classes=5,
        task="ordinal",
        medmnist_task="ordinal-regression",
        num_channels=3,
        python_class="RetinaMNIST",
    ),
    "breast": DatasetSpec(
        domain_key="breast",
        medmnist_flag="breastmnist",
        display_name="BreastMNIST",
        num_classes=2,
        task="binary",
        medmnist_task="binary-class",
        num_channels=1,
        python_class="BreastMNIST",
    ),
    "blood": DatasetSpec(
        domain_key="blood",
        medmnist_flag="bloodmnist",
        display_name="BloodMNIST",
        num_classes=8,
        task="multi-class",
        medmnist_task="multi-class",
        num_channels=3,
        python_class="BloodMNIST",
    ),
    "organ_a": DatasetSpec(
        domain_key="organ_a",
        medmnist_flag="organamnist",
        display_name="OrganAMNIST",
        num_classes=11,
        task="multi-class",
        medmnist_task="multi-class",
        num_channels=1,
        python_class="OrganAMNIST",
    ),
    "organ_c": DatasetSpec(
        domain_key="organ_c",
        medmnist_flag="organcmnist",
        display_name="OrganCMNIST",
        num_classes=11,
        task="multi-class",
        medmnist_task="multi-class",
        num_channels=1,
        python_class="OrganCMNIST",
    ),
    "organ_s": DatasetSpec(
        domain_key="organ_s",
        medmnist_flag="organsmnist",
        display_name="OrganSMNIST",
        num_classes=11,
        task="multi-class",
        medmnist_task="multi-class",
        num_channels=1,
        python_class="OrganSMNIST",
    ),
    "tissue": DatasetSpec(
        domain_key="tissue",
        medmnist_flag="tissuemnist",
        display_name="TissueMNIST",
        num_classes=8,
        task="multi-class",
        medmnist_task="multi-class",
        num_channels=1,
        python_class="TissueMNIST",
    ),
}

# Published Test AUC (%) reference targets from Alberti (2026), Table 8.1 (p. 32).
TABLE_8_1_TARGETS: Dict[str, Tuple[float, float, float]] = {
    # domain_key: (baseline_auc, baseline_std, cyclist_auc)
    "path": (96.90, 1.26, 98.28),
    "chest": (78.74, 1.63, 81.60),
    "derma": (93.94, 1.73, 97.42),
    "oct": (97.75, 1.70, 99.71),
    "pneumonia": (97.32, 1.47, 99.07),
    "retina": (74.00, 0.78, 80.60),
    "breast": (86.72, 1.37, 92.47),
    "blood": (99.89, 0.07, 99.96),
    "tissue": (94.30, 0.71, 94.91),
    "organ_a": (99.56, 0.11, 99.71),
    "organ_c": (98.75, 0.28, 99.19),
    "organ_s": (96.94, 0.53, 97.62),
}


def get_spec(domain_key: str) -> DatasetSpec:
    """Return the DatasetSpec for an explicit domain key."""
    if domain_key not in DATASET_SPECS:
        raise KeyError(
            f"Unknown domain key {domain_key!r}. Valid keys: {ALL_DOMAINS}"
        )
    return DATASET_SPECS[domain_key]


def get_num_outputs(
    domain_key: str,
    binary_mode: str = "two_logit_ce",
    ordinal_mode: str = "cumulative_bce",
) -> int:
    """Return the classification head output dimension for a domain."""
    spec = get_spec(domain_key)
    if spec.task == "multi-class":
        return spec.num_classes
    if spec.task == "multi-label":
        return spec.num_classes
    if spec.task == "binary":
        if binary_mode == "two_logit_ce":
            return 2
        if binary_mode == "one_logit_bce":
            return 1
        raise ValueError(f"Unsupported binary_mode: {binary_mode!r}")
    if spec.task == "ordinal":
        if ordinal_mode == "cumulative_bce":
            return spec.num_classes - 1  # K-1 cumulative thresholds P(y > k)
        if ordinal_mode == "ce":
            return spec.num_classes
        raise ValueError(f"Unsupported ordinal_mode: {ordinal_mode!r}")
    raise ValueError(f"Unknown task type {spec.task!r} for domain {domain_key!r}")


def validate_domains(domains: Optional[List[str]]) -> List[str]:
    """Validate and return ordered domain keys."""
    if domains is None:
        return list(ALL_DOMAINS)
    seen = set()
    validated: List[str] = []
    for d in domains:
        if d not in DATASET_SPECS:
            raise KeyError(f"Unknown domain key {d!r}. Valid keys: {ALL_DOMAINS}")
        if d in seen:
            raise ValueError(f"Duplicate domain key {d!r} in domain list")
        seen.add(d)
        validated.append(d)
    if not validated:
        raise ValueError("Domain list must not be empty")
    return validated


def verify_against_medmnist_info(domains: Optional[List[str]] = None) -> Dict[str, Dict]:
    """Verify DATASET_SPECS against the installed ``medmnist.INFO`` metadata.

    Raises AssertionError on any mismatch between expected specs and package metadata.
    """
    import medmnist

    info = medmnist.INFO
    verified: Dict[str, Dict] = {}
    for domain_key in validate_domains(domains):
        spec = get_spec(domain_key)
        assert spec.medmnist_flag in info, (
            f"Flag {spec.medmnist_flag!r} missing from medmnist.INFO"
        )
        entry = info[spec.medmnist_flag]
        actual_num_classes = len(entry["label"])
        actual_task = entry["task"]
        actual_channels = entry["n_channels"]
        actual_class = entry["python_class"]

        assert actual_num_classes == spec.num_classes, (
            f"{spec.medmnist_flag}: expected {spec.num_classes} classes, "
            f"got {actual_num_classes}"
        )
        assert actual_task == spec.medmnist_task, (
            f"{spec.medmnist_flag}: expected task {spec.medmnist_task!r}, "
            f"got {actual_task!r}"
        )
        assert actual_channels == spec.num_channels, (
            f"{spec.medmnist_flag}: expected {spec.num_channels} channels, "
            f"got {actual_channels}"
        )
        assert actual_class == spec.python_class, (
            f"{spec.medmnist_flag}: expected class {spec.python_class!r}, "
            f"got {actual_class!r}"
        )
        verified[domain_key] = {
            "flag": spec.medmnist_flag,
            "num_classes": actual_num_classes,
            "task": actual_task,
            "n_channels": actual_channels,
            "python_class": actual_class,
        }
    return verified
