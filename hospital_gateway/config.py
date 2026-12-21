
from dataclasses import dataclass
from pathlib import Path
import os

VALID_HOSPITALS = {
    "Hospital_A",
    "Hospital_B",
    "Hospital_C",
}

HOSPITAL_FOLDERS = {
    "Hospital_A": "hospital_a",
    "Hospital_B": "hospital_b",
    "Hospital_C": "hospital_c",
}

DEFAULT_FEATURES = tuple(
    f"feature_{i}" for i in range(1, 9)
)


@dataclass(frozen=True)
class GatewayConfig:
    hospital_id: str
    data_dir: Path
    model_dir: Path
    feature_columns: tuple[str, ...]
    label_column: str
    coordinator_url: str

    @classmethod
    def from_env(cls) -> "GatewayConfig":

        hospital_id = os.getenv(
            "MEDIFED_HOSPITAL_ID", ""
        ).strip()

        if hospital_id not in VALID_HOSPITALS:
            raise ValueError(
                "MEDIFED_HOSPITAL_ID must be "
                "Hospital_A, Hospital_B, or Hospital_C"
            )

        project_root = Path(__file__).resolve().parents[1]

        # Each hospital is assigned its own fixed directory.
        hospital_root = (
            project_root
            / "hospital_gateways"
            / HOSPITAL_FOLDERS[hospital_id]
        ).resolve()

        data_dir = (hospital_root / "data").resolve()
        model_dir = (hospital_root / "models").resolve()

        # Ensure the resolved directories remain inside this hospital.
        if not data_dir.is_relative_to(hospital_root):
            raise ValueError("Invalid hospital data directory")

        if not model_dir.is_relative_to(hospital_root):
            raise ValueError("Invalid hospital model directory")

        features = tuple(
            item.strip()
            for item in os.getenv(
                "MEDIFED_FEATURE_COLUMNS",
                ",".join(DEFAULT_FEATURES)
            ).split(",")
            if item.strip()
        )

        if len(features) != 8:
            raise ValueError(
                "Exactly 8 feature columns are required"
            )

        if len(set(features)) != 8:
            raise ValueError(
                "Feature column names must be unique"
            )

        label = os.getenv(
            "MEDIFED_LABEL_COLUMN", "label"
        ).strip()

        if not label:
            raise ValueError(
                "MEDIFED_LABEL_COLUMN cannot be empty"
            )

        coordinator_url = os.getenv(
            "MEDIFED_COORDINATOR_URL", ""
        ).strip().rstrip("/")

        if coordinator_url and not coordinator_url.startswith("https://"):
            raise ValueError(
                "Coordinator URL must use HTTPS"
            )

        data_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        return cls(
            hospital_id=hospital_id,
            data_dir=data_dir,
            model_dir=model_dir,
            feature_columns=features,
            label_column=label,
            coordinator_url=coordinator_url,
        )
