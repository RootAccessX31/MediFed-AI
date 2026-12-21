from pathlib import Path
import pandas as pd

def load_local_csv(path: Path, feature_columns: tuple[str, ...], label_column: str):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Local training file not found: {path.name}")

    frame = pd.read_csv(path)
    required = list(feature_columns) + [label_column]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    # Select only explicitly configured model columns; never forward the source frame.
    selected = frame[required].copy()
    return selected
