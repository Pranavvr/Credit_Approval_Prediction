from pathlib import Path
import pandas as pd


def get_project_root() -> Path:
    """
    Returns project root directory.
    """
    return Path(__file__).resolve().parents[3]


def get_default_data_path() -> Path:
    """
    Returns default dataset location.
    """
    return get_project_root() / "data" / "credit_risk_dataset.csv"


def load_credit_data(path: str | None = None) -> pd.DataFrame:
    """
    Load the credit dataset and return a dataframe.
    """

    data_path = Path(path) if path else get_default_data_path()

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)

    return df