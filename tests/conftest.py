"""Test isolation: point every data path at a temp dir BEFORE `config.settings` is imported,
and disable model-dependent features so the suite runs offline and deterministically."""
import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="rag_tests_"))
os.environ.update({
    "CHROMA_PERSIST_DIR": str(_TMP / "chroma"),
    "SQLITE_PATH": str(_TMP / "sqlite" / "app.db"),
    "CHECKPOINT_DB_PATH": str(_TMP / "sqlite" / "checkpoints.db"),
    "CHAT_DB_PATH": str(_TMP / "sqlite" / "chat.db"),
    "DATA_VERSION_PATH": str(_TMP / "sqlite" / "data_version"),
    "KG_PATH": str(_TMP / "kg" / "graph.json"),
    "DOCUMENTS_DIR": str(_TMP / "documents"),
    "EXCEL_DIR": str(_TMP / "excel"),
    "PLOTS_OUTPUT_DIR": str(_TMP / "outputs"),
    "GUARDRAIL_LLM_CHECK": "false",
    "CACHE_ENABLED": "false",
    "LOG_LEVEL": "WARNING",
})
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(scope="session")
def tmp_root() -> Path:
    return _TMP


@pytest.fixture(scope="session")
def protein_db():
    """A small table shaped like the real protein_sources__foods table."""
    from database.db_manager import get_engine

    df = pd.DataFrame({
        "food": ["Soybean", "Lentil", "Maize", "Egg (whole)", "Beef (ground)"],
        "category": ["plant", "plant", "plant", "animal", "animal"],
        "protein_g_per_100g": [36.49, 24.63, 9.42, 12.56, 18.59],
        "amino_acid_score": [1.43, 0.98, 0.62, 1.47, 0.85],
        "limiting_amino_acid": ["valine", "sulfur_amino_acids", "lysine", "leucine", "tryptophan"],
    })
    df.to_sql("protein_sources__foods", get_engine(), if_exists="replace", index=False)
    return df
