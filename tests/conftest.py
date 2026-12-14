import os
import sys
from pathlib import Path

import pytest

os.environ["VIGIL_DISABLE_LLM"] = "1"  # tests are deterministic and never call the API
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def demo():
    """7 learned baseline days + the scripted demo day, in an in-memory index."""
    from vigil.simulation import build_demo

    return build_demo(":memory:", use_llm=False, verbose=False)
