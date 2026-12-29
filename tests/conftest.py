from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def tok():
    from mac_peplm.data.sources import BUILT
    from mac_peplm.tokenizer.tokenizer import MacTokenizer
    return MacTokenizer(BUILT / "vocab.json")
