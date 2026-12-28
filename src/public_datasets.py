"""Label maps for datasets this project is allowed to download directly.

Publisher integers are not our class indices. The active model uses
REAL = 0 and FAKE = 1. These helpers return those names.
"""

from __future__ import annotations

# ThinothW Identity-Isolated set, CC-BY-4.0 curation.
# The dataset card states 0 = fake and 1 = real.
THINOTHW_ID = "ThinothW/Deepfake-Identity-Isolated-Dataset-PreP"
THINOTHW_LABELS = {0: "FAKE", 1: "REAL"}


def thinothw_label(raw: int) -> str:
    try:
        value = int(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"ThinothW label is not an integer: {raw!r}") from error
    if value not in THINOTHW_LABELS:
        raise ValueError(
            f"Unexpected ThinothW label {value}. Expected 0 (fake) or 1 (real)."
        )
    return THINOTHW_LABELS[value]
