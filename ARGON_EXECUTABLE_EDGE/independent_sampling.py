import numpy as np


MIN_LABEL_GAP_MS = 301_000


def nonoverlapping_training_mask(times, symbols, eligible, minimum_gap_ms):
    timestamps = np.asarray(times, dtype=np.int64)
    symbols = np.asarray(symbols, dtype=object)
    eligible = np.asarray(eligible, dtype=bool)
    if (
        timestamps.ndim != 1
        or symbols.ndim != 1
        or eligible.ndim != 1
        or timestamps.size != symbols.size
        or symbols.size != eligible.size
        or minimum_gap_ms <= 0
        or np.any(np.diff(timestamps) < 0)
    ):
        raise ValueError("invalid chronological sampling inputs")

    selected = np.zeros(eligible.size, dtype=bool)
    last_selected = {}
    for index in np.flatnonzero(eligible):
        symbol = symbols[index]
        timestamp = timestamps[index]
        previous = last_selected.get(symbol)
        if previous is None or timestamp - previous >= minimum_gap_ms:
            selected[index] = True
            last_selected[symbol] = timestamp
    return selected
