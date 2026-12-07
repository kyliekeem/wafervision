import numpy as np


def extract_features(wafer):
    wafer = np.asarray(wafer)

    active = np.count_nonzero(wafer)
    failed = np.count_nonzero(wafer == 2)

    features = [
        failed / active if active else 0.0
    ]

    # 8x8 spatial feature grid
    for row in np.array_split(wafer, 8, axis=0):
        for block in np.array_split(row, 8, axis=1):
            active = np.count_nonzero(block)
            failed = np.count_nonzero(block == 2)

            features.append(
                failed / active if active else 0.0
            )

    return np.array(features, dtype=np.float32)
