import numpy as np

from features import extract_features


def test_feature_count():
    wafer = np.ones((16, 16), dtype=int)

    features = extract_features(wafer)

    assert len(features) == 65


def test_all_passing_dies():
    wafer = np.ones((16, 16), dtype=int)

    features = extract_features(wafer)

    assert np.all(features == 0.0)


def test_all_failing_dies():
    wafer = np.full((16, 16), 2, dtype=int)

    features = extract_features(wafer)

    assert np.all(features == 1.0)


def test_defect_ratio():
    wafer = np.ones((16, 16), dtype=int)
    wafer[6:10, 6:10] = 2

    features = extract_features(wafer)

    assert np.isclose(features[0], 16 / 256)
    assert np.any(features[1:] == 1.0)
