from pathlib import Path

import joblib
import numpy as np

from features import extract_features


BASE_DIR = Path(__file__).resolve().parent


def test_model_prediction():
    model = joblib.load(
        BASE_DIR / "models" / "wafervision_rf.joblib"
    )

    with np.load(
        BASE_DIR / "assets" / "wafervision_demo.npz",
        allow_pickle=False
    ) as data:
        wafer = data["map_0"]

    features = extract_features(wafer).reshape(1, -1)

    prediction = model.predict(features)
    probabilities = model.predict_proba(features)

    assert prediction[0] in model.classes_
    assert probabilities.shape == (1, 9)
    assert np.isclose(probabilities.sum(), 1.0)
