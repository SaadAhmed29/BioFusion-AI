"""Prediction for one patient."""

from PIL import Image

from .services import (
    classifier_model,
    getFeatures,
    img_transform,
    mamm_model,
    ohe,
    pca_mamm,
    pca_ultra,
    process_structured_input,
    scaler_mamm,
    scaler_sub,
    scaler_ultra,
    ultra_model,
)


def _image_tensor(file):
    return img_transform(Image.open(file).convert("RGB")).unsqueeze(0)


def make_prediction(structured_data, mammogram_file, ultrasound_file):
    """Returns the diagnosis and the model's probability for it, in percent.

    The model was trained on a mammogram and an ultrasound image together, so both are needed.
    """
    struct_vector = process_structured_input(structured_data, ohe, scaler_sub)
    features = getFeatures(
        _image_tensor(mammogram_file),
        _image_tensor(ultrasound_file),
        mamm_model,
        ultra_model,
        scaler_mamm,
        scaler_ultra,
        pca_mamm,
        pca_ultra,
        struct_vector.reshape(1, -1),
    )
    malignant = float(classifier_model.predict_proba(features)[0][1])
    if malignant > 0.5:
        diagnosis, probability = "Malignant", malignant
    else:
        diagnosis, probability = "Benign", 1 - malignant
    return {
        "diagnosis": diagnosis,
        "probability": probability * 100,
        "malignant_probability": malignant,
        "confidence": "High" if malignant > 0.7 or malignant < 0.3 else "Medium",
    }
