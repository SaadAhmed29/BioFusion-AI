"""Loads the trained models and turns the inputs into the classifier's features."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from joblib import load

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# The pickles only load with the scikit-learn version they were saved with (1.6.0).
# Loading a pickle runs code from it, so only load these trusted files.
scaler_mamm = load(MODELS_DIR / "scaler_mamm.pkl")
scaler_ultra = load(MODELS_DIR / "scaler_ultra.pkl")
pca_mamm = load(MODELS_DIR / "pca_mamm.pkl")
pca_ultra = load(MODELS_DIR / "pca_ultra.pkl")
classifier_model = load(MODELS_DIR / "GB_classifier_model.pkl")
ohe = load(MODELS_DIR / "onehot_encod.pkl")
scaler_sub = load(MODELS_DIR / "numeric_scaler.pkl")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CATEGORICAL_COLS = [
    "breast_density", "mass shape", "mass margins",
    "family_history", "hormone_therapy", "previous_biopsy",
    "breastfeeding", "breast_pain", "brca_mutation_status",
]
NUMERIC_COLS = ["subtlety", "age", "bmi"]


def load_mobilenet_model(weights_path):
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, 128),
        nn.ReLU(),
        nn.Linear(128, 1),
        nn.Sigmoid(),
    )
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    return model.features  # use only feature extractor


img_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

mamm_model = load_mobilenet_model(MODELS_DIR / "mammogram_model.pth")
ultra_model = load_mobilenet_model(MODELS_DIR / "ultrasound_model.pth")


def extract_image_features(model, images):
    with torch.no_grad():
        feats = model(images.to(DEVICE))
        feats = feats.mean([2, 3])  # global average pooling
    return feats.cpu().numpy()


def getFeatures(mamm, ult, mam_model, ult_model, s_mamm, s_ultra, pc_mamm, pc_ultra, struct_vector):
    mamm_feats = pc_mamm.transform(s_mamm.transform(extract_image_features(mam_model, mamm)))
    ultra_feats = pc_ultra.transform(s_ultra.transform(extract_image_features(ult_model, ult)))
    return np.concatenate([mamm_feats, ultra_feats, struct_vector], axis=1)


def _matching_category(value, categories):
    """Finds the category the encoder was trained with, ignoring case and number formatting.

    The encoder ignores unknown values, which would silently drop an answer
    (for example "yes" where it was trained on "Yes"), so they are rejected here.
    """
    for category in categories:
        if str(category).strip().lower() == str(value).strip().lower():
            return category
    raise ValueError(f"Unknown value {value!r}, expected one of {[str(c) for c in categories]}")


def process_structured_input(metadata_dict, onehot, scaler_sb):
    """Encodes the 9 categorical and 3 numeric clinical inputs like the training data."""
    row = {
        col: _matching_category(metadata_dict[col], cats)
        for col, cats in zip(onehot.feature_names_in_, onehot.categories_)
    }
    encoded_cat = onehot.transform(pd.DataFrame([row], columns=list(onehot.feature_names_in_)))
    numeric = pd.DataFrame([[float(metadata_dict[col]) for col in NUMERIC_COLS]], columns=NUMERIC_COLS)
    scaled_num = scaler_sb.transform(numeric)
    return np.concatenate([encoded_cat, scaled_num], axis=1).squeeze()
