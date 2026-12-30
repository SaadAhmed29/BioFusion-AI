import logging

from django.shortcuts import render

from core.predict import make_prediction

from .forms import MedicalDiagnosisForm

logger = logging.getLogger(__name__)

FIELD_NAMES = {"mass_shape": "mass shape", "mass_margins": "mass margins"}


def diagnosis_view(request):
    form = MedicalDiagnosisForm(request.POST or None, request.FILES or None)
    if request.method != "POST" or not form.is_valid():
        return render(request, "prediction/form.html", {"form": form})

    structured_data = {
        FIELD_NAMES.get(name, name): value
        for name, value in form.cleaned_data.items()
        if name not in ("mammogram", "ultrasound")
    }
    try:
        prediction = make_prediction(
            structured_data, form.cleaned_data["mammogram"], form.cleaned_data["ultrasound"]
        )
    except Exception:
        logger.exception("Prediction failed")
        results = {"error": "The analysis failed. Please check the images and try again.",
                   "diagnosis": "Error", "probability": None}
        return render(request, "prediction/results.html", {"results": results}, status=500)

    results = {
        **prediction,
        "probability_type": "of malignancy" if prediction["diagnosis"] == "Malignant" else "of being benign",
        "input_data": structured_data,
    }
    return render(request, "prediction/results.html", {"results": results})
