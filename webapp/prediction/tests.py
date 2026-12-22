import io
from unittest import mock

import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from PIL import Image

from core import services
from core.predict import make_prediction

FORM = {
    "age": 55, "bmi": 27.6, "breast_density": "3", "mass_shape": "ROUND",
    "mass_margins": "CIRCUMSCRIBED", "subtlety": "4", "family_history": "yes",
    "hormone_therapy": "no", "previous_biopsy": "yes", "breastfeeding": "no",
    "brca_mutation_status": "negative", "breast_pain": "yes",
}
STRUCTURED = {{"mass_shape": "mass shape", "mass_margins": "mass margins"}.get(k, k): v for k, v in FORM.items()}


def image(name, color):
    data = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(data, "PNG")
    return SimpleUploadedFile(name, data.getvalue(), content_type="image/png")


class StructuredInputTests(TestCase):
    def encode(self, **changes):
        return services.process_structured_input({**STRUCTURED, **changes}, services.ohe, services.scaler_sub)

    def test_every_form_answer_reaches_the_model(self):
        vector = self.encode()
        # One active category for each of the 9 categorical inputs, plus 3 numbers.
        self.assertEqual(int(vector[:-3].sum()), 9)
        self.assertEqual(vector.shape, (50,))

    def test_answers_change_the_features(self):
        self.assertFalse(np.array_equal(self.encode(), self.encode(family_history="no")))
        self.assertFalse(np.array_equal(self.encode(), self.encode(breast_density="1")))

    def test_unknown_answers_are_rejected(self):
        with self.assertRaises(ValueError):
            self.encode(brca_mutation_status="maybe")


class PredictionTests(TestCase):
    def test_prediction_is_a_probability(self):
        result = make_prediction(STRUCTURED, image("m.png", "gray"), image("u.png", "white"))
        self.assertIn(result["diagnosis"], ("Benign", "Malignant"))
        self.assertTrue(50 <= result["probability"] <= 100)
        self.assertTrue(0 <= result["malignant_probability"] <= 1)


class ViewTests(TestCase):
    def test_form_page(self):
        self.assertContains(self.client.get("/"), "Mammogram")

    def test_full_analysis(self):
        data = {**FORM, "mammogram": image("m.png", "gray"), "ultrasound": image("u.png", "white")}
        response = self.client.post("/", data)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, response.context["results"]["diagnosis"].upper())

    def test_both_images_are_required(self):
        response = self.client.post("/", {**FORM, "mammogram": image("m.png", "gray")})
        self.assertTemplateUsed(response, "prediction/form.html")
        self.assertTrue(response.context["form"].errors["ultrasound"])

    def test_failures_do_not_show_internal_details(self):
        data = {**FORM, "mammogram": image("m.png", "gray"), "ultrasound": image("u.png", "white")}
        with mock.patch("prediction.views.make_prediction", side_effect=RuntimeError("secret path")), \
                self.assertLogs("prediction.views", "ERROR"):
            response = self.client.post("/", data)
        self.assertEqual(response.status_code, 500)
        self.assertNotContains(response, "secret path", status_code=500)
