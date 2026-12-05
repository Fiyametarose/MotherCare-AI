import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from fastapi.testclient import TestClient

import database as db
import email_service
from evaluate_synthetic import render_class_metrics_svg
import main
import model
from data_generator import generate_maternal_dataset
from main import PatientIn


@pytest.fixture
def temporary_database(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    return db.DB_PATH


class FakeClassifier:
    feature_importances_ = np.ones(len(model.FEATURE_COLS), dtype=float)

    def predict_proba(self, _features):
        return np.array([[0.05, 0.9, 0.05]])

    def predict(self, _features):
        return np.array([1])


class FakeEncoder:
    classes_ = np.array(["high risk", "low risk", "mid risk"])


def test_prediction_is_json_serializable_and_does_not_apply_clinical_override(monkeypatch):
    monkeypatch.setattr(model, "load_model", lambda: (FakeClassifier(), FakeEncoder()))
    monkeypatch.setattr(model, "explain_prediction", lambda *_: {"Age": 0.1})

    result = model.predict(
        age=30,
        systolic_bp=180,
        diastolic_bp=115,
        blood_sugar=7.2,
        body_temp=36.8,
        heart_rate=76,
    )

    assert result["risk_level"] == "low risk"
    assert "high_bp_override" not in result
    json.dumps(result)


def test_missing_model_artifacts_do_not_trigger_implicit_training(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "MODEL_PATH", tmp_path / "missing-model.pkl")
    monkeypatch.setattr(model, "ENCODER_PATH", tmp_path / "missing-encoder.pkl")
    monkeypatch.setattr(model, "train_model", lambda *_: pytest.fail("unexpected training"))
    model.load_model.cache_clear()

    with pytest.raises(FileNotFoundError, match="artifacts are missing"):
        model.load_model()

    model.load_model.cache_clear()


def test_training_reports_held_out_synthetic_metrics():
    dataset = generate_maternal_dataset(1000)
    _, encoder, metrics = model.train_model(dataset, save=False)

    assert set(encoder.classes_) == {"low risk", "mid risk", "high risk"}
    assert 0 <= metrics["accuracy"] <= 1
    assert "macro avg" in metrics


def test_evaluation_chart_only_plots_class_metrics_within_viewbox():
    class_metrics = {
        "low risk": {"precision": 0.9, "recall": 0.8, "f1-score": 0.85, "support": 10},
        "high risk": {"precision": 0.8, "recall": 0.9, "f1-score": 0.85, "support": 10},
    }
    aggregate_metrics = {
        "precision": 0.85,
        "recall": 0.85,
        "f1-score": 0.85,
        "support": 20,
    }
    metrics = {
        **class_metrics,
        "macro avg": aggregate_metrics,
        "weighted avg": aggregate_metrics,
        "accuracy": 0.85,
    }

    chart = ET.fromstring(render_class_metrics_svg(metrics, "XGBClassifier", 20))
    svg_namespace = "{http://www.w3.org/2000/svg}"
    metric_bars = [
        rect
        for rect in chart.findall(f"{svg_namespace}rect")
        if rect.find(f"{svg_namespace}title") is not None
    ]

    assert len(metric_bars) == len(class_metrics) * 3
    assert all(
        float(rect.attrib["x"]) + float(rect.attrib["width"]) <= 840
        for rect in metric_bars
    )


def test_synthetic_target_is_not_a_direct_copy_of_proteinuria():
    dataset = generate_maternal_dataset(1200)

    assert dataset.groupby("Proteinuria")["RiskLevel"].nunique().min() > 1


def test_optional_contact_fields_accept_blank_values():
    patient = PatientIn(
        full_name="Synthetic Sample",
        age=28,
        phone=" ",
        email=" ",
    )

    assert patient.phone is None
    assert patient.email is None


def test_visit_does_not_email_or_create_a_follow_up_automatically(
    temporary_database, monkeypatch
):
    monkeypatch.setattr(main, "load_model", lambda: (None, None))
    monkeypatch.setattr(main.ingest, "get_collection", lambda **_: None)
    monkeypatch.setattr(main, "GROQ_API_KEY", "")
    monkeypatch.setattr(main, "predict", lambda **_: {
        "risk_level": "low risk",
        "risk_score": 90.0,
        "top_risks": ["Illustrative synthetic tier"],
        "shap_reasons": {},
        "suggested_action": "Research prototype output only.",
    })
    monkeypatch.setattr(
        main,
        "send_appointment_reminder_email",
        lambda *_: pytest.fail("email must not be sent for a visit"),
    )
    monkeypatch.setattr(main, "notification_status", lambda: "disabled")
    main._state.update(collection=None, groq=None, model_ready=False)

    with TestClient(main.app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "Not a clinical triage tool" in page.text
        assert "fonts.googleapis.com" not in page.text

        patient = client.post(
            "/api/patients",
            json={"full_name": "Synthetic Sample", "age": 28},
        )
        assert patient.status_code == 201
        patient_id = patient.json()["patient_id"]

        visit = client.post(
            "/api/visits",
            json={
                "patient_id": patient_id,
                "systolic_bp": 120,
                "diastolic_bp": 80,
                "blood_sugar": 7.2,
                "body_temp": 36.8,
                "heart_rate": 76,
            },
        )
        assert visit.status_code == 201
        assert "next_appointment" not in visit.json()
        assert client.get("/api/appointments/pending").json() == []

        appointment = client.post(
            "/api/appointments",
            json={
                "patient_id": patient_id,
                "scheduled_date": "2099-01-01",
                "reason": "Synthetic example appointment",
            },
        )
        assert appointment.status_code == 201
        assert appointment.json()["notification_status"] == "no_recipient"

        patient_with_test_email = client.post(
            "/api/patients",
            json={
                "full_name": "Synthetic Email Sample",
                "age": 29,
                "email": "test@example.invalid",
            },
        )
        appointment_with_email = client.post(
            "/api/appointments",
            json={
                "patient_id": patient_with_test_email.json()["patient_id"],
                "scheduled_date": "2099-01-02",
                "reason": "Synthetic example appointment",
            },
        )
        assert appointment_with_email.status_code == 201
        assert appointment_with_email.json()["notification_status"] == "disabled"


def test_email_is_off_by_default_and_logs_no_recipient_or_message(
    temporary_database, monkeypatch
):
    monkeypatch.setattr(email_service, "ENABLE_EMAIL_NOTIFICATIONS", False)
    monkeypatch.setattr(
        email_service,
        "_deliver",
        lambda *_: pytest.fail("disabled email must not contact SMTP"),
    )

    status = email_service.send_appointment_reminder_email(
        "SAMPLE01", "Synthetic Sample", "test@example.invalid", "2099-01-01"
    )

    assert status == "disabled"
    log_entry = db.get_email_log()[0]
    assert "email" not in log_entry
    assert "message_body" not in log_entry
    with db.get_conn() as conn:
        saved = conn.execute(
            "SELECT email, message_body FROM email_log"
        ).fetchone()
    assert saved["email"] is None
    assert saved["message_body"] == ""
