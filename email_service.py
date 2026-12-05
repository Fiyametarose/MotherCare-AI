# type: ignore
"""
email_service.py — Opt-in email notification service for MotherCare AI.
Replaces the previous SMS (Africa's Talking) integration with direct
email notifications sent via SMTP using Python's built-in smtplib.

Configure via environment variables (e.g. a .env file):
    SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD, SMTP_USE_TLS, CLINIC_EMAIL

Sending is disabled unless ENABLE_EMAIL_NOTIFICATIONS=true and valid SMTP
credentials are configured. Messages and patient details are never printed
to the terminal.
"""

import logging
import os
import smtplib
import ssl
from email.message import EmailMessage

from dotenv import load_dotenv

import database as db

logger = logging.getLogger(__name__)

# Load SMTP credentials from a .env file into the environment. Without this the
# os.getenv() calls below always see empty values and the service silently stays
# in MOCK mode (emails printed to terminal, never actually sent).
load_dotenv()

SMTP_HOST     = os.getenv("SMTP_HOST", "")
SMTP_PORT     = int(os.getenv("SMTP_PORT", "465"))
SMTP_USERNAME = os.getenv("SMTP_USERNAME", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_USE_TLS  = os.getenv("SMTP_USE_TLS", "true").lower() == "true"
CLINIC_EMAIL  = os.getenv("CLINIC_EMAIL", SMTP_USERNAME)
SMTP_TIMEOUT  = float(os.getenv("SMTP_TIMEOUT", "20"))
ENABLE_EMAIL_NOTIFICATIONS = (
    os.getenv("ENABLE_EMAIL_NOTIFICATIONS", "false").strip().lower() == "true"
)

# Port 465 speaks TLS from the first byte (SMTP_SSL); port 587 starts in the clear
# and upgrades with STARTTLS. Many ISPs and campus/clinic networks block outbound
# 587 while leaving 465 open, which shows up as a connect timeout, not a refusal.
SMTP_USE_SSL  = os.getenv("SMTP_USE_SSL", "").lower() == "true" or SMTP_PORT == 465
SSL_PORT      = 465


def notification_status() -> str:
    if not ENABLE_EMAIL_NOTIFICATIONS:
        return "disabled"
    if not all((SMTP_HOST, SMTP_USERNAME, SMTP_PASSWORD, CLINIC_EMAIL)):
        return "not_configured"
    return "enabled"


def notifications_enabled() -> bool:
    return notification_status() == "enabled"


def _deliver(msg, port: int, use_ssl: bool) -> None:
    """Open one connection, authenticate and hand off the message."""
    context = ssl.create_default_context()
    if use_ssl:
        with smtplib.SMTP_SSL(SMTP_HOST, port, timeout=SMTP_TIMEOUT,
                              context=context) as server:
            server.login(SMTP_USERNAME, SMTP_PASSWORD)
            server.send_message(msg)
    else:
        with smtplib.SMTP(SMTP_HOST, port, timeout=SMTP_TIMEOUT) as server:
            if SMTP_USE_TLS:
                server.starttls(context=context)
            server.login(SMTP_USERNAME, SMTP_PASSWORD)
            server.send_message(msg)


def _send_email(to_email: str, subject: str, body: str) -> str:
    """Send one email only when explicitly enabled; never mock-print patient data."""
    if not ENABLE_EMAIL_NOTIFICATIONS:
        logger.info("Email notification skipped because notifications are disabled.")
        return "disabled"
    if not notifications_enabled():
        logger.error("Email notifications are enabled but SMTP settings are incomplete.")
        return "not_configured"

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = CLINIC_EMAIL
    msg["To"] = to_email
    msg.set_content(body)

    try:
        _deliver(msg, SMTP_PORT, SMTP_USE_SSL)
        return "sent"
    except (TimeoutError, OSError) as exc:
        # A timeout here is a blocked port, not a bad message. If we were on the
        # STARTTLS port, one retry over implicit SSL usually gets through.
        if SMTP_USE_SSL or SMTP_PORT == SSL_PORT:
            logger.error(
                "Could not reach SMTP server %s:%s (%s).",
                SMTP_HOST,
                SMTP_PORT,
                type(exc).__name__,
            )
            return "failed"

        logger.warning(
            "SMTP server %s:%s timed out (%s); retrying on %s/SSL.",
            SMTP_HOST,
            SMTP_PORT,
            type(exc).__name__,
            SSL_PORT,
        )
        try:
            _deliver(msg, SSL_PORT, use_ssl=True)
            logger.info("SMTP delivery succeeded over fallback port %s.", SSL_PORT)
            return "sent"
        except Exception as retry_exc:
            logger.error(
                "SMTP fallback to port %s failed (%s).",
                SSL_PORT,
                type(retry_exc).__name__,
            )
            return "failed"
    except Exception as exc:
        logger.error("Email delivery failed (%s).", type(exc).__name__)
        return "failed"


def send_appointment_reminder_email(patient_id, full_name, to_email, appt_date):
    subject = "MotherCare AI — Appointment Reminder"
    body = (
        f"Dear {full_name},\n\n"
        f"This is an example reminder for an appointment scheduled on "
        f"{appt_date} in the local research prototype.\n\n"
        f"This message is not a clinical service or recommendation.\n\n"
        f"— MotherCare AI"
    )
    status = _send_email(to_email, subject, body)
    db.log_email(patient_id, "appointment_reminder", subject, status)
    return status


def send_missed_appointment_email(patient_id, full_name, to_email):
    subject = "MotherCare AI — Missed Appointment"
    body = (
        f"Dear {full_name},\n\n"
        f"This is an example notification from an academic research prototype. "
        f"It is not a clinical service and contains no medical assessment.\n\n"
        f"— MotherCare AI"
    )
    status = _send_email(to_email, subject, body)
    db.log_email(patient_id, "missed_appointment", subject, status)
    return status


def send_nurse_alert_email(nurse_email, patient_name, patient_id, missed_count):
    subject = "MotherCare AI — Synthetic Appointment Record"
    body = (
        f"Research prototype record {patient_id} ({patient_name}) has "
        f"{missed_count} appointments marked missed in the example database.\n\n"
        f"This is not a clinical alert or recommendation.\n\n"
        f"— MotherCare AI"
    )
    status = _send_email(nurse_email, subject, body)
    db.log_email(patient_id, "nurse_alert", subject, status)
    return status