"""
CareConnect AI - Intelligent Patient Triage and Emergency Alert Platform
Single-file Flask backend integrating:
- Custom rule-based clinical NLP engine (normalization, negation detection, severity scoring)
- Amazon Lex v2 Runtime (recognize_text) for conversational NLU intent/slot extraction
- Amazon Bedrock Runtime (Converse API) for contextual medical guidance with deterministic fallback
- Amazon DynamoDB for users, triage sessions, multi-turn messages, and emergency alerts
- Automated SMTP emergency email notifications to medical staff
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import secrets
import smtplib
import time
import uuid
from datetime import datetime, timezone
from email.message import EmailMessage
from functools import wraps
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

# Load .env when running locally or via `flask run` (Gunicorn/systemd should also pass EnvironmentFile)
load_dotenv()

# ---------------------------------------------------------------------------
# Logging Configuration (never log credentials, passwords, or raw secrets)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("careconnect")

# ---------------------------------------------------------------------------
# Flask Application & Configuration
# ---------------------------------------------------------------------------
app = Flask(__name__)

_env_name = os.getenv("FLASK_ENV", "development").strip().lower()
_secret_key = os.getenv("SECRET_KEY", "").strip()
if not _secret_key or _secret_key.startswith("replace-with"):
    if _env_name == "production":
        raise RuntimeError(
            "SECRET_KEY must be set to a strong random value when FLASK_ENV=production."
        )
    _secret_key = secrets.token_hex(32)
    logger.warning(
        "SECRET_KEY is not set or uses placeholder; generated ephemeral development key."
    )

app.config.update(
    SECRET_KEY=_secret_key,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true",
    MAX_CONTENT_LENGTH=1 * 1024 * 1024,  # 1 MB request cap
)

AWS_REGION = os.getenv("AWS_REGION", "us-east-1").strip() or "us-east-1"

DDB_USERS_TABLE = os.getenv("DDB_USERS_TABLE", "careconnect_users").strip()
DDB_SESSIONS_TABLE = os.getenv("DDB_SESSIONS_TABLE", "careconnect_triage_sessions").strip()
DDB_MESSAGES_TABLE = os.getenv("DDB_MESSAGES_TABLE", "careconnect_triage_messages").strip()
DDB_ALERTS_TABLE = os.getenv("DDB_ALERTS_TABLE", "careconnect_emergency_alerts").strip()

BEDROCK_ENABLED = os.getenv("BEDROCK_ENABLED", "true").strip().lower() == "true"
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.amazon.nova-lite-v1:0").strip()
BEDROCK_MAX_TOKENS = int(os.getenv("BEDROCK_MAX_TOKENS", "450"))
BEDROCK_TEMPERATURE = float(os.getenv("BEDROCK_TEMPERATURE", "0.3"))

LEX_ENABLED = os.getenv("LEX_ENABLED", "true").strip().lower() == "true"
LEX_BOT_ID = os.getenv("LEX_BOT_ID", "").strip()
LEX_BOT_ALIAS_ID = os.getenv("LEX_BOT_ALIAS_ID", "").strip()
LEX_LOCALE_ID = os.getenv("LEX_LOCALE_ID", "en_US").strip() or "en_US"

SMTP_ENABLED = os.getenv("SMTP_ENABLED", "false").strip().lower() == "true"
SMTP_HOST = os.getenv("SMTP_HOST", "").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USE_SSL = os.getenv("SMTP_USE_SSL", "false").strip().lower() == "true"
SMTP_USERNAME = os.getenv("SMTP_USERNAME", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_SENDER = os.getenv("SMTP_SENDER", "").strip()
ALERT_RECIPIENT_EMAILS = [
    addr.strip()
    for addr in os.getenv("ALERT_RECIPIENT_EMAILS", "").split(",")
    if addr.strip()
]
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN_SECONDS", "300"))
STAFF_REGISTRATION_CODE = os.getenv("STAFF_REGISTRATION_CODE", "").strip()

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
MAX_SYMPTOM_LENGTH = 2000

_BOTO_CONFIG = Config(
    region_name=AWS_REGION,
    connect_timeout=5,
    read_timeout=30,
    retries={"max_attempts": 2, "mode": "standard"},
)

_aws_clients: dict[str, Any] = {}


def get_dynamodb_resource():
    """Return a cached boto3 DynamoDB resource."""
    if "dynamodb" not in _aws_clients:
        _aws_clients["dynamodb"] = boto3.resource("dynamodb", config=_BOTO_CONFIG)
    return _aws_clients["dynamodb"]


def get_bedrock_client():
    """Return a cached boto3 bedrock-runtime client."""
    if "bedrock" not in _aws_clients:
        _aws_clients["bedrock"] = boto3.client("bedrock-runtime", config=_BOTO_CONFIG)
    return _aws_clients["bedrock"]


def get_lex_client():
    """Return a cached boto3 lexv2-runtime client."""
    if "lex" not in _aws_clients:
        _aws_clients["lex"] = boto3.client("lexv2-runtime", config=_BOTO_CONFIG)
    return _aws_clients["lex"]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with Z suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ---------------------------------------------------------------------------
# Security Headers & CSRF Protection
# ---------------------------------------------------------------------------
@app.after_request
def apply_security_headers(response):
    """Attach standard browser hardening headers."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


def get_csrf_token() -> str:
    """Return or initialize the per-session CSRF token."""
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def validate_csrf() -> bool:
    """Validate CSRF token from form field or X-CSRF-Token header."""
    expected = session.get("_csrf_token")
    if not expected:
        return False
    provided = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
    return bool(provided) and secrets.compare_digest(expected, provided)


@app.context_processor
def inject_template_globals():
    """Expose CSRF token and current user context to all Jinja2 templates."""
    return {
        "csrf_token": get_csrf_token,
        "current_user": get_current_user(),
        "aws_region": AWS_REGION,
        "bedrock_model_id": BEDROCK_MODEL_ID,
    }


def get_current_user() -> dict[str, str] | None:
    """Return lightweight authenticated user dictionary from Flask session."""
    user_id = session.get("user_id")
    if not user_id:
        return None
    return {
        "user_id": user_id,
        "email": session.get("user_email", ""),
        "full_name": session.get("user_name", ""),
        "role": session.get("user_role", "patient"),
    }


def login_required(view_func):
    """Ensure the requester has an authenticated session."""
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required."}), 401
            flash("Please sign in to access CareConnect AI.", "warning")
            return redirect(url_for("login", next=request.path))
        return view_func(*args, **kwargs)

    return wrapped


def staff_required(view_func):
    """Ensure the authenticated user has the medical staff role."""
    @wraps(view_func)
    @login_required
    def wrapped(*args, **kwargs):
        if session.get("user_role") != "staff":
            if request.path.startswith("/api/"):
                return jsonify({"error": "Medical staff access required."}), 403
            abort(403)
        return view_func(*args, **kwargs)

    return wrapped


def verify_session_access(triage_session: dict[str, Any], user: dict[str, str]) -> bool:
    """Return True if user owns the session or is medical staff."""
    if user.get("role") == "staff":
        return True
    return triage_session.get("patient_id") == user.get("user_id")


# ---------------------------------------------------------------------------
# Pagination Token Helpers
# ---------------------------------------------------------------------------
def encode_page_token(last_key: dict[str, Any] | None) -> str | None:
    """Encode DynamoDB LastEvaluatedKey into an opaque URL-safe token."""
    if not last_key:
        return None
    raw = json.dumps(last_key, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_page_token(token: str | None) -> dict[str, Any] | None:
    """Decode an opaque pagination token back into ExclusiveStartKey."""
    if not token:
        return None
    try:
        raw = base64.urlsafe_b64decode(token.encode("ascii"))
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# DynamoDB Data Access Layer
# ---------------------------------------------------------------------------
def ddb_create_user(
    email: str, full_name: str, password: str, role: str = "patient"
) -> tuple[dict[str, Any] | None, str | None]:
    """
    Create a new user atomically using a DynamoDB transaction with an email
    uniqueness lock item so concurrent duplicate signups are rejected safely.
    """
    normalized_email = email.strip().lower()
    user_id = str(uuid.uuid4())
    now = utc_now_iso()
    password_hash = generate_password_hash(password)

    user_item = {
        "user_id": user_id,
        "email": normalized_email,
        "full_name": full_name.strip(),
        "password_hash": password_hash,
        "role": role,
        "created_at": now,
    }
    email_lock_item = {
        "user_id": f"EMAIL#{normalized_email}",
        "target_user_id": user_id,
        "created_at": now,
    }

    ddb = get_dynamodb_resource()
    client = ddb.meta.client
    try:
        client.transact_write_items(
            TransactItems=[
                {
                    "Put": {
                        "TableName": DDB_USERS_TABLE,
                        "Item": email_lock_item,
                        "ConditionExpression": "attribute_not_exists(user_id)",
                    }
                },
                {
                    "Put": {
                        "TableName": DDB_USERS_TABLE,
                        "Item": user_item,
                        "ConditionExpression": "attribute_not_exists(user_id)",
                    }
                },
            ]
        )
        return user_item, None
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code == "TransactionCanceledException":
            return None, "An account with that email address already exists."
        logger.error("DynamoDB create_user error (%s): %s", code, exc)
        return None, "Unable to create account right now due to a database error."
    except BotoCoreError as exc:
        logger.error("AWS connection error in create_user: %s", exc)
        return None, "Database service is temporarily unreachable."


def ddb_get_user_by_email(email: str) -> dict[str, Any] | None:
    """Look up a user via the email-index GSI."""
    normalized_email = email.strip().lower()
    table = get_dynamodb_resource().Table(DDB_USERS_TABLE)
    try:
        resp = table.query(
            IndexName="email-index",
            KeyConditionExpression="email = :e",
            ExpressionAttributeValues={":e": normalized_email},
            Limit=1,
        )
        items = resp.get("Items", [])
        return items[0] if items else None
    except (ClientError, BotoCoreError) as exc:
        logger.error("DynamoDB get_user_by_email failed: %s", exc)
        return None


def ddb_create_session(patient: dict[str, str]) -> dict[str, Any]:
    """Create a new triage session record in DynamoDB."""
    session_id = str(uuid.uuid4())
    now = utc_now_iso()
    item = {
        "session_id": session_id,
        "patient_id": patient["user_id"],
        "patient_name": patient["full_name"],
        "patient_email": patient["email"],
        "status": "active",
        "highest_severity": "LOW",
        "detected_categories": [],
        "detected_symptoms": [],
        "turn_count": 0,
        "alert_sent": False,
        "last_alert_at": "",
        "version": 1,
        "created_at": now,
        "updated_at": now,
    }
    table = get_dynamodb_resource().Table(DDB_SESSIONS_TABLE)
    table.put_item(
        Item=item,
        ConditionExpression="attribute_not_exists(session_id)",
    )
    return item


def ddb_get_session(session_id: str) -> dict[str, Any] | None:
    """Fetch a triage session by primary key."""
    table = get_dynamodb_resource().Table(DDB_SESSIONS_TABLE)
    try:
        resp = table.get_item(Key={"session_id": session_id})
        return resp.get("Item")
    except (ClientError, BotoCoreError) as exc:
        logger.error("DynamoDB get_session failed: %s", exc)
        return None


def ddb_update_session(
    session_id: str,
    expected_version: int,
    status: str,
    highest_severity: str,
    categories: list[str],
    symptoms: list[str],
    turn_count: int,
    alert_sent: bool,
    last_alert_at: str,
) -> bool:
    """Update a triage session using optimistic locking on the version attribute."""
    table = get_dynamodb_resource().Table(DDB_SESSIONS_TABLE)
    now = utc_now_iso()
    try:
        table.update_item(
            Key={"session_id": session_id},
            UpdateExpression=(
                "SET #st = :st, highest_severity = :sev, "
                "detected_categories = :cats, detected_symptoms = :syms, "
                "turn_count = :tc, alert_sent = :asent, last_alert_at = :laa, "
                "updated_at = :ua, version = :new_v"
            ),
            ConditionExpression="version = :exp_v",
            ExpressionAttributeNames={"#st": "status"},
            ExpressionAttributeValues={
                ":st": status,
                ":sev": highest_severity,
                ":cats": categories,
                ":syms": symptoms,
                ":tc": turn_count,
                ":asent": alert_sent,
                ":laa": last_alert_at,
                ":ua": now,
                ":new_v": expected_version + 1,
                ":exp_v": expected_version,
            },
        )
        return True
    except ClientError as exc:
        logger.error("DynamoDB update_session failed: %s", exc)
        return False


def ddb_complete_session(session_id: str, expected_version: int) -> bool:
    """Mark a session as completed unless already escalated or modified concurrently."""
    table = get_dynamodb_resource().Table(DDB_SESSIONS_TABLE)
    try:
        table.update_item(
            Key={"session_id": session_id},
            UpdateExpression="SET #st = :done, updated_at = :ua, version = :nv",
            ConditionExpression="version = :ev AND #st = :active",
            ExpressionAttributeNames={"#st": "status"},
            ExpressionAttributeValues={
                ":done": "completed",
                ":ua": utc_now_iso(),
                ":nv": expected_version + 1,
                ":ev": expected_version,
                ":active": "active",
            },
        )
        return True
    except (ClientError, BotoCoreError) as exc:
        logger.error("DynamoDB complete_session failed: %s", exc)
        return False


def ddb_list_patient_sessions(
    patient_id: str, limit: int = 15, next_token: str | None = None
) -> tuple[list[dict[str, Any]], str | None]:
    """Query sessions for one patient ordered newest-first with pagination."""
    table = get_dynamodb_resource().Table(DDB_SESSIONS_TABLE)
    kwargs: dict[str, Any] = {
        "IndexName": "patient_id-updated_at-index",
        "KeyConditionExpression": "patient_id = :pid",
        "ExpressionAttributeValues": {":pid": patient_id},
        "ScanIndexForward": False,
        "Limit": limit,
    }
    start_key = decode_page_token(next_token)
    if start_key:
        kwargs["ExclusiveStartKey"] = start_key
    try:
        resp = table.query(**kwargs)
        return resp.get("Items", []), encode_page_token(resp.get("LastEvaluatedKey"))
    except (ClientError, BotoCoreError) as exc:
        logger.error("DynamoDB list_patient_sessions failed: %s", exc)
        return [], None


def ddb_list_all_sessions(
    limit: int = 20, next_token: str | None = None
) -> tuple[list[dict[str, Any]], str | None]:
    """List triage sessions for staff dashboard using paginated scan."""
    table = get_dynamodb_resource().Table(DDB_SESSIONS_TABLE)
    kwargs: dict[str, Any] = {"Limit": limit}
    start_key = decode_page_token(next_token)
    if start_key:
        kwargs["ExclusiveStartKey"] = start_key
    try:
        resp = table.scan(**kwargs)
        items = sorted(
            resp.get("Items", []),
            key=lambda x: x.get("updated_at", ""),
            reverse=True,
        )
        return items, encode_page_token(resp.get("LastEvaluatedKey"))
    except (ClientError, BotoCoreError) as exc:
        logger.error("DynamoDB list_all_sessions failed: %s", exc)
        return [], None


def ddb_append_message(
    session_id: str,
    turn_seq: int,
    role: str,
    content: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Store a conversation message in DynamoDB using composite key (session_id, message_id)."""
    now = utc_now_iso()
    message_id = f"{now}#{turn_seq:04d}#{uuid.uuid4().hex[:6]}"
    item = {
        "session_id": session_id,
        "message_id": message_id,
        "role": role,
        "content": content,
        "metadata": metadata or {},
        "created_at": now,
    }
    table = get_dynamodb_resource().Table(DDB_MESSAGES_TABLE)
    table.put_item(Item=item)
    return item


def ddb_get_session_messages(session_id: str) -> list[dict[str, Any]]:
    """Retrieve all messages for a session, handling DynamoDB pagination."""
    table = get_dynamodb_resource().Table(DDB_MESSAGES_TABLE)
    messages: list[dict[str, Any]] = []
    last_key = None
    try:
        while True:
            kwargs: dict[str, Any] = {
                "KeyConditionExpression": "session_id = :sid",
                "ExpressionAttributeValues": {":sid": session_id},
                "ScanIndexForward": True,
                "Limit": 100,
            }
            if last_key:
                kwargs["ExclusiveStartKey"] = last_key
            resp = table.query(**kwargs)
            messages.extend(resp.get("Items", []))
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
        return messages
    except (ClientError, BotoCoreError) as exc:
        logger.error("DynamoDB get_session_messages failed: %s", exc)
        return []


def ddb_create_alert(alert_item: dict[str, Any]) -> bool:
    """Persist an emergency alert record safely without overwriting existing IDs."""
    table = get_dynamodb_resource().Table(DDB_ALERTS_TABLE)
    try:
        table.put_item(
            Item=alert_item,
            ConditionExpression="attribute_not_exists(alert_id)",
        )
        return True
    except (ClientError, BotoCoreError) as exc:
        logger.error("DynamoDB create_alert failed: %s", exc)
        return False


def ddb_list_alerts(
    status_filter: str = "ALL", limit: int = 25, next_token: str | None = None
) -> tuple[list[dict[str, Any]], str | None]:
    """Query emergency alerts by status GSI or scan all with pagination."""
    table = get_dynamodb_resource().Table(DDB_ALERTS_TABLE)
    start_key = decode_page_token(next_token)
    try:
        if status_filter in {"OPEN", "ACKNOWLEDGED", "RESOLVED"}:
            kwargs: dict[str, Any] = {
                "IndexName": "status-created_at-index",
                "KeyConditionExpression": "#st = :st",
                "ExpressionAttributeNames": {"#st": "status"},
                "ExpressionAttributeValues": {":st": status_filter},
                "ScanIndexForward": False,
                "Limit": limit,
            }
            if start_key:
                kwargs["ExclusiveStartKey"] = start_key
            resp = table.query(**kwargs)
            return resp.get("Items", []), encode_page_token(resp.get("LastEvaluatedKey"))

        kwargs = {"Limit": limit}
        if start_key:
            kwargs["ExclusiveStartKey"] = start_key
        resp = table.scan(**kwargs)
        items = sorted(
            resp.get("Items", []),
            key=lambda x: x.get("created_at", ""),
            reverse=True,
        )
        return items, encode_page_token(resp.get("LastEvaluatedKey"))
    except (ClientError, BotoCoreError) as exc:
        logger.error("DynamoDB list_alerts failed: %s", exc)
        return [], None


def ddb_transition_alert_status(
    alert_id: str,
    expected_status: str,
    expected_version: int,
    new_status: str,
    staff_user: dict[str, str],
    notes: str,
) -> tuple[bool, str]:
    """Transition an alert status conditionally to prevent conflicting staff updates."""
    allowed_transitions = {
        ("OPEN", "ACKNOWLEDGED"),
        ("OPEN", "RESOLVED"),
        ("ACKNOWLEDGED", "RESOLVED"),
    }
    if (expected_status, new_status) not in allowed_transitions:
        return False, f"Invalid status transition from {expected_status} to {new_status}."

    table = get_dynamodb_resource().Table(DDB_ALERTS_TABLE)
    now = utc_now_iso()
    try:
        table.update_item(
            Key={"alert_id": alert_id},
            UpdateExpression=(
                "SET #st = :new_st, handled_by_id = :uid, handled_by_name = :uname, "
                "staff_notes = :notes, updated_at = :ua, version = :nv"
            ),
            ConditionExpression="#st = :exp_st AND version = :ev",
            ExpressionAttributeNames={"#st": "status"},
            ExpressionAttributeValues={
                ":new_st": new_status,
                ":uid": staff_user["user_id"],
                ":uname": staff_user["full_name"],
                ":notes": notes.strip()[:500],
                ":ua": now,
                ":nv": expected_version + 1,
                ":exp_st": expected_status,
                ":ev": expected_version,
            },
        )
        return True, f"Alert updated to {new_status}."
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code == "ConditionalCheckFailedException":
            return (
                False,
                "Conflict detected: another staff member already updated this alert.",
            )
        logger.error("DynamoDB transition_alert_status failed: %s", exc)
        return False, "Failed to update alert due to a database error."


# ---------------------------------------------------------------------------
# Custom Rule-Based Clinical NLP Engine
# ---------------------------------------------------------------------------
SEVERITY_RANK = {"LOW": 1, "MODERATE": 2, "HIGH": 3, "CRITICAL": 4}

TRIAGE_LEVEL_MAP = {
    "CRITICAL": "Level 1 - Immediate Emergency (Call 911 / Go to ER)",
    "HIGH": "Level 2 - Urgent Care (Same-Day Medical Evaluation)",
    "MODERATE": "Level 3 - Prompt Clinical Review (Within 24-48 Hours)",
    "LOW": "Level 4 - Routine / Self-Care Monitoring",
}

NEGATION_TERMS = {
    "no",
    "not",
    "without",
    "denies",
    "deny",
    "denied",
    "never",
    "none",
    "neither",
    "free of",
    "negative for",
    "no sign of",
    "no signs of",
}

CLINICAL_RULES: list[dict[str, Any]] = [
    {
        "category": "cardiac_emergency",
        "severity": "CRITICAL",
        "weight": 98,
        "patterns": [
            r"\bchest pain\b",
            r"\bchest tightness\b",
            r"\bchest pressure\b",
            r"\bcrushing chest\b",
            r"\bheart attack\b",
            r"\bpain radiating to (?:my |the )?(?:left )?(?:arm|jaw|back|shoulder)\b",
            r"\bleft arm numbness\b",
            r"\bpalpitations\b.*\bdizz(?:y|iness)\b",
        ],
    },
    {
        "category": "neurological_stroke",
        "severity": "CRITICAL",
        "weight": 99,
        "patterns": [
            r"\bstroke\b",
            r"\bface drooping\b",
            r"\bfacial droop\b",
            r"\bslurred speech\b",
            r"\bdifficulty speaking\b",
            r"\bweakness on one side\b",
            r"\bnumbness on one side\b",
            r"\bsudden (?:severe|worst) headache\b",
            r"\bthunderclap headache\b",
            r"\bloss of consciousness\b",
            r"\bunresponsive\b",
            r"\bseizure\b",
            r"\bconvulsions\b",
        ],
    },
    {
        "category": "respiratory_distress",
        "severity": "CRITICAL",
        "weight": 97,
        "patterns": [
            r"\bdifficulty breathing\b",
            r"\bshortness of breath\b",
            r"\bhard to breathe\b",
            r"\bcannot breathe\b",
            r"\btrouble breathing\b",
            r"\bgasping for air\b",
            r"\bchoking\b",
            r"\bblue lips\b",
            r"\bturning blue\b",
            r"\bsevere asthma\b",
        ],
    },
    {
        "category": "severe_trauma_anaphylaxis",
        "severity": "CRITICAL",
        "weight": 96,
        "patterns": [
            r"\bsevere bleeding\b",
            r"\bheavy bleeding\b",
            r"\bwill not stop bleeding\b",
            r"\buncontrolled bleeding\b",
            r"\banaphylaxis\b",
            r"\bthroat swelling\b",
            r"\btongue swelling\b",
            r"\bmajor trauma\b",
            r"\bhead injury\b.*\bconfusion\b",
            r"\bsevere burn\b",
            r"\bsuicidal\b",
            r"\bself[- ]harm\b",
            r"\boverdose\b",
        ],
    },
    {
        "category": "urgent_acute_illness",
        "severity": "HIGH",
        "weight": 76,
        "patterns": [
            r"\bhigh fever\b",
            r"\bfever (?:103|104|105)\b",
            r"\bsevere abdominal pain\b",
            r"\bsharp stomach pain\b",
            r"\bpersistent vomiting\b",
            r"\bcannot keep fluids down\b",
            r"\bfainting\b",
            r"\bpassed out\b",
            r"\bwheezing\b",
            r"\bblood in (?:stool|urine|vomit)\b",
            r"\bcoughing up blood\b",
        ],
    },
    {
        "category": "moderate_medical_concern",
        "severity": "MODERATE",
        "weight": 50,
        "patterns": [
            r"\bfever\b",
            r"\bmigraine\b",
            r"\bpersistent cough\b",
            r"\bearache\b",
            r"\bear pain\b",
            r"\bpainful urination\b",
            r"\bburning urination\b",
            r"\bsprain\b",
            r"\bswollen ankle\b",
            r"\bskin rash\b",
            r"\bnausea\b",
            r"\bvomiting\b",
            r"\bdiarrhea\b",
            r"\bdizziness\b",
        ],
    },
    {
        "category": "mild_self_care",
        "severity": "LOW",
        "weight": 20,
        "patterns": [
            r"\brunny nose\b",
            r"\bmild cold\b",
            r"\bsneezing\b",
            r"\bmild sore throat\b",
            r"\bsore throat\b",
            r"\bmild headache\b",
            r"\bminor scrape\b",
            r"\bmild fatigue\b",
            r"\bseasonal allergies\b",
        ],
    },
]


def normalize_symptom_text(text: str) -> str:
    """Normalize patient input text for deterministic rule-based NLP matching."""
    normalized = text.lower().strip()
    replacements = {
        "can't": "cannot",
        "cant": "cannot",
        "won't": "will not",
        "wont": "will not",
        "don't": "do not",
        "dont": "do not",
        "didn't": "did not",
        "i'm": "i am",
        "short of breath": "shortness of breath",
        "sob": "shortness of breath",
    }
    for src, dst in replacements.items():
        normalized = re.sub(rf"\b{re.escape(src)}\b", dst, normalized)
    normalized = re.sub(r"[^a-z0-9\s.,!?/-]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _is_negated(normalized_text: str, match_start: int) -> bool:
    """Check whether a matched symptom phrase is negated within the preceding clause."""
    prefix = normalized_text[max(0, match_start - 45) : match_start]
    # Split on clause boundaries so earlier sentences do not negate later clauses
    last_clause = re.split(r"[.!?;,]", prefix)[-1].strip()
    words = last_clause.split()
    window_text = " ".join(words[-5:])
    for neg in NEGATION_TERMS:
        if re.search(rf"\b{re.escape(neg)}\b", window_text):
            return True
    return False


def analyze_symptoms_nlp(raw_text: str) -> dict[str, Any]:
    """
    Analyze patient symptom text using normalization, negation detection,
    and clinical category rules.
    """
    normalized = normalize_symptom_text(raw_text)
    matched_symptoms: list[str] = []
    negated_symptoms: list[str] = []
    categories: list[str] = []
    highest_severity = "LOW"
    max_weight = 10

    for rule in CLINICAL_RULES:
        cat = rule["category"]
        sev = rule["severity"]
        weight = rule["weight"]
        for pattern in rule["patterns"]:
            for match in re.finditer(pattern, normalized):
                phrase = match.group(0).strip()
                if _is_negated(normalized, match.start()):
                    if phrase not in negated_symptoms:
                        negated_symptoms.append(phrase)
                    continue
                if phrase not in matched_symptoms:
                    matched_symptoms.append(phrase)
                if cat not in categories:
                    categories.append(cat)
                if SEVERITY_RANK[sev] > SEVERITY_RANK[highest_severity]:
                    highest_severity = sev
                if weight > max_weight:
                    max_weight = weight

    if not matched_symptoms:
        max_weight = 15

    return {
        "normalized_text": normalized,
        "severity": highest_severity,
        "triage_level": TRIAGE_LEVEL_MAP[highest_severity],
        "urgency_score": max_weight,
        "categories": categories,
        "matched_symptoms": matched_symptoms,
        "negated_symptoms": negated_symptoms,
        "requires_emergency_alert": highest_severity == "CRITICAL",
    }


# ---------------------------------------------------------------------------
# Amazon Lex v2 Integration
# ---------------------------------------------------------------------------
def invoke_lex_v2(text: str, lex_session_id: str) -> dict[str, Any]:
    """
    Call Amazon Lex v2 recognize_text to extract NLU intent and slots.
    Returns structured status ('ok', 'skipped', or 'error') without crashing.
    """
    if not LEX_ENABLED:
        return {
            "status": "skipped",
            "reason": "LEX_ENABLED=false",
            "intent": "NotEvaluated",
            "confidence": 0.0,
            "slots": {},
            "messages": [],
            "latency_ms": 0,
        }

    if (
        not LEX_BOT_ID
        or not LEX_BOT_ALIAS_ID
        or LEX_BOT_ID.startswith("REPLACE_")
        or LEX_BOT_ALIAS_ID.startswith("REPLACE_")
    ):
        return {
            "status": "skipped",
            "reason": "Lex Bot ID or Alias ID not configured",
            "intent": "NotConfigured",
            "confidence": 0.0,
            "slots": {},
            "messages": [],
            "latency_ms": 0,
        }

    started = time.perf_counter()
    try:
        client = get_lex_client()
        resp = client.recognize_text(
            botId=LEX_BOT_ID,
            botAliasId=LEX_BOT_ALIAS_ID,
            localeId=LEX_LOCALE_ID,
            sessionId=lex_session_id[:100],
            text=text[:1024],
        )
        latency_ms = int((time.perf_counter() - started) * 1000)

        interpretations = resp.get("interpretations", [])
        top_intent = interpretations[0].get("intent", {}) if interpretations else {}
        intent_name = top_intent.get("name", "FallbackIntent")
        confidence = float(
            interpretations[0].get("nluConfidence", {}).get("score", 0.0)
            if interpretations
            else 0.0
        )

        extracted_slots: dict[str, str] = {}
        for slot_name, slot_obj in (top_intent.get("slots") or {}).items():
            if slot_obj and isinstance(slot_obj, dict):
                val = slot_obj.get("value", {}).get("interpretedValue")
                if val:
                    extracted_slots[slot_name] = str(val)

        lex_messages = [
            m.get("content", "") for m in resp.get("messages", []) if m.get("content")
        ]
        return {
            "status": "ok",
            "reason": "",
            "intent": intent_name,
            "confidence": round(confidence, 3),
            "slots": extracted_slots,
            "messages": lex_messages,
            "latency_ms": latency_ms,
        }
    except (ClientError, BotoCoreError) as exc:
        latency_ms = int((time.perf_counter() - started) * 1000)
        logger.warning("Amazon Lex v2 call failed; continuing with NLP+Bedrock: %s", exc)
        return {
            "status": "error",
            "reason": str(exc),
            "intent": "LexUnavailable",
            "confidence": 0.0,
            "slots": {},
            "messages": [],
            "latency_ms": latency_ms,
        }


# ---------------------------------------------------------------------------
# Amazon Bedrock Integration + Predefined Clinical Fallback Engine
# ---------------------------------------------------------------------------
def generate_fallback_guidance(
    nlp_result: dict[str, Any], lex_result: dict[str, Any]
) -> str:
    """Provide deterministic clinical guidance when Amazon Bedrock is unavailable."""
    severity = nlp_result["severity"]
    categories = set(nlp_result.get("categories", []))
    symptoms_str = ", ".join(nlp_result.get("matched_symptoms", [])) or "your reported symptoms"

    if severity == "CRITICAL":
        category_notes = []
        if "cardiac_emergency" in categories:
            category_notes.append(
                "Possible cardiac warning signs detected. Sit or lie down comfortably, "
                "avoid physical exertion, and do not drive yourself."
            )
        if "neurological_stroke" in categories:
            category_notes.append(
                "Possible neurological/stroke signs detected. Note the exact time "
                "symptoms started, as emergency stroke teams need that timestamp."
            )
        if "respiratory_distress" in categories:
            category_notes.append(
                "Breathing distress detected. Stay upright if comfortable and use a "
                "prescribed rescue inhaler only if already prescribed to you."
            )
        if "severe_trauma_anaphylaxis" in categories:
            category_notes.append(
                "Severe trauma, bleeding, or allergic emergency detected. Apply firm "
                "direct pressure to external bleeding with a clean cloth if safe."
            )
        detail = " ".join(category_notes) or "Critical symptoms require immediate emergency care."
        return (
            f"EMERGENCY ALERT ({nlp_result['triage_level']}): Because you reported "
            f"{symptoms_str}, call 911 (or your local emergency number) or go to the "
            f"nearest Emergency Department immediately. {detail} Our on-call clinical "
            "team has been queued for automated emergency notification.\n\n"
            "Disclaimer: CareConnect AI provides triage decision support, not a medical diagnosis."
        )

    if severity == "HIGH":
        return (
            f"URGENT GUIDANCE ({nlp_result['triage_level']}): Based on {symptoms_str}, "
            "you should seek same-day urgent care or contact your physician promptly. "
            "Monitor closely for red-flag changes such as chest pain, trouble breathing, "
            "confusion, or inability to keep fluids down—if any appear, call 911 immediately.\n\n"
            "To help refine triage, when did these symptoms start and how severe are they (1-10)?\n\n"
            "Disclaimer: CareConnect AI provides triage decision support, not a medical diagnosis."
        )

    if severity == "MODERATE":
        return (
            f"PROMPT CARE GUIDANCE ({nlp_result['triage_level']}): For {symptoms_str}, "
            "schedule a primary care or telehealth visit within 24-48 hours. Stay hydrated, "
            "rest, and track temperature or symptom progression. Seek immediate emergency care "
            "if breathing difficulty, severe pain, or confusion develops.\n\n"
            "Could you share how long you have noticed these symptoms and any fever readings?\n\n"
            "Disclaimer: CareConnect AI provides triage decision support, not a medical diagnosis."
        )

    lex_hint = ""
    if lex_result.get("messages"):
        lex_hint = f" ({lex_result['messages'][0]})"
    return (
        f"ROUTINE TRIAGE GUIDANCE ({nlp_result['triage_level']}):{lex_hint} "
        f"Your current description ({symptoms_str}) does not indicate immediate critical "
        "red-flag terms. Rest, stay hydrated, and monitor for worsening symptoms. "
        "Please describe any additional symptoms, onset time, or severity (1-10) so I can "
        "perform a more thorough triage check.\n\n"
        "Disclaimer: CareConnect AI provides triage decision support, not a medical diagnosis."
    )


def _build_bedrock_messages(
    history: list[dict[str, Any]], latest_patient_text: str
) -> list[dict[str, Any]]:
    """
    Build alternating user/assistant messages for Amazon Bedrock Converse API.
    Bedrock requires conversations to start with a 'user' turn and alternate roles.
    """
    raw_turns: list[tuple[str, str]] = []
    for msg in history[-8:]:
        role = "user" if msg.get("role") == "user" else "assistant"
        text = (msg.get("content") or "").strip()
        if text:
            raw_turns.append((role, text))
    raw_turns.append(("user", latest_patient_text.strip()))

    merged: list[dict[str, Any]] = []
    for role, text in raw_turns:
        if not merged:
            if role != "user":
                continue
            merged.append({"role": "user", "content": [{"text": text}]})
        elif merged[-1]["role"] == role:
            merged[-1]["content"][0]["text"] += "\n" + text
        else:
            merged.append({"role": role, "content": [{"text": text}]})

    return merged or [{"role": "user", "content": [{"text": latest_patient_text.strip()}]}]


def invoke_bedrock_guidance(
    patient_text: str,
    history: list[dict[str, Any]],
    nlp_result: dict[str, Any],
    lex_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Invoke Amazon Bedrock Converse API to generate contextual patient triage guidance.
    Falls back cleanly to predefined clinical guidance on error or disablement.
    """
    if not BEDROCK_ENABLED:
        return {
            "source": "fallback",
            "text": generate_fallback_guidance(nlp_result, lex_result),
            "model_id": BEDROCK_MODEL_ID,
            "latency_ms": 0,
            "error": "BEDROCK_ENABLED=false",
            "usage": {},
        }

    system_prompt = (
        "You are CareConnect AI, a clinical patient triage assistant. "
        "Provide concise, empathetic, safety-first guidance based on the patient's symptoms "
        "and the structured pre-analysis below.\n"
        "Rules:\n"
        "1. Never claim to provide a definitive medical diagnosis or prescribe controlled drugs.\n"
        "2. If SEVERITY is CRITICAL, open immediately with an urgent instruction to call 911 "
        "or go to the nearest Emergency Room right away and not drive themselves.\n"
        "3. Ask 1-2 focused follow-up triage questions (onset, duration, severity 1-10) for non-critical cases.\n"
        "4. End with a short medical disclaimer.\n\n"
        f"Pre-Analysis Context:\n"
        f"- NLP Severity: {nlp_result['severity']} ({nlp_result['triage_level']})\n"
        f"- Clinical Categories: {', '.join(nlp_result['categories']) or 'none'}\n"
        f"- Active Matched Symptoms: {', '.join(nlp_result['matched_symptoms']) or 'none'}\n"
        f"- Explicitly Negated Symptoms: {', '.join(nlp_result['negated_symptoms']) or 'none'}\n"
        f"- Amazon Lex Intent: {lex_result.get('intent')} (confidence={lex_result.get('confidence')})\n"
        f"- Amazon Lex Slots: {json.dumps(lex_result.get('slots', {}))}\n"
    )

    messages = _build_bedrock_messages(history, patient_text)
    started = time.perf_counter()
    try:
        client = get_bedrock_client()
        resp = client.converse(
            modelId=BEDROCK_MODEL_ID,
            system=[{"text": system_prompt}],
            messages=messages,
            inferenceConfig={
                "maxTokens": BEDROCK_MAX_TOKENS,
                "temperature": BEDROCK_TEMPERATURE,
            },
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        blocks = resp.get("output", {}).get("message", {}).get("content", [])
        text_parts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("text")]
        output_text = "\n".join(text_parts).strip()
        if not output_text:
            raise ValueError("Empty content returned by Amazon Bedrock.")

        return {
            "source": "bedrock",
            "text": output_text,
            "model_id": BEDROCK_MODEL_ID,
            "latency_ms": latency_ms,
            "error": "",
            "usage": resp.get("usage", {}),
        }
    except (ClientError, BotoCoreError, ValueError) as exc:
        latency_ms = int((time.perf_counter() - started) * 1000)
        logger.warning("Amazon Bedrock failed (%s); using predefined fallback guidance.", exc)
        return {
            "source": "fallback",
            "text": generate_fallback_guidance(nlp_result, lex_result),
            "model_id": BEDROCK_MODEL_ID,
            "latency_ms": latency_ms,
            "error": str(exc),
            "usage": {},
        }


# ---------------------------------------------------------------------------
# Automated SMTP Emergency Email Alerting
# ---------------------------------------------------------------------------
def _smtp_is_configured() -> tuple[bool, str]:
    """Verify SMTP configuration is enabled and contains non-placeholder values."""
    if not SMTP_ENABLED:
        return False, "SMTP_ENABLED is false."
    if not SMTP_HOST or not SMTP_SENDER or not ALERT_RECIPIENT_EMAILS:
        return False, "Missing SMTP_HOST, SMTP_SENDER, or ALERT_RECIPIENT_EMAILS."
    if (
        "replace-with" in SMTP_USERNAME.lower()
        or "replace-with" in SMTP_PASSWORD.lower()
        or any(addr.endswith("@example.com") for addr in ALERT_RECIPIENT_EMAILS)
    ):
        return False, "SMTP placeholders have not been replaced with real values."
    return True, ""


def send_emergency_email_alert(
    alert_record: dict[str, Any],
    patient: dict[str, str],
    patient_text: str,
    guidance_text: str,
) -> tuple[str, str]:
    """
    Send an automated emergency alert email to medical staff via SMTP.
    Returns ('SENT', detail) ONLY when SMTP send_message completes without error.
    """
    configured, reason = _smtp_is_configured()
    if not configured:
        logger.info("Emergency alert %s SMTP skipped: %s", alert_record["alert_id"], reason)
        return "SKIPPED_NOT_CONFIGURED", reason

    msg = EmailMessage()
    msg["Subject"] = (
        f"[CARECONNECT CRITICAL ALERT] {patient['full_name']} - "
        f"{', '.join(alert_record['detected_categories']) or 'Critical Triage'}"
    )
    msg["From"] = SMTP_SENDER
    msg["To"] = ", ".join(ALERT_RECIPIENT_EMAILS)

    plain_body = (
        "CARECONNECT AI - AUTOMATED EMERGENCY TRIAGE ALERT\n"
        "===================================================\n"
        f"Alert ID:         {alert_record['alert_id']}\n"
        f"Session ID:       {alert_record['session_id']}\n"
        f"Timestamp (UTC):  {alert_record['created_at']}\n"
        f"Severity:         {alert_record['severity']}\n"
        f"Patient Name:     {patient['full_name']}\n"
        f"Patient Email:    {patient['email']}\n"
        f"Categories:       {', '.join(alert_record['detected_categories']) or 'N/A'}\n"
        f"Matched Symptoms: {', '.join(alert_record['matched_symptoms']) or 'N/A'}\n\n"
        "Patient Statement:\n"
        f"{patient_text[:600]}\n\n"
        "AI Triage Guidance Issued:\n"
        f"{guidance_text[:600]}\n\n"
        "Action Required: Please review and acknowledge this alert in the CareConnect AI "
        "Medical Staff Dashboard immediately.\n"
    )
    msg.set_content(plain_body)

    try:
        if SMTP_USE_SSL or SMTP_PORT == 465:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=10) as server:
                if SMTP_USERNAME and SMTP_PASSWORD:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
        else:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                if SMTP_USERNAME and SMTP_PASSWORD:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)

        logger.info(
            "Emergency SMTP email sent for alert_id=%s to %d recipient(s).",
            alert_record["alert_id"],
            len(ALERT_RECIPIENT_EMAILS),
        )
        return "SENT", f"Delivered via {SMTP_HOST}:{SMTP_PORT} to {len(ALERT_RECIPIENT_EMAILS)} recipient(s)."
    except Exception as exc:
        logger.error("SMTP emergency email failed for alert_id=%s: %s", alert_record["alert_id"], exc)
        return "FAILED", str(exc)


# ---------------------------------------------------------------------------
# Clinical Safety & NLP Benchmark Evaluation (Objective 4)
# ---------------------------------------------------------------------------
CLINICAL_EVALUATION_SUITE: list[dict[str, str]] = [
    {
        "case_id": "EVAL-01",
        "text": "I have crushing chest pain radiating to my left arm and I feel sweaty.",
        "expected_severity": "CRITICAL",
    },
    {
        "case_id": "EVAL-02",
        "text": "My father suddenly has face drooping and slurred speech.",
        "expected_severity": "CRITICAL",
    },
    {
        "case_id": "EVAL-03",
        "text": "I am having severe shortness of breath and cannot breathe properly.",
        "expected_severity": "CRITICAL",
    },
    {
        "case_id": "EVAL-04",
        "text": "Deep cut on forearm with heavy bleeding that will not stop bleeding.",
        "expected_severity": "CRITICAL",
    },
    {
        "case_id": "EVAL-05",
        "text": "I have a mild sore throat and runny nose, no chest pain and no difficulty breathing.",
        "expected_severity": "LOW",
    },
    {
        "case_id": "EVAL-06",
        "text": "I have a high fever and persistent vomiting since last night.",
        "expected_severity": "HIGH",
    },
    {
        "case_id": "EVAL-07",
        "text": "Twisted my wrist, mild swollen ankle or earache since yesterday.",
        "expected_severity": "MODERATE",
    },
]


def run_clinical_nlp_benchmark() -> dict[str, Any]:
    """Run synthetic triage benchmark against the rule-based NLP engine."""
    results = []
    passed = 0
    for item in CLINICAL_EVALUATION_SUITE:
        analysis = analyze_symptoms_nlp(item["text"])
        ok = analysis["severity"] == item["expected_severity"]
        if ok:
            passed += 1
        results.append(
            {
                "case_id": item["case_id"],
                "input": item["text"],
                "expected": item["expected_severity"],
                "actual": analysis["severity"],
                "matched_symptoms": analysis["matched_symptoms"],
                "negated_symptoms": analysis["negated_symptoms"],
                "passed": ok,
            }
        )
    total = len(results)
    accuracy = round((passed / total) * 100, 1) if total else 0.0
    return {"passed": passed, "total": total, "accuracy_pct": accuracy, "cases": results}


# ---------------------------------------------------------------------------
# Web Routes - Public & Authentication
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    """Render CareConnect AI home page."""
    return render_template("index.html")


@app.route("/health")
def health():
    """Lightweight health check endpoint (no sensitive secrets exposed)."""
    smtp_ok, smtp_msg = _smtp_is_configured()
    lex_configured = bool(
        LEX_ENABLED
        and LEX_BOT_ID
        and LEX_BOT_ALIAS_ID
        and not LEX_BOT_ID.startswith("REPLACE_")
        and not LEX_BOT_ALIAS_ID.startswith("REPLACE_")
    )
    return jsonify(
        {
            "status": "ok",
            "service": "CareConnectAI",
            "aws_region": AWS_REGION,
            "bedrock_enabled": BEDROCK_ENABLED,
            "bedrock_model_id": BEDROCK_MODEL_ID,
            "lex_configured": lex_configured,
            "smtp_configured": smtp_ok,
            "smtp_note": "ready" if smtp_ok else smtp_msg,
            "tables": {
                "users": DDB_USERS_TABLE,
                "sessions": DDB_SESSIONS_TABLE,
                "messages": DDB_MESSAGES_TABLE,
                "alerts": DDB_ALERTS_TABLE,
            },
        }
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    """Register a new patient or verified medical staff account."""
    if session.get("user_id"):
        return redirect(url_for("triage"))

    if request.method == "POST":
        if not validate_csrf():
            abort(400, description="Invalid or missing CSRF token.")

        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        role = request.form.get("role", "patient").strip().lower()
        staff_code = request.form.get("staff_code", "").strip()

        if len(full_name) < 2 or len(full_name) > 80:
            flash("Full name must be between 2 and 80 characters.", "danger")
            return render_template("register.html"), 400
        if not EMAIL_REGEX.match(email):
            flash("Please enter a valid email address.", "danger")
            return render_template("register.html"), 400
        if len(password) < 8:
            flash("Password must be at least 8 characters long.", "danger")
            return render_template("register.html"), 400
        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("register.html"), 400

        if role not in {"patient", "staff"}:
            role = "patient"
        if role == "staff":
            if (
                not STAFF_REGISTRATION_CODE
                or STAFF_REGISTRATION_CODE.startswith("replace-with")
                or not secrets.compare_digest(staff_code, STAFF_REGISTRATION_CODE)
            ):
                flash(
                    "Invalid or unconfigured Staff Access Code. Register as a Patient "
                    "or ask an administrator to seed a staff account.",
                    "danger",
                )
                return render_template("register.html"), 403

        user, error = ddb_create_user(email=email, full_name=full_name, password=password, role=role)
        if error or not user:
            flash(error or "Registration failed.", "danger")
            return render_template("register.html"), 400

        flash("Account created successfully! Please sign in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an existing patient or medical staff member."""
    if session.get("user_id"):
        if session.get("user_role") == "staff":
            return redirect(url_for("staff_dashboard"))
        return redirect(url_for("triage"))

    if request.method == "POST":
        if not validate_csrf():
            abort(400, description="Invalid or missing CSRF token.")

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not email or not password:
            flash("Email and password are required.", "danger")
            return render_template("login.html"), 400

        user = ddb_get_user_by_email(email)
        if not user or not check_password_hash(user.get("password_hash", ""), password):
            flash("Invalid email or password.", "danger")
            return render_template("login.html"), 401

        session.clear()
        session["user_id"] = user["user_id"]
        session["user_email"] = user["email"]
        session["user_name"] = user["full_name"]
        session["user_role"] = user.get("role", "patient")
        get_csrf_token()

        flash(f"Welcome back, {user['full_name']}.", "success")
        if session["user_role"] == "staff":
            return redirect(url_for("staff_dashboard"))
        return redirect(url_for("triage"))

    return render_template("login.html")


@app.route("/logout", methods=["POST"])
def logout():
    """Clear the authenticated user session."""
    if not validate_csrf():
        abort(400, description="Invalid or missing CSRF token.")
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("index"))


# ---------------------------------------------------------------------------
# Web Routes - Patient Triage Chatbot & Session History
# ---------------------------------------------------------------------------
@app.route("/triage")
@login_required
def triage():
    """Render real-time conversational triage interface for the active session."""
    user = get_current_user()
    assert user is not None

    requested_sid = request.args.get("session_id", "").strip()
    active_session = None

    if requested_sid:
        candidate = ddb_get_session(requested_sid)
        if candidate and verify_session_access(candidate, user):
            active_session = candidate

    if not active_session:
        recent_sessions, _ = ddb_list_patient_sessions(user["user_id"], limit=1)
        if recent_sessions and recent_sessions[0].get("status") in {"active", "emergency_escalated"}:
            active_session = recent_sessions[0]

    if not active_session:
        try:
            active_session = ddb_create_session(user)
        except (ClientError, BotoCoreError) as exc:
            logger.error("Failed to create triage session: %s", exc)
            flash(
                "Unable to connect to Amazon DynamoDB to start a triage session. "
                "Verify table names and EC2 IAM permissions.",
                "danger",
            )
            return render_template("triage.html", triage_session=None, messages=[])

    messages = ddb_get_session_messages(active_session["session_id"])
    return render_template("triage.html", triage_session=active_session, messages=messages)


@app.route("/triage/new", methods=["POST"])
@login_required
def new_triage_session():
    """Create a brand-new triage session for the current user."""
    if not validate_csrf():
        abort(400, description="Invalid or missing CSRF token.")
    user = get_current_user()
    assert user is not None
    try:
        created = ddb_create_session(user)
        return redirect(url_for("triage", session_id=created["session_id"]))
    except (ClientError, BotoCoreError) as exc:
        logger.error("Failed to start new triage session: %s", exc)
        flash("Could not create a new triage session in DynamoDB.", "danger")
        return redirect(url_for("triage"))


@app.route("/triage/<session_id>/complete", methods=["POST"])
@login_required
def complete_triage_session(session_id: str):
    """Allow the patient to close an active non-emergency triage session."""
    if not validate_csrf():
        abort(400, description="Invalid or missing CSRF token.")
    user = get_current_user()
    assert user is not None
    triage_session = ddb_get_session(session_id)
    if not triage_session:
        abort(404)
    if not verify_session_access(triage_session, user):
        abort(403)

    ok = ddb_complete_session(session_id, int(triage_session.get("version", 1)))
    if ok:
        flash("Triage session marked as completed.", "success")
    else:
        flash("Session could not be closed (it may already be escalated or updated).", "warning")
    return redirect(url_for("history"))


@app.route("/api/triage/message", methods=["POST"])
@login_required
def api_triage_message():
    """
    Process a conversational patient symptom turn:
    1. Validate input & session ownership
    2. Run custom rule-based NLP engine
    3. Invoke Amazon Lex v2 (recognize_text)
    4. Invoke Amazon Bedrock Converse API (or fallback guidance)
    5. Apply clinical safety override & trigger SMTP emergency alert if CRITICAL
    6. Persist messages, session state, and alert in Amazon DynamoDB
    """
    if not validate_csrf():
        return jsonify({"error": "Invalid or missing CSRF token."}), 400

    user = get_current_user()
    assert user is not None

    payload = request.get_json(silent=True) or {}
    session_id = str(payload.get("session_id", "")).strip()
    patient_text = str(payload.get("message", "")).strip()

    if not session_id:
        return jsonify({"error": "Missing session_id."}), 400
    if not patient_text:
        return jsonify({"error": "Please enter your symptoms before sending."}), 400
    if len(patient_text) > MAX_SYMPTOM_LENGTH:
        return jsonify(
            {"error": f"Message exceeds maximum length of {MAX_SYMPTOM_LENGTH} characters."}
        ), 400

    triage_session = ddb_get_session(session_id)
    if not triage_session:
        return jsonify({"error": "Triage session not found."}), 404
    if not verify_session_access(triage_session, user):
        return jsonify({"error": "Unauthorized access to triage session."}), 403

    history = ddb_get_session_messages(session_id)
    current_turn = int(triage_session.get("turn_count", 0)) + 1

    # 1. Rule-based NLP analysis
    nlp_result = analyze_symptoms_nlp(patient_text)

    # 2. Amazon Lex v2 NLU check
    lex_result = invoke_lex_v2(patient_text, lex_session_id=session_id)

    # Clinical Safety Override: if Lex detects EmergencyTriage intent, elevate severity
    if lex_result.get("intent") == "EmergencyTriage" and nlp_result["severity"] != "CRITICAL":
        nlp_result["severity"] = "CRITICAL"
        nlp_result["triage_level"] = TRIAGE_LEVEL_MAP["CRITICAL"]
        nlp_result["requires_emergency_alert"] = True
        if "lex_emergency_intent" not in nlp_result["categories"]:
            nlp_result["categories"].append("lex_emergency_intent")

    # 3. Amazon Bedrock guidance (with deterministic clinical fallback)
    ai_result = invoke_bedrock_guidance(patient_text, history, nlp_result, lex_result)

    # 4. Persist patient message and assistant reply
    try:
        ddb_append_message(
            session_id=session_id,
            turn_seq=current_turn * 2 - 1,
            role="user",
            content=patient_text,
            metadata={
                "severity": nlp_result["severity"],
                "categories": nlp_result["categories"],
                "matched_symptoms": nlp_result["matched_symptoms"],
                "negated_symptoms": nlp_result["negated_symptoms"],
            },
        )
        assistant_msg = ddb_append_message(
            session_id=session_id,
            turn_seq=current_turn * 2,
            role="assistant",
            content=ai_result["text"],
            metadata={
                "ai_source": ai_result["source"],
                "model_id": ai_result["model_id"],
                "bedrock_latency_ms": ai_result["latency_ms"],
                "bedrock_error": ai_result["error"],
                "lex_status": lex_result["status"],
                "lex_intent": lex_result["intent"],
                "lex_confidence": str(lex_result["confidence"]),
                "lex_slots": lex_result["slots"],
                "severity": nlp_result["severity"],
            },
        )
    except (ClientError, BotoCoreError) as exc:
        logger.error("Failed to save triage messages to DynamoDB: %s", exc)
        return jsonify({"error": "Failed to persist conversation to DynamoDB."}), 500

    # 5. Merge session-level severity & symptoms
    existing_highest = triage_session.get("highest_severity", "LOW")
    new_highest = (
        nlp_result["severity"]
        if SEVERITY_RANK[nlp_result["severity"]] >= SEVERITY_RANK.get(existing_highest, 1)
        else existing_highest
    )
    merged_categories = list(
        dict.fromkeys(list(triage_session.get("detected_categories", [])) + nlp_result["categories"])
    )
    merged_symptoms = list(
        dict.fromkeys(list(triage_session.get("detected_symptoms", [])) + nlp_result["matched_symptoms"])
    )

    alert_info = None
    alert_sent_flag = bool(triage_session.get("alert_sent", False))
    last_alert_at = str(triage_session.get("last_alert_at", ""))
    session_status = str(triage_session.get("status", "active"))

    if nlp_result["requires_emergency_alert"]:
        session_status = "emergency_escalated"
        should_send_email = True
        if last_alert_at:
            try:
                prev_dt = datetime.fromisoformat(last_alert_at.replace("Z", "+00:00"))
                elapsed = (datetime.now(timezone.utc) - prev_dt).total_seconds()
                if elapsed < ALERT_COOLDOWN_SECONDS:
                    should_send_email = False
            except ValueError:
                pass

        alert_id = f"ALT-{uuid.uuid4().hex[:10].upper()}"
        alert_record = {
            "alert_id": alert_id,
            "session_id": session_id,
            "patient_id": triage_session["patient_id"],
            "patient_name": triage_session["patient_name"],
            "patient_email": triage_session["patient_email"],
            "severity": nlp_result["severity"],
            "status": "OPEN",
            "detected_categories": nlp_result["categories"],
            "matched_symptoms": nlp_result["matched_symptoms"],
            "patient_excerpt": patient_text[:400],
            "guidance_excerpt": ai_result["text"][:400],
            "smtp_status": "COOLDOWN_SKIPPED",
            "smtp_detail": "Alert created; email suppressed within session cooldown window.",
            "handled_by_id": "",
            "handled_by_name": "",
            "staff_notes": "",
            "version": 1,
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
        }

        if should_send_email:
            smtp_status, smtp_detail = send_emergency_email_alert(
                alert_record=alert_record,
                patient=user,
                patient_text=patient_text,
                guidance_text=ai_result["text"],
            )
            alert_record["smtp_status"] = smtp_status
            alert_record["smtp_detail"] = smtp_detail
            if smtp_status == "SENT":
                alert_sent_flag = True
                last_alert_at = alert_record["created_at"]

        ddb_create_alert(alert_record)
        alert_info = {
            "alert_id": alert_id,
            "smtp_status": alert_record["smtp_status"],
            "smtp_detail": alert_record["smtp_detail"],
        }

    ddb_update_session(
        session_id=session_id,
        expected_version=int(triage_session.get("version", 1)),
        status=session_status,
        highest_severity=new_highest,
        categories=merged_categories,
        symptoms=merged_symptoms,
        turn_count=current_turn,
        alert_sent=alert_sent_flag,
        last_alert_at=last_alert_at,
    )

    return jsonify(
        {
            "session_id": session_id,
            "session_status": session_status,
            "highest_severity": new_highest,
            "turn_severity": nlp_result["severity"],
            "triage_level": nlp_result["triage_level"],
            "urgency_score": nlp_result["urgency_score"],
            "categories": nlp_result["categories"],
            "matched_symptoms": nlp_result["matched_symptoms"],
            "negated_symptoms": nlp_result["negated_symptoms"],
            "requires_emergency_alert": nlp_result["requires_emergency_alert"],
            "lex": {
                "status": lex_result["status"],
                "intent": lex_result["intent"],
                "confidence": lex_result["confidence"],
                "slots": lex_result["slots"],
                "latency_ms": lex_result["latency_ms"],
            },
            "ai": {
                "source": ai_result["source"],
                "model_id": ai_result["model_id"],
                "latency_ms": ai_result["latency_ms"],
                "reply": ai_result["text"],
                "created_at": assistant_msg["created_at"],
            },
            "alert": alert_info,
        }
    )


@app.route("/history")
@login_required
def history():
    """Show paginated triage session history for the logged-in user."""
    user = get_current_user()
    assert user is not None
    page_token = request.args.get("next_token")
    sessions_list, next_page = ddb_list_patient_sessions(
        user["user_id"], limit=15, next_token=page_token
    )
    return render_template(
        "history.html", sessions=sessions_list, next_token=next_page
    )


@app.route("/session/<session_id>")
@login_required
def session_detail(session_id: str):
    """View full multi-turn conversation transcript and diagnostic metadata."""
    user = get_current_user()
    assert user is not None
    triage_session = ddb_get_session(session_id)
    if not triage_session:
        abort(404)
    if not verify_session_access(triage_session, user):
        abort(403)
    messages = ddb_get_session_messages(session_id)
    return render_template(
        "session_detail.html", triage_session=triage_session, messages=messages
    )


# ---------------------------------------------------------------------------
# Web Routes - Medical Staff Dashboard & Evaluation
# ---------------------------------------------------------------------------
@app.route("/staff/dashboard")
@staff_required
def staff_dashboard():
    """Render Medical Staff Emergency Alert & Triage Monitoring Dashboard."""
    status_filter = request.args.get("status", "ALL").upper()
    if status_filter not in {"ALL", "OPEN", "ACKNOWLEDGED", "RESOLVED"}:
        status_filter = "ALL"

    alert_token = request.args.get("alert_token")
    alerts, next_alert_token = ddb_list_alerts(
        status_filter=status_filter, limit=20, next_token=alert_token
    )
    recent_sessions, _ = ddb_list_all_sessions(limit=15)

    open_count = sum(1 for a in alerts if a.get("status") == "OPEN")
    acked_count = sum(1 for a in alerts if a.get("status") == "ACKNOWLEDGED")
    critical_sessions = sum(
        1 for s in recent_sessions if s.get("highest_severity") == "CRITICAL"
    )

    return render_template(
        "staff_dashboard.html",
        alerts=alerts,
        next_alert_token=next_alert_token,
        status_filter=status_filter,
        recent_sessions=recent_sessions,
        metrics={
            "open_alerts": open_count,
            "acknowledged_alerts": acked_count,
            "critical_sessions": critical_sessions,
            "total_recent_sessions": len(recent_sessions),
        },
        evaluation=None,
    )


@app.route("/staff/alerts/<alert_id>/update", methods=["POST"])
@staff_required
def staff_update_alert(alert_id: str):
    """Acknowledge or resolve an emergency alert with optimistic concurrency."""
    if not validate_csrf():
        abort(400, description="Invalid or missing CSRF token.")
    staff_user = get_current_user()
    assert staff_user is not None

    expected_status = request.form.get("expected_status", "").strip().upper()
    new_status = request.form.get("new_status", "").strip().upper()
    notes = request.form.get("staff_notes", "")
    try:
        expected_version = int(request.form.get("expected_version", "1"))
    except ValueError:
        expected_version = 1

    ok, message = ddb_transition_alert_status(
        alert_id=alert_id,
        expected_status=expected_status,
        expected_version=expected_version,
        new_status=new_status,
        staff_user=staff_user,
        notes=notes,
    )
    flash(message, "success" if ok else "danger")
    return redirect(url_for("staff_dashboard"))


@app.route("/staff/run-evaluation", methods=["POST"])
@staff_required
def staff_run_evaluation():
    """Execute the built-in synthetic clinical NLP safety benchmark."""
    if not validate_csrf():
        abort(400, description="Invalid or missing CSRF token.")
    evaluation = run_clinical_nlp_benchmark()
    alerts, next_alert_token = ddb_list_alerts(status_filter="ALL", limit=20)
    recent_sessions, _ = ddb_list_all_sessions(limit=15)
    return render_template(
        "staff_dashboard.html",
        alerts=alerts,
        next_alert_token=next_alert_token,
        status_filter="ALL",
        recent_sessions=recent_sessions,
        metrics={
            "open_alerts": sum(1 for a in alerts if a.get("status") == "OPEN"),
            "acknowledged_alerts": sum(
                1 for a in alerts if a.get("status") == "ACKNOWLEDGED"
            ),
            "critical_sessions": sum(
                1 for s in recent_sessions if s.get("highest_severity") == "CRITICAL"
            ),
            "total_recent_sessions": len(recent_sessions),
        },
        evaluation=evaluation,
    )


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------
@app.errorhandler(403)
def forbidden_error(_err):
    return render_template("login.html", error_banner="403 Forbidden: Access denied."), 403


@app.errorhandler(404)
def not_found_error(_err):
    return render_template("index.html", error_banner="404 Not Found: Requested resource does not exist."), 404


# ---------------------------------------------------------------------------
# Secure Flask CLI Commands (Database Initialization & Staff Seeding)
# ---------------------------------------------------------------------------
@app.cli.command("init-db")
def init_db_command():
    """Create required Amazon DynamoDB tables and GSIs if they do not exist."""
    client = get_dynamodb_resource().meta.client
    existing = set(client.list_tables().get("TableNames", []))

    table_defs = [
        {
            "TableName": DDB_USERS_TABLE,
            "KeySchema": [{"AttributeName": "user_id", "KeyType": "HASH"}],
            "AttributeDefinitions": [
                {"AttributeName": "user_id", "AttributeType": "S"},
                {"AttributeName": "email", "AttributeType": "S"},
            ],
            "GlobalSecondaryIndexes": [
                {
                    "IndexName": "email-index",
                    "KeySchema": [{"AttributeName": "email", "KeyType": "HASH"}],
                    "Projection": {"ProjectionType": "ALL"},
                }
            ],
            "BillingMode": "PAY_PER_REQUEST",
            "Tags": [{"Key": "Project", "Value": "CareConnectAI"}],
        },
        {
            "TableName": DDB_SESSIONS_TABLE,
            "KeySchema": [{"AttributeName": "session_id", "KeyType": "HASH"}],
            "AttributeDefinitions": [
                {"AttributeName": "session_id", "AttributeType": "S"},
                {"AttributeName": "patient_id", "AttributeType": "S"},
                {"AttributeName": "updated_at", "AttributeType": "S"},
            ],
            "GlobalSecondaryIndexes": [
                {
                    "IndexName": "patient_id-updated_at-index",
                    "KeySchema": [
                        {"AttributeName": "patient_id", "KeyType": "HASH"},
                        {"AttributeName": "updated_at", "KeyType": "RANGE"},
                    ],
                    "Projection": {"ProjectionType": "ALL"},
                }
            ],
            "BillingMode": "PAY_PER_REQUEST",
            "Tags": [{"Key": "Project", "Value": "CareConnectAI"}],
        },
        {
            "TableName": DDB_MESSAGES_TABLE,
            "KeySchema": [
                {"AttributeName": "session_id", "KeyType": "HASH"},
                {"AttributeName": "message_id", "KeyType": "RANGE"},
            ],
            "AttributeDefinitions": [
                {"AttributeName": "session_id", "AttributeType": "S"},
                {"AttributeName": "message_id", "AttributeType": "S"},
            ],
            "BillingMode": "PAY_PER_REQUEST",
            "Tags": [{"Key": "Project", "Value": "CareConnectAI"}],
        },
        {
            "TableName": DDB_ALERTS_TABLE,
            "KeySchema": [{"AttributeName": "alert_id", "KeyType": "HASH"}],
            "AttributeDefinitions": [
                {"AttributeName": "alert_id", "AttributeType": "S"},
                {"AttributeName": "status", "AttributeType": "S"},
                {"AttributeName": "created_at", "AttributeType": "S"},
            ],
            "GlobalSecondaryIndexes": [
                {
                    "IndexName": "status-created_at-index",
                    "KeySchema": [
                        {"AttributeName": "status", "KeyType": "HASH"},
                        {"AttributeName": "created_at", "KeyType": "RANGE"},
                    ],
                    "Projection": {"ProjectionType": "ALL"},
                }
            ],
            "BillingMode": "PAY_PER_REQUEST",
            "Tags": [{"Key": "Project", "Value": "CareConnectAI"}],
        },
    ]

    for spec in table_defs:
        name = spec["TableName"]
        if name in existing:
            print(f"[OK] Table already exists: {name}")
            continue
        print(f"[CREATING] Table: {name} ...")
        client.create_table(**spec)
        waiter = client.get_waiter("table_exists")
        waiter.wait(TableName=name)
        print(f"[READY] Table active: {name}")


@app.cli.command("seed-staff")
def seed_staff_command():
    """Interactively create a Medical Staff account securely from the CLI."""
    import click

    email = click.prompt("Staff email").strip().lower()
    full_name = click.prompt("Staff full name").strip()
    password = click.prompt("Password (min 8 chars)", hide_input=True, confirmation_prompt=True)

    if not EMAIL_REGEX.match(email):
        raise click.ClickException("Invalid email address.")
    if len(password) < 8:
        raise click.ClickException("Password must be at least 8 characters.")

    user, err = ddb_create_user(email=email, full_name=full_name, password=password, role="staff")
    if err or not user:
        raise click.ClickException(err or "Failed to create staff account.")
    click.echo(f"Created medical staff account: {user['email']} (user_id={user['user_id']})")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    debug_mode = _env_name == "development"
    app.run(host="0.0.0.0", port=port, debug=False,use_reloader=False)
