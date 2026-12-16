"""
CareConnect AI — Smart Healthcare & Patient Triage Platform
Full-stack Flask + SQLite web application with:
- Secure patient registration, authentication, password hashing, and CSRF protection
- Personalized Patient Dashboard with activity feed, assessments, and emergency card
- AI Symptom Checker (supports Gemini/OpenAI API when configured, or clearly labelled Demo Mode)
- Conversational AI Health Assistant with persistent SQLite chat history
- Emergency Support & Alert System with honest SMTP notification status reporting
- Medical History, Patient Profile editing, and Light/Dark Theme Settings
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import smtplib
import sqlite3
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from email.message import EmailMessage
from functools import wraps
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("careconnect_web")

app = Flask(__name__, template_folder="templates", static_folder="static")

_flask_env = os.getenv("FLASK_ENV", "development").strip().lower()
_secret = os.getenv("SECRET_KEY", "").strip()
if not _secret or _secret.startswith("replace-with"):
    if _flask_env == "production":
        raise RuntimeError("SECRET_KEY must be configured when FLASK_ENV=production.")
    _secret = secrets.token_hex(32)

app.config.update(
    SECRET_KEY=_secret,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true",
    PERMANENT_SESSION_LIFETIME=timedelta(days=14),
    DATABASE_PATH=str(
        (BASE_DIR / os.getenv("DATABASE_PATH", "careconnect.db")).resolve()
        if not os.path.isabs(os.getenv("DATABASE_PATH", "careconnect.db"))
        else os.getenv("DATABASE_PATH")
    ),
)

AI_PROVIDER = os.getenv("AI_PROVIDER", "auto").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

SMTP_ENABLED = os.getenv("SMTP_ENABLED", "false").strip().lower() == "true"
SMTP_HOST = os.getenv("SMTP_HOST", "").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USE_SSL = os.getenv("SMTP_USE_SSL", "false").strip().lower() == "true"
SMTP_USERNAME = os.getenv("SMTP_USERNAME", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_SENDER = os.getenv("SMTP_SENDER", "").strip()
EMERGENCY_NOTIFY_EMAILS = [
    x.strip() for x in os.getenv("EMERGENCY_NOTIFY_EMAILS", "").split(",") if x.strip()
]

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
PHONE_RE = re.compile(r"^[0-9+\-\s()]{7,20}$")

COMMON_SYMPTOMS = [
    "Chest pain or pressure",
    "Shortness of breath",
    "Face drooping or slurred speech",
    "Severe bleeding",
    "High fever",
    "Persistent cough",
    "Sore throat",
    "Headache or migraine",
    "Dizziness or fainting",
    "Nausea or vomiting",
    "Abdominal pain",
    "Body aches or fatigue",
    "Skin rash",
    "Joint or muscle sprain",
    "Runny or stuffy nose",
    "Wheezing",
]


def utc_now_str() -> str:
    """Return formatted UTC timestamp."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# SQLite Database Management
# ---------------------------------------------------------------------------
def get_db() -> sqlite3.Connection:
    """Open or reuse a per-request SQLite connection."""
    if "db" not in g:
        conn = sqlite3.connect(app.config["DATABASE_PATH"])
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        g.db = conn
    return g.db


@app.teardown_appcontext
def close_db(_exc=None):
    """Close SQLite connection at end of request."""
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def init_db() -> None:
    """Create all SQLite tables if they do not exist."""
    db_path = Path(app.config["DATABASE_PATH"])
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            mobile_number TEXT NOT NULL,
            date_of_birth TEXT NOT NULL,
            gender TEXT NOT NULL,
            emergency_contact_name TEXT DEFAULT '',
            emergency_contact_phone TEXT DEFAULT '',
            emergency_contact_relation TEXT DEFAULT '',
            password_hash TEXT NOT NULL,
            theme_preference TEXT DEFAULT 'light',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS symptom_assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            patient_name TEXT NOT NULL,
            age INTEGER NOT NULL,
            gender TEXT NOT NULL,
            symptoms TEXT NOT NULL,
            duration TEXT NOT NULL,
            severity TEXT NOT NULL,
            additional_info TEXT DEFAULT '',
            urgency_level TEXT NOT NULL,
            ai_mode TEXT NOT NULL,
            summary TEXT NOT NULL,
            possible_explanations TEXT NOT NULL,
            warning_signs TEXT NOT NULL,
            next_steps TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            sender TEXT NOT NULL,
            message TEXT NOT NULL,
            ai_mode TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS emergency_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            reason TEXT NOT NULL,
            symptoms_snapshot TEXT DEFAULT '',
            emergency_contact TEXT DEFAULT '',
            notification_status TEXT NOT NULL,
            notification_detail TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS activity_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            action TEXT NOT NULL,
            detail TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS contact_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            subject TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


def log_activity(user_id: int, action: str, detail: str) -> None:
    """Record a user activity entry for the dashboard timeline."""
    db = get_db()
    db.execute(
        "INSERT INTO activity_logs (user_id, action, detail, created_at) VALUES (?, ?, ?, ?)",
        (user_id, action, detail[:250], utc_now_str()),
    )
    db.commit()


# ---------------------------------------------------------------------------
# Security, CSRF, and User Context
# ---------------------------------------------------------------------------
@app.after_request
def add_security_headers(response):
    """Apply basic security headers."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


def get_csrf_token() -> str:
    """Return or create per-session CSRF token."""
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def validate_csrf() -> bool:
    """Validate CSRF token from form or X-CSRF-Token header."""
    expected = session.get("_csrf_token")
    if not expected:
        return False
    provided = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
    return bool(provided) and secrets.compare_digest(expected, provided)


def get_current_user() -> sqlite3.Row | None:
    """Load the logged-in user row from SQLite."""
    uid = session.get("user_id")
    if not uid:
        return None
    if hasattr(g, "_cached_user"):
        return g._cached_user
    user = get_db().execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    g._cached_user = user
    return user


def calculate_age(dob_str: str) -> int:
    """Compute age in years from YYYY-MM-DD string, defaulting to 30 if invalid."""
    try:
        born = datetime.strptime(dob_str, "%Y-%m-%d").date()
        today = date.today()
        return max(0, today.year - born.year - ((today.month, today.day) < (born.month, born.day)))
    except ValueError:
        return 30


def active_ai_provider() -> str:
    """Determine whether an external AI API is configured or Demo Mode applies."""
    has_gemini = bool(GEMINI_API_KEY and "replace-with" not in GEMINI_API_KEY.lower())
    has_openai = bool(OPENAI_API_KEY and "replace-with" not in OPENAI_API_KEY.lower())
    if AI_PROVIDER == "demo":
        return "demo"
    if AI_PROVIDER == "gemini" and has_gemini:
        return "gemini"
    if AI_PROVIDER == "openai" and has_openai:
        return "openai"
    if AI_PROVIDER == "auto":
        if has_gemini:
            return "gemini"
        if has_openai:
            return "openai"
    return "demo"


def smtp_config_status() -> tuple[bool, str]:
    """Return whether external SMTP alert notifications are properly configured."""
    if not SMTP_ENABLED:
        return False, "External SMTP notifications are disabled (SMTP_ENABLED=false in .env)."
    if not SMTP_HOST or not SMTP_SENDER or not EMERGENCY_NOTIFY_EMAILS:
        return False, "SMTP_HOST, SMTP_SENDER, or EMERGENCY_NOTIFY_EMAILS is not configured."
    if any(addr.endswith("@example.com") for addr in EMERGENCY_NOTIFY_EMAILS):
        return False, "Placeholder @example.com recipient emails must be replaced."
    return True, f"Configured via {SMTP_HOST}:{SMTP_PORT}"


@app.context_processor
def inject_globals():
    """Inject shared variables into all Jinja templates."""
    user = get_current_user()
    provider = active_ai_provider()
    smtp_ok, smtp_msg = smtp_config_status()
    return {
        "csrf_token": get_csrf_token,
        "current_user": user,
        "ai_provider_label": (
            f"Live AI ({provider.upper()})"
            if provider != "demo"
            else "Demo Mode (Rule-Based Clinical Engine)"
        ),
        "is_demo_ai": provider == "demo",
        "smtp_ready": smtp_ok,
        "smtp_status_text": smtp_msg,
        "common_symptoms": COMMON_SYMPTOMS,
    }


def login_required(view_func):
    """Redirect unauthenticated requests to /login."""
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not get_current_user():
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required."}), 401
            flash("Please log in to access your CareConnect AI dashboard.", "warning")
            return redirect(url_for("login", next=request.path))
        return view_func(*args, **kwargs)

    return wrapped


# ---------------------------------------------------------------------------
# AI / Demo Clinical Engine (Symptom Checker + Conversational Assistant)
# ---------------------------------------------------------------------------
CRITICAL_KEYWORDS = [
    "chest pain",
    "chest pressure",
    "heart attack",
    "crushing chest",
    "shortness of breath",
    "cannot breathe",
    "difficulty breathing",
    "face drooping",
    "slurred speech",
    "stroke",
    "severe bleeding",
    "heavy bleeding",
    "unconscious",
    "seizure",
    "throat swelling",
    "anaphylaxis",
    "suicidal",
]

URGENT_KEYWORDS = [
    "high fever",
    "persistent vomiting",
    "fainting",
    "passed out",
    "wheezing",
    "severe abdominal pain",
    "blood in",
    "head injury",
    "dehydration",
]

MODERATE_KEYWORDS = [
    "fever",
    "persistent cough",
    "migraine",
    "headache",
    "earache",
    "dizziness",
    "nausea",
    "vomiting",
    "sprain",
    "skin rash",
    "abdominal pain",
]

NEGATION_PREFIXES = ("no ", "not ", "without ", "denies ", "denied ", "never ")


def _text_has_active_keyword(normalized_text: str, keyword: str) -> bool:
    """Check if keyword appears without an immediate negation phrase before it."""
    for match in re.finditer(re.escape(keyword), normalized_text):
        prefix = normalized_text[max(0, match.start() - 28) : match.start()]
        clause = re.split(r"[.!?;,]", prefix)[-1].strip()
        if any(clause.endswith(neg.strip()) or f" {neg}" in f" {clause} " for neg in NEGATION_PREFIXES):
            continue
        return True
    return False


def _call_external_llm(prompt: str) -> tuple[str | None, str]:
    """
    Call Gemini or OpenAI REST API using Python stdlib when configured.
    Returns (response_text, mode_label). Falls back gracefully on any error.
    """
    provider = active_ai_provider()
    if provider == "gemini":
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}"
            f":generateContent?key={GEMINI_API_KEY}"
        )
        payload = json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.3, "maxOutputTokens": 600},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                    .strip()
                )
                if text:
                    return text, f"Live AI (Gemini {GEMINI_MODEL})"
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            logger.warning("Gemini API call failed; falling back to Demo Mode: %s", exc)

    elif provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        payload = json.dumps(
            {
                "model": OPENAI_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are CareConnect AI, a cautious healthcare triage prototype. "
                            "Never claim to definitively diagnose diseases. Use plain language."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.3,
                "max_tokens": 600,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {OPENAI_API_KEY}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = data["choices"][0]["message"]["content"].strip()
                if text:
                    return text, f"Live AI (OpenAI {OPENAI_MODEL})"
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            logger.warning("OpenAI API call failed; falling back to Demo Mode: %s", exc)

    return None, "Demo Mode (Rule-Based Clinical Engine)"


def analyze_symptoms_structured(
    patient_name: str,
    age: int,
    gender: str,
    symptoms_list: list[str],
    duration: str,
    severity: str,
    additional_info: str,
) -> dict[str, Any]:
    """
    Analyze entered symptoms and return structured preliminary triage guidance.
    Uses Live AI API when configured, or clearly labelled Demo Clinical Rule Engine.
    """
    combined = " , ".join(symptoms_list) + (" . " + additional_info if additional_info else "")
    normalized = re.sub(r"\s+", " ", combined.lower()).strip()

    critical_hits = [kw for kw in CRITICAL_KEYWORDS if _text_has_active_keyword(normalized, kw)]
    urgent_hits = [kw for kw in URGENT_KEYWORDS if _text_has_active_keyword(normalized, kw)]
    moderate_hits = [kw for kw in MODERATE_KEYWORDS if _text_has_active_keyword(normalized, kw)]

    sev_lower = severity.strip().lower()
    if critical_hits or sev_lower == "critical":
        urgency = "Emergency"
        status = "Emergency Flagged"
    elif urgent_hits or sev_lower == "severe":
        urgency = "Urgent"
        status = "Urgent Follow-Up"
    elif moderate_hits or sev_lower == "moderate":
        urgency = "Prompt Care"
        status = "Completed"
    else:
        urgency = "Routine"
        status = "Completed"

    explanations: list[str] = []
    warnings: list[str] = []

    if urgency == "Emergency":
        explanations.append(
            "Your reported symptoms include high-risk warning signs (such as chest discomfort, "
            "breathing difficulty, neurological changes, or severe bleeding) that require rapid "
            "in-person medical evaluation to rule out serious cardiac, respiratory, or neurological emergencies."
        )
        warnings.extend(
            [
                "Chest pain, pressure, or pain spreading to the arm, jaw, or back",
                "Shortness of breath, blue lips, or trouble speaking/moving one side",
                "Severe uncontrolled bleeding, fainting, or sudden confusion",
            ]
        )
        next_steps = (
            "Call emergency services (911) or have someone take you to the nearest Emergency "
            "Department immediately. Do not drive yourself. You may also trigger an alert from "
            "the Emergency Support page."
        )
    elif urgency == "Urgent":
        explanations.append(
            "These symptoms suggest an acute illness or significant flare-up (such as high fever, "
            "persistent vomiting, or severe localized pain) that warrants same-day evaluation by a doctor or urgent care clinic."
        )
        warnings.extend(
            [
                "Inability to keep fluids down for more than 12-24 hours",
                "Worsening fever, confusion, chest tightness, or difficulty breathing",
            ]
        )
        next_steps = (
            "Contact your primary care clinic or visit an urgent care center today for a physical exam. "
            "Seek emergency care immediately if red-flag warning signs develop."
        )
    elif urgency == "Prompt Care":
        explanations.append(
            "Common causes for moderate symptoms like fever, cough, headache, or mild localized pain "
            "include viral upper respiratory infections, migraines, mild gastroenteritis, or minor musculoskeletal strain."
        )
        warnings.extend(
            [
                "Symptoms steadily worsening after 48-72 hours",
                "New shortness of breath, high fever, or severe pain",
            ]
        )
        next_steps = (
            "Schedule a primary care or telehealth appointment within 24-48 hours, stay hydrated, "
            "rest, and track your temperature and symptom changes."
        )
    else:
        explanations.append(
            "Mild symptoms such as a runny nose, mild sore throat, or light fatigue are frequently "
            "associated with minor viral colds, seasonal allergies, or temporary fatigue."
        )
        warnings.extend(
            [
                "Development of high fever, chest discomfort, or trouble breathing",
                "Symptoms lasting longer than 7-10 days without improvement",
            ]
        )
        next_steps = (
            "Monitor your symptoms at home with rest and fluids, and consult a licensed healthcare "
            "professional or pharmacist if symptoms persist or worsen."
        )

    demo_summary = (
        f"Preliminary triage ({urgency}) for {patient_name} (Age {age}, {gender}) reporting "
        f"{', '.join(symptoms_list) or 'general discomfort'} over {duration} with {severity} severity."
    )

    ai_mode = "Demo Mode (Rule-Based Clinical Engine)"
    if active_ai_provider() != "demo":
        llm_prompt = (
            "Respond strictly as JSON with keys: summary (string), explanations (array of 2 short plain-language strings), "
            "warning_signs (array of 2-3 strings), next_steps (string). "
            "Never state a definitive diagnosis. Keep tone calm and safe.\n"
            f"Patient: age {age}, {gender}. Symptoms: {', '.join(symptoms_list)}. Duration: {duration}. "
            f"Self-reported severity: {severity}. Notes: {additional_info}. Baseline urgency: {urgency}."
        )
        raw_llm, mode_label = _call_external_llm(llm_prompt)
        if raw_llm:
            try:
                cleaned = re.sub(r"^```json|```$", "", raw_llm.strip(), flags=re.MULTILINE).strip()
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict) and parsed.get("summary"):
                    demo_summary = str(parsed["summary"])
                    if isinstance(parsed.get("explanations"), list) and parsed["explanations"]:
                        explanations = [str(x) for x in parsed["explanations"][:3]]
                    if isinstance(parsed.get("warning_signs"), list) and parsed["warning_signs"]:
                        warnings = [str(x) for x in parsed["warning_signs"][:4]]
                    if parsed.get("next_steps"):
                        next_steps = str(parsed["next_steps"])
                    ai_mode = mode_label
            except (ValueError, TypeError):
                logger.info("External LLM output was non-JSON; keeping structured clinical output.")

    return {
        "urgency_level": urgency,
        "status": status,
        "ai_mode": ai_mode,
        "summary": demo_summary,
        "possible_explanations": explanations,
        "warning_signs": warnings,
        "next_steps": next_steps,
        "disclaimer": (
            "Important Disclaimer: CareConnect AI provides educational preliminary triage information "
            "only and is NOT a medical diagnosis. Always consult a qualified healthcare professional."
        ),
    }


def generate_assistant_reply(user_message: str, history_rows: list[sqlite3.Row]) -> tuple[str, str]:
    """Generate a safe, plain-language AI Health Assistant response."""
    normalized = re.sub(r"\s+", " ", user_message.lower()).strip()

    if any(_text_has_active_keyword(normalized, kw) for kw in CRITICAL_KEYWORDS):
        return (
            "Warning: Your message mentions symptoms that can indicate a medical emergency "
            "(such as chest pain, severe breathing trouble, stroke signs, or heavy bleeding). "
            "Please call 911 or go to the nearest Emergency Room immediately rather than waiting "
            "for online chat guidance. You can also open the Emergency Support page in the sidebar.",
            "Clinical Safety Escalation",
        )

    if active_ai_provider() != "demo":
        recent_ctx = "\n".join(
            f"{'Patient' if r['sender'] == 'user' else 'Assistant'}: {r['message']}"
            for r in history_rows[-6:]
        )
        prompt = (
            "You are CareConnect AI Health Assistant. Answer the user's general health question "
            "in clear, compassionate, simple language in 3-5 sentences. Never diagnose or claim "
            "medical certainty, and encourage consulting a healthcare professional when appropriate.\n\n"
            f"Recent conversation:\n{recent_ctx}\nPatient: {user_message}"
        )
        llm_text, mode_label = _call_external_llm(prompt)
        if llm_text:
            return llm_text, mode_label

    # Clearly labelled Demo Mode educational responses
    if any(w in normalized for w in ["fever", "temperature", "chills"]):
        reply = (
            "A fever is often a sign that your body is responding to an infection. For mild fevers, "
            "resting, drinking water or electrolyte fluids, and monitoring your temperature regularly "
            "can help. Please seek prompt medical care if your fever rises above 103°F (39.4°C), "
            "lasts more than 3 days, or comes with confusion, stiff neck, or breathing trouble. "
            "(Educational Demo Mode — not a medical diagnosis.)"
        )
    elif any(w in normalized for w in ["headache", "migraine"]):
        reply = (
            "Headaches are commonly linked to dehydration, tension, lack of sleep, sinus congestion, "
            "or migraines. Resting in a quiet room and staying hydrated may ease mild discomfort. "
            "Seek immediate medical evaluation if a headache comes on suddenly like a 'thunderclap', "
            "follows a head injury, or occurs with fever, vision loss, or slurred speech. "
            "(Educational Demo Mode — not a medical diagnosis.)"
        )
    elif any(w in normalized for w in ["cough", "cold", "sore throat", "flu"]):
        reply = (
            "Mild coughs, sore throats, and nasal congestion are frequently caused by common viral "
            "infections or seasonal allergies. Warm fluids, rest, and honey (for adults/older children) "
            "can help soothe throat irritation. Contact a clinician if symptoms worsen after several days "
            "or if you develop wheezing, chest pain, or shortness of breath. "
            "(Educational Demo Mode — not a medical diagnosis.)"
        )
    elif any(w in normalized for w in ["water", "hydrat", "sleep", "prevent", "diet", "exercise"]):
        reply = (
            "Consistent hydration, balanced nutrition, 7-9 hours of sleep, and regular physical activity "
            "support immune health and cardiovascular recovery. If you have chronic conditions such as "
            "diabetes, kidney disease, or heart conditions, ask your physician for personalized daily targets. "
            "(Educational Demo Mode — general wellness guidance.)"
        )
    else:
        reply = (
            "Thank you for sharing your question. Because CareConnect AI cannot examine you directly or "
            "provide a medical diagnosis, I recommend using the Symptom Checker for structured severity "
            "screening or speaking with a licensed healthcare provider for personalized advice. If you "
            "ever experience chest pain, severe bleeding, or trouble breathing, call 911 immediately. "
            "(Educational Demo Mode — configure GEMINI_API_KEY or OPENAI_API_KEY in .env for live LLM answers.)"
        )
    return reply, "Demo Mode (Rule-Based Clinical Engine)"


# ---------------------------------------------------------------------------
# Emergency SMTP Alert Helper (Honest Status Reporting)
# ---------------------------------------------------------------------------
def dispatch_emergency_smtp(user: sqlite3.Row, reason: str, symptoms_snapshot: str) -> tuple[str, str]:
    """
    Attempt SMTP emergency notification ONLY if configured.
    Never returns SENT unless smtplib.send_message() succeeds.
    """
    configured, msg = smtp_config_status()
    if not configured:
        return "NOT_CONFIGURED", f"Saved to local database. Email NOT sent: {msg}"

    email_msg = EmailMessage()
    email_msg["Subject"] = f"[CareConnect AI EMERGENCY] Patient Alert - {user['full_name']}"
    email_msg["From"] = SMTP_SENDER
    email_msg["To"] = ", ".join(EMERGENCY_NOTIFY_EMAILS)
    email_msg.set_content(
        "CARECONNECT AI - PATIENT EMERGENCY SUPPORT ALERT\n"
        f"Time (UTC): {utc_now_str()}\n"
        f"Patient: {user['full_name']} ({user['email']}, Tel: {user['mobile_number']})\n"
        f"DOB / Gender: {user['date_of_birth']} / {user['gender']}\n"
        f"Emergency Contact: {user['emergency_contact_name']} {user['emergency_contact_phone']}\n"
        f"Reason: {reason}\n"
        f"Reported Symptoms: {symptoms_snapshot}\n"
    )

    try:
        if SMTP_USE_SSL or SMTP_PORT == 465:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=10) as server:
                if SMTP_USERNAME and SMTP_PASSWORD:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(email_msg)
        else:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                if SMTP_USERNAME and SMTP_PASSWORD:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(email_msg)
        return "SENT", f"Notification email delivered via {SMTP_HOST}:{SMTP_PORT}."
    except Exception as exc:
        logger.error("Emergency SMTP delivery failed: %s", exc)
        return "FAILED", f"SMTP delivery failed: {exc}"


# ---------------------------------------------------------------------------
# Public Routes (Landing, Contact, Auth)
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    """Render modern healthcare landing page."""
    return render_template("index.html")


@app.route("/contact", methods=["POST"])
def contact():
    """Handle Contact Us form submissions and persist to SQLite."""
    if not validate_csrf():
        abort(400, description="Invalid CSRF token.")
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    subject = request.form.get("subject", "").strip()
    message = request.form.get("message", "").strip()

    if len(name) < 2 or not EMAIL_RE.match(email) or len(subject) < 2 or len(message) < 5:
        flash("Please complete all Contact Us fields with a valid email address.", "danger")
        return redirect(url_for("index") + "#contact")

    get_db().execute(
        "INSERT INTO contact_messages (name, email, subject, message, created_at) VALUES (?, ?, ?, ?, ?)",
        (name[:80], email[:120], subject[:120], message[:1500], utc_now_str()),
    )
    get_db().commit()
    flash("Thank you for contacting CareConnect AI! Your message has been recorded.", "success")
    return redirect(url_for("index") + "#contact")


@app.route("/register", methods=["GET", "POST"])
def register():
    """Register a new patient account."""
    if get_current_user():
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        if not validate_csrf():
            abort(400, description="Invalid CSRF token.")

        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        mobile = request.form.get("mobile_number", "").strip()
        dob = request.form.get("date_of_birth", "").strip()
        gender = request.form.get("gender", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        errors = []
        if len(full_name) < 2 or len(full_name) > 80:
            errors.append("Full Name must be between 2 and 80 characters.")
        if not EMAIL_RE.match(email):
            errors.append("Please provide a valid email address.")
        if not PHONE_RE.match(mobile):
            errors.append("Please enter a valid mobile number (7-20 digits/characters).")
        try:
            parsed_dob = datetime.strptime(dob, "%Y-%m-%d").date()
            if parsed_dob > date.today() or parsed_dob.year < 1900:
                errors.append("Date of birth must be a valid past date.")
        except ValueError:
            errors.append("Please enter a valid Date of Birth.")
        if gender not in {"Female", "Male", "Non-Binary", "Prefer not to say"}:
            errors.append("Please select a valid Gender option.")
        if len(password) < 8:
            errors.append("Password must be at least 8 characters long.")
        if password != confirm:
            errors.append("Password and Confirm Password do not match.")

        if errors:
            for err in errors:
                flash(err, "danger")
            return render_template("register.html", form_data=request.form), 400

        db = get_db()
        existing = db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            flash("An account with that email address already exists.", "danger")
            return render_template("register.html", form_data=request.form), 409

        now = utc_now_str()
        cur = db.execute(
            """
            INSERT INTO users (
                full_name, email, mobile_number, date_of_birth, gender,
                password_hash, theme_preference, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'light', ?, ?)
            """,
            (full_name, email, mobile, dob, gender, generate_password_hash(password), now, now),
        )
        db.commit()
        log_activity(cur.lastrowid, "Account Created", "Registered CareConnect AI patient account.")
        flash("Account created successfully! Please sign in with your credentials.", "success")
        return redirect(url_for("login"))

    return render_template("register.html", form_data={})


@app.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an existing patient."""
    if get_current_user():
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        if not validate_csrf():
            abort(400, description="Invalid CSRF token.")

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        remember = request.form.get("remember_me") == "on"

        if not EMAIL_RE.match(email) or not password:
            flash("Please enter a valid email address and password.", "danger")
            return render_template("login.html"), 400

        user = get_db().execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid email address or password.", "danger")
            return render_template("login.html"), 401

        session.clear()
        session["user_id"] = user["id"]
        session.permanent = remember
        get_csrf_token()
        log_activity(user["id"], "Signed In", "Logged into CareConnect AI portal.")
        flash(f"Welcome back, {user['full_name']}!", "success")
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/forgot-password", methods=["POST"])
def forgot_password():
    """Handle forgot password inquiries safely without revealing account existence."""
    if not validate_csrf():
        abort(400, description="Invalid CSRF token.")
    email = request.form.get("reset_email", "").strip().lower()
    if not EMAIL_RE.match(email):
        flash("Enter a valid email address to request password assistance.", "danger")
        return redirect(url_for("login"))
    flash(
        "In this local educational prototype, external email reset tokens are disabled unless SMTP "
        "is configured. If you need a new test account, please register on the Create Account page.",
        "info",
    )
    return redirect(url_for("login"))


@app.route("/logout", methods=["POST"])
def logout():
    """Sign out and clear the session."""
    if not validate_csrf():
        abort(400, description="Invalid CSRF token.")
    user = get_current_user()
    if user:
        log_activity(user["id"], "Signed Out", "Ended CareConnect AI session.")
    session.clear()
    flash("You have been safely signed out.", "info")
    return redirect(url_for("index"))


# ---------------------------------------------------------------------------
# Authenticated Patient Portal Routes
# ---------------------------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    """Personalized Patient Dashboard."""
    user = get_current_user()
    assert user is not None
    db = get_db()

    assessments = db.execute(
        "SELECT * FROM symptom_assessments WHERE user_id = ? ORDER BY id DESC LIMIT 5",
        (user["id"],),
    ).fetchall()
    activities = db.execute(
        "SELECT * FROM activity_logs WHERE user_id = ? ORDER BY id DESC LIMIT 6",
        (user["id"],),
    ).fetchall()
    alert_count = db.execute(
        "SELECT COUNT(*) AS c FROM emergency_alerts WHERE user_id = ?", (user["id"],)
    ).fetchone()["c"]
    assessment_count = db.execute(
        "SELECT COUNT(*) AS c FROM symptom_assessments WHERE user_id = ?", (user["id"],)
    ).fetchone()["c"]
    chat_count = db.execute(
        "SELECT COUNT(*) AS c FROM chat_messages WHERE user_id = ?", (user["id"],)
    ).fetchone()["c"]

    return render_template(
        "dashboard.html",
        assessments=assessments,
        activities=activities,
        stats={
            "assessments": assessment_count,
            "alerts": alert_count,
            "chats": chat_count,
            "age": calculate_age(user["date_of_birth"]),
        },
    )


@app.route("/symptom-checker", methods=["GET", "POST"])
@login_required
def symptom_checker():
    """Interactive AI Symptom Checker."""
    user = get_current_user()
    assert user is not None
    result = None

    if request.method == "POST":
        if not validate_csrf():
            abort(400, description="Invalid CSRF token.")

        patient_name = request.form.get("patient_name", "").strip() or user["full_name"]
        gender = request.form.get("gender", "").strip() or user["gender"]
        duration = request.form.get("duration", "").strip()
        severity = request.form.get("severity", "").strip()
        additional_info = request.form.get("additional_info", "").strip()

        selected_symptoms = request.form.getlist("symptoms")
        custom_symptoms = request.form.get("custom_symptoms", "").strip()
        if custom_symptoms:
            selected_symptoms.extend([s.strip() for s in custom_symptoms.split(",") if s.strip()])
        selected_symptoms = list(dict.fromkeys(selected_symptoms))

        try:
            age = int(request.form.get("age", calculate_age(user["date_of_birth"])))
        except ValueError:
            age = -1

        if age < 0 or age > 120:
            flash("Please enter a valid age between 0 and 120.", "danger")
            return render_template("symptom_checker.html", result=None, default_age=calculate_age(user["date_of_birth"])), 400
        if not selected_symptoms and not additional_info:
            flash("Please select or enter at least one symptom to analyze.", "danger")
            return render_template("symptom_checker.html", result=None, default_age=age), 400
        if not duration or severity not in {"Mild", "Moderate", "Severe", "Critical"}:
            flash("Please choose a valid symptom duration and severity level.", "danger")
            return render_template("symptom_checker.html", result=None, default_age=age), 400

        analysis = analyze_symptoms_structured(
            patient_name=patient_name,
            age=age,
            gender=gender,
            symptoms_list=selected_symptoms,
            duration=duration,
            severity=severity,
            additional_info=additional_info,
        )

        db = get_db()
        cur = db.execute(
            """
            INSERT INTO symptom_assessments (
                user_id, patient_name, age, gender, symptoms, duration, severity,
                additional_info, urgency_level, ai_mode, summary, possible_explanations,
                warning_signs, next_steps, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                patient_name[:80],
                age,
                gender,
                json.dumps(selected_symptoms),
                duration,
                severity,
                additional_info[:1000],
                analysis["urgency_level"],
                analysis["ai_mode"],
                analysis["summary"],
                json.dumps(analysis["possible_explanations"]),
                json.dumps(analysis["warning_signs"]),
                analysis["next_steps"],
                analysis["status"],
                utc_now_str(),
            ),
        )
        db.commit()
        assessment_id = cur.lastrowid
        log_activity(
            user["id"],
            f"Symptom Assessment ({analysis['urgency_level']})",
            f"Analyzed {len(selected_symptoms)} symptom(s): {', '.join(selected_symptoms[:3])}",
        )

        result = {
            "id": assessment_id,
            "symptoms": selected_symptoms,
            "duration": duration,
            "severity": severity,
            **analysis,
        }
        if analysis["urgency_level"] == "Emergency":
            flash(
                "Emergency warning signs detected! Please call 911 or visit Emergency Support immediately.",
                "danger",
            )
        else:
            flash("Symptom assessment completed and saved to your Medical History.", "success")

    return render_template(
        "symptom_checker.html",
        result=result,
        default_age=calculate_age(user["date_of_birth"]),
    )


@app.route("/assistant", methods=["GET", "POST"])
@login_required
def assistant():
    """Conversational AI Health Assistant."""
    user = get_current_user()
    assert user is not None
    db = get_db()

    if request.method == "POST":
        if not validate_csrf():
            abort(400, description="Invalid CSRF token.")

        action = request.form.get("action", "send")
        if action == "clear":
            db.execute("DELETE FROM chat_messages WHERE user_id = ?", (user["id"],))
            db.commit()
            log_activity(user["id"], "Cleared Chat", "Cleared AI Health Assistant history.")
            flash("Conversation history cleared.", "info")
            return redirect(url_for("assistant"))

        user_msg = request.form.get("message", "").strip()
        if not user_msg or len(user_msg) > 1500:
            flash("Please enter a health question between 1 and 1500 characters.", "danger")
            return redirect(url_for("assistant"))

        history_rows = db.execute(
            "SELECT * FROM chat_messages WHERE user_id = ? ORDER BY id ASC", (user["id"],)
        ).fetchall()
        reply_text, mode_label = generate_assistant_reply(user_msg, history_rows)
        now = utc_now_str()

        db.execute(
            "INSERT INTO chat_messages (user_id, sender, message, ai_mode, created_at) VALUES (?, 'user', ?, '', ?)",
            (user["id"], user_msg, now),
        )
        db.execute(
            "INSERT INTO chat_messages (user_id, sender, message, ai_mode, created_at) VALUES (?, 'assistant', ?, ?, ?)",
            (user["id"], reply_text, mode_label, now),
        )
        db.commit()
        log_activity(user["id"], "AI Assistant Chat", f"Asked: {user_msg[:80]}")
        return redirect(url_for("assistant"))

    messages = db.execute(
        "SELECT * FROM chat_messages WHERE user_id = ? ORDER BY id ASC", (user["id"],)
    ).fetchall()
    return render_template("assistant.html", messages=messages)


@app.route("/emergency", methods=["GET", "POST"])
@login_required
def emergency():
    """Emergency Support & Alert System."""
    user = get_current_user()
    assert user is not None
    db = get_db()

    if request.method == "POST":
        if not validate_csrf():
            abort(400, description="Invalid CSRF token.")

        reason = request.form.get("reason", "").strip() or "Patient requested immediate emergency assistance."
        symptoms_snapshot = request.form.get("symptoms_snapshot", "").strip() or "Emergency help button triggered"

        contact_str = (
            f"{user['emergency_contact_name']} ({user['emergency_contact_relation']}) "
            f"{user['emergency_contact_phone']}"
        ).strip()
        if not user["emergency_contact_name"] and not user["emergency_contact_phone"]:
            contact_str = "No emergency contact saved in profile yet"

        notify_status, notify_detail = dispatch_emergency_smtp(user, reason, symptoms_snapshot)
        db.execute(
            """
            INSERT INTO emergency_alerts (
                user_id, reason, symptoms_snapshot, emergency_contact,
                notification_status, notification_detail, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                reason[:400],
                symptoms_snapshot[:400],
                contact_str[:200],
                notify_status,
                notify_detail[:400],
                utc_now_str(),
            ),
        )
        db.commit()
        log_activity(user["id"], f"Emergency Alert ({notify_status})", reason[:120])

        if notify_status == "SENT":
            flash("Emergency alert logged and SMTP email notification sent to healthcare staff.", "success")
        elif notify_status == "NOT_CONFIGURED":
            flash(
                "Emergency alert saved in your records, but external staff email notification was NOT sent "
                "(SMTP is not configured). Please call 911 or your local emergency number immediately.",
                "warning",
            )
        else:
            flash(
                f"Emergency alert saved locally, but external email delivery failed ({notify_detail}). "
                "Please call 911 immediately.",
                "danger",
            )
        return redirect(url_for("emergency"))

    alerts = db.execute(
        "SELECT * FROM emergency_alerts WHERE user_id = ? ORDER BY id DESC LIMIT 10",
        (user["id"],),
    ).fetchall()
    latest_assessment = db.execute(
        "SELECT * FROM symptom_assessments WHERE user_id = ? ORDER BY id DESC LIMIT 1",
        (user["id"],),
    ).fetchone()
    return render_template("emergency.html", alerts=alerts, latest_assessment=latest_assessment)


@app.route("/history")
@login_required
def history():
    """Medical History listing all saved symptom assessments."""
    user = get_current_user()
    assert user is not None
    rows = get_db().execute(
        "SELECT * FROM symptom_assessments WHERE user_id = ? ORDER BY id DESC",
        (user["id"],),
    ).fetchall()
    parsed = []
    for r in rows:
        item = dict(r)
        try:
            item["symptoms_list"] = json.loads(r["symptoms"])
        except ValueError:
            item["symptoms_list"] = [r["symptoms"]]
        parsed.append(item)
    return render_template("history.html", assessments=parsed)


@app.route("/history/<int:assessment_id>")
@login_required
def history_detail(assessment_id: int):
    """Detailed view of a single assessment owned by the logged-in patient."""
    user = get_current_user()
    assert user is not None
    row = get_db().execute(
        "SELECT * FROM symptom_assessments WHERE id = ?", (assessment_id,)
    ).fetchone()
    if not row:
        abort(404)
    if row["user_id"] != user["id"]:
        abort(403)

    item = dict(row)
    item["symptoms_list"] = json.loads(row["symptoms"])
    item["explanations_list"] = json.loads(row["possible_explanations"])
    item["warnings_list"] = json.loads(row["warning_signs"])
    return render_template("history_detail.html", assessment=item)


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    """Patient Profile view and editor."""
    user = get_current_user()
    assert user is not None

    if request.method == "POST":
        if not validate_csrf():
            abort(400, description="Invalid CSRF token.")

        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        mobile = request.form.get("mobile_number", "").strip()
        dob = request.form.get("date_of_birth", "").strip()
        gender = request.form.get("gender", "").strip()
        ec_name = request.form.get("emergency_contact_name", "").strip()
        ec_phone = request.form.get("emergency_contact_phone", "").strip()
        ec_rel = request.form.get("emergency_contact_relation", "").strip()

        if len(full_name) < 2 or not EMAIL_RE.match(email) or not PHONE_RE.match(mobile):
            flash("Please ensure Full Name, Email, and Phone Number are valid.", "danger")
            return redirect(url_for("profile"))

        db = get_db()
        conflict = db.execute(
            "SELECT id FROM users WHERE email = ? AND id != ?", (email, user["id"])
        ).fetchone()
        if conflict:
            flash("Another account already uses that email address.", "danger")
            return redirect(url_for("profile"))

        db.execute(
            """
            UPDATE users SET
                full_name = ?, email = ?, mobile_number = ?, date_of_birth = ?, gender = ?,
                emergency_contact_name = ?, emergency_contact_phone = ?, emergency_contact_relation = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                full_name[:80],
                email[:120],
                mobile[:25],
                dob,
                gender,
                ec_name[:80],
                ec_phone[:25],
                ec_rel[:40],
                utc_now_str(),
                user["id"],
            ),
        )
        db.commit()
        log_activity(user["id"], "Profile Updated", "Updated personal & emergency contact details.")
        flash("Your profile and emergency contact details have been updated.", "success")
        return redirect(url_for("profile"))

    return render_template("profile.html")


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    """User preferences (Light/Dark mode, password update, AI/SMTP configuration view)."""
    user = get_current_user()
    assert user is not None
    db = get_db()

    if request.method == "POST":
        if not validate_csrf():
            abort(400, description="Invalid CSRF token.")
        form_type = request.form.get("form_type", "theme")
        if form_type == "theme":
            theme = "dark" if request.form.get("theme_preference") == "dark" else "light"
            db.execute(
                "UPDATE users SET theme_preference = ?, updated_at = ? WHERE id = ?",
                (theme, utc_now_str(), user["id"]),
            )
            db.commit()
            flash(f"Theme preference saved ({theme.title()} Mode).", "success")
        elif form_type == "password":
            curr_pw = request.form.get("current_password", "")
            new_pw = request.form.get("new_password", "")
            conf_pw = request.form.get("confirm_new_password", "")
            if not check_password_hash(user["password_hash"], curr_pw):
                flash("Current password is incorrect.", "danger")
            elif len(new_pw) < 8 or new_pw != conf_pw:
                flash("New password must be at least 8 characters and match confirmation.", "danger")
            else:
                db.execute(
                    "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                    (generate_password_hash(new_pw), utc_now_str(), user["id"]),
                )
                db.commit()
                log_activity(user["id"], "Password Changed", "Updated account password.")
                flash("Password updated successfully.", "success")
        return redirect(url_for("settings"))

    return render_template("settings.html")


@app.route("/api/theme", methods=["POST"])
def api_theme():
    """Persist theme toggle when logged in."""
    data = request.get_json(silent=True) or {}
    theme = "dark" if data.get("theme") == "dark" else "light"
    user = get_current_user()
    if user:
        get_db().execute(
            "UPDATE users SET theme_preference = ?, updated_at = ? WHERE id = ?",
            (theme, utc_now_str(), user["id"]),
        )
        get_db().commit()
    return jsonify({"theme": theme})


@app.route("/health")
def health():
    """Safe health check endpoint."""
    smtp_ok, _ = smtp_config_status()
    return jsonify(
        {
            "status": "ok",
            "app": "CareConnect AI",
            "ai_provider": active_ai_provider(),
            "smtp_configured": smtp_ok,
        }
    )


@app.errorhandler(403)
def handle_403(_err):
    flash("403 Forbidden: You do not have permission to view that record.", "danger")
    if get_current_user():
        return render_template("history.html", assessments=[]), 403
    return render_template("login.html"), 403


@app.errorhandler(404)
def handle_404(_err):
    flash("404 Not Found: The requested page was not found.", "warning")
    if get_current_user():
        return render_template("history.html", assessments=[]), 404
    return render_template("index.html"), 404


# Ensure database tables exist at startup
init_db()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=(_flask_env == "development"), use_reloader=False)
