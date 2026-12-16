# CareConnect AI — AI-Powered Smart Healthcare & Patient Triage Platform

A complete, responsive Flask + SQLite healthcare web application featuring a Neumorphism + Glassmorphism UI, Light/Dark mode, patient registration & authentication, personalized Patient Dashboard, AI Symptom Checker (with transparent Demo Mode when external LLM APIs are unconfigured), AI Health Assistant chat, Emergency Alert System, Medical History, and Patient Profile management.

> **Educational & Clinical Safety Notice:** CareConnect AI is an educational prototype and does not provide medical diagnoses. In any real medical emergency, call **911** or local emergency services immediately.

---

## Project Structure

- `app.py` — Flask backend, SQLite schema/queries, authentication, CSRF protection, AI/Demo triage engine, and routes
- `templates/` — Jinja2 HTML templates (`index.html`, `login.html`, `register.html`, `dashboard.html`, `symptom_checker.html`, `assistant.html`, `emergency.html`, `history.html`, `history_detail.html`, `profile.html`, `settings.html`)
- `static/css/style.css` — Neumorphism + Glassmorphism stylesheet with Light & Dark theme support
- `static/js/main.js` — Theme persistence, password visibility toggle, and responsive mobile menus
- `requirements.txt` — Python dependencies
- `.env.example` — Environment configuration template
- *(Existing AWS deliverable artifacts in `CareConnectAI/`, `CareConnectAI_Source.zip`, and `CareConnectAI_Project_Guide.pdf` are preserved separately.)*

---

## Running Locally

### 1. Create and Activate Virtual Environment

**Windows PowerShell:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment (Optional)

```powershell
Copy-Item .env.example .env
```

- By default, CareConnect AI runs out-of-the-box in **Demo Mode (Rule-Based Clinical Engine)** with local SQLite (`careconnect.db`).
- To enable external AI responses, add `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env`.
- To enable external emergency email alerts, set `SMTP_ENABLED=true` and configure `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_SENDER`, and `EMERGENCY_NOTIFY_EMAILS` in `.env`.

### 3. Run the Website

```powershell
python app.py
```

Open **`http://127.0.0.1:5000`** in your browser.
