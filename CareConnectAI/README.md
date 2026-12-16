# CareConnect AI — Intelligent Patient Triage and Emergency Alert Platform

CareConnect AI is a hands-on AWS cloud healthcare triage web application built with **Python Flask**, **Amazon Bedrock**, **Amazon Lex v2**, **Amazon DynamoDB**, **Amazon EC2**, and **SMTP email alerting**.

> **Lab & Clinical Safety Disclaimer:** This project is an educational cloud architecture and triage decision-support prototype. Do not enter real Protected Health Information (PHI) or real credentials. In a real emergency, call 911 or local emergency services immediately.

---

## Repository Structure

```text
CareConnectAI/
├── templates/
│   ├── base.html              # Shared layout, navigation, and styling
│   ├── index.html             # Landing page & architecture overview
│   ├── login.html             # Patient & medical staff sign-in
│   ├── register.html          # Role-based registration (Patient / Staff)
│   ├── triage.html            # Real-time conversational symptom triage chatbot
│   ├── history.html           # Patient's paginated triage session history
│   ├── session_detail.html    # Full multi-turn transcript & NLP/Lex/Bedrock audit
│   └── staff_dashboard.html   # Medical staff alert queue, acknowledgment & NLP self-test
├── app.py                     # Complete single-file Flask backend & AWS integrations
├── requirements.txt           # Reproducible Python dependencies
├── .env.example               # Safe environment variable template
├── .gitignore                 # Excludes .env, venv, caches, and keys
└── README.md                  # This guide
```

---

## AWS Services Used

| Service | Purpose |
|---|---|
| **Amazon EC2** | Hosts the Flask + Gunicorn application behind `systemd` on Amazon Linux 2023 using an IAM Instance Profile. |
| **Amazon DynamoDB** | Serverless NoSQL persistence (`careconnect_users`, `careconnect_triage_sessions`, `careconnect_triage_messages`, `careconnect_emergency_alerts`) using on-demand capacity, GSIs, pagination, transactions, and conditional writes. |
| **Amazon Bedrock** | Generates contextual medical guidance via `bedrock-runtime` `converse` API (default: `us.amazon.nova-lite-v1:0`). Falls back cleanly to deterministic clinical guidance if unavailable. |
| **Amazon Lex v2** | Extracts conversational NLU intents (`EmergencyTriage`, `SymptomAssessment`, etc.) and slots via `lexv2-runtime` `recognize_text`. |
| **AWS IAM & VPC** | Least-privilege EC2 instance profile and security group rules restricting SSH (`22`) and lab HTTP (`8000`) to your IP. |
| **SMTP Relay** | Sends automated emergency email alerts to medical staff via `smtplib` (TLS/SSL) using either Gmail App Password or Amazon SES SMTP credentials. |

---

## Prerequisites

- AWS Account (`us-east-1` recommended)
- Python 3.11+ and Git
- Extracted contents of `CareConnectAI_Source.zip` so `app.py` and `templates/` sit directly at your repository root
- Optional: SMTP credentials (e.g., Gmail App Password or Amazon SES SMTP) for live email delivery

---

## Quick Configuration (Environment Variables)

Flask and Gunicorn **do not** automatically read `.env.example`. You must create `.env` and load it explicitly:

```bash
cp .env.example .env
chmod 600 .env
nano .env
```

Replace at minimum:
- `SECRET_KEY` (generate with `python3 -c "import secrets; print(secrets.token_hex(32))"`)
- `STAFF_REGISTRATION_CODE` (shared clinic code for staff signup, or leave unset and use `flask seed-staff`)
- `LEX_BOT_ID` and `LEX_BOT_ALIAS_ID` (from Amazon Lex v2 Console)
- `SMTP_*` values if enabling live emergency email delivery (`SMTP_ENABLED=true`)

**Important:** Never put `AWS_ACCESS_KEY_ID` or `AWS_SECRET_ACCESS_KEY` into `.env` on EC2. Attach the `CareConnectAI-EC2-Role` IAM Instance Profile to your EC2 instance instead.

---

## Local Lab Setup (Linux / macOS / Windows)

```bash
python3 -m venv venv
source venv/bin/activate          # On Windows PowerShell: .\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env              # Edit .env with your settings
```

Initialize DynamoDB tables (if not created manually in the AWS Console) and seed a Medical Staff account:

```bash
flask --app app init-db
flask --app app seed-staff
```

Run locally in development mode:

```bash
python app.py
```

Visit `http://127.0.0.1:8000` (check `/health` for safe service readiness JSON).

---

## EC2 Deployment Summary (Amazon Linux 2023 + Gunicorn + systemd)

1. Install packages on EC2:
   ```bash
   sudo dnf update -y
   sudo dnf install -y git python3.11 python3.11-pip
   ```
2. Clone your GitHub repository into `/opt/careconnect`:
   ```bash
   sudo mkdir -p /opt/careconnect
   sudo chown ec2-user:ec2-user /opt/careconnect
   git clone https://github.com/<YOUR_GITHUB_USERNAME>/CareConnectAI.git /opt/careconnect
   cd /opt/careconnect
   python3.11 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. Configure `/opt/careconnect/.env` (`chmod 600 /opt/careconnect/.env`) with `FLASK_ENV=production` and `SESSION_COOKIE_SECURE=false` for HTTP lab testing (set `true` once placed behind an HTTPS load balancer or Nginx + TLS certificate).
4. Initialize DynamoDB tables and staff account:
   ```bash
   flask --app app init-db
   flask --app app seed-staff
   ```
5. Create `/etc/systemd/system/careconnect.service`:
   ```ini
   [Unit]
   Description=CareConnect AI Gunicorn Service
   After=network.target

   [Service]
   User=ec2-user
   Group=ec2-user
   WorkingDirectory=/opt/careconnect
   Environment="PATH=/opt/careconnect/venv/bin"
   EnvironmentFile=/opt/careconnect/.env
   ExecStart=/opt/careconnect/venv/bin/gunicorn --workers 3 --bind 0.0.0.0:8000 --access-logfile - --error-logfile - app:app
   Restart=always
   RestartSec=5

   [Install]
   WantedBy=multi-user.target
   ```
6. Enable and start the service:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now careconnect
   sudo systemctl status careconnect
   ```
7. Update later after `git push`:
   ```bash
   cd /opt/careconnect
   git pull
   source venv/bin/activate
   pip install -r requirements.txt
   sudo systemctl restart careconnect
   ```

---

## Troubleshooting

- **`AccessDeniedException` on Bedrock or DynamoDB:** Verify the EC2 instance has `CareConnectAI-EC2-Role` attached and the IAM policy matches your exact table ARNs, region (`us-east-1`), and Bedrock model/inference profile ARN. If using a third-party Bedrock model (such as Anthropic Claude), ensure the IAM role has first-time `aws-marketplace:ViewSubscriptions` and `aws-marketplace:Subscribe` permissions or test once in the Bedrock Playground as an admin.
- **Gunicorn fails to start with `SECRET_KEY` RuntimeError:** When `FLASK_ENV=production`, `SECRET_KEY` must be a non-placeholder value in `/opt/careconnect/.env` and `EnvironmentFile=/opt/careconnect/.env` must be present in `careconnect.service`.
- **Browser cannot reach `http://<EC2_PUBLIC_IP>:8000`:** Verify the EC2 Security Group allows Inbound Custom TCP port `8000` from `My IP` and check logs via `sudo journalctl -u careconnect -n 100 --no-pager`.
- **SMTP shows `SKIPPED_NOT_CONFIGURED` or `FAILED`:** Check `SMTP_ENABLED=true`, replace `@example.com` placeholders, and use an App Password (Gmail) or SES SMTP credentials over port `587`.
