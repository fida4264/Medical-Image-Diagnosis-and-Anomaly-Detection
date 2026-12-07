# V3.0 Third-Party AI Service Integration (`gemini_assistant/`)

## 1. Disclosure of Third-Party AI Service

The backend includes an optional integration with **Google Gemini** via the official `google-genai` Python SDK (`gemini_assistant/client.py`). The user-facing frontend presents this capability as **Medical AI Explanation** and **Intelligent Report Generation**, without exposing provider names, API keys, or internal prompts.

## 2. Responsibilities & Restrictions

- **Responsibilities:** Plain-language explanation of PyTorch model outputs, raw vs. calibrated confidence, OOD/anomaly scores, cautious Grad-CAM interpretation, general condition education, symptoms, risk factors, complications, precautions, treatment categories, and diagnostic procedures.
- **Hard Restrictions:** Gemini NEVER overrides model predictions, alters numerical scores, invents measurements/lesion locations/patient history/references, prescribes medication, or recommends surgery.

## 3. Security, Privacy & Resilience

- Configured via environment variables (`GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_TIMEOUT_SECONDS`, `GEMINI_MAX_RETRIES`) in `.env` (template in `.env.example`). API keys are redacted from all error strings/logs and never exposed via API or UI.
- **Data Minimization:** Only de-identified structured technical assessment JSON is transmitted; raw image pixels and patient identifiers (`patient_id`, `patient_name`, `dob`) are stripped.
- **Resilience & Validation:** Implements configurable timeout, exponential-backoff retry on `429`/`503`/timeouts, JSON schema parsing, prohibited-phrase sanitization (`response_validator.py`), fabricated-number detection, and **graceful deterministic fallback** (`MedicalExplanationEngine._build_deterministic_sections`) when `GEMINI_API_KEY` is absent or the service is unavailable.
