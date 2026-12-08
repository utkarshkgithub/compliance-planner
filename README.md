# Compliance Planner

SEBI/NSE algorithmic trading compliance planner.

## Quick Setup

1. Create and activate the virtual environment:
   ```bash
   python3 -m venv --system-site-packages .venv
   source .venv/bin/activate
   pip install --no-build-isolation --no-deps -e .
   ```

2. Configure environment and models:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys and DOCUMENTS_DIR
   # Edit config/models.yaml with your OpenAI-compatible / Anthropic endpoints
   ```

3. Run the smoke test and dev server:
   ```bash
   python -m pytest
   python -m uvicorn compliance_planner.app:app --reload
   ```
