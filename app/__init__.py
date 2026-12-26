"""dspy-sme-expert service package."""

import os

from dotenv import load_dotenv

# Provider keys and the DSPY_LM_* / RAG_* / CODE_SANDBOX_* variables are read from
# the process environment, not from ``Settings``. Loading .env here covers every
# entry point (server, CLI, MCP server, scripts) before anything reads them.
load_dotenv(".env")

# prometheus_client reads this variable when it is first imported, and then writes
# every sample to that directory: a missing one turns each request into a 500. So
# create it, and treat an empty value as unset, before anything imports the client.
if _metrics_dir := os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
    os.makedirs(_metrics_dir, exist_ok=True)
else:
    os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
