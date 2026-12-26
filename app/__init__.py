"""dspy-sme-expert service package."""

import os

# prometheus_client reads this variable when it is first imported, and then writes
# every sample to that directory: a missing one turns each request into a 500. So
# create it, and treat an empty value as unset, before anything imports the client.
if _metrics_dir := os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
    os.makedirs(_metrics_dir, exist_ok=True)
else:
    os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
