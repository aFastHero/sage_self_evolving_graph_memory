"""SAGE (arXiv 2605.12061) — reproduction scaffold source package."""

# Load environment variables from a local `.env` file (see `.env.example`) so
# that OpenAILLMClient and friends pick up OPENAI_API_KEY / OPENAI_BASE_URL /
# HF_TOKEN / SAGE_DATA_ROOT without the caller exporting them by hand.
#
# Guarded import: the scaffold still runs if `python-dotenv` is not installed
# (environment variables can always be set the usual way). `load_dotenv()`
# locates `.env` by walking up from this file, so it is found regardless of the
# current working directory (repo root, `notebooks/`, ...).
try:
    from dotenv import load_dotenv as _load_dotenv

    _load_dotenv()
except ImportError:
    pass
