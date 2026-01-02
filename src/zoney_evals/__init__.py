"""Zoney Evals - Local evaluation harness for Hugging Face models."""

import typing
from dotenv import load_dotenv

# Monkey patch for Python 3.14 compatibility with Pydantic
# Pydantic 2.12.5 calls typing._eval_type with prefer_fwd_module=True,
# but Python 3.14's typing module doesn't support this argument
if hasattr(typing, "_eval_type"):
    _original_eval_type = typing._eval_type
    
    def _patched_eval_type(value, globalns=None, localns=None, type_params=None, prefer_fwd_module=None, **kwargs):
        # Python 3.14 doesn't support prefer_fwd_module, so we ignore it
        return _original_eval_type(value, globalns, localns, type_params, **kwargs)
    
    typing._eval_type = _patched_eval_type

# Load environment variables from .env file
load_dotenv()
