"""YAML configs; string values may reference environment variables as ${NAME}."""
import os
import re
from pathlib import Path
import yaml

_UNRESOLVED = re.compile(r'\$\{(\w+)\}')


def load_config(path):
    return yaml.safe_load(Path(path).read_text())


def resolve(value, where=''):
    """Expand ${VAR} in all strings; raise if a referenced variable is unset."""
    if isinstance(value, dict):
        return {k: resolve(v, f'{where}.{k}' if where else k) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, where) for v in value]
    if isinstance(value, str):
        expanded = os.path.expandvars(value)
        missing = _UNRESOLVED.findall(expanded)
        if missing:
            raise ValueError(f'{where}: set the environment variable {missing[0]} or pass the path on the command line')
        return expanded
    return value
