import os

import dotenv

from paths import ENV_FILE


def get_env(key: str) -> str:
    """Value from the environment, falling back to ai/.env."""
    value = os.environ.get(key) or dotenv.dotenv_values(ENV_FILE).get(key)
    if not value:
        raise KeyError(f"{key} is not set (environment or {ENV_FILE}, see .env.example)")
    return value


def get_env_ints(key: str, count: int) -> tuple:
    """Comma separated integers, e.g. "224,224" -> (224, 224)."""
    value = get_env(key)
    try:
        numbers = tuple(int(x) for x in value.split(","))
    except ValueError:
        numbers = ()
    if len(numbers) != count:
        raise ValueError(f"{key} must be {count} comma separated integers, got {value!r}")
    return numbers
