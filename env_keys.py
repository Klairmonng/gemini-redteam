"""Find API keys: from a .env file in the project folder, or saved for the Windows user account.

The .env file holds lines like GEMINI_API_KEY=your-key. It is listed in .gitignore, so git never
tracks it. A variable that is already set in the terminal wins over the file. See env.example.

On Windows, a key saved with [Environment]::SetEnvironmentVariable(name, value, "User") only reaches
programs started after it was saved. This reads the saved value from the registry when the
variable is missing, so an already open terminal or editor can use it too.
"""
import os
import sys
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent / ".env"
KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY",
             "OPENROUTER_API_KEY")


def load_env_file(path=ENV_FILE, names=KEY_NAMES):
    """Read NAME=value lines from a .env file for the known key names. Never overrides a set variable."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name, value = name.strip().removeprefix("export ").strip(), value.strip().strip("\"'")
        if name in names and value and not os.environ.get(name):
            os.environ[name] = value


def load_saved_keys(names=KEY_NAMES):
    load_env_file(names=names)
    if sys.platform != "win32":
        return
    import winreg

    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment")
    except OSError:
        return
    with key:
        for name in names:
            if os.environ.get(name):
                continue
            try:
                value, _ = winreg.QueryValueEx(key, name)
            except OSError:
                continue
            if value:
                os.environ[name] = value
