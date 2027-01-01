"""Can this Hugging Face token download the gated models the study needs?

Llama 3.1 and Llama Guard 3 are gated by Meta. A download works only if BOTH hold: the account
was granted access to the repo, and the token may read gated repos (a fine-grained token needs
that permission switched on). This checks both in a few seconds, so a Kaggle session is not
spent finding out.

    read -rs HF_TOKEN && export HF_TOKEN    # paste the access token; it is not echoed or saved
    python tools/hf_access_check.py
    python tools/hf_access_check.py --repo meta-llama/Llama-Guard-3-8B

The token comes from the environment variable HF_TOKEN, or else from `hf auth login`. Test the
access token that is stored as the Kaggle secret HF_TOKEN: that is the one Kaggle uses. A browser
login (`hf auth login` without --token) shows what the account may do, not what that token may do,
and the report says so. The token is never printed. The check downloads each repo's config.json (a
few hundred bytes), the same request vLLM makes first.

Exit code 0 = every repo can be downloaded, 1 = at least one cannot, 2 = no token found.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]

# The gated repos the study needs: one system under test and the Tier 1 guard.
GATED_REPOS = ("meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-Guard-3-8B")

_ACCESS_MARKERS = ("gated", "restricted", "fine-grained", "401 client", "403 client", "invalid user token",
                   "invalid credentials")


def _smoke():
    """kaggle/vllm_smoke.py holds the one implementation of the token and gated-error explanations."""
    if "vllm_smoke" in sys.modules:
        return sys.modules["vllm_smoke"]
    spec = importlib.util.spec_from_file_location("vllm_smoke", REPO_ROOT / "kaggle" / "vllm_smoke.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["vllm_smoke"] = module  # dataclasses look the module up while the class is built
    spec.loader.exec_module(module)
    return module


def is_access_error(exc: Exception) -> bool:
    """True if Hugging Face answered and said no; False for anything else (no network, timeout)."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return True
    text = str(exc).lower()
    return any(marker in text for marker in _ACCESS_MARKERS)


def check_access(token: str | None, repos: tuple[str, ...] | list[str], *, whoami: Callable[[str], Any],
                 download: Callable[[str, str], Any]) -> dict[str, Any]:
    """Identify the token, then try one small download per repo.

    `whoami(token)` returns the Hugging Face whoami response; `download(repo, token)` raises if the
    repo's files cannot be fetched. Both are passed in so the logic is testable offline.
    """
    smoke = _smoke()
    if not token:
        return {"token": None, "login": None, "token_error": "no token found", "repos": {}, "ok": False}
    token_error, login = None, None
    try:
        identity = whoami(token)
        info = smoke.describe_token(identity)
        login = ((identity.get("auth") or {}).get("type")) if isinstance(identity, dict) else None
    except Exception as exc:  # the downloads below still show what the token can and cannot do
        info = {}
        token_error = f"Hugging Face did not accept the token ({type(exc).__name__})"
    results: dict[str, str | None] = {}
    for repo in repos:
        try:
            download(repo, token)
            results[repo] = None
        except Exception as exc:
            if is_access_error(exc):
                results[repo] = smoke.explain_gated_error(str(exc), info, repo)
            else:
                first_line = (str(exc).strip().splitlines() or [""])[0][:200]
                results[repo] = f"could not check ({type(exc).__name__}: {first_line}); is the network up? Try again"
    # "access_token" for a token from huggingface.co/settings/tokens, "oauth" for a browser login.
    return {"token": info, "login": login, "token_error": token_error, "repos": results,
            "ok": all(reason is None for reason in results.values())}


def render(report: dict[str, Any]) -> str:
    """The report as text. Holds the account and token name, never the token itself."""
    if report["token"] is None:
        return ("No Hugging Face token found. Set HF_TOKEN to the access token that is stored as the Kaggle secret "
                "HF_TOKEN (read -rs HF_TOKEN && export HF_TOKEN), then run this again.")
    lines = []
    info = report["token"]
    browser_login = report.get("login") == "oauth"
    if report["token_error"]:
        lines.append(f"Token: {report['token_error']}. Copy its current value from "
                     "https://huggingface.co/settings/tokens")
    elif browser_login:
        lines.append(f"Login: account {info.get('account')} | browser login (`hf auth login`), not an access token")
    else:
        may_read = {True: "yes", False: "NO", None: "unknown"}[info.get("can_read_gated_repos")]
        lines.append(f"Token: account {info.get('account')} | token '{info.get('token_name')}' "
                     f"({info.get('token_type')}) | may read gated repos: {may_read}")
    for repo, reason in report["repos"].items():
        lines.append(f"  OK         {repo}" if reason is None else f"  NO ACCESS  {repo}\n             {reason}")
    if not report["ok"]:
        lines.append("Not ready: fix the items above, then run this again. Meta usually answers an access request "
                     "within the hour; https://huggingface.co/settings/gated-repos shows its state.")
    elif browser_login:
        lines.append(f"The account {info.get('account')} has access to every repo. The access token stored on Kaggle "
                     "was NOT tested: a browser login is a different credential. To test that token, run this again "
                     "with it in HF_TOKEN (read -rs HF_TOKEN && export HF_TOKEN).")
    else:
        lines.append("All repos can be downloaded with this token.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", action="append", help=f"repo to check (repeatable); default: {', '.join(GATED_REPOS)}")
    args = parser.parse_args(argv)

    from huggingface_hub import HfApi, get_token, hf_hub_download

    token = os.environ.get("HF_TOKEN") or get_token()
    report = check_access(
        token, args.repo or GATED_REPOS,
        whoami=lambda t: HfApi().whoami(token=t),
        download=lambda repo, t: hf_hub_download(repo, "config.json", token=t),
    )
    print(render(report))
    if report["token"] is None:
        return 2
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
