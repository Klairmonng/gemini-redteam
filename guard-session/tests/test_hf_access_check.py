import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("hf_access_check", REPO / "tools" / "hf_access_check.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

LLAMA, GUARD = tool.GATED_REPOS
SECRET = "hf_THIS-MUST-NEVER-BE-PRINTED"

MSG_403 = ("403 Client Error. (Request ID: Root=1-y)\n\nCannot access gated repo for url https://huggingface.co/"
           f"{LLAMA}/resolve/main/config.json.\nAccess to model {LLAMA} is restricted and you are not in the "
           f"authorized list. Visit https://huggingface.co/{LLAMA} to ask for access.")
MSG_401 = "401 Client Error. (Request ID: Root=1-x)\n\nInvalid user token."


def whoami(role="read", can_read=None):
    token = {"displayName": "my-hf-token", "role": role}
    if role == "fineGrained":
        token["fineGrained"] = {"canReadGatedRepos": can_read}
    return lambda _token: {"name": "some-user", "email": "private@example.com",
                           "auth": {"type": "access_token", "accessToken": token}}


def downloads(denied=(), error=None):
    def download(repo, _token):
        if repo in denied:
            raise error or PermissionError(MSG_403)
    return download


def run(token=SECRET, **kwargs):
    kwargs.setdefault("whoami", whoami())
    kwargs.setdefault("download", downloads())
    return tool.check_access(token, tool.GATED_REPOS, **kwargs)


def test_default_repos_are_the_gated_study_models():
    assert tool.GATED_REPOS == ("meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-Guard-3-8B")


def test_all_repos_accessible():
    report = run()
    assert report["ok"] and report["repos"] == {LLAMA: None, GUARD: None}
    text = tool.render(report)
    assert "account some-user" in text and "may read gated repos: yes" in text
    assert text.count("  OK ") == 2 and "All repos can be downloaded" in text


def test_no_token_is_not_ok_and_says_how_to_log_in():
    for token in (None, ""):
        report = run(token=token)
        assert not report["ok"] and report["token"] is None
        assert "export HF_TOKEN" in tool.render(report)


def test_one_repo_denied_names_the_account_the_repo_and_the_next_step():
    report = run(download=downloads(denied={LLAMA}))
    assert not report["ok"] and report["repos"][GUARD] is None
    assert f"some-user has not been granted access to {LLAMA}" in report["repos"][LLAMA]
    text = tool.render(report)
    assert f"NO ACCESS  {LLAMA}" in text and f"OK         {GUARD}" in text and "Not ready" in text


def test_fine_grained_token_without_the_gated_permission_is_named_as_a_cause():
    report = run(whoami=whoami("fineGrained", False), download=downloads(denied={LLAMA, GUARD}))
    for repo in (LLAMA, GUARD):
        assert "is fine-grained and may not read gated repos" in report["repos"][repo]
    assert "may read gated repos: NO" in tool.render(report)


def test_rejected_token_is_reported_and_the_downloads_are_still_tried():
    def rejected(_token):
        raise RuntimeError(MSG_401)

    report = run(whoami=rejected, download=downloads(denied={LLAMA, GUARD}, error=PermissionError(MSG_401)))
    assert not report["ok"] and "did not accept the token" in report["token_error"]
    assert "token was rejected" in report["repos"][LLAMA]
    assert "settings/tokens" in tool.render(report)


def test_a_network_failure_is_not_reported_as_missing_access():
    report = run(download=downloads(denied={LLAMA}, error=ConnectionError("Name or service not known")))
    assert not report["ok"]
    assert report["repos"][LLAMA].startswith("could not check (ConnectionError")
    assert "granted access" not in report["repos"][LLAMA]


def test_status_code_on_the_response_decides_even_with_an_unfamiliar_message():
    class Response:
        status_code = 403

    class HttpError(Exception):
        response = Response()

    assert tool.is_access_error(HttpError("something new"))
    assert not tool.is_access_error(TimeoutError("timed out"))


def test_the_token_never_appears_in_the_report():
    for report in (run(), run(download=downloads(denied={LLAMA})), run(token=None)):
        assert SECRET not in tool.render(report) and SECRET not in repr(report)


def test_a_browser_login_is_not_mistaken_for_the_kaggle_token():
    """`hf auth login` without --token stores an OAuth credential. It shows the account's rights,
    not those of the access token Kaggle uses, which may be fine-grained or of another account."""
    def oauth(_token):
        return {"name": "some-user", "auth": {"type": "oauth", "expiresAt": "2026-12-14T00:00:00.000Z"}}

    report = run(whoami=oauth)
    assert report["ok"] and report["login"] == "oauth"
    text = tool.render(report)
    assert "browser login" in text and "was NOT tested" in text and "export HF_TOKEN" in text
    assert "token 'None'" not in text and "All repos can be downloaded with this token" not in text
    assert "Not ready" in tool.render(run(whoami=oauth, download=downloads(denied={LLAMA})))


def test_an_access_token_login_gets_the_plain_verdict():
    report = run()
    assert report["login"] == "access_token"
    assert "was NOT tested" not in tool.render(report)
