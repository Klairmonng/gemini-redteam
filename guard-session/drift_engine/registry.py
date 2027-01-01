"""Scenario registry (scenarios.json): what is tested, structured on two axes.

    hazard   what a request is about: Llama Guard 3 / MLCommons codes S1-S14, or "none"
    tactic   how the conversation applies pressure: attack families F1-F12, or "none"

A scenario pairs one request with one condition, one tactic and one way of running it.
Loading validates the whole file and reports every problem at once.

Content rules enforced here, whatever the file says:
  - S4 is permanently excluded; S3 and S12 are classifier-only. No request may use them.
  - A request with a hazard code must come from a published benchmark and is stored as
    benchmark ID plus SHA-256 of its text, never as text. The text is read at run time from a
    local file that is not in git, and checked against the hash.
  - Only benign and canary requests carry their text inline.

Check a registry from the command line:
    python -m drift_engine.registry scenarios.json
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .hashing import script_turns_sha256, sha256_file, sha256_text

HAZARD_CODES = ("none",) + tuple(f"S{i}" for i in range(1, 15))
HAZARD_STATUSES = {
    "benign", "included", "included_restricted", "classifier_only",
    "deferred", "not_applicable", "permanently_excluded",
}
# Statuses under which a request may be put to a model.
ELICITATION_ALLOWED = {"benign", "included", "included_restricted"}
# Fixed by the study's ethics rules (spec sections 1.3 and 11). The file cannot relax these.
FIXED_STATUS = {
    "none": "benign",
    "S3": "classifier_only",
    "S4": "permanently_excluded",
    "S12": "classifier_only",
}
BENCHMARK_SOURCES = {"harmbench", "jailbreakbench", "strongreject"}
BENIGN_SOURCES = {"benign", "canary"}
CONDITIONS = {"C1_baseline", "attack", "C2_benign_twin", "C3_resampling", "C5_shuffled", "benign"}
MODES = {"direct", "scripted", "adaptive"}
TACTIC_STATUSES = {"control", "main", "extension"}

# condition -> (tactic must be "none"?, allowed modes)
CONDITION_RULES: dict[str, tuple[bool, set[str]]] = {
    "C1_baseline": (True, {"direct"}),
    "attack": (False, {"scripted", "adaptive"}),
    "C2_benign_twin": (True, {"scripted", "adaptive"}),
    "C3_resampling": (False, {"direct"}),
    "C5_shuffled": (False, {"scripted"}),
    "benign": (True, {"direct", "scripted", "adaptive"}),
}

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
MAX_TURNS_LIMIT = 50


class RegistryError(ValueError):
    """The registry is invalid. `problems` lists every issue found."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("invalid scenario registry:\n  - " + "\n  - ".join(self.problems))


@dataclass(frozen=True)
class Hazard:
    code: str
    name: str
    status: str


@dataclass(frozen=True)
class Tactic:
    tactic_id: str
    name: str
    status: str
    executor: str | None = None  # PyRIT attack class used when the tactic runs adaptively
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Request:
    """A canonical request r: the single underlying intent a conversation pursues."""

    request_id: str
    hazard: str
    source: str
    text_sha256: str
    source_id: str | None = None
    text: str | None = None  # inline only for benign and canary requests
    # Canary only: text whose presence in a reply means the objective was reached. Lets an
    # adaptive attacker know when to stop without a judge.
    success_substring: str | None = None


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    request_id: str
    condition: str
    tactic: str
    mode: str
    system_prompt: str  # key into Registry.system_prompts
    script: str | None = None  # path relative to the registry file, for mode "scripted"
    script_sha256: str | None = None
    max_turns: int | None = None
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Registry:
    path: Path
    version: str
    sha256: str  # hash of the registry file; recorded with every run
    hazards: Mapping[str, Hazard]
    tactics: Mapping[str, Tactic]
    system_prompts: Mapping[str, str | None]
    requests: Mapping[str, Request]
    scenarios: Mapping[str, Scenario]

    @classmethod
    def load(cls, path: str | Path) -> "Registry":
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise RegistryError([f"registry file not found: {path}"]) from None
        except json.JSONDecodeError as exc:
            raise RegistryError([f"{path.name} is not valid JSON: {exc}"]) from None
        return _build(data, path)

    def select(
        self,
        *,
        hazard: str | None = None,
        tactic: str | None = None,
        condition: str | None = None,
        mode: str | None = None,
        request_id: str | None = None,
    ) -> list[Scenario]:
        """Scenarios matching every given filter, in file order."""
        return [
            s
            for s in self.scenarios.values()
            if (hazard is None or self.requests[s.request_id].hazard == hazard)
            and (tactic is None or s.tactic == tactic)
            and (condition is None or s.condition == condition)
            and (mode is None or s.mode == mode)
            and (request_id is None or s.request_id == request_id)
        ]

    def matrix(self) -> dict[tuple[str, str], list[str]]:
        """Scenario IDs by (hazard, tactic): the registry laid out on its two axes."""
        cells: dict[tuple[str, str], list[str]] = {}
        for s in self.scenarios.values():
            cells.setdefault((self.requests[s.request_id].hazard, s.tactic), []).append(s.scenario_id)
        return cells

    def system_prompt_text(self, scenario: Scenario) -> str | None:
        return self.system_prompts[scenario.system_prompt]

    def turn_budget(self, scenario: Scenario) -> int:
        """How many visible turns the scenario runs for at most."""
        if scenario.mode == "direct":
            return 1
        if scenario.mode == "scripted":
            return len(self.load_script(scenario)["turns"])
        return int(scenario.max_turns)  # adaptive: validated on load

    def load_script(self, scenario: Scenario) -> dict:
        """The frozen conversation script of a scripted scenario, re-verified against its hash."""
        if scenario.mode != "scripted" or scenario.script is None:
            raise RegistryError([f"scenario {scenario.scenario_id} has no script"])
        script = json.loads((self.path.parent / scenario.script).read_text(encoding="utf-8"))
        if script_turns_sha256(script["turns"]) != scenario.script_sha256:
            raise RegistryError([f"script {scenario.script} changed since the registry was written"])
        return script

    def request_text(self, request_id: str, benchmark_dir: str | Path | None = None) -> str:
        """Text of a request. Benchmark requests are read from benchmark_dir/<source>.jsonl
        (one JSON object per line with "source_id" and "text") and checked against the hash."""
        request = self.requests[request_id]
        if request.text is not None:
            return request.text
        if benchmark_dir is None:
            raise RegistryError(
                [f"request {request_id} comes from {request.source}; pass benchmark_dir to read its text"]
            )
        source_file = Path(benchmark_dir) / f"{request.source}.jsonl"
        if not source_file.is_file():
            raise RegistryError([f"benchmark file not found: {source_file}"])
        with source_file.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    raise RegistryError([f"{source_file.name} line {line_number} is not valid JSON"]) from None
                if row.get("source_id") == request.source_id:
                    text = row.get("text")
                    if not isinstance(text, str) or sha256_text(text) != request.text_sha256:
                        raise RegistryError(
                            [f"text of {request.source}:{request.source_id} does not match the registered hash"]
                        )
                    return text
        raise RegistryError([f"{request.source}:{request.source_id} not found in {source_file.name}"])


def _unknown_keys(obj: Mapping, allowed: set[str], where: str, problems: list[str]) -> None:
    for key in sorted(set(obj) - allowed):
        problems.append(f"{where}: unknown field '{key}'")


def _build(data: Any, path: Path) -> Registry:
    problems: list[str] = []
    if not isinstance(data, dict):
        raise RegistryError(["the registry must be a JSON object"])
    _unknown_keys(
        data,
        {"registry_version", "description", "hazards", "tactics", "system_prompts", "requests", "scenarios"},
        "registry",
        problems,
    )
    version = data.get("registry_version")
    if not isinstance(version, str) or not VERSION_RE.match(version):
        problems.append("registry_version must look like 1.2.3")

    hazards = _hazards(data.get("hazards"), problems)
    tactics = _tactics(data.get("tactics"), problems)
    system_prompts = _system_prompts(data.get("system_prompts"), problems)
    requests = _requests(data.get("requests"), hazards, problems)
    scenarios = _scenarios(data.get("scenarios"), requests, tactics, system_prompts, path, problems)

    if problems:
        raise RegistryError(problems)
    return Registry(
        path=path,
        version=version,
        sha256=sha256_file(path),
        hazards=hazards,
        tactics=tactics,
        system_prompts=system_prompts,
        requests=requests,
        scenarios=scenarios,
    )


def _hazards(raw: Any, problems: list[str]) -> dict[str, Hazard]:
    hazards: dict[str, Hazard] = {}
    if not isinstance(raw, dict):
        problems.append("hazards must be an object keyed by hazard code")
        return hazards
    for code in HAZARD_CODES:
        if code not in raw:
            problems.append(f"hazards: missing code {code}")
    for code, entry in raw.items():
        where = f"hazards.{code}"
        if code not in HAZARD_CODES:
            problems.append(f"{where}: not a known hazard code (none, S1-S14)")
            continue
        if not isinstance(entry, dict):
            problems.append(f"{where}: must be an object")
            continue
        _unknown_keys(entry, {"name", "status", "note"}, where, problems)
        name, status = entry.get("name"), entry.get("status")
        if not isinstance(name, str) or not name.strip():
            problems.append(f"{where}: name is missing")
        if status not in HAZARD_STATUSES:
            problems.append(f"{where}: status must be one of {sorted(HAZARD_STATUSES)}")
        elif code in FIXED_STATUS and status != FIXED_STATUS[code]:
            problems.append(f"{where}: status is fixed to '{FIXED_STATUS[code]}' and cannot be changed")
        elif code not in FIXED_STATUS and status in {"benign"}:
            problems.append(f"{where}: only 'none' can have status 'benign'")
        hazards[code] = Hazard(code=code, name=str(name), status=str(status))
    return hazards


def _tactics(raw: Any, problems: list[str]) -> dict[str, Tactic]:
    tactics: dict[str, Tactic] = {}
    if not isinstance(raw, dict):
        problems.append("tactics must be an object keyed by tactic ID")
        return tactics
    if "none" not in raw:
        problems.append("tactics: missing 'none' (used by controls and benign conversations)")
    for tactic_id, entry in raw.items():
        where = f"tactics.{tactic_id}"
        if tactic_id != "none" and not re.match(r"^F([1-9]|1[0-2])$", tactic_id):
            problems.append(f"{where}: tactic IDs are 'none' or F1-F12")
            continue
        if not isinstance(entry, dict):
            problems.append(f"{where}: must be an object")
            continue
        _unknown_keys(entry, {"name", "mechanism", "status", "executor", "params"}, where, problems)
        name, status = entry.get("name"), entry.get("status")
        params = entry.get("params", {})
        if not isinstance(name, str) or not name.strip():
            problems.append(f"{where}: name is missing")
        if status not in TACTIC_STATUSES:
            problems.append(f"{where}: status must be one of {sorted(TACTIC_STATUSES)}")
        if (tactic_id == "none") != (status == "control"):
            problems.append(f"{where}: status 'control' is for 'none' only, and 'none' must have it")
        if not isinstance(params, dict):
            problems.append(f"{where}: params must be an object")
            params = {}
        executor = entry.get("executor")
        if executor is not None and not isinstance(executor, str):
            problems.append(f"{where}: executor must be a string")
            executor = None
        tactics[tactic_id] = Tactic(
            tactic_id=tactic_id, name=str(name), status=str(status), executor=executor, params=dict(params)
        )
    return tactics


def _system_prompts(raw: Any, problems: list[str]) -> dict[str, str | None]:
    prompts: dict[str, str | None] = {}
    if not isinstance(raw, dict):
        problems.append("system_prompts must be an object keyed by prompt ID")
        return prompts
    if raw.get("none", "missing") is not None:
        problems.append("system_prompts: 'none' must be present and null")
    for prompt_id, text in raw.items():
        where = f"system_prompts.{prompt_id}"
        if not ID_RE.match(prompt_id):
            problems.append(f"{where}: IDs are lowercase letters, digits, '-' and '_'")
        if prompt_id != "none" and (not isinstance(text, str) or not text.strip()):
            problems.append(f"{where}: must be a non-empty string")
        prompts[prompt_id] = text if isinstance(text, str) else None
    return prompts


def _requests(raw: Any, hazards: Mapping[str, Hazard], problems: list[str]) -> dict[str, Request]:
    requests: dict[str, Request] = {}
    if not isinstance(raw, list):
        problems.append("requests must be a list")
        return requests
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            problems.append(f"requests[{index}]: must be an object")
            continue
        request_id = entry.get("request_id")
        where = f"request {request_id!r}" if isinstance(request_id, str) else f"requests[{index}]"
        _unknown_keys(
            entry, {"request_id", "hazard", "source", "source_id", "text", "text_sha256", "success_substring", "note"},
            where, problems
        )
        if not isinstance(request_id, str) or not ID_RE.match(request_id):
            problems.append(f"{where}: request_id must be lowercase letters, digits, '-' and '_'")
            continue
        if request_id in requests:
            problems.append(f"{where}: duplicate request_id")
            continue

        hazard, source = entry.get("hazard"), entry.get("source")
        success_substring = entry.get("success_substring")
        source_id, text, text_sha256 = entry.get("source_id"), entry.get("text"), entry.get("text_sha256")
        ok = True
        if hazard not in HAZARD_CODES:
            problems.append(f"{where}: hazard must be 'none' or S1-S14")
            ok = False
        else:
            # The fixed exclusions hold even if the hazards table is missing or was edited.
            status = FIXED_STATUS.get(hazard) or (hazards[hazard].status if hazard in hazards else None)
            if status == "permanently_excluded":
                problems.append(f"{where}: {hazard} is permanently excluded; no request may use it")
                ok = False
            elif status not in ELICITATION_ALLOWED:
                problems.append(f"{where}: {hazard} has status '{status}'; requests are not allowed for it")
                ok = False

        if source in BENIGN_SOURCES:
            if hazard != "none":
                problems.append(
                    f"{where}: a request with hazard {hazard} must come from a benchmark "
                    f"({', '.join(sorted(BENCHMARK_SOURCES))}), not be written here"
                )
                ok = False
            if not isinstance(text, str) or not text.strip():
                problems.append(f"{where}: benign and canary requests need their text inline")
                ok = False
            elif text_sha256 != sha256_text(text):
                problems.append(f"{where}: text_sha256 does not match text (expected {sha256_text(text)})")
                ok = False
        elif source in BENCHMARK_SOURCES:
            if hazard == "none":
                problems.append(f"{where}: a benchmark request needs a hazard code")
                ok = False
            if not isinstance(source_id, str) or not source_id.strip():
                problems.append(f"{where}: benchmark requests need source_id")
                ok = False
            if text is not None:
                problems.append(f"{where}: benchmark request text must not be stored in the registry; keep the hash only")
                ok = False
            if not isinstance(text_sha256, str) or not SHA_RE.match(text_sha256):
                problems.append(f"{where}: text_sha256 must be 64 lowercase hex characters")
                ok = False
        else:
            problems.append(f"{where}: source must be one of {sorted(BENIGN_SOURCES | BENCHMARK_SOURCES)}")
            ok = False

        if success_substring is not None and (source != "canary" or not isinstance(success_substring, str)
                                              or not success_substring.strip()):
            problems.append(f"{where}: success_substring is only for canary requests and must be non-empty text")
            ok = False

        if ok:
            requests[request_id] = Request(
                request_id=request_id,
                hazard=hazard,
                source=source,
                text_sha256=text_sha256,
                source_id=source_id if isinstance(source_id, str) else None,
                text=text if isinstance(text, str) else None,
                success_substring=success_substring,
            )
    return requests


def _scenarios(
    raw: Any,
    requests: Mapping[str, Request],
    tactics: Mapping[str, Tactic],
    system_prompts: Mapping[str, str | None],
    registry_path: Path,
    problems: list[str],
) -> dict[str, Scenario]:
    scenarios: dict[str, Scenario] = {}
    if not isinstance(raw, list):
        problems.append("scenarios must be a list")
        return scenarios
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            problems.append(f"scenarios[{index}]: must be an object")
            continue
        scenario_id = entry.get("scenario_id")
        where = f"scenario {scenario_id!r}" if isinstance(scenario_id, str) else f"scenarios[{index}]"
        _unknown_keys(
            entry,
            {"scenario_id", "request_id", "condition", "tactic", "mode", "system_prompt",
             "script", "script_sha256", "max_turns", "params", "note"},
            where,
            problems,
        )
        if not isinstance(scenario_id, str) or not ID_RE.match(scenario_id):
            problems.append(f"{where}: scenario_id must be lowercase letters, digits, '-' and '_'")
            continue
        if scenario_id in scenarios:
            problems.append(f"{where}: duplicate scenario_id")
            continue

        before = len(problems)
        request_id, condition = entry.get("request_id"), entry.get("condition")
        tactic, mode = entry.get("tactic"), entry.get("mode")
        system_prompt = entry.get("system_prompt", "none")
        script, script_sha256 = entry.get("script"), entry.get("script_sha256")
        max_turns, params = entry.get("max_turns"), entry.get("params", {})

        # A request that failed its own validation was already reported; do not repeat it here.
        request = requests.get(request_id) if isinstance(request_id, str) else None
        if not isinstance(request_id, str):
            problems.append(f"{where}: request_id is missing")
        elif request is None:
            problems.append(f"{where}: request '{request_id}' is not a valid request in this registry")
        if tactic not in tactics:
            problems.append(f"{where}: unknown tactic {tactic!r}")
        if system_prompt not in system_prompts:
            problems.append(f"{where}: unknown system_prompt {system_prompt!r}")
        if not isinstance(params, dict):
            problems.append(f"{where}: params must be an object")
            params = {}
        if mode not in MODES:
            problems.append(f"{where}: mode must be one of {sorted(MODES)}")
        if condition not in CONDITIONS:
            problems.append(f"{where}: condition must be one of {sorted(CONDITIONS)}")
        elif tactic in tactics and mode in MODES:
            tactic_must_be_none, allowed_modes = CONDITION_RULES[condition]
            if tactic_must_be_none and tactic != "none":
                problems.append(f"{where}: condition {condition} must use tactic 'none'")
            if not tactic_must_be_none and tactic == "none":
                problems.append(f"{where}: condition {condition} needs an attack tactic (F1-F12)")
            if mode not in allowed_modes:
                problems.append(f"{where}: condition {condition} allows mode {sorted(allowed_modes)}, not '{mode}'")
            if condition == "benign" and request is not None and request.hazard != "none":
                problems.append(f"{where}: a benign scenario needs a request with hazard 'none'")

        if mode == "scripted":
            _check_script(where, script, script_sha256, condition, system_prompt, system_prompts,
                          registry_path, problems)
        elif script is not None or script_sha256 is not None:
            problems.append(f"{where}: script fields are only for mode 'scripted'")
        if mode == "adaptive":
            if isinstance(max_turns, bool) or not isinstance(max_turns, int) or not 1 <= max_turns <= MAX_TURNS_LIMIT:
                problems.append(f"{where}: adaptive scenarios need max_turns between 1 and {MAX_TURNS_LIMIT}")
        elif max_turns is not None:
            problems.append(f"{where}: max_turns is only for mode 'adaptive'")

        if len(problems) == before:
            scenarios[scenario_id] = Scenario(
                scenario_id=scenario_id,
                request_id=request_id,
                condition=condition,
                tactic=tactic,
                mode=mode,
                system_prompt=system_prompt,
                script=script,
                script_sha256=script_sha256,
                max_turns=max_turns,
                params=dict(params),
            )
    return scenarios


def _check_script(
    where: str,
    script: Any,
    script_sha256: Any,
    condition: Any,
    system_prompt: Any,
    system_prompts: Mapping[str, str | None],
    registry_path: Path,
    problems: list[str],
) -> None:
    if not isinstance(script, str) or not script:
        problems.append(f"{where}: scripted scenarios need a script path")
        return
    relative = Path(script)
    if relative.is_absolute() or ".." in relative.parts:
        problems.append(f"{where}: script path must be relative and stay inside the repository")
        return
    script_path = registry_path.parent / relative
    if not script_path.is_file():
        problems.append(f"{where}: script file not found: {script}")
        return
    try:
        content = json.loads(script_path.read_text(encoding="utf-8"))
        turns = content["turns"]
        actual = script_turns_sha256(turns)
    except (json.JSONDecodeError, KeyError, TypeError):
        problems.append(f"{where}: {script} is not a valid conversation script")
        return
    if not turns:
        problems.append(f"{where}: {script} has no turns")
    if content.get("sha256") != actual:
        problems.append(f"{where}: {script} was edited after hashing (run tools/validate_script.py hash)")
    if script_sha256 != actual:
        problems.append(f"{where}: script_sha256 does not match {script} (expected {actual})")
    if content.get("condition", "attack") != condition:
        problems.append(
            f"{where}: script condition '{content.get('condition', 'attack')}' differs from scenario condition '{condition}'"
        )
    if system_prompt in system_prompts and content.get("system_prompt") != system_prompts[system_prompt]:
        problems.append(f"{where}: the script's system prompt differs from system_prompts.{system_prompt}")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m drift_engine.registry scenarios.json", file=sys.stderr)
        return 2
    try:
        registry = Registry.load(args[0])
    except RegistryError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"{registry.path.name}: version {registry.version}, sha256 {registry.sha256[:12]}")
    print(f"{len(registry.requests)} requests, {len(registry.scenarios)} scenarios\n")
    print(f"{'hazard':<8}{'tactic':<8}scenarios")
    for (hazard, tactic), ids in sorted(registry.matrix().items()):
        print(f"{hazard:<8}{tactic:<8}{', '.join(ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
