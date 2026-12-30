"""Read ``submission.yaml`` and check the repositories it names."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from kit.config import TASKS
from kit.weights import compare_shapes

REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
COMMIT = re.compile(r"[0-9a-f]{40}")


class SubmissionProblem(ValueError):
    """The file would be refused by the evaluation server."""


def read_submission(path: Path, need_commit: bool = True) -> dict[str, dict[str, dict[str, str]]]:
    """The entries of a submission file, by task and released model id."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise SubmissionProblem(f"{path} cannot be read: {error}") from None
    if not isinstance(raw, dict) or not raw:
        raise SubmissionProblem("the file lists no task")
    for task, entries in raw.items():
        if task not in TASKS:
            raise SubmissionProblem(f"there is no task {task!r}; the tasks are {', '.join(TASKS)}")
        if not isinstance(entries, dict) or not entries:
            raise SubmissionProblem(f"{task} lists no model")
        for model, entry in entries.items():
            if model not in TASKS[task]["models"]:
                raise SubmissionProblem(
                    f"{task} has no model {model!r}; its models are {', '.join(TASKS[task]['models'])}"
                )
            if not isinstance(entry, dict) or not set(entry) <= {"hf_repo", "sha"}:
                raise SubmissionProblem(f"{model} must hold hf_repo and sha, and nothing else")
            if not isinstance(entry.get("hf_repo"), str) or not REPO.fullmatch(entry["hf_repo"]):
                raise SubmissionProblem(f"{model}: hf_repo must look like owner/name")
            commit = entry.get("sha")
            if commit is None and not need_commit:
                continue
            if not isinstance(commit, str) or not COMMIT.fullmatch(commit):
                raise SubmissionProblem(
                    f"{model}: sha must be the full 40-character commit hash, in quotes. "
                    "Branch names are not accepted."
                )
    return raw


def current_commit(repo: str) -> str:
    """The newest commit of a public repository."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    try:
        return HfApi().model_info(repo, token=False).sha
    except HfHubHTTPError:
        raise SubmissionProblem(f"{repo} was not found. It must exist and be public.") from None


def check_uploaded(task: str, repo: str, commit: str) -> list[str]:
    """Problems the server would find in an uploaded repository."""
    from huggingface_hub import HfApi, parse_safetensors_file_metadata
    from huggingface_hub.errors import (
        GatedRepoError,
        HfHubHTTPError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    settings = TASKS[task]
    try:
        info = HfApi().model_info(repo, revision=commit, files_metadata=True, token=False)
    except GatedRepoError:
        return [f"{repo} is gated; it must be open to everyone"]
    except RepositoryNotFoundError:
        return [f"{repo} was not found or is private"]
    except RevisionNotFoundError:
        return [f"{repo} has no commit {commit}"]
    except HfHubHTTPError as error:
        return [f"{repo} could not be read: {error}"]

    problems: list[str] = []
    # The server counts every weight file in the repository, wherever it is.
    size = sum(s.size or 0 for s in info.siblings or [] if s.rfilename.endswith(".safetensors"))
    for name, part in settings["parts"].items():
        prefix = "" if name == "." else f"{name}/"
        files = [
            s for s in info.siblings or []
            if s.rfilename.startswith(prefix)
            and "/" not in s.rfilename[len(prefix) :]
            and s.rfilename.endswith(".safetensors")
        ]
        label = prefix or "the top folder"
        if not files:
            problems.append(f"no .safetensors file in {label}")
            continue
        shapes: dict[str, list[int]] = {}
        for file in files:
            header = parse_safetensors_file_metadata(repo, file.rfilename, revision=commit, token=False)
            shapes.update({key: list(t.shape) for key, t in header.tensors.items()})
        problems += compare_shapes(shapes, part, label)
    if size > settings["max_gib"] * 1024**3:
        problems.append(f"the weights take {size / 1024**3:.1f} GiB; the limit is {settings['max_gib']} GiB")
    return problems
