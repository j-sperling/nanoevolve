from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

from mvp.types import Candidate, DiffProposal, FeedbackBundle


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    command_template: str
    probe_command: str | None = None
    enabled: bool = True
    prompt_transport: str = "template"


class CommandMutationError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status: str = "runtime_error",
        response_text: str = "",
        stderr_text: str = "",
        command_template: str = "",
        provider_command_fingerprint: str = "",
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status = status
        self.response_text = response_text
        self.stderr_text = stderr_text
        self.command_template = command_template
        self.provider_command_fingerprint = provider_command_fingerprint


def _provider_command_fingerprint(provider: ProviderConfig) -> str:
    payload = {
        "command_template": provider.command_template,
        "prompt_transport": provider.prompt_transport,
    }
    return "sha256:" + hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _extract_patchset_blocks(text: str) -> str:
    lines = text.splitlines()
    blocks: list[str] = []
    current_file: str | None = None
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.startswith("FILE: "):
            current_file = line.strip()
            idx += 1
            continue
        if line != "<<<<<<< SEARCH" or current_file is None:
            idx += 1
            continue
        block_lines = [current_file, "<<<<<<< SEARCH"]
        idx += 1
        while idx < len(lines) and lines[idx] != "=======":
            block_lines.append(lines[idx])
            idx += 1
        if idx >= len(lines):
            break
        block_lines.append("=======")
        idx += 1
        while idx < len(lines) and lines[idx] != ">>>>>>> REPLACE":
            block_lines.append(lines[idx])
            idx += 1
        if idx >= len(lines):
            break
        block_lines.append(">>>>>>> REPLACE")
        blocks.append("\n".join(block_lines))
        idx += 1
    return "\n\n".join(blocks).strip()


class CommandMutator:
    """Provider-driven CLI mutator for patchset tasks."""

    def __init__(
        self,
        providers_config_path: Path,
        workspace_dir: Path | None = None,
        command_timeout_s: float | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.command_timeout_s = command_timeout_s
        raw = json.loads(providers_config_path.read_text(encoding="utf-8"))
        provider_rows = raw.get("providers", [])
        parsed_providers = [
            ProviderConfig(
                name=str(row["name"]),
                command_template=str(row["command_template"]),
                probe_command=(
                    str(row["probe_command"]) if row.get("probe_command") is not None else None
                ),
                enabled=bool(row.get("enabled", True)),
                prompt_transport=str(row.get("prompt_transport", "template")),
            )
            for row in provider_rows
            if isinstance(row, dict) and row.get("enabled", True)
        ]
        for provider in parsed_providers:
            if provider.prompt_transport not in {"template", "stdin"}:
                raise RuntimeError(
                    f"Unsupported prompt_transport for provider {provider.name}: "
                    f"{provider.prompt_transport}"
                )
        self.providers = [provider for provider in parsed_providers if self._provider_available(provider)]
        if not self.providers:
            configured = [provider.name for provider in parsed_providers]
            raise RuntimeError(
                f"No available providers found in {providers_config_path}; configured={configured}"
            )
        self._provider_index = 0

    def _provider_available(self, provider: ProviderConfig) -> bool:
        if not provider.enabled:
            return False
        if not provider.probe_command:
            return True
        result = subprocess.run(
            provider.probe_command,
            shell=True,
            capture_output=True,
            text=True,
            check=False,
            cwd=str(self.workspace_dir) if self.workspace_dir is not None else None,
        )
        return result.returncode == 0

    def _next_provider(self) -> ProviderConfig:
        provider = self.providers[self._provider_index % len(self.providers)]
        self._provider_index += 1
        return provider

    async def mutate(
        self,
        parent: Candidate,
        inspirations: list[Candidate],
        feedback: FeedbackBundle,
        prompt: str,
        *,
        prompt_path: Path | None = None,
        candidate_dir: Path | None = None,
        candidate_id: str | None = None,
    ) -> DiffProposal:
        provider = self._next_provider()
        if prompt_path is None:
            raise RuntimeError("CommandMutator requires prompt_path")

        effective_candidate_id = candidate_id or parent.id
        effective_workspace_dir = self.workspace_dir or candidate_dir or prompt_path.parent
        command_fingerprint = _provider_command_fingerprint(provider)
        if provider.prompt_transport == "stdin" and "{prompt}" in provider.command_template:
            raise CommandMutationError(
                f"{provider.name} command_template must not reference {{prompt}} when prompt_transport=stdin",
                provider=provider.name,
                command_template=provider.command_template,
                provider_command_fingerprint=command_fingerprint,
            )
        command = provider.command_template.format(
            prompt=prompt if provider.prompt_transport != "stdin" else "",
            prompt_file=str(prompt_path),
            workspace_dir=str(effective_workspace_dir),
            candidate_id=effective_candidate_id,
        )

        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(effective_workspace_dir),
            stdin=asyncio.subprocess.PIPE if provider.prompt_transport == "stdin" else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        input_bytes = prompt.encode("utf-8") if provider.prompt_transport == "stdin" else None

        async def _terminate_process_tree() -> tuple[str, str]:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=2)
            except asyncio.TimeoutError:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout_bytes, stderr_bytes = await proc.communicate()
            return (
                (stdout_bytes or b"").decode("utf-8", errors="replace").strip(),
                (stderr_bytes or b"").decode("utf-8", errors="replace").strip(),
            )

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(input_bytes), timeout=self.command_timeout_s
            )
        except asyncio.TimeoutError as exc:
            response_text, stderr_text = await _terminate_process_tree()
            raise CommandMutationError(
                f"{provider.name} command timed out after {self.command_timeout_s}s",
                provider=provider.name,
                status="timeout",
                response_text=response_text,
                stderr_text=stderr_text,
                command_template=provider.command_template,
                provider_command_fingerprint=command_fingerprint,
            ) from exc
        except asyncio.CancelledError:
            await _terminate_process_tree()
            raise

        response_text = (stdout_bytes or b"").decode("utf-8", errors="replace").strip()
        stderr_text = (stderr_bytes or b"").decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            raise CommandMutationError(
                f"{provider.name} command failed with exit code {proc.returncode}: {stderr_text}",
                provider=provider.name,
                response_text=response_text,
                stderr_text=stderr_text,
                command_template=provider.command_template,
                provider_command_fingerprint=command_fingerprint,
            )

        patchset_text = _extract_patchset_blocks(response_text)
        if not patchset_text:
            raise CommandMutationError(
                f"{provider.name} response did not contain valid CandidatePatchset blocks",
                provider=provider.name,
                response_text=response_text,
                stderr_text=stderr_text,
                command_template=provider.command_template,
                provider_command_fingerprint=command_fingerprint,
            )

        return DiffProposal(
            raw_diff=patchset_text,
            model=provider.name,
            metadata={
                "provider": provider.name,
                "command_template": provider.command_template,
                "provider_command_fingerprint": command_fingerprint,
                "prompt_transport": provider.prompt_transport,
                "response_text": response_text,
                "stderr_text": stderr_text,
                "command": command,
                "candidate_id": effective_candidate_id,
                "parent_id": parent.id,
                "inspiration_ids": [c.id for c in inspirations],
                "feedback_failure_count": len(feedback.weak_failure_reasons),
                "prompt_chars": len(prompt),
            },
        )
