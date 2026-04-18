"""
Generic evaluator that runs an external command and reads JSON metrics.

This replaces the hardcoded A*/BinPack evaluator for external targets.
It also wraps the existing builtin evaluators so the controller doesn't
need to know which type is in use.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from mvp.task_config import TaskConfig
from mvp.types import EvaluationResult, StageResult


class GenericEvaluator:
    """Evaluate a candidate using the method specified in task.json."""

    def __init__(self, task_config: TaskConfig, task_dir: Path) -> None:
        self.task_config = task_config
        self.task_dir = task_dir

        # Lazily load builtin evaluator only if needed
        self._builtin = None
        if task_config.eval_mode.startswith("builtin_"):
            from mvp.evaluator import Evaluator
            self._builtin = Evaluator()

    def evaluate(
        self, program_source: str, candidate_env: dict[str, str] | None = None
    ) -> EvaluationResult:
        mode = self.task_config.eval_mode

        if mode == "builtin_astar" and self._builtin is not None:
            return self._builtin.evaluate(program_source)

        if mode == "builtin_binpack" and self._builtin is not None:
            return self._builtin.evaluate(program_source)

        if mode == "command":
            return self._evaluate_command(program_source, candidate_env=candidate_env)

        raise ValueError(f"Unknown eval_mode: {mode}")

    def _evaluate_command(
        self, program_source: str, candidate_env: dict[str, str] | None = None
    ) -> EvaluationResult:
        """Run the external evaluator and parse its JSON result.

        Patchset tasks may pass an already-materialized candidate artifact path via
        ``candidate_env`` so the evaluator can preserve per-candidate run directories.
        Infrastructure failures raise ``RuntimeError`` so the controller can abort the
        run instead of treating them as ordinary invalid candidates.
        """
        if not self.task_config.eval_command:
            raise RuntimeError("eval_command is not set in task.json")

        use_existing_candidate_path = False
        existing_candidate_path = None
        if candidate_env:
            existing_candidate_path = candidate_env.get("CANDIDATE_PATCHSET_PATH") or candidate_env.get(
                "CANDIDATE_FILE"
            )
        if self.task_config.is_patchset_genome() and existing_candidate_path:
            candidate_path = existing_candidate_path
            use_existing_candidate_path = True
        elif self.task_config.is_patchset_genome():
            suffix = ".txt"
            prefix = "candidate_patchset_"
        else:
            suffix = Path(self.task_config.seed_file or "").suffix or ".py"
            prefix = "candidate_"
        if not use_existing_candidate_path:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=suffix, dir=str(self.task_dir), delete=False, prefix=prefix
            ) as f:
                f.write(program_source)
                candidate_path = f.name

        try:
            # Build command with {candidate_file} substitution
            cmd = (
                self.task_config.eval_command.replace("{candidate_file}", candidate_path).replace(
                    "{candidate_patchset}", candidate_path
                )
            )

            # Determine working directory
            cwd = self.task_config.resolve_eval_cwd(self.task_dir)

            # Build environment
            env = os.environ.copy()
            env.update(self.task_config.eval_env)
            env["CANDIDATE_FILE"] = candidate_path
            env["CANDIDATE_PATCHSET"] = candidate_path
            env["TASK_DIR"] = str(self.task_dir)
            if candidate_env:
                env.update(candidate_env)
            override_timeout = None
            if candidate_env:
                raw_override = candidate_env.get("HOST_WALL_CLOCK_BUDGET")
                if raw_override is not None:
                    try:
                        override_timeout = max(1, int(float(raw_override)))
                    except ValueError:
                        override_timeout = None
            command_timeout = override_timeout or self.task_config.eval_timeout
            if override_timeout is None and self.task_config.is_patchset_genome():
                command_timeout += 15

            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=command_timeout,
                cwd=str(cwd),
                env=env,
            )

            if result.returncode != 0:
                raise RuntimeError(
                    "eval_command infrastructure failure "
                    f"(exit {result.returncode}): {result.stderr[:500]}"
                )

            # Parse JSON from stdout
            try:
                output = json.loads(result.stdout)
            except json.JSONDecodeError as e:
                raise RuntimeError(
                    "eval_command infrastructure failure "
                    f"(invalid JSON: {e}): {result.stdout[:500]}"
                )

            # Extract standard fields
            status = output.get("status")
            valid = output.get("valid", status == "ok" if status is not None else True)
            aggregate_score = float(output.get("aggregate_score", output.get("score", -1.0)))
            metrics = output.get("metrics", {})
            if not isinstance(metrics, dict):
                metrics = {}
            for key in self.task_config.metric_keys:
                value = output.get(key)
                if isinstance(value, (int, float)):
                    metrics.setdefault(key, float(value))
            metrics.setdefault("aggregate_score", aggregate_score)
            failure_reasons = output.get("failure_reasons", [])
            if not failure_reasons and status and status != "ok":
                failure_reasons = [f"candidate_status={status}"]

            # If primary_metric is in metrics, use it as aggregate_score if not explicit
            if "aggregate_score" not in output and "score" not in output:
                pm = self.task_config.primary_metric
                if pm in metrics:
                    aggregate_score = float(metrics[pm])

            raw_stages = output.get("stages", [])
            stage_results = []
            if isinstance(raw_stages, list):
                for raw_stage in raw_stages:
                    if not isinstance(raw_stage, dict):
                        continue
                    stage_metrics = raw_stage.get("metrics", {})
                    if not isinstance(stage_metrics, dict):
                        stage_metrics = {}
                    stage_results.append(
                        StageResult(
                            name=str(raw_stage.get("name", "stage")),
                            passed=bool(raw_stage.get("passed", False)),
                            metrics={
                                str(k): float(v)
                                for k, v in stage_metrics.items()
                                if isinstance(v, (int, float))
                            },
                            message=str(raw_stage.get("message", "")),
                        )
                    )
            if not stage_results:
                stage_results = [
                    StageResult(
                        name="eval_command",
                        passed=valid,
                        metrics=metrics,
                        message=f"exit 0, score={aggregate_score:.4f}",
                    )
                ]

            return EvaluationResult(
                valid=valid,
                aggregate_score=aggregate_score,
                metrics=metrics,
                failure_reasons=failure_reasons,
                stage_results=stage_results,
                diagnostics={
                    "stdout_tail": result.stdout[-1000:],
                    "stderr_tail": result.stderr[-500:],
                    "status": status,
                    "provider": output.get("provider"),
                    "provider_command_fingerprint": output.get("provider_command_fingerprint"),
                    "candidate_patch_hash": output.get("candidate_patch_hash"),
                    "wall_clock_sec": output.get("wall_clock_sec"),
                    "evaluation_scope": (
                        output.get("diagnostics", {}).get("evaluation_scope")
                        if isinstance(output.get("diagnostics"), dict)
                        else None
                    ),
                    "dataset_version": output.get("dataset_version"),
                    "scoring_spec_version": output.get("scoring_spec_version"),
                    "evaluator_image_digest": output.get("evaluator_image_digest"),
                },
            )

        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"eval_command infrastructure timeout after {command_timeout}s") from exc
        finally:
            # Clean up temp file
            if not use_existing_candidate_path:
                try:
                    os.unlink(candidate_path)
                except OSError:
                    pass
