from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import random
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable

from mvp.config import RunConfig
from mvp.diff_engine import DiffFormatError, SearchBlockNotFoundError, apply_search_replace_blocks
from mvp.evaluator import Evaluator
from mvp.evolve_blocks import assert_has_evolve_blocks
from mvp.generic_evaluator import GenericEvaluator
from mvp.task_config import TaskConfig
from mvp.mutator_mock import MockMutator
from mvp.population_db import PopulationDB
from mvp.prompt_evolver import PromptEvolver
from mvp.types import Candidate, EvaluationResult, GenerationRecord, StageResult


class EvolutionController:
    def __init__(
        self,
        base_dir: Path,
        config: RunConfig,
        event_callback: Callable[[dict[str, object]], None] | None = None,
        task_dir: Path | None = None,
    ) -> None:
        self.base_dir = base_dir
        self.config = config
        self.event_callback = event_callback
        self.rng = random.Random(config.seed)

        # Load task config if a task directory is provided
        self.task_config: TaskConfig | None = None
        self.task_dir = task_dir
        if task_dir is not None:
            self.task_config = TaskConfig.load(task_dir)
        self.patchset_genome = bool(self.task_config and self.task_config.is_patchset_genome())

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = config.run_name or f"{config.mode}_{timestamp}"
        if self.patchset_genome and task_dir is not None:
            self.run_dir = (task_dir / "runs" / run_name).resolve()
        else:
            self.run_dir = (base_dir / "runs" / run_name).resolve()
        self.prompts_dir = self.run_dir / "prompts"
        self.diffs_dir = self.run_dir / "diffs"
        self.evals_dir = self.run_dir / "evaluations"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.prompts_dir.mkdir(parents=True, exist_ok=True)
        self.diffs_dir.mkdir(parents=True, exist_ok=True)
        self.evals_dir.mkdir(parents=True, exist_ok=True)

        self.db = PopulationDB(seed=config.seed)
        self.prompt_evolver = PromptEvolver(seed=config.seed)

        # Use generic evaluator when task_dir is provided, builtin otherwise
        if self.task_config is not None:
            self.evaluator = GenericEvaluator(self.task_config, task_dir)
        else:
            self.evaluator = Evaluator()

        self.parallel_candidates = max(1, int(config.parallel_candidates))
        self.llm_concurrency = max(1, int(config.llm_concurrency))

        # Metric keys: from task config if available, otherwise hardcoded defaults
        if self.task_config is not None:
            self.metric_keys = self.task_config.metric_keys
        else:
            self.metric_keys = [
                "aggregate_score",
                "placed_jobs_ratio",
                "balance_score",
                "fragmentation_score",
                "solved_ratio",
                "path_quality",
                "expansion_efficiency",
            ]
        self.events_path = self.run_dir / "events.jsonl"

        self._subsystem_manifest_text = ""
        self._patchset_reference_texts: dict[str, str] = {}
        if self.patchset_genome and self.task_config is not None and self.task_dir is not None:
            manifest_path = self.task_config.resolve_subsystem_manifest_path(self.task_dir)
            if manifest_path.exists():
                self._subsystem_manifest_text = manifest_path.read_text()
            self._patchset_reference_texts = self._load_patchset_reference_texts()

        if config.mode == "mock":
            self.mutator = MockMutator(config.resolve_mock_diff_path(base_dir))
        elif config.mode == "gemini":
            from mvp.mutator_gemini import GeminiMutator

            self.mutator = GeminiMutator(model_name=config.model_name)
        elif config.mode == "openai":
            from mvp.mutator_openai import OpenAIMutator

            self.mutator = OpenAIMutator(
                model_name=config.model_name,
                fast_model_name=config.openai_fast_model_name,
                slow_every=config.openai_slow_every,
                request_timeout_s=config.openai_request_timeout_s,
                max_retries=config.openai_max_retries,
                max_output_tokens=config.openai_max_output_tokens,
            )
        elif config.mode == "command":
            from mvp.mutator_command import CommandMutator

            if self.task_config is None or self.task_dir is None:
                raise ValueError("command mode requires --task-dir with task.json")
            self.mutator = CommandMutator(
                self.task_config.resolve_providers_config_path(self.task_dir),
                workspace_dir=self.task_dir.parent,
                command_timeout_s=float(self.task_config.eval_timeout),
            )
        else:
            raise ValueError(f"Unsupported mode: {config.mode}")

    def run(self) -> dict[str, object]:
        self._emit_runtime_event(
            "run_start",
            mode=self.config.mode,
            model_name=self.config.model_name,
            generations=self.config.generations,
            parallel_candidates=self.parallel_candidates,
            llm_concurrency=self.llm_concurrency,
            run_dir=str(self.run_dir),
        )
        # Load seed program: from task config if available, otherwise from RunConfig
        seed_candidate_id = "cand_0000"
        seed_candidate_patchset_relpath: str | None = None
        if self.patchset_genome:
            seed_path = None
            seed_source = ""
            if self.task_config is None or self.task_dir is None:
                raise RuntimeError("patchset genome requires task configuration for seed setup")
            seed_candidate_path = self.task_config.resolve_mutation_output_path(
                self.task_dir, self.run_dir.name, seed_candidate_id
            )
            seed_candidate_path.parent.mkdir(parents=True, exist_ok=True)
            seed_candidate_path.write_text(seed_source)
            (seed_candidate_path.parent / "prompt.txt").write_text("")
            (seed_candidate_path.parent / "response.txt").write_text("")
            seed_candidate_patchset_relpath = str(seed_candidate_path.relative_to(self.run_dir))
        elif self.task_config is not None and self.task_dir is not None:
            seed_path = self.task_config.resolve_seed_path(self.task_dir)
            seed_source = seed_path.read_text()
            assert_has_evolve_blocks(seed_source)
            seed_filename = seed_path.name
        else:
            seed_path = self.config.resolve_seed_program_path(self.base_dir)
            seed_source = seed_path.read_text()
            assert_has_evolve_blocks(seed_source)
            seed_filename = seed_path.name
        if not self.patchset_genome:
            (self.run_dir / f"seed_program{seed_path.suffix}").write_text(seed_source)

        # Load context files for the LLM prompt (read-only files the LLM should see)
        self._context_texts: dict[str, str] = {}
        if self.task_config is not None and self.task_dir is not None:
            for ctx_path in self.task_config.resolve_context_paths(self.task_dir):
                if ctx_path.exists():
                    self._context_texts[ctx_path.name] = ctx_path.read_text()
        (self.run_dir / "config.json").write_text(json.dumps(asdict(self.config), indent=2))

        seed_candidate_env = None
        if self.patchset_genome:
            seed_candidate_env = {
                "CANDIDATE_PATCHSET_PATH": str(self.run_dir / seed_candidate_patchset_relpath),
                "HOST_WALL_CLOCK_BUDGET": str(self.task_config.eval_timeout),
            }
        try:
            seed_eval = self.evaluator.evaluate(seed_source, candidate_env=seed_candidate_env)
        except RuntimeError as exc:
            self._emit_runtime_event(
                "seed_infra_error",
                candidate_id="cand_0000",
                error=str(exc),
            )
            raise RuntimeError(f"Seed candidate infrastructure failure: {exc}") from exc
        seed_candidate = Candidate(
            id=seed_candidate_id,
            generation=0,
            parent_id=None,
            source=seed_source,
            aggregate_score=seed_eval.aggregate_score,
            metrics=seed_eval.metrics,
            failure_reasons=seed_eval.failure_reasons,
            stage_results=seed_eval.stage_results,
            active=seed_eval.valid,
            lineage={"mutation": "seed"},
            meta={
                "descriptor": self._compute_descriptor(seed_source, seed_eval.metrics),
                "provider": seed_eval.diagnostics.get("provider"),
                "provider_command_fingerprint": seed_eval.diagnostics.get(
                    "provider_command_fingerprint"
                ),
                "candidate_patch_hash": seed_eval.diagnostics.get("candidate_patch_hash"),
                "dataset_version": seed_eval.diagnostics.get("dataset_version"),
                "scoring_spec_version": seed_eval.diagnostics.get("scoring_spec_version"),
                "evaluator_image_digest": seed_eval.diagnostics.get("evaluator_image_digest"),
                "evaluation_scope": seed_eval.diagnostics.get("evaluation_scope"),
                "candidate_patchset_relpath": (
                    seed_candidate_patchset_relpath if self.patchset_genome else None
                ),
            },
        )
        self.db.add(seed_candidate)

        event = {
            "generation": 0,
            "candidate_id": seed_candidate.id,
            "aggregate_score": seed_candidate.aggregate_score,
            "valid": seed_eval.valid,
            "mode": self.config.mode,
        }
        self._append_event(event)
        self._emit_runtime_event(
            "seed_evaluated",
            candidate_id=seed_candidate.id,
            aggregate_score=seed_candidate.aggregate_score,
            valid=seed_eval.valid,
        )

        candidate_counter = 1

        for generation in range(1, self.config.generations + 1):
            self._emit_runtime_event(
                "generation_start",
                generation=generation,
                active_population=len(self.db.active_candidates()),
            )
            batch_specs: list[dict[str, object]] = []
            for slot in range(self.parallel_candidates):
                metric_key = self.rng.choice(self.metric_keys)
                parent = self.db.sample_parent(metric_key=metric_key)
                inspirations = self.db.sample_inspirations(self.config.inspirations_k, exclude_id=parent.id)
                feedback = self.db.build_feedback_bundle()
                prompt_candidate = self.prompt_evolver.sample()

                prompt = self._build_prompt(parent, inspirations, feedback, prompt_candidate.text)
                prompt_file = self.prompts_dir / f"gen_{generation:04d}_slot_{slot:02d}.txt"

                child_id = f"cand_{candidate_counter:04d}"
                candidate_counter += 1
                if self.patchset_genome and self.task_config is not None and self.task_dir is not None:
                    diff_file = self.task_config.resolve_mutation_output_path(
                        self.task_dir, self.run_dir.name, child_id
                    )
                    candidate_dir = diff_file.parent
                    candidate_dir.mkdir(parents=True, exist_ok=True)
                    prompt_file = candidate_dir / "prompt.txt"
                    response_file = candidate_dir / "response.txt"
                    eval_file = candidate_dir / "artifacts" / "results.json"
                    eval_file.parent.mkdir(parents=True, exist_ok=True)
                else:
                    candidate_dir = None
                    response_file = None
                    diff_file = self.diffs_dir / f"gen_{generation:04d}_slot_{slot:02d}.diff"
                    eval_file = self.evals_dir / f"gen_{generation:04d}_slot_{slot:02d}.json"
                prompt_file.write_text(prompt)

                batch_specs.append(
                    {
                        "slot": slot,
                        "generation": generation,
                        "metric_key": metric_key,
                        "parent": parent,
                        "inspirations": inspirations,
                        "feedback": feedback,
                        "prompt_candidate": prompt_candidate,
                        "prompt": prompt,
                        "prompt_file": prompt_file,
                        "child_id": child_id,
                        "candidate_dir": candidate_dir,
                        "diff_file": diff_file,
                        "response_file": response_file,
                        "eval_file": eval_file,
                    }
                )
                self._emit_runtime_event(
                    "slot_queued",
                    generation=generation,
                    slot=slot,
                    parent_id=parent.id,
                    child_id=child_id,
                    metric_key=metric_key,
                    prompt_id=prompt_candidate.id,
                )

            mutate_results = asyncio.run(self._mutate_batch(batch_specs))

            for spec, mutate_result in zip(batch_specs, mutate_results):
                parent = spec["parent"]
                inspirations = spec["inspirations"]
                prompt_candidate = spec["prompt_candidate"]
                metric_key = spec["metric_key"]
                child_id = spec["child_id"]
                diff_file = spec["diff_file"]
                eval_file = spec["eval_file"]
                prompt_file = spec["prompt_file"]
                generation = spec["generation"]
                slot = int(spec["slot"])

                candidate_valid = False
                prompt_reward = -1.0
                survivor_ids: list[str] = [c.id for c in self.db.active_candidates()]
                dropped_ids: list[str] = []

                if mutate_result["error"] is not None:
                    error_info = mutate_result.get("error_info", {})
                    status = "runtime_error"
                    provider = None
                    response_text = ""
                    stderr_text = ""
                    provider_command_fingerprint = None
                    if isinstance(error_info, dict):
                        status = str(error_info.get("status") or "runtime_error")
                        provider = (
                            str(error_info.get("provider"))
                            if error_info.get("provider") is not None
                            else None
                        )
                        response_text = str(error_info.get("response_text", "") or "")
                        stderr_text = str(error_info.get("stderr_text", "") or "")
                        raw_fingerprint = str(
                            error_info.get("provider_command_fingerprint", "") or ""
                        )
                        if raw_fingerprint:
                            provider_command_fingerprint = raw_fingerprint
                    self._emit_runtime_event(
                        "slot_mutation_error",
                        generation=generation,
                        slot=slot,
                        parent_id=parent.id,
                        child_id=child_id,
                        provider=provider,
                        error=str(mutate_result["error"]),
                    )
                    evaluation = EvaluationResult(
                        valid=False,
                        aggregate_score=-1.0,
                        metrics={},
                        failure_reasons=[f"Controller generation failure: {mutate_result['error']}"],
                        stage_results=[StageResult(name="controller", passed=False, message=str(mutate_result["error"]))],
                    )
                    child_candidate = Candidate(
                        id=child_id,
                        generation=generation,
                        parent_id=parent.id,
                        source=parent.source,
                        aggregate_score=-1.0,
                        metrics={},
                        failure_reasons=evaluation.failure_reasons,
                        stage_results=evaluation.stage_results,
                        active=False,
                        lineage={"mutation_model": "controller_error", "parent_id": parent.id},
                        meta={
                            "descriptor": self._compute_descriptor(parent.source, {}),
                            "candidate_patchset_relpath": (
                                str(diff_file.relative_to(self.run_dir)) if self.patchset_genome else None
                            ),
                            "proposal_metadata": (
                                {
                                    "provider": provider,
                                    "provider_command_fingerprint": provider_command_fingerprint,
                                }
                                if self.patchset_genome
                                else {}
                            ),
                        },
                    )
                    self.db.add(child_candidate)
                    if self.patchset_genome and isinstance(spec.get("candidate_dir"), Path):
                        self._write_patchset_failure_artifacts(
                            candidate_dir=spec["candidate_dir"],
                            diff_file=diff_file,
                            child_id=child_id,
                            status=status,
                            message=str(mutate_result["error"]),
                            provider=provider,
                            provider_command_fingerprint=provider_command_fingerprint,
                            response_text=response_text,
                            stderr_text=stderr_text,
                        )
                    else:
                        eval_file.write_text(
                            json.dumps(
                                {
                                    "candidate_id": child_id,
                                    "slot": slot,
                                    "valid": False,
                                    "aggregate_score": -1.0,
                                    "failure_reasons": evaluation.failure_reasons,
                                    "stage_results": [asdict(s) for s in evaluation.stage_results],
                                    "mutation_model": "controller_error",
                                },
                                indent=2,
                            )
                        )
                    self._emit_runtime_event(
                        "slot_evaluated",
                        generation=generation,
                        slot=slot,
                        candidate_id=child_id,
                        valid=False,
                        aggregate_score=-1.0,
                        mutation_model="controller_error",
                        provider=provider,
                        error=str(mutate_result["error"]),
                    )
                else:
                    try:
                        proposal = mutate_result["proposal"]
                        self._emit_runtime_event(
                            "slot_mutation_done",
                            generation=generation,
                            slot=slot,
                            parent_id=parent.id,
                            child_id=child_id,
                            mutation_model=proposal.model,
                        )
                        diff_file.write_text(proposal.raw_diff)
                        response_file = spec.get("response_file")
                        if (
                            response_file is not None
                            and isinstance(response_file, Path)
                        ):
                            response_text = str(proposal.metadata.get("response_text", "") or "")
                            stderr_text = str(proposal.metadata.get("stderr_text", "") or "")
                            if stderr_text:
                                if response_text:
                                    response_text += "\n\n# STDERR\n"
                                else:
                                    response_text = "# STDERR\n"
                                response_text += stderr_text
                            response_file.write_text(response_text)

                        if self.patchset_genome:
                            child_source = proposal.raw_diff
                            candidate_env: dict[str, str] = {
                                "CANDIDATE_PATCHSET_PATH": str(diff_file),
                            }
                            remaining_budget = self._remaining_candidate_budget_s(
                                mutate_result.get("candidate_started_at")
                            )
                            if remaining_budget is not None:
                                candidate_env["HOST_WALL_CLOCK_BUDGET"] = str(remaining_budget)
                            provider = proposal.metadata.get("provider") or proposal.model
                            if provider:
                                candidate_env["AE_PROVIDER"] = str(provider)
                            fingerprint = proposal.metadata.get("provider_command_fingerprint")
                            if fingerprint:
                                candidate_env["AE_PROVIDER_COMMAND_FINGERPRINT"] = str(fingerprint)
                            evaluation = self.evaluator.evaluate(child_source, candidate_env=candidate_env)
                            apply_stats: list[dict[str, object]] = []
                        else:
                            child_source, apply_stats = apply_search_replace_blocks(parent.source, proposal.raw_diff)
                            assert_has_evolve_blocks(child_source)
                            evaluation = self.evaluator.evaluate(child_source)
                        candidate_valid = evaluation.valid
                        prompt_reward = evaluation.aggregate_score if evaluation.valid else -1.0

                        child_candidate = Candidate(
                            id=child_id,
                            generation=generation,
                            parent_id=parent.id,
                            source=child_source,
                            aggregate_score=evaluation.aggregate_score,
                            metrics=evaluation.metrics,
                            failure_reasons=evaluation.failure_reasons,
                            stage_results=evaluation.stage_results,
                            active=evaluation.valid,
                            lineage={
                                "mutation_model": proposal.model,
                                "parent_id": parent.id,
                                "inspiration_ids": [c.id for c in inspirations],
                            },
                            meta={
                                "descriptor": self._compute_descriptor(child_source, evaluation.metrics),
                                "apply_stats": apply_stats,
                                "proposal_metadata": proposal.metadata,
                                "prompt_id": prompt_candidate.id,
                                "candidate_patch_hash": evaluation.diagnostics.get(
                                    "candidate_patch_hash"
                                ),
                                "dataset_version": evaluation.diagnostics.get("dataset_version"),
                                "scoring_spec_version": evaluation.diagnostics.get(
                                    "scoring_spec_version"
                                ),
                                "evaluator_image_digest": evaluation.diagnostics.get(
                                    "evaluator_image_digest"
                                ),
                                "evaluation_scope": evaluation.diagnostics.get("evaluation_scope"),
                                "candidate_patchset_relpath": (
                                    str(diff_file.relative_to(self.run_dir)) if self.patchset_genome else None
                                ),
                            },
                        )
                        self.db.add(child_candidate)

                        if evaluation.valid:
                            survivor_ids, dropped_ids = self.db.prune_survivors(
                                top_k=self.config.survivor_top_k,
                                diversity_slots=self.config.diversity_slots,
                            )
                        if not (self.patchset_genome and eval_file.exists()):
                            eval_file.parent.mkdir(parents=True, exist_ok=True)
                            eval_file.write_text(
                                json.dumps(
                                    {
                                        "candidate_id": child_id,
                                        "slot": slot,
                                        "valid": evaluation.valid,
                                        "aggregate_score": evaluation.aggregate_score,
                                        "metrics": evaluation.metrics,
                                        "failure_reasons": evaluation.failure_reasons,
                                        "stage_results": [asdict(s) for s in evaluation.stage_results],
                                        "diagnostics": evaluation.diagnostics,
                                        "mutation_model": proposal.model,
                                        "proposal_metadata": proposal.metadata,
                                    },
                                    indent=2,
                                )
                            )
                        self._emit_runtime_event(
                            "slot_evaluated",
                            generation=generation,
                            slot=slot,
                            candidate_id=child_id,
                            valid=evaluation.valid,
                            aggregate_score=evaluation.aggregate_score,
                            mutation_model=proposal.model,
                        )

                    except (DiffFormatError, SearchBlockNotFoundError) as exc:
                        if self.patchset_genome:
                            raise
                        diff_file.write_text(diff_file.read_text() if diff_file.exists() else "")
                        evaluation = EvaluationResult(
                            valid=False,
                            aggregate_score=-1.0,
                            metrics={},
                            failure_reasons=[f"Diff apply failed: {exc}"],
                            stage_results=[StageResult(name="diff_apply", passed=False, message=str(exc))],
                        )
                        child_candidate = Candidate(
                            id=child_id,
                            generation=generation,
                            parent_id=parent.id,
                            source=parent.source,
                            aggregate_score=evaluation.aggregate_score,
                            metrics=evaluation.metrics,
                            failure_reasons=evaluation.failure_reasons,
                            stage_results=evaluation.stage_results,
                            active=False,
                            lineage={"mutation_model": "failed_diff", "parent_id": parent.id},
                            meta={"descriptor": self._compute_descriptor(parent.source, evaluation.metrics)},
                        )
                        self.db.add(child_candidate)
                        prompt_reward = -1.0
                        eval_file.write_text(
                            json.dumps(
                                {
                                    "candidate_id": child_id,
                                    "slot": slot,
                                    "valid": False,
                                    "aggregate_score": -1.0,
                                    "failure_reasons": evaluation.failure_reasons,
                                    "stage_results": [asdict(s) for s in evaluation.stage_results],
                                    "mutation_model": "failed_diff",
                                },
                                indent=2,
                            )
                        )
                        self._emit_runtime_event(
                            "slot_evaluated",
                            generation=generation,
                            slot=slot,
                            candidate_id=child_id,
                            valid=False,
                            aggregate_score=-1.0,
                            mutation_model="failed_diff",
                            error=str(exc),
                        )
                    except RuntimeError as exc:
                        self._emit_runtime_event(
                            "slot_infra_error",
                            generation=generation,
                            slot=slot,
                            candidate_id=child_id,
                            parent_id=parent.id,
                            error=str(exc),
                        )
                        raise RuntimeError(
                            f"Candidate {child_id} infrastructure failure during evaluation: {exc}"
                        ) from exc

                self.prompt_evolver.update(prompt_candidate.id, prompt_reward)
                if generation % 5 == 0:
                    self.prompt_evolver.evolve_population()

                record = GenerationRecord(
                    generation=generation,
                    parent_id=parent.id,
                    child_id=child_id,
                    metric_key=metric_key,
                    prompt_id=prompt_candidate.id,
                    prompt_reward=prompt_reward,
                    candidate_valid=candidate_valid,
                    survivor_ids=survivor_ids,
                    dropped_ids=dropped_ids,
                    prompt_file=str(prompt_file.relative_to(self.run_dir)),
                    diff_file=str(diff_file.relative_to(self.run_dir)),
                    evaluation_file=str(eval_file.relative_to(self.run_dir)),
                )

                event_payload = asdict(record)
                event_payload["slot"] = slot
                event_payload["mutation_model"] = child_candidate.lineage.get("mutation_model")
                event_payload["proposal_metadata"] = child_candidate.meta.get("proposal_metadata", {})
                self._append_event(event_payload)

            gen_best = self.db.best()
            self._emit_runtime_event(
                "generation_end",
                generation=generation,
                active_population=len(self.db.active_candidates()),
                best_candidate_id=gen_best.id,
                best_aggregate_score=gen_best.aggregate_score,
            )

        best = self.db.best()
        best_filename = "best_candidate_patchset.txt" if self.patchset_genome else "best_program.py"
        (self.run_dir / best_filename).write_text(best.source)
        best_provenance = self._candidate_summary_provenance(best)

        summary = {
            "mode": self.config.mode,
            "model_name": self.config.model_name,
            "generations": self.config.generations,
            "seed_program_path": None if self.patchset_genome else self.config.seed_program_path,
            "seed_candidate_id": seed_candidate.id if self.patchset_genome else None,
            "seed_candidate_patchset_relpath": (
                seed_candidate.meta.get("candidate_patchset_relpath")
                if self.patchset_genome
                else None
            ),
            "total_candidates": len(self.db.candidates),
            "active_candidates": [c.id for c in self.db.active_candidates()],
            "best_candidate_id": best.id,
            "best_aggregate_score": best.aggregate_score,
            "best_artifact": best_filename,
            "best_candidate_patchset_relpath": (
                best.meta.get("candidate_patchset_relpath") if self.patchset_genome else None
            ),
            "best_candidate_provider": best_provenance.get("provider"),
            "best_candidate_provider_command_fingerprint": best_provenance.get(
                "provider_command_fingerprint"
            ),
            "best_candidate_patch_hash": best_provenance.get("candidate_patch_hash"),
            "best_candidate_dataset_version": best_provenance.get("dataset_version"),
            "best_candidate_scoring_spec_version": best_provenance.get("scoring_spec_version"),
            "best_candidate_evaluator_image_digest": best_provenance.get(
                "evaluator_image_digest"
            ),
            "baseline_ref": self.task_config.baseline_ref if self.patchset_genome and self.task_config else None,
            "top_prompts": self.prompt_evolver.top_prompts(),
            "run_dir": str(self.run_dir),
        }
        available_providers = getattr(self.mutator, "providers", None)
        if isinstance(available_providers, list):
            summary["available_providers"] = [
                getattr(provider, "name", str(provider)) for provider in available_providers
            ]
        holdout_summary = self._evaluate_holdout_champion(best)
        if holdout_summary is not None:
            summary["holdout_evaluation"] = holdout_summary
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        self._emit_runtime_event(
            "run_end",
            best_candidate_id=best.id,
            best_aggregate_score=best.aggregate_score,
            total_candidates=len(self.db.candidates),
            run_dir=str(self.run_dir),
        )
        return summary

    async def _mutate_batch(self, batch_specs: list[dict[str, object]]) -> list[dict[str, object]]:
        sem = asyncio.Semaphore(self.llm_concurrency)

        async def _run_one(spec: dict[str, object]) -> dict[str, object]:
            async with sem:
                parent = spec["parent"]
                child_id = str(spec["child_id"])
                generation = int(spec["generation"])
                slot = int(spec["slot"])
                self._emit_runtime_event(
                    "slot_mutation_start",
                    generation=generation,
                    slot=slot,
                    parent_id=parent.id,
                    child_id=child_id,
                )
                candidate_started_at = time.monotonic()
                try:
                    proposal = await self.mutator.mutate(
                        spec["parent"],
                        spec["inspirations"],
                        spec["feedback"],
                        spec["prompt"],
                        prompt_path=spec.get("prompt_file"),
                        candidate_dir=spec.get("candidate_dir"),
                        candidate_id=child_id,
                    )
                    return {
                        "proposal": proposal,
                        "error": None,
                        "candidate_started_at": candidate_started_at,
                    }
                except Exception as exc:
                    return {
                        "proposal": None,
                        "error": str(exc),
                        "candidate_started_at": candidate_started_at,
                        "error_info": {
                            "status": getattr(exc, "status", "runtime_error"),
                            "provider": getattr(exc, "provider", None),
                            "response_text": getattr(exc, "response_text", ""),
                            "stderr_text": getattr(exc, "stderr_text", ""),
                            "command_template": getattr(exc, "command_template", ""),
                            "provider_command_fingerprint": getattr(
                                exc, "provider_command_fingerprint", ""
                            ),
                        },
                    }

        tasks = [_run_one(spec) for spec in batch_specs]
        return await asyncio.gather(*tasks)

    def _remaining_candidate_budget_s(self, started_at: object) -> int | None:
        if self.task_config is None:
            return None
        total_budget = int(self.task_config.eval_timeout)
        if total_budget <= 0:
            return None
        if not isinstance(started_at, (int, float)):
            return total_budget
        elapsed = max(0.0, time.monotonic() - float(started_at))
        return max(1, int(total_budget - elapsed))

    def _task_scoring_spec_version(self) -> str:
        if self.task_config is None:
            return "v1"
        value = self.task_config.eval_env.get("SCORING_SPEC_VERSION")
        return str(value) if value else "v1"

    def _task_dataset_version(self) -> str:
        if self.task_config is None or self.task_dir is None:
            return ""
        manifest = self.task_config.proxy_manifest
        if not manifest:
            return ""
        manifest_path = self.task_config._resolve_input_path(self.task_dir, manifest)
        return manifest_path.stem or manifest_path.name

    def _write_patchset_failure_artifacts(
        self,
        *,
        candidate_dir: Path,
        diff_file: Path,
        child_id: str,
        status: str,
        message: str,
        provider: str | None,
        provider_command_fingerprint: str | None,
        response_text: str,
        stderr_text: str,
    ) -> None:
        candidate_dir.mkdir(parents=True, exist_ok=True)
        diff_file.write_text(diff_file.read_text() if diff_file.exists() else "")
        candidate_patch_hash = (
            "sha256:" + hashlib.sha256(diff_file.read_bytes()).hexdigest()
        )
        response_path = candidate_dir / "response.txt"
        if response_text or stderr_text:
            body = response_text
            if stderr_text:
                if body:
                    body += "\n\n# STDERR\n"
                else:
                    body = "# STDERR\n"
                body += stderr_text
            response_path.write_text(body)
        else:
            response_path.write_text("")

        artifacts_dir = candidate_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        scoring_spec_version = self._task_scoring_spec_version()
        dataset_version = self._task_dataset_version()
        provider_name = provider or "unknown"
        provider_fingerprint = provider_command_fingerprint or ""

        results_payload = {
            "status": status,
            "aggregate_score": 0.0,
            "extraction_accuracy": 0.0,
            "field_coverage": 0.0,
            "semantic_plausibility": 0.0,
            "wall_clock_sec": 0.0,
            "scoring_spec_version": scoring_spec_version,
            "dataset_version": dataset_version,
            "candidate_patch_hash": candidate_patch_hash,
            "evaluator_image_digest": "",
            "provider": provider_name,
            "provider_command_fingerprint": provider_fingerprint,
            "stages": [
                {
                    "name": "mutation",
                    "passed": False,
                    "message": message,
                    "elapsed_sec": 0.0,
                    "details": {"status": status},
                }
            ],
            "diagnostics": {
                "evaluation_scope": "proxy",
                "pre_evaluator_failure": True,
                "failure_phase": "mutation",
            },
        }
        metadata_payload = {
            "baseline_ref": self.task_config.baseline_ref if self.task_config is not None else None,
            "baseline_snapshot_hash": "",
            "candidate_patch_hash": candidate_patch_hash,
            "changed_files": [],
            "apply_stats": [],
            "provider": provider_name,
            "provider_command_fingerprint": provider_fingerprint,
            "pre_evaluator_failure": True,
            "failure_phase": "mutation",
        }
        validation_payload = {
            "run_state": status,
            "changed_files": [],
            "candidate_patch_hash": candidate_patch_hash,
            "provider": provider_name,
            "provider_command_fingerprint": provider_fingerprint,
            "evaluation_scope": "proxy",
            "stages": results_payload["stages"],
        }
        postmortem_payload = {
            "status": status,
            "aggregate_score": 0.0,
            "candidate_patch_hash": candidate_patch_hash,
            "provider": provider_name,
            "provider_command_fingerprint": provider_fingerprint,
            "evaluation_scope": "proxy",
            "notes": [f"candidate_blocked:{status}", message],
        }

        (candidate_dir / "metadata.json").write_text(json.dumps(metadata_payload, indent=2))
        (artifacts_dir / "results.json").write_text(json.dumps(results_payload, indent=2))
        (artifacts_dir / "validation.json").write_text(json.dumps(validation_payload, indent=2))
        (artifacts_dir / "validation.stdout.txt").write_text(response_text)
        (artifacts_dir / "validation.stderr.txt").write_text(stderr_text)
        (artifacts_dir / "postmortem.json").write_text(json.dumps(postmortem_payload, indent=2))

        leaderboard_root = self.task_dir if self.task_dir is not None else self.run_dir.parent
        leaderboard_path = leaderboard_root / "leaderboard.tsv"
        if leaderboard_path.exists():
            row = "\t".join(
                [
                    candidate_dir.relative_to(self.run_dir.parent).as_posix(),
                    datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
                    "0.0",
                    "0.0",
                    "0.0",
                    "0.0",
                    scoring_spec_version,
                    dataset_version,
                    status,
                    "0.0",
                    candidate_patch_hash,
                    "",
                    provider_name,
                ]
            )
            lock_path = leaderboard_root / ".leaderboard.lock"
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            with lock_path.open("w", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                with leaderboard_path.open("a", encoding="utf-8") as handle:
                    handle.write(row + "\n")

    def _compute_descriptor(self, source: str, metrics: dict[str, float]) -> str:
        source_bucket = len(source) // 200
        if metrics:
            values = list(metrics.values())
            spread = max(values) - min(values)
        else:
            spread = 0.0
        spread_bucket = int(spread * 10)
        return f"len:{source_bucket}|spread:{spread_bucket}"

    def _build_prompt(
        self,
        parent: Candidate,
        inspirations: list[Candidate],
        feedback,
        prompt_strategy_text: str,
    ) -> str:
        inspiration_section = "\n\n".join(
            [
                f"- {c.id}: aggregate={c.aggregate_score:.4f}, metrics={json.dumps(c.metrics)}"
                for c in inspirations
            ]
        )
        if not inspiration_section:
            inspiration_section = "- none"

        failure_section = "\n".join([f"- {r}" for r in feedback.weak_failure_reasons]) or "- none"
        dropped_section = "\n".join([f"- {r}" for r in feedback.dropped_notes]) or "- none"

        # Build task-specific guidance
        if self.task_config is not None:
            task_guidance = f"""
# Task: {self.task_config.name}
{self.task_config.description}

Target metrics: {', '.join(self.task_config.metric_keys)}
Primary metric: {self.task_config.primary_metric} ({'higher' if self.task_config.maximize else 'lower'} is better)
"""
        else:
            task_guidance = ""

        # Build context files section
        context_section = ""
        if self._context_texts:
            parts = []
            for name, text in self._context_texts.items():
                parts.append(f"# Context file: {name} (read-only, do not modify)\n{text}")
            context_section = "\n\n".join(parts) + "\n"

        # Builtin A* guidance (backward compat for existing runs)
        astar_guidance = ""
        if self.task_config is None and "def priority_score(" in parent.source and "def tie_break_priority(" in parent.source:
            astar_guidance = """
- Do not return a no-op mutation.
- Change at least one numeric coefficient in EVOLVE blocks.
- If current score plateaus, search nearby coefficients:
  - slightly lower turn/crowding penalties,
  - slightly increase progress weight,
- or refine tie-break coefficients.
"""

        if self.patchset_genome:
            reference_rows: list[str] = []
            for name, text in self._patchset_reference_texts.items():
                line_count = text.count("\n") + (0 if text.endswith("\n") else 1 if text else 0)
                char_count = len(text)
                if line_count <= 120 and char_count <= 6000:
                    reference_rows.append(
                        f"# Reference file: {name} (baseline snapshot, mutable if inside subsystem)\n{text}"
                    )
                else:
                    reference_rows.append(
                        f"- {name} ({line_count} lines, {char_count} chars) -- inspect with read-only tools if needed"
                    )
            reference_section = "\n\n".join(reference_rows)
            if not reference_section:
                reference_section = "# Reference files\n- none"
            current_patchset = parent.source.strip() or "# empty patchset"
            return f"""Act as an expert software developer improving a bounded code subsystem.

Goal: propose a complete CandidatePatchset against the fixed baseline snapshot that improves target metrics while preserving validity.
{task_guidance}
Prompt strategy (co-evolved):
{prompt_strategy_text}

Best metrics seen so far:
{json.dumps(feedback.best_metrics, indent=2)}

Recent weak-candidate failure reasons:
{failure_section}

Recent drop notes:
{dropped_section}

Inspiration candidates:
{inspiration_section}

Current parent candidate: {parent.id}
Parent metrics: {json.dumps(parent.metrics)}
{context_section}
# Bounded subsystem manifest
{self._subsystem_manifest_text}

{reference_section}

Use your available read-only tools to inspect the bounded workspace when you need more detail than the compact reference index above.

# Current parent patchset candidate
{current_patchset}

# CandidatePatchset rules
Return only path-scoped SEARCH/REPLACE blocks in this exact format:
FILE: relative/path.py
<<<<<<< SEARCH
<original code to match in the baseline snapshot>
=======
<replacement code>
>>>>>>> REPLACE

Rules:
- Return a complete CandidatePatchset against the baseline snapshot, not commentary.
- SEARCH must match baseline file contents, not prior patchset text.
- Each SEARCH block must match exactly one location in the baseline snapshot.
- Only touch files that match the subsystem manifest.
- Propose coherent edits only.
- Prefer small, defensible changes.
- Fix weaknesses seen in recent failures.
- Do not use markdown fences.

ONLY EVER RETURN VALID CandidatePatchset BLOCKS.
"""

        return f"""Act as an expert software developer improving an evolvable program.

Goal: propose a code mutation that improves target metrics while keeping program validity.
{task_guidance}
Prompt strategy (co-evolved):
{prompt_strategy_text}

Best metrics seen so far:
{json.dumps(feedback.best_metrics, indent=2)}

Recent weak-candidate failure reasons:
{failure_section}

Recent drop notes:
{dropped_section}

Inspiration candidates:
{inspiration_section}

Current parent candidate: {parent.id}
Parent metrics: {json.dumps(parent.metrics)}
{context_section}
# Current program (mutable)
{parent.source}

# SEARCH/REPLACE block rules
Every block must use this exact format:
<<<<<<< SEARCH
<original code to match>
=======
<replacement code>
>>>>>>> REPLACE

Rules:
- SEARCH must exactly match existing code.
- Propose coherent edits only.
- Preserve EVOLVE-BLOCK markers.
- Prefer small targeted changes.
- Fix weaknesses seen in recent failures.
{astar_guidance}

ONLY EVER RETURN CODE IN SEARCH/REPLACE BLOCKS.
"""

    def _load_patchset_reference_texts(self) -> dict[str, str]:
        if self.task_config is None or self.task_dir is None:
            return {}
        task_root = self.task_dir.parent
        references: dict[str, str] = {}
        seen: set[str] = set()
        reference_paths = self.task_config.resolve_reference_paths(self.task_dir)
        if reference_paths:
            for path in reference_paths:
                if not path.is_file():
                    continue
                rel = path.relative_to(task_root).as_posix()
                if rel in seen:
                    continue
                seen.add(rel)
                references[rel] = path.read_text()
            return references

        manifest_path = self.task_config.resolve_subsystem_manifest_path(self.task_dir)
        for raw_line in manifest_path.read_text().splitlines():
            pattern = raw_line.strip()
            if not pattern or pattern.startswith("#"):
                continue
            for path in sorted(task_root.glob(pattern)):
                if not path.is_file():
                    continue
                rel = path.relative_to(task_root).as_posix()
                if rel in seen:
                    continue
                seen.add(rel)
                references[rel] = path.read_text()
        return references

    def _evaluate_holdout_champion(self, best: Candidate) -> dict[str, object] | None:
        if not self.patchset_genome or self.task_config is None or self.task_dir is None:
            return None
        if not self.task_config.holdout_manifest:
            return None
        candidate_relpath = best.meta.get("candidate_patchset_relpath")
        if not isinstance(candidate_relpath, str) or not candidate_relpath:
            return None
        candidate_path = (self.run_dir / candidate_relpath).resolve()
        if not candidate_path.exists():
            return None
        holdout_manifest = self.task_config._resolve_input_path(self.task_dir, self.task_config.holdout_manifest)
        if not holdout_manifest.exists():
            return None

        dataset_version = holdout_manifest.stem or holdout_manifest.name
        best_provenance = self._candidate_summary_provenance(best)
        provider = best_provenance.get("provider")
        provider_fingerprint = best_provenance.get("provider_command_fingerprint")
        candidate_env = {
            "CANDIDATE_PATCHSET_PATH": str(candidate_path),
            "EVAL_MANIFEST_PATH": str(holdout_manifest),
            "DATASET_VERSION": dataset_version,
            "EVAL_SCOPE": "holdout",
            "APPEND_LEADERBOARD": "0",
            "HOST_WALL_CLOCK_BUDGET": str(self.task_config.eval_timeout),
        }
        if provider:
            candidate_env["AE_PROVIDER"] = str(provider)
        if provider_fingerprint:
            candidate_env["AE_PROVIDER_COMMAND_FINGERPRINT"] = str(provider_fingerprint)
        result = self.evaluator.evaluate(
            best.source,
            candidate_env=candidate_env,
        )
        payload = {
            "valid": result.valid,
            "aggregate_score": result.aggregate_score,
            "metrics": result.metrics,
            "failure_reasons": result.failure_reasons,
            "stage_results": [asdict(stage) for stage in result.stage_results],
            "diagnostics": result.diagnostics,
            "candidate_id": best.id,
            "candidate_patchset_relpath": candidate_relpath,
            "provider": provider,
            "provider_command_fingerprint": provider_fingerprint,
            "evaluation_scope": "holdout",
            "dataset_version": dataset_version,
        }
        (self.run_dir / "best_holdout_results.json").write_text(json.dumps(payload, indent=2))
        return {
            "candidate_id": best.id,
            "aggregate_score": result.aggregate_score,
            "valid": result.valid,
            "provider": provider or result.diagnostics.get("provider"),
            "provider_command_fingerprint": (
                provider_fingerprint or result.diagnostics.get("provider_command_fingerprint")
            ),
            "evaluation_scope": "holdout",
            "dataset_version": dataset_version,
            "failure_reasons": result.failure_reasons,
        }

    def _candidate_summary_provenance(self, candidate: Candidate) -> dict[str, object]:
        proposal_metadata = candidate.meta.get("proposal_metadata", {})
        provider = proposal_metadata.get("provider") or candidate.meta.get("provider")
        provider_fingerprint = proposal_metadata.get(
            "provider_command_fingerprint"
        ) or candidate.meta.get("provider_command_fingerprint")
        payload = self._candidate_results_payload(candidate)
        if not provider:
            provider = payload.get("provider")
        if not provider_fingerprint:
            provider_fingerprint = payload.get("provider_command_fingerprint")
        return {
            "provider": provider,
            "provider_command_fingerprint": provider_fingerprint,
            "candidate_patch_hash": candidate.meta.get("candidate_patch_hash")
            or payload.get("candidate_patch_hash"),
            "dataset_version": candidate.meta.get("dataset_version")
            or payload.get("dataset_version"),
            "scoring_spec_version": candidate.meta.get("scoring_spec_version")
            or payload.get("scoring_spec_version"),
            "evaluator_image_digest": candidate.meta.get("evaluator_image_digest")
            or payload.get("evaluator_image_digest"),
        }

    def _candidate_results_payload(self, candidate: Candidate) -> dict[str, object]:
        candidate_relpath = candidate.meta.get("candidate_patchset_relpath")
        if not self.patchset_genome or not isinstance(candidate_relpath, str) or not candidate_relpath:
            return {}
        results_path = (self.run_dir / candidate_relpath).parent / "artifacts" / "results.json"
        if not results_path.exists():
            return {}
        try:
            payload = json.loads(results_path.read_text())
        except (OSError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def _append_event(self, payload: dict[str, object]) -> None:
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

    def _emit_runtime_event(self, event_type: str, **payload: object) -> None:
        if self.event_callback is None:
            return
        event: dict[str, object] = {"event_type": event_type, "ts": datetime.now().isoformat()}
        event.update(payload)
        try:
            self.event_callback(event)
        except Exception:
            # Keep evolution loop robust if UI callback fails.
            return
