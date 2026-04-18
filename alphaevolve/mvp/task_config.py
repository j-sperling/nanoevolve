"""
Generic task configuration for alphaevolve.

Any target folder can be evolved by providing a `task.json` file
that tells alphaevolve:
  - which files the LLM can mutate
  - which files provide read-only context
  - how to evaluate a candidate (a shell command that returns JSON)
  - a human-readable description for the LLM prompt

Example task.json:
{
    "name": "optimize_a_star_heuristic",
    "description": "Evolve the priority and tie-break functions for A* routing.",
    "seed_file": "astar_routing_target.py",
    "mutable_files": ["astar_routing_target.py"],
    "context_files": [],
    "eval_command": null,
    "eval_mode": "builtin_astar",
    "metric_keys": ["aggregate_score", "solved_ratio", "path_quality"],
    "maximize": true,
    "primary_metric": "aggregate_score"
}

For external evaluation (e.g. a CUDA kernel):
{
    "name": "optimize_softmax_kernel",
    "description": "Evolve the softmax CUDA kernel for better throughput.",
    "seed_file": "softmax.cu",
    "mutable_files": ["softmax.cu"],
    "context_files": ["softmax.h", "bench.py"],
    "eval_command": "bash eval.sh {candidate_file}",
    "eval_mode": "command",
    "metric_keys": ["throughput_gbps", "correctness"],
    "maximize": true,
    "primary_metric": "throughput_gbps"
}

For staged workspace patchset evaluation:
{
    "name": "optimize_vista_tabular_extraction_subsystem",
    "description": "Evolve a bounded subsystem through CandidatePatchsets.",
    "genome_type": "search_replace_patchset",
    "baseline_ref": "working-tree",
    "subsystem_manifest": "autoresearch/subsystem_manifest.txt",
    "context_files": [
        "autoresearch/frontier_context.md",
        "autoresearch/negative_knowledge.md",
        "autoresearch/scoring_spec.md"
    ],
    "reference_files": [
        "src/vista/extract/targets/tabular/__init__.py"
    ],
    "providers_config": "autoresearch/providers.json",
    "mutation_output": "autoresearch/runs/{run_id}/{candidate_id}/mutation_blocks.txt",
    "eval_command": "bash scripts/alphaevolve_eval.sh {candidate_patchset}",
    "eval_mode": "command",
    "metric_keys": ["aggregate_score", "extraction_accuracy", "field_coverage", "semantic_plausibility"],
    "primary_metric": "aggregate_score",
    "eval_timeout": 300
}

eval_command must print a JSON object to stdout:
{
    "valid": true,
    "aggregate_score": 124.5,
    "metrics": {"throughput_gbps": 124.5, "correctness": 1.0},
    "failure_reasons": []
}
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TaskConfig:
    """Parsed task.json — everything alphaevolve needs to evolve a target."""

    name: str
    description: str
    seed_file: str | None = None
    mutable_files: list[str] = field(default_factory=list)
    context_files: list[str] = field(default_factory=list)
    reference_files: list[str] = field(default_factory=list)
    eval_command: str | None = None
    eval_mode: str = "builtin_astar"  # "builtin_astar" | "builtin_binpack" | "command"
    metric_keys: list[str] = field(default_factory=lambda: ["aggregate_score"])
    maximize: bool = True
    primary_metric: str = "aggregate_score"
    genome_type: str = "source_file"  # "source_file" | "search_replace_patchset"
    baseline_ref: str | None = None
    subsystem_manifest: str | None = None
    proxy_manifest: str | None = None
    holdout_manifest: str | None = None
    providers_config: str | None = None
    mutation_output: str | None = None

    # Optional: working directory for eval_command (relative to task_dir)
    eval_cwd: str | None = None
    # Optional: timeout for eval_command in seconds
    eval_timeout: int = 120
    # Optional: environment variables for eval_command
    eval_env: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, task_dir: Path) -> "TaskConfig":
        """Load task.json from a directory."""
        task_file = task_dir / "task.json"
        if not task_file.exists():
            raise FileNotFoundError(
                f"No task.json found in {task_dir}. "
                "Create one to tell alphaevolve how to evolve this folder."
            )
        raw = json.loads(task_file.read_text())
        genome_type = raw.get("genome_type", "source_file")
        seed_file = raw.get("seed_file")
        eval_mode = raw.get("eval_mode", "command" if raw.get("eval_command") else "builtin_astar")
        if genome_type == "source_file" and not seed_file:
            raise KeyError("task.json must define seed_file for genome_type=source_file")
        if genome_type == "search_replace_patchset":
            required_keys = [
                "subsystem_manifest",
                "proxy_manifest",
                "providers_config",
                "mutation_output",
                "eval_command",
            ]
            missing = [key for key in required_keys if not raw.get(key)]
            if missing:
                raise KeyError(
                    "task.json must define "
                    + ", ".join(missing)
                    + " for genome_type=search_replace_patchset"
                )
            mutation_output = str(raw["mutation_output"])
            required_placeholders = ("{run_id}", "{candidate_id}")
            missing_placeholders = [
                placeholder
                for placeholder in required_placeholders
                if placeholder not in mutation_output
            ]
            if missing_placeholders:
                raise KeyError(
                    "task.json mutation_output must include "
                    + ", ".join(missing_placeholders)
                    + " for genome_type=search_replace_patchset"
                )
            if eval_mode != "command":
                raise KeyError(
                    "task.json must define eval_mode=command for genome_type=search_replace_patchset"
                )
        return cls(
            name=raw["name"],
            description=raw["description"],
            seed_file=seed_file,
            mutable_files=raw.get("mutable_files", [seed_file] if seed_file else []),
            context_files=raw.get("context_files", []),
            reference_files=raw.get("reference_files", []),
            eval_command=raw.get("eval_command"),
            eval_mode=eval_mode,
            metric_keys=raw.get("metric_keys", ["aggregate_score"]),
            maximize=raw.get("maximize", True),
            primary_metric=raw.get("primary_metric", "aggregate_score"),
            genome_type=genome_type,
            baseline_ref=raw.get("baseline_ref"),
            subsystem_manifest=raw.get("subsystem_manifest"),
            proxy_manifest=raw.get("proxy_manifest"),
            holdout_manifest=raw.get("holdout_manifest"),
            providers_config=raw.get("providers_config"),
            mutation_output=raw.get("mutation_output"),
            eval_cwd=raw.get("eval_cwd"),
            eval_timeout=raw.get("eval_timeout", 120),
            eval_env=raw.get("eval_env", {}),
        )

    def resolve_seed_path(self, task_dir: Path) -> Path:
        if not self.seed_file:
            raise ValueError("task.json does not define seed_file for this genome type")
        return self._resolve_input_path(task_dir, self.seed_file)

    def resolve_context_paths(self, task_dir: Path) -> list[Path]:
        return [self._resolve_input_path(task_dir, f) for f in self.context_files]

    def resolve_mutable_paths(self, task_dir: Path) -> list[Path]:
        return [self._resolve_input_path(task_dir, f) for f in self.mutable_files]

    def resolve_reference_paths(self, task_dir: Path) -> list[Path]:
        return [self._resolve_input_path(task_dir, f) for f in self.reference_files]

    def resolve_eval_cwd(self, task_dir: Path) -> Path:
        if self.eval_cwd:
            return self._resolve_input_path(task_dir, self.eval_cwd)
        if self.genome_type == "search_replace_patchset":
            return task_dir.parent.resolve()
        return task_dir.resolve()

    def resolve_subsystem_manifest_path(self, task_dir: Path) -> Path:
        if not self.subsystem_manifest:
            raise ValueError("task.json does not define subsystem_manifest")
        return self._resolve_input_path(task_dir, self.subsystem_manifest)

    def resolve_providers_config_path(self, task_dir: Path) -> Path:
        if not self.providers_config:
            raise ValueError("task.json does not define providers_config")
        return self._resolve_input_path(task_dir, self.providers_config)

    def resolve_mutation_output_path(self, task_dir: Path, run_id: str, candidate_id: str) -> Path:
        template = self.mutation_output or "{candidate_id}/mutation_blocks.txt"
        rendered = template.format(run_id=run_id, run_name=run_id, candidate_id=candidate_id)
        rel = Path(rendered)
        if rel.is_absolute():
            return rel.resolve()
        if rendered.startswith(("autoresearch/", "scripts/", "src/", "tests/")):
            return (task_dir.parent / rel).resolve()
        return (task_dir / rel).resolve()

    def is_patchset_genome(self) -> bool:
        return self.genome_type == "search_replace_patchset"

    def _resolve_input_path(self, task_dir: Path, relpath: str) -> Path:
        relative = Path(relpath)
        if relative.is_absolute():
            return relative.resolve()
        primary = (task_dir / relative).resolve()
        if primary.exists():
            return primary
        repo_relative = (task_dir.parent / relative).resolve()
        if repo_relative.exists() or relpath.startswith(("autoresearch/", "scripts/", "src/", "tests/")):
            return repo_relative
        return primary
