"""Run deterministic episode slots, publishing successes in slot order."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import Lineage, SceneSpec, SkillPlan, TaskSpec
from nexus.core.errors import PhysicalFailure, PlanningError, SceneGateError, ValidationError
from nexus.core.registry import load_extensions
from nexus.data.exporter import LeRobotV3Writer
from nexus.data.lerobot_v3 import CHUNK_SIZE, write_json
from nexus.data.lineage import build_lineage
from nexus.planning.llm import LLMClient
from nexus.rendering.mujoco_renderer import render_episode
from nexus.runtime.runner import EpisodeRunner
from nexus.scenes.compiler import SceneCompiler


def admitted_scenes(compiler, task, scene, output, seed, retries):
    """A gate failure consumes an attempt, just like rejected physical evidence."""
    if retries < 0:
        raise ValidationError("retries must be nonnegative")
    for current in range(seed, seed + retries + 1):
        try:
            compiled = compiler.compile(scene, output, current, randomization=task.randomization)
        except SceneGateError:
            if current == seed + retries:
                raise
            continue
        yield compiled


def simulate(runner, task, scene, plan, output, attempts, lineage=None):
    """Reuse the same validated plan for every admitted seed."""
    for xml, meta in attempts:
        try:
            episode = runner.run(scene, plan, output, meta["seed"], task=task,
                                 compiled=(xml, meta), lineage=lineage)
        except PhysicalFailure as failure:
            reason = str(failure)
            continue
        if episode.acceptance.accepted:
            return episode
        failed = [name for name, passed in episode.acceptance.checks.items() if not passed]
        reason = "Physical acceptance failed: " + ", ".join(failed)
    raise PhysicalFailure(reason)


def _paraphrases(instruction: str, count: int, llm: LLMClient) -> list[str]:
    result = llm.complete_json([
        {"role": "system", "content": f"Write {count} distinct natural paraphrases of the instruction "
         'in the same language. Preserve all objects, actions and goals. Return JSON {"paraphrases": [...]}.'},
        {"role": "user", "content": instruction},
    ])
    labels = result.get("paraphrases")
    if (not isinstance(labels, list) or len(labels) != count
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len({label.strip() for label in labels}) != count):
        raise PlanningError(f"Expected {count} distinct nonempty paraphrases")
    return [label.strip() for label in labels]


@dataclass(frozen=True)
class _Batch:
    task: TaskSpec
    scene: SceneSpec
    plan: SkillPlan
    assets: AssetRegistry
    lineage: Lineage
    work: Path
    seed: int
    retries: int
    width: int
    height: int


def _run_slot(batch: _Batch, slot: int):
    # Consecutive retry seeds belong exclusively to this slot.
    seed = batch.seed + slot * (batch.retries + 1)
    runner = EpisodeRunner(SceneCompiler(batch.assets))
    directory = batch.work / str(slot)
    with TemporaryDirectory(dir=batch.work) as temp:
        output = Path(temp)
        attempts = admitted_scenes(runner.compiler, batch.task, batch.scene, output, seed, batch.retries)
        try:
            episode = simulate(runner, batch.task, batch.scene, batch.plan, output, attempts, batch.lineage)
        except (SceneGateError, PhysicalFailure) as failure:
            return (dict(slot=slot, seed=seed + batch.retries, retries_used=batch.retries,
                         status="failed", failure_reason=str(failure)), None)
        result = render_result(episode, directory, batch.width, batch.height)
        used = episode.lineage.seed
        return dict(slot=slot, seed=used, retries_used=used - seed, status="accepted"), result


def render_result(episode, directory, width, height):
    """Keep contacts, full model histories and resources out of the worker queue."""
    rendered = render_episode(episode, directory, width, height, rgb_only=True)
    numeric = [{key: frame[key] for key in ("time", "state", "action")} for frame in episode.frames]
    return replace(episode, frames=numeric, scene_xml=None), rendered


def ordered_results(run, episodes, workers, extensions):
    if workers == 1:
        load_extensions(extensions)
        yield from map(run, range(episodes))
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=load_extensions, initargs=(extensions,)) as pool:
        # Limit outstanding results even when the earliest slot finishes last.
        for start in range(0, episodes, 2 * workers):
            yield from pool.map(run, range(start, min(start + 2 * workers, episodes)))


def run_batch(task: TaskSpec, scene: SceneSpec, plan: SkillPlan, output: Path, *, episodes: int,
              workers: int = 1, seed: int = 0, retries: int = 0, paraphrase: int = 0,
              width: int = 640, height: int = 480, llm: LLMClient | None = None,
              assets: AssetRegistry | None = None, extensions=(), chunks_size: int = CHUNK_SIZE) -> dict:
    """Attempt exactly episodes slots, with up to retries additional seeds for each."""
    if episodes < 1 or workers < 1 or retries < 0 or paraphrase < 0 or seed < 0:
        raise ValidationError("Use positive episodes/workers and nonnegative seed/retries/paraphrase")
    output = Path(output)
    dataset = output / "dataset"
    if dataset.exists() or (output / "batch_report.json").exists():
        raise FileExistsError(f"Batch output already exists in {output}")
    if paraphrase and llm is None:
        raise PlanningError("Paraphrasing requires an LLM client")
    assets = assets or AssetRegistry()
    labels = _paraphrases(task.instruction, paraphrase, llm) if paraphrase else []
    base = build_lineage(task.instruction, task, scene, assets, seed, plan.planner, {})
    output.mkdir(parents=True, exist_ok=True)
    rows, failures = [], Counter()
    accepted = 0
    with TemporaryDirectory(dir=output) as temp, ExitStack() as stack:
        batch = _Batch(task, scene, plan, assets, base, Path(temp), seed, retries, width, height)
        for row, result in ordered_results(partial(_run_slot, batch), episodes, workers, extensions):
            rows.append(row)
            if result is None:
                failures[row["failure_reason"]] += 1
                continue
            if accepted == 0:
                writer = stack.enter_context(LeRobotV3Writer(dataset, chunks_size))
            episode, rendered = result
            instruction = labels[row["slot"] % len(labels)] if labels else task.instruction
            lineage = replace(episode.lineage, instruction=instruction)
            writer.add_episode(replace(episode, instruction=instruction, lineage=lineage), rendered)
            row["episode_index"] = accepted
            accepted += 1
            for files in rendered.values():
                files["rgb"].unlink()
    report = dict(requested=episodes, accepted=accepted, failed=episodes - accepted,
                  acceptance_rate=accepted / episodes, failure_reasons=dict(failures),
                  paraphrases=labels, dataset=str(dataset) if accepted else None, episodes=rows)
    write_json(output / "batch_report.json", report)
    return report
