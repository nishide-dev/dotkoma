"""Load and validate the TOML run configuration.

The config is the single source of truth for one run. Everything that affects
a generated video is folded into the job_id (see ``records.job_id``), and
everything that affects post-processing is folded into ``postprocess_id``.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .pixel_ops import expand as expand_pixel_ops
from .pixel_ops import validate as validate_pixel_ops


@dataclass(frozen=True)
class SourceConfig:
    kind: str  # "atlas" | "local"
    # atlas
    repo_id: str = "Angais/pixel-art-atlas-1.4m"
    revision: str = ""
    shards: tuple[str, ...] = ()
    # local: a directory with manifest.jsonl ({row_id, subject, caption, path})
    path: str = ""


@dataclass(frozen=True)
class SpritePick:
    subject: str
    actions: tuple[str, ...]
    row_id: int | None = None  # pin a specific sprite; otherwise lowest row_id wins
    count: int = 1  # how many distinct sprites of this subject to take
    # which prompt wordings of each action to run: "all" or indices into ActionConfig.prompts
    prompt_variants: str | tuple[int, ...] = (0,)


@dataclass(frozen=True)
class ActionConfig:
    """One motion. ``prompts`` holds alternative wordings of the same instruction.

    Variants are an experiment variable: compare acceptance rate per variant, then
    keep the best wording for mass generation. TOML accepts ``prompt = "..."`` as a
    shorthand for a single variant.
    """

    name: str
    prompts: tuple[str, ...] = ()
    motion: str = "global"  # "local" | "global": informational, used for coverage stats
    method: str = "template"  # how the prompts were written: "template" | "vlm" | ...
    # "video_model": Wan2.2 on the GPU. "pixel_ops": move the 16x16 sprite itself
    # (see pixel_ops.py); takes no prompts and never reaches the generate stage.
    generation_method: str = "video_model"
    pixel_ops: dict[str, Any] | None = None
    # method = "vlm": a VLM writes the motion per sprite (see plan.py). ``description``
    # tells it what the motion is; ``prompt_frame`` wraps its answer as {motion_text}.
    description: str = ""
    prompt_frame: str = ""

    def variant_indices(self, selection: str | tuple[int, ...]) -> tuple[int, ...]:
        if self.generation_method == "pixel_ops" or self.method == "vlm":
            return (0,)  # no fixed wording to vary
        if selection == "all":
            return tuple(range(len(self.prompts)))
        return tuple(selection)


@dataclass(frozen=True)
class LoraConfig:
    """A LoRA merged into the video model before generation (e.g. step distillation)."""

    repo: str
    file: str
    revision: str  # pinned commit: the LoRA is part of job_id
    target: str = "transformer"  # "transformer" | "transformer_2" (Wan2.2 A14B low-noise expert)
    weight: float = 1.0


@dataclass(frozen=True)
class PlanConfig:
    """The VLM that writes per-sprite motion instructions (actions with method = "vlm")."""

    backend: str = "qwen"  # "qwen" | "fake"
    model_id: str = "Qwen/Qwen3.5-9B"
    model_revision: str = ""  # pinned commit (the answers depend on it)
    max_new_tokens: int = 300
    image_scale: int = 16  # the 16x16 sprite is shown enlarged to 256x256
    instruction: str = ""  # "" = plan.DEFAULT_INSTRUCTION


@dataclass(frozen=True)
class JudgeConfig:
    """The VLM that checks finalized loops against their action (see judge.py)."""

    backend: str = "qwen"  # "qwen" | "fake"
    model_id: str = "Qwen/Qwen3.5-9B"
    model_revision: str = ""  # pinned commit (the answers depend on it)
    max_new_tokens: int = 200
    scale: int = 12  # each 16x16 panel is shown at 192x192
    max_frames: int = 8  # longer loops are subsampled evenly
    diff_row: str = "silhouette"  # "none" | "faded" | "silhouette": row marking changed pixels
    verdicts: tuple[str, ...] = ("candidate", "flagged")  # machine verdicts to judge
    instruction: str = ""  # "" = judge.DEFAULT_INSTRUCTION
    criteria: dict[str, str] = field(default_factory=dict)  # per action, overrides defaults
    quantization: str = "none"  # "none" | "int8" (bitsandbytes; a 27B model on a 40 GB GPU)


@dataclass(frozen=True)
class GenerationConfig:
    backend: str  # "diffusers" | "fake" | "none" (only pixel_ops actions)
    model_id: str = ""
    model_revision: str = "main"
    width: int = 1280
    height: int = 704
    num_frames: int = 49
    fps: int = 24
    steps: int = 40
    guidance: float = 5.0
    guidance_2: float | None = None  # Wan2.2 A14B low-noise stage; None = pipeline default
    negative_prompt: str = ""
    seed: int | None = None  # fixed seed; None derives one per (row_id, action)
    # true / "model": CPU offload per component; false / "none"; "resident": encode prompts
    # first, then keep both experts and the VAE on the GPU (needs ~30 GB with fp8 storage).
    # model / none are runtime choices; resident changes outputs slightly, so it is in job_id
    offload: bool | str = True
    # Tiled VAE decoding changes the decoded pixels slightly. Tiled is the baseline
    # (every pilot video was decoded tiled); full decoding adds "vae_decode" to job_id.
    vae_tiling: bool = True
    loras: tuple[LoraConfig, ...] = ()
    # "none" | "fp8_storage": keep transformer weights in float8, compute in bf16.
    # Changes the output slightly, so it is part of job_id.
    quantization: str = "none"
    # raw video encoding; yuv444p avoids chroma blur at sprite edges
    pix_fmt: str = "yuv444p"
    crf: int = 10


@dataclass(frozen=True)
class ReferenceConfig:
    scale: int = 24  # integer nearest-neighbour upscale of the 16x16 sprite
    key_colors: tuple[str, ...] = (
        "#00ff00",
        "#ff00ff",
        "#0000ff",
        "#00ffff",
        "#ffff00",
        "#ff0000",
    )


@dataclass(frozen=True)
class FinalizeConfig:
    num_frames: int = 6
    min_frames: int = 4
    max_frames: int = 8
    bg_tolerance: float = 60.0  # RGB distance to the measured background colour
    background: str = "per_frame"  # "per_frame" | "first_frame": where the key colour is measured
    coverage_threshold: float = 0.5  # foreground share of a cell to become opaque
    # "source+stable": the sprite's palette plus new colours that recur across the loop
    # (see imaging.stable_new_colors); "source": the sprite's palette only; "none"
    palette: str = "source+stable"
    new_color_distance: float = 80.0  # RGB distance from every source colour to count as new
    new_color_min_frame_share: float = 0.5  # share of frames a new colour must appear in
    new_color_min_pixels: int = 2  # pixels of it a frame needs for the colour to count there
    preview_scale: int = 8
    # soft-check thresholds
    loop_jump_factor: float = 2.5
    edge_cut_fraction: float = 0.02
    # local motions (an arm, steam, a flame) may poke slightly out of the 16x16 grid;
    # up to this share it is a note ("edge_overflow"), not the edge_cut flag
    # None: max(0.06, edge_cut_fraction), so configs that raised edge_cut_fraction still load
    edge_cut_local_fraction: float | None = None
    background_unstable_fraction: float = 0.05
    identity_drift_threshold: float = 0.3  # see finalize.identity_drift
    # low_motion: median pixels changed per step of the loop below this (pilot 03:
    # near-static clips 0-1.5, the faintest usable flicker 5.5)
    low_motion_pixels: float = 3.0
    # detail_lost: more source pixels than this missing from every frame after the first
    # (see finalize.lost_detail; pilot 03: a vanished cookie 19, usable clips <= 4)
    detail_lost_pixels: int = 5
    identity_max_shift: int = 4

    def local_edge_limit(self) -> float:
        if self.edge_cut_local_fraction is None:
            return max(0.06, self.edge_cut_fraction)
        return self.edge_cut_local_fraction


@dataclass(frozen=True)
class SplitConfig:
    val: float = 0.1
    test: float = 0.1
    salt: str = "dotkoma-v1"


@dataclass(frozen=True)
class Config:
    version: str
    run_name: str
    work_dir: Path
    source: SourceConfig
    sprites: tuple[SpritePick, ...]
    actions: dict[str, ActionConfig]
    generation: GenerationConfig
    reference: ReferenceConfig
    finalize: FinalizeConfig
    split: SplitConfig
    config_path: Path = field(default=Path("."))
    plan: PlanConfig | None = None

    @property
    def run_dir(self) -> Path:
        return self.work_dir / self.run_name

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["work_dir"] = str(self.work_dir)
        d["config_path"] = str(self.config_path)
        return d


class ConfigError(ValueError):
    pass


def _tuple(v: Any) -> tuple:
    return tuple(v) if v is not None else ()


def _action(name: str, spec: dict) -> ActionConfig:
    spec = dict(spec)
    if "prompt" in spec and "prompts" in spec:
        raise ConfigError(f"action {name!r}: set either prompt or prompts, not both")
    if "prompt" in spec:
        spec["prompts"] = [spec.pop("prompt")]
    prompts = _tuple(spec.pop("prompts", None))
    method = spec.get("generation_method", "video_model")
    if method == "video_model" and spec.get("method") == "vlm":
        if prompts:
            raise ConfigError(f"action {name!r}: method = 'vlm' takes no prompts")
        if not spec.get("description"):
            raise ConfigError(f"action {name!r}: method = 'vlm' needs a description")
        frame = spec.get("prompt_frame", "")
        if "{motion_text}" not in frame:
            raise ConfigError(f"action {name!r}: prompt_frame must contain {{motion_text}}")
        try:
            frame.format(subject="", caption="", motion_text="")
        except (KeyError, IndexError, ValueError) as e:
            raise ConfigError(f"action {name!r}: prompt_frame: bad placeholder {e}") from e
    elif method == "video_model":
        if not prompts:
            raise ConfigError(f"action {name!r}: needs at least one prompt")
        if "pixel_ops" in spec:
            raise ConfigError(f"action {name!r}: pixel_ops needs generation_method = 'pixel_ops'")
    elif method == "pixel_ops":
        if prompts:
            raise ConfigError(f"action {name!r}: pixel_ops actions take no prompts")
        err = validate_pixel_ops(spec.get("pixel_ops") or {})
        if err:
            raise ConfigError(f"action {name!r}: {err}")
    else:
        raise ConfigError(f"action {name!r}: unknown generation_method {method!r}")
    return ActionConfig(name=name, prompts=prompts, **spec)


def _generation(spec: dict) -> GenerationConfig:
    spec = dict(spec)
    spec["loras"] = tuple(LoraConfig(**lora) for lora in spec.get("loras", []))
    return GenerationConfig(**spec)


def _variants(v: Any) -> str | tuple[int, ...]:
    if v == "all":
        return "all"
    if isinstance(v, list) and v and all(isinstance(i, int) for i in v):
        return tuple(v)
    raise ConfigError(f'prompt_variants must be "all" or a non-empty list of ints, got {v!r}')


def load_config(path: str | Path, work_dir: str | Path | None = None) -> Config:
    path = Path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)

    try:
        run = raw.get("run", {})
        src = dict(raw["source"])
        src["shards"] = _tuple(src.get("shards"))
        source = SourceConfig(**src)
        if source.kind == "local" and source.path:
            # resolve relative to the config file so tests/CI work from any cwd
            p = Path(source.path)
            if not p.is_absolute():
                source = SourceConfig(**{**src, "path": str((path.parent / p).resolve())})

        actions = {name: _action(name, spec) for name, spec in raw["actions"].items()}
        sprites = tuple(
            SpritePick(
                subject=s["subject"],
                actions=_tuple(s["actions"]),
                row_id=s.get("row_id"),
                count=s.get("count", 1),
                prompt_variants=_variants(s.get("prompt_variants", [0])),
            )
            for s in raw["sprites"]
        )
        ref = dict(raw.get("reference", {}))
        if "key_colors" in ref:
            ref["key_colors"] = _tuple(ref["key_colors"])
        cfg = Config(
            version=raw["version"],
            run_name=run.get("name", path.stem),
            work_dir=Path(work_dir or run.get("work_dir", "work")),
            source=source,
            sprites=sprites,
            actions=actions,
            generation=_generation(raw.get("generation", {"backend": "none"})),
            reference=ReferenceConfig(**ref),
            finalize=FinalizeConfig(**raw.get("finalize", {})),
            split=SplitConfig(**raw.get("split", {})),
            config_path=path,
            plan=PlanConfig(**raw["plan"]) if "plan" in raw else None,
        )
    except (KeyError, TypeError) as e:
        raise ConfigError(f"{path}: invalid config: {e}") from e

    _validate(cfg)
    return cfg


def load_judge_config(path: str | Path) -> JudgeConfig:
    """``[judge]`` of a standalone TOML (the judge runs over several run dirs)."""
    path = Path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)
    try:
        spec = dict(raw["judge"])
        if "verdicts" in spec:
            spec["verdicts"] = _tuple(spec["verdicts"])
        j = JudgeConfig(**spec)
    except (KeyError, TypeError) as e:
        raise ConfigError(f"{path}: invalid judge config: {e}") from e
    if j.backend not in ("qwen", "fake"):
        raise ConfigError(f"unknown judge.backend {j.backend!r}")
    if j.backend == "qwen" and not re.fullmatch(r"[0-9a-f]{40}", j.model_revision):
        raise ConfigError("judge.model_revision must be a pinned 40-char commit")
    if not set(j.verdicts) <= {"candidate", "flagged", "reject"} or not j.verdicts:
        raise ConfigError(f"judge.verdicts must be candidate / flagged / reject, got {j.verdicts}")
    for k in ("scale", "max_frames", "max_new_tokens"):
        v = getattr(j, k)
        if not isinstance(v, int) or isinstance(v, bool) or v < (2 if k == "max_frames" else 1):
            raise ConfigError(f"judge.{k} must be an integer >= 1 (max_frames >= 2), got {v!r}")
    if j.diff_row not in ("none", "faded", "silhouette"):
        raise ConfigError(f"judge.diff_row must be none / faded / silhouette, got {j.diff_row!r}")
    if not all(isinstance(v, str) and v for v in j.criteria.values()):
        raise ConfigError("judge.criteria values must be non-empty strings")
    if j.quantization not in ("none", "int8"):
        raise ConfigError(f"judge.quantization must be none / int8, got {j.quantization!r}")
    if j.instruction:
        try:
            j.instruction.format(subject="", action="", criteria="", n=0, changes="")
        except (KeyError, IndexError, ValueError) as e:
            raise ConfigError(f"judge.instruction: bad placeholder {e}") from e
    return j


def number(v) -> bool:
    """A real number from TOML (bool is an int in Python, but not a valid threshold)."""
    return isinstance(v, int | float) and not isinstance(v, bool)


def _validate(cfg: Config) -> None:
    if cfg.source.kind not in ("atlas", "local"):
        raise ConfigError(f"unknown source.kind {cfg.source.kind!r}")
    if cfg.source.kind == "atlas" and not cfg.source.revision:
        raise ConfigError("source.revision must pin a dataset commit for atlas sources")
    if cfg.generation.backend not in ("diffusers", "fake", "none"):
        raise ConfigError(f"unknown generation.backend {cfg.generation.backend!r}")
    vlm = sorted(
        {
            a
            for p in cfg.sprites
            for a in p.actions
            if a in cfg.actions and cfg.actions[a].method == "vlm"
        }
    )
    if vlm and cfg.plan is None:
        raise ConfigError(f"actions {vlm} use method = 'vlm' and need a [plan] section")
    if cfg.plan is not None:
        if cfg.plan.backend not in ("qwen", "fake"):
            raise ConfigError(f"unknown plan.backend {cfg.plan.backend!r}")
        if cfg.plan.backend == "qwen" and not re.fullmatch(
            r"[0-9a-f]{40}", cfg.plan.model_revision
        ):
            raise ConfigError("plan.model_revision must be a pinned 40-char commit")
        if cfg.plan.instruction:
            try:
                cfg.plan.instruction.format(subject="", caption="", action="", description="")
            except (KeyError, IndexError, ValueError) as e:
                raise ConfigError(f"plan.instruction: bad placeholder {e}") from e
    if cfg.generation.backend == "none":
        video = sorted(
            {
                a
                for p in cfg.sprites
                for a in p.actions
                if a in cfg.actions and cfg.actions[a].generation_method == "video_model"
            }
        )
        if video:
            raise ConfigError(f"actions {video} need a [generation] backend")
    for pick in cfg.sprites:
        for a in pick.actions:
            if a not in cfg.actions:
                raise ConfigError(f"sprite {pick.subject!r} uses undefined action {a!r}")
            if cfg.actions[a].generation_method == "pixel_ops" or cfg.actions[a].method == "vlm":
                continue  # no fixed prompts to pick variants from
            n = len(cfg.actions[a].prompts)
            bad = [
                i for i in cfg.actions[a].variant_indices(pick.prompt_variants) if not 0 <= i < n
            ]
            if bad:
                raise ConfigError(
                    f"sprite {pick.subject!r}: action {a!r} has {n} prompts, no variant {bad}"
                )
    g, r = cfg.generation, cfg.reference
    if g.offload not in (True, False, "model", "none", "resident"):
        raise ConfigError(f"unknown generation.offload {g.offload!r}")
    if g.quantization not in ("none", "fp8_storage"):
        raise ConfigError(f"unknown generation.quantization {g.quantization!r}")
    for lora in g.loras:
        if lora.target not in ("transformer", "transformer_2"):
            raise ConfigError(f"lora {lora.file!r}: unknown target {lora.target!r}")
        if not re.fullmatch(r"[0-9a-f]{40}", lora.revision):
            raise ConfigError(f"lora {lora.file!r}: revision must be a pinned 40-char commit")
    if 16 * r.scale > min(g.width, g.height):
        raise ConfigError(f"16*scale={16 * r.scale} does not fit the {g.width}x{g.height} canvas")
    f = cfg.finalize
    if f.min_frames < 2:
        raise ConfigError("finalize.min_frames must be >= 2 (a loop needs at least two frames)")
    if not (f.min_frames <= f.num_frames <= f.max_frames):
        raise ConfigError("finalize.num_frames must lie in [min_frames, max_frames]")
    if f.edge_cut_local_fraction is not None and f.edge_cut_local_fraction < f.edge_cut_fraction:
        raise ConfigError("finalize.edge_cut_local_fraction must be >= edge_cut_fraction")
    if not (number(f.low_motion_pixels) and f.low_motion_pixels >= 0):
        raise ConfigError("finalize.low_motion_pixels must be a number >= 0")
    lost = f.detail_lost_pixels
    if not (isinstance(lost, int) and not isinstance(lost, bool) and lost >= 0):
        raise ConfigError("finalize.detail_lost_pixels must be an int >= 0")
    if f.background not in ("per_frame", "first_frame"):
        raise ConfigError(f"unknown finalize.background {f.background!r}")
    for a in cfg.actions.values():
        if a.pixel_ops is not None:
            n = len(expand_pixel_ops(a.pixel_ops)["offsets"])
            if not (f.min_frames <= n <= f.max_frames):
                raise ConfigError(
                    f"action {a.name!r}: {n} pixel_ops frames outside "
                    f"[{f.min_frames}, {f.max_frames}]"
                )
    if f.palette not in ("source+stable", "source", "none"):
        raise ConfigError(f"unknown finalize.palette {f.palette!r}")

    if not (number(f.new_color_distance) and 0 < f.new_color_distance <= 442):
        raise ConfigError("finalize.new_color_distance must be in (0, 442] (RGB distance)")
    share = f.new_color_min_frame_share
    if not (number(share) and 0 < share <= 1):
        raise ConfigError("finalize.new_color_min_frame_share must be in (0, 1]")
    px = f.new_color_min_pixels
    if not (isinstance(px, int) and not isinstance(px, bool) and 1 <= px <= 256):
        raise ConfigError("finalize.new_color_min_pixels must be an int in [1, 256]")
