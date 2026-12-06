"""Project settings that do not duplicate the native GRPO configuration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RunConfig:
    """Notebook-friendly settings. None selects the local tiny policy.

    dataset_path is either a fixture table (.json) or a Zoo manifest (games.jsonl). A
    manifest also needs profile_audit_path, and uses split, candidate_count and variant to
    choose its games; game_seed applies only to the fixture.
    """

    dataset_path: str = "tests/fixtures/animals.json"
    profile_audit_path: str | None = None  # Manifest only: data/processed/<name>/profile_audit.json
    split: str = "train"  # Manifest only.
    candidate_count: int = 16  # Manifest only.
    variant: str = "anonymous"  # Manifest only: "named" or "anonymous".
    model_name: str | None = None
    model_revision: str = "main"
    game_count: int = 8
    game_seed: int = 123
    max_moves: int = 6
    max_action_tokens: int = 1
    max_context_tokens: int = 2048
    reward: str = "fixture"
    move_cost: float = 0.02
    information_weight: float = 0.1  # Used only by the "eig" reward.
    lora_rank: int = 4
    lora_alpha: int = 8
    lora_targets: tuple[str, ...] = ()
    parser_model: str | None = None
    parser_concurrency: int = 2
    parser_requests_per_minute: float = 30
    parser_max_attempts: int = 2
    free_form_questions: bool = False
    backup_dir: str | None = None
    hub_repo: str | None = None
    backup_rollouts: bool = True
    tensorboard_flush_seconds: int = 10

    def __post_init__(self) -> None:
        if min(self.game_count, self.max_moves, self.max_action_tokens, self.lora_rank) < 1:
            raise ValueError("Game counts, token limits, and LoRA rank must be positive.")
        if self.reward not in {"fixture", "task", "eig"}:
            raise ValueError("Choose fixture, task, or eig reward.")
        if self.free_form_questions and not self.parser_model:
            raise ValueError("Free-form questions require an API parser model.")
        if self.dataset_path.endswith(".jsonl") and not self.profile_audit_path:
            raise ValueError("A manifest dataset_path needs profile_audit_path for its schema.")
        if self.variant not in {"named", "anonymous"}:
            raise ValueError("Choose the named or anonymous variant.")
