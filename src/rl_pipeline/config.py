"""Project settings that do not duplicate the native GRPO configuration."""

from dataclasses import dataclass

REWARDS = {"fixture", "task", "eig", "success", "speed", "information", "shuffled"}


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
    # fixture, task and eig are the starter rewards. success (T), speed (B), information
    # (I, or U with information_discount = 1) and shuffled (S) are the research arms.
    reward: str = "fixture"
    move_cost: float = 0.02
    information_weight: float = 0.1  # eig: per bit of EIG; information/shuffled: lambda.
    information_discount: float = 0.95  # delta; information and shuffled only.
    shuffle_seed: int = 0  # Seeds the S-arm permutation of the information term.
    # A saved PEFT adapter (for example SFT) merged into the base before the RL adapter is
    # added, so the reference policy (RL adapter disabled) is this warm start.
    start_adapter: str | None = None
    lora_rank: int = 4
    lora_alpha: int = 8
    lora_targets: tuple[str, ...] = ()
    parser_model: str | None = None
    parser_concurrency: int = 2
    parser_requests_per_minute: float = 30
    parser_max_attempts: int = 2
    free_form_questions: bool = False
    # Each feedback turn also lists the candidates still possible (TableGameEnvironment's
    # show_remaining). Off by default: the earlier runs never showed the list.
    show_remaining: bool = False
    # Which groups an update trains on (E12). "none" trains on every group the trainer
    # plays. "mixed" keeps only groups with at least one win and one loss, and refills the
    # update from reserve games (build_trainer's reserve_games) until it holds as many
    # mixed groups as it was given; DAPO's dynamic sampling (Yu et al., 2025).
    group_filter: str = "none"
    # "mixed" only: at most this many groups are played for one update. If fewer mixed
    # groups were found by then, the update is filled with the earliest unmixed groups,
    # and the trainer logs how many (filter/groups_filled).
    filter_cap_groups: int = 64
    backup_dir: str | None = None
    hub_repo: str | None = None
    backup_rollouts: bool = True
    tensorboard_flush_seconds: int = 10

    def __post_init__(self) -> None:
        if min(self.game_count, self.max_moves, self.max_action_tokens, self.lora_rank) < 1:
            raise ValueError("Game counts, token limits, and LoRA rank must be positive.")
        if self.reward not in REWARDS:
            raise ValueError(f"Choose a reward from {sorted(REWARDS)}.")
        if not 0 < self.information_discount <= 1:
            raise ValueError("The information discount must be in (0, 1].")
        if self.free_form_questions and not self.parser_model:
            raise ValueError("Free-form questions require an API parser model.")
        if self.dataset_path.endswith(".jsonl") and not self.profile_audit_path:
            raise ValueError("A manifest dataset_path needs profile_audit_path for its schema.")
        if self.variant not in {"named", "anonymous"}:
            raise ValueError("Choose the named or anonymous variant.")
        if self.group_filter not in {"none", "mixed"}:
            raise ValueError("Choose the group filter 'none' or 'mixed'.")
        if self.filter_cap_groups < 1:
            raise ValueError("The group filter's cap must be at least one group.")
