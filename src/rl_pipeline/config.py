"""Project settings that do not duplicate the native GRPO configuration."""

from dataclasses import dataclass

REWARDS = {"fixture", "task", "eig", "success", "speed", "information", "shuffled"}
# Rewards with a per-move form whose task part is arm B's (SpeedReward.move_rewards); only
# these support per-move credit.
PER_MOVE_REWARDS = {"speed", "information"}
# per_game: TRL's own advantage, one per sample. state_value: M4, one credit per move from a
# running table of state values (E13; notebooks/experiments/README.md, section 4).
CREDITS = {"per_game", "state_value"}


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
    # How the trainer assigns credit. state_value replaces TRL's per-sample advantage with M4,
    # A_t = r_t + V(k_{t+1}) - V(k_t) + b_t, spread over each move's tokens. V is the task
    # reward-to-go by candidates left, from the samples of the current update and the
    # value_window_updates - 1 before it, leaving the scored game out, with rare states
    # pooled until each value rests on value_min_moves moves of other games.
    credit: str = "per_game"
    value_window_updates: int = 4
    value_min_moves: int = 30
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
    backup_dir: str | None = None
    hub_repo: str | None = None
    backup_rollouts: bool = True
    tensorboard_flush_seconds: int = 10

    def __post_init__(self) -> None:
        if min(self.game_count, self.max_moves, self.max_action_tokens, self.lora_rank) < 1:
            raise ValueError("Game counts, token limits, and LoRA rank must be positive.")
        if self.reward not in REWARDS:
            raise ValueError(f"Choose a reward from {sorted(REWARDS)}.")
        if self.credit not in CREDITS:
            raise ValueError(f"Choose a credit rule from {sorted(CREDITS)}.")
        if self.credit == "state_value" and self.reward not in PER_MOVE_REWARDS:
            raise ValueError(f"State-value credit needs a reward from {sorted(PER_MOVE_REWARDS)}.")
        if min(self.value_window_updates, self.value_min_moves) < 1:
            raise ValueError("The value window and the moves behind each value must be positive.")
        if not 0 < self.information_discount <= 1:
            raise ValueError("The information discount must be in (0, 1].")
        if self.free_form_questions and not self.parser_model:
            raise ValueError("Free-form questions require an API parser model.")
        if self.dataset_path.endswith(".jsonl") and not self.profile_audit_path:
            raise ValueError("A manifest dataset_path needs profile_audit_path for its schema.")
        if self.variant not in {"named", "anonymous"}:
            raise ValueError("Choose the named or anonymous variant.")
