"""Local fixture construction and reusable policy loading/generation."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    GenerationConfig,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
)

from contracts import GeneratedTurn
from rl_pipeline.config import RunConfig


class PolicyBackend(ABC):
    """Generate from exact token prefixes, preserving their meaning for training."""

    @abstractmethod
    def generate_batch(
        self, prefixes: list[list[int]], *, max_new_tokens: int, rollout_ids: list[str]
    ) -> list[GeneratedTurn]:
        """Return one newly generated action for each prefix, in order.

        rollout_ids names the game each prefix belongs to, so a policy may keep work from
        an earlier call for the same game (see CachedTransformersPolicy).
        """

    def release(self) -> None:
        """Forget anything kept between calls. play_games calls it when it returns.

        The default keeps nothing between calls, so there is nothing to forget.
        """
        return None

    def batch_stats(self) -> dict[str, int]:
        """Token counts of the last call, for the rollout_wave log. Empty if not measured.

        fed_tokens counts every token position passed to the model, padding and blank
        slots included; blank_tokens counts the padding and blank slots among them.
        """
        return {}


class TransformersPolicy(PolicyBackend):
    """Use the trainer's current policy, never a separately loaded stale copy."""

    def __init__(
        self, model: Any, tokenizer: Any, *, temperature: float = 1.0, greedy: bool = False
    ) -> None:
        """Set greedy=True for deterministic decoding (evaluation and debugging only).

        Greedy decoding always takes the most likely token, so the same model, prompt, and
        game give the same rollout. GRPO training must sample, because its probability
        ratios assume actions were drawn from the policy; the trainer never sets greedy.
        The stored log probabilities are the model's own (temperature 1) probabilities of
        the chosen tokens.

        Raises:
            ValueError: If greedy is True and temperature is not 1.0.
        """
        if greedy and temperature != 1.0:
            raise ValueError("greedy decoding ignores temperature; leave it at 1.0")
        self.model = model
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.greedy = greedy
        self._stats: dict[str, int] = {}

    def batch_stats(self) -> dict[str, int]:
        return dict(self._stats)

    def generate_batch(
        self, prefixes: list[list[int]], *, max_new_tokens: int, rollout_ids: list[str]
    ) -> list[GeneratedTurn]:
        """Re-read every whole prefix; rollout_ids is not used (this is the reference path)."""
        width = max(map(len, prefixes))
        device = next(self.model.parameters()).device
        ids = torch.tensor(
            [[self.tokenizer.pad_token_id] * (width - len(prefix)) + prefix for prefix in prefixes],
            device=device,
        )
        attention = torch.tensor(
            [[0] * (width - len(prefix)) + [1] * len(prefix) for prefix in prefixes], device=device
        )
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.inference_mode():
                output = self.model.generate(
                    input_ids=ids,
                    attention_mask=attention,
                    # Do not inherit hidden repetition penalties or token filters from a model repo.
                    generation_config=GenerationConfig(
                        do_sample=not self.greedy,
                        max_new_tokens=max_new_tokens,
                        temperature=self.temperature,
                        top_k=None if self.greedy else 0,
                        top_p=1.0,
                        use_cache=True,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        return_dict_in_generate=True,
                        output_scores=True,
                    ),
                )
                generated = output.sequences[:, width:]
                scores = torch.stack(output.scores, dim=1).float().log_softmax(dim=-1)
                selected = scores.gather(-1, generated.unsqueeze(-1)).squeeze(-1)
                results = []
                for index in range(len(prefixes)):
                    tokens = generated[index].tolist()
                    if self.tokenizer.eos_token_id in tokens:
                        tokens = tokens[: tokens.index(self.tokenizer.eos_token_id) + 1]
                    results.append(
                        GeneratedTurn(
                            self.tokenizer.decode(tokens, skip_special_tokens=True),
                            tokens,
                            selected[index, : len(tokens)].tolist(),
                        )
                    )
                # generate reads the left-padded prefixes once, then feeds one column per
                # later step for every row, including rows that have already ended.
                steps = generated.shape[1]
                rows = len(prefixes)
                self._stats = {
                    "fed_tokens": rows * width + rows * (steps - 1),
                    "blank_tokens": sum(width - len(prefix) for prefix in prefixes)
                    + sum((steps - 1) - min(len(r.token_ids), steps - 1) for r in results),
                }
                return results
        finally:
            self.model.train(was_training)


class CachedTransformersPolicy(PolicyBackend):
    """Keep each game's KV cache across moves, so every token is read by the model once.

    TransformersPolicy re-reads the whole prompt and history at every move. This class
    keeps one batch cache for the games of one play_games call and feeds only the tokens
    each game gained since the previous call: the end of the last action, the feedback
    turn, and then one sampled token per step.

    Rows of the batch gain different numbers of tokens, so new chunks are left-padded and
    rows that end their turn early receive pad tokens on later steps. Those padding and
    blank slots get attention mask 0, and every real token gets an explicit position (its
    index among the row's real tokens), so each game is computed as if it were alone. A
    game that has ended is removed from the cache when the next call does not include it.

    The sampled tokens and their log probabilities follow the same rule as
    TransformersPolicy: temperature only, no top-k or top-p, and the stored log probability
    is log_softmax(logits / temperature) of the chosen token. Tests check them against a
    plain forward pass within 1e-5 (fp32).
    """

    def __init__(
        self, model: Any, tokenizer: Any, *, temperature: float = 1.0, greedy: bool = False
    ) -> None:
        """Set greedy=True for deterministic decoding (evaluation and debugging only).

        Greedy decoding always takes the most likely token. GRPO training must sample,
        because its probability ratios assume actions were drawn from the policy; the
        trainer never sets greedy.

        Raises:
            ValueError: If greedy is True and temperature is not 1.0.
        """
        if greedy and temperature != 1.0:
            raise ValueError("greedy decoding ignores temperature; leave it at 1.0")
        self.model = model
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.greedy = greedy
        self._stats: dict[str, int] = {}
        self.release()

    def release(self) -> None:
        """Drop the cache and the record of which tokens it holds."""
        self._cache: DynamicCache | None = None
        # [rows, columns] mask over every cached column: 1 for real tokens, 0 for padding
        # and blank slots.
        self._mask: torch.Tensor | None = None
        # Rollout ID of each cache row, in row order.
        self._order: list[str] = []
        # Per rollout, the real tokens the cache holds, in order.
        self._tokens: dict[str, list[int]] = {}

    def batch_stats(self) -> dict[str, int]:
        return dict(self._stats)

    def _pick(self, log_probs: torch.Tensor) -> torch.Tensor:
        """Choose one token per row: the most likely one, or a sample from log_probs."""
        if self.greedy:
            return log_probs.argmax(-1)
        return torch.multinomial(log_probs.exp(), 1).squeeze(-1)

    def _new_chunks(self, prefixes: list[list[int]], rollout_ids: list[str]) -> list[list[int]]:
        """Check the call against the cache and return the tokens each row has not read yet.

        Everything is checked before the cache is changed, so a rejected call leaves the
        cache as it was.
        """
        if len(set(rollout_ids)) != len(rollout_ids):
            raise ValueError(f"duplicate rollout IDs in one call: {rollout_ids}")
        if self._cache is None:
            return [list(prefix) for prefix in prefixes]
        unknown = [rollout for rollout in rollout_ids if rollout not in self._tokens]
        if unknown:
            raise ValueError(
                f"unknown rollout(s) {unknown}: the cache holds {self._order}; "
                "call release() before starting new games"
            )
        chunks = []
        for prefix, rollout in zip(prefixes, rollout_ids, strict=True):
            cached = self._tokens[rollout]
            if prefix[: len(cached)] != cached or len(prefix) == len(cached):
                raise ValueError(
                    f"prefix of rollout {rollout!r} must extend the {len(cached)} tokens "
                    "already in the cache"
                )
            chunks.append(prefix[len(cached) :])
        return chunks

    def _forward(
        self, ids: list[list[int]], mask: list[list[int]], positions: list[list[int]]
    ) -> torch.Tensor:
        """Append one block of columns to the cache and return each row's last logits."""
        device = next(self.model.parameters()).device
        new_mask = torch.tensor(mask, device=device)
        self._mask = new_mask if self._mask is None else torch.cat([self._mask, new_mask], dim=1)
        output = self.model(
            input_ids=torch.tensor(ids, device=device),
            attention_mask=self._mask,
            position_ids=torch.tensor(positions, device=device),
            past_key_values=self._cache if self._cache is not None else DynamicCache(),
            use_cache=True,
            logits_to_keep=1,
        )
        self._cache = output.past_key_values
        logits: torch.Tensor = output.logits[:, -1]
        return logits

    def generate_batch(
        self, prefixes: list[list[int]], *, max_new_tokens: int, rollout_ids: list[str]
    ) -> list[GeneratedTurn]:
        """Return one action per prefix, reading only the tokens not already cached.

        Raises:
            ValueError: If rollout_ids repeats an ID, names a game the cache does not hold
                (while a cache exists), or a prefix does not extend that game's cached
                tokens.
        """
        pad = self.tokenizer.pad_token_id
        eos = self.tokenizer.eos_token_id
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.inference_mode():
                chunks = self._new_chunks(prefixes, rollout_ids)
                if self._cache is not None:
                    assert self._mask is not None
                    # Keep and reorder the rows to this call's order; ended games drop out.
                    rows = [self._order.index(rollout) for rollout in rollout_ids]
                    self._cache.batch_select_indices(torch.tensor(rows, device=self._mask.device))
                    self._mask = self._mask[rows]
                self._tokens = {rollout: self._tokens.get(rollout, []) for rollout in rollout_ids}
                self._order = list(rollout_ids)

                # Read the new chunks, left-padded to one width.
                width = max(map(len, chunks))
                ids, mask, positions = [], [], []
                for chunk, rollout in zip(chunks, rollout_ids, strict=True):
                    gap = width - len(chunk)
                    start = len(self._tokens[rollout])
                    ids.append([pad] * gap + chunk)
                    mask.append([0] * gap + [1] * len(chunk))
                    positions.append([0] * gap + list(range(start, start + len(chunk))))
                    self._tokens[rollout].extend(chunk)
                fed = len(chunks) * width
                blank = sum(width - len(chunk) for chunk in chunks)
                logits = self._forward(ids, mask, positions)

                tokens: list[list[int]] = [[] for _ in rollout_ids]
                chosen_log_probs: list[list[float]] = [[] for _ in rollout_ids]
                open_rows = [True] * len(rollout_ids)
                for step in range(max_new_tokens):
                    log_probs = (logits.float() / self.temperature).log_softmax(-1)
                    # Every row is sampled, as generate does; only open rows keep theirs.
                    picks = self._pick(log_probs)
                    picked_log_probs = log_probs.gather(-1, picks.unsqueeze(-1)).squeeze(-1)
                    took = list(open_rows)
                    for row, is_open in enumerate(took):
                        if is_open:
                            token = int(picks[row])
                            tokens[row].append(token)
                            chosen_log_probs[row].append(float(picked_log_probs[row]))
                            open_rows[row] = token != eos
                    if not any(open_rows) or step == max_new_tokens - 1:
                        # The last tokens are read at the start of the next call.
                        break
                    column = [[tokens[row][-1]] if took[row] else [pad] for row in range(len(took))]
                    column_mask = [[1] if took[row] else [0] for row in range(len(took))]
                    column_positions = [[len(self._tokens[rollout])] for rollout in rollout_ids]
                    for row, rollout in enumerate(rollout_ids):
                        if took[row]:
                            self._tokens[rollout].append(tokens[row][-1])
                    fed += len(took)
                    blank += took.count(False)
                    logits = self._forward(column, column_mask, column_positions)
                self._stats = {"fed_tokens": fed, "blank_tokens": blank}
                return [
                    GeneratedTurn(
                        self.tokenizer.decode(row_tokens, skip_special_tokens=True),
                        row_tokens,
                        row_log_probs,
                    )
                    for row_tokens, row_log_probs in zip(tokens, chosen_log_probs, strict=True)
                ]
        finally:
            self.model.train(was_training)


# ChatML, as Qwen2.5 renders system, user and assistant messages without tools. The tiny
# fixture uses it so tests exercise the same transcript layout as the real policy.
TINY_CHAT_TEMPLATE = (
    "{%- for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content']"
    " + '<|im_end|>\n' }}{%- endfor %}{%- if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}"
    "{%- endif %}"
)


def create_tiny_assets(path: Path, *, context_length: int) -> None:
    """Create a real small Transformer and tokenizer without network downloads.

    The tokenizer knows only the chat markers and the action IDs; every other word maps to
    [UNK]. Its end-of-turn token is <|im_end|>, as in Qwen2.5, and it carries a ChatML chat
    template.
    """
    vocabulary = (
        ["[PAD]", "[UNK]", "<|im_start|>", "<|im_end|>"]
        + [f"Q{i}" for i in range(5)]
        + [f"G{i}" for i in range(32)]
    )
    raw = Tokenizer(WordLevel(dict(zip(vocabulary, range(len(vocabulary)), strict=True)), "[UNK]"))
    raw.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>"],
    )
    tokenizer.chat_template = TINY_CHAT_TEMPLATE
    tokenizer.padding_side = "left"
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocabulary),
            n_positions=context_length,
            n_ctx=context_length,
            n_embd=32,
            n_layer=2,
            n_head=2,
            bos_token_id=None,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
        )
    )
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def load_training_policy(run: RunConfig, assets: Path, *, dtype: torch.dtype) -> tuple[Any, Any]:
    """Load the common initialization and add only the trainable RL adapter."""
    source = run.model_name or str(assets)
    revision = run.model_revision if run.model_name else None
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(source, revision=revision, dtype=dtype)
    if run.start_adapter:
        # Fold the warm-start adapter into the base weights. The new RL adapter then starts
        # from the warm start, and disabling it (TRL's reference policy) gives the warm
        # start rather than the untouched base model.
        model = PeftModel.from_pretrained(model, run.start_adapter).merge_and_unload()
        # merge_and_unload leaves the warm adapter's config on the base model; without this,
        # PEFT treats the RL adapter below as a second adapter and warns.
        del model.peft_config
    targets = list(run.lora_targets) or (["q_proj", "v_proj"] if run.model_name else ["c_attn"])
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=run.lora_rank,
            lora_alpha=run.lora_alpha,
            target_modules=targets,
            lora_dropout=0.0,
            bias="none",
            fan_in_fan_out=model.config.model_type == "gpt2",
        ),
    )
    return model, tokenizer


def load_inference_policy(checkpoint: Path, *, device: str = "cpu") -> tuple[Any, Any]:
    """Load an exported adapter for evaluation without constructing a trainer."""
    import json

    root = checkpoint.parent
    metadata = json.loads((root / "run.json").read_text(encoding="utf-8"))
    run = RunConfig(**metadata["run"])
    source = run.model_name or str(root / "assets" / "tiny_base")
    model = AutoModelForCausalLM.from_pretrained(
        source,
        revision=(metadata["resolved_model_revision"] or run.model_revision)
        if run.model_name
        else None,
        dtype="auto",
    )
    model = PeftModel.from_pretrained(model, checkpoint, is_trainable=False).to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    tokenizer.padding_side = "left"
    return model, tokenizer
