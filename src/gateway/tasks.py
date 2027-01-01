"""A labelled task surface for calibration and benchmarking.

The tool catalogue mirrors a real marketplace MCP server: search, product
details, cart, checkout, shipping, profile and session auth. Utterances are
generated from templates with a controlled share of genuinely ambiguous
phrasings, because a calibration set with no hard cases would certify a
threshold that production traffic immediately violates.

These utterances are synthetic. They stand in for logged traffic so the
pipeline can be exercised end to end; swap in real labelled traces before
trusting any number this produces.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from gateway.types import ToolCall

TOOLS: tuple[str, ...] = (
    "search-products-tool",
    "product-details-tool",
    "cart-tool",
    "checkout-tool",
    "shipping-tool",
    "user-profile-tool",
    "vesoko-login",
    "vesoko-logout",
)

#: Tools whose effects are hard to undo. Surfaced so a caller can apply a
#: tighter budget to them; the core policy itself stays uniform.
IRREVERSIBLE: frozenset[str] = frozenset({"checkout-tool"})

_ITEMS = ("jollof spice mix", "shea butter", "kente cloth", "plantain chips", "ankara fabric")

# (template, correct tool, plausible wrong tool, base difficulty)
_TEMPLATES: tuple[tuple[str, str, str, float], ...] = (
    ("find me some {item}", "search-products-tool", "product-details-tool", 0.08),
    ("what's in stock for {item}", "search-products-tool", "product-details-tool", 0.22),
    ("tell me more about the {item}", "product-details-tool", "search-products-tool", 0.12),
    ("what do reviews say about {item}", "product-details-tool", "search-products-tool", 0.18),
    ("add {item} to my basket", "cart-tool", "checkout-tool", 0.07),
    ("take the {item} out of my cart", "cart-tool", "checkout-tool", 0.14),
    ("buy the {item} now", "checkout-tool", "cart-tool", 0.16),
    ("pay for what's in my cart", "checkout-tool", "cart-tool", 0.11),
    ("how much is delivery on {item}", "shipping-tool", "checkout-tool", 0.30),
    ("when would {item} arrive", "shipping-tool", "product-details-tool", 0.26),
    ("change my delivery address", "user-profile-tool", "shipping-tool", 0.34),
    ("update my phone number", "user-profile-tool", "vesoko-login", 0.10),
    ("sign me in", "vesoko-login", "user-profile-tool", 0.05),
    ("log me out", "vesoko-logout", "vesoko-login", 0.06),
    # Genuinely ambiguous: a careful human would also hesitate.
    ("i want the {item}", "cart-tool", "checkout-tool", 0.55),
    ("sort out my {item} order", "checkout-tool", "cart-tool", 0.60),
    ("check on {item}", "product-details-tool", "search-products-tool", 0.58),
    ("my address for the {item}", "user-profile-tool", "shipping-tool", 0.62),
)


@dataclass(frozen=True, slots=True)
class Task:
    """One labelled request: what was said, and what the right call was."""

    task_id: str
    utterance: str
    correct: ToolCall
    distractor: ToolCall
    difficulty: float

    @property
    def irreversible(self) -> bool:
        """Whether the correct action is hard to undo."""
        return self.correct.tool in IRREVERSIBLE


def generate_tasks(n: int, seed: int = 0) -> list[Task]:
    """Build ``n`` labelled tasks deterministically from ``seed``."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    # S311: a seeded simulator, not a source of secrets.
    rng = random.Random(seed)  # noqa: S311
    tasks: list[Task] = []
    for i in range(n):
        template, correct_tool, wrong_tool, base = _TEMPLATES[rng.randrange(len(_TEMPLATES))]
        item = _ITEMS[rng.randrange(len(_ITEMS))]
        utterance = template.format(item=item)
        # Jitter difficulty so the score distribution is continuous rather
        # than a handful of spikes at the template values.
        difficulty = min(0.95, max(0.02, rng.gauss(base, 0.08)))
        tasks.append(
            Task(
                task_id=f"t{i:05d}",
                utterance=utterance,
                correct=ToolCall(tool=correct_tool, args={"query": item}),
                distractor=ToolCall(tool=wrong_tool, args={"query": item}),
                difficulty=difficulty,
            )
        )
    return tasks


def split(
    tasks: list[Task], calib_frac: float = 0.5, seed: int = 0
) -> tuple[list[Task], list[Task]]:
    """Shuffle and split into calibration and evaluation halves."""
    if not 0.0 < calib_frac < 1.0:
        raise ValueError(f"calib_frac must lie in (0, 1), got {calib_frac}")
    shuffled = list(tasks)
    random.Random(seed).shuffle(shuffled)  # noqa: S311 - deterministic split, not a secret
    cut = int(len(shuffled) * calib_frac)
    return shuffled[:cut], shuffled[cut:]


def task_from_utterance(utterance: str) -> Task:
    """Build a Task for a live, unlabelled request.

    Serving traffic has no ground truth, so the ``correct`` and ``distractor``
    fields carry no authority here: a real engine ignores them entirely. They
    exist so the mock engine can still simulate a plausible sample path for an
    arbitrary utterance, which keeps the demo path identical to the served
    path. Derivation is deterministic, so the same utterance always behaves
    the same way.
    """
    if not utterance.strip():
        raise ValueError("utterance must not be empty")
    digest = hashlib.sha256(utterance.encode()).digest()
    idx = digest[0] % len(_TEMPLATES)
    _, correct_tool, wrong_tool, base = _TEMPLATES[idx]
    difficulty = min(0.95, max(0.02, base + (digest[1] / 255.0 - 0.5) * 0.2))
    return Task(
        task_id=f"live-{digest.hex()[:12]}",
        utterance=utterance,
        correct=ToolCall(tool=correct_tool, args={"query": utterance}),
        distractor=ToolCall(tool=wrong_tool, args={"query": utterance}),
        difficulty=difficulty,
    )
