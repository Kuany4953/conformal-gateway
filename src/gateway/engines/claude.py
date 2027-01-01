"""The production engine: an ensemble of prompt framings, scored by agreement.

A note on where the diversity comes from. Self-consistency scoring normally
samples one prompt at a non-zero temperature, but the Anthropic SDK in use
here (2.x) exposes no sampling controls on ``messages.create`` at all -- no
temperature, no top-p. Rather than reach for an undocumented escape hatch,
this engine draws its ensemble from a fixed set of semantically equivalent
system framings, used round-robin across the k samples.

That is arguably the better signal. Temperature disagreement measures
sampling noise; framing disagreement measures whether the routing decision is
robust to how the question was asked. A request that routes to three
different tools depending on phrasing is genuinely ambiguous, and that is
exactly what the gateway should escalate.
"""

from __future__ import annotations

import json
import os
from typing import Any

from gateway.tasks import TOOLS, Task
from gateway.types import ToolCall

#: Semantically equivalent framings. A robust request routes the same way
#: under all of them; an ambiguous one does not.
FRAMINGS: tuple[str, ...] = (
    "You route a marketplace shopper's request to exactly one tool. "
    "Call the single tool that best serves the request. Do not explain.",
    "Select the one marketplace tool that handles the shopper's request. "
    "Invoke exactly one tool and give no commentary.",
    "A shopper has sent the message below. Call the single tool that fulfils "
    "what they are asking for. One tool only.",
    "Act as a marketplace request router. Choose precisely one tool for the "
    "shopper's message and call it. No explanation.",
)

#: Returned when the model declines to call any tool.
NO_TOOL = "__no_tool__"


def _tool_schema() -> list[dict[str, Any]]:
    """Advertise the marketplace tool surface to the model."""
    return [
        {
            "name": name,
            "description": f"Marketplace operation: {name}.",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
        for name in TOOLS
    ]


class ClaudeEngine:
    """Samples tool choices from Claude across a fixed ensemble of framings."""

    def __init__(
        self,
        model: str = "claude-haiku-5-5",
        api_key: str | None = None,
        framings: tuple[str, ...] = FRAMINGS,
        max_tokens: int = 256,
    ) -> None:
        """
        Args:
            model: Model id to query.
            api_key: Overrides ``ANTHROPIC_API_KEY``.
            framings: Semantically equivalent system prompts forming the
                ensemble. At least two are needed for the consensus score to
                carry any information.
            max_tokens: Cap per response.

        Raises:
            ValueError: If fewer than two framings are supplied.
            RuntimeError: If no API key is available.
        """
        if len(framings) < 2:
            raise ValueError("at least two framings are needed for a consensus score")
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        from anthropic import Anthropic  # imported lazily: optional dependency

        self._client = Anthropic(api_key=key)
        self._model = model
        self._framings = framings
        self._max_tokens = max_tokens

    @property
    def name(self) -> str:
        """Identifier recorded in artifacts."""
        return f"claude({self._model},framings={len(self._framings)})"

    def sample(self, task: Task, n_samples: int) -> list[ToolCall]:
        """Draw ``n_samples`` tool choices, cycling through the framings."""
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        calls: list[ToolCall] = []
        for i in range(n_samples):
            response = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=self._framings[i % len(self._framings)],
                tools=_tool_schema(),  # type: ignore[arg-type]
                messages=[{"role": "user", "content": task.utterance}],
            )
            calls.append(self._first_tool_call(response))
        return calls

    @staticmethod
    def _first_tool_call(response: Any) -> ToolCall:  # noqa: ANN401 - SDK response type
        """Extract the first tool use, or record a refusal as its own call.

        A refusal is a real outcome, not an error to swallow: it disagrees
        with every genuine tool choice and so correctly drives the consensus
        score down.
        """
        for block in response.content:
            if getattr(block, "type", None) == "tool_use":
                raw = block.input
                args = raw if isinstance(raw, dict) else json.loads(str(raw))
                return ToolCall(tool=str(block.name), args=dict(args))
        return ToolCall(tool=NO_TOOL, args={})
