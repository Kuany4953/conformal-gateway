"""Engines that turn a request into repeated tool-call samples."""

from gateway.engines.base import Engine
from gateway.engines.mock import MockEngine

__all__ = ["Engine", "MockEngine"]
