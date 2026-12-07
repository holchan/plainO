"""Pure context foundations; importing plainO starts no runtime or provider."""

from .context import ContextItem, Passage, Record, Source, assemble, select

__all__ = ["ContextItem", "Passage", "Record", "Source", "assemble", "select"]
