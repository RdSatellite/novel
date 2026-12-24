# package gmc defines the GameMaster-Controlled Narrator

from .loop import GMCLoop
from .exit import ExitNode, ExitReason


__all__ = [
    "GMCLoop",
    "ExitNode", "ExitReason"
]
