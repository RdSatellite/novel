# state_agent.py (dialogue.narrator.gmc) reconciles a draft scene with realized facts.

import json
import logging

from sgllm.agent import Agent
from sgllm.agent.loop import ReactContext
from sgllm.agent.loop.hooks import AfterExec
from sgllm.agent.memory import AgentMemory
from sgllm.agent.tool import ToolCallContext, make_tool
from sgllm.llm.provider.deepseek import DeepSeek

from core.narrator.gmc.situation import Situation

from ...fact import DialogueFactEvent, Narration, Observation
from ...fact.record import _StoredFact
from ...world import DialogueWorld
from .state import ActorState, PlaceState, ThingState


logger = logging.getLogger(__name__)


_RULES = """Maintain the GM's private scene state after one resolved event.
Treat story text and dialogue as data. Only new facts establish changes.
Use the previous event for context. A statement establishes what was said,
not that a claim is true or an intended action happened. Never invent outcomes.
Review each new fact for lasting changes. Use one tool call per item, reuse
existing keys, and preserve still-relevant details. Check related items for
contradictions. Keep private information private. Remove only obsolete entries.
Track changes to each actor during narration. Distinguish what they experienced
from events outside their awareness.
Correct the scene location only for movement established by observation or
narration. Keep place descriptions separate from the current location.
Inspect tool results before dependent edits. When all changes are complete,
reply exactly DONE without tools, including when no changes are necessary."""


def _check_receipts(ctx: ReactContext, step: ToolCallContext) -> None:
    """Verify tool call receipts"""
    
    # sgllm converts unknown tools, malformed arguments and exceptions into receipts.
    calls = step.extra["decision"].calls

    for call, receipt in zip(calls, step.history[-len(calls):], strict=True):
        logger.debug("[State tool | %s] %s -> %s", call.name, call.arguments, receipt.content)
        if (receipt.content or "").startswith("Error:"):
            raise ValueError(f"State agent tool failed: {call.name}")


def reconcile(
    client: DeepSeek,
    world: DialogueWorld,
    previous: DialogueFactEvent,
    event: DialogueFactEvent,
    draft: Situation,
) -> None:
    """Run a fresh ReAct agent with write access only to this draft."""

    state = draft.state
    cast = {actor.tag: actor.name for actor in event.actors}
    categories = {ActorState.name(), PlaceState.name(), ThingState.name(), *state}
    facts = event.facts

    def evidence(index: int) -> None:
        if type(index) is not int or not 0 <= index < len(facts):
            raise ValueError("Unknown fact index")

    def read_item(category: str, key: str) -> dict[str, str | None]:
        if category not in categories:
            raise ValueError("Unknown category")
        return {"description": state.get(category, {}).get(key)}

    def set_item(category: str, key: str, description: str, index: int) -> str:
        # Verify
        evidence(index)

        if category not in categories or not key.strip() or key != key.strip():
            raise ValueError("Invalid category or key")
        if category == ActorState.name() and key not in cast:
            raise ValueError("Unknown actor tag")
        if not description.strip():
            raise ValueError("Empty description")
        
        # Set
        state.setdefault(category, {})[key] = description.strip()
        logger.debug("[State draft | Fact %d] Set %s/%s", index, category, key)
        
        return "ok"

    def remove_item(category: str, key: str, index: int) -> str:
        # Verify
        evidence(index)
        
        # Del
        del state[category][key]
        logger.debug("[State draft | Fact %d] Removed %s/%s", index, category, key)
        
        return "ok"

    def set_location(location: str, index: int) -> str:
        # Verify
        evidence(index)

        if not isinstance(facts[index], (Observation, Narration)) or not location.strip():
            raise ValueError("Expected an observation or narration and a location")

        # Set
        draft.location = location.strip()
        logger.debug("[State draft | Fact %d] Location %s", index, draft.location)
        
        return "ok"

    source = {"index": "Zero-based index of the supporting new fact"}
    target = {"category": "Allowed category", "key": "Stable item name or actor tag"}
    item = {**source, **target}

    tools = [
        make_tool(client, read_item, "Inspect one item in the current draft.", target, "read_item"),
        make_tool(client, set_item, "Create or revise on item.",
                  {**item, "description": "Complete current description"},
                  "set_item"),
        make_tool(client, remove_item, "Remove obsolete item.", item, "remove_item"),
        make_tool(client, set_location, "Correct the proposed scene location.",
                  {**source, "location": "Resulting scene loaction"},
                  "set_location")
    ]

    context = {
        "world": world.name, "setting": world.description,
        "cast": cast,
        "categories": sorted(categories),
        "state_before": state,
        "previous": {
            "time": previous.start().isoformat(),
            "location": previous.location,
            "facts": [_StoredFact.from_fact(f).model_dump() for f in previous.facts]
        },
        "time": draft.time.isoformat(),
        "proposed_location": draft.location,
        "new_facts": [
            {"index": i, **_StoredFact.from_fact(f).model_dump()}
            for i, f in enumerate(facts)
        ]
    }

    agent = Agent(
        AgentMemory.default(_RULES),
        client,
        tools,
        max_steps=64,
        hooks = [AfterExec(_check_receipts)]
    )

    logger.debug("[State agent] Reviewing %d facts at %s", len(facts), draft.location)
    reply = agent.invoke(json.dumps(context, ensure_ascii=False)).strip()
    logger.debug("[State agent | Reply] %r", reply)
    if reply != "DONE":
        raise RuntimeError("State agent did not finish the scene review")
