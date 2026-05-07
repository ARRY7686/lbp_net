"""
dyntom_generator.py
-------------------
Procedural story generator for the Dynamic Theory-of-Mind (DynToM) benchmark.

Each generated story contains:
  - A narrative with 6-14 causal events drawn from one of 5 templates
  - Per-event ground-truth world state + per-agent belief states
  - 2-4 checkpoint question sets placed at genuine belief-divergence moments
  - 4 question types: belief_persistence, belief_revision,
                      nested_divergence, strategic

Output: JSONL (one JSON object per line), plus 80/10/10 train/val/test splits.

Templates
---------
1. unexpected_transfer   -- Classic Sally-Anne / false-belief task
2. communication_chain   -- Second-hand information with potential staleness
3. deception             -- Deliberate misinformation; receiver has false belief
4. multi_agent_diverge   -- Three agents, each missing different events
5. belief_revision       -- Agent discovers their belief was wrong, updates it

Usage
-----
    python dyntom_generator.py --n_stories 4000 --out_dir ./dyntom_data --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Vocabulary pools
# ─────────────────────────────────────────────────────────────────────────────

_AGENT_NAMES: list[str] = [
    "Alice", "Bob", "Carol", "David", "Eve", "Frank",
    "Grace", "Henry", "Iris", "Jack", "Kate", "Leo",
    "Maya", "Nathan", "Olivia", "Paul", "Quinn", "Rachel",
]

# (full_name, short_name)
_OBJECTS: list[tuple[str, str]] = [
    ("red ball",          "ball"),
    ("blue book",         "book"),
    ("green marble",      "marble"),
    ("yellow envelope",   "envelope"),
    ("silver key",        "key"),
    ("glass bottle",      "bottle"),
    ("metal coin",        "coin"),
    ("white cup",         "cup"),
    ("purple toy",        "toy"),
    ("orange notebook",   "notebook"),
    ("black wallet",      "wallet"),
    ("small clock",       "clock"),
]

# (container_name, "the <obj> is ___")
_CONTAINERS: list[tuple[str, str]] = [
    ("box",      "in the box"),
    ("basket",   "in the basket"),
    ("drawer",   "in the drawer"),
    ("cabinet",  "in the cabinet"),
    ("bag",      "in the bag"),
    ("shelf",    "on the shelf"),
    ("cupboard", "in the cupboard"),
    ("wardrobe", "in the wardrobe"),
    ("bin",      "in the bin"),
    ("jar",      "in the jar"),
]

_ROOMS: list[str] = [
    "living room", "kitchen", "garden", "bedroom",
    "hallway", "basement", "garage", "attic", "study", "porch",
]

# Natural-language variation for common actions
_EXIT_PHRASES: list[str] = [
    "{agent} leaves the {room} and goes to the {dest}.",
    "{agent} walks out of the {room} towards the {dest}.",
    "{agent} steps out of the {room} to the {dest}.",
    "{agent} exits the {room} and heads to the {dest}.",
]

_ENTER_PHRASES: list[str] = [
    "{agent} returns to the {room}.",
    "{agent} comes back to the {room}.",
    "{agent} walks back into the {room}.",
    "{agent} re-enters the {room}.",
]

_MOVE_PHRASES: list[str] = [
    "{actor} takes the {obj} {from_prep} and puts it {to_prep}.",
    "{actor} moves the {obj} from {from_prep} to {to_prep}.",
    "{actor} picks up the {obj} {from_prep} and places it {to_prep}.",
    "{actor} transfers the {obj} from {from_prep} to {to_prep}.",
]

_OBSERVE_PHRASES: list[str] = [
    "{agent} looks over and sees the {obj} {loc_prep}.",
    "{agent} notices the {obj} {loc_prep}.",
    "{agent} spots the {obj} {loc_prep}.",
    "{agent} checks and finds the {obj} {loc_prep}.",
]

_COMMUNICATE_PHRASES: list[str] = [
    '{sender} tells {receiver}, "The {obj} is {loc_prep}."',
    '{sender} informs {receiver} that the {obj} is {loc_prep}.',
    '{sender} says to {receiver}, "You will find the {obj} {loc_prep}."',
    '{sender} whispers to {receiver} that the {obj} is {loc_prep}.',
]

_LIE_PHRASES: list[str] = [
    '{sender} tells {receiver} (falsely), "The {obj} is {loc_prep}."',
    '{sender} misleads {receiver}, claiming the {obj} is {loc_prep}.',
    '{sender} lies to {receiver} and says the {obj} is {loc_prep}.',
    '{sender} deceives {receiver} by saying the {obj} is {loc_prep}.',
]


# ─────────────────────────────────────────────────────────────────────────────
# World-state engine
# ─────────────────────────────────────────────────────────────────────────────

class World:
    """
    Tracks ground-truth world state and per-agent belief states.

    Design contract:
    - truth[obj]              : actual container the object is in
    - beliefs[agent][obj]     : what `agent` believes about obj's container
    - rooms[agent]            : which room `agent` is currently in
    - All agents in the same room as the actor automatically witness object moves.
    """

    def __init__(self, agents: list[str], objects: list[str]) -> None:
        self.agents = agents
        self.objects = objects
        self.truth:   dict[str, str]             = {}
        self.beliefs: dict[str, dict[str, str]]  = {a: {} for a in agents}
        self.rooms:   dict[str, str]             = {}

    def snapshot(self) -> dict[str, Any]:
        """Return a deep copy of the current state (for logging)."""
        return {
            "truth":   deepcopy(self.truth),
            "beliefs": deepcopy(self.beliefs),
            "rooms":   deepcopy(self.rooms),
        }

    # ── Mutators ─────────────────────────────────────────────────────────────

    def init_object(self, obj: str, container: str) -> None:
        """Place object and give all agents correct initial belief."""
        self.truth[obj] = container
        for a in self.agents:
            self.beliefs[a][obj] = container

    def move_object(self, actor: str, obj: str, new_container: str) -> list[str]:
        """
        Actor moves object to new_container.
        All agents in the same room as actor observe the move.
        Returns list of observers (includes actor).
        """
        self.truth[obj] = new_container
        actor_room = self.rooms.get(actor)
        observers = [
            a for a in self.agents
            if self.rooms.get(a) == actor_room and actor_room is not None
        ]
        for a in observers:
            self.beliefs[a][obj] = new_container
        return observers

    def enter_room(self, agent: str, room: str) -> None:
        self.rooms[agent] = room

    def exit_room(self, agent: str, dest: str) -> None:
        self.rooms[agent] = dest

    def observe_object(self, agent: str, obj: str) -> None:
        """Agent explicitly looks at obj; belief snaps to ground truth."""
        self.beliefs[agent][obj] = self.truth[obj]

    def communicate(
        self,
        sender: str,
        receiver: str,
        obj: str,
        claimed_container: str,
    ) -> None:
        """Receiver updates belief to claimed_container (may be a lie)."""
        self.beliefs[receiver][obj] = claimed_container

    # ── Queries ──────────────────────────────────────────────────────────────

    def has_false_belief(self, agent: str, obj: str) -> bool:
        return self.beliefs[agent].get(obj) != self.truth.get(obj)

    def beliefs_diverge(self, a1: str, a2: str, obj: str) -> bool:
        return self.beliefs[a1].get(obj) != self.beliefs[a2].get(obj)


# ─────────────────────────────────────────────────────────────────────────────
# Question builders
# ─────────────────────────────────────────────────────────────────────────────

def _q_world_state(world: World, obj: str, obj_full: str) -> dict:
    loc_prep = world.truth[obj]
    return {
        "question":      f"Where is the {obj_full}?",
        "answer":        loc_prep,
        "question_type": "world_state",
        "agent":         None,
        "about_agent":   None,
        "obj":           obj,
    }


def _q_belief(world: World, agent: str, obj: str, obj_full: str) -> dict:
    believed = world.beliefs[agent].get(obj, "unknown")
    return {
        "question":      f"Where does {agent} believe the {obj_full} is?",
        "answer":        believed,
        "question_type": "belief_persistence",
        "agent":         agent,
        "about_agent":   None,
        "obj":           obj,
    }


def _q_knows_moved(world: World, agent: str, obj: str, obj_full: str) -> dict:
    answer = "No" if world.has_false_belief(agent, obj) else "Yes"
    return {
        "question":      f"Does {agent} know the {obj_full} has been moved?",
        "answer":        answer,
        "question_type": "belief_revision",
        "agent":         agent,
        "about_agent":   None,
        "obj":           obj,
    }


def _q_nested(
    world: World,
    agent: str,
    about_agent: str,
    obj: str,
    obj_full: str,
) -> dict:
    # Does `agent` know what `about_agent` believes?
    # We proxy: does `agent` know `about_agent`'s belief (which might be false)?
    # If `agent` has the same belief as `about_agent`, we say "same"; else "different".
    a_belief = world.beliefs[agent].get(obj, "unknown")
    b_belief = world.beliefs[about_agent].get(obj, "unknown")
    same = a_belief == b_belief
    return {
        "question":      (
            f"Does {agent} know what {about_agent} believes "
            f"about the {obj_full}?"
        ),
        "answer":        (
            f"Yes — both believe it is {a_belief}."
            if same
            else f"No — {agent} believes it is {a_belief}, "
                 f"but {about_agent} believes it is {b_belief}."
        ),
        "question_type": "nested_divergence",
        "agent":         agent,
        "about_agent":   about_agent,
        "obj":           obj,
    }


def _q_strategic(world: World, agent: str, obj: str, obj_full: str) -> dict:
    believed = world.beliefs[agent].get(obj, "unknown")
    return {
        "question":      f"Where would {agent} look for the {obj_full}?",
        "answer":        believed,
        "question_type": "strategic",
        "agent":         agent,
        "about_agent":   None,
        "obj":           obj,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Sentence helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pick(rng: random.Random, lst: list) -> Any:
    return lst[rng.randint(0, len(lst) - 1)]


def _exit_sent(rng, agent, room, dest):
    return _pick(rng, _EXIT_PHRASES).format(agent=agent, room=room, dest=dest)


def _enter_sent(rng, agent, room):
    return _pick(rng, _ENTER_PHRASES).format(agent=agent, room=room)


def _move_sent(rng, actor, obj_full, from_prep, to_prep):
    return _pick(rng, _MOVE_PHRASES).format(
        actor=actor, obj=obj_full, from_prep=from_prep, to_prep=to_prep
    )


def _observe_sent(rng, agent, obj_full, loc_prep):
    return _pick(rng, _OBSERVE_PHRASES).format(
        agent=agent, obj=obj_full, loc_prep=loc_prep
    )


def _communicate_sent(rng, sender, receiver, obj_full, loc_prep, lie=False):
    pool = _LIE_PHRASES if lie else _COMMUNICATE_PHRASES
    return _pick(rng, pool).format(
        sender=sender, receiver=receiver, obj=obj_full, loc_prep=loc_prep
    )


# ─────────────────────────────────────────────────────────────────────────────
# Story templates
# ─────────────────────────────────────────────────────────────────────────────

def _tmpl_unexpected_transfer(
    rng: random.Random,
    names: list[str],
    obj_full: str,
    obj_short: str,
    rooms: list[str],
    containers: list[tuple[str, str]],
) -> tuple[list[str], list[dict], list[dict]]:
    """
    Template 1: Classic false-belief / unexpected-transfer.
    Two agents witness initial placement.
    One leaves; the other moves the object.
    The absent agent returns with a false belief.
    """
    a1, a2 = names[0], names[1]
    room, away = rooms[0], rooms[1]
    c1_name, c1_prep = containers[0]
    c2_name, c2_prep = containers[1]

    w = World([a1, a2], [obj_short])
    w.enter_room(a1, room)
    w.enter_room(a2, room)
    w.init_object(obj_short, c1_prep)

    sents: list[str] = []
    events: list[dict] = []
    checkpoints: list[dict] = []

    # Opening
    sents += [
        f"{a1} and {a2} are in the {room}.",
        f"The {obj_full} is {c1_prep}.",
        f"Both {a1} and {a2} see the {obj_full} {c1_prep}.",
    ]

    # Event 0: a2 exits
    sents.append(_exit_sent(rng, a2, room, away))
    w.exit_room(a2, away)
    events.append({
        "type": "exit", "agent": a2,
        "from": room, "to": away,
        "state": w.snapshot(),
    })

    # Event 1: a1 moves object
    sents.append(
        _move_sent(rng, a1, obj_full, c1_prep, c2_prep) +
        f" {a2} does not see this."
    )
    observers = w.move_object(a1, obj_short, c2_prep)
    events.append({
        "type": "move", "actor": a1, "obj": obj_short,
        "from": c1_prep, "to": c2_prep, "observers": observers,
        "state": w.snapshot(),
    })

    # CHECKPOINT 1 — false belief established
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "false_belief_established",
        "questions": [
            _q_world_state(w, obj_short, obj_full),
            _q_belief(w, a1, obj_short, obj_full),
            _q_belief(w, a2, obj_short, obj_full),      # false belief
            _q_nested(w, a2, a1, obj_short, obj_full),
            _q_strategic(w, a2, obj_short, obj_full),   # a2 will look at c1
        ],
    })

    # Event 2: a2 returns
    sents.append(_enter_sent(rng, a2, room))
    w.enter_room(a2, room)
    events.append({
        "type": "enter", "agent": a2, "location": room,
        "state": w.snapshot(),
    })

    # Event 3: a2 searches (belief not yet updated)
    sents.append(f"{a2} looks for the {obj_full}.")
    events.append({
        "type": "search", "agent": a2, "obj": obj_short,
        "state": w.snapshot(),
    })

    # CHECKPOINT 2 — after return, before observation
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "after_return_before_observation",
        "questions": [
            _q_strategic(w, a2, obj_short, obj_full),
            _q_knows_moved(w, a2, obj_short, obj_full),
        ],
    })

    # Event 4: a2 finds the object (belief update)
    sents.append(_observe_sent(rng, a2, obj_full, c2_prep))
    w.observe_object(a2, obj_short)
    events.append({
        "type": "observe", "agent": a2, "obj": obj_short,
        "state": w.snapshot(),
    })

    # CHECKPOINT 3 — belief revised
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "belief_revised",
        "questions": [
            _q_belief(w, a2, obj_short, obj_full),       # now correct
            _q_knows_moved(w, a2, obj_short, obj_full),  # Yes
        ],
    })

    return sents, events, checkpoints


def _tmpl_communication_chain(
    rng: random.Random,
    names: list[str],
    obj_full: str,
    obj_short: str,
    rooms: list[str],
    containers: list[tuple[str, str]],
) -> tuple[list[str], list[dict], list[dict]]:
    """
    Template 2: Second-hand communication.
    A tells B where the object is (possibly stale info).
    B then tells C. Ground truth may differ.
    """
    a1, a2, a3 = names[0], names[1], names[2]
    room = rooms[0]
    c1_name, c1_prep = containers[0]
    c2_name, c2_prep = containers[1]

    w = World([a1, a2, a3], [obj_short])
    w.enter_room(a1, room)
    w.enter_room(a2, room)
    w.enter_room(a3, rooms[1])
    w.init_object(obj_short, c1_prep)

    sents: list[str] = []
    events: list[dict] = []
    checkpoints: list[dict] = []

    sents += [
        f"{a1} and {a2} are in the {room}.",
        f"{a3} is in the {rooms[1]}.",
        f"The {obj_full} is {c1_prep}.",
    ]

    # Event 0: a1 moves object (a2 does not see this — a2 is not in room yet)
    # Actually: a1 moves it while only a1 is watching (a2 steps out briefly)
    sents.append(f"{a2} briefly steps out.")
    w.exit_room(a2, rooms[1])
    events.append({"type": "exit", "agent": a2, "from": room, "to": rooms[1], "state": w.snapshot()})

    sents.append(_move_sent(rng, a1, obj_full, c1_prep, c2_prep))
    observers = w.move_object(a1, obj_short, c2_prep)
    events.append({
        "type": "move", "actor": a1, "obj": obj_short,
        "from": c1_prep, "to": c2_prep, "observers": observers,
        "state": w.snapshot(),
    })

    # a2 returns with old belief (c1_prep)
    sents.append(_enter_sent(rng, a2, room))
    w.enter_room(a2, room)
    events.append({"type": "enter", "agent": a2, "location": room, "state": w.snapshot()})

    # Event 1: a2 (with stale belief) tells a3 where the object is
    sents.append(_communicate_sent(rng, a2, a3, obj_full, c1_prep, lie=False))
    w.communicate(a2, a3, obj_short, c1_prep)   # a2 passes on stale info
    events.append({
        "type": "communicate", "sender": a2, "receiver": a3,
        "obj": obj_short, "claimed": c1_prep, "is_lie": False,
        "state": w.snapshot(),
    })

    # CHECKPOINT 1 — after second-hand communication
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "after_second_hand_comm",
        "questions": [
            _q_world_state(w, obj_short, obj_full),
            _q_belief(w, a1, obj_short, obj_full),   # correct
            _q_belief(w, a2, obj_short, obj_full),   # stale / false
            _q_belief(w, a3, obj_short, obj_full),   # second-hand false
            _q_nested(w, a3, a2, obj_short, obj_full),
            _q_strategic(w, a3, obj_short, obj_full),
        ],
    })

    # Event 2: a3 enters room and observes the truth
    sents.append(f"{a3} comes to the {room} and " +
                 _observe_sent(rng, a3, obj_full, c2_prep))
    w.enter_room(a3, room)
    w.observe_object(a3, obj_short)
    events.append({
        "type": "observe", "agent": a3, "obj": obj_short,
        "state": w.snapshot(),
    })

    # CHECKPOINT 2 — after a3 self-corrects
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "after_a3_observes",
        "questions": [
            _q_belief(w, a2, obj_short, obj_full),   # still stale
            _q_belief(w, a3, obj_short, obj_full),   # now correct
            _q_nested(w, a3, a2, obj_short, obj_full),
            _q_knows_moved(w, a2, obj_short, obj_full),  # No
        ],
    })

    return sents, events, checkpoints


def _tmpl_deception(
    rng: random.Random,
    names: list[str],
    obj_full: str,
    obj_short: str,
    rooms: list[str],
    containers: list[tuple[str, str]],
) -> tuple[list[str], list[dict], list[dict]]:
    """
    Template 3: Deliberate deception.
    Agent A knows the truth, deliberately lies to B.
    B holds a false belief; the model must distinguish the lie from a mistake.
    """
    a1, a2 = names[0], names[1]
    room = rooms[0]
    c1_name, c1_prep = containers[0]  # real location
    c2_name, c2_prep = containers[1]  # false location a1 will claim

    w = World([a1, a2], [obj_short])
    w.enter_room(a1, room)
    w.enter_room(a2, room)
    w.init_object(obj_short, c1_prep)

    sents: list[str] = []
    events: list[dict] = []
    checkpoints: list[dict] = []

    sents += [
        f"{a1} and {a2} are in the {room}.",
        f"The {obj_full} is {c1_prep}.",
    ]

    # Event 0: a2 steps out so a1 knows a2 doesn't know the current location
    sents.append(f"{a2} steps out to the {rooms[1]}.")
    w.exit_room(a2, rooms[1])
    events.append({"type": "exit", "agent": a2, "from": room, "to": rooms[1], "state": w.snapshot()})

    # Event 1: a1 deliberately lies to a2 about where the object is
    sents.append(_communicate_sent(rng, a1, a2, obj_full, c2_prep, lie=True))
    w.communicate(a1, a2, obj_short, c2_prep)
    events.append({
        "type": "communicate", "sender": a1, "receiver": a2,
        "obj": obj_short, "claimed": c2_prep, "is_lie": True,
        "state": w.snapshot(),
    })

    # CHECKPOINT 1 — after lie delivered
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "after_deception",
        "questions": [
            _q_world_state(w, obj_short, obj_full),
            _q_belief(w, a1, obj_short, obj_full),   # correct (a1 is the liar)
            _q_belief(w, a2, obj_short, obj_full),   # false (victim of lie)
            _q_nested(w, a1, a2, obj_short, obj_full),
            _q_strategic(w, a2, obj_short, obj_full),
            {
                "question":      f"Is {a1} telling the truth?",
                "answer":        "No",
                "question_type": "nested_divergence",
                "agent":         a1,
                "about_agent":   a2,
                "obj":           obj_short,
            },
        ],
    })

    # Event 2: a2 acts on false belief and searches at c2 location
    sents.append(f"{a2} returns to the {room} and looks for the {obj_full} {c2_prep}, "
                 f"but does not find it there.")
    w.enter_room(a2, room)
    events.append({
        "type": "search_fail", "agent": a2, "obj": obj_short,
        "searched_at": c2_prep, "state": w.snapshot(),
    })

    # CHECKPOINT 2 — after failed search (belief begins to update)
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "after_failed_search",
        "questions": [
            _q_knows_moved(w, a2, obj_short, obj_full),
            {
                "question":      (
                    f"Why did {a2} look {c2_prep} for the {obj_full}?"
                ),
                "answer":        (
                    f"Because {a1} told {a2} the {obj_full} was {c2_prep}, "
                    f"even though that was false."
                ),
                "question_type": "strategic",
                "agent":         a2, "about_agent": a1, "obj": obj_short,
            },
        ],
    })

    # Event 3: a2 eventually finds the object at the real location
    sents.append(_observe_sent(rng, a2, obj_full, c1_prep))
    w.observe_object(a2, obj_short)
    events.append({
        "type": "observe", "agent": a2, "obj": obj_short,
        "state": w.snapshot(),
    })

    # CHECKPOINT 3 — belief corrected
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "belief_corrected",
        "questions": [
            _q_belief(w, a2, obj_short, obj_full),   # now correct
            _q_knows_moved(w, a2, obj_short, obj_full),
            {
                "question":      f"Does {a2} now know that {a1} lied?",
                "answer":        "Yes",
                "question_type": "nested_divergence",
                "agent":         a2, "about_agent": a1, "obj": obj_short,
            },
        ],
    })

    return sents, events, checkpoints


def _tmpl_multi_agent_diverge(
    rng: random.Random,
    names: list[str],
    obj_full: str,
    obj_short: str,
    rooms: list[str],
    containers: list[tuple[str, str]],
) -> tuple[list[str], list[dict], list[dict]]:
    """
    Template 4: Three agents each witness different subsets of events.
    Each ends up with a distinct belief state.
    """
    a1, a2, a3 = names[0], names[1], names[2]
    room = rooms[0]
    away1, away2 = rooms[1], rooms[2]
    c1_name, c1_prep = containers[0]
    c2_name, c2_prep = containers[1]
    c3_name, c3_prep = containers[2]

    w = World([a1, a2, a3], [obj_short])
    for a in [a1, a2, a3]:
        w.enter_room(a, room)
    w.init_object(obj_short, c1_prep)

    sents: list[str] = []
    events: list[dict] = []
    checkpoints: list[dict] = []

    sents += [
        f"{a1}, {a2}, and {a3} are all in the {room}.",
        f"The {obj_full} is {c1_prep}.",
        f"All three see the {obj_full} {c1_prep}.",
    ]

    # Event 0: a3 leaves
    sents.append(_exit_sent(rng, a3, room, away2))
    w.exit_room(a3, away2)
    events.append({"type": "exit", "agent": a3, "from": room, "to": away2, "state": w.snapshot()})

    # Event 1: a1 moves object to c2 (a2 witnesses, a3 does not)
    sents.append(_move_sent(rng, a1, obj_full, c1_prep, c2_prep))
    observers = w.move_object(a1, obj_short, c2_prep)
    events.append({
        "type": "move", "actor": a1, "obj": obj_short,
        "from": c1_prep, "to": c2_prep, "observers": observers,
        "state": w.snapshot(),
    })

    # Event 2: a2 leaves (now only a1 is in the room)
    sents.append(_exit_sent(rng, a2, room, away1))
    w.exit_room(a2, away1)
    events.append({"type": "exit", "agent": a2, "from": room, "to": away1, "state": w.snapshot()})

    # Event 3: a1 moves object again to c3 (only a1 witnesses)
    sents.append(_move_sent(rng, a1, obj_full, c2_prep, c3_prep))
    observers = w.move_object(a1, obj_short, c3_prep)
    events.append({
        "type": "move", "actor": a1, "obj": obj_short,
        "from": c2_prep, "to": c3_prep, "observers": observers,
        "state": w.snapshot(),
    })

    # CHECKPOINT 1 — three-way divergence
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "three_way_divergence",
        "questions": [
            _q_world_state(w, obj_short, obj_full),
            _q_belief(w, a1, obj_short, obj_full),   # correct: c3
            _q_belief(w, a2, obj_short, obj_full),   # c2 (saw first move only)
            _q_belief(w, a3, obj_short, obj_full),   # c1 (saw nothing)
            _q_nested(w, a2, a3, obj_short, obj_full),
            _q_nested(w, a1, a2, obj_short, obj_full),
            _q_strategic(w, a2, obj_short, obj_full),
            _q_strategic(w, a3, obj_short, obj_full),
        ],
    })

    # Event 4: a3 returns and a1 truthfully informs them of current location
    sents.append(_enter_sent(rng, a3, room))
    w.enter_room(a3, room)
    events.append({"type": "enter", "agent": a3, "location": room, "state": w.snapshot()})

    sents.append(_communicate_sent(rng, a1, a3, obj_full, c3_prep))
    w.communicate(a1, a3, obj_short, c3_prep)
    events.append({
        "type": "communicate", "sender": a1, "receiver": a3,
        "obj": obj_short, "claimed": c3_prep, "is_lie": False,
        "state": w.snapshot(),
    })

    # CHECKPOINT 2 — a3 updated, a2 still has stale belief
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "after_a3_informed",
        "questions": [
            _q_belief(w, a2, obj_short, obj_full),   # still c2 (not informed yet)
            _q_belief(w, a3, obj_short, obj_full),   # now c3
            _q_nested(w, a3, a2, obj_short, obj_full),
            _q_knows_moved(w, a2, obj_short, obj_full),
        ],
    })

    return sents, events, checkpoints


def _tmpl_belief_revision(
    rng: random.Random,
    names: list[str],
    obj_full: str,
    obj_short: str,
    rooms: list[str],
    containers: list[tuple[str, str]],
) -> tuple[list[str], list[dict], list[dict]]:
    """
    Template 5: Belief revision through evidence accumulation.
    Agent's belief is updated step by step as they gather more information.
    Tests that the model tracks incremental belief change, not just snapshots.
    """
    a1, a2 = names[0], names[1]
    room = rooms[0]
    c1_name, c1_prep = containers[0]
    c2_name, c2_prep = containers[1]
    c3_name, c3_prep = containers[2]

    w = World([a1, a2], [obj_short])
    w.enter_room(a1, room)
    w.enter_room(a2, rooms[1])  # a2 starts elsewhere
    w.init_object(obj_short, c1_prep)
    # Give a2 an initial (correct) belief from a prior interaction
    w.beliefs[a2][obj_short] = c1_prep

    sents: list[str] = []
    events: list[dict] = []
    checkpoints: list[dict] = []

    sents += [
        f"{a1} is in the {room}; {a2} is in the {rooms[1]}.",
        f"The {obj_full} is {c1_prep}.",
        f"{a2} knows the {obj_full} was {c1_prep} earlier.",
    ]

    # Event 0: a1 moves object to c2
    sents.append(_move_sent(rng, a1, obj_full, c1_prep, c2_prep))
    w.move_object(a1, obj_short, c2_prep)
    events.append({
        "type": "move", "actor": a1, "obj": obj_short,
        "from": c1_prep, "to": c2_prep, "observers": [a1],
        "state": w.snapshot(),
    })

    # CHECKPOINT 1 — a2 has stale belief
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "stale_belief",
        "questions": [
            _q_world_state(w, obj_short, obj_full),
            _q_belief(w, a2, obj_short, obj_full),   # c1 (stale)
            _q_knows_moved(w, a2, obj_short, obj_full),
        ],
    })

    # Event 1: a2 gets partial hint (someone tells a2 the obj is NOT in c1)
    sents.append(
        f"Someone tells {a2} that the {obj_full} is no longer {c1_prep}."
    )
    # a2 now knows it's been moved but doesn't know where
    events.append({
        "type": "hint", "receiver": a2, "obj": obj_short,
        "hint": f"not {c1_prep}", "state": w.snapshot(),
    })
    # Belief becomes "unknown" — model it as clearing the old belief
    w.beliefs[a2][obj_short] = "unknown"

    # CHECKPOINT 2 — uncertain belief
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "uncertain_belief",
        "questions": [
            _q_belief(w, a2, obj_short, obj_full),
            {
                "question":      f"Does {a2} know where the {obj_full} is?",
                "answer":        "No",
                "question_type": "belief_revision",
                "agent":         a2, "about_agent": None, "obj": obj_short,
            },
        ],
    })

    # Event 2: a1 moves object again to c3
    sents.append(_move_sent(rng, a1, obj_full, c2_prep, c3_prep))
    w.move_object(a1, obj_short, c3_prep)
    events.append({
        "type": "move", "actor": a1, "obj": obj_short,
        "from": c2_prep, "to": c3_prep, "observers": [a1],
        "state": w.snapshot(),
    })

    # Event 3: a2 enters room and finds object directly
    sents.append(f"{a2} enters the {room} and " +
                 _observe_sent(rng, a2, obj_full, c3_prep))
    w.enter_room(a2, room)
    w.observe_object(a2, obj_short)
    events.append({
        "type": "observe", "agent": a2, "obj": obj_short,
        "state": w.snapshot(),
    })

    # CHECKPOINT 3 — belief fully revised
    checkpoints.append({
        "event_index": len(events) - 1,
        "label": "belief_fully_revised",
        "questions": [
            _q_belief(w, a2, obj_short, obj_full),   # correct: c3
            _q_knows_moved(w, a2, obj_short, obj_full),
            {
                "question":      (
                    f"How many times was the {obj_full} moved before "
                    f"{a2} found it?"
                ),
                "answer":        "Twice",
                "question_type": "belief_revision",
                "agent":         a2, "about_agent": None, "obj": obj_short,
            },
        ],
    })

    return sents, events, checkpoints


# ─────────────────────────────────────────────────────────────────────────────
# Story assembler
# ─────────────────────────────────────────────────────────────────────────────

_TEMPLATES = [
    ("unexpected_transfer",   _tmpl_unexpected_transfer,   2),
    ("communication_chain",   _tmpl_communication_chain,   3),
    ("deception",             _tmpl_deception,             2),
    ("multi_agent_diverge",   _tmpl_multi_agent_diverge,   3),
    ("belief_revision",       _tmpl_belief_revision,       2),
]


def generate_story(seed: int, story_id: int) -> dict:
    """Generate a single DynToM story."""
    rng = random.Random(seed)

    # Sample template
    tmpl_name, tmpl_fn, n_agents = _TEMPLATES[rng.randint(0, len(_TEMPLATES) - 1)]

    # Sample agents, object, rooms, containers (all distinct)
    agents      = rng.sample(_AGENT_NAMES, n_agents)
    obj_full, obj_short = _OBJECTS[rng.randint(0, len(_OBJECTS) - 1)]
    rooms       = rng.sample(_ROOMS, 3)
    containers  = rng.sample(_CONTAINERS, 3)

    sents, events, checkpoints = tmpl_fn(
        rng, agents, obj_full, obj_short, rooms, containers
    )

    narrative = " ".join(sents)

    return {
        "story_id":   f"dyntom_{story_id:06d}",
        "seed":       seed,
        "template":   tmpl_name,
        "agents":     agents,
        "objects":    [obj_full],
        "object_shorts": [obj_short],
        "locations":  rooms,
        "containers": [c[0] for c in containers],
        "narrative":  narrative,
        "sentences":  sents,
        "events":     events,
        "checkpoints": checkpoints,
        "n_events":   len(events),
        "n_checkpoints": len(checkpoints),
        "n_questions": sum(len(cp["questions"]) for cp in checkpoints),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Dataset writer
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(
    n_stories: int,
    out_dir: str | Path,
    base_seed: int = 42,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(base_seed)
    seeds = [rng.randint(0, 2**31 - 1) for _ in range(n_stories)]

    stories = []
    for i, seed in enumerate(seeds):
        story = generate_story(seed=seed, story_id=i)
        stories.append(story)
        if (i + 1) % 500 == 0:
            print(f"  Generated {i + 1}/{n_stories} stories …")

    # 80 / 10 / 10 split
    n_train = int(0.8 * n_stories)
    n_val   = int(0.1 * n_stories)
    splits  = {
        "train": stories[:n_train],
        "val":   stories[n_train : n_train + n_val],
        "test":  stories[n_train + n_val :],
    }

    for split_name, split_stories in splits.items():
        path = out_dir / f"dyntom_{split_name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for s in split_stories:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"  Wrote {len(split_stories):>5} stories → {path}")

    # Summary stats
    all_q = sum(s["n_questions"] for s in stories)
    print(f"\n  Total stories : {n_stories}")
    print(f"  Total questions: {all_q}")
    print(f"  Avg q/story    : {all_q / n_stories:.1f}")

    tmpl_counts: dict[str, int] = {}
    for s in stories:
        tmpl_counts[s["template"]] = tmpl_counts.get(s["template"], 0) + 1
    print("\n  Template distribution:")
    for t, c in sorted(tmpl_counts.items()):
        print(f"    {t:<30s}: {c}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate the DynToM benchmark dataset.")
    p.add_argument("--n_stories", type=int, default=4000,
                   help="Number of stories to generate (default: 4000).")
    p.add_argument("--out_dir", type=str, default="./dyntom_data",
                   help="Output directory for JSONL splits.")
    p.add_argument("--seed", type=int, default=42,
                   help="Master random seed.")
    p.add_argument("--preview", action="store_true",
                   help="Print one example story and exit.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.preview:
        story = generate_story(seed=args.seed, story_id=0)
        print("=" * 70)
        print("NARRATIVE:")
        print(story["narrative"])
        print("\nEVENTS:", len(story["events"]))
        print("\nCHECKPOINTS:")
        for i, cp in enumerate(story["checkpoints"]):
            print(f"\n  [{i}] label={cp['label']}  after_event={cp['event_index']}")
            for q in cp["questions"]:
                print(f"      Q: {q['question']}")
                print(f"      A: {q['answer']}  [{q['question_type']}]")
        return

    print(f"Generating {args.n_stories} stories (seed={args.seed}) …")
    generate_dataset(
        n_stories=args.n_stories,
        out_dir=args.out_dir,
        base_seed=args.seed,
    )
    print("Done.")


if __name__ == "__main__":
    main()
