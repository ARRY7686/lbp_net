"""
perspective_mask_parser.py
--------------------------
Computes per-agent perspective masks for DynToM stories.

A "perspective mask" is a boolean array over sentences (and optionally tokens)
indicating which sentences each agent *could have observed*, given their
movements through the story.

This is used at training time by the BSM update rule: when computing the
belief-state update for agent X, only tokens within X's observable spans
are attended to — enforcing the information-theoretic constraint that agents
update beliefs only from what they can perceive.

Two input modes
---------------
1. Structured (preferred) — takes a story dict produced by dyntom_generator.py.
   Uses the ``events`` field (which records exact observer lists) for lossless masks.

2. Text-only — takes a raw narrative string + agent list.
   Uses heuristic sentence-level presence detection (agent named in sentence →
   assumed present). Suitable for inference on unseen text.

Output schema (per story)
--------------------------
{
  "story_id": str,
  "agents":   [str, ...],
  "n_sentences": int,
  "masks": {
    "<agent>": [bool, ...]   # length == n_sentences
  },
  "observable_sentence_indices": {
    "<agent>": [int, ...]    # indices of True entries above
  }
}

Usage
-----
  # Structured mode (from generator output)
  python perspective_mask_parser.py \\
      --in_file ./dyntom_data/dyntom_train.jsonl \\
      --out_file ./dyntom_data/dyntom_train_masks.jsonl

  # Text-only preview
  python perspective_mask_parser.py --preview
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# Sentence splitter
# ─────────────────────────────────────────────────────────────────────────────

_SENT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"])')


def split_sentences(text: str) -> list[str]:
    """Simple rule-based sentence splitter that preserves quoted speech."""
    parts = _SENT_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# Structured-mode parser (uses generator event log)
# ─────────────────────────────────────────────────────────────────────────────

def _mask_from_events(story: dict) -> dict[str, list[bool]]:
    """
    Build per-agent sentence masks using the event log.

    Strategy
    --------
    - The story narrative is split into sentences.
    - The event log records agent locations after each event.
    - We replay the event log: each sentence corresponds to one state
      transition.  An agent is considered 'present' in sentence i if,
      at the event whose state snapshot is most recent to sentence i,
      the agent's room matches the actor's room (or the event explicitly
      lists the agent as an observer).

    Because the generator emits one sentence per event (plus a few
    opening sentences), we align sentences to events with a simple
    offset:  sentences[0 .. n_opening-1] are the setup (all agents present
    as initialised), sentences[n_opening + k] corresponds to events[k].
    """
    agents    = story["agents"]
    sentences = story.get("sentences") or split_sentences(story["narrative"])
    events    = story.get("events", [])
    n_sents   = len(sentences)

    # Opening sentences: every agent listed in story is present
    n_opening = n_sents - len(events)
    if n_opening < 0:
        n_opening = 0  # safety

    masks: dict[str, list[bool]] = {a: [] for a in agents}

    # Opening sentences — all agents present
    for a in agents:
        masks[a].extend([True] * n_opening)

    # Event sentences
    for ev_idx, ev in enumerate(events):
        snap = ev.get("state", {})
        rooms = snap.get("rooms", {})

        for a in agents:
            present = False

            ev_type = ev.get("type", "")

            if ev_type == "move":
                # Present if the agent is in the observers list
                present = a in ev.get("observers", [])

            elif ev_type in ("exit", "enter"):
                # The exiting/entering agent is the subject of this sentence
                # Other agents in the same room (before the move) also see it
                actor = ev.get("agent", "")
                if a == actor:
                    present = True
                else:
                    # Check room match in the snapshot AFTER this event
                    actor_room = rooms.get(actor)
                    agent_room = rooms.get(a)
                    present = (actor_room is not None and
                               actor_room == agent_room)

            elif ev_type in ("communicate", "hint"):
                # Only sender and receiver are present for this sentence
                present = a in (ev.get("sender"), ev.get("receiver"),
                                ev.get("actor"))

            elif ev_type in ("observe", "search", "search_fail"):
                # The acting agent is present; others in same room too
                actor = ev.get("agent") or ev.get("actor", "")
                actor_room = rooms.get(actor)
                agent_room = rooms.get(a)
                present = bool(actor_room and actor_room == agent_room) or \
                          a == actor

            else:
                # Generic: agent present if in same room as any mentioned actor
                actor = ev.get("actor") or ev.get("agent", "")
                actor_room = rooms.get(actor)
                agent_room = rooms.get(a)
                present = bool(actor_room and actor_room == agent_room)

            # Ensure we don't go out of bounds
            sent_idx = n_opening + ev_idx
            if sent_idx < n_sents:
                masks[a].append(present)

    # Pad any remaining sentences as 'present' (shouldn't happen with clean stories)
    for a in agents:
        while len(masks[a]) < n_sents:
            masks[a].append(True)

    return masks


# ─────────────────────────────────────────────────────────────────────────────
# Text-only heuristic parser (for inference on unseen narratives)
# ─────────────────────────────────────────────────────────────────────────────

def _mask_from_text(narrative: str, agents: list[str]) -> dict[str, list[bool]]:
    """
    Heuristic: agent is 'present' in a sentence if their name appears in it
    OR if they have not been explicitly reported as having left.

    Tracks:
      - "X leaves / exits / goes to Y" → X absent
      - "X returns / comes back / enters" → X present again
    """
    sentences = split_sentences(narrative)
    n = len(sentences)

    # absence[agent] = True means agent is currently away
    absence: dict[str, bool] = {a: False for a in agents}
    masks: dict[str, list[bool]] = {a: [] for a in agents}

    _leave_re = re.compile(
        r'\b({agent})\b.{0,60}(?:leaves|exits|steps out|walks out|departs)',
        re.IGNORECASE,
    )
    _return_re = re.compile(
        r'\b({agent})\b.{0,60}(?:returns|comes back|re-enters|walks back|enters)',
        re.IGNORECASE,
    )

    for sent in sentences:
        # Update absence state
        for a in agents:
            leave_pat  = re.compile(
                rf'\b{re.escape(a)}\b.{{0,60}}(?:leaves|exits|steps out|walks out|departs)',
                re.IGNORECASE,
            )
            return_pat = re.compile(
                rf'\b{re.escape(a)}\b.{{0,60}}(?:returns|comes back|re-enters|walks back|enters)',
                re.IGNORECASE,
            )
            if leave_pat.search(sent):
                absence[a] = True
            if return_pat.search(sent):
                absence[a] = False

        for a in agents:
            # Present if (a) not absent, OR (b) their name is mentioned directly
            name_mentioned = re.search(rf'\b{re.escape(a)}\b', sent) is not None
            present = (not absence[a]) or name_mentioned
            masks[a].append(present)

    return masks


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def compute_masks(story: dict) -> dict[str, Any]:
    """
    Compute perspective masks for a single story dict.

    Returns a mask record ready for JSONL export or direct use in training.
    """
    agents    = story["agents"]
    sentences = story.get("sentences") or split_sentences(story["narrative"])

    if "events" in story and story["events"]:
        masks = _mask_from_events(story)
    else:
        masks = _mask_from_text(story["narrative"], agents)

    observable_indices = {
        a: [i for i, v in enumerate(m) if v]
        for a, m in masks.items()
    }

    return {
        "story_id":                   story.get("story_id", "unknown"),
        "agents":                     agents,
        "n_sentences":                len(sentences),
        "masks":                      masks,
        "observable_sentence_indices": observable_indices,
    }


def build_token_mask(
    mask_record: dict,
    sentence_token_spans: list[tuple[int, int]],
    agent: str,
) -> list[bool]:
    """
    Expand a sentence-level mask to a token-level boolean list.

    Parameters
    ----------
    mask_record          : output of compute_masks()
    sentence_token_spans : list of (start_token_idx, end_token_idx) per sentence,
                           as produced by a HuggingFace tokenizer with
                           return_offsets_mapping=True and then mapped to sentences.
    agent                : agent name to build the mask for.

    Returns
    -------
    List[bool] of length = total tokens, where True means the agent
    could observe that token.
    """
    sent_mask = mask_record["masks"].get(agent, [])
    if not sentence_token_spans:
        return []

    total_tokens = sentence_token_spans[-1][1]
    token_mask   = [False] * total_tokens

    for sent_idx, (start, end) in enumerate(sentence_token_spans):
        if sent_idx < len(sent_mask) and sent_mask[sent_idx]:
            for tok_idx in range(start, end):
                token_mask[tok_idx] = True

    return token_mask


# ─────────────────────────────────────────────────────────────────────────────
# Batch processing
# ─────────────────────────────────────────────────────────────────────────────

def process_jsonl(in_path: str | Path, out_path: str | Path) -> None:
    in_path  = Path(in_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with open(in_path, encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            story = json.loads(line)
            record = compute_masks(story)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
            if n % 500 == 0:
                print(f"  Processed {n} stories …")

    print(f"  Done. Wrote {n} mask records → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute per-agent perspective masks for DynToM stories."
    )
    p.add_argument("--in_file",  type=str,
                   help="Input JSONL (from dyntom_generator.py).")
    p.add_argument("--out_file", type=str,
                   help="Output JSONL with mask records.")
    p.add_argument("--preview",  action="store_true",
                   help="Show masks for one example story and exit.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.preview:
        # Import inline to avoid circular dependency in package
        from dyntom_generator import generate_story  # type: ignore
        story = generate_story(seed=42, story_id=0)
        record = compute_masks(story)

        print("=" * 70)
        print(f"Story: {record['story_id']}")
        print(f"Agents: {record['agents']}")
        print(f"Sentences ({record['n_sentences']}):")
        sents = story.get("sentences") or split_sentences(story["narrative"])
        for i, s in enumerate(sents):
            row = f"  [{i:02d}] {s[:80]}"
            for a in record["agents"]:
                mark = "✓" if record["masks"][a][i] else "✗"
                row += f"  {a}:{mark}"
            print(row)
        return

    if not args.in_file or not args.out_file:
        print("Provide --in_file and --out_file, or use --preview.")
        return

    process_jsonl(args.in_file, args.out_file)


if __name__ == "__main__":
    main()
