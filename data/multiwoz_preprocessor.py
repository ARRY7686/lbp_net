"""
multiwoz_preprocessor.py
------------------------
Prepares MultiWOZ 2.2 (available on HuggingFace Hub as "multi_woz_v22") for
Stage 1 pretraining of the Belief State Memory (BSM) module in LBP-Net.

The BSM is a GRU-based module that learns to track structured state across
a sequence of utterances.  Before fine-tuning on Theory-of-Mind tasks, we
pretrain it on the well-studied Dialogue State Tracking (DST) task:

  Input  : dialogue history up to turn T
  Target : belief state at turn T  (a flat dict of domain-slot → value)

This bridges the gap between mature DST architectures and the novel ToM
application, and provides a strong initialisation for the BSM weights.

Output format (JSONL, one record per dialogue turn)
----------------------------------------------------
{
  "dialogue_id"  : str,
  "turn_id"      : int,
  "history"      : str,          # concatenated speaker: utterance pairs
  "belief_state" : {             # flat domain-slot → value dict
      "hotel-name"         : "xxx",
      "restaurant-area"    : "centre",
      ...
  },
  "belief_str"   : str,          # canonical serialisation for text target
  "domain_slots" : [str, ...]    # list of active (non-"none") slots
}

Usage
-----
  python multiwoz_preprocessor.py --out_dir ./multiwoz_dst --split all
  python multiwoz_preprocessor.py --out_dir ./multiwoz_dst --split train
  python multiwoz_preprocessor.py --preview
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# HuggingFace datasets loader (with graceful fallback)
# ─────────────────────────────────────────────────────────────────────────────

def _load_hf_dataset(split: str):
    """Load MultiWOZ 2.2 via HuggingFace datasets library."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        print(
            "[ERROR] 'datasets' package not found.\n"
            "        Install with:  pip install datasets\n"
        )
        sys.exit(1)

    print(f"  Downloading multi_woz_v22 / {split} from HuggingFace Hub …")
    ds = load_dataset("multi_woz_v22", split=split, trust_remote_code=True)
    print(f"  Loaded {len(ds)} dialogues.")
    return ds


# ─────────────────────────────────────────────────────────────────────────────
# Belief state extraction helpers
# ─────────────────────────────────────────────────────────────────────────────

def _extract_belief_state(turn: dict) -> dict[str, str]:
    """
    Flatten the nested MultiWOZ 2.2 belief state into a {domain-slot: value} dict.

    MultiWOZ 2.2 schema (per turn):
      frames → list of frame dicts
        frame["state"]["slot_values"] → {"slot_name": ["value1", ...], ...}
        frame["service"]              → domain name (e.g. "hotel")

    We take the first (highest-confidence) value for each slot.
    Slots with empty value lists or value=="none" are omitted.
    """
    belief: dict[str, str] = {}

    frames = turn.get("frames", [])
    for frame in frames:
        domain = frame.get("service", "").lower()
        state  = frame.get("state", {})
        slot_values = state.get("slot_values", {})
        for slot, values in slot_values.items():
            if not values:
                continue
            val = values[0].strip().lower()
            if val in ("", "none", "dontcare"):
                continue
            key = f"{domain}-{slot}"
            belief[key] = val

    return belief


def _belief_to_str(belief: dict[str, str]) -> str:
    """
    Canonical serialisation of belief state as a string.

    Format: "domain-slot = value | domain-slot = value | …"
    Sorted for determinism.

    Example: "hotel-area = centre | hotel-pricerange = cheap | restaurant-food = italian"
    """
    if not belief:
        return "[empty]"
    parts = sorted(f"{k} = {v}" for k, v in belief.items())
    return " | ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Dialogue history builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_history(turns: list[dict], up_to_idx: int) -> str:
    """
    Concatenate all turns up to and including turn `up_to_idx` into a
    single string with speaker labels.

    Format:
      USER: <utterance>
      SYSTEM: <utterance>
      USER: <utterance>
      …
    """
    lines = []
    for i in range(up_to_idx + 1):
        t = turns[i]
        speaker = "USER" if t.get("speaker", "").upper() == "USER" else "SYSTEM"
        utt = t.get("utterance", "").strip()
        if utt:
            lines.append(f"{speaker}: {utt}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Per-dialogue processor
# ─────────────────────────────────────────────────────────────────────────────

def process_dialogue(dialogue: dict) -> list[dict]:
    """
    Convert one MultiWOZ dialogue into a list of turn-level training records.

    Only USER turns carry belief-state annotations in MultiWOZ 2.2, so we
    emit one record per USER turn.
    """
    dialogue_id = dialogue.get("dialogue_id", "unknown")
    turns       = dialogue.get("turns", [])
    records     = []

    for turn_idx, turn in enumerate(turns):
        # MultiWOZ 2.2: speaker field is 0 (USER) or 1 (SYSTEM)
        speaker_raw = turn.get("speaker", -1)
        # Handle both int and string representations
        if isinstance(speaker_raw, int):
            is_user = (speaker_raw == 0)
        else:
            is_user = str(speaker_raw).upper() == "USER"

        if not is_user:
            continue  # belief state annotations are on USER turns

        belief = _extract_belief_state(turn)
        if not belief:
            continue  # skip turns with no active belief slots

        history    = _build_history(turns, turn_idx)
        belief_str = _belief_to_str(belief)

        records.append({
            "dialogue_id":  dialogue_id,
            "turn_id":      turn_idx,
            "history":      history,
            "belief_state": belief,
            "belief_str":   belief_str,
            "domain_slots": sorted(belief.keys()),
            "n_active_slots": len(belief),
        })

    return records


# ─────────────────────────────────────────────────────────────────────────────
# Dataset writer
# ─────────────────────────────────────────────────────────────────────────────

def process_split(split: str, out_dir: Path) -> None:
    """Download, process, and save one HuggingFace dataset split."""
    ds = _load_hf_dataset(split)

    out_path = out_dir / f"multiwoz_{split}.jsonl"
    n_records = 0
    n_dialogues = 0

    with open(out_path, "w", encoding="utf-8") as f:
        for dialogue in ds:
            records = process_dialogue(dialogue)
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_records   += len(records)
            n_dialogues += 1

    print(f"  Split '{split}': {n_dialogues} dialogues → {n_records} turn records → {out_path}")
    return n_records


# ─────────────────────────────────────────────────────────────────────────────
# Statistics helper
# ─────────────────────────────────────────────────────────────────────────────

def print_stats(jsonl_path: str | Path) -> None:
    """Print basic statistics for a processed JSONL file."""
    path = Path(jsonl_path)
    if not path.exists():
        print(f"  File not found: {path}")
        return

    n_records  = 0
    total_slots = 0
    domain_counter: dict[str, int] = {}

    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line.strip())
            n_records += 1
            total_slots += rec.get("n_active_slots", 0)
            for slot in rec.get("domain_slots", []):
                domain = slot.split("-")[0]
                domain_counter[domain] = domain_counter.get(domain, 0) + 1

    print(f"\n  {path.name}: {n_records} records, avg {total_slots/max(n_records,1):.1f} active slots/turn")
    print("  Domain distribution:")
    for d, c in sorted(domain_counter.items(), key=lambda x: -x[1]):
        print(f"    {d:<20s}: {c}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Preprocess MultiWOZ 2.2 for BSM pretraining."
    )
    p.add_argument(
        "--out_dir", type=str, default="./multiwoz_dst",
        help="Output directory for JSONL files."
    )
    p.add_argument(
        "--split", type=str, default="all",
        choices=["train", "validation", "test", "all"],
        help="Which HuggingFace split to process."
    )
    p.add_argument(
        "--stats", type=str, default=None,
        help="Print statistics for an existing JSONL file and exit."
    )
    p.add_argument(
        "--preview", action="store_true",
        help="Show 3 example records from the training set and exit."
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.stats:
        print_stats(args.stats)
        return

    if args.preview:
        ds = _load_hf_dataset("train")
        records_shown = 0
        for dialogue in ds:
            for rec in process_dialogue(dialogue):
                print("=" * 70)
                print(f"Dialogue: {rec['dialogue_id']}  Turn: {rec['turn_id']}")
                print("\nHISTORY:")
                print(rec["history"])
                print("\nBELIEF STATE (target):")
                print(rec["belief_str"])
                print(f"\nActive slots: {rec['n_active_slots']}")
                records_shown += 1
                if records_shown >= 3:
                    return
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = ["train", "validation", "test"] if args.split == "all" else [args.split]
    total = 0
    for split in splits:
        n = process_split(split, out_dir)
        total += n

    print(f"\n  Total records written: {total}")
    print("  Done.")


if __name__ == "__main__":
    main()
