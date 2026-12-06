"""Summarize sampled GRPO-style groups: validity, questions, loops, and within-group reward spread."""

import collections
import json
import statistics
import sys

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
cells = collections.OrderedDict()
for r in rows:
    cells.setdefault((r["format"], r["variant"]), []).append(r)

for (fmt, variant), rs in cells.items():
    moves = [m for r in rs for m in r["moves"]]
    feedback = collections.Counter(m["feedback"] for m in moves)
    groups = collections.defaultdict(list)
    for r in rs:
        groups[r["game_id"]].append(r["reward"])
    spread = sum(len(set(v)) > 1 for v in groups.values())
    # A loop: three or more invalid actions in a row.
    looping = 0
    for r in rs:
        run = best = 0
        for m in r["moves"]:
            run = run + 1 if m["status"] != "valid" else 0
            best = max(best, run)
        looping += best >= 3
    print(f"== {fmt} | {variant}: {len(rs)} rollouts in {len(groups)} groups of {len(rs) // len(groups)}")
    print(f"   actions {len(moves)}, valid {sum(m['status'] == 'valid' for m in moves) / len(moves):.0%}, "
          f"first move valid {sum(r['moves'][0]['status'] == 'valid' for r in rs)}/{len(rs)}, "
          f"ended its turn {sum(m['ended_turn'] for m in moves)}/{len(moves)}")
    print(f"   feedback {dict(feedback.most_common())}")
    print(f"   answered questions per rollout {(feedback['yes'] + feedback['no']) / len(rs):.2f}, "
          f"rollouts with at least one answered question {sum(any(m['feedback'] in ('yes', 'no') for m in r['moves']) for r in rs)}/{len(rs)}, "
          f"rollouts looping (3+ invalid in a row) {looping}/{len(rs)}")
    print(f"   ends {dict(collections.Counter(r['end_reason'] for r in rs))}, wins {sum(r['success'] for r in rs)}/{len(rs)}, "
          f"mean moves {statistics.mean(len(r['moves']) for r in rs):.1f}, mean reward {statistics.mean(r['reward'] for r in rs):+.3f}")
    print(f"   groups whose rewards are not all equal (GRPO gets a signal): {spread}/{len(groups)}")
    for r in rs[:4]:
        print("     ", r["game_id"], r["sample"], [f"{m['text']!r}->{m['feedback']}" for m in r["moves"]][:10])
