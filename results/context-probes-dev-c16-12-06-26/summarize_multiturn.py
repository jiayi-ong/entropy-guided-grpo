import json, collections, re, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
saved = collections.defaultdict(dict)
for label in ("named", "anonymous"):
    for l in open(f"results/baseline-dev-c16-n50-jyo-12-05-26/{label}-turns.jsonl", encoding="utf-8"):
        m = json.loads(l)
        if "turn_index" in m:
            saved[(label, m["game_id"])][m["turn_index"]] = m["generated"]["text"]
cells = collections.OrderedDict()
for r in rows:
    cells.setdefault((r["format"], r["variant"]), []).append(r)
for (fmt, variant), rs in cells.items():
    moves = [m for r in rs for m in r["moves"]]
    fb = collections.Counter(m["feedback"] for m in moves)
    stuck = 0
    for r in rs:
        ms = r["moves"]
        if len(ms) >= 3 and all(m["status"] != "valid" for m in ms[1:]):
            stuck += 1
    answered = fb["yes"] + fb["no"]
    line = (f"{fmt:42} {variant:9} games {len(rs):2} | actions {len(moves):3} | valid {sum(m['status']=='valid' for m in moves):3} "
            f"| answered questions {answered:3} | repeated {fb['repeated']:2} | invalid {fb['invalid']:3} | unknown {fb['unknown']:2} "
            f"| wins {sum(r['success'] for r in rs)} | ends {dict(collections.Counter(r['end_reason'] for r in rs))} "
            f"| games stuck invalid after move 1: {stuck} | mean moves {len(moves)/len(rs):.1f} | ended turn {sum(m['ended_turn'] for m in moves)}/{len(moves)}")
    if fmt.startswith("R0"):
        match = sum([m["text"] for m in r["moves"]] == [saved[(variant, r["game_id"])][i] for i in sorted(saved[(variant, r["game_id"])])] for r in rs)
        line += f" | identical to saved game: {match}/{len(rs)}"
    print(line)
    for r in rs[:3]:
        print("     ", r["game_id"], [m["text"] + " -> " + m["feedback"] for m in r["moves"]][:8])
