import json, collections, statistics, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
saved = {}
for label in ("named", "anonymous"):
    for l in open(f"results/baseline-dev-c16-n50-jyo-12-05-26/{label}-turns.jsonl", encoding="utf-8"):
        m = json.loads(l)
        if m.get("turn_index") == 1:
            saved[(label, m["game_id"])] = m["generated"]["text"]
cells = collections.OrderedDict()
for r in rows:
    cells.setdefault((r["format"], r["rows"], r["variant"]), []).append(r)
print(f"{'format':52} {'rows':>4} {'variant':9} {'n':>2} {'tok':>5} {'P(valid)':>8} {'P(Q)':>6} {'P(G)':>6} {'P(ws1)':>6} {'greedy ok':>9} {'ends':>4} {'distinct':>8}  top greedy")
for (fmt, size, variant), rs in cells.items():
    n = len(rs)
    mean = lambda k: statistics.mean(r[k] for r in rs)
    greedy_ok = sum(r["greedy_first3_status"] == "valid" for r in rs)
    ends = sum(r["greedy_ended"] for r in rs)
    distinct = len({r["greedy_first3"] for r in rs})
    top = collections.Counter(repr(r["greedy_first3"]) for r in rs).most_common(3)
    line = f"{fmt:52} {size:>4} {variant:9} {n:>2} {round(mean('prompt_tokens')):>5} {mean('p_valid'):8.3f} {mean('p_question'):6.3f} {mean('p_guess'):6.3f} {mean('p_first_whitespace'):6.3f} {greedy_ok:>6}/{n:<2} {ends:>4} {distinct:>8}  {top}"
    if fmt.startswith("R0"):
        line += f"  [matches saved: {sum(r['greedy_first3'] == saved[(variant, r['game_id'])] for r in rs)}/{n}]"
    print(line)
