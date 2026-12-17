import json, sys, random, collections
from forms_data import load_forms
tag = sys.argv[1]; n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 40
P = json.load(open(f"results/{tag}.preds.json"))
demo = load_forms("/workspace/models/ds-forms/demo.jsonl")
test = [f for f in load_forms("/workspace/models/ds-forms/test.jsonl") if all(len(r.allowed) <= 26 for r in f)]
test = random.Random(0).sample(test, n_test)
for name, forms in [("demo_real", demo), ("test_synth", test)]:
    rows = [r for f in forms for r in f]
    c = collections.defaultdict(lambda: [0, 0]); conf = collections.Counter()
    for r, (p, _) in zip(rows, P[name]):
        g = r.allowed.index(r.label); pa = r.options[r.allowed[p]].split(" ")[0]
        c[(r.role, r.gold_action)][0] += p == g; c[(r.role, r.gold_action)][1] += 1
        if p != g: conf[(r.gold_action, pa)] += 1
    print(name, {f"{k[0]}/{k[1]}": f"{v[0]}/{v[1]}" for k, v in sorted(c.items())})
    print("  errors gold->pred:", dict(conf.most_common(6)))
