"""cua-s1-forms (706K tinyx) on the same forms: top-1 with all options (its native
contract) and with the 4B's role-pruned options, plus per-form latency."""
import json, sys, time, random, argparse
import torch
sys.path.insert(0, "/workspace/cua/libs/cua-s1/python/src")
from cua_s1.model import load_checkpoint, ChoiceExample
from forms_data import load_forms

def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs)-1, int(round(q/100*(len(xs)-1))))]

ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--test-forms", type=int, default=100); a = ap.parse_args()
torch.set_num_threads(a.threads)
model, coll, cfg = load_checkpoint("/workspace/models/cua-s1-forms/cua-s1-forms.safetensors", a.device)
dev = next(model.parameters()).device
demo = load_forms("/workspace/models/ds-forms/demo.jsonl")
test_all = load_forms("/workspace/models/ds-forms/test.jsonl")
test_ok = [f for f in test_all if all(len(r.allowed) <= 26 for r in f)]
splits = {"demo_real": demo, "test_synth": random.Random(0).sample(test_ok, a.test_forms), "test_synth_full": test_all}
rep = {"device": a.device, "threads": a.threads, "params": sum(p.numel() for p in model.parameters()), "splits": {}}
with torch.no_grad():
    for f in splits["test_synth"][:5]:
        b = coll([ChoiceExample(r.context, tuple(r.options), r.label) for r in f]); model({k: v.to(dev) for k, v in b.items()})
    for name, forms in splits.items():
        lat, ok_full, ok_pruned, n, fo_full, fo_pr = [], 0, 0, 0, 0, 0
        for f in forms:
            if a.device == "cuda": torch.cuda.synchronize()
            t = time.perf_counter()
            b = coll([ChoiceExample(r.context, tuple(r.options), r.label) for r in f])
            logits = model({k: v.to(dev) for k, v in b.items()}).float().cpu()
            if a.device == "cuda": torch.cuda.synchronize()
            lat.append(time.perf_counter() - t)
            af = ap_ = True
            for r, lg in zip(f, logits):
                lg = lg[: len(r.options)]
                c1 = int(lg.argmax()) == r.label
                masked = torch.full_like(lg, float("-inf")); masked[r.allowed] = lg[r.allowed]
                c2 = int(masked.argmax()) == r.label
                ok_full += c1; ok_pruned += c2; af &= c1; ap_ &= c2
            n += len(f); fo_full += af; fo_pr += ap_
        rep["splits"][name] = {"forms": len(forms), "elements": n,
            "top1_all_options": round(ok_full/n, 4), "top1_role_pruned": round(ok_pruned/n, 4),
            "form_acc_all_options": round(fo_full/len(forms), 4), "form_acc_role_pruned": round(fo_pr/len(forms), 4),
            "p50_form_s": round(pct(lat, 50), 5), "p99_form_s": round(pct(lat, 99), 5), "elements_per_s": round(n/sum(lat), 1)}
print(json.dumps(rep, indent=1))
json.dump(rep, open(f"results/tiny_{a.device}.json", "w"), indent=1)
