# correctness: prefix-cached scores must match full batched scores
import sys, random; sys.argv=['x']; sys.path.insert(0,'.')
import torch, bench4b as B
from forms_data import load_forms
model, tok = B.load_merged()
ids=[tok.encode(c,add_special_tokens=False)[0] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
ch=B.FastChooser(model,tok,ids)
forms=random.Random(1).sample([f for f in load_forms('/workspace/models/ds-forms/test.jsonl') if all(len(r.allowed)<=26 for r in f)],4)
for f in forms:
    a=ch.score(f[:8],f); b=ch.score_prefix(f[:8],f)
    d=max(abs(x-y) for ra,rb in zip(a,b) for x,y in zip(ra,rb))
    agree=sum(max(range(len(ra)),key=ra.__getitem__)==max(range(len(rb)),key=rb.__getitem__) for ra,rb in zip(a,b))
    print(f"maxabs prob diff {d:.4f}  argmax agree {agree}/8  prefix frac {ch.last_prefix_frac:.2f}")
