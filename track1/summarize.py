import json
rows=[("v0_naive_refkernels","Naive: repo FourBModel.forward, one element/call, reference PyTorch kernels"),
("v1_naive_hubkernels","+ fla / causal-conv1d kernels (Hub kernels)"),
("v2_letterhead","+ letter-only readout (26 lm_head rows, last position only)"),
("v3_batched","+ batch a form's elements per forward pass (chunks of 16)"),
("v4_prefix","+ shared-prefix reuse (screen prefilled once per form)"),
("v5_prefix_int8wo","+ torchao int8 weight-only"),
("v5_prefix_int8dq","+ torchao int8 dynamic-activation (eager, no compile)")]
base=json.load(open("results/v0_naive_refkernels.json"))["splits"]
out=[]
for tag,desc in rows:
    r=json.load(open(f"results/{tag}.json")); s=r["splits"]
    out.append({"tag":tag,"desc":desc,"peak_gib":r["peak_gib"],**{f"{k}_{m}":s[k][m] for k in s for m in ("top1","p50_form_s","p99_form_s")},
                **{f"{k}_speedup_p50":round(base[k]["p50_form_s"]/s[k]["p50_form_s"],2) for k in s}})
tg=json.load(open("results/tiny_cuda.json"))["splits"]; tc=json.load(open("results/tiny_cpu.json"))["splits"]
json.dump({"variants":out,"tiny_cuda":tg,"tiny_cpu":tc},open("results/summary.json","w"),indent=1)
print(f"{'variant':22} {'real top1':>9} {'real p50':>9} {'x':>5} {'syn top1':>8} {'syn p50':>8} {'syn p99':>8} {'x':>5} {'peakGiB':>7}")
for o in out: print(f"{o['tag']:22} {o['demo_real_top1']:9.3f} {o['demo_real_p50_form_s']:9.2f} {o['demo_real_speedup_p50']:5.1f} {o['test_synth_top1']:8.3f} {o['test_synth_p50_form_s']:8.2f} {o['test_synth_p99_form_s']:8.2f} {o['test_synth_speedup_p50']:5.1f} {o['peak_gib']:7.1f}")
print("tiny cuda", tg["demo_real"]["top1_all_options"], tg["demo_real"]["p50_form_s"], tg["test_synth"]["top1_all_options"], tg["test_synth"]["p50_form_s"])
