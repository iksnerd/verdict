"""Time and profile Grafana's Gavel-1 Nano on this machine. Prints only timings, never session text.

    python bench.py card                       # the two model-card examples (want ~0.63 and ~0.41 P(pass))
    python bench.py scale 2000 4000 8000 16000 # time sessions of about N tokens (synthetic filler)
    python bench.py profile 16000              # where the time goes: attention, DeltaNet, MLP

Options: --model PATH_OR_HF_ID (default: $GAVEL_NANO_DIR, else the Hub id), --revision SHA, --device cuda|mps|cpu.
The model runs custom code (trust_remote_code). Review it and keep the revision pinned.
"""
import argparse
import collections
import json
import os
import resource
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

HUB_ID = "grafanalabs/gavel-1-nano"
PINNED_REVISION = "bf6e6dd05d6b1c183e191d2481199c587a9f282b"  # the revision these numbers were measured at
card = json.loads((Path(__file__).parent / "outcome.json").read_text())
OUTCOME, GOOD = card["OUTCOME"], card["GOOD"]
BAD = GOOD.replace("The slow span is shipping.rates: 3,556 of the 3,712 ms.", "The slow span is db.query: 120 ms.")
assert BAD != GOOD

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["card", "scale", "profile"])
ap.add_argument("tokens", nargs="*", type=int)
ap.add_argument("--model", default=os.environ.get("GAVEL_NANO_DIR", HUB_ID))
ap.add_argument("--revision", default=PINNED_REVISION)
ap.add_argument("--device", default=None)
args = ap.parse_args()

device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
is_local = Path(args.model).exists()
rev = {} if is_local else {"revision": args.revision}


def sync():
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def mem_gb():
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 1e9
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS, KB on Linux


t0 = time.time()
judge = AutoModel.from_pretrained(args.model, trust_remote_code=True, device=device, **rev)
tok = AutoTokenizer.from_pretrained(args.model, **rev)
print(f"device={device} torch={torch.__version__} load={time.time()-t0:.1f}s mem={mem_gb():.2f}GB", flush=True)
try:
    import importlib
    rt = importlib.import_module(type(judge).__module__.replace("modeling_d3", "d3_runtime"))
    print("kernels", rt.kernel_report(), flush=True)
except Exception as e:  # informational only
    print("kernel_report unavailable:", repr(e), flush=True)


def run(state):
    sync()
    t = time.perf_counter()
    r = judge.system_one(state=state, questions={"outcome": OUTCOME})
    sync()
    return time.perf_counter() - t, r["answers"]["outcome"]["probabilities"]


def build(n_tokens):
    head = GOOD.split("</session>")[0]
    lines, i = [], 0
    while True:
        body = json.dumps({"i": i, "rows": [{"ts": 1700000000 + i * 7 + j, "svc": "orders-api", "dur_ms": (i * 31 + j * 17) % 4000, "msg": f"span {i}-{j} ok"} for j in range(6)]})
        lines.append(f'Agent: Call "tempo.search" ["x{i}"] ✓: {{"service":"orders-api","page":{i}}}\nTool: Result ["x{i}"] ✓: {body}\n')
        i += 1
        text = head + "".join(lines) + "Agent: The slow span is shipping.rates: 3,556 of the 3,712 ms.\n</session>"
        if i % 10 == 0 and len(tok(text)["input_ids"]) >= n_tokens:
            return text, len(tok(text)["input_ids"])


def fmt(p):
    return {k: round(v, 3) for k, v in p.items()}


if args.mode == "card":
    for name, s in (("good (card says 0.63)", GOOD), ("contradicted (card says 0.41)", BAD)):
        run(s)  # warm-up
        dt, p = run(s)
        print(f"{name}: {dt:.2f}s P={fmt(p)}")

elif args.mode == "scale":
    run(GOOD)  # warm-up
    for n in args.tokens or [2000, 4000, 8000, 16000]:
        state, real = build(n)
        try:
            dt, p = run(state)
            print(f"tokens={real} time={dt:.1f}s mem={mem_gb():.2f}GB P={fmt(p)}", flush=True)
        except Exception as e:
            print(f"tokens={real} FAILED {type(e).__name__}: {str(e)[:200]}")
            break

else:  # profile
    import importlib
    Q = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    layers = judge._require().backbone.language_model.layers
    acc, cnt = collections.defaultdict(float), collections.Counter()

    def timed_fn(name, fn):
        def w(*a, **k):
            sync(); t = time.perf_counter()
            out = fn(*a, **k)
            sync(); acc[name] += time.perf_counter() - t; cnt[name] += 1
            return out
        return w

    Q.torch_chunk_gated_delta_rule = timed_fn("delta rule function", Q.torch_chunk_gated_delta_rule)
    Q.causal_conv1d_fn = timed_fn("causal conv1d", Q.causal_conv1d_fn)

    def hook(mod, name):
        st = {}

        def pre(_m, _i):  # must return None: a returned value would replace the module's input
            sync()
            st["t"] = time.perf_counter()

        def post(_m, _i, _o):  # same for the output
            sync()
            acc[name] += time.perf_counter() - st["t"]
            cnt[name] += 1

        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post)

    n_lin = sum(hasattr(l, "linear_attn") for l in layers)
    names = (f"DeltaNet layers ({n_lin})", f"full-attention layers ({len(layers)-n_lin})", f"mlp ({len(layers)})")
    for l in layers:
        hook(l.linear_attn if hasattr(l, "linear_attn") else l.self_attn, names[0] if hasattr(l, "linear_attn") else names[1])
        hook(l.mlp, names[2])
    state, real = build((args.tokens or [16000])[0])
    run(state)  # warm-up
    acc.clear(); cnt.clear()
    total, p = run(state)
    print(f"tokens={real} total={total:.1f}s P={fmt(p)}")
    for k, v in sorted(acc.items(), key=lambda kv: -kv[1]):
        print(f"  {k:30s} {v:7.2f}s {100*v/total:4.0f}%  calls={cnt[k]}")
    rest = total - sum(acc[n] for n in names)
    print(f"  {'other (norms, embed, readout)':30s} {rest:7.2f}s {100*rest/total:4.0f}%")
