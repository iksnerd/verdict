# Gavel-1 Nano timing

Times and profiles Grafana's Gavel-1 Nano (`grafanalabs/gavel-1-nano`, Apache-2.0) on one machine. It prints
timings only and never prints session text. `outcome.json` is the model card's question and example session,
copied from the card's README (Apache-2.0).

The model runs custom code from its repository (`trust_remote_code`). Read it first. `bench.py` pins the
revision it was measured at.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
# the card's requirements.txt, minus flash-linear-attention unless you want the CUDA/ROCm fast path
pip install "torch>=2.8" "transformers==5.17.0" "accelerate>=1.10" "safetensors>=0.6" \
  "huggingface_hub>=1.0" einops "pillow>=10" torchvision opencv-python-headless

python bench.py card                  # want P(pass) about 0.63 and 0.41
python bench.py scale 2000 8000 16000 # time and memory by session size
python bench.py profile 16000         # share of time: attention, DeltaNet, MLP
```

`--model PATH` (or `$GAVEL_NANO_DIR`) points at an existing download; `--device cuda|mps|cpu` overrides the pick.
With `flash-linear-attention` installed the DeltaNet layers use Grafana's fast kernels; without it they fall back to
PyTorch and the first lines of output say which (`kernels ...`).

## Measured on an Apple M3 Pro, 18 GB, PyTorch MPS, no flash-linear-attention

The model card's two examples give P(pass) 0.632 and 0.406 (card: 0.63 and 0.41).

| session tokens | time | MPS memory |
|---:|---:|---:|
| 3.1k | 3.0 s | 5.6 GB |
| 6.2k | 6.1 s | 5.6 GB |
| 9.3k | 10.5 s | 6.7 GB |
| 18.7k | 28.4 s | 7.8 GB |

Where the time goes at 18.6k tokens (31.7 s, one warm run): full-attention layers 44%, DeltaNet layers 21%
(the gated delta rule function itself is 9%), MLP 20%, the rest 15%. Single runs on synthetic filler text.

Findings, the llama.cpp result and what to test next: [FINDINGS.md](FINDINGS.md).
