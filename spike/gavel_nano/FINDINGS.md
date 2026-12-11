# Gavel-1 on Claude Code sessions: findings and what to check next

Status 2026-12-11. A spike, not a result. Everything here was measured on one Apple M3 Pro (18 GB). Session text
never appears in this repo: only counts, sizes and probabilities.

## What was tested

| Model | Tested | Result |
|---|---|---|
| Gavel-1 Nano (2.2B) | yes | Runs on MPS and on llama.cpp. On real Claude Code segments it ranks good and bad work barely above chance. |
| Gavel-1 Flash (4.5B) | **no** | The stronger judge (Grafana: 64.2 vs Nano 37.7 on its own bench). Needs the `pplx_decider` package. Next thing to run. |
| O11y-1 Flash (27.8B chat model) | no | Model card read only. Too big for 18 GB at BF16; no MLX build. |

## Engine: llama.cpp works for Nano

Upstream llama.cpp merged d3 support (PR #30383, in tag v1.1.1). Homebrew's older build predates it: build from the tag.
Converted with the unchanged `convert_hf_to_gguf.py`, then `llama-quantize --output-tensor-type f32 ... BF16`
(5.8 GB). Serve with `-np 1 -c N -b N -ub N -fa on`, where N covers the longest session: non-causal attention needs
`n_ubatch >= n_tokens`. `POST /v1/systemone` is the same wire shape as the model card's server.

Parity against the PyTorch reference, same synthetic sessions: max |dP| 0.0005 to 0.0022. Card examples 0.6284 and 0.4089.

| tokens | PyTorch MPS | llama.cpp (Metal) |
|---:|---:|---:|
| 3.1k | 3.0 s | 2.3 s |
| 6.2k | 6.1 s | 4.6 s |
| 9.3k | 10.5 s | 7.4 s |
| 18.7k | 28.4 s | 19.2 s |

About 1.3 to 1.5x, not 10x: the laptop GPU is compute-bound. Not measured: memory, 32k tokens, real sessions.
Gavel-1 Flash would be scored **wrong, silently** by this converter (it ignores Flash's non-causal setting and the prompt
layout differs); it needs an upstream patch, so run Flash on PyTorch.

## Does Nano rank real agent work? Weak or no

40 single-request segments (one user request and what the agent did, from `transcripts.segment`), each under the 32 KB
budget so nothing is truncated. Labels came from four Opus judges reading the full segment, not from the repo owner:
31 pass, 5 partial, 2 fail, 2 cannot-judge. AUROC of "P(pass) ranks good above bad" (7 bad, 31 good):

| signal | AUROC |
|---|---:|
| Nano P(pass), newlines verbatim | 0.63 |
| Nano, newlines escaped / indented | 0.58 / 0.58 |
| fewer tool calls | 0.81 |
| fewer tokens | 0.71 |

Too few bad examples to conclude anything firm. Nano gave good segments a mean P(pass) of 0.27, so it does not
separate them. Caveats: the labels are a stronger model's, not a person's; Nano was trained on synthetic observability
sessions, so Claude Code work is out of domain.

Two things found on the way:

- **Reader bug (fixed here).** Harness messages (`<task-notification>`, `<bash-*>`, `[Request interrupted ...]`) were
  read as user requests and cut segments mid-task. The first judge round was invalid because of it.
- **Truncation bias.** The fixed question text says removed text is not evidence of a problem, so heavy truncation pushes
  scores toward pass. Whole sessions here are mostly over budget (median about 780 KB), which is why this used segments.

## What to check on the other machine

The point of this branch is a machine that has Grafana, where the agent sessions are closer to what Gavel was trained on
(observability investigations).

1. **Run Gavel-1 Flash** on the same kind of segments. Pin the revision, read `pplx_decider` before running it.
2. **Score investigation sessions** that used the Grafana MCP. Render with `python -m transcripts render`, split with
   `transcripts.segment.segments`, and have a person label 40 or more (fail / partial / pass).
3. **Compare against baselines** (tool-call count, token count), as above. A judge that does not beat "fewer calls is
   better" is not worth running.
4. **Keep session text private.** Do not copy sessions into this repo or send them to a hosted API. Report counts
   and AUROC only.

Not done: O11y-1 Flash as an agent driving the MCP; any MLX port; publishing a GGUF (the base model already has one).
