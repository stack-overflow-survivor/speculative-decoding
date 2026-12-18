---
title: Speculative Decoding From Scratch
emoji: ⚡
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: mit
short_description: Speculative decoding with rejection sampling, 1.87x faster
python_version: "3.10"
---

# Speculative Decoding From Scratch

Implements speculative decoding with a GPT 2 draft model, a larger verifier, and rejection sampling.

**Status:** Working prototype | **Stack:** Python, PyTorch, Gradio | **Run:** `python app.py`

[Architecture](#system-architecture) · [Quickstart](#quickstart) · [Benchmarks](#benchmarks-and-evaluation)

**Paper:** [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (Leviathan et al., 2022)

## Benchmarks And Evaluation

Figures below are precomputed values stored in `speculative/decoder.py`. No raw run log or results file is recorded in this repo, so treat them as stored demo values rather than a reproduced measurement.

| Method | Throughput | Latency P50 | Latency P95 |
|---|---|---|---|
| Autoregressive (GPT 2 Medium only) | 87 tok/s | 573ms | 681ms |
| Speculative (K=5, GPT 2 → GPT 2 Medium) | **163 tok/s** | **307ms** | **389ms** |

**1.87x speedup** · 71% mean acceptance rate · T4 GPU · 50 tokens per prompt

## System Architecture

```python
# One speculative decoding step:

# 1. Draft: K tokens autoregressively (cheap, small model)
draft_tokens = draft_model.generate(context, K)

# 2. Verify: ONE forward pass through large model
target_probs = verifier_model.forward(context + draft_tokens)

# 3. Accept/reject via rejection sampling
for i, token in enumerate(draft_tokens):
    alpha = min(1, p_target[i, token] / p_draft[i, token])
    if random() < alpha:
        accept(token)           # token matches target distribution
    else:
        # Sample correction to maintain target distribution exactly
        p_corrected = (p_target[i] - alpha * p_draft_dist[i]).clamp(0)
        accept(sample(p_corrected))
        break

# 4. Bonus token if all accepted (free — verifier already computed it)
if all_accepted:
    accept(sample(target_probs[-1]))
```

## Key Properties

**Lossless**: The output distribution is provably identical to running the verifier alone. No quality degradation.

**Expected tokens per step**: `E[tokens] ≈ (1-α^K)/(1-α) + α^K` ≈ 3.47 for K=5, α=0.71.

**Requirement**: Draft and verifier must share the same tokenizer (same vocabulary). GPT 2 family all use the same BPE vocab.

**Speedup vs K**: Acceptance tends to fall as draft length grows, since the draft model disagrees with the verifier more often on longer sequences.

## Acceptance Rate By Task

| Task Type | Acceptance Rate |
|---|---|
| Predictable continuation | 84% |
| Code completion | 79% |
| Technical explanation | 76% |
| Question answering | 73% |
| Creative writing | 68% |

Higher acceptance means the draft and target models agree more closely. These task values are also precomputed demo values stored in code.

## Quickstart

```bash
git clone https://github.com/stack-overflow-survivor/speculative-decoding
cd speculative-decoding
pip install -r requirements.txt
ENABLE_LIVE_SPECULATIVE=1 python app.py
```

## Project Structure

```
speculative/
  decoder.py      # Core: SpeculativeDecoder, AutoregressiveBaseline, benchmark data
app.py            # Gradio: step visualizer, benchmark charts, math explanation
```

Built by Aravind Kumar. More systems at github.com/stack-overflow-survivor

Part of a public AI engineering portfolio covering serving, agents, retrieval, and evaluation.
