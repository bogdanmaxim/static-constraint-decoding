# Model Compatibility Analysis for STATIC Constraint Decoding

## Context

Analysis of STATIC (Sparse Transition-Accelerated Trie Index for Constrained decoding) compatibility with different model backends: general transformer models, MLX-based models, and GGUF-format models.

---

## Key Architectural Insight

STATIC's model interface is **extremely minimal**. The decoding functions (`sparse_transition_torch` and `sparse_transition_jax`) accept a `model` parameter that must satisfy only one contract:

- **Input**: `input_ids` tensor of shape `(batch_size, seq_len)`
- **Output**: logits tensor of shape `(batch_size, 1, vocab_size)`

The constraint engine itself (`csr_utils.py`) has **zero model coupling** — it operates purely on integer token ID sequences and a `vocab_size` parameter. No tokenizer objects, no model weights, no architecture assumptions.

---

## Q1: Does this work with any transformer-based language model?

**Yes, with caveats.**

### What works directly
- Any model that produces logits over a vocabulary works. The system is architecture-agnostic — it doesn't care about attention heads, layer count, or model internals.
- HuggingFace Transformers models work via a thin wrapper (e.g., wrap `AutoModelForCausalLM` to match the expected `forward()` signature).

### Caveats
1. **Fixed-length Semantic IDs**: STATIC assumes all valid sequences have the **same length** `L`. This is designed for generative retrieval (where document IDs are fixed-length codes), not for general-purpose grammar-constrained generation (e.g., "output valid JSON"). For variable-length constraints, a different approach like Outlines/lm-format-enforcer would be needed.
2. **Separate vocab assumption**: The `vocab_size` parameter for STATIC is typically small (512–2048) representing a Semantic ID codebook, not the full LLM vocabulary (32K–128K). In a real generative retrieval system, the LLM is fine-tuned to output SID tokens from this small codebook.
3. **Beam search only**: The decoding loop is a deterministic beam search. There's no sampling (temperature, top-p, etc.). This is appropriate for retrieval but limits general-purpose use.
4. **Framework lock-in at the decoding layer**: You need either a PyTorch model (for `decoding_pt.py`) or a JAX model (for `decoding_jax.py`). The index builder (`csr_utils.py`) is pure NumPy and framework-agnostic.

### Files involved
- `static_decoding/decoding_pt.py` — PyTorch beam search
- `static_decoding/decoding_jax.py` — JAX beam search
- `static_decoding/csr_utils.py` — Index builder, no model dependency

---

## Q2: How would this apply to MLX-based models?

**Requires a new decoding harness (medium effort).**

### What MLX is
MLX is Apple's array framework for Apple Silicon, similar to NumPy/JAX with GPU acceleration via Metal. Models like Mistral, Llama, Phi run on MLX via `mlx-lm`.

### What would be needed
1. **Index builder (`csr_utils.py`)**: Works as-is — it's pure NumPy. The output arrays can be converted to `mlx.core.array`.
2. **New decoding harness**: A new `decoding_mlx.py` file modeled after the existing JAX or PyTorch versions (~300 lines). Key translations:
   - `jnp.array` → `mx.array`
   - `jax.nn.log_softmax` → `mx.softmax` (then log)
   - `lax.top_k` → manual argsort or MLX equivalent
   - `lax.dynamic_slice` → MLX slicing
   - `jnp.where` → `mx.where`
   - JIT compilation: MLX has `mx.compile()` similar to `jax.jit`
3. **Model wrapper**: MLX-LM models already produce logits; just need shape alignment.

### Challenges
- MLX lacks `lax.top_k` — would need `mx.argpartition` or `mx.argsort`
- MLX's `dynamic_slice` equivalent may differ
- MLX's scatter/gather operations may have different semantics
- Testing on Apple Silicon hardware required

### Effort estimate
~300 lines of new code (one file), plus tests. The JAX version is the closest analog since MLX's API is JAX-inspired.

---

## Q3: How would this apply to GGUF models?

**Requires an integration layer (higher effort, different architecture).**

### What GGUF is
GGUF is a quantized model file format used by llama.cpp, ollama, and similar CPU/GPU inference engines. Models are loaded and run by a C++ runtime, not by Python tensor frameworks.

### Fundamental challenge
STATIC's current design assumes the model and constraint engine share the **same tensor runtime** (both in PyTorch, or both in JAX). With GGUF:
- The model runs in llama.cpp's C++ runtime
- The constraint data structures would need to live in Python/NumPy or be ported to C++

### Integration approaches

**Approach A: Logit-level hook (easiest)**
- Use llama.cpp's Python bindings (`llama-cpp-python`) which expose logits after each forward pass
- Build the STATIC index in NumPy (works as-is)
- At each decoding step:
  1. Get logits from llama.cpp → NumPy array
  2. Apply STATIC mask in NumPy
  3. Feed constrained token back to llama.cpp
- **Downside**: CPU↔Python round-trip per token, losing the "accelerator-native" advantage

**Approach B: Custom sampler in llama.cpp (best performance)**
- Port the CSR lookup kernel to C++ within llama.cpp's sampling pipeline
- The CSR data structure is simple enough (two arrays) to implement in C++
- Avoids Python overhead entirely
- **Downside**: Requires C++ development and maintaining a fork

**Approach C: Grammar-based constraints in llama.cpp**
- llama.cpp already supports GBNF grammar-based constrained decoding
- Could express the constraint set as a grammar rule
- **Downside**: Not equivalent — STATIC's trie-based approach is more efficient for large enumerated constraint sets than grammar parsing

### Key consideration
The entire value proposition of STATIC is **accelerator-native vectorized masking** — it avoids CPU↔GPU sync by keeping everything on the accelerator. GGUF models typically run partially on CPU, so the performance story changes. For GGUF, simpler constraint methods (like llama.cpp's built-in grammar support) may be equally effective since the CPU bottleneck is already accepted.

---

## Summary

| Backend | Compatibility | Effort | Notes |
|---------|--------------|--------|-------|
| Any Transformer (PyTorch) | Direct | Thin wrapper | Just match the `forward()` signature |
| Any Transformer (JAX) | Direct | Thin wrapper | Just match the `__call__` signature |
| MLX | New harness needed | ~300 LOC | JAX version is closest analog |
| GGUF (llama.cpp) | Integration layer | Medium-High | Loses accelerator-native advantage; consider llama.cpp's built-in grammar support instead |
