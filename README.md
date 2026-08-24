# Episodic Memory Hallucinator

An experimental neural architecture where episodic memory is stored not as retrievable vectors, but as **reconfigurable weight perturbations** (LoRA traces) that dynamically alter how the network processes information.

## Core Idea

- **Standard RAG**: Retrieve text chunks, prepend to prompt.
- **This system**: Retrieve *cognitive modes* — weight-space perturbations that make the network temporarily "become" a past self.
- **Saddle states**: Blending two episodic traces creates a transient hybrid cognitive state that neither episode contained.

## Architecture

```
Base Transformer (frozen)
    |
    +-- EpisodicLayer [replaces MLP at selected depths]
            |
            +-- crystallized_delta: persistent, alpha-independent base correction
            |     (folded in by the sleep phase; zero until sleep() is run)
            |
            +-- Episode A: 8 modes (LoRA + resonance key)
            +-- Episode B: 8 modes (LoRA + resonance key)
            |
            +-- Resonance Gating: hidden_state dot resonance_key
            +-- Dynamic blending: softmax(mode_weights) * mode_delta

SaddleController (optional)
    |
    +-- Senses per-mode resonance + rolling perplexity + current alphas
    +-- Outputs new alphas (softmax) and temperature (clamped [0.1, 2.0])
    +-- Trained via REINFORCE to seek coherent multi-episode blends
```

## Files

- `episodic_memory.py` — Core implementation: `EpisodicMode`, `EpisodicLayer`, `SaddleController`, `EpisodicMemorySystem`
- `demo.py` — Runnable demo: manual blending, the saddle-seeking controller, and the sleep phase
- `requirements.txt` — Dependencies

## Usage

```bash
pip install -r requirements.txt
python demo.py
```

The demo will:
1. Load `gpt2` (124M params)
2. Encode a legal brief and a mythic passage as episodic weight traces
3. Train the LoRA modes (80 epochs each, rank 16)
4. Generate from:
   - Base model (no memory)
   - Pure legal memory
   - Pure myth memory
   - Blended saddle state (50/50)
   - Manual basin hop (legal -> myth mid-generation)
5. Train a `SaddleController` via REINFORCE and generate with it choosing alphas/temperature automatically
6. Run the sleep phase (explore -> crystallize -> prune) and show base-only generation afterward

## Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `layer_indices` | Which transformer layers to inject episodic memory | `[6, 7, 8]` |
| `num_modes` | Modes per episode (k-means clusters) | `8` |
| `rank` | LoRA rank | `16` |
| `lr` | Training learning rate | `1e-3` |
| `num_epochs` | Training epochs per episode | `80` |

## How It Works

### 1. Encoding
Run the episode through the frozen base model. Capture hidden states *before* the MLP. Cluster them via k-means (15 iterations). Each cluster becomes a mode with:
- **Resonance key**: cluster centroid hidden state (determines when this mode activates)
- **LoRA weights**: learnable perturbation initialized near zero

### 2. Training
Freeze the base model. Isolate one episode (alpha=1.0, all others 0.0). Train only the LoRA parameters via next-token cross-entropy loss. Each mode learns to perturb the MLP output for tokens that resonate with its key.

### 3. Inference
Load episodes with mixing weights (`alpha`). During generation:
- Compute resonance scores: cosine similarity between current hidden state and each mode's key
- Softmax-gate the mode deltas
- Sum across episodes, weighted by alpha
- Add to base MLP output (plus any `crystallized_delta` from a prior sleep phase)

At 50/50 blend, both episode traces compete. The legal modes activate on legal-like hidden states; myth modes on myth-like states. At boundary tokens, both pull — creating the **saddle state**.

### 4. Saddle-seeking controller

`SaddleController` (`attach_controller`, `train_controller`, `generate_with_controller`) is a small 2-layer MLP policy that dynamically sets alphas and temperature at every generation step, instead of a human picking them manually.

- **Input**: per-(episode, mode) resonance at the current position, rolling perplexity, current alphas.
- **Output**: a new alpha distribution (softmax over episodes) and a sampling temperature (clamped `[0.1, 2.0]`).
- **Training**: REINFORCE. Each rollout samples a short trajectory while the controller stochastically picks actions; reward is `-mean_nll + entropy_lambda * mean_alpha_entropy - temp_lambda * (mean_temp - 1)^2`.
  - NLL is evaluated at temperature=1 regardless of the temperature actually used for sampling. Evaluating under the sampling temperature itself is a reward-hacking trap: it lets the controller trivially minimize NLL by collapsing temperature toward 0, independent of whether the blend is actually coherent. Decoupling sampling from evaluation removes that shortcut.
  - The entropy bonus discourages alpha collapsing onto a single episode; the temperature penalty discourages compensating with near-greedy decoding instead of a genuine blend.

### 5. Sleep phase

`sleep()` (or its phases individually: `sleep_explore`, `sleep_crystallize`, `sleep_prune`) consolidates recurring multi-episode blends into the base pathway:

1. **Explore**: randomly blend 2-4 episodes at elevated temperature, generate synthetic sequences, keep the ones that stay coherent (below a perplexity threshold) despite the blend — evidence of a genuine shared "proto-mode".
2. **Crystallize**: pool the pre-MLP hidden states from proto-sequences, compute `delta_W = U @ diag(lambda) @ U^T`, where `U` is the PCA basis (top singular vectors) of the pooled hidden states and `lambda` is fit by least squares to reproduce the episodic delta those states actually produced. This is folded into a persistent `crystallized_delta` correction on the layer (not into `base_layer`'s own weights — GPT-2's MLP expands to 4x hidden_dim before projecting back down, so neither of its weight matrices is square and `delta_W` has no consistent shape to add into directly).
3. **Prune**: orthogonalize each mode's `lora_A` against the newly crystallized subspace (so it stops re-representing what the base now handles directly), shrink surviving modes by `gamma`, and drop any that have decayed near zero.

## Citation / Origin

This implementation was developed as a proof-of-concept for reconstructive episodic memory in neural networks, where "remembering" means re-instantiating a past cognitive state rather than retrieving compressed text.
