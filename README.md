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
            +-- Episode A: 8 modes (LoRA + resonance key)
            +-- Episode B: 8 modes (LoRA + resonance key)
            |
            +-- Resonance Gating: hidden_state dot resonance_key
            +-- Dynamic blending: softmax(mode_weights) * mode_delta
```

## Files

- `episodic_memory.py` — Core implementation (EpisodicMode, EpisodicLayer, EpisodicMemorySystem)
- `demo.py` — Runnable demo with legal vs. mythic episodes
- `requirements.txt` — Dependencies

## Usage

```bash
pip install -r requirements.txt
python demo.py
```

The demo will:
1. Load `gpt2` (124M params)
2. Encode a legal brief and a mythic passage as episodic weight traces
3. Train the LoRA modes (40 epochs each, ~30 seconds on GPU)
4. Generate from:
   - Base model (no memory)
   - Pure legal memory
   - Pure myth memory
   - Blended saddle state (50/50)
   - Manual basin hop (legal -> myth mid-generation)

## Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `layer_indices` | Which transformer layers to inject episodic memory | `[6, 7, 8]` |
| `num_modes` | Modes per episode (k-means clusters) | `8` |
| `rank` | LoRA rank | `4` |
| `lr` | Training learning rate | `5e-4` |
| `num_epochs` | Training epochs per episode | `40` |

## How It Works

### 1. Encoding
Run the episode through the frozen base model. Capture hidden states *before* the MLP. Cluster them via k-means. Each cluster becomes a mode with:
- **Resonance key**: centroid hidden state (determines when this mode activates)
- **LoRA weights**: learnable perturbation initialized near zero

### 2. Training
Freeze the base model. Isolate one episode (alpha=1.0, all others 0.0). Train only the LoRA parameters via next-token cross-entropy loss. Each mode learns to perturb the MLP output for tokens that resonate with its key.

### 3. Inference
Load episodes with mixing weights (`alpha`). During generation:
- Compute resonance scores: cosine similarity between current hidden state and each mode's key
- Softmax-gate the mode deltas
- Sum across episodes, weighted by alpha
- Add to base MLP output

At 50/50 blend, both episode traces compete. The legal modes activate on legal-like hidden states; myth modes on myth-like states. At boundary tokens, both pull — creating the **saddle state**.

## Next Steps

- **Controller**: Replace manual `alphas` with an LSTM that modulates episode attention based on prediction entropy
- **Sleep phase**: Consolidate frequently-visited saddle states into base weights via subspace-constrained updates
- **Scaling**: Test on larger models (GPT-2 Medium, LLaMA-7B)

## Citation / Origin

This implementation was developed as a proof-of-concept for reconstructive episodic memory in neural networks, where "remembering" means re-instantiating a past cognitive state rather than retrieving compressed text.
