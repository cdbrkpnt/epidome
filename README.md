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
            +-- Episode: legal (8 modes) / myth (8 modes) / drama (8 modes)
            |
            +-- Resonance Gating: hidden_state dot resonance_key
            +-- Dynamic blending: softmax(mode_weights) * mode_delta

SaddleController (optional)
    |
    +-- Senses per-mode resonance + rolling perplexity + current alphas
    +-- Outputs alphas (softmax), temperature (clamped [0.1, 2.0]), and a
    |     saddle-intent trigger that can force a uniform exploration burst
    +-- Trained via REINFORCE to seek coherent multi-episode blends

HierarchicalEpisodicSystem (optional, hierarchical.py)
    |
    +-- Groups flat episode slots into named "episodes" of "scenes"
    +-- flat_alpha = episode_alpha * scene_alpha (composed)
    +-- HierarchicalController: episode-level head -> scene-level head

MetaCognitionLayer (optional, meta.py)
    |
    +-- 2-layer, 128-dim Transformer reading (alphas, resonance, temp) history
    +-- Trained (on rule-labeled synthetic data) to classify state, then
          composes a stream-of-consciousness commentary sentence

Journal (journal.py) -- SQLite log of every generation's alphas, perplexity,
  resonance entropy, and saddle status, plus sleep-cycle perplexity history

experiment.py -- System A (this architecture) vs. System B (naive RAG
  baseline): automated proxy metrics + a CSV for real human ratings
```

## Files

- `episodic_memory.py` — Core implementation: `EpisodicMode`, `EpisodicLayer`, `SaddleController`, `EpisodicMemorySystem` (encode/train/generate, the controller, and the sleep phase)
- `eval.py` — Evaluation harness: mode purity (likelihood-ratio self-consistency test), saddle novelty (vs. a pure-mode baseline), resonance flip speed
- `hierarchical.py` — Hierarchical memory: episodes made of scenes, two-level controller
- `meta.py` — Meta-cognition: trained commentary model over the system's own trajectory
- `journal.py` — Dream journal: SQLite log + queries (`query_top_saddles`, `query_novel_episode_pairs`, `query_sleep_improvement`) + cognitive-map plot
- `experiment.py` — Phenomenological experiment: weight-space blend vs. RAG baseline, automated proxies + human-rating CSV export
- `demo.py` — Runs everything above end to end
- `movie-dialogue.txt` — Source of the third ("drama") episode's training text
- `requirements.txt` — Dependencies

## Usage

```bash
pip install -r requirements.txt
python demo.py
```

The demo will:
1. Load a GPT-2 model (see `MODEL_NAME` in `demo.py` — `"gpt2"`, `"gpt2-medium"`, or `"gpt2-large"`; layer depth scales automatically)
2. Encode three episodes — a legal brief, a mythic passage, and a crime-drama dialogue excerpt (cleaned from `movie-dialogue.txt`) — as episodic weight traces
3. Train the LoRA modes (80 epochs each, rank 16)
4. Generate: base model (no memory), each pure episode, a legal+myth saddle blend, all three blended uniformly ("omega"), and a three-stage manual drift (legal → myth → drama)
5. Run the **evaluation harness** (`eval.py`) for quantitative pass/fail evidence the saddle mechanism is real
6. Train a `SaddleController` via REINFORCE and generate with it choosing alphas/temperature/saddle-intent automatically
7. Run the **meta-cognition** layer and print its commentary on the controller's trajectory
8. Run the **sleep phase** (explore → crystallize → prune), including a held-out-paragraph perplexity check
9. Print a **dream journal** summary (top saddles, novel episode pairs, sleep-cycle history) and save a cognitive-map plot
10. Run the **phenomenological experiment** (System A vs. a naive RAG baseline) and print the automated proxy comparison

`hierarchical.py` is not wired into `demo.py`'s default flow (it models a different use case — scenes within an episode, e.g. `opening_statement` → `cross_examination` → `verdict` within one "trial") — see its module docstring and the smoke test in git history for direct usage.

## Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `layer_indices` | Which transformer layers to inject episodic memory | mid-depth 3 layers (scales to model) |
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

At a 50/50 blend, both episode traces compete. At boundary tokens, both pull — creating the **saddle state**.

### 4. Evaluation harness (`eval.py`)

Three tests give quantitative evidence the saddle mechanism does something beyond text interpolation:

- **Mode purity**: generate under a pure episode blend, then ask the model itself whether that text is more likely under its own trained mode than the other episode's mode (a log-likelihood-ratio test). Domain-agnostic and doesn't degrade as a stronger base model diversifies its vocabulary beyond a short training snippet — an earlier lexical-overlap version did (see git history).
- **Saddle novelty**: fraction of a 50/50 blend's bigrams absent from both source episodes, reported as *excess* over the same measure for each pure mode alone (not novelty in absolute terms, which is trivially high against a short source text).
- **Resonance flip**: after switching alphas mid-generation, how many tokens until the model's own resonance signal (not just the alpha gate) actually flips toward the new episode.

### 5. Saddle-seeking controller

`SaddleController` (`attach_controller`, `train_controller`, `generate_with_controller`) is a small Transformer/MLP-based policy that dynamically sets alphas, temperature, and a saddle-intent trigger at every generation step, instead of a human picking them manually.

- **Input**: per-(episode, mode) resonance at the current position, rolling perplexity, current alphas.
- **Output**: a new alpha distribution (softmax over episodes), a sampling temperature (clamped `[0.1, 2.0]`), and a saddle-intent probability. When intent fires, the *next* 8 steps are forced to a uniform blend at temperature 1.2 — an explicit exploration signal, since the main continuous policy is reward-shaped to be risk-averse on its own.
- **Training**: REINFORCE. Reward is `-mean_nll + entropy_weight * H(alphas) + temp_weight * temperature + saddle_weight * saddle_bonus`, where `saddle_bonus` is the second-highest per-episode resonance (generalizing "both episodes resonating" to N episodes).
  - NLL is evaluated at temperature=1 regardless of the temperature actually used for sampling. Evaluating under the sampling temperature itself is a reward-hacking trap: it lets the controller trivially minimize NLL by collapsing temperature toward 0, independent of whether the blend is actually coherent. Decoupling sampling from evaluation removes that shortcut — the direct temperature bonus above is only safe *because* this decoupling is in place.

### 6. Sleep phase

`sleep()` (or its phases individually: `sleep_explore`, `sleep_crystallize`, `sleep_prune`) consolidates recurring multi-episode blends into the base pathway:

1. **Explore**: randomly blend 2-4 episodes at elevated temperature, generate synthetic sequences, keep the ones that stay coherent (below a perplexity threshold) despite the blend — evidence of a genuine shared "proto-mode".
2. **Crystallize**: pool the pre-MLP hidden states from proto-sequences, compute `delta_W = U @ diag(lambda) @ U^T`, where `U` is the PCA basis (top singular vectors) of the pooled hidden states and `lambda` is fit by least squares to reproduce the episodic delta those states actually produced. Folded into a persistent `crystallized_delta` correction on the layer (not into `base_layer`'s own weights — GPT-2's MLP expands to 4x hidden_dim before projecting back down, so neither of its weight matrices is square).
3. **Prune**: orthogonalize each mode's `lora_A` against the newly crystallized subspace, shrink surviving modes by `gamma`, and drop any that have decayed near zero.

### 7. Hierarchical memory (`hierarchical.py`)

Episodes made of scenes: a `HierarchicalEpisodicSystem` wraps the base system, grouping several flat episode slots (each still just a normal LoRA-mode episode, encoded/trained the usual way) under a named parent episode. `flat_alpha = episode_alpha * scene_alpha` composes the two levels. `generate_drift()` produces a narrative that moves scene-to-scene within one hierarchical episode (e.g. `opening_statement` → `cross_examination` → `verdict` within a "trial"). `HierarchicalController` mirrors `SaddleController` at (episode, scene) granularity.

### 8. Meta-cognition (`meta.py`)

`MetaCognitionLayer` is a 2-layer, 128-dim Transformer encoder trained (on rule-labeled *synthetic* trajectories — no corpus of real human commentary exists) to classify the system's own state (dominant episode, saddle-or-not, exploring-or-focused, resonance-triggered-or-not) from a short window of `(alphas, resonance, temperature)` history, then composes a commentary sentence from the predicted labels. Template-composed language selected by a trained model, not open-ended free-form generation.

### 9. Dream journal (`journal.py`)

SQLite log of every generation (prompt, output, alphas, temperature, perplexity, resonance entropy, whether it was a saddle state) plus sleep-cycle perplexity history. `query_top_saddles`, `query_novel_episode_pairs`, and `query_sleep_improvement` answer exactly those questions; `plot_cognitive_map` renders alpha-balance vs. resonance-entropy to a PNG.

### 10. The phenomenological question (`experiment.py`)

Is this architecture doing something a naive RAG baseline can't? System A (this repo, weight-space blend) vs. System B (concatenate both episode texts as context, generate from the frozen unmodified base model) — compared on three **proxy** metrics (coherence via base-model perplexity, novelty via novel-bigram rate, voice-consistency via a first-half/second-half bigram-overlap heuristic), with a CSV exported for real human ratings on the same three dimensions. The proxies run automatically; genuine "does this feel like one mind or two" evidence requires a human to actually fill in the CSV.

## Citation / Origin

This implementation was developed as a proof-of-concept for reconstructive episodic memory in neural networks, where "remembering" means re-instantiating a past cognitive state rather than retrieving compressed text.
