import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")


class EpisodicMode(nn.Module):
    """One processing mode: low-rank weight delta + resonance key."""
    def __init__(self, hidden_dim: int, rank: int = 16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.lora_A = nn.Parameter(torch.randn(hidden_dim, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, hidden_dim))
        self.register_buffer('resonance_key', torch.zeros(hidden_dim))
        self.register_buffer('key_norm', torch.tensor(1.0))

    def set_resonance_key(self, hidden_states: torch.Tensor):
        """hidden_states: (seq_len, hidden_dim)"""
        self.resonance_key = hidden_states.mean(dim=0).detach().to(self.lora_A.device, dtype=self.lora_A.dtype)
        self.key_norm = self.resonance_key.norm().clamp_min(1e-6)

    def compute_delta(self, h: torch.Tensor) -> torch.Tensor:
        """h: (batch, seq, hidden_dim) -> delta: (batch, seq, hidden_dim)

        Cast to the mode's own (float32) dtype so this works regardless of
        the base model's dtype (e.g. a 7B model loaded in float16) -- LoRA
        params stay float32 for training stability independent of the base
        model's precision.
        """
        h = h.to(self.lora_A.dtype)
        return h @ self.lora_A.to(h.device) @ self.lora_B.to(h.device)

    def compute_resonance(self, h: torch.Tensor, center: Optional[torch.Tensor] = None,
                          temperature: float = 1.0) -> torch.Tensor:
        """h: (batch, seq, hidden_dim) -> scores: (batch, seq)

        `center` is the layer's mean hidden state (EpisodicLayer.key_center).
        Transformer hidden states are dominated by a component shared by every
        token, so raw mean-vector keys sit at ~0.99 cosine to each other and
        the softmax over modes comes out flat -- the gate stops discriminating
        entirely. Measured on gpt2 mid-layer, four distinct episodes: raw
        off-diagonal key cosine spread 0.005, centered 1.087. Subtracting the
        common component from both sides leaves only the episode-specific
        direction. Keys are stored uncentered, so updating the center never
        invalidates one; passing center=None reproduces the old behaviour.
        """
        h = h.to(self.resonance_key.dtype)
        key = self.resonance_key.to(h.device)
        if center is not None:
            center = center.to(h.device, dtype=h.dtype)
            h = h - center
            key = key - center
        h_norm = h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        key_normed = key / key.norm().clamp_min(1e-6)
        cosine_sim = (h / h_norm) @ key_normed
        # cosine_sim is already (batch, seq): matmul against the 1D key_normed
        # contracts the hidden dim without leaving a trailing singleton, so no
        # squeeze is needed (and squeezing here would wrongly drop seq when seq==1).
        return cosine_sim / temperature


class EpisodicLayer(nn.Module):
    """Wraps a base transformer MLP. Adds resonance-gated episodic deltas."""
    def __init__(self, base_layer: nn.Module, hidden_dim: int, num_modes: int = 8, rank: int = 16):
        super().__init__()
        self.base_layer = base_layer      # Original MLP (frozen)
        self.hidden_dim = hidden_dim
        self.num_modes_per_episode = num_modes
        self.rank = rank
        self.episodes: List[Tuple[nn.ModuleList, float]] = []
        self.use_episodes = True
        self.register_buffer('alphas', torch.tensor([1.0]))
        # Persistent, alpha-independent correction folded in by the sleep phase's
        # crystallization step: delta_W = U @ diag(lambda) @ U^T (see sleep_crystallize).
        self.register_buffer('crystallized_delta', torch.zeros(hidden_dim, hidden_dim))
        # Mean hidden state observed at encode time, shared by every mode in
        # this layer and subtracted from both sides of the resonance cosine
        # (see EpisodicMode.compute_resonance). Zero until encode_episode
        # populates it, which is exactly the old uncentered behaviour.
        self.register_buffer('key_center', torch.zeros(hidden_dim))
        self.register_buffer('center_count', torch.tensor(0.0))
        # Sharpening applied to the resonance logits before the mode softmax.
        # Resonance is a cosine, so it lives in [-1, 1] and the spread between
        # the best- and worst-matching mode is typically ~0.2 -- softmax over
        # that is near-uniform (e^0.2 ~= 1.2x), i.e. the gate averages every
        # mode instead of selecting one, however good the keys are. This is a
        # calibration knob, not a derived constant: the right value depends on
        # the base model's hidden-state geometry and wants measuring per model
        # (see menu_test.py --sweep). 1.0 preserves the pre-knob behaviour.
        self.register_buffer('resonance_scale', torch.tensor(1.0))

    def update_center(self, hiddens: torch.Tensor):
        """Folds this episode's hidden states into the running mean.
        hiddens: (num_tokens, hidden_dim). Count-weighted, so each episode
        contributes in proportion to its length and the center stays correct
        as episodes are added one at a time."""
        if hiddens.shape[0] == 0:
            return
        hiddens = hiddens.to(self.key_center)
        total = self.center_count + hiddens.shape[0]
        self.key_center = (self.key_center * self.center_count + hiddens.sum(dim=0)) / total
        self.center_count = total

    def add_episode(self) -> int:
        """Allocates a new episode slot and returns its index."""
        device = next(self.parameters()).device
        modes = nn.ModuleList([
            EpisodicMode(self.hidden_dim, self.rank).to(device) for _ in range(self.num_modes_per_episode)
        ])
        self.episodes.append((modes, 1.0))
        self.alphas = torch.cat([self.alphas, torch.tensor([0.0]).to(device)])
        return len(self.episodes) - 1

    def set_alphas(self, alphas: List[float]):
        """Sets the blending coefficients for each episode."""
        if len(alphas) != len(self.episodes):
            raise ValueError(f"Expected {len(self.episodes)} alphas, got {len(alphas)}")
        self.alphas = torch.tensor(alphas, dtype=torch.float32).to(self.alphas.device)

    def compute_all_resonances(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Resonance scores for every episode/mode, independent of alpha gating.
        hidden_states: (batch, seq, hidden_dim) -> (batch, seq, num_episodes, num_modes)
        """
        if not self.episodes:
            return hidden_states.new_zeros(hidden_states.shape[0], hidden_states.shape[1], 0, 0)
        # Padded to a fixed num_modes_per_episode width per episode, since pruning
        # (sleep_prune) can shrink -- or empty -- an episode's mode list, and
        # downstream consumers (e.g. SaddleController) assume a fixed input size.
        num_modes = self.num_modes_per_episode
        per_episode = []
        for modes_list, _ in self.episodes:
            if modes_list:
                res = torch.stack([mode.compute_resonance(hidden_states, self.key_center)
                                   for mode in modes_list], dim=-1)
                if res.shape[-1] < num_modes:
                    pad = hidden_states.new_zeros(*res.shape[:-1], num_modes - res.shape[-1])
                    res = torch.cat([res, pad], dim=-1)
            else:
                res = hidden_states.new_zeros(hidden_states.shape[0], hidden_states.shape[1], num_modes)
            per_episode.append(res)
        return torch.stack(per_episode, dim=-2)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        """Applies episodic modes based on resonance and current alphas.
        **kwargs is swallowed for transformer block compatibility.

        All episodic math (crystallized_delta, LoRA deltas) runs in
        crystallized_delta's (float32) dtype regardless of the base model's
        dtype -- e.g. a 7B model loaded in float16 -- and is cast back to
        hidden_states' dtype before being added to the base output.
        """
        calc_dtype = self.crystallized_delta.dtype
        h_calc = hidden_states.to(calc_dtype)
        output = self.base_layer(hidden_states) + (h_calc @ self.crystallized_delta).to(hidden_states.dtype)
        if not self.use_episodes or not self.episodes:
            return output

        total_delta = torch.zeros_like(h_calc)
        for i, (modes_list, _) in enumerate(self.episodes):
            if self.alphas[i] == 0 or not modes_list:
                continue
            # Compute resonance for each mode: list of (batch, seq)
            resonances = torch.stack([mode.compute_resonance(h_calc, self.key_center)
                                      for mode in modes_list], dim=-1)
            # (batch, seq, num_modes)
            mode_weights = F.softmax(resonances * self.resonance_scale, dim=-1).unsqueeze(-1)
            # (batch, seq, num_modes, 1)
            deltas = torch.stack([mode.compute_delta(h_calc) for mode in modes_list], dim=-2)
            # (batch, seq, num_modes, hidden_dim)
            episode_delta = (mode_weights * deltas).sum(dim=-2)
            # (batch, seq, hidden_dim)
            total_delta += self.alphas[i] * episode_delta

        return output + total_delta.to(hidden_states.dtype)


class SaddleController(nn.Module):
    """Policy network that dynamically modulates episode alphas and sampling
    temperature during generation, seeking 'saddle' states: configurations
    where multiple episodes resonate simultaneously while output stays coherent.

    Input features: resonance scores for every (episode, mode) pair at the
    current position, the rolling next-token perplexity, and the currently
    active alphas. Output: a new alpha distribution over episodes (softmax),
    a sampling temperature (clamped to [0.1, 2.0]), and a saddle-intent
    probability -- an explicit exploration signal, separate from the main
    alpha/temperature policy, that can force a uniform blend at an elevated
    temperature for a short window when it fires. This exists because the
    main policy is trained to minimize NLL (mildly regularized by an entropy
    and temperature bonus), which is inherently risk-averse: a dedicated head
    trained on the same reward can learn to *deliberately* trigger
    exploration bursts instead of relying on the main policy's continuous
    output to wander into one on its own.
    """
    def __init__(self, num_episodes: int, num_modes: int, hidden_dim: int = 64,
                 saddle_override_temp: float = 1.2, saddle_override_len: int = 8):
        super().__init__()
        self.num_episodes = num_episodes
        self.num_modes = num_modes
        self.saddle_override_temp = saddle_override_temp
        self.saddle_override_len = saddle_override_len
        in_dim = num_episodes * num_modes + 1 + num_episodes
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.alpha_head = nn.Linear(hidden_dim, num_episodes)
        self.temp_head = nn.Linear(hidden_dim, 1)
        self.saddle_head = nn.Linear(hidden_dim, 1)
        # Learned exploration noise (used only when sampling stochastically during training)
        self.log_std = nn.Parameter(torch.full((num_episodes + 1,), -1.0))

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """features: (in_dim,) -> (alpha_logits: (num_episodes,), temp_raw: scalar, saddle_logit: scalar)"""
        h = self.net(features)
        return self.alpha_head(h), self.temp_head(h).squeeze(-1), self.saddle_head(h).squeeze(-1)

    def act(self, features: torch.Tensor, stochastic: bool = False, override_active: bool = False):
        """Returns (alphas, temperature, log_prob, saddle_intent).

        log_prob is the summed log-probability of the main (alpha, temperature)
        action plus the saddle-trigger action (None unless stochastic) -- both
        heads are trained jointly via the same REINFORCE reward.

        If `override_active` is True (the caller is already mid-override from
        a previous saddle trigger), the main policy's output is ignored and a
        uniform alpha blend at `saddle_override_temp` is returned instead;
        saddle_intent is forced False so the caller doesn't re-trigger a fresh
        window mid-override.
        """
        alpha_logits, temp_raw, saddle_logit = self.forward(features)
        raw = torch.cat([alpha_logits, temp_raw.unsqueeze(0)], dim=0)

        log_prob = None
        saddle_log_prob = None
        if stochastic:
            std = self.log_std.exp().clamp_min(1e-3)
            dist = torch.distributions.Normal(raw, std)
            sample = dist.sample()
            log_prob = dist.log_prob(sample).sum()
            raw = sample

            trigger_dist = torch.distributions.Bernoulli(logits=saddle_logit)
            trigger_sample = trigger_dist.sample()
            saddle_log_prob = trigger_dist.log_prob(trigger_sample)
            saddle_intent = bool(trigger_sample.item() > 0.5)
        else:
            saddle_intent = bool(torch.sigmoid(saddle_logit).item() > 0.7)

        total_log_prob = None
        if stochastic:
            total_log_prob = log_prob + saddle_log_prob

        if override_active:
            alphas = torch.full((self.num_episodes,), 1.0 / self.num_episodes, device=features.device)
            temperature = torch.tensor(self.saddle_override_temp, device=features.device)
            return alphas, temperature, total_log_prob, False

        alpha_logits, temp_raw = raw[:self.num_episodes], raw[self.num_episodes]
        alphas = F.softmax(alpha_logits, dim=-1)
        temperature = 0.1 + 1.9 * torch.sigmoid(temp_raw)
        return alphas, temperature, total_log_prob, saddle_intent


def get_decoder_layers(base_model: nn.Module) -> nn.ModuleList:
    """Locates the list of transformer decoder blocks across common HF
    causal-LM architectures: GPT-2 style (`transformer.h`) and the
    Llama/Mistral/Qwen/etc. style shared by most 7B-class models
    (`model.layers`)."""
    if hasattr(base_model, "transformer") and hasattr(base_model.transformer, "h"):
        return base_model.transformer.h
    if hasattr(base_model, "model") and hasattr(base_model.model, "layers"):
        return base_model.model.layers
    raise ValueError(
        f"Don't know how to locate decoder layers on {type(base_model).__name__}; "
        "add a case to get_decoder_layers for this architecture."
    )


def load_base_model(model_name: str, device: Optional[str] = None,
                     dtype: Optional[torch.dtype] = None, load_in_4bit: bool = False):
    """Loads a tokenizer + causal LM generically (GPT-2 family or a
    7B-class Llama/Mistral/Qwen/etc. checkpoint) and returns
    (tokenizer, base_model, hidden_dim, n_layer).

    dtype defaults to float16 on CUDA (a 7B model in float32 needs ~28GB
    just to load) and float32 on CPU.

    load_in_4bit quantizes the (always-frozen) base model to ~1/4 the
    memory via bitsandbytes -- e.g. ~14GB -> ~4-5GB for a 7B model -- which
    matters on a single 16GB GPU (e.g. Kaggle's T4/P100) where a plain
    float16 load leaves too little headroom for training activations and
    OOMs. The episodic LoRA modes stay float32 and train normally on top;
    only the frozen base weights are quantized. Requires `bitsandbytes`
    and a CUDA device.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.float16 if device == "cuda" else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if load_in_4bit:
        if device != "cuda":
            raise ValueError("load_in_4bit requires a CUDA device.")
        from transformers import BitsAndBytesConfig
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=quant_config, device_map={"": 0},
        ).eval()
    else:
        base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        base_model = base_model.to(device).eval()

    config = base_model.config
    hidden_dim = getattr(config, "hidden_size", None) or getattr(config, "n_embd")
    n_layer = getattr(config, "num_hidden_layers", None) or getattr(config, "n_layer")
    return tokenizer, base_model, hidden_dim, n_layer


class EpisodicMemorySystem(nn.Module):
    def __init__(self, base_model: nn.Module, layer_indices: List[int],
                 hidden_dim: int, num_modes: int = 8, rank: int = 16):
        super().__init__()
        self.base_model = base_model
        self.layer_indices = layer_indices
        self.hidden_dim = hidden_dim
        self.num_modes = num_modes
        self.rank = rank
        self.episodic_layers = nn.ModuleDict()
        self.episodes_metadata = []
        self.controller: Optional["SaddleController"] = None
        self._attach_episodic_layers()

    def _attach_episodic_layers(self):
        layers = get_decoder_layers(self.base_model)
        for idx in self.layer_indices:
            base_mlp = layers[idx].mlp
            episodic_layer = EpisodicLayer(base_mlp, self.hidden_dim, self.num_modes, self.rank)
            self.episodic_layers[str(idx)] = episodic_layer
            layers[idx].mlp = episodic_layer
        # Freeze base, unfreeze episodic
        for param in self.base_model.parameters():
            param.requires_grad = False
        for param in self.episodic_layers.parameters():
            param.requires_grad = True

    def set_resonance_scale(self, scale: float):
        """Sets the mode-gate sharpening on every episodic layer at once.
        See EpisodicLayer's resonance_scale buffer for what it does and why
        it needs calibrating per base model."""
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            layer.resonance_scale.fill_(float(scale))

    def encode_episode(self, episode_tokens: torch.Tensor, name: str = "") -> int:
        """Encodes a new episode and returns its index."""
        # Add episode slots
        episode_idx = -1
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            current_idx = layer.add_episode()
            if episode_idx == -1:
                episode_idx = current_idx
            elif episode_idx != current_idx:
                raise ValueError("Mismatched episode indices across layers.")

        # Capture hidden states using forward hooks on the episodic layers
        hidden_traces = {str(idx): [] for idx in self.layer_indices}

        def make_hook(idx):
            def hook(module, inp, out):
                # Cast to float32: k-means (cdist) below wants full precision
                # regardless of the base model's dtype (e.g. float16 for 7B).
                h = inp[0].detach().clone().float()
                hidden_traces[str(idx)].append(h)
            return hook

        hooks = []
        for idx in self.layer_indices:
            h = self.episodic_layers[str(idx)].register_forward_hook(make_hook(idx))
            hooks.append(h)

        device = next(self.parameters()).device
        with torch.no_grad():
            _ = self.base_model(episode_tokens.unsqueeze(0).to(device))

        for h in hooks:
            h.remove()

        # Set resonance keys for each mode using K-MEANS CLUSTERING
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            # Concatenate across batch: (batch, seq, hidden) -> (seq, hidden)
            hiddens = torch.cat(hidden_traces[str(idx)], dim=1).squeeze(0)
            modes, _ = layer.episodes[episode_idx]
            layer.update_center(hiddens)

            if hiddens.shape[0] >= len(modes):
                # K-means clustering
                indices = torch.randperm(hiddens.shape[0], device=hiddens.device)[:len(modes)]
                centroids = hiddens[indices].clone()

                for _ in range(15):
                    distances = torch.cdist(hiddens, centroids)  # (seq, num_modes)
                    labels = distances.argmin(dim=1)  # (seq,)
                    for k in range(len(modes)):
                        mask = labels == k
                        if mask.sum() > 0:
                            centroids[k] = hiddens[mask].mean(dim=0)

                for k, mode in enumerate(modes):
                    mask = labels == k
                    if mask.sum() > 0:
                        mode.set_resonance_key(hiddens[mask])
            else:
                # Fallback: equal chunks if too few tokens
                chunk_size = max(1, hiddens.shape[0] // len(modes))
                for m_idx, mode in enumerate(modes):
                    start = m_idx * chunk_size
                    end = (m_idx + 1) * chunk_size if m_idx < len(modes) - 1 else hiddens.shape[0]
                    if start < hiddens.shape[0]:
                        mode.set_resonance_key(hiddens[start:end])

        self.episodes_metadata.append({'idx': episode_idx, 'name': name})
        return episode_idx

    def train_episode(self, episode_tokens: torch.Tensor, episode_idx: int,
                      num_epochs: int = 80, lr: float = 1e-3, device: str = "cuda") -> List[float]:
        """Fine-tunes LoRA weights for a specific episode. Returns the per-epoch
        loss history.

        Note that a low final loss here is NOT the goal and is actively a
        warning sign: these episodes are single short passages, so driving loss
        toward zero memorises the passage rather than learning its register.
        At 60 epochs the shipped 'manual' voice reproduced its training text
        verbatim. Use epoch_sweep.py to pick a count by measuring how much of a
        generation is copied, not by watching this number fall."""
        episode_tokens = episode_tokens.to(device)

        # Collect trainable LoRA params for this episode only
        trainable = []
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            for mode in layer.episodes[episode_idx][0]:
                trainable.extend([mode.lora_A, mode.lora_B])

        if not trainable:
            raise ValueError(f"Invalid episode index {episode_idx}")

        optimizer = torch.optim.Adam(trainable, lr=lr)

        # Isolate this episode
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            alphas = [0.0] * len(layer.episodes)
            if episode_idx < len(alphas):
                alphas[episode_idx] = 1.0
            layer.set_alphas(alphas)

        self.train()
        history = []
        for epoch in range(num_epochs):
            optimizer.zero_grad()
            input_ids = episode_tokens[:-1]
            targets = episode_tokens[1:]
            outputs = self.base_model(input_ids.unsqueeze(0))
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            logits = logits[0]
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            history.append(float(loss.item()))
            if (epoch + 1) % 10 == 0:
                print(f"  Ep {epoch+1}/{num_epochs} | Loss: {loss.item():.4f}")
        self.eval()
        return history

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 50,
                 temperature: float = 1.0, alphas: Optional[List[float]] = None) -> torch.Tensor:
        """Autoregressive generation with manual episode blending."""
        device = next(self.parameters()).device
        input_ids = input_ids.to(device)

        if alphas is not None:
            for idx in self.layer_indices:
                self.episodic_layers[str(idx)].set_alphas(alphas)

        generated = input_ids.clone()
        for _ in range(max_new_tokens):
            outputs = self.base_model(generated.unsqueeze(0))
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            next_logits = logits[0, -1, :] / temperature
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=0)
        return generated

    def attach_controller(self, hidden_dim: int = 64) -> "SaddleController":
        """Creates and attaches a SaddleController sized to the currently
        encoded episodes. Call after encode_episode() for all episodes."""
        num_episodes = len(self.episodes_metadata)
        if num_episodes < 2:
            raise ValueError("Encode at least 2 episodes before attaching a controller.")
        device = next(self.parameters()).device
        self.controller = SaddleController(num_episodes, self.num_modes, hidden_dim).to(device)
        return self.controller

    def _resonance_features(self, generated: torch.Tensor, last_only: bool = True) -> torch.Tensor:
        """Runs one forward pass and harvests per-(episode, mode) resonance,
        averaged across episodic layers. Resonance is computed independent of
        the current alpha gating, since hooks observe the raw input to each
        EpisodicLayer before any gating is applied.

        `last_only` (the default) reads the final token position -- the right
        choice for the controller and the flip test, which are asking "what is
        resonating right now". Pass False to average over every position
        instead, which is what summarizing a finished generation wants: a
        single-token snapshot is noisy enough that the same demo swung between
        4 journaled saddle states and 0 across otherwise identical runs.
        """
        device = next(self.parameters()).device
        captured = {}

        def make_hook(idx):
            def hook(module, inp, out):
                h = inp[0][:, -1:, :] if last_only else inp[0]
                res = module.compute_all_resonances(h)  # (batch, seq, num_episodes, num_modes)
                captured[idx] = res[0].mean(dim=0)  # (num_episodes, num_modes)
            return hook

        hooks = []
        for idx in self.layer_indices:
            hooks.append(self.episodic_layers[str(idx)].register_forward_hook(make_hook(idx)))

        with torch.no_grad():
            _ = self.base_model(generated.unsqueeze(0).to(device))

        for h in hooks:
            h.remove()

        stacked = torch.stack(list(captured.values()), dim=0)  # (num_layers, num_episodes, num_modes)
        return stacked.mean(dim=0).flatten()  # (num_episodes * num_modes,)

    @torch.no_grad()
    def compute_resonance_baseline(self, neutral_text_ids: torch.Tensor) -> torch.Tensor:
        """Per-episode 'ambient' resonance, averaged over every position of a
        neutral reference text (not drawn from any episode). Used to
        calibrate is_saddle/dominant-episode comparisons across episodes.

        Raw cosine-similarity resonance is NOT guaranteed to be on a
        comparable scale between episodes: some resonance-key directions are
        simply closer to typical hidden states than others, independent of
        true topical relevance to that episode. On a larger base model this
        showed up as one episode's raw resonance staying highest regardless
        of which alpha was active, and a fixed threshold (e.g. "resonance >
        0.3") that worked on a smaller model no longer meaningfully
        separating saddle from non-saddle states. Subtracting each episode's
        own baseline centers its resonance around 0, so `resonance -
        baseline` is comparable across episodes regardless of each key's
        ambient similarity level.
        """
        device = next(self.parameters()).device
        captured = {}

        def make_hook(idx):
            def hook(module, inp, out):
                res = module.compute_all_resonances(inp[0])  # (1, seq, num_episodes, num_modes)
                captured[idx] = res[0].mean(dim=0)  # (num_episodes, num_modes), averaged over seq
            return hook

        hooks = []
        for idx in self.layer_indices:
            hooks.append(self.episodic_layers[str(idx)].register_forward_hook(make_hook(idx)))

        _ = self.base_model(neutral_text_ids.unsqueeze(0).to(device))

        for h in hooks:
            h.remove()

        stacked = torch.stack(list(captured.values()), dim=0)  # (num_layers, num_episodes, num_modes)
        return stacked.mean(dim=0).mean(dim=-1)  # (num_episodes,)

    @staticmethod
    def _saddle_bonus(per_episode_resonance: torch.Tensor) -> torch.Tensor:
        """Generalizes min(res_A, res_B) to N episodes as the *second-highest*
        per-episode resonance -- how strongly the runner-up episode is still
        engaged. For exactly 2 episodes this is identical to min(res_A, res_B);
        for N>2 it rewards at least one other episode meaningfully competing
        with the dominant one, rather than requiring all episodes at once."""
        sorted_vals, _ = torch.sort(per_episode_resonance, descending=True)
        return sorted_vals[1] if sorted_vals.numel() > 1 else sorted_vals[0]

    @torch.no_grad()
    def generate_with_controller(self, input_ids: torch.Tensor, max_new_tokens: int = 40,
                                  deterministic: bool = True, ppl_momentum: float = 0.9) -> Tuple[torch.Tensor, dict]:
        """Autoregressive generation where the SaddleController chooses alphas
        and temperature at every step, seeking coherent multi-episode blends.
        When the controller's saddle-intent head fires, the *next*
        `saddle_override_len` steps are forced to a uniform alpha blend at
        `saddle_override_temp`, overriding the main policy's own choice for
        that window -- see SaddleController's docstring."""
        if self.controller is None:
            raise ValueError("Call attach_controller() first.")
        device = next(self.parameters()).device
        num_modes = self.num_modes
        for idx in self.layer_indices:
            self.episodic_layers[str(idx)].use_episodes = True

        generated = input_ids.to(device).clone()
        num_episodes = len(self.episodes_metadata)
        alphas = torch.full((num_episodes,), 1.0 / num_episodes, device=device)
        rolling_nll = torch.tensor(2.0, device=device)
        override_remaining = 0
        history = {"alphas": [], "temperature": [], "saddle_override": [], "resonance": []}

        for _ in range(max_new_tokens):
            resonance = self._resonance_features(generated)
            per_episode_resonance = resonance.view(num_episodes, num_modes).mean(dim=-1)
            features = torch.cat([resonance, rolling_nll.unsqueeze(0), alphas])
            override_active = override_remaining > 0
            new_alphas, temperature, _, saddle_intent = self.controller.act(
                features, stochastic=not deterministic, override_active=override_active)
            alphas = new_alphas
            temperature_val = float(temperature)
            if override_active:
                override_remaining -= 1
            elif saddle_intent:
                override_remaining = self.controller.saddle_override_len

            for idx in self.layer_indices:
                self.episodic_layers[str(idx)].set_alphas(alphas.tolist())

            outputs = self.base_model(generated.unsqueeze(0))
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            # Sample from the temperature-scaled distribution, but measure NLL
            # under the natural (temperature=1) distribution -- see train_controller
            # docstring for why: evaluating under the sampling temperature itself
            # lets low temperature trivially minimize NLL regardless of coherence.
            probs_sample = F.softmax(logits[0, -1, :] / temperature_val, dim=-1)
            next_token = torch.multinomial(probs_sample, num_samples=1)
            probs_eval = F.softmax(logits[0, -1, :], dim=-1)
            token_nll = -torch.log(probs_eval[next_token] + 1e-9).squeeze()
            rolling_nll = ppl_momentum * rolling_nll + (1 - ppl_momentum) * token_nll

            generated = torch.cat([generated, next_token], dim=0)
            history["alphas"].append([round(a, 3) for a in alphas.tolist()])
            history["temperature"].append(round(temperature_val, 3))
            history["saddle_override"].append(override_active)
            history["resonance"].append([round(r, 4) for r in per_episode_resonance.tolist()])

        return generated, history

    def train_controller(self, prompt_ids: torch.Tensor, num_rollouts: int = 300,
                          rollout_len: int = 12, lr: float = 1e-4, entropy_weight: float = 0.5,
                          temp_weight: float = 0.3, saddle_weight: float = 0.2,
                          ppl_momentum: float = 0.9, device: str = "cuda"):
        """REINFORCE training of the SaddleController.

        Each rollout samples a short generation trajectory while the controller
        stochastically picks alphas/temperature/saddle-trigger at every step.
        Reward is:

            -mean_nll + entropy_weight * blend_bonus + temp_weight * temperature
                      + saddle_weight * saddle_bonus

        where mean_nll is token NLL evaluated at temperature=1 (see below for
        why), blend_bonus is 2x the second-largest alpha (peaks at a 50/50
        two-episode saddle, 0 for a pure episode, 0.5 for a uniform tie --
        it replaced an entropy bonus, which is maximized by the uniform
        distribution and therefore paid the policy to tie every episode at
        1/n instead of finding a saddle; `entropy_weight` keeps its name for
        API compatibility), temperature is the raw sampling temperature (a direct bonus for
        not freezing into near-greedy decoding, replacing an earlier
        deviation-from-1.0 penalty), and saddle_bonus is the second-highest
        per-episode resonance at the current step (bonus for a genuine
        competing episode, not just the dominant one, resonating strongly).

        This deliberately keeps -mean_nll rather than -perplexity in the
        reward: perplexity = exp(nll) swings by ~1-1.5+ across rollouts (and
        far more early in training), which swamps every other term regardless
        of its weight and was observed collapsing alphas/entropy on Colab.
        -mean_nll has a much flatter, near-linear scale that the other three
        terms can actually compete with.

        Evaluating NLL under the sampling temperature itself (rather than at
        temperature=1) is a separate, deeper reward-hacking trap: sampling
        from a temperature-scaled distribution and then measuring that same
        token's probability under that same scaled distribution means
        lowering temperature mechanically drives NLL toward zero regardless
        of whether the text is actually more coherent -- observed on Colab as
        the controller collapsing to near-zero temperature (~0.1) under both
        a raw-perplexity and an earlier -mean_nll reward, independent of the
        entropy weighting used at the time. Decoupling sampling
        (temperature-scaled) from evaluation (temperature=1) removes that
        incentive at its source; the temp_weight bonus above is only safe to
        add *because* that decoupling is already in place -- otherwise a
        direct temperature bonus stacked on top of a temperature-exploitable
        NLL would double the incentive to abuse it.
        """
        if self.controller is None:
            raise ValueError("Call attach_controller() first.")
        for idx in self.layer_indices:
            self.episodic_layers[str(idx)].use_episodes = True

        optimizer = torch.optim.Adam(self.controller.parameters(), lr=lr)
        num_episodes = len(self.episodes_metadata)
        num_modes = self.num_modes
        baseline = 0.0
        reward_var = 1.0
        prompt_ids = prompt_ids.to(device)

        for rollout in range(num_rollouts):
            generated = prompt_ids.clone()
            alphas = torch.full((num_episodes,), 1.0 / num_episodes, device=device)
            rolling_nll = torch.tensor(2.0, device=device)
            override_remaining = 0
            log_probs, entropies, nlls, temps, saddle_bonuses, blend_bonuses = [], [], [], [], [], []

            for _ in range(rollout_len):
                resonance = self._resonance_features(generated)
                features = torch.cat([resonance, rolling_nll.unsqueeze(0), alphas]).detach()
                override_active = override_remaining > 0
                new_alphas, temperature, log_prob, saddle_intent = self.controller.act(
                    features, stochastic=True, override_active=override_active)
                alphas = new_alphas.detach()
                if override_active:
                    override_remaining -= 1
                elif saddle_intent:
                    override_remaining = self.controller.saddle_override_len

                entropies.append(-(alphas * (alphas + 1e-9).log()).sum())
                blend_bonuses.append(2.0 * torch.topk(alphas, min(2, num_episodes)).values[-1])
                temps.append(temperature.detach())
                per_episode_resonance = resonance.view(num_episodes, num_modes).mean(dim=-1)
                saddle_bonuses.append(self._saddle_bonus(per_episode_resonance).detach())

                for idx in self.layer_indices:
                    self.episodic_layers[str(idx)].set_alphas(alphas.tolist())

                with torch.no_grad():
                    outputs = self.base_model(generated.unsqueeze(0))
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
                probs_sample = F.softmax(logits[0, -1, :] / float(temperature.detach()), dim=-1)
                next_token = torch.multinomial(probs_sample, num_samples=1)
                probs_eval = F.softmax(logits[0, -1, :], dim=-1)
                token_nll = -torch.log(probs_eval[next_token] + 1e-9).squeeze().detach()
                rolling_nll = ppl_momentum * rolling_nll + (1 - ppl_momentum) * token_nll

                generated = torch.cat([generated, next_token], dim=0)
                log_probs.append(log_prob)
                nlls.append(token_nll)

            mean_nll = torch.stack(nlls).mean()
            perplexity = torch.exp(mean_nll)  # kept only for logging
            mean_entropy = torch.stack(entropies).mean()  # logging only
            # Blend bonus: 2 * (second-largest alpha). This peaks at 1.0 for a
            # clean 50/50 two-episode saddle, falls to 0.5 for a uniform tie
            # over 4 episodes, and to 0 for a pure single episode. An entropy
            # bonus was used here before and is the wrong shape: entropy is
            # maximized by the uniform distribution, so it actively paid the
            # policy to tie every episode at 1/n -- observed on gpt2-large as
            # alphas frozen at [0.25, 0.25, 0.25, 0.25] for all 300 rollouts
            # with the saddle head never firing. Capping entropy at ln(2) only
            # makes the term a constant (no incentive either way); this one
            # actually pulls mass onto exactly two episodes.
            mean_temp = torch.stack(temps).mean()
            mean_saddle_bonus = torch.stack(saddle_bonuses).mean()
            mean_blend = torch.stack(blend_bonuses).mean()
            reward = (-mean_nll + entropy_weight * mean_blend + temp_weight * mean_temp
                      + saddle_weight * mean_saddle_bonus).item()

            advantage = reward - baseline
            # Scale by a running std of the advantage: token-level NLL luck
            # dominates the raw reward spread (rollout rewards ranged -0.4 to
            # -4.0), so unnormalized advantages make the REINFORCE step size
            # track sampling noise rather than action quality.
            reward_var = 0.9 * reward_var + 0.1 * advantage ** 2
            advantage = advantage / (reward_var ** 0.5 + 1e-6)
            baseline = 0.9 * baseline + 0.1 * reward

            policy_loss = -torch.stack(log_probs).sum() * advantage

            optimizer.zero_grad()
            policy_loss.backward()
            # Normalizing the advantage makes every step the same size, so a
            # single unlucky rollout can shove the policy into a degenerate
            # corner it never leaves (observed at lr=1e-3: alphas collapsed to
            # [0.73, ...] and the decoded text became token salad at ppl 346).
            torch.nn.utils.clip_grad_norm_(self.controller.parameters(), 1.0)
            optimizer.step()

            if (rollout + 1) % 10 == 0:
                print(f"  Rollout {rollout+1}/{num_rollouts} | reward={reward:.4f} "
                      f"ppl={perplexity.item():.3f} entropy={mean_entropy.item():.3f} "
                      f"temp={mean_temp.item():.3f} blend={mean_blend.item():.3f} "
                      f"saddle_bonus={mean_saddle_bonus.item():.3f}")

        self.controller.eval()

    # ------------------------------------------------------------------
    # Sleep phase: consolidate recurring multi-episode blends into the base
    # pathway (crystallization) and shrink the episodic modes that are now
    # redundant with it (pruning).
    # ------------------------------------------------------------------

    def sleep_explore(self, prompts: List[str], tokenizer, num_samples: int = 20,
                       max_tokens: int = 30, ppl_threshold: float = 40.0,
                       temp_min: float = 1.1, temp_max: float = 1.6) -> List[Tuple[torch.Tensor, List[float]]]:
        """Phase 1: randomly blend 2-4 episodes at elevated temperature, generate
        synthetic sequences, and keep the ones that stay coherent (low
        perplexity) despite the multi-episode blend -- candidate evidence of
        a genuine 'proto-mode' shared across episodes. Defaults are tuned to
        actually surface some proto-sequences on a small model like GPT-2
        124M: temperature 1.5-2.0 with ppl_threshold=20 rarely produced any
        passing sequences in practice, since that combination is too
        incoherent for a model this size."""
        device = next(self.parameters()).device
        num_episodes = len(self.episodes_metadata)
        for idx in self.layer_indices:
            self.episodic_layers[str(idx)].use_episodes = True

        proto = []
        for _ in range(num_samples):
            k = min(num_episodes, int(torch.randint(2, 5, (1,)).item()))
            chosen = torch.randperm(num_episodes)[:k].tolist()
            weights = torch.rand(k)
            weights = (weights / weights.sum()).tolist()
            alphas = [0.0] * num_episodes
            for c, w in zip(chosen, weights):
                alphas[c] = w
            temperature = temp_min + torch.rand(1).item() * (temp_max - temp_min)

            prompt_text = prompts[int(torch.randint(0, len(prompts), (1,)).item())]
            prompt_ids = torch.tensor(tokenizer.encode(prompt_text), dtype=torch.long)

            with torch.no_grad():
                out = self.generate(prompt_ids, max_new_tokens=max_tokens,
                                     temperature=temperature, alphas=alphas)
                outputs = self.base_model(out.unsqueeze(0).to(device))
                logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
                log_probs = F.log_softmax(logits[0, :-1], dim=-1)
                targets = out[1:].to(device)
                nll = -log_probs.gather(1, targets.unsqueeze(1)).mean()
                perplexity = torch.exp(nll).item()

            if perplexity < ppl_threshold:
                proto.append((out.detach(), alphas))

        return proto

    def sleep_crystallize(self, proto_sequences: List[Tuple[torch.Tensor, List[float]]],
                           layer_idx: int, rank: int = 4, lr: float = 1.0) -> bool:
        """Phase 2: pool the pre-MLP hidden states from proto-sequences and
        fit a rank-constrained correction delta_W = U @ diag(lambda) @ U^T,
        where U is the PCA basis of the pooled hidden states (top-`rank` left
        singular vectors of the centered data) and lambda is fit by least
        squares so that h @ delta_W approximates the episodic delta those
        states actually produced. The fit uses raw (uncentered) projections
        for lambda, since delta_W is applied to raw hidden states at
        inference; centering is used only to find the PCA directions
        themselves, per the standard PCA convention.

        The correction is folded into EpisodicLayer.crystallized_delta -- a
        persistent, alpha-independent addition to the base pathway -- rather
        than overwritten into base_layer's own weights, since GPT-2's MLP
        expands to 4x hidden_dim before projecting back down (neither weight
        matrix is hidden_dim x hidden_dim, so delta_W has no consistent shape
        to add into directly).
        """
        if not proto_sequences:
            return False
        device = next(self.parameters()).device
        layer = self.episodic_layers[str(layer_idx)]
        orig_alphas = layer.alphas.clone()

        captured = []

        def hook(module, inp, out):
            h = inp[0].detach()[0]
            with torch.no_grad():
                # base_out must include the crystallized pathway, otherwise the
                # fit target is (episodic + already-crystallized) and every
                # sleep cycle re-crystallizes what the base already absorbed.
                # That double-counting is what forced crystallize_lr down to
                # 0.1, which in turn made consolidation a no-op (held-out ppl
                # moving by <0.01). With it excluded, lambda is the true
                # least-squares fit, and lr=1.0 is both safe and idempotent.
                calc_dtype = module.crystallized_delta.dtype
                base_out = (module.base_layer(inp[0])
                            + (inp[0].to(calc_dtype) @ module.crystallized_delta).to(inp[0].dtype)
                            ).detach()[0]
            full_out = out.detach()[0]
            captured.append((h, full_out - base_out))

        handle = layer.register_forward_hook(hook)
        try:
            with torch.no_grad():
                for seq, alphas in proto_sequences:
                    layer.set_alphas(alphas)
                    _ = self.base_model(seq.unsqueeze(0).to(device))
        finally:
            handle.remove()
            layer.alphas = orig_alphas

        if not captured:
            return False

        # float32: torch.linalg.svd doesn't support float16, and this needs
        # to match crystallized_delta's dtype regardless of the base
        # model's own dtype (e.g. float16 for a 7B model).
        X = torch.cat([c[0] for c in captured], dim=0).float()       # (N, hidden_dim)
        deltas = torch.cat([c[1] for c in captured], dim=0).float()  # (N, hidden_dim) -- actual episodic contribution
        if X.shape[0] < rank:
            return False

        mean_h = X.mean(dim=0, keepdim=True)
        centered = X - mean_h
        U, _, _ = torch.linalg.svd(centered.T, full_matrices=False)
        subspace = U[:, :rank]  # (hidden_dim, rank) PCA basis

        h_proj = X @ subspace       # raw projections -- matches inference-time usage
        t_proj = deltas @ subspace
        denom = (h_proj ** 2).sum(dim=0).clamp_min(1e-6)
        lam = (h_proj * t_proj).sum(dim=0) / denom  # least-squares fit, per subspace axis

        delta_W = subspace @ torch.diag(lam) @ subspace.T  # (hidden_dim, hidden_dim)

        with torch.no_grad():
            layer.crystallized_delta += lr * delta_W

        return True

    def _crystallized_subspace(self, layer: "EpisodicLayer", rank: int = 4) -> Optional[torch.Tensor]:
        """Recovers the top-`rank` eigen-directions of the layer's
        crystallized_delta (symmetric by construction, since it's a sum of
        U @ diag(lambda) @ U^T terms), used by pruning to orthogonalize
        episodic modes against whatever the base has now absorbed."""
        delta = layer.crystallized_delta.detach()
        if torch.count_nonzero(delta) == 0:
            return None
        eigvals, eigvecs = torch.linalg.eigh(delta)
        order = torch.argsort(eigvals.abs(), descending=True)[:rank]
        return eigvecs[:, order]

    def sleep_prune(self, layer_idx: int, rank: int = 4, gamma: float = 0.5,
                     prune_threshold: float = 1e-3):
        """Phase 3: orthogonalize each episodic mode's lora_A against the
        newly crystallized subspace (so it stops re-representing what the
        base now handles directly), shrink surviving modes by `gamma`, and
        drop any episode's mode whose contribution has decayed near zero."""
        layer = self.episodic_layers[str(layer_idx)]
        subspace = self._crystallized_subspace(layer, rank=rank)

        for episode_idx, (modes, alpha) in enumerate(layer.episodes):
            kept = []
            for mode in modes:
                with torch.no_grad():
                    if subspace is not None:
                        mode.lora_A -= subspace @ (subspace.T @ mode.lora_A)
                    mode.lora_A *= gamma
                    mode.lora_B *= gamma
                strength = (mode.lora_A.norm() * mode.lora_B.norm()).item()
                if strength > prune_threshold:
                    kept.append(mode)
            layer.episodes[episode_idx] = (nn.ModuleList(kept), alpha)

    @torch.no_grad()
    def base_perplexity(self, token_ids: torch.Tensor) -> float:
        """Perplexity of `token_ids` under the base pathway only (episodic
        modes gated off, crystallized_delta still applied). This is what the
        sleep phase is supposed to improve: knowledge moved out of the
        episodic gate and into the base."""
        device = next(self.parameters()).device
        was_on = {idx: self.episodic_layers[str(idx)].use_episodes for idx in self.layer_indices}
        for idx in self.layer_indices:
            self.episodic_layers[str(idx)].use_episodes = False
        try:
            ids = token_ids.to(device)
            outputs = self.base_model(ids.unsqueeze(0))
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            log_probs = F.log_softmax(logits[0, :-1], dim=-1)
            nll = -log_probs.gather(1, ids[1:].unsqueeze(1)).mean()
            return float(torch.exp(nll))
        finally:
            for idx, flag in was_on.items():
                self.episodic_layers[str(idx)].use_episodes = flag

    def sleep(self, prompts: List[str], tokenizer, num_samples: int = 20, max_tokens: int = 30,
              ppl_threshold: float = 40.0, temp_min: float = 1.1, temp_max: float = 1.6,
              rank: int = 4, crystallize_lr: float = 1.0,
              prune_gamma: float = 0.5, prune_threshold: float = 1e-3,
              validation_ids: Optional[torch.Tensor] = None,
              scale_grid: Tuple[float, ...] = (1.0, 0.5, 0.25, 0.1)) -> dict:
        """Runs the full explore -> crystallize -> prune consolidation cycle.

        If `validation_ids` is given, the crystallized correction is not
        trusted blind: it is applied at each scale in `scale_grid` and scored
        by held-out base perplexity, and the best scale is kept -- including
        0.0 (revert) if none of them beat the pre-sleep model. Without this,
        how much crystallized mass helps is a hand-tuned magic number that
        has to be re-guessed per base model: on gpt2-large, rank 4 at 0.35
        improved held-out perplexity 8.303 -> 8.284 while rank 16 at 1.0
        made it worse (8.339). Consolidation that silently degrades the base
        is the one outcome a sleep phase must never ship.

        Returns a summary: {"proto_sequences": int, "crystallized": bool,
        "kept_scale": float or None, "scores": {scale: held-out ppl}}."""
        print("[SLEEP] Phase 1: Exploration...")
        proto = self.sleep_explore(prompts, tokenizer, num_samples=num_samples, max_tokens=max_tokens,
                                    ppl_threshold=ppl_threshold, temp_min=temp_min, temp_max=temp_max)
        print(f"  Found {len(proto)} coherent proto-sequences")
        summary = {"proto_sequences": len(proto), "crystallized": False,
                   "kept_scale": None, "scores": {}}
        if len(proto) < 3:
            print("  Not enough proto-sequences. Skipping crystallization.")
            return summary

        print("[SLEEP] Phase 2: Crystallization...")
        before = {idx: self.episodic_layers[str(idx)].crystallized_delta.detach().clone()
                  for idx in self.layer_indices}
        for idx in self.layer_indices:
            ok = self.sleep_crystallize(proto, idx, rank=rank, lr=crystallize_lr)
            print(f"  Layer {idx}: {'crystallized new base attractor' if ok else 'failed to crystallize'}")

        if validation_ids is not None:
            added = {idx: self.episodic_layers[str(idx)].crystallized_delta.detach() - before[idx]
                     for idx in self.layer_indices}

            def apply_scale(scale: float) -> float:
                with torch.no_grad():
                    for idx in self.layer_indices:
                        self.episodic_layers[str(idx)].crystallized_delta.copy_(
                            before[idx] + scale * added[idx])
                return self.base_perplexity(validation_ids)

            scored = {0.0: apply_scale(0.0)}
            for scale in scale_grid:
                scored[scale] = apply_scale(scale)
            best = min(scored, key=scored.get)
            apply_scale(best)
            summary.update(crystallized=best > 0.0, kept_scale=best, scores=scored)
            print(f"  Validated: kept scale={best} (held-out ppl "
                  + ", ".join(f"{k:g}->{v:.3f}" for k, v in sorted(scored.items())) + ")")
            if best == 0.0:
                print("  No scale improved held-out perplexity: crystallization reverted, "
                      "skipping pruning (nothing was absorbed into the base).")
                print("[SLEEP] Complete.")
                return summary
        else:
            summary["crystallized"] = True

        print("[SLEEP] Phase 3: Pruning...")
        for idx in self.layer_indices:
            self.sleep_prune(idx, rank=rank, gamma=prune_gamma, prune_threshold=prune_threshold)
            print(f"  Layer {idx}: episodic modes orthogonalized, shrunk by {prune_gamma}, pruned near-zero")
        print("[SLEEP] Complete.")
        return summary

    # ------------------------------------------------------------------
    # Persistence: trained episodes live in a plain Python list
    # (EpisodicLayer.episodes), not a registered nn.ModuleList attribute,
    # so they are invisible to state_dict()/load_state_dict() -- these
    # methods serialize the raw per-mode tensors directly instead.
    # ------------------------------------------------------------------

    def save_episodes(self, path: str):
        """Saves every currently loaded episode (each mode's lora_A/lora_B/
        resonance_key/key_norm, per layer, plus each layer's
        crystallized_delta and key_center) to a single file, so trained voices survive a
        process restart. Episode order/names come from episodes_metadata."""
        layers_data = {}
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            episodes_data = []
            for modes, alpha in layer.episodes:
                modes_data = [
                    {
                        "lora_A": mode.lora_A.detach().cpu(),
                        "lora_B": mode.lora_B.detach().cpu(),
                        "resonance_key": mode.resonance_key.detach().cpu(),
                        "key_norm": mode.key_norm.detach().cpu(),
                    }
                    for mode in modes
                ]
                episodes_data.append({"modes": modes_data, "alpha": alpha})
            layers_data[idx] = {
                "episodes": episodes_data,
                "crystallized_delta": layer.crystallized_delta.detach().cpu(),
                "key_center": layer.key_center.detach().cpu(),
                "center_count": layer.center_count.detach().cpu(),
                "resonance_scale": layer.resonance_scale.detach().cpu(),
            }
        torch.save({
            "episode_names": [m["name"] for m in self.episodes_metadata],
            "hidden_dim": self.hidden_dim,
            "rank": self.rank,
            "layer_indices": list(self.layer_indices),
            "layers": layers_data,
        }, path)

    def load_episodes(self, path: str, map_location: str = "cpu") -> List[str]:
        """REPLACES this system's episodes with the ones saved by
        save_episodes(). Requires the same layer_indices and hidden_dim as
        when saved -- raises rather than silently loading mismatched weight
        shapes. Each saved episode may have fewer modes than
        num_modes_per_episode if sleep_prune() ran before saving; mode lists
        are rebuilt to the saved size rather than assumed fixed.

        Replace, not append: loading used to add the saved episodes on top of
        whatever was already there, leaving layer.episodes at 2N entries while
        episodes_metadata said N. Every subsequent call then died on
        "Expected 20 alphas, got 10", and the app worked around it by refusing
        to load at all once any voice was trained."""
        payload = torch.load(path, map_location=map_location)
        if list(payload["layer_indices"]) != list(self.layer_indices):
            raise ValueError(
                f"Saved layer_indices {payload['layer_indices']} don't match "
                f"this system's {self.layer_indices} -- load into a system "
                f"built the same way (same base model/layer depth)."
            )
        if payload["hidden_dim"] != self.hidden_dim:
            raise ValueError(
                f"Saved hidden_dim {payload['hidden_dim']} != this system's "
                f"{self.hidden_dim}."
            )

        device = next(self.parameters()).device
        names = payload["episode_names"]
        for idx in self.layer_indices:
            layer = self.episodic_layers[str(idx)]
            layer_data = payload["layers"][idx]
            # Drop whatever this layer held before, so a load is a replace and
            # stays idempotent however many times it runs.
            layer.episodes = []
            layer.alphas = torch.zeros(0, device=device)
            for ep_data in layer_data["episodes"]:
                episode_idx = layer.add_episode()
                modes, _ = layer.episodes[episode_idx]
                saved_modes = ep_data["modes"]
                if len(saved_modes) != len(modes):
                    modes = nn.ModuleList([
                        EpisodicMode(layer.hidden_dim, layer.rank).to(device)
                        for _ in saved_modes
                    ])
                for mode, saved in zip(modes, saved_modes):
                    mode.lora_A.data.copy_(saved["lora_A"].to(device))
                    mode.lora_B.data.copy_(saved["lora_B"].to(device))
                    mode.resonance_key.copy_(saved["resonance_key"].to(device))
                    mode.key_norm.copy_(saved["key_norm"].to(device))
                layer.episodes[episode_idx] = (modes, ep_data["alpha"])
            layer.crystallized_delta.copy_(layer_data["crystallized_delta"].to(device))
            # Voices saved before resonance centering have no center; zero
            # leaves them scoring exactly as they did when they were saved.
            if "key_center" in layer_data:
                layer.key_center.copy_(layer_data["key_center"].to(device))
                layer.center_count.copy_(layer_data["center_count"].to(device))
            if "resonance_scale" in layer_data:
                layer.resonance_scale.copy_(layer_data["resonance_scale"].to(device))

        self.episodes_metadata = [{"idx": i, "name": n} for i, n in enumerate(names)]
        return names
