"""
Web playground for the Episodic Memory Hallucinator.

A Gradio app -- run it in Colab (or locally with a GPU) and it launches a
public, shareable web URL where you can interactively test the system:
blend episodes and generate, add your own episodes on the fly, train and
run the saddle-seeking controller, run the sleep phase, and get a
meta-cognition commentary.

Usage (Colab):
    !python playground.py
    # or, from a notebook cell:
    from playground import launch
    launch()

This intentionally keeps its own copy of the default episode texts
(matching demo.py) rather than importing them from demo.py, since demo.py
defines them as locals inside run() rather than module-level exports.
"""
import torch

MODEL_NAME = "gpt2"  # keep small by default for fast interactive startup;
                      # change to "gpt2-medium"/"gpt2-large" for richer output,
                      # or a 7B checkpoint (e.g. "mistralai/Mistral-7B-v0.1",
                      # "meta-llama/Llama-2-7b-hf") if you have a GPU with
                      # >=16GB VRAM -- loaded in float16 via load_base_model().

DEFAULT_EPISODES = {
    "legal": (
        "The defendant hereby moves this Court for an order dismissing the complaint "
        "for failure to state a claim upon which relief can be granted. In support thereof, "
        "defendant states as follows: FIRST CAUSE OF ACTION. The complaint fails to allege "
        "facts sufficient to constitute negligence per se under the applicable statutory framework. "
        "SECOND CAUSE OF ACTION. The plaintiff's claim for breach of implied warranty is barred "
        "by the economic loss doctrine as articulated in prevailing circuit precedent."
    ),
    "myth": (
        "And lo, the jackal-headed god did stand before the scales of eternal judgment. "
        "Upon the left pan was placed the heart of the deceased, heavy with the sins of the earthly realm. "
        "Upon the right pan was placed the feather of Ma'at, lighter than the breath of the divine. "
        "If the heart did rise and the feather descend, the soul would be cast into the jaws of Ammit. "
        "But if the heart was true, the soul would pass through the western gate into the Field of Reeds, "
        "where the blessed dwell forever in the presence of the eternal sun."
    ),
    "drama": (
        "are you serious guess what that doesn't make me happy Rob in fact you have created the opposite "
        "did somebody get hurt in the process Tesa what are you talking about however you got this money "
        "robbing stealing did you kill someone to get this money if you want me to be clear Tesa listen to "
        "me nobody got hurt all right and this is how I'm going to make my money and you know I've been "
        "unsuccessful looking for work oh God don't give me all that crap since when were you really "
        "serious about finding a job Rob with your record if you get caught you will get a life sentence "
        "for sure"
    ),
    "gita": (
        "Krishna! as I behold, come here to shed Their common blood, yon concourse of our kin, "
        "My members fail, my tongue dries in my mouth, A shudder thrills my body, and my hair "
        "Bristles with horror; from my weak hand slips Gandiv, the goodly bow; a fever burns "
        "My skin to parching; hardly may I stand; The life within me seems to swim and faint; "
        "Nothing do I foresee save woe and wail! It is not good, O Keshav! nought of good "
        "Can spring from mutual slaughter!"
    ),
}


class Playground:
    """Holds the live system + tokenizer + episode registry so Gradio
    callbacks (which can't easily share Python closures across a running
    server without some shared state) have somewhere to read/write."""

    def __init__(self, model_name: str = MODEL_NAME, load_in_4bit: bool = False):
        from episodic_memory import EpisodicMemorySystem, load_base_model

        self.tokenizer, base_model, hidden_dim, n_layer = load_base_model(
            model_name, load_in_4bit=load_in_4bit)
        self.device = next(base_model.parameters()).device
        mid = n_layer // 2
        layer_indices = [mid, mid + 1, mid + 2]

        self.system = EpisodicMemorySystem(
            base_model=base_model, layer_indices=layer_indices,
            hidden_dim=hidden_dim, num_modes=8, rank=16,
        )
        # Move only the (newly-created, always-float32) episodic layers --
        # base_model is already correctly placed by load_base_model, and
        # re-.to()-ing a 4bit-quantized base model is unsafe/unnecessary.
        self.system.episodic_layers.to(self.device)

        self.episode_names = []
        self.episode_idx = {}
        self.resonance_baseline = None
        self.controller_history = None
        self.meta = None

    def add_episode(self, name: str, text: str, num_epochs: int = 80, lr: float = 1e-3) -> str:
        if not name or not text.strip():
            return "Provide both a name and training text."
        if name in self.episode_idx:
            return f"Episode '{name}' already exists -- pick a different name."
        tokens = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)
        if tokens.numel() < 8:
            return "Training text is too short (need at least ~8 tokens for k-means clustering)."
        idx = self.system.encode_episode(tokens, name=name)
        self.system.train_episode(tokens, idx, num_epochs=num_epochs, lr=lr, device=self.device)
        self.episode_names.append(name)
        self.episode_idx[name] = idx
        self.resonance_baseline = None  # stale, recompute lazily next time it's needed
        return f"Encoded and trained '{name}' at index {idx}. Episodes now: {self.episode_names}"

    def load_defaults(self, num_epochs: int = 80, lr: float = 1e-3) -> str:
        msgs = []
        for name, text in DEFAULT_EPISODES.items():
            if name in self.episode_idx:
                continue
            msgs.append(self.add_episode(name, text, num_epochs=num_epochs, lr=lr))
        return "\n".join(msgs) if msgs else "Default episodes already loaded."

    def _ensure_baseline(self, prompt_ids: torch.Tensor):
        if self.resonance_baseline is None and self.episode_names:
            self.resonance_baseline = self.system.compute_resonance_baseline(prompt_ids)

    def generate(self, prompt: str, alphas_json: str, temperature: float, max_new_tokens: int) -> str:
        import json
        if not self.episode_names:
            return "No episodes loaded yet -- use the 'Episodes' tab first."
        try:
            alphas_dict = json.loads(alphas_json)
        except Exception as e:
            return f"Couldn't parse alphas JSON: {e}"
        alphas = [float(alphas_dict.get(name, 0.0)) for name in self.episode_names]

        prompt_ids = torch.tensor(self.tokenizer.encode(prompt), dtype=torch.long)
        self._ensure_baseline(prompt_ids)
        for idx in self.system.layer_indices:
            self.system.episodic_layers[str(idx)].use_episodes = True
        out = self.system.generate(prompt_ids, max_new_tokens=int(max_new_tokens),
                                    temperature=float(temperature), alphas=alphas)
        text = self.tokenizer.decode(out.cpu().tolist(), skip_special_tokens=True)

        from journal import compute_generation_metrics
        metrics = compute_generation_metrics(
            self.system, self.tokenizer, out, prompt_len=len(prompt_ids), alphas=alphas,
            temperature=float(temperature), episode_names=self.episode_names,
            resonance_baseline=self.resonance_baseline,
        )
        report = (
            f"{text}\n\n"
            f"--- metrics ---\n"
            f"perplexity: {metrics['avg_perplexity']:.3f}\n"
            f"dominant episode: {metrics['dominant_episode']}\n"
            f"resonance entropy: {metrics['resonance_entropy']:.3f}\n"
            f"saddle state: {metrics['is_saddle']}"
        )
        return report

    def default_alphas_json(self) -> str:
        import json
        if not self.episode_names:
            return "{}"
        w = round(1.0 / len(self.episode_names), 3)
        return json.dumps({name: w for name in self.episode_names})

    def episodes_status(self) -> str:
        if not self.episode_names:
            return "No episodes loaded."
        return "Episodes: " + ", ".join(f"{n} (idx {self.episode_idx[n]})" for n in self.episode_names)

    def train_and_run_controller(self, num_rollouts: int, rollout_len: int, max_new_tokens: int) -> str:
        import json
        if len(self.episode_names) < 2:
            return "Need at least 2 episodes for the controller."
        prompt_ids = torch.tensor(self.tokenizer.encode("The judgment of the heart"), dtype=torch.long)
        self.system.attach_controller(hidden_dim=64)
        self.system.train_controller(prompt_ids, num_rollouts=int(num_rollouts), rollout_len=int(rollout_len),
                                      lr=1e-4, entropy_weight=0.5, temp_weight=0.3, saddle_weight=0.2,
                                      device=self.device)
        gen, history = self.system.generate_with_controller(prompt_ids, max_new_tokens=int(max_new_tokens),
                                                              deterministic=True)
        self.controller_history = history
        text = self.tokenizer.decode(gen.cpu().tolist(), skip_special_tokens=True)
        return (
            f"{text}\n\n--- final alphas ---\n{json.dumps(dict(zip(self.episode_names, history['alphas'][-1])), indent=2)}\n"
            f"final temperature: {history['temperature'][-1]}"
        )

    def meta_commentary(self) -> str:
        if self.controller_history is None:
            return "Run the controller first (Controller tab)."
        from meta import MetaCognitionLayer
        if self.meta is None or self.meta.num_episodes != len(self.episode_names):
            self.meta = MetaCognitionLayer(num_episodes=len(self.episode_names), d_model=128, seq_len=8)
            self.meta.train_on_synthetic(num_episodes_check=len(self.episode_names), num_samples=2000,
                                          num_epochs=20, device=self.device, seed=0)
        h = self.controller_history
        feature_history = torch.tensor(
            [a + r + [t] for a, r, t in zip(h["alphas"], h["resonance"], h["temperature"])],
            dtype=torch.float32,
        )
        return self.meta.comment(feature_history, self.episode_names, temperature_now=h["temperature"][-1])

    def run_sleep(self, num_samples: int, ppl_threshold: float, crystallize_lr: float) -> str:
        if len(self.episode_names) < 2:
            return "Need at least 2 episodes."
        prompts = ["The judgment of the heart", "In the court of eternal night"]
        held_out_ids = torch.tensor(self.tokenizer.encode(
            "The court finds that the defendant's motion for summary judgment is denied."
        ), dtype=torch.long)

        def measure():
            for idx in self.system.layer_indices:
                self.system.episodic_layers[str(idx)].use_episodes = False
            with torch.no_grad():
                out = self.system.base_model(held_out_ids.unsqueeze(0).to(self.device))
                logits = out.logits if hasattr(out, "logits") else out[0]
                log_probs = torch.log_softmax(logits[0, :-1], dim=-1)
                targets = held_out_ids.to(self.device)[1:]
                nll = -log_probs.gather(1, targets.unsqueeze(1)).mean()
            return float(torch.exp(nll))

        pre = measure()
        self.system.sleep(prompts, self.tokenizer, num_samples=int(num_samples), max_tokens=25,
                           ppl_threshold=float(ppl_threshold), rank=4, crystallize_lr=float(crystallize_lr))
        post = measure()
        return f"Held-out perplexity: pre-sleep={pre:.3f} -> post-sleep={post:.3f} ({'improved' if post < pre else 'no improvement'})"


def build_app(playground: "Playground"):
    import gradio as gr

    with gr.Blocks(title="Episodic Memory Hallucinator Playground") as app:
        gr.Markdown("# Episodic Memory Hallucinator -- Playground")
        status = gr.Markdown(playground.episodes_status())

        with gr.Tab("Episodes"):
            gr.Markdown("Load the default 4 episodes, or add your own (short, stylistically distinctive text).")
            load_defaults_btn = gr.Button("Load default episodes (legal/myth/drama/gita)")
            defaults_out = gr.Textbox(label="Result", lines=4)
            load_defaults_btn.click(lambda: (playground.load_defaults(), playground.episodes_status()),
                                     outputs=[defaults_out, status])

            gr.Markdown("---")
            new_name = gr.Textbox(label="Episode name")
            new_text = gr.Textbox(label="Training text (short, distinctive style)", lines=4)
            new_epochs = gr.Slider(10, 200, value=80, step=10, label="Training epochs")
            add_btn = gr.Button("Encode & train")
            add_out = gr.Textbox(label="Result", lines=2)
            add_btn.click(lambda n, t, e: (playground.add_episode(n, t, num_epochs=int(e)), playground.episodes_status()),
                          inputs=[new_name, new_text, new_epochs], outputs=[add_out, status])

        with gr.Tab("Generate"):
            prompt = gr.Textbox(label="Prompt", value="The judgment of the heart")
            alphas_json = gr.Textbox(label="Alphas (JSON: {\"episode\": weight, ...})",
                                      value="{}", lines=2)
            fill_btn = gr.Button("Fill with uniform blend over loaded episodes")
            fill_btn.click(lambda: playground.default_alphas_json(), outputs=alphas_json)
            temp = gr.Slider(0.1, 2.0, value=0.9, step=0.05, label="Temperature")
            max_tokens = gr.Slider(10, 150, value=50, step=5, label="Max new tokens")
            gen_btn = gr.Button("Generate", variant="primary")
            gen_out = gr.Textbox(label="Output", lines=10)
            gen_btn.click(playground.generate, inputs=[prompt, alphas_json, temp, max_tokens], outputs=gen_out)

        with gr.Tab("Controller"):
            gr.Markdown("Trains the saddle-seeking controller via REINFORCE, then generates with it.")
            rollouts = gr.Slider(20, 300, value=100, step=10, label="Training rollouts")
            rollout_len = gr.Slider(4, 20, value=10, step=1, label="Rollout length")
            ctrl_max_tokens = gr.Slider(10, 80, value=40, step=5, label="Max new tokens (final generation)")
            ctrl_btn = gr.Button("Train & generate", variant="primary")
            ctrl_out = gr.Textbox(label="Output", lines=10)
            ctrl_btn.click(playground.train_and_run_controller,
                            inputs=[rollouts, rollout_len, ctrl_max_tokens], outputs=ctrl_out)
            meta_btn = gr.Button("Meta-cognition commentary on the run above")
            meta_out = gr.Textbox(label="Commentary", lines=3)
            meta_btn.click(playground.meta_commentary, outputs=meta_out)

        with gr.Tab("Sleep"):
            gr.Markdown("Runs explore -> crystallize -> prune and reports held-out perplexity before/after.")
            sleep_samples = gr.Slider(10, 100, value=30, step=5, label="Exploration samples")
            sleep_threshold = gr.Slider(10, 150, value=80, step=5, label="Perplexity threshold")
            sleep_lr = gr.Slider(0.05, 1.0, value=0.35, step=0.05, label="Crystallize learning rate")
            sleep_btn = gr.Button("Run sleep phase", variant="primary")
            sleep_out = gr.Textbox(label="Result", lines=3)
            sleep_btn.click(playground.run_sleep, inputs=[sleep_samples, sleep_threshold, sleep_lr], outputs=sleep_out)

    return app


def launch(model_name: str = MODEL_NAME, share: bool = True, load_in_4bit: bool = False):
    playground = Playground(model_name=model_name, load_in_4bit=load_in_4bit)
    app = build_app(playground)
    app.launch(share=share)
    return playground, app


if __name__ == "__main__":
    launch()
