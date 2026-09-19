"""
Voice Fusion Studio -- a creative-writing front end for the Episodic
Memory Hallucinator engine (episodic_memory.py).

Train a handful of short text samples into distinct "voices," then blend
them at any mix ratio to generate hybrid prose no single voice could have
produced on its own -- a legal brief fused with a myth, a drift from
courtroom drama into epic verse, or an auto-mix that hunts for a
coherent fusion on its own. This is a creative instrument, not a
retrieval or knowledge-lookup tool: the hallucination *is* the product.

A Gradio app -- run it in Colab (or locally with a GPU) and it launches a
public, shareable web URL where you can interactively train voices, blend
and generate, run the auto-mix controller, and permanently merge a
recurring blend into the base model.

Usage (Colab):
    !python playground.py
    # or, from a notebook cell:
    from playground import launch
    launch()

Internally this still talks to episodic_memory.py in terms of "episodes"
(the engine's own vocabulary) -- only the user-facing labels and copy
below are reframed around "voices." This intentionally keeps its own copy
of the default episode texts (matching demo.py) rather than importing
them from demo.py, since demo.py defines them as locals inside run()
rather than module-level exports.
"""
import torch

MODEL_NAME = "gpt2"  # keep small by default for fast interactive startup;
                      # change to "gpt2-medium"/"gpt2-large" for richer output,
                      # or a 7B checkpoint (e.g. "mistralai/Mistral-7B-v0.1",
                      # "meta-llama/Llama-2-7b-hf") if you have a GPU with
                      # >=16GB VRAM -- loaded in float16 via load_base_model().

# Training epochs per voice. Measured, not guessed -- see epoch_sweep.py, run on
# gpt2-large against the 'manual' voice:
#
#     epochs |  loss | generated 5-grams copied verbatim from the training text
#          5 | 3.442 |   0.0%
#         10 | 2.924 |   0.0%
#         20 | 1.163 |   0.0%
#         40 | 0.241 |  60.0%
#         60 | 0.138 |  98.2%      <- the previous default
#         80 | 0.101 |  84.8%
#
# Past ~20 epochs a voice stops carrying a register and starts reciting its
# training passage word for word. That is invisible in the loss, which keeps
# falling and looks like success; the app reported perplexity 1.01 on output
# that was pure recitation. 20 keeps the register with nothing copied.
DEFAULT_EPOCHS = 20

# Display names shown in the UI for the built-in example voices -- the
# dict keys below stay as the engine's internal episode names.
DEFAULT_EPISODE_LABELS = {
    "legal": "Legal Brief",
    "myth": "Ancient Myth",
    "drama": "Crime Drama",
    "gita": "Epic Verse",
    "recipe": "Kitchen Notes",
    "science": "Research Paper",
    "sports": "Live Commentary",
    "finance": "Earnings Call",
    "noir": "Hardboiled Detective",
    "manual": "Service Manual",
}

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
    # Six further registers, each deliberately far from the others in
    # vocabulary, sentence shape and stance. Voices that overlap (two flavours
    # of legal prose) blend into mush and make "which voice is dominant"
    # meaningless, so distance between them is the point.
    "recipe": (
        "Whisk three eggs with a pinch of salt, then fold in the flour a spoonful at a time "
        "until the batter runs smooth off the back of a spoon. Rest it covered for twenty "
        "minutes while you heat the pan. It is ready when a drop of water skitters across "
        "the surface rather than sitting still. Work quickly from here; the first one is "
        "always for the cook."
    ),
    "science": (
        "We report a statistically significant reduction in mean latency across all treatment "
        "conditions (p < 0.01, n = 240). Participants were randomly assigned to one of three "
        "groups and were blind to condition. Effect sizes are reported as Cohen's d with "
        "bootstrapped confidence intervals. These results should be interpreted with caution "
        "given the homogeneity of the sample."
    ),
    "sports": (
        "He takes it past the first defender, cuts inside on his left, and the whole stand is "
        "on its feet. Two minutes of stoppage time and they are still throwing bodies forward. "
        "The keeper is up for the corner, which tells you everything about where this game is. "
        "It comes off a shin, it falls to him six yards out, and he cannot miss. He misses."
    ),
    "finance": (
        "Revenue for the quarter rose 14% year over year to $2.3 billion, driven primarily by "
        "expansion in the enterprise segment. Operating margin contracted 200 basis points on "
        "elevated input costs and continued investment in go-to-market. Management reiterated "
        "full-year guidance and expects margin recovery in the second half."
    ),
    "noir": (
        "The dame walked into my office like trouble looking for an address. I had two dollars, "
        "a bottle of rye and a filing cabinet full of other people's misery. She said her husband "
        "was missing. They always say that first. The ones who mean it say it slower, and they "
        "do not check their lipstick in the window on the way out."
    ),
    "manual": (
        "Before operating the unit, ensure the power supply is disconnected and the capacitor has "
        "fully discharged. Remove the four retaining screws from the rear housing using a T15 "
        "driver. Do not apply lubricant to the bearing assembly; it is sealed and pre-packed. "
        "Refer all servicing to qualified personnel. Retain these instructions."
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
        self.episode_texts = {}  # name -> training text, for the regurgitation check
        self.resonance_baseline = None
        self.controller_history = None
        self.meta = None

    def add_episode(self, name: str, text: str, num_epochs: int = DEFAULT_EPOCHS,
                    lr: float = 1e-3) -> str:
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
        self.episode_texts[name] = text
        self.resonance_baseline = None  # stale, recompute lazily next time it's needed
        return f"Trained voice '{name}'. Voices loaded so far: {self.episode_names}"

    def load_defaults(self, num_epochs: int = DEFAULT_EPOCHS, lr: float = 1e-3) -> str:
        msgs = []
        for name, text in DEFAULT_EPISODES.items():
            if name in self.episode_idx:
                continue
            msgs.append(self.add_episode(name, text, num_epochs=num_epochs, lr=lr))
        return "\n".join(msgs) if msgs else "Example voices are already loaded."

    def _ensure_baseline(self, prompt_ids: torch.Tensor):
        if self.resonance_baseline is None and self.episode_names:
            self.resonance_baseline = self.system.compute_resonance_baseline(prompt_ids)

    def generate(self, prompt: str, alphas_json: str, temperature: float, max_new_tokens: int) -> str:
        import json
        if not self.episode_names:
            return "No voices loaded yet -- use the 'Voices' tab first."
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
        lines = [text, "", "--- blend report ---",
                 f"coherence (lower is more fluent): {metrics['avg_perplexity']:.3f}"]
        if metrics["voices_above_baseline"] == 0:
            # Every voice is sitting at or below its neutral-prose baseline, so
            # none of them is engaging this prompt. Reporting "blend intensity"
            # here is actively misleading: it reads as its saturated maximum
            # precisely BECAUSE the voices are uniformly uninvolved, which then
            # sits next to "true fusion: False" looking like a contradiction.
            lines += ["no voice is engaging this prompt -- the output is close to the "
                      "base model.", "try a prompt closer to one of your trained voices, "
                      "or raise that voice's weight."]
        else:
            pct = 100.0 * metrics["resonance_entropy"] / metrics["resonance_entropy_max"]
            lines += [
                f"dominant voice: {metrics['dominant_episode']}",
                f"blend intensity (how evenly voices compete): {pct:.0f}% of maximum",
                f"runner-up strength (vs. dominant): {100.0 * metrics['runner_up_ratio']:.0f}%",
                f"true fusion detected: {'yes' if metrics['is_saddle'] else 'no'}",
            ]
            # Overtrained voices recite their training passage instead of
            # writing in its register, and the coherence number REWARDS that
            # (recitation scores perplexity ~1.0, which reads as flawless).
            # Say it outright rather than letting a copied passage look like
            # the best output the system can produce.
            copied = self._copied_fraction(out, len(prompt_ids), metrics["dominant_episode"])
            if copied is not None and copied > 0.2:
                lines.append(f"WARNING: {100 * copied:.0f}% of this output is copied verbatim "
                             f"from the '{metrics['dominant_episode']}' training text -- "
                             f"that voice is overtrained. Retrain it with fewer epochs.")
        return "\n".join(lines)

    def _copied_fraction(self, generated, prompt_len, voice_name, n=5):
        """Share of the generated 5-grams that appear verbatim in `voice_name`'s
        training text, or None when that text isn't known (a loaded voice).
        5-grams: shorter ones match ordinary English, longer ones miss
        recitation that drifts by a word."""
        text = self.episode_texts.get(voice_name)
        if not text:
            return None
        from eval import _ngrams
        body = generated.cpu().tolist()[prompt_len:]
        gen = _ngrams(body, n)
        if not gen:
            return None
        source = _ngrams(self.tokenizer.encode(text), n)
        return sum(1 for g in gen if g in source) / len(gen)

    def default_alphas_json(self) -> str:
        import json
        if not self.episode_names:
            return "{}"
        w = round(1.0 / len(self.episode_names), 3)
        return json.dumps({name: w for name in self.episode_names})

    def episodes_status(self) -> str:
        if not self.episode_names:
            return "No voices loaded yet."
        return "Voices loaded: " + ", ".join(
            DEFAULT_EPISODE_LABELS.get(n, n) for n in self.episode_names
        )

    def save_voices(self, path: str) -> str:
        if not self.episode_names:
            return "No voices loaded yet -- nothing to save."
        if not path.strip():
            return "Give the save file a path first."
        self.system.save_episodes(path)
        return f"Saved {len(self.episode_names)} voice(s) to '{path}'."

    def load_voices(self, path: str) -> str:
        if not path.strip():
            return "Give the file path to load from."
        try:
            names = self.system.load_episodes(path, map_location=self.device)
        except FileNotFoundError:
            return f"No file found at '{path}'."
        except Exception as e:
            return f"Couldn't load '{path}': {e}"
        self.episode_names = list(names)
        self.episode_idx = {n: i for i, n in enumerate(names)}
        # Loaded voices carry no training text, so the regurgitation check
        # simply can't run for them -- better than checking against the wrong text.
        self.episode_texts = {n: DEFAULT_EPISODES[n] for n in names if n in DEFAULT_EPISODES}
        self.resonance_baseline = None
        return f"Loaded voice(s) from '{path}': {self.episode_names}"

    def train_and_run_controller(self, num_rollouts: int, rollout_len: int, max_new_tokens: int) -> str:
        import json
        if len(self.episode_names) < 2:
            return "Need at least 2 voices for auto-mix."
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
            f"{text}\n\n--- final voice mix ---\n{json.dumps(dict(zip(self.episode_names, history['alphas'][-1])), indent=2)}\n"
            f"final temperature: {history['temperature'][-1]}"
        )

    def meta_commentary(self) -> str:
        if self.controller_history is None:
            return "Run auto-mix first (Auto-Mix tab)."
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
            return "Need at least 2 voices."
        prompts = ["The judgment of the heart", "In the court of eternal night"]
        held_out_ids = torch.tensor(self.tokenizer.encode(
            "The court finds that the defendant's motion for summary judgment is denied."
        ), dtype=torch.long)

        # system.base_perplexity restores use_episodes afterwards; the local
        # copy this replaced left every voice permanently gated off, so the
        # next generation in the session silently came out as plain GPT-2.
        pre = self.system.base_perplexity(held_out_ids)
        self.system.sleep(prompts, self.tokenizer, num_samples=int(num_samples), max_tokens=25,
                           ppl_threshold=float(ppl_threshold), rank=4,
                           crystallize_lr=float(crystallize_lr), validation_ids=held_out_ids)
        post = self.system.base_perplexity(held_out_ids)
        return f"Held-out perplexity: pre-sleep={pre:.3f} -> post-sleep={post:.3f} ({'improved' if post < pre else 'no improvement'})"


def build_app(playground: "Playground"):
    import gradio as gr

    with gr.Blocks(title="Voice Fusion Studio") as app:
        gr.Markdown("# Voice Fusion Studio")
        gr.Markdown(
            "Train short text samples into distinct **voices**, then blend them at any "
            "mix ratio to generate hybrid prose no single voice could write alone. "
            "The blending is the point -- this is a creative instrument for writers, "
            "not a factual-recall tool."
        )
        status = gr.Markdown(playground.episodes_status())

        with gr.Tab("Voices"):
            gr.Markdown(
                f"Load {len(DEFAULT_EPISODES)} example voices ("
                + ", ".join(DEFAULT_EPISODE_LABELS[n].lower() for n in DEFAULT_EPISODES)
                + "), or train your own from any short, stylistically distinctive text -- "
                "a character's dialogue, an author's prose, a tone you want to capture."
            )
            load_defaults_btn = gr.Button("Load example voices")
            defaults_out = gr.Textbox(label="Result", lines=4)
            load_defaults_btn.click(lambda: (playground.load_defaults(), playground.episodes_status()),
                                     outputs=[defaults_out, status])

            gr.Markdown("---")
            gr.Markdown("**Train a voice of your own**")
            new_name = gr.Textbox(label="Voice name")
            new_text = gr.Textbox(label="Sample text (short, in this voice's distinctive style)", lines=4)
            new_epochs = gr.Slider(5, 100, value=DEFAULT_EPOCHS, step=5, label="Training epochs",
                                    info="Past ~20 a voice stops learning a style and starts "
                                         "reciting your sample word for word. More is not better.")
            add_btn = gr.Button("Train this voice")
            add_out = gr.Textbox(label="Result", lines=2)
            add_btn.click(lambda n, t, e: (playground.add_episode(n, t, num_epochs=int(e)), playground.episodes_status()),
                          inputs=[new_name, new_text, new_epochs], outputs=[add_out, status])

            gr.Markdown("---")
            gr.Markdown(
                "**Save / load voices** -- training takes under a minute, but "
                "saving lets you skip retraining next session."
            )
            voices_path = gr.Textbox(label="File path", value="voices.pt")
            with gr.Row():
                save_btn = gr.Button("Save loaded voices")
                load_btn = gr.Button("Load voices from file")
            voices_io_out = gr.Textbox(label="Result", lines=2)
            save_btn.click(playground.save_voices, inputs=[voices_path], outputs=voices_io_out)
            load_btn.click(lambda p: (playground.load_voices(p), playground.episodes_status()),
                            inputs=[voices_path], outputs=[voices_io_out, status])

        with gr.Tab("Blend & Generate"):
            gr.Markdown(
                "Set a mix ratio across your loaded voices and generate. Two voices at "
                "roughly equal weight tend to produce the most striking fusions."
            )
            prompt = gr.Textbox(label="Prompt", value="The judgment of the heart")
            alphas_json = gr.Textbox(label="Voice mix (JSON: {\"voice name\": weight, ...})",
                                      value="{}", lines=2)
            fill_btn = gr.Button("Mix all voices evenly")
            fill_btn.click(lambda: playground.default_alphas_json(), outputs=alphas_json)
            # The old hint ("higher = more adventurous fusions") pointed the wrong
            # way. Measured on a manual+noir 50/50 blend: at 1.1 coherence was
            # 63.3 with the runner-up voice at 28%; at 0.85 coherence was 9.9
            # with the runner-up at 79%. High temperature does not buy fusion,
            # it buys incoherence, and incoherence actually WEAKENS the blend.
            temp = gr.Slider(0.1, 2.0, value=0.9, step=0.05, label="Temperature",
                              info="0.8-1.0 is the sweet spot. Above ~1.1 the text degrades "
                                   "and voices blend less, not more.")
            max_tokens = gr.Slider(10, 150, value=50, step=5, label="Max new tokens")
            gen_btn = gr.Button("Generate blend", variant="primary")
            gen_out = gr.Textbox(label="Output", lines=10)
            gen_btn.click(playground.generate, inputs=[prompt, alphas_json, temp, max_tokens], outputs=gen_out)

        with gr.Tab("Auto-Mix"):
            gr.Markdown(
                "Instead of picking mix weights by hand, let the model search for a "
                "coherent multi-voice fusion on its own -- it learns to keep more than "
                "one voice engaged at once while staying readable."
            )
            rollouts = gr.Slider(20, 300, value=100, step=10, label="Training rollouts")
            rollout_len = gr.Slider(4, 20, value=10, step=1, label="Rollout length")
            ctrl_max_tokens = gr.Slider(10, 80, value=40, step=5, label="Max new tokens (final generation)")
            ctrl_btn = gr.Button("Auto-mix & generate", variant="primary")
            ctrl_out = gr.Textbox(label="Output", lines=10)
            ctrl_btn.click(playground.train_and_run_controller,
                            inputs=[rollouts, rollout_len, ctrl_max_tokens], outputs=ctrl_out)
            meta_btn = gr.Button("Narrate what it just did")
            meta_out = gr.Textbox(label="Commentary", lines=3)
            meta_btn.click(playground.meta_commentary, outputs=meta_out)

        with gr.Tab("Merge Permanently"):
            gr.Markdown(
                "Fold a recurring multi-voice blend permanently into the base model, so "
                "it stops needing an explicit mix next time. Reports fluency on a "
                "held-out sample before and after."
            )
            sleep_samples = gr.Slider(10, 100, value=30, step=5, label="Exploration samples")
            sleep_threshold = gr.Slider(10, 150, value=80, step=5, label="Coherence threshold")
            sleep_lr = gr.Slider(0.05, 1.0, value=0.35, step=0.05, label="Merge strength")
            sleep_btn = gr.Button("Absorb blended voices", variant="primary")
            sleep_out = gr.Textbox(label="Result", lines=3)
            sleep_btn.click(playground.run_sleep, inputs=[sleep_samples, sleep_threshold, sleep_lr], outputs=sleep_out)

    return app


def launch(model_name: str = MODEL_NAME, share: bool = True, load_in_4bit: bool = False,
           preload_defaults: bool = False, preload_epochs: int = DEFAULT_EPOCHS):
    """Builds and serves the app. Blocks until the server stops.

    `preload_defaults` trains the four example voices BEFORE serving, so the
    blend sliders work the moment someone opens the link. Worth it for a
    shared URL: without it the first visitor has to click "Load example
    voices" and sit through 4 x preload_epochs of LoRA training on a model
    they did not choose to wait for.
    """
    playground = Playground(model_name=model_name, load_in_4bit=load_in_4bit)
    if preload_defaults:
        print(playground.load_defaults(num_epochs=preload_epochs), flush=True)
    app = build_app(playground)
    app.launch(share=share)
    return playground, app


if __name__ == "__main__":
    launch()
