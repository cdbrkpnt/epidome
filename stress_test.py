"""Multi-voice stress test for the Episodic Memory engine.

The demo trains 4 voices on one prompt. Everything downstream -- alpha vectors,
resonance tensors, the saddle rule, sleep, save/load -- is sized off the voice
count, so this pushes that count up and hammers every path at once:

  train N voices -> generate across a prompt x mix grid -> save/load round trip
  -> sleep consolidation -> controller -> auto-injection

It reports, rather than asserts, the things that are genuinely model-dependent
(does a voice actually dominate when you ask for it?), and hard-asserts the
things that must hold at any voice count (shapes, distributions, persistence,
no crashes, base never regressed).

    python stress_test.py --model gpt2 --voices 8        # CPU, ~10 min
    python stress_test.py --model gpt2-large --voices 10 # GPU, ~25 min
"""
import argparse
import json
import random
import statistics
import time

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from auto_inject import AutoEpisodeInjector
from episodic_memory import EpisodicMemorySystem
from journal import compute_generation_metrics

# Ten deliberately distinct registers. Overlapping ones (two flavours of legal)
# would make "did the right voice dominate" meaningless, so each is a different
# genre, vocabulary and sentence shape.
VOICES = {
    "legal": ("The defendant hereby moves this Court for an order dismissing the complaint for "
              "failure to state a claim upon which relief can be granted. In support thereof, "
              "defendant states as follows: the complaint fails to allege facts sufficient to "
              "constitute negligence per se under the applicable statutory framework."),
    "myth": ("And lo, the jackal-headed god did stand before the scales of eternal judgment. Upon "
             "the left pan was placed the heart of the deceased, heavy with the sins of the earthly "
             "realm. Upon the right pan was placed the feather of Ma'at, lighter than the breath of "
             "the divine."),
    "drama": ("She lit the cigarette with hands that would not stop shaking. Outside, the rain came "
              "down on the parking lot like it had a grudge. He said he would be here by nine. It "
              "was quarter past eleven and the coffee had gone cold twice."),
    "gita": ("Thou grievest where no grief should be. The wise in heart mourn neither for the living "
             "nor the dead. Never the spirit was born; the spirit shall cease to be never. Death hath "
             "not touched it at all, dead though the house of it seems."),
    "recipe": ("Whisk three eggs with a pinch of salt, then fold in the flour a spoonful at a time "
               "until the batter runs smooth off the back of a spoon. Rest it covered for twenty "
               "minutes. Heat the pan until a drop of water skitters across the surface."),
    "science": ("We report a statistically significant reduction in mean latency across all treatment "
                "conditions (p < 0.01, n = 240). Participants were randomly assigned to one of three "
                "groups. Effect sizes are reported as Cohen's d with bootstrapped confidence intervals."),
    "sports": ("He takes it past the first defender, cuts inside on his left, and the whole stand is "
               "on its feet. Two minutes of stoppage time and they are still throwing bodies forward. "
               "The keeper is up for the corner. This is absolute chaos."),
    "finance": ("Revenue for the quarter rose 14% year over year to $2.3 billion, driven primarily by "
                "expansion in the enterprise segment. Operating margin contracted 200 basis points on "
                "elevated input costs. Management reiterated full-year guidance."),
    "noir": ("The dame walked into my office like trouble looking for an address. I had two dollars, "
             "a bottle of rye and a filing cabinet full of other people's misery. She said her husband "
             "was missing. They always say that first."),
    "manual": ("Before operating the unit, ensure the power supply is disconnected. Remove the four "
               "retaining screws from the rear housing using a T15 driver. Do not apply lubricant to "
               "the bearing assembly. Refer all servicing to qualified personnel."),
}

PROMPTS = [
    "The judgment of the heart",
    "In the beginning of the matter",
    "What happened next was",
    "The record shows that",
]


def build(model_name, num_voices, epochs, device):
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    base = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()
    mid = base.config.n_layer // 2
    system = EpisodicMemorySystem(base_model=base, layer_indices=[mid, mid + 1, mid + 2],
                                  hidden_dim=base.config.n_embd, num_modes=8, rank=16).to(device)
    names = list(VOICES)[:num_voices]
    t0 = time.time()
    for name in names:
        tokens = torch.tensor(tokenizer.encode(VOICES[name]), dtype=torch.long)
        idx = system.encode_episode(tokens, name=name)
        system.train_episode(tokens, idx, num_epochs=epochs, lr=1e-3, device=device)
    print(f"  trained {len(names)} voices in {time.time() - t0:.0f}s")
    return system, tokenizer, names


def mixes_for(names, rng):
    """Pure, pairwise, three-way and full-uniform -- the shapes a user actually
    sets, including the degenerate all-equal one."""
    out = [("pure:" + names[0], {names[0]: 1.0})]
    out.append((f"pair:{names[0]}+{names[1]}", {names[0]: 0.5, names[1]: 0.5}))
    a, b = rng.sample(names, 2)
    out.append((f"pair:{a}+{b}", {a: 0.5, b: 0.5}))
    t = rng.sample(names, 3)
    out.append(("triple:" + "+".join(t), {n: 1 / 3 for n in t}))
    out.append(("uniform:all", {n: 1.0 / len(names) for n in names}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--voices", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"STRESS TEST | model={args.model} voices={args.voices} device={device}")

    print("\n[1] Training voices")
    system, tokenizer, names = build(args.model, args.voices, args.epochs, device)
    assert len(system.episodes_metadata) == len(names)

    baseline = system.compute_resonance_baseline(
        torch.tensor(tokenizer.encode("The nature of things, considered in general terms."),
                     dtype=torch.long))
    assert baseline.shape[0] == len(names), (baseline.shape, len(names))

    print("\n[2] Generation grid (prompt x mix)")
    latencies, coherences, saddles, correct_dominant, dominant_checks = [], [], [], 0, 0
    for prompt in PROMPTS:
        prompt_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long)
        for label, mix in mixes_for(names, rng):
            alphas = [mix.get(n, 0.0) for n in names]
            t0 = time.time()
            out = system.generate(prompt_ids, max_new_tokens=args.tokens,
                                  temperature=0.9, alphas=alphas)
            latencies.append(time.time() - t0)
            m = compute_generation_metrics(system, tokenizer, out, prompt_len=len(prompt_ids),
                                           alphas=alphas, temperature=0.9, episode_names=names,
                                           resonance_baseline=baseline)
            coherences.append(m["avg_perplexity"])
            saddles.append(m["is_saddle"])
            assert out.shape[0] == len(prompt_ids) + args.tokens, out.shape
            assert 0.0 <= m["runner_up_ratio"] <= 1.0 + 1e-6, m
            assert m["dominant_episode"] in names
            if label.startswith("pure:"):
                dominant_checks += 1
                correct_dominant += int(m["dominant_episode"] == label.split(":")[1])

    print(f"  {len(latencies)} generations | median {statistics.median(latencies):.2f}s "
          f"| median coherence {statistics.median(coherences):.1f}")
    print(f"  saddles detected: {sum(saddles)}/{len(saddles)}")
    print(f"  pure-voice generations where that voice dominated: "
          f"{correct_dominant}/{dominant_checks}  (reported, not asserted -- "
          f"resonance discrimination is model-size dependent)")

    print("\n[3] Save / load round trip")
    path = "/tmp/stress_voices.pt"
    system.save_episodes(path)
    reloaded = [m["name"] for m in system.episodes_metadata]
    # Twice on purpose: loading must REPLACE, so a second load leaves the voice
    # count unchanged. Appending instead used to desync layer.episodes from
    # episodes_metadata and break every later call.
    for _ in range(2):
        loaded_names = system.load_episodes(path, map_location=device)
        assert list(loaded_names) == reloaded, (loaded_names, reloaded)
        assert len(system.episodes_metadata) == len(reloaded), system.episodes_metadata
        for i in system.layer_indices:
            assert len(system.episodic_layers[str(i)].episodes) == len(reloaded), \
                f"layer {i} holds {len(system.episodic_layers[str(i)].episodes)} episodes, "\
                f"metadata says {len(reloaded)}"
    prompt_ids = torch.tensor(tokenizer.encode(PROMPTS[0]), dtype=torch.long)
    alphas = [1.0] + [0.0] * (len(names) - 1)
    out = system.generate(prompt_ids, max_new_tokens=10, temperature=0.9, alphas=alphas)
    assert out.shape[0] == len(prompt_ids) + 10
    print(f"  {len(loaded_names)} voices survived save/load and still generate")

    print("\n[4] Sleep consolidation (validated)")
    held_out = torch.tensor(tokenizer.encode(
        "The court finds that the defendant's motion for summary judgment is denied."),
        dtype=torch.long)
    pre = system.base_perplexity(held_out)
    summary = system.sleep(PROMPTS, tokenizer, num_samples=24, max_tokens=25,
                           ppl_threshold=1e9, rank=8, crystallize_lr=1.0,
                           validation_ids=held_out)
    post = system.base_perplexity(held_out)
    assert post <= pre + 1e-6, f"sleep regressed the base at {len(names)} voices: {pre} -> {post}"
    assert all(system.episodic_layers[str(i)].use_episodes for i in system.layer_indices)
    print(f"  proto={summary['proto_sequences']} kept_scale={summary['kept_scale']} "
          f"ppl {pre:.3f} -> {post:.3f} (never worse)")

    print("\n[5] Controller")
    system.attach_controller()
    system.train_controller(prompt_ids, num_rollouts=30, rollout_len=8, device=device)
    gen, history = system.generate_with_controller(prompt_ids, max_new_tokens=20, deterministic=True)
    # history stores alphas rounded to 3 decimals, so N voices carry up to
    # N * 0.0005 of rounding error -- the tolerance has to scale with the voice
    # count or this fires on arithmetic rather than on a real defect.
    tol = 0.0005 * len(names) + 1e-6
    for step in history["alphas"]:
        assert len(step) == len(names), (len(step), len(names))
        assert abs(sum(step) - 1.0) < tol, \
            f"controller alphas stopped being a distribution (sum {sum(step)}): {step}"
    print(f"  {len(history['alphas'])} steps, alphas stayed a {len(names)}-way distribution")

    print("\n[6] Auto-injection")
    injector = AutoEpisodeInjector(system, tokenizer, device=device,
                                   encode_num_epochs=20, refine_num_epochs=8)
    for name in names:
        injector.seed(name, VOICES[name])
    before = len(system.episodes_metadata)
    results = [injector.observe(VOICES["legal"] + " The motion is well taken."),
               injector.observe("The tide pools at low water hold anemones the colour of "
                                "bruised plums, and a crab that has outgrown three shells.")]
    for r in results:
        assert r["action"] in {"created", "refined", "skipped"}, r
    print(f"  verdicts: {[r['action'] for r in results]} "
          f"(voices {before} -> {len(system.episodes_metadata)})")

    print("\nSTRESS TEST PASSED -- every invariant held at "
          f"{len(system.episodes_metadata)} voices")
    print(json.dumps({"voices": len(names),
                      "generations": len(latencies),
                      "median_latency_s": round(statistics.median(latencies), 3),
                      "median_coherence": round(statistics.median(coherences), 2),
                      "saddle_rate": round(sum(saddles) / len(saddles), 3),
                      "pure_voice_dominance": f"{correct_dominant}/{dominant_checks}",
                      "sleep_ppl": [round(pre, 4), round(post, 4)]}, indent=2))


if __name__ == "__main__":
    main()
