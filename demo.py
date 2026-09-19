"""
Episodic Memory Hallucinator — Demo (v3)
Rank 16, 80 epochs, K-means clustering, lr=1e-3, eval harness, controller, sleep phase
Works on Colab, Kaggle, or any environment -- paths below are derived from
this file's own location rather than hardcoded to /content (Colab-only).
"""
import os
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from episodic_memory import EpisodicMemorySystem
from eval import run_eval_suite, _ngrams
from journal import Journal, compute_generation_metrics
from meta import MetaCognitionLayer
from auto_inject import AutoEpisodeInjector
from experiment import run_experiment, summarize_and_test, print_report
from hierarchical import HierarchicalEpisodicSystem, EpisodicScene

# "gpt2" (124M), "gpt2-medium" (355M), or "gpt2-large" (774M) -- all share
# the same GPT2LMHeadModel architecture (transformer.h[i].mlp), so no code
# changes are needed beyond this string; layer_indices below scale to
# whichever model's actual depth (n_layer). gpt2-large needs more Colab
# GPU memory/time -- drop rank or num_modes if you hit OOM.
MODEL_NAME = "gpt2-large"


def run():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Model: {MODEL_NAME}")

    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    base_model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(device).eval()
    tokenizer.pad_token = tokenizer.eos_token

    hidden_dim = base_model.config.n_embd  # 768 for gpt2, 1024 for gpt2-medium
    n_layer = base_model.config.n_layer    # 12 for gpt2, 24 for gpt2-medium
    mid = n_layer // 2
    layer_indices = [mid, mid + 1, mid + 2]  # [6,7,8] on gpt2, [12,13,14] on gpt2-medium

    system = EpisodicMemorySystem(
        base_model=base_model,
        layer_indices=layer_indices,
        hidden_dim=hidden_dim,
        num_modes=8,
        rank=16
    ).to(device)

    # Episode A: Legal prose
    legal_text = (
        "The defendant hereby moves this Court for an order dismissing the complaint "
        "for failure to state a claim upon which relief can be granted. In support thereof, "
        "defendant states as follows: FIRST CAUSE OF ACTION. The complaint fails to allege "
        "facts sufficient to constitute negligence per se under the applicable statutory framework. "
        "SECOND CAUSE OF ACTION. The plaintiff's claim for breach of implied warranty is barred "
        "by the economic loss doctrine as articulated in prevailing circuit precedent."
    )
    tok_legal = torch.tensor(tokenizer.encode(legal_text), dtype=torch.long)

    # Episode B: Mythic register
    myth_text = (
        "And lo, the jackal-headed god did stand before the scales of eternal judgment. "
        "Upon the left pan was placed the heart of the deceased, heavy with the sins of the earthly realm. "
        "Upon the right pan was placed the feather of Ma'at, lighter than the breath of the divine. "
        "If the heart did rise and the feather descend, the soul would be cast into the jaws of Ammit. "
        "But if the heart was true, the soul would pass through the western gate into the Field of Reeds, "
        "where the blessed dwell forever in the presence of the eternal sun."
    )
    tok_myth = torch.tensor(tokenizer.encode(myth_text), dtype=torch.long)

    # Episode C: Crime-drama dialogue, cleaned from an auto-captioned movie
    # transcript (movie-dialogue.txt) -- stripped of [Music]/[Applause]/[__]
    # noise. Distinctive register: colloquial, unpunctuated, confrontational
    # spoken dialogue, quite unlike legal's formal register or myth's archaic
    # one -- a useful third contrast point.
    drama_text = (
        "are you serious guess what that doesn't make me happy Rob in fact you have created the opposite "
        "did somebody get hurt in the process Tesa what are you talking about however you got this money "
        "robbing stealing did you kill someone to get this money if you want me to be clear Tesa listen to "
        "me nobody got hurt all right and this is how I'm going to make my money and you know I've been "
        "unsuccessful looking for work oh God don't give me all that crap since when were you really "
        "serious about finding a job Rob with your record if you get caught you will get a life sentence "
        "for sure"
    )
    tok_drama = torch.tensor(tokenizer.encode(drama_text), dtype=torch.long)

    # Episode D: the Bhagavad Gita (from the Mahabharata) -- Arjuna's despair
    # on the battlefield, Edwin Arnold's 1885 translation "The Song
    # Celestial" (public domain, published before 1931). Archaic verse
    # register, emotionally intense -- a fourth, epic-scale contrast to
    # legal's procedural formality, myth's Egyptian judgment imagery, and
    # drama's colloquial confrontation.
    gita_text = (
        "Krishna! as I behold, come here to shed Their common blood, yon concourse of our kin, "
        "My members fail, my tongue dries in my mouth, A shudder thrills my body, and my hair "
        "Bristles with horror; from my weak hand slips Gandiv, the goodly bow; a fever burns "
        "My skin to parching; hardly may I stand; The life within me seems to swim and faint; "
        "Nothing do I foresee save woe and wail! It is not good, O Keshav! nought of good "
        "Can spring from mutual slaughter! Lo, I hate Triumph and domination, wealth and ease, "
        "thus sadly won! Aho! what fruit could then be sweet, what power, Or lordship, "
        "what delight, should I destroy Mine own soul's dearest joy?"
    )
    tok_gita = torch.tensor(tokenizer.encode(gita_text), dtype=torch.long)

    episode_names = ["legal", "myth", "drama", "gita"]
    journal = Journal(os.path.join(BASE_DIR, "journal.db"))

    # Encode
    print("\n[1] Encoding episodes...")
    idx_legal = system.encode_episode(tok_legal, name="legal")
    idx_myth = system.encode_episode(tok_myth, name="myth")
    idx_drama = system.encode_episode(tok_drama, name="drama")
    idx_gita = system.encode_episode(tok_gita, name="gita")
    print(f"  Episode 'legal' encoded at index {idx_legal}")
    print(f"  Episode 'myth' encoded at index {idx_myth}")
    print(f"  Episode 'drama' encoded at index {idx_drama}")
    print(f"  Episode 'gita' encoded at index {idx_gita}")

    # Train
    print("\n[2] Training episodic LoRA modes...")
    print("  Training legal...")
    system.train_episode(tok_legal, idx_legal, num_epochs=80, lr=1e-3, device=device)
    print("  Training myth...")
    system.train_episode(tok_myth, idx_myth, num_epochs=80, lr=1e-3, device=device)
    print("  Training drama...")
    system.train_episode(tok_drama, idx_drama, num_epochs=80, lr=1e-3, device=device)
    print("  Training gita...")
    system.train_episode(tok_gita, idx_gita, num_epochs=80, lr=1e-3, device=device)

    num_episodes = len(episode_names)

    def pure_alphas(idx):
        return [1.0 if i == idx else 0.0 for i in range(num_episodes)]

    # Generation helper
    prompt = "The judgment of the heart"
    prompt_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long)

    # Calibrates is_saddle / resonance-flip-dominance comparisons across
    # episodes: raw cosine-similarity resonance isn't guaranteed comparable
    # between episodes (some resonance-key directions are just closer to
    # typical hidden states than others), which showed up on gpt2-large as
    # is_saddle never firing and the flip test never flipping despite
    # genuinely blended generations. See compute_resonance_baseline's
    # docstring.
    resonance_baseline = system.compute_resonance_baseline(prompt_ids)
    print(f"  Resonance baseline (per episode): {[round(v, 4) for v in resonance_baseline.tolist()]}")

    def show(label, alphas, temp=0.8, tokens=40, log_pair=False):
        for idx in system.layer_indices:
            system.episodic_layers[str(idx)].use_episodes = True
        out = system.generate(prompt_ids, max_new_tokens=tokens, temperature=temp, alphas=alphas)
        text = tokenizer.decode(out.cpu().tolist(), skip_special_tokens=True)
        print(f"\n{'='*60}")
        print(f"{label}")
        print(f"alphas={alphas}, temp={temp}")
        print('='*60)
        print(text)

        metrics = compute_generation_metrics(system, tokenizer, out, prompt_len=len(prompt_ids),
                                              alphas=alphas, temperature=temp, episode_names=episode_names,
                                              resonance_baseline=resonance_baseline)
        novelty = None
        episode_a = episode_b = None
        if log_pair:
            episode_a, episode_b = "legal", "myth"
            gen_ngrams = _ngrams(out.cpu().tolist()[len(prompt_ids):], 2)
            source_ngrams = _ngrams(tok_legal.tolist(), 2) | _ngrams(tok_myth.tolist(), 2)
            if gen_ngrams:
                novelty = sum(1 for g in gen_ngrams if g not in source_ngrams) / len(gen_ngrams)
        journal.log_generation(
            prompt=prompt, output=text, alphas=alphas, temperature=temp,
            avg_perplexity=metrics["avg_perplexity"], dominant_episode=metrics["dominant_episode"],
            episode_a=episode_a, episode_b=episode_b, novelty=novelty,
            resonance_entropy=metrics["resonance_entropy"], is_saddle=metrics["is_saddle"],
        )
        return text

    # Baseline: no memory
    print("\n" + "="*60)
    print("BASE MODEL (no episodic memory)")
    print("="*60)
    for idx in system.layer_indices:
        system.episodic_layers[str(idx)].use_episodes = False
    out = system.generate(prompt_ids, max_new_tokens=40, temperature=0.8)
    print(tokenizer.decode(out.cpu().tolist(), skip_special_tokens=True))

    # Pure episodes
    show("PURE LEGAL", pure_alphas(idx_legal), temp=0.8)
    show("PURE MYTH", pure_alphas(idx_myth), temp=0.8)
    show("PURE DRAMA", pure_alphas(idx_drama), temp=0.8)
    show("PURE GITA", pure_alphas(idx_gita), temp=0.8)

    # Saddle blend (legal + myth, as in earlier runs -- other episodes weight 0)
    blend_legal_myth = [0.0] * num_episodes
    blend_legal_myth[idx_legal] = 0.5
    blend_legal_myth[idx_myth] = 0.5
    show("BLENDED SADDLE", blend_legal_myth, temp=1.1, log_pair=True)

    # Myth + Gita: two mythic/epic registers blended
    blend_myth_gita = [0.0] * num_episodes
    blend_myth_gita[idx_myth] = 0.5
    blend_myth_gita[idx_gita] = 0.5
    show("BLENDED SADDLE: myth + gita", blend_myth_gita, temp=1.1)

    # Omega: all four episodes blended uniformly
    show("OMEGA: all episodes blended", [1.0 / num_episodes] * num_episodes, temp=1.3)

    # Manual drift: legal -> myth -> drama -> gita
    print("\n" + "="*60)
    print("MANUAL DRIFT: Legal -> Myth -> Drama -> Gita mid-generation")
    print("="*60)
    gen = prompt_ids.to(device)
    gen = system.generate(gen, max_new_tokens=12, temperature=0.9, alphas=pure_alphas(idx_legal))
    gen = system.generate(gen, max_new_tokens=12, temperature=0.9, alphas=pure_alphas(idx_myth))
    gen = system.generate(gen, max_new_tokens=12, temperature=0.9, alphas=pure_alphas(idx_drama))
    gen = system.generate(gen, max_new_tokens=12, temperature=0.9, alphas=pure_alphas(idx_gita))
    print(tokenizer.decode(gen.cpu().tolist(), skip_special_tokens=True))

    # Evaluation harness: quantitative evidence the saddle is real
    print("\n" + "="*60)
    print("EVALUATION HARNESS")
    print("="*60)
    run_eval_suite(
        system, tokenizer, resonance_baseline=resonance_baseline,
        episode_texts={"legal": legal_text, "myth": myth_text},
        episode_ids_by_name={"legal": idx_legal, "myth": idx_myth},
        prompt_ids=prompt_ids,
    )

    # Saddle-seeking controller
    print("\n" + "="*60)
    print("SADDLE-SEEKING CONTROLLER")
    print("="*60)
    system.attach_controller(hidden_dim=64)
    print("  Training controller (REINFORCE)...")
    # Blend weight 0.5 -> 1.0 and lr held at 1e-4. lr=1e-3 was tried and is
    # NOT safe here: the policy collapsed to alphas [0.73, ...] and decoded
    # token salad at ppl 346. With only 300 rollouts and -mean_nll swinging
    # ~1.5 nats on sampling luck, this controller nudges toward a two-episode
    # blend rather than converging on one; raise num_rollouts, not lr, if you
    # want it to commit.
    system.train_controller(prompt_ids, num_rollouts=300, rollout_len=12, lr=1e-4,
                             entropy_weight=1.0, temp_weight=0.3, saddle_weight=0.2, device=device)
    print("  Generating with learned controller...")
    gen, history = system.generate_with_controller(prompt_ids, max_new_tokens=40, deterministic=True)
    print(tokenizer.decode(gen.cpu().tolist(), skip_special_tokens=True))
    print(f"\n  alpha trajectory (last 10 steps): {history['alphas'][-10:]}")
    print(f"  saddle override active (last 10 steps): {history['saddle_override'][-10:]}")
    print(f"  temperature trajectory (last 10 steps): {history['temperature'][-10:]}")

    # Meta-cognition: a trained model reads the controller's own trajectory
    # and produces a stream-of-consciousness commentary about its state.
    print("\n" + "="*60)
    print("META-COGNITION")
    print("="*60)
    meta = MetaCognitionLayer(num_episodes=len(episode_names), d_model=128, seq_len=8)
    print("  Training meta-cognition layer on synthetic (rule-labeled) trajectories...")
    meta.train_on_synthetic(num_episodes_check=len(episode_names), num_samples=3000,
                             num_epochs=30, lr=1e-3, device=device, seed=0)
    feature_history = torch.tensor(
        [a + r + [t] for a, r, t in zip(history["alphas"], history["resonance"], history["temperature"])],
        dtype=torch.float32,
    )
    commentary = meta.comment(feature_history, episode_names, temperature_now=history["temperature"][-1])
    print(f"\n  Commentary on the controller-guided generation above:\n  \"{commentary}\"")

    # Sleep phase: consolidate recurring multi-episode blends into the base
    print("\n" + "="*60)
    print("SLEEP PHASE (Consolidation)")
    print("="*60)
    sleep_prompts = [
        "The judgment of the heart",
        "In the court of eternal night",
        "The defendant approached the scales",
        "Upon the record of the divine court",
    ]

    # system.base_perplexity is the same measurement sleep() validates against,
    # and it restores use_episodes afterwards (the local copy this replaced
    # left every episodic layer gated OFF for the rest of the demo).
    measure_base_perplexity = system.base_perplexity

    # A held-out legal paragraph -- distinct from the training episode text --
    # to check whether sleep's crystallization generalizes, not just memorizes.
    held_out_legal = (
        "The court finds that the defendant's motion for summary judgment is denied. "
        "The evidence presented fails to establish the absence of a genuine issue of material fact."
    )
    held_out_ids = torch.tensor(tokenizer.encode(held_out_legal), dtype=torch.long)
    pre_sleep_ppl = measure_base_perplexity(held_out_ids)

    # num_samples/ppl_threshold/temp range loosened beyond the library defaults:
    # gpt2-medium's perplexity distribution under a multi-episode blend runs
    # higher than gpt2's, and 30 samples at threshold=40/temp 1.1-1.6 only
    # found 2/30 passing proto-sequences (need >=3) on Medium in practice.
    # crystallize_lr=1.0 applies the least-squares fit as computed, which is
    # only correct now that sleep_crystallize excludes the already-crystallized
    # pathway from its target (it used to double-count, so the lr was a
    # damping hack). How much of that fit actually helps is model-dependent,
    # so validation_ids lets sleep() score the scales on held-out perplexity
    # and keep the best -- or revert, rather than ship a worse base.
    system.sleep(sleep_prompts, tokenizer, num_samples=50, max_tokens=30,
                 ppl_threshold=80.0, temp_min=1.0, temp_max=1.3, rank=16,
                 crystallize_lr=1.0, prune_gamma=0.5, prune_threshold=1e-3,
                 validation_ids=held_out_ids)

    post_sleep_ppl = measure_base_perplexity(held_out_ids)
    journal.log_sleep_cycle("legal", pre_perplexity=pre_sleep_ppl, post_perplexity=post_sleep_ppl)
    verdict = "IMPROVED" if post_sleep_ppl < pre_sleep_ppl else "no improvement"
    print(f"\n  Held-out legal perplexity (base model only): "
          f"pre-sleep={pre_sleep_ppl:.3f} -> post-sleep={post_sleep_ppl:.3f} ({verdict})")

    print("\n--- Post-sleep base generation (no episodic gating) ---")
    for idx in system.layer_indices:
        system.episodic_layers[str(idx)].use_episodes = False
    out = system.generate(prompt_ids, max_new_tokens=40, temperature=0.8)
    print(tokenizer.decode(out.cpu().tolist(), skip_special_tokens=True))

    # Dream journal summary
    print("\n" + "="*60)
    print("DREAM JOURNAL")
    print("="*60)
    saddles = journal.query_top_saddles(limit=10)
    print(f"  Top saddle states logged: {len(saddles)}")
    for row in saddles[:5]:
        print(f"    ppl={row['avg_perplexity']:.2f} entropy={row['resonance_entropy']:.3f} "
              f"alphas={row['alphas']} -- {row['output'][:80]}...")
    pairs = journal.query_novel_episode_pairs()
    print(f"  Episode pairs by novelty: {[(r['episode_a'], r['episode_b'], round(r['avg_novelty'], 3)) for r in pairs]}")
    sleep_history = journal.query_sleep_improvement("legal")
    print(f"  Sleep cycles (legal): {[(round(r['pre_perplexity'],2), round(r['post_perplexity'],2)) for r in sleep_history]}")
    try:
        map_path = journal.plot_cognitive_map(os.path.join(BASE_DIR, "cognitive_map.png"))
        print(f"  Cognitive map saved to: {map_path}")
    except ValueError as e:
        print(f"  Cognitive map skipped: {e}")
    journal.close()

    # Phenomenological experiment: System A (ours) vs. System B (naive RAG
    # baseline). 12 paired samples is the floor for the Wilcoxon signed-rank
    # test to be able to reach p<0.05 at all (n=5 gives a minimum two-sided
    # p of 0.0625, so it can never be significant no matter how lopsided the
    # data); raise it further if you have the compute, see experiment.py.
    print("\n" + "="*60)
    print("PHENOMENOLOGICAL EXPERIMENT: weight-space blend vs. RAG baseline")
    print("="*60)
    exp_result = run_experiment(
        system, tokenizer, episode_texts={"legal": legal_text, "myth": myth_text},
        prompt_ids=prompt_ids, alphas_blend=blend_legal_myth, num_samples=12, max_new_tokens=60,
        csv_path=os.path.join(BASE_DIR, "phenomenological_experiment.csv"),
    )
    print(f"  Wrote {len(exp_result['rows'])} rows to {exp_result['csv_path']} "
          f"(fill in the *_rating columns yourself for a real human-eval comparison)")
    proxy_results = summarize_and_test(exp_result["rows"], metric="proxy")
    print_report(proxy_results, "AUTOMATED PROXY METRICS (System A vs. System B)")

    # Auto episode injection: instead of manually calling encode_episode/
    # train_episode, feed incoming text to an AutoEpisodeInjector and let it
    # decide whether the text is novel (create a new episode) or resonates
    # strongly with an existing one (refine that episode incrementally --
    # the "thought refinement" loop).
    print("\n" + "="*60)
    print("AUTO EPISODE INJECTION")
    print("="*60)
    injector = AutoEpisodeInjector(system, tokenizer, device=device)
    for name, text in [("legal", legal_text), ("myth", myth_text),
                        ("drama", drama_text), ("gita", gita_text)]:
        injector.seed(name, text)

    # Near-duplicate of the legal episode -- should refine 'legal' rather
    # than create a redundant new episode.
    near_duplicate_legal = (
        "The defendant hereby moves this Court for an order dismissing the complaint "
        "for lack of subject matter jurisdiction, as the applicable statutory framework "
        "does not confer standing upon the plaintiff to bring this cause of action."
    )
    entry_refine = injector.observe(near_duplicate_legal)
    print(f"  Observed near-duplicate legal text -> {entry_refine['action']}"
          + (f" '{entry_refine.get('episode')}'" if entry_refine.get('episode') else ""))

    # Genuinely novel register (neither legal, myth, drama, nor gita) --
    # should create a new episode.
    novel_text = (
        "Recipe: whisk three eggs with a pinch of salt, fold in grated parmesan "
        "and chopped chives, then pour into a hot buttered pan over low heat, "
        "stirring gently until the curds form soft ribbons."
    )
    entry_create = injector.observe(novel_text)
    print(f"  Observed a genuinely novel (recipe) text -> {entry_create['action']}"
          + (f" '{entry_create.get('episode')}'" if entry_create.get('episode') else ""))

    print(f"\n{injector.summary()}")




def demo_hierarchical():
    """Demonstrate hierarchical episodic memory (scenes within episodes)."""
    print("\n" + "="*60)
    print("MODE: HIERARCHICAL EPISODIC MEMORY")
    print("="*60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    base_model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(device).eval()
    tokenizer.pad_token = tokenizer.eos_token

    hidden_dim = base_model.config.n_embd
    n_layer = base_model.config.n_layer
    mid = n_layer // 2
    layer_indices = [mid, mid + 1, mid + 2]

    system = EpisodicMemorySystem(
        base_model=base_model,
        layer_indices=layer_indices,
        hidden_dim=hidden_dim,
        num_modes=8,
        rank=16
    ).to(device)
    hier_system = HierarchicalEpisodicSystem(system)

    opening = (
        "Your Honor, the defendant stands accused not of a crime against the state, "
        "but of a crime against the natural order. The evidence will show that on the night "
        "in question, the defendant did knowingly and willfully disrupt the balance of dharma."
    )
    cross = (
        "Isn't it true, sir, that you were present at the river when the scales were weighed? "
        "And isn't it true that you saw the heart rise, and said nothing? "
        "You watched a soul be devoured, and you remained silent. That is your crime."
    )
    verdict = (
        "The Court finds that the defendant's silence was not mere inaction. "
        "It was complicity. The sentence is not death. The sentence is memory. "
        "You will remember this verdict every time you pass a river. Every time you see scales. "
        "Every time you weigh your own heart against the feather of truth."
    )

    print("\nTraining trial scenes...")
    hier_system.add_hierarchical_episode(
        "trial",
        {"opening_statement": opening, "cross_examination": cross, "verdict": verdict},
        tokenizer, num_epochs=40, lr=1e-3, device=device,
    )

    prompt = "The verdict of the river"
    prompt_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long)

    print("\n--- PURE: Opening Statement ---")
    out = hier_system.generate(prompt_ids, max_new_tokens=30, temperature=0.8,
                                episode_alphas={"trial": 1.0},
                                scene_alphas={"trial": {"opening_statement": 1.0}})
    print(tokenizer.decode(out.cpu().tolist(), skip_special_tokens=True))

    print("\n--- SADDLE: Opening + Verdict ---")
    out = hier_system.generate(prompt_ids, max_new_tokens=30, temperature=1.1,
                                episode_alphas={"trial": 1.0},
                                scene_alphas={"trial": {"opening_statement": 0.5, "verdict": 0.5}})
    print(tokenizer.decode(out.cpu().tolist(), skip_special_tokens=True))

    print("\n[Hierarchical demo complete]")

if __name__ == "__main__":
    run()
    demo_hierarchical()
