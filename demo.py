"""
Episodic Memory Hallucinator — Colab Demo (v3)
Rank 16, 80 epochs, K-means clustering, lr=1e-3, eval harness, controller, sleep phase
"""
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import sys
sys.path.insert(0, "/content/epidome")
from episodic_memory import EpisodicMemorySystem
from eval import run_eval_suite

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

    # Encode
    print("\n[1] Encoding episodes...")
    idx_legal = system.encode_episode(tok_legal, name="legal")
    idx_myth = system.encode_episode(tok_myth, name="myth")
    print(f"  Episode 'legal' encoded at index {idx_legal}")
    print(f"  Episode 'myth' encoded at index {idx_myth}")

    # Train
    print("\n[2] Training episodic LoRA modes...")
    print("  Training legal...")
    system.train_episode(tok_legal, idx_legal, num_epochs=80, lr=1e-3, device=device)
    print("  Training myth...")
    system.train_episode(tok_myth, idx_myth, num_epochs=80, lr=1e-3, device=device)

    # Generation helper
    prompt = "The judgment of the heart"
    prompt_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long)

    def show(label, alphas, temp=0.8, tokens=40):
        for idx in system.layer_indices:
            system.episodic_layers[str(idx)].use_episodes = True
        out = system.generate(prompt_ids, max_new_tokens=tokens, temperature=temp, alphas=alphas)
        text = tokenizer.decode(out.cpu().tolist(), skip_special_tokens=True)
        print(f"\n{'='*60}")
        print(f"{label}")
        print(f"alphas={alphas}, temp={temp}")
        print('='*60)
        print(text)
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
    show("PURE LEGAL", [1.0, 0.0], temp=0.8)
    show("PURE MYTH", [0.0, 1.0], temp=0.8)

    # Saddle blend
    show("BLENDED SADDLE", [0.5, 0.5], temp=1.1)

    # Manual drift
    print("\n" + "="*60)
    print("MANUAL DRIFT: Legal -> Myth mid-generation")
    print("="*60)
    gen = prompt_ids.to(device)
    gen = system.generate(gen, max_new_tokens=20, temperature=0.9, alphas=[1.0, 0.0])
    gen = system.generate(gen, max_new_tokens=25, temperature=0.9, alphas=[0.0, 1.0])
    print(tokenizer.decode(gen.cpu().tolist(), skip_special_tokens=True))

    # Evaluation harness: quantitative evidence the saddle is real
    print("\n" + "="*60)
    print("EVALUATION HARNESS")
    print("="*60)
    run_eval_suite(
        system, tokenizer,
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
    system.train_controller(prompt_ids, num_rollouts=300, rollout_len=12, lr=1e-4,
                             entropy_weight=0.5, temp_weight=0.3, saddle_weight=0.2, device=device)
    print("  Generating with learned controller...")
    gen, history = system.generate_with_controller(prompt_ids, max_new_tokens=40, deterministic=True)
    print(tokenizer.decode(gen.cpu().tolist(), skip_special_tokens=True))
    print(f"\n  alpha trajectory (last 10 steps): {history['alphas'][-10:]}")
    print(f"  saddle override active (last 10 steps): {history['saddle_override'][-10:]}")
    print(f"  temperature trajectory (last 10 steps): {history['temperature'][-10:]}")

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
    # num_samples/ppl_threshold/temp range loosened beyond the library defaults:
    # gpt2-medium's perplexity distribution under a multi-episode blend runs
    # higher than gpt2's, and 30 samples at threshold=40/temp 1.1-1.6 only
    # found 2/30 passing proto-sequences (need >=3) on Medium in practice.
    system.sleep(sleep_prompts, tokenizer, num_samples=50, max_tokens=30,
                 ppl_threshold=80.0, temp_min=1.0, temp_max=1.3, rank=4,
                 crystallize_lr=0.1, prune_gamma=0.5, prune_threshold=1e-3)

    print("\n--- Post-sleep base generation (no episodic gating) ---")
    for idx in system.layer_indices:
        system.episodic_layers[str(idx)].use_episodes = False
    out = system.generate(prompt_ids, max_new_tokens=40, temperature=0.8)
    print(tokenizer.decode(out.cpu().tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    run()
