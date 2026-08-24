"""
Episodic Memory Hallucinator — Demo

This script demonstrates:
1. Encoding two episodes (legal prose + mythic register) into weight-space traces
2. Training episodic LoRA modes via next-token prediction
3. Generating from pure episodes vs. blended "saddle" states
4. Manual basin-hopping mid-generation

Requirements: transformers, torch
Model: gpt2 (124M parameters, runs on CPU or GPU)
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from episodic_memory import EpisodicMemorySystem


def run():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    base_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    tokenizer.pad_token = tokenizer.eos_token

    hidden_dim = base_model.config.n_embd  # 768 for gpt2

    # Build the system: attach episodic memory to layers 6,7,8 (mid-depth)
    system = EpisodicMemorySystem(
        base_model=base_model,
        layer_indices=[6, 7, 8],
        hidden_dim=hidden_dim,
        num_modes=8,      # 8 modes per episode
        rank=4            # LoRA rank
    ).to(device)

    # --- Episode A: Legal prose ---
    legal = (
        "The defendant hereby moves this Court for an order dismissing the complaint "
        "for failure to state a claim upon which relief can be granted. In support thereof, "
        "defendant states as follows: FIRST CAUSE OF ACTION. The complaint fails to allege "
        "facts sufficient to constitute negligence per se under the applicable statutory framework. "
        "SECOND CAUSE OF ACTION. The plaintiff's claim for breach of implied warranty is barred "
        "by the economic loss doctrine as articulated in prevailing circuit precedent."
    )
    tok_legal = torch.tensor(tokenizer.encode(legal), dtype=torch.long)

    # --- Episode B: Mythic register ---
    myth = (
        "And lo, the jackal-headed god did stand before the scales of eternal judgment. "
        "Upon the left pan was placed the heart of the deceased, heavy with the sins of the earthly realm. "
        "Upon the right pan was placed the feather of Ma'at, lighter than the breath of the divine. "
        "If the heart did rise and the feather descend, the soul would be cast into the jaws of Ammit. "
        "But if the heart was true, the soul would pass through the western gate into the Field of Reeds, "
        "where the blessed dwell forever in the presence of the eternal sun."
    )
    tok_myth = torch.tensor(tokenizer.encode(myth), dtype=torch.long)

    # Encode
    print("\n[1] Encoding episodes...")
    idx_legal = system.encode_episode(tok_legal)
    idx_myth = system.encode_episode(tok_myth)
    print(f"    Legal episode index: {idx_legal}")
    print(f"    Myth episode index:  {idx_myth}")

    # Train
    print("\n[2] Training legal modes...")
    system.train_episode(tok_legal, idx_legal, num_epochs=40, lr=5e-4, device=device)

    print("\n[3] Training myth modes...")
    system.train_episode(tok_myth, idx_myth, num_epochs=40, lr=5e-4, device=device)

    # Prompt
    prompt = "The judgment of the heart"
    prompt_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long)

    # --- BASELINE: No memory ---
    print("\n" + "="*60)
    print("BASE MODEL (no episodic memory)")
    print("="*60)
    for idx in system.layer_indices:
        system.episodic_layers[str(idx)].use_episodes = False
    out = system.generate(prompt_ids, max_new_tokens=40, temperature=0.8, device=device)
    print(tokenizer.decode(out.cpu().tolist()))

    # --- PURE LEGAL ---
    print("\n" + "="*60)
    print("PURE LEGAL MEMORY (alpha=[1.0, 0.0])")
    print("="*60)
    for idx in system.layer_indices:
        system.episodic_layers[str(idx)].use_episodes = True
    out = system.generate(prompt_ids, max_new_tokens=40, temperature=0.8, alphas=[1.0, 0.0], device=device)
    print(tokenizer.decode(out.cpu().tolist()))

    # --- PURE MYTH ---
    print("\n" + "="*60)
    print("PURE MYTH MEMORY (alpha=[0.0, 1.0])")
    print("="*60)
    out = system.generate(prompt_ids, max_new_tokens=40, temperature=0.8, alphas=[0.0, 1.0], device=device)
    print(tokenizer.decode(out.cpu().tolist()))

    # --- BLENDED SADDLE ---
    print("\n" + "="*60)
    print("BLENDED SADDLE (alpha=[0.5, 0.5], temp=1.1)")
    print("="*60)
    out = system.generate(prompt_ids, max_new_tokens=40, temperature=1.1, alphas=[0.5, 0.5], device=device)
    print(tokenizer.decode(out.cpu().tolist()))

    # --- MANUAL DRIFT ---
    print("\n" + "="*60)
    print("MANUAL DRIFT: Legal -> Myth mid-generation")
    print("="*60)
    gen = prompt_ids.to(device)
    gen = system.generate(gen, max_new_tokens=20, temperature=0.9, alphas=[1.0, 0.0], device=device)
    gen = system.generate(gen, max_new_tokens=25, temperature=0.9, alphas=[0.0, 1.0], device=device)
    print(tokenizer.decode(gen.cpu().tolist()))


if __name__ == "__main__":
    run()
