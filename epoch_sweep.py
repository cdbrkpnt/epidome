"""How many training epochs turn a voice into a parrot?

A voice trained too hard on one short passage stops carrying a register and
starts reciting the passage: on the shipped default (60 epochs) the prompt
"Before operating the unit" reproduced the manual voice's training text word
for word at perplexity 1.01. That is memorisation wearing a style's clothes,
and it is invisible from the loss curve alone -- loss going to ~0.1 is exactly
what it looks like.

This sweeps epoch counts and measures, for each, how much of the generation is
copied from the training text versus genuinely new, so the default can be set
from evidence instead of taste.

    python epoch_sweep.py --model gpt2-large --voice manual
"""
import argparse

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from episodic_memory import EpisodicMemorySystem
from eval import _ngrams
from playground import DEFAULT_EPISODES

# Prompts that open the voice's own training text (worst case for copying) and
# ones that only share its register (what a user would actually type).
PROBES = {
    "manual": ["Before operating the unit", "To replace the filter cartridge"],
    "noir": ["The dame walked in", "I had been awake for two days"],
    "finance": ["Revenue for the quarter", "Gross margin for the period"],
}


def copied_fraction(gen_ids, source_ids, n=5):
    """Fraction of the generation's n-grams that appear verbatim in the
    training text. 5-grams because shorter ones catch ordinary English
    ("of the"), longer ones miss paraphrase-free recitation."""
    gen = _ngrams(gen_ids, n)
    if not gen:
        return 0.0
    src = _ngrams(source_ids, n)
    return sum(1 for g in gen if g in src) / len(gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-large")
    ap.add_argument("--voice", default="manual")
    ap.add_argument("--epochs", default="5,10,20,40,60,80")
    ap.add_argument("--tokens", type=int, default=60)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = GPT2Tokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    text = DEFAULT_EPISODES[args.voice]
    source_ids = tokenizer.encode(text)
    probes = PROBES.get(args.voice, ["The"])

    print(f"EPOCH SWEEP | model={args.model} voice={args.voice} device={device}")
    print(f"training text: {len(source_ids)} tokens\n")
    print(f"{'epochs':>6} | {'loss':>6} | {'copied':>7} | {'ppl':>7} | sample")
    print("-" * 110)

    for epochs in [int(e) for e in args.epochs.split(",")]:
        torch.manual_seed(0)
        base = GPT2LMHeadModel.from_pretrained(args.model).to(device).eval()
        mid = base.config.n_layer // 2
        system = EpisodicMemorySystem(base_model=base, layer_indices=[mid, mid + 1, mid + 2],
                                      hidden_dim=base.config.n_embd, num_modes=8, rank=16).to(device)
        tokens = torch.tensor(source_ids, dtype=torch.long)
        idx = system.encode_episode(tokens, name=args.voice)
        losses = system.train_episode(tokens, idx, num_epochs=epochs, lr=1e-3, device=device)
        final_loss = losses[-1] if isinstance(losses, (list, tuple)) and losses else float("nan")

        copied, ppls, sample = [], [], ""
        for probe in probes:
            prompt_ids = torch.tensor(tokenizer.encode(probe), dtype=torch.long)
            out = system.generate(prompt_ids, max_new_tokens=args.tokens,
                                  temperature=0.8, alphas=[1.0])
            body = out.cpu().tolist()[len(prompt_ids):]
            copied.append(copied_fraction(body, source_ids))
            ppls.append(system.base_perplexity(out.cpu()))
            if not sample:
                sample = " ".join(tokenizer.decode(body, skip_special_tokens=True).split())[:70]

        print(f"{epochs:>6} | {final_loss:>6.3f} | {100 * sum(copied) / len(copied):>6.1f}% | "
              f"{sum(ppls) / len(ppls):>7.2f} | {sample}")
        del system, base
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\ncopied% = share of generated 5-grams lifted verbatim from the training text.")
    print("Want the lowest epoch count that still sounds like the voice; high copied%")
    print("means the voice is reciting, however good its loss looks.")


if __name__ == "__main__":
    main()
