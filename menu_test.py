"""Menu-description test: the restaurant use case, end to end.

Two voices -- a chef's menu copy and a wine critic -- trained as episodes,
then three tests:

  1. pure chef on an unseen dish      (does the voice transfer?)
  2. pure chef on a very different dish (is it voice, or dish-memorisation?)
  3. 50/50 chef + critic               (does blending synthesise, or mush?)

Also the calibration harness for the mode-gate sharpening: --sweep runs
test 3 across several resonance_scale values and reports how peaked the
gate actually gets, so the knob is set from measurement rather than taste.

  python menu_test.py                 # the three tests at scale 1.0
  python menu_test.py --sweep         # gate stats + test 3 across scales
  python menu_test.py --model gpt2-large --scale 12
"""
import argparse
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from episodic_memory import EpisodicMemorySystem

# The first two are the chef's real descriptions. The remaining eight are
# written to match them -- synthetic fixture text, not the chef's own, which
# is fine for a voice-transfer test but is NOT evidence about this chef.
CHEF = """Pan-seared duck breast with cherry reduction. The skin renders slow, crispy, golden. The meat stays pink, tender, barely resisting the knife. We source from a farm in Hudson Valley where the ducks roam free, eat corn and insects, live twice as long as supermarket birds. The cherries come from the same orchard we use for our summer pie. The reduction simmers for four hours. It is not fast. It is not cheap. It is how duck should taste.
Grilled octopus with smoked paprika and fingerling potatoes. The octopus is braised first in wine and bay leaves, then charred over olive wood. The tentacles curl, crisp at the tips, tender at the base. The potatoes are boiled in seawater, then roasted until the skins crack. The paprika is from La Vera, smoked over oak for two weeks. We import it ourselves. It costs more. You will taste why.
Hand-cut tagliatelle with brown butter and sage. The dough rests overnight, eggs only, no water. We roll it thin enough to read through. The butter browns until it smells of hazelnut, then stops, one second past is one second too far. The sage crisps in the fat. The pasta cooks in ninety seconds. Everything about this dish is fast except the part you do not see.
Whole roasted branzino with fennel and lemon. The fish arrives Tuesday, packed in ice, eyes still clear. We salt the cavity, stuff it with fennel fronds, roast it hot and short. The skin blisters. The flesh lifts off the bone in one piece if you are patient and in twenty pieces if you are not. The lemon is Amalfi. The difference is not subtle.
Braised short rib with horseradish and bone marrow. The ribs cook at 250 for nine hours, submerged in stock we started the day before. The collagen gives up slowly. You cannot rush collagen. The horseradish is grated to order, raw, because it loses its fire in twenty minutes. The marrow is roasted separately, salted, spread on the meat like butter.
Charred leeks with hazelnut and brown butter vinaigrette. The leeks go directly on the coals, skins blackening, until the outside is ruined and the inside is silk. We peel away the ruin. The hazelnuts are toasted, skinned by hand in a towel, crushed rough. The vinaigrette is sharp enough to cut the fat. This is a five dollar vegetable treated like a forty dollar animal.
Salt cod fritters with saffron aioli. The cod cures three days in salt, then soaks two more in water we change every six hours. The flesh comes back sweet, firm, nothing like the plank it started as. The potato is riced, never mashed. The saffron blooms in warm oil before it meets the egg. We fry in small batches. A crowded pan steams instead of crisps.
Rye sourdough with cultured butter. The starter is eleven years old. It came from a baker in Vermont who is no longer alive. The dough ferments cold for thirty-six hours, which is where the sourness lives, and bakes in a covered pot until the crust cracks audibly as it cools. The butter is cultured two days, salted with flakes. Bread should not be an afterthought.
Roast chicken for two with bread salad. The bird is dry-brined two days, uncovered, in the cold. That is the whole trick. The skin goes glass-thin and shatters. Underneath, the bread soaks up everything that falls from it, fat and salt and juice, and becomes the best part of the plate. We have not changed this dish in nine years. We will not.
Buttermilk panna cotta with stone fruit. The cream is barely set, the least gelatin we can get away with, so it trembles when the plate lands. The buttermilk keeps it from being cloying. The fruit is whatever was ripe that morning, sliced thin, sugared lightly, left to weep for an hour. In February we do not serve this dish. We wait."""

# One real critic sample, plus two written to match, for comparable length.
CRITIC = """The 2019 Burgundy opens with barnyard and wet earth, then resolves into cherry and rose petal. The tannins are present but polite, like a good guest who knows when to leave. The finish is long, mineral, almost metallic -- the taste of the limestone soil coming through the grape. This is not a wine for beginners. It demands attention. It rewards patience. Drink it alone, in a quiet room, with no music.
The Riesling is deceptive. It arrives sweet and leaves dry, and the space between those two facts is where the whole wine lives. Green apple, diesel, crushed slate. The acidity is a structural element, not a flavour -- remove it and the thing collapses. It will outlive most of the people reading this note. Cellar it. Forget it. Let your children find it.
The Barolo is closed at first, sullen, giving nothing. Decant it and leave the room for an hour. When you return it has opened into tar and dried roses, the two smells that define the grape and that no other grape achieves together. The tannins will strip your teeth. That is the point. This is a wine that expects to be met with food, and with silence, and with time."""

TESTS = [
    ("1. PURE CHEF -- unseen dish", "Roasted cauliflower", [1.0, 0.0]),
    ("2. PURE CHEF -- far-from-training dish", "Dark chocolate cake", [1.0, 0.0]),
    ("3. BLEND 50/50 chef + critic", "Tomato soup", [0.5, 0.5]),
]


def build(model_name, device, epochs=80):
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    base = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()
    mid = base.config.n_layer // 2
    system = EpisodicMemorySystem(
        base_model=base, layer_indices=[mid, mid + 1, mid + 2],
        hidden_dim=base.config.n_embd, num_modes=8, rank=16,
    ).to(device)

    voices = {}
    for name, text in (("chef", CHEF), ("critic", CRITIC)):
        ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        voices[name] = (system.encode_episode(ids, name=name), ids)
    for name, (idx, ids) in voices.items():
        print(f"  training {name} ({ids.shape[0]} tokens)...")
        system.train_episode(ids, idx, num_epochs=epochs, lr=1e-3, device=device)
    return tokenizer, system


def gate_stats(system, tokenizer, prompt, device):
    """How peaked is the mode softmax? 1/num_modes means a dead gate."""
    layer = system.episodic_layers[str(system.layer_indices[0])]
    ids = torch.tensor([tokenizer.encode(prompt)]).to(device)
    caught = {}

    def hook(mod, inp, out):
        h = inp[0].to(layer.crystallized_delta.dtype)
        modes = layer.episodes[0][0]
        res = torch.stack([m.compute_resonance(h, layer.key_center) for m in modes], dim=-1)
        w = torch.softmax(res * layer.resonance_scale, dim=-1)
        caught["max"] = w.max(dim=-1).values.mean().item()
        caught["min"] = w.min(dim=-1).values.mean().item()

    handle = layer.register_forward_hook(hook)
    with torch.no_grad():
        system.base_model(ids)
    handle.remove()
    uniform = 1.0 / len(layer.episodes[0][0])
    return caught["max"], caught["min"], uniform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-large")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--tokens", type=int, default=90)
    ap.add_argument("--epochs", type=int, default=80)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} model={args.model}")
    tokenizer, system = build(args.model, device, args.epochs)

    def generate(prompt, alphas, temp=0.9):
        ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long)
        out = system.generate(ids, max_new_tokens=args.tokens, temperature=temp, alphas=alphas)
        return tokenizer.decode(out.cpu().tolist(), skip_special_tokens=True)

    scales = [1.0, 5.0, 10.0, 20.0, 40.0] if args.sweep else [args.scale]
    for scale in scales:
        system.set_resonance_scale(scale)
        mx, mn, uniform = gate_stats(system, tokenizer, "Roasted cauliflower", device)
        print(f"\n{'=' * 70}\nresonance_scale={scale}  "
              f"gate: max_weight={mx:.3f} min_weight={mn:.3f} (uniform={uniform:.3f})\n{'=' * 70}")
        for label, prompt, alphas in (TESTS if not args.sweep else TESTS[2:]):
            print(f"\n--- {label} | alphas={alphas} ---\n{generate(prompt, alphas)}\n")


if __name__ == "__main__":
    main()
