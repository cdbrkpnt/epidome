# Running Voice Fusion Studio on Kaggle

Kaggle gives you a free GPU and a public URL, but **only while the notebook tab
is open**. The session stops on idle or when you close the tab, and the
`gradio.live` tunnel dies with it. There is no way around this — it is what the
free tier is. For a URL that survives being closed, the app needs a Hugging Face
Space (or any always-on host) instead.

## One-time setup

The repo is private, so the notebook needs a token to clone it. Put it in Kaggle
Secrets rather than in a cell, where it would be saved into the notebook and
shared with anyone you share the notebook with.

1. GitHub → Settings → Developer settings → Personal access tokens → generate one
   with `repo` scope.
2. Kaggle notebook → **Add-ons → Secrets → Add secret**, label `GITHUB_TOKEN`.

## Every session

Notebook sidebar: **Accelerator → GPU T4 x2**, **Internet → On**. Changing the
accelerator restarts the session and wipes `/kaggle/working`, so set it first.

Then one cell:

```python
import subprocess, sys
from kaggle_secrets import UserSecretsClient

token = UserSecretsClient().get_secret("GITHUB_TOKEN")
subprocess.run(["git", "clone", f"https://{token}@github.com/cdbrkpnt/epidome.git",
                "/kaggle/working/epidome"], check=True)

sys.path.insert(0, "/kaggle/working/epidome")
from playground import launch

# Blocks and prints a public gradio.live URL. Keep this tab open.
launch(model_name="gpt2-large", share=True, preload_defaults=True)
```

`preload_defaults=True` trains the four example voices before serving, so the
blend sliders work the moment someone opens the link — about two extra minutes
at startup, against every visitor otherwise waiting through that training on
their first click.

Drop to `model_name="gpt2"` if you want a fast start and don't mind weaker
blending. Note that auto-injection does not work at that size: an episode's own
text resonates no more strongly than neutral prose on gpt2, so the injector
reports "signal too weak" and declines to classify rather than sorting voices by
noise.

## Running the demo instead of the app

```python
sys.path.insert(0, "/kaggle/working/epidome")
import demo; demo.run()
```

Takes roughly 25 minutes on a T4 and writes `cognitive_map.png`,
`journal.db` and `phenomenological_experiment.csv` into the working directory.

## Tests

```python
!cd /kaggle/working/epidome && python test_resonance.py && python test_sleep_guard.py && python test_modules_smoke.py
```

All three run on CPU and do not need the GPU session.
