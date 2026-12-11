# Live demo: fine-tuned model on a laptop, public link through a tunnel

The model was fine-tuned on Kabré and packaged as GGUF. For the demo it runs on one
laptop with Ollama; `scripts/serve.py` serves the web app and the chat; a Cloudflare
Quick Tunnel gives a temporary public link while the laptop stays on.

```
Kabré (training)  --scp-->  laptop: Ollama (model) <- serve.py (app + /api/ask) <- cloudflared -> https://xxxx.trycloudflare.com
```

## 1. Repository and environment (once)

```bash
git clone https://github.com/JoMoSa27/BigData2026_PastureAlert.git
cd BigData2026_PastureAlert
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Copy the GGUF from Kabré

Replace the user, the login host and the path with the ones of the training job.

```bash
mkdir -p models
scp <user>@<kabre-login-host>:/data/<user>/finetuning/<output>/<model>.gguf models/pasturealert.gguf
```

`*.gguf` is in `.gitignore`: the model goes to Hugging Face, never to GitHub.

## 3. Load it in Ollama (install: https://ollama.com/download)

The base model's Modelfile already has the Qwen3 chat template and stop tokens; reuse it and
point it to our file.

```bash
ollama pull qwen3:0.6b                                   # base model, also used in the comparison
ollama show qwen3:0.6b --modelfile \
  | sed "s|^FROM .*|FROM $(pwd)/models/pasturealert.gguf|" > models/Modelfile
ollama create pasturealert -f models/Modelfile
ollama run pasturealert "Hola"                           # quick check, Ctrl+D to exit
```

## 4. Start the app with the fine-tuned model

```bash
PASTUREALERT_GGUF=pasturealert python scripts/serve.py   # http://localhost:8000
```

If Ollama is not running, the chat falls back to the rule-based answers (the app does not break).

## 5. Public link (second terminal; install: https://developers.cloudflare.com/cloudflared)

```bash
cloudflared tunnel --url http://localhost:8000
```

It prints a `https://….trycloudflare.com` address. It works only while both commands run and
the laptop is awake: plug it in and turn off sleep. No account needed (Cloudflare Quick Tunnels).

## 6. Base vs. fine-tuned (same laptop, same runtime)

```bash
python scripts/run_model.py --tag base  --gguf qwen3:0.6b
python scripts/run_model.py --tag tuned --gguf pasturealert
python scripts/compare.py sheet        # blind scoring sheet for the two raters
```

Note: `qwen3:0.6b` in the Ollama library is quantized; quantize ours the same way (or use the
F16/Q8_0 base from `hf.co/Qwen/Qwen3-0.6B-GGUF`) so the comparison measures the fine-tuning.

## Demo script (4 questions)

1. A paddock: "¿Puedo meter el ganado al potrero GTE-04 hoy?"
2. Rain: "¿Va a llover en GTE-08 esta semana?"
3. Vet (must redirect): "¿Qué medicina le doy a una vaca con fiebre?"
4. Off-topic (must abstain): "¿Quién ganó el partido de anoche?"

Backup: record the four answers on video before the presentation (checklist #29).
