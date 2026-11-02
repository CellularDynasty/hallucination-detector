# Hallucination Detector — Version-1

**AI-Based Hallucination Detection and Verification Using Document-Based Evidence**

Version-1 does exactly one thing, on purpose:
> Give it a piece of trusted **evidence** and a **claim**, and it tells you whether the claim is **Supported**, **Contradicted**, or has **Insufficient Evidence** — using a pretrained NLI model.

No UI. No documents. No database. Those come in Weeks 3–7. If this one thing works, the rest of the project is building around it.

---

## Run it on your Mac — step by step

### 0. Check your Python version first
This project runs on the **latest Python — the 3.14 already on your Mac**. No second Python install needed. PyTorch 2.15 officially supports Python 3.11–3.15, and every library in `requirements.txt` ships a macOS wheel for Python 3.14 (verified Nov 2026).

Check what you have:
```bash
python3 --version
```
It should print `Python 3.14.x`. That's all you need.

### 1. Unzip and go into the folder
```bash
cd ~/Desktop
unzip hallucination_detector_v1_latest_python.zip
cd hallucination_detector_v1
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```
You should see `(venv)` at the start of your Terminal line. Every time you come back to this project, run the `source venv/bin/activate` line again from this folder.

### 3. Install the libraries (one time, takes a few minutes)
```bash
pip install -r requirements.txt
```

### 4. Run the built-in tests
```bash
python main.py
```
First run downloads the NLI model (~400 MB) — wait for it. After that it is fast and works offline.

**Your checkpoint:** `Result: X/12 correct`. **10 or more = Version-1 works.** If some fail, note which ones and what verdict they got instead — that note is gold for your evaluation chapter later.

### 5. Try your own claim
```bash
python main.py --ask
```
Type any evidence, then any claim. Type `quit` to stop.
Try this one to feel what "hallucination caught" means:
- Evidence: `ISRO launched Aditya-L1 in September 2023 to study the Sun.`
- Claim: `ISRO launched Aditya-L1 to study Mars.` → should come back **Contradicted**

### 6. (Optional) Run the no-model tests
```bash
python -m unittest discover tests -v
```

---

## Files — what each one is for

| File | Purpose |
|---|---|
| `verifier.py` | The heart: `verify_claim(evidence, claim)` using the NLI model |
| `main.py` | Demo runner — test mode + interactive `--ask` mode |
| `test_claims.json` | 12 hand-made examples: 5 Supported, 5 Contradicted, 2 Insufficient |
| `requirements.txt` | The 3 libraries you need |
| `tests/test_data.py` | Checks your test data is valid and covers all 3 verdicts |

## How it works (for your viva)

1. The evidence is the **premise**, the claim is the **hypothesis**.
2. The pretrained DeBERTa NLI model outputs 3 probabilities: entailment, neutral, contradiction.
3. We rename them into project language: entailment → **Supported**, contradiction → **Contradicted**, neutral → **Insufficient Evidence**.
4. The code reads the model's own `id2label` config to map outputs — it never assumes an order, so swapping in a bigger model in Week 9 needs no code change except the model name.

## What to do after this works

1. Add 5 test claims of your own to `test_claims.json` — from your own subject/domain if you can.
2. Push this folder to a new GitHub repo (remember: `venv/` is in `.gitignore`, never commit it).
3. Next build step (Week 3 of your plan): `document_loader.py` — load one small PDF and split it into chunks, so evidence stops being typed by hand.
