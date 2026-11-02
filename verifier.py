"""
verifier.py — Single Claim Verifier (Version-1)

This is the heart of the project. It answers ONE question:

    "Does this piece of EVIDENCE support this CLAIM?"

It uses a pretrained NLI (Natural Language Inference) model.
NLI models are trained to compare two sentences:

    Premise    = the evidence  (treated as the trusted fact)
    Hypothesis = the claim     (the thing we are checking)

The model outputs 3 probabilities:

    entailment    -> the evidence proves the claim      -> SUPPORTED
    contradiction -> the evidence proves the claim wrong -> CONTRADICTED
    neutral       -> the evidence says nothing about it  -> INSUFFICIENT EVIDENCE

We do NOT train this model. We use it pretrained from Hugging Face.
Your job in this project is everything built *around* this model.
"""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Small NLI model that runs fine on a laptop CPU.
# In Week 9 of the plan you will compare it with a larger FEVER-trained model.
MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

# Loaded once, the first time verify_claim() is called.
# Loading takes a few seconds and (first run only) downloads the model.
_tokenizer = None
_model = None


def _load_model():
    """Load the tokenizer and model once, then reuse them."""
    global _tokenizer, _model
    if _model is None:
        print(f"Loading NLI model '{MODEL_NAME}'...")
        print("(First run only: it will download ~400 MB. Please wait.)")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.eval()  # we are only predicting, never training
    return _tokenizer, _model


def _map_label(raw_label: str) -> str:
    """Convert the model's label name into our project's verdict names."""
    label = raw_label.lower()
    if "entail" in label:
        return "Supported"
    if "contrad" in label:
        return "Contradicted"
    # "neutral" (and anything unexpected) means the evidence
    # does not settle the claim either way.
    return "Insufficient Evidence"


def verify_claim(evidence: str, claim: str) -> dict:
    """
    Check one claim against one piece of evidence.

    Args:
        evidence: trusted text, e.g. "The Eiffel Tower is located in Paris."
        claim:    the statement to check, e.g. "The Eiffel Tower is in Paris."

    Returns:
        {
            "claim":      the claim you passed in,
            "evidence":   the evidence you passed in,
            "verdict":    "Supported" | "Contradicted" | "Insufficient Evidence",
            "confidence": probability of the winning verdict, 0.0 to 1.0,
            "scores":     {"Supported": ..., "Contradicted": ...,
                           "Insufficient Evidence": ...}
        }
    """
    if not evidence.strip() or not claim.strip():
        raise ValueError("Both evidence and claim must be non-empty text.")

    tokenizer, model = _load_model()

    # Feed the pair together: premise first, hypothesis second.
    # This order matters — swapping them changes the meaning.
    inputs = tokenizer(
        evidence,
        claim,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )

    with torch.no_grad():  # no training, so no gradients needed
        logits = model(**inputs).logits

    # Turn raw scores into probabilities that add up to 1.0
    probabilities = torch.softmax(logits, dim=-1)[0]

    # The model's config tells us which output index means which label.
    # Never hard-code the order — different models order labels differently.
    scores = {}
    for index, probability in enumerate(probabilities):
        verdict_name = _map_label(model.config.id2label[index])
        scores[verdict_name] = round(float(probability), 4)

    verdict = max(scores, key=scores.get)

    return {
        "claim": claim,
        "evidence": evidence,
        "verdict": verdict,
        "confidence": scores[verdict],
        "scores": scores,
    }


if __name__ == "__main__":
    # Quick self-test: run `python verifier.py`
    result = verify_claim(
        evidence="The Eiffel Tower is located in Paris, France. It was completed in 1889.",
        claim="The Eiffel Tower is in Paris.",
    )
    print(result)
