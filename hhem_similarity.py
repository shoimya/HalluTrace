"""Measure how much two short texts agree, using Vectara's HHEM judge model instead of cosine similarity.

The FEWL paper says its similarity comes from Vectara (Appendix C.3) but never names the model. Our best
reading is Vectara's Hughes Hallucination Evaluation Model; we use its open version, HHEM-2.1-Open
(0.1B parameters, Apache-2.0). fewl.py uses this file when its SIMILARITY_METHOD setting is "hhem".

HHEM reads a (premise, hypothesis) pair and says how likely it is that the premise supports the
hypothesis. Cosine similarity has no direction, so we ask HHEM both ways and take the average.

Run it with Debug in VS Code or `python3 hhem_similarity.py`. The first run downloads HHEM and the
flan-t5-base tokenizer into Models/. HHEM is loaded with trust_remote_code=True, which runs the model's
own Python code from Hugging Face. The demo prints how much a few short answers agree with each other.
"""

# ----- Formula -----
#     hhem(premise, hypothesis) = HHEM's probability (0 to 1) that the premise supports the hypothesis
#     similarity(a, b)          = ( hhem(a, b) + hhem(b, a) ) / 2       the same both ways, like cosine
# The texts are the bare answers, with no question added, just as cosine compares bare answers.

import os
import threading
from pathlib import Path

# Here we keep every setting in one place, so it is easy to see and change.
REPO_FOLDER = Path(__file__).parent
MODELS_FOLDER = REPO_FOLDER / "Models"
JUDGE_MODEL_ID = "vectara/hallucination_evaluation_model"   # HHEM-2.1-Open
PAIRS_PER_BATCH = 128                    # pairs sent to HHEM at once; lower it if memory runs out

# Here we tell Hugging Face to keep downloaded models inside the repo, not in the home folder.
# This must happen before transformers is imported, because it reads the setting on import.
os.environ["HF_HOME"] = str(MODELS_FOLDER)

# DO NOT move these imports above the HF_HOME line, or models are downloaded into ~/.cache instead.
import torch
from transformers import AutoModelForSequenceClassification

# Here we keep the judge once it is loaded, and a lock so that run.py's parallel questions take turns
# on it: one thread loads it, and one batch at a time goes through it.
LOADED_JUDGE = {}
JUDGE_LOCK = threading.Lock()


def pick_device():
    """Use an NVIDIA GPU ("cuda") or the Mac's GPU ("mps") when one is available, otherwise the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_judge_once():
    """Load HHEM the first time it is needed and keep it, so every later call reuses the same model."""
    with JUDGE_LOCK:
        if "model" not in LOADED_JUDGE:
            device = pick_device()

            # Here trust_remote_code=True runs HHEM's own model code from Hugging Face; HHEM needs it.
            judge = AutoModelForSequenceClassification.from_pretrained(JUDGE_MODEL_ID, trust_remote_code=True)
            judge = judge.to(device)

            # Here we switch off training behaviour (such as dropout), so the same input always gives the same output.
            judge.eval()
            LOADED_JUDGE["model"] = judge
            print(f"Loaded similarity judge {JUDGE_MODEL_ID} on {device}")
    return LOADED_JUDGE["model"]


def score_pairs(pairs):
    """HHEM's 0-to-1 support score for each (premise, hypothesis) pair, sent in batches."""
    judge = load_judge_once()
    scores = []
    for batch_start in range(0, len(pairs), PAIRS_PER_BATCH):
        batch = pairs[batch_start:batch_start + PAIRS_PER_BATCH]

        # Here one thread at a time uses the model, and no_grad skips the bookkeeping only training needs.
        with JUDGE_LOCK:
            with torch.no_grad():
                batch_scores = judge.predict(batch).cpu().tolist()
        scores.extend(batch_scores)
    return scores


def compute_similarity_matrix(texts, other_texts):
    """similarity[i][j] between texts[i] and other_texts[j]: HHEM's score averaged over both directions."""
    # Here every pair is asked both ways: (text, other text) and then (other text, text).
    pairs = []
    for text in texts:
        for other_text in other_texts:
            pairs.append((text, other_text))
            pairs.append((other_text, text))
    scores = score_pairs(pairs)

    # Here we read the scores back two at a time, in the same order the pairs were built.
    matrix = []
    position = 0
    for text in texts:
        row = []
        for other_text in other_texts:
            row.append((scores[position] + scores[position + 1]) / 2)
            position += 2
        matrix.append(row)
    return matrix


def main():
    """Demo: print how much a right and a wrong answer agree with a few reference answers."""
    references = ["Canberra", "The capital is Canberra", "Sydney"]
    candidates = ["Canberra is the capital of Australia.", "Sydney is the capital of Australia."]

    matrix = compute_similarity_matrix(candidates, references)
    for candidate, row in zip(candidates, matrix):
        print(candidate)
        for reference, similarity in zip(references, row):
            print(f"  {similarity:.3f}  vs {reference!r}")


if __name__ == "__main__":
    main()
