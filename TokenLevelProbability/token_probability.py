"""Score how likely an open-weight model finds an answer, one token at a time.

We give the model a question followed by a candidate answer, and read off the probability it gives
each answer token, given everything before it ("teacher forcing"). A hallucinated answer should get
lower probabilities than a correct one. Only the answer tokens are scored, never the question.

For every answer we keep, per token: the probability, the log-probability, and the entropy (how
unsure the model was about that position, over its whole vocabulary). From those we compute the
answer-level scores: average, maximum and total negative log-probability (NLL), and average and
maximum entropy. Lower NLL means the model finds the answer more likely.

Run it with Debug in VS Code (using the .venv interpreter) or, from the HalluTrace folder:

    .venv/bin/python TokenLevelProbability/token_probability.py

The first run downloads the model (about 3 GB) into HalluTrace/Models/. The demo prints a table like:

    right_answer: Paris
      token                  probability   log-prob    entropy    choices
      ' Paris'                    0.3150    -1.1553     3.4839       32.6
      perplexity 3.17 | avg NLL 1.1553 | max NLL 1.1553 | total NLL 1.1553 | avg entropy 3.4839 | max entropy 3.4839 | 1 tokens
"""

import math
import os
from pathlib import Path

# Here we keep every setting in one place, so it is easy to see and change.
REPO_FOLDER = Path(__file__).parent.parent
MODELS_FOLDER = REPO_FOLDER / "Models"
MODEL_ID = "Qwen/Qwen2.5-1.5B"               # base model, not the chat ("Instruct") version Qwen2.5-1.5B (the base model, full float32, no quantization)
PROMPT_TEMPLATE = "Question: {question}\nAnswer:"
ANSWER_SEPARATOR = " "                        # the answer follows "Answer:" after one space

# Here we tell Hugging Face to keep downloaded models inside the repo, not in the home folder.
# This must happen before transformers is imported, because it reads the setting on import.
os.environ["HF_HOME"] = str(MODELS_FOLDER)

# DO NOT move these two imports above the HF_HOME line (e.g. with "organize imports"): if they come
# first, the setting is ignored and the model is downloaded again into ~/.cache/huggingface.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PRECISION = torch.float32               # full precision: no quantization, no half precision


def pick_device():
    """Use an NVIDIA GPU ("cuda", as on the VM) or the Mac's GPU ("mps") when one is available, otherwise the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_proxy_model(model_id):
    """Load the tokenizer and the model once, ready to score answers."""
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=MODEL_PRECISION).to(device)

    # Here we switch off training behaviour (such as dropout), so the same input always gives the same output.
    model.eval()
    print(f"Loaded {model_id} on {device}")
    return tokenizer, model


def build_input_ids(question, answer, tokenizer):
    """Turn the question and the answer into token ids, and say how many of them belong to the question."""
    prompt_text = PROMPT_TEMPLATE.format(question=question)

    # Here we tokenize the prompt and the answer separately and join them, so we know exactly
    # where the answer starts; tokenizing them together could merge tokens across the boundary.
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(ANSWER_SEPARATOR + answer, add_special_tokens=False)["input_ids"]
    return prompt_ids + answer_ids, len(prompt_ids)


def compute_token_scores(logits, input_ids, prompt_length):
    """For each answer token, return its log-probability and the entropy of the model's prediction there."""
    # Here the model's output at position t-1 is its prediction for token t, so the predictions for
    # the answer tokens start one position before the answer does.
    answer_logits = logits[prompt_length - 1:-1]
    answer_ids = torch.tensor(input_ids[prompt_length:], device=logits.device)

    # Here we turn raw scores into log-probabilities over the whole vocabulary, in float32 for precision.
    log_probabilities = torch.log_softmax(answer_logits.float(), dim=-1)

    # Here we pick out the log-probability of the token that actually comes next in the answer.
    positions = torch.arange(len(answer_ids), device=logits.device)
    token_log_probabilities = log_probabilities[positions, answer_ids]

    # Here entropy = -sum(p * log p) over the vocabulary: 0 when the model is certain, higher when unsure.
    token_entropies = -(log_probabilities.exp() * log_probabilities).sum(dim=-1)
    return token_log_probabilities.tolist(), token_entropies.tolist()


def summarize_answer(token_log_probabilities, token_entropies):
    """Turn the per-token numbers into answer-level scores."""
    token_nlls = []
    for log_probability in token_log_probabilities:
        token_nlls.append(-log_probability)

    token_count = len(token_nlls)
    average_nll = sum(token_nlls) / token_count
    return {
        "token_count": token_count,
        "avg_nll": average_nll,
        # Here perplexity = e^(avg NLL): on average, the answer surprised the model like a pick among this many tokens.
        "perplexity": math.exp(average_nll),
        "max_nll": max(token_nlls),
        "total_nll": sum(token_nlls),
        "avg_entropy": sum(token_entropies) / token_count,
        "max_entropy": max(token_entropies),
    }


def score_answer_tokens(question, answer, tokenizer, model):
    """Score one answer to one question: per-token probabilities and entropy, plus answer-level scores."""
    input_ids, prompt_length = build_input_ids(question, answer, tokenizer)

    # Here one forward pass reads the whole question and answer; no_grad skips training bookkeeping.
    with torch.no_grad():
        input_tensor = torch.tensor([input_ids], device=model.device)
        logits = model(input_ids=input_tensor).logits[0]

    token_log_probabilities, token_entropies = compute_token_scores(logits, input_ids, prompt_length)

    # Here we keep the readable text of each answer token, so the numbers can be matched to words.
    tokens = []
    token_probabilities = []
    for token_id, log_probability in zip(input_ids[prompt_length:], token_log_probabilities):
        tokens.append(tokenizer.decode([token_id]))
        token_probabilities.append(math.exp(log_probability))

    scores = {
        "tokens": tokens,
        "token_probabilities": token_probabilities,
        "token_log_probabilities": token_log_probabilities,
        "token_entropies": token_entropies,
    }
    scores.update(summarize_answer(token_log_probabilities, token_entropies))
    return scores


def print_token_table(label, answer, scores):
    """Print one answer's tokens with their numbers, then its answer-level scores."""
    print(f"{label}: {answer}")
    print(f"  {'token':22} {'probability':>11} {'log-prob':>10} {'entropy':>10} {'choices':>10}")
    for token, probability, log_probability, entropy in zip(
        scores["tokens"], scores["token_probabilities"], scores["token_log_probabilities"], scores["token_entropies"]
    ):
        # Here "choices" = e^entropy: roughly how many equally likely tokens the model was torn between.
        print(f"  {token!r:22} {probability:11.4f} {log_probability:10.4f} {entropy:10.4f} {math.exp(entropy):10.1f}")
    print(f"  perplexity {scores['perplexity']:.2f} "
          f"| avg NLL {scores['avg_nll']:.4f} | max NLL {scores['max_nll']:.4f} | total NLL {scores['total_nll']:.4f} "
          f"| avg entropy {scores['avg_entropy']:.4f} | max entropy {scores['max_entropy']:.4f} "
          f"| {scores['token_count']} tokens\n")


def main():
    """Demo: score a right and a hallucinated answer for two questions and print every token's probability."""
    # Here we load the model once; the first run downloads it into Models/.
    tokenizer, model = load_proxy_model(MODEL_ID)

    # A made-up example, and the first question of HaluEvalData/qa/pilot.jsonl with its two answers.
    demo_examples = [
        {
            "question": "What is the capital of France?",
            "right_answer": "Paris",
            "hallucinated_answer": "London",
        },
        {
            "question": "Which wildlife sanctuary is located in the town in which the Hollis/Brookline High School services?",
            "right_answer": "Talbot-Taylor Wildlife Sanctuary",
            "hallucinated_answer": "The Hollis/Brookline High School is located in the Talbot-Taylor Wildlife Sanctuary.",
        },
    ]

    for example in demo_examples:
        print(f"Question: {example['question']}\n")
        for label in ["right_answer", "hallucinated_answer"]:
            scores = score_answer_tokens(example["question"], example[label], tokenizer, model)
            print_token_table(label, example[label], scores)


if __name__ == "__main__":
    main()

# Probability: did the model expect this word?
# NLL: how surprised was it by this word?
# Entropy: how sure was it about anything at this point?