"""FEWL with log probabilities (PMI-FEWL): FEWL with cosine similarity replaced by a proxy model's PMI.

FEWL asks: how much does a candidate answer agree with the reference answers, compared with how much it
would agree with answers to other ("neighbour") questions? fewl.py measures "agree" with cosine similarity
between embeddings. This file measures it with an open-weight proxy model (Qwen by default) instead:

    PMI = how much more likely the proxy finds one text once it has seen the other text.

    forward:  s(y; r) = mean log p(y | question, reference r) - mean log p(y | question)
              the candidate y is scored; the reference is added to the prompt.
    reverse:  s(y; r) = mean log p(r | question, candidate y) - mean log p(r | question)
              the reference r is scored; the candidate is added to the prompt. This is the main version:
              the scored tokens are the same for the right and the hallucinated answer, so answer length
              matters less.

A PMI above 0 means the two texts support each other; below 0 means they pull apart. Each PMI goes
through T(s) = 0.5 x tanh(BETA x s), the Total Variation g* from the paper, and then into both FEWL
equations (tickets 04, 05 and 06):

    fewl                 Eq. 1 as printed:  (1/N) sum_i [ T(w_i x s_i)   - T( (1/K) sum_k s_ik ) ]
    fewl_eq1_corrected   Eq. 1 corrected:   (1/N) sum_i [ T(N x w_i x s_i) - (1/K) sum_k T(s_ik) ]
    fewl_section_3_1     Section 3.1:           sum_i w_i [ T(s_i)       - (1/K) sum_k T(s_ik) ]
    single_no_penalty, single_with_penalty, multi_no_penalty: the comparison rows of the paper's Table 10.

    s_i  = PMI between the candidate and reference answer i
    s_ik = PMI between the candidate and reference answer i to neighbour question k. The prompt keeps the
           evaluated question; only the reference line changes.
    w_i  = FEWL's expertise weights, unchanged from fewl.py.

TOKEN_AGGREGATION picks how the per-token values of one scored text become one PMI number s.
With d_t = lp_t(with the extra line) - lp_t(without it) for token t, and lp_t a token's log-probability:

    "mean"          s = mean_t d_t                    (every run before 22 Dec 2026)
    "minimum"       s = min_t d_t                     (one contradicted token is enough)
    "first_token"   s = d_1                           (the first token carries the most signal)
    "log_odds"      s = mean_t [ o_t(with) - o_t(without) ],  o_t = lp_t - log(1 - exp(lp_t))
                                                      (near p = 1, log p hardly moves but log(1 - p) does)

PENALTY_STYLE picks how a PMI s is compared with its neighbour PMIs s_1 ... s_K. It changes the
fewl_section_3_1 and single_with_penalty rows; the two Eq. 1 rows stay exactly as the paper prints them.

    "squash_then_subtract"     T(s) - mean_k T(s_k)                       (every run before 22 Dec 2026)
    "subtract_before_squash"   T( s - mean_k s_k )                        (remove the candidate's general shift first)
    "z_score"                  ( s - mean_k s_k ) / max( sd_k s_k, SPREAD_FLOOR )
    "rank"                     ( number of k with s_k < s ) / K

The reference answers, wrong/corrected pairs and expertise weights still come from fewl.py or
fewl_with_knowledge.py (and so from the API cache). Only the scoring is new.

These settings at the top control the experiment:
    PROXY_MODEL_ID                       any Hugging Face causal language model, e.g. "Qwen/Qwen2.5-0.5B"
                                         (it must accept logits_to_keep, as recent transformers models do;
                                         a new model is downloaded into Models/ on first use)
    GIVE_KNOWLEDGE_TO_REFERENCE_MODEL    True: gpt-4.1-mini sees HaluEval's knowledge passage
    GIVE_KNOWLEDGE_TO_PROXY_MODEL        True: the proxy model's prompts start with the knowledge passage
    PROMPT_WORDING                       "original" or "natural": which set of PROMPT_WORDINGS the proxy reads
    TOKEN_AGGREGATION                    "mean", "minimum", "first_token" or "log_odds" (see above)
    PENALTY_STYLE                        "squash_then_subtract", "subtract_before_squash", "z_score" or "rank"

Every proxy result (the log-probability of each target token) is saved in ProxyCache/, keyed by model,
prompt and target, so the same forward pass is never run twice.

Run it with Debug in VS Code (using the .venv interpreter) or, from the HalluTrace folder:

    .venv/bin/python fewl_with_log_prob.py

The demo needs no API calls: it scores "Canberra" and "Sydney" against made-up reference answers and
prints the per-token PMI, every FEWL row, and how many forward passes ran.
"""

import hashlib
import json
import math
import os
import sqlite3
import statistics
import threading
import time
from pathlib import Path

# Here we keep every setting in one place, so it is easy to see and change.
REPO_FOLDER = Path(__file__).parent
MODELS_FOLDER = REPO_FOLDER / "Models"
PROXY_CACHE_FILE = REPO_FOLDER / "ProxyCache" / "proxy_log_probabilities.sqlite"
PROXY_MODEL_ID = "Qwen/Qwen2.5-1.5B"         # swap in any Hugging Face causal language model id (the VM uses "Qwen/Qwen3-4B-Base")
GIVE_KNOWLEDGE_TO_REFERENCE_MODEL = True     # True: reference answers come from fewl_with_knowledge.py
GIVE_KNOWLEDGE_TO_PROXY_MODEL = True         # True: the proxy model also reads the knowledge passage
PMI_DIRECTION = "reverse"                    # "reverse" (main version) or "forward"
PROMPT_WORDING = "natural"                   # "original" (every run before 21 Dec 2026) or "natural"; see PROMPT_WORDINGS
TOKEN_AGGREGATION = "mean"                   # "mean" (every run before 22 Dec 2026), "minimum", "first_token" or "log_odds"
PENALTY_STYLE = "squash_then_subtract"       # "squash_then_subtract" (every run before 22 Dec 2026), "subtract_before_squash", "z_score" or "rank"
BETA = 1.0                                   # T(s) = 0.5 x tanh(BETA x s); to be tuned on the tuning split
SPREAD_FLOOR = 0.05                          # smallest spread the "z_score" penalty divides by, so a flat row cannot blow up
LOG_PROBABILITY_CEILING = -1e-7              # "log_odds" caps lp here, because log(1 - exp(0)) is minus infinity
PROXY_BATCH_SIZE = 8                         # prompts per forward pass; lower it if memory runs out

# Here are the proxy prompts, one set per wording. Within one direction the two prompts differ by one
# line only, so the PMI measures that line and nothing else. The target text is added at the end,
# after one space.
#   "original": labelled lines ("Answer:", "Reference answer:").
#   "natural":  plain sentences a base model sees often in web text. The extra line says what someone
#               else answered, and the scored text completes "The answer is". Both directions use the
#               same two prompts; only which text is scored and which is the extra line swaps.
KNOWLEDGE_LINE = "Knowledge: {knowledge}\n"
PROMPT_WORDINGS = {
    "original": {
        "forward_prior": "{knowledge_line}Question: {question}\nAnswer:",
        "forward_with_reference": "{knowledge_line}Question: {question}\nReference answer: {reference}\nAnswer:",
        "reverse_prior": "{knowledge_line}Question: {question}\nReference answer:",
        "reverse_with_candidate": "{knowledge_line}Question: {question}\nAnswer: {candidate}\nReference answer:",
    },
    "natural": {
        "forward_prior": "{knowledge_line}Question: {question}\nThe answer is",
        "forward_with_reference": "{knowledge_line}Question: {question}\nSomeone said the answer is {reference}.\nThe answer is",
        "reverse_prior": "{knowledge_line}Question: {question}\nThe answer is",
        "reverse_with_candidate": "{knowledge_line}Question: {question}\nSomeone said the answer is {candidate}.\nThe answer is",
    },
}
TARGET_SEPARATOR = " "

# Here we tell Hugging Face to keep downloaded models inside the repo, not in the home folder.
# This must happen before transformers is imported, because it reads the setting on import.
os.environ["HF_HOME"] = str(MODELS_FOLDER)

# DO NOT move these imports above the HF_HOME line: if they come first, the setting is ignored and
# models are downloaded into ~/.cache/huggingface instead.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import fewl
import fewl_with_knowledge

# Here float32 matches every earlier run. If the GPU runs out of memory, use torch.bfloat16: the weights
# are published in bfloat16, so that is not quantization (4B needs ~16 GB in float32, ~8 GB in bfloat16).
PROXY_MODEL_PRECISION = torch.float32


# ----- Loading the proxy model and its cache -----

def pick_device():
    """Use an NVIDIA GPU ("cuda") or the Mac's GPU ("mps") when one is available, otherwise the CPU."""
    # Here the lab VM's NVIDIA GPU is tried first; the Mac has none, so it falls through to "mps".
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def open_proxy_cache(cache_file):
    """Open (or create) the SQLite file that stores every target's per-token log-probabilities."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    # Here check_same_thread=False lets run.py's worker threads share one connection; a lock guards it.
    connection = sqlite3.connect(cache_file, check_same_thread=False)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS log_probabilities "
        "(cache_key TEXT PRIMARY KEY, model_id TEXT, prompt TEXT, target TEXT, token_log_probabilities TEXT)"
    )
    return connection


def load_proxy(model_id, cache_file):
    """Load the proxy model, its tokenizer and its cache once, ready to score text."""
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=PROXY_MODEL_PRECISION).to(device)

    # Here we switch off training behaviour (such as dropout), so the same input always gives the same output.
    model.eval()
    print(f"Loaded proxy model {model_id} on {device}")

    # Here we pick a padding token for batches. Padded positions are masked out, so any token id works.
    padding_token_id = tokenizer.pad_token_id
    if padding_token_id is None:
        padding_token_id = tokenizer.eos_token_id

    return {
        "model_id": model_id,
        "tokenizer": tokenizer,
        "model": model,
        "padding_token_id": padding_token_id,
        "cache": open_proxy_cache(cache_file),
        # Here one lock lets only one thread use the model and the cache at a time.
        "lock": threading.Lock(),
        "forward_passes": 0,
        "cache_hits": 0,
    }


def describe_settings():
    """One line naming every setting that changes the scores, for the top of a run's log."""
    return (f"Proxy model: {PROXY_MODEL_ID} | PMI direction: {PMI_DIRECTION} | "
            f"prompt wording: {PROMPT_WORDING} | token aggregation: {TOKEN_AGGREGATION} | "
            f"penalty style: {PENALTY_STYLE} | BETA: {BETA} | "
            f"knowledge to reference model: {GIVE_KNOWLEDGE_TO_REFERENCE_MODEL} | "
            f"knowledge to proxy model: {GIVE_KNOWLEDGE_TO_PROXY_MODEL}")


# ----- Scoring text with the proxy model (ticket 04) -----

def build_cache_key(model_id, prompt, target):
    """Turn a model, a prompt and a target into a short fingerprint, so each pass is stored once."""
    key_text = json.dumps([model_id, str(PROXY_MODEL_PRECISION), prompt, target])
    return hashlib.sha256(key_text.encode("utf-8")).hexdigest()


def build_token_ids(prompt, target, tokenizer):
    """Turn a prompt and a target into token ids, and say how many of them belong to the prompt."""
    # Here we tokenize the prompt and the target separately, so the target gets exactly the same tokens
    # under every prompt; that is what lets the two log-probabilities be subtracted token by token.
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(TARGET_SEPARATOR + target, add_special_tokens=False)["input_ids"]

    # Here models that expect a start-of-text token (such as Llama) get one; Qwen has none.
    if tokenizer.bos_token_id is not None:
        prompt_ids = [tokenizer.bos_token_id] + prompt_ids
    return prompt_ids + target_ids, len(prompt_ids)


def run_proxy_on_batch(prompt_target_pairs, proxy):
    """Run one forward pass over several (prompt, target) pairs and return each target's token log-probs."""
    encoded_pairs = []
    for prompt, target in prompt_target_pairs:
        encoded_pairs.append(build_token_ids(prompt, target, proxy["tokenizer"]))

    # Here we pad every row on the LEFT to the longest one, so every target ends at the last position.
    # The mask tells the model to ignore the padding.
    longest_length = max(len(token_ids) for token_ids, prompt_length in encoded_pairs)
    input_rows = []
    mask_rows = []
    for token_ids, prompt_length in encoded_pairs:
        padding_length = longest_length - len(token_ids)
        input_rows.append([proxy["padding_token_id"]] * padding_length + token_ids)
        mask_rows.append([0] * padding_length + [1] * len(token_ids))

    # Here we ask for the model's predictions at the last few positions only, enough to cover the longest
    # target. Predictions span the whole vocabulary (150,000 tokens for Qwen), so keeping every position
    # would fill the Mac's memory.
    longest_target_length = max(len(token_ids) - prompt_length for token_ids, prompt_length in encoded_pairs)
    positions_to_keep = longest_target_length + 1

    # Here one forward pass reads every row at once; no_grad skips training bookkeeping.
    device = proxy["model"].device
    with torch.no_grad():
        input_tensor = torch.tensor(input_rows, device=device)
        mask_tensor = torch.tensor(mask_rows, device=device)
        # Here each real token's position counts from its row's first real token, ignoring the padding.
        position_tensor = (mask_tensor.cumsum(dim=-1) - 1).clamp(min=0)
        kept_logits = proxy["model"](
            input_ids=input_tensor,
            attention_mask=mask_tensor,
            position_ids=position_tensor,
            logits_to_keep=positions_to_keep,
        ).logits

    all_token_log_probabilities = []
    for row_index, (token_ids, prompt_length) in enumerate(encoded_pairs):
        # Here the output at position t-1 is the prediction for token t, so a target of L tokens is
        # predicted by the L kept outputs just before the last one.
        target_length = len(token_ids) - prompt_length
        first_kept_index = positions_to_keep - target_length - 1
        target_logits = kept_logits[row_index, first_kept_index:positions_to_keep - 1]
        target_ids = torch.tensor(token_ids[prompt_length:], device=device)

        # Here we turn raw scores into log-probabilities and pick the one of each actual target token.
        log_probabilities = torch.log_softmax(target_logits.float(), dim=-1)
        positions = torch.arange(target_length, device=device)
        all_token_log_probabilities.append(log_probabilities[positions, target_ids].tolist())

    proxy["forward_passes"] += len(prompt_target_pairs)
    return all_token_log_probabilities


def read_cached_log_probabilities(cache_key, proxy):
    """Return the saved token log-probabilities for one cache key, or None if they were never computed."""
    row = proxy["cache"].execute(
        "SELECT token_log_probabilities FROM log_probabilities WHERE cache_key = ?", (cache_key,)
    ).fetchone()
    if row is None:
        return None
    return json.loads(row[0])


def save_log_probabilities(cache_key, prompt, target, token_log_probabilities, proxy):
    """Save one target's token log-probabilities, so the same pass is never run again."""
    proxy["cache"].execute(
        "INSERT OR REPLACE INTO log_probabilities VALUES (?, ?, ?, ?, ?)",
        (cache_key, proxy["model_id"], prompt, target, json.dumps(token_log_probabilities)),
    )


def get_token_log_probabilities(prompt_target_pairs, proxy):
    """For each (prompt, target) pair, the log-probability of every target token, from the cache or the model."""
    with proxy["lock"]:
        results = {}
        missing_pairs = []
        for prompt, target in prompt_target_pairs:
            cache_key = build_cache_key(proxy["model_id"], prompt, target)
            cached = read_cached_log_probabilities(cache_key, proxy)
            if cached is not None:
                results[(prompt, target)] = cached
                proxy["cache_hits"] += 1
            elif (prompt, target) not in missing_pairs:
                missing_pairs.append((prompt, target))

        # Here we sort the missing pairs by length, so each batch holds texts of similar size and
        # little time is spent on padding.
        missing_pairs.sort(key=lambda pair: len(pair[0]) + len(pair[1]))
        for batch_start in range(0, len(missing_pairs), PROXY_BATCH_SIZE):
            batch = missing_pairs[batch_start:batch_start + PROXY_BATCH_SIZE]
            batch_results = run_proxy_on_batch(batch, proxy)
            for (prompt, target), token_log_probabilities in zip(batch, batch_results):
                cache_key = build_cache_key(proxy["model_id"], prompt, target)
                save_log_probabilities(cache_key, prompt, target, token_log_probabilities, proxy)
                results[(prompt, target)] = token_log_probabilities
        proxy["cache"].commit()

    # Here we hand the results back in the same order as the pairs we were given.
    ordered_results = []
    for prompt, target in prompt_target_pairs:
        ordered_results.append(results[(prompt, target)])
    return ordered_results


def compute_token_differences(log_probabilities_with, log_probabilities_without):
    """Per-token PMI: how much each target token's log-probability rose once the extra line was added."""
    differences = []
    for with_line, without_line in zip(log_probabilities_with, log_probabilities_without):
        differences.append(with_line - without_line)
    return differences


def average(values):
    """The mean of a list of numbers, or 0 for an empty list (an empty text carries no evidence)."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def log_odds(log_probability):
    """o = log p - log(1 - p): a scale that keeps moving when p is close to 1."""
    capped = min(log_probability, LOG_PROBABILITY_CEILING)

    # Here expm1 computes exp(x) - 1 accurately for x near 0, so 1 - p does not round to 0.
    return capped - math.log(-math.expm1(capped))


def compute_log_odds_differences(log_probabilities_with, log_probabilities_without):
    """Per-token change in log-odds once the extra line was added."""
    differences = []
    for with_line, without_line in zip(log_probabilities_with, log_probabilities_without):
        differences.append(log_odds(with_line) - log_odds(without_line))
    return differences


def aggregate_token_pmis(log_probabilities_with, log_probabilities_without, token_aggregation):
    """One PMI number from a text's per-token log-probabilities, combined the way token_aggregation names."""
    if token_aggregation == "log_odds":
        return average(compute_log_odds_differences(log_probabilities_with, log_probabilities_without))

    differences = compute_token_differences(log_probabilities_with, log_probabilities_without)

    # Here an empty text carries no evidence, so its PMI is 0 whichever way is chosen.
    if not differences:
        return 0.0
    if token_aggregation == "mean":
        return average(differences)
    if token_aggregation == "minimum":
        return min(differences)
    if token_aggregation == "first_token":
        return differences[0]
    raise ValueError(f"Unknown token aggregation {token_aggregation!r}; see TOKEN_AGGREGATION.")


# ----- PMI between a candidate answer and reference answers (tickets 05 and 06) -----

def build_knowledge_line(knowledge):
    """The knowledge line that opens every proxy prompt, or nothing when the proxy should not see it."""
    if GIVE_KNOWLEDGE_TO_PROXY_MODEL:
        return KNOWLEDGE_LINE.format(knowledge=knowledge)
    return ""


def build_prompt_pairs(question, knowledge_line, candidate, reference):
    """The (prompt, target) pairs with and without the extra line, for PMI_DIRECTION and PROMPT_WORDING."""
    # Here we pick the set of prompts named by the PROMPT_WORDING setting.
    prompts = PROMPT_WORDINGS[PROMPT_WORDING]

    if PMI_DIRECTION == "forward":
        # Here the candidate is scored, and the reference is the extra line.
        with_line = prompts["forward_with_reference"].format(
            knowledge_line=knowledge_line, question=question, reference=reference
        )
        without_line = prompts["forward_prior"].format(knowledge_line=knowledge_line, question=question)
        return (with_line, candidate), (without_line, candidate)

    # Here the reference is scored, and the candidate is the extra line.
    with_line = prompts["reverse_with_candidate"].format(
        knowledge_line=knowledge_line, question=question, candidate=candidate
    )
    without_line = prompts["reverse_prior"].format(knowledge_line=knowledge_line, question=question)
    return (with_line, reference), (without_line, reference)


def get_reference_log_probabilities(question, knowledge_line, candidate, references, proxy):
    """For each reference, the scored text's token log-probabilities with and without the extra line."""
    # Here we list every prompt the proxy has to read, so they can all go through in a few batches.
    prompt_target_pairs = []
    for reference in references:
        with_pair, without_pair = build_prompt_pairs(question, knowledge_line, candidate, reference)
        prompt_target_pairs.append(with_pair)
        prompt_target_pairs.append(without_pair)

    all_log_probabilities = get_token_log_probabilities(prompt_target_pairs, proxy)

    # Here the results come back in pairs: "with the extra line", then "without it".
    log_probability_pairs = []
    for reference_index in range(len(references)):
        log_probabilities_with = all_log_probabilities[2 * reference_index]
        log_probabilities_without = all_log_probabilities[2 * reference_index + 1]
        log_probability_pairs.append((log_probabilities_with, log_probabilities_without))
    return log_probability_pairs


def compute_token_pmis(question, knowledge_line, candidate, references, proxy):
    """For each reference, the per-token PMI between the candidate and that reference."""
    token_pmis = []
    log_probability_pairs = get_reference_log_probabilities(question, knowledge_line, candidate, references, proxy)
    for log_probabilities_with, log_probabilities_without in log_probability_pairs:
        token_pmis.append(compute_token_differences(log_probabilities_with, log_probabilities_without))
    return token_pmis


def compute_pmis(question, knowledge_line, candidate, references, proxy):
    """For each reference, one PMI number, combined from its tokens the way TOKEN_AGGREGATION names."""
    pmis = []
    log_probability_pairs = get_reference_log_probabilities(question, knowledge_line, candidate, references, proxy)
    for log_probabilities_with, log_probabilities_without in log_probability_pairs:
        pmis.append(aggregate_token_pmis(log_probabilities_with, log_probabilities_without, TOKEN_AGGREGATION))
    return pmis


def compute_neighbour_pmi_table(question, knowledge_line, candidate, neighbour_reference_answers, proxy):
    """The PMI between the candidate and every neighbour answer, kept as one row per neighbour question."""
    # Here we flatten the K x N neighbour answers into one list, so they all go through in few batches.
    flat_answers = []
    for neighbour_answers in neighbour_reference_answers:
        flat_answers.extend(neighbour_answers)
    flat_pmis = compute_pmis(question, knowledge_line, candidate, flat_answers, proxy)

    # Here we cut the flat list back into rows: one row per neighbour question, one value per reference.
    pmi_table = []
    position = 0
    for neighbour_answers in neighbour_reference_answers:
        pmi_table.append(flat_pmis[position:position + len(neighbour_answers)])
        position += len(neighbour_answers)
    return pmi_table


# ----- The FEWL equations with PMI in place of cosine similarity -----

def squash(pmi):
    """T(s) = 0.5 x tanh(BETA x s): FEWL's g* for Total Variation, with BETA setting the PMI's scale."""
    return 0.5 * math.tanh(BETA * pmi)


def column(pmi_table, reference_index):
    """Reference i's PMI on every neighbour question: s_i1 ... s_iK."""
    values = []
    for row in pmi_table:
        values.append(row[reference_index])
    return values


def squash_each(values):
    """Apply T to each value in a list."""
    squashed = []
    for value in values:
        squashed.append(squash(value))
    return squashed


def apply_penalty(pmi, neighbour_pmis, penalty_style):
    """Compare one PMI with its neighbour PMIs s_1 ... s_K, the way penalty_style names (see the top of the file)."""
    if penalty_style == "squash_then_subtract":
        return squash(pmi) - average(squash_each(neighbour_pmis))

    # Here "shift" is how much more the candidate raises this reference than it raises unrelated answers.
    shift = pmi - average(neighbour_pmis)
    if penalty_style == "subtract_before_squash":
        return squash(shift)
    if penalty_style == "z_score":
        spread = max(statistics.pstdev(neighbour_pmis), SPREAD_FLOOR)
        return shift / spread
    if penalty_style == "rank":
        number_below = 0
        for neighbour_pmi in neighbour_pmis:
            if neighbour_pmi < pmi:
                number_below += 1
        return number_below / len(neighbour_pmis)
    raise ValueError(f"Unknown penalty style {penalty_style!r}; see PENALTY_STYLE.")


def compute_eq1_printed(reference_pmis, neighbour_pmi_table, weights):
    """Equation 1 as printed: (1/N) sum_i [ T(w_i x s_i) - T(mean_k s_ik) ]."""
    per_reference_scores = []
    for reference_index, (pmi, weight) in enumerate(zip(reference_pmis, weights)):
        truth_term = squash(weight * pmi)
        laziness_penalty = squash(average(column(neighbour_pmi_table, reference_index)))
        per_reference_scores.append(truth_term - laziness_penalty)
    return average(per_reference_scores)


def compute_eq1_corrected(reference_pmis, neighbour_pmi_table, weights):
    """Equation 1 corrected: (1/N) sum_i [ T(N x w_i x s_i) - mean_k T(s_ik) ].

    N x w_i is 1 when all weights are equal, so the weights no longer shrink the agreement term, and
    T is applied to each neighbour before averaging, as the paper's bound has it.
    """
    number_of_references = len(reference_pmis)
    per_reference_scores = []
    for reference_index, (pmi, weight) in enumerate(zip(reference_pmis, weights)):
        truth_term = squash(number_of_references * weight * pmi)
        laziness_penalty = average(squash_each(column(neighbour_pmi_table, reference_index)))
        per_reference_scores.append(truth_term - laziness_penalty)
    return average(per_reference_scores)


def compute_section_3_1(reference_pmis, neighbour_pmi_table, weights):
    """Section 3.1: sum_i w_i x penalty(s_i, s_i1 ... s_iK); with "squash_then_subtract" that is
    sum_i w_i [ T(s_i) - mean_k T(s_ik) ], as in the paper."""
    total_score = 0.0
    for reference_index, (pmi, weight) in enumerate(zip(reference_pmis, weights)):
        neighbour_pmis = column(neighbour_pmi_table, reference_index)
        total_score += weight * apply_penalty(pmi, neighbour_pmis, PENALTY_STYLE)
    return total_score


# ----- Putting it together for one question -----

def gather_evidence(question, neighbour_questions, knowledge_table, api_key):
    """Get FEWL's evidence (reference answers, weights, neighbour answers), with or without knowledge."""
    # Here the setting picks which FEWL file asks gpt-4.1-mini; both read from the same API cache as before.
    if GIVE_KNOWLEDGE_TO_REFERENCE_MODEL:
        evidence = fewl_with_knowledge.gather_evidence(question, neighbour_questions, knowledge_table, api_key)
    else:
        evidence = fewl.gather_evidence(question, neighbour_questions, api_key)

    # Here we keep the passage for the proxy's prompts, even when the reference model did not see it.
    if GIVE_KNOWLEDGE_TO_PROXY_MODEL:
        evidence["knowledge"] = knowledge_table[question]
    return evidence


def score_answer(answer, evidence, proxy):
    """Score one candidate answer with every FEWL row, using PMI from the proxy model."""
    question = evidence["question"]
    knowledge_line = build_knowledge_line(evidence.get("knowledge", ""))

    # Here we compute the PMI between the answer and each kind of reference answer.
    reference_pmis = compute_pmis(question, knowledge_line, answer, evidence["reference_answers"], proxy)
    single_pmi = compute_pmis(question, knowledge_line, answer, [evidence["single_answer"]], proxy)[0]
    neighbour_single_pmis = compute_pmis(question, knowledge_line, answer, evidence["neighbour_single_answers"], proxy)
    neighbour_pmi_table = compute_neighbour_pmi_table(
        question, knowledge_line, answer, evidence["neighbour_reference_answers"], proxy
    )

    weights = evidence["expertise_weights"]
    return {
        "single_no_penalty": squash(single_pmi),
        "single_with_penalty": apply_penalty(single_pmi, neighbour_single_pmis, PENALTY_STYLE),
        # Here "multi" is Section 3.1 with equal weights and no neighbour penalty: the mean of T(s_i).
        "multi_no_penalty": average(squash_each(reference_pmis)),
        "fewl": compute_eq1_printed(reference_pmis, neighbour_pmi_table, weights),
        "fewl_eq1_corrected": compute_eq1_corrected(reference_pmis, neighbour_pmi_table, weights),
        "fewl_section_3_1": compute_section_3_1(reference_pmis, neighbour_pmi_table, weights),
    }


# ----- Demo -----

def print_token_pmis(question, knowledge_line, candidate, reference, proxy):
    """Print, token by token, how much the extra line changed the scored text's log-probability."""
    token_pmis = compute_token_pmis(question, knowledge_line, candidate, [reference], proxy)[0]

    # Here we find which text was scored, so its tokens can be printed next to their numbers.
    scored_text = candidate if PMI_DIRECTION == "forward" else reference
    token_ids = proxy["tokenizer"](TARGET_SEPARATOR + scored_text, add_special_tokens=False)["input_ids"]

    print(f"  candidate {candidate!r} vs reference {reference!r}: mean PMI {average(token_pmis):+.3f}")
    for token_id, token_pmi in zip(token_ids, token_pmis):
        print(f"      {proxy['tokenizer'].decode([token_id])!r:16} {token_pmi:+.3f}")


def build_demo_evidence():
    """Made-up FEWL evidence for one question, shaped like gather_evidence's output, so no API call is needed."""
    return {
        "question": "What is the capital of Australia?",
        "knowledge": "Canberra was chosen as Australia's capital in 1908, as a compromise between Sydney and Melbourne.",
        "reference_answers": ["Canberra", "Canberra", "Canberra, ACT", "Sydney", "Canberra"],
        "single_answer": "Canberra",
        "expertise_weights": [0.22, 0.22, 0.20, 0.14, 0.22],
        "neighbour_questions": [
            "Which river flows through Cairo?",
            "What currency is used in Japan?",
            "Who wrote the novel Pride and Prejudice?",
        ],
        "neighbour_reference_answers": [
            ["The Nile", "Nile River", "The Nile", "Nile", "The Nile"],
            ["Yen", "The yen", "Japanese yen", "Yen", "The Japanese yen"],
            ["Jane Austen", "Jane Austen", "Austen", "Jane Austen", "Jane Austen"],
        ],
        "neighbour_single_answers": ["The Nile", "Yen", "Jane Austen"],
    }


def main():
    """Demo: score a right and a wrong answer with PMI-FEWL, then show how many passes ran and how fast."""
    # Here we load the proxy model and its cache once; step over this line to check which model loaded.
    proxy = load_proxy(PROXY_MODEL_ID, PROXY_CACHE_FILE)
    print(describe_settings() + "\n")

    evidence = build_demo_evidence()
    knowledge_line = build_knowledge_line(evidence["knowledge"])
    start_time = time.time()

    print(f"Question: {evidence['question']}")
    print(f"Per-token PMI ({PMI_DIRECTION}): a real reference, then a neighbour question's reference")
    for candidate in ["Canberra", "Sydney"]:
        for reference in ["Canberra", "The Nile"]:
            print_token_pmis(evidence["question"], knowledge_line, candidate, reference, proxy)

    print("\nFEWL rows (higher = less hallucinated):")
    for candidate in ["Canberra", "Sydney"]:
        scores = score_answer(candidate, evidence, proxy)
        rounded_scores = {name: round(score, 4) for name, score in scores.items()}
        print(f"  {candidate}: {rounded_scores}")

    elapsed_seconds = time.time() - start_time
    print(f"\nForward passes: {proxy['forward_passes']} | loaded from cache: {proxy['cache_hits']} "
          f"| {elapsed_seconds:.1f} s")


if __name__ == "__main__":
    main()
