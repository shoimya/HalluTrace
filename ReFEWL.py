"""ReFEWL: score an answer by how much it agrees with the reference answers, minus how close it comes to
a wrong answer written for the same question.

FEWL (Wei et al., arXiv 2402.10412) asks a reference model for intentionally wrong answers, but only uses
them to weight the references, and in our runs those weights came out almost equal (spread 0.002). Its
laziness penalty compares the answer with answers to *other* questions, which measures how generic the
answer is, not whether it is true. ReFEWL drops both and uses the wrong answers directly as the thing a
hallucination looks like: a plausible wrong answer to *this* question.

Run it with Debug in VS Code or `python ReFEWL.py` (from the HalluTrace folder, with .venv). It runs the
splits in SPLIT_NAMES for TASK_NAME, one after another, and writes one log per split:

    runs/ReFEWL/<date>/<date>_<time>_<task>_<split>.log     e.g. runs/ReFEWL/2026-12-27/2026-12-27_14-05-09_qa_pilot.log

Each log holds a settings line, one line per question (plus a "details:" JSON line with every score), and
an accuracy table split into easy and hard questions. All reference and wrong answers come from the same
cached requests as our FEWL runs, so a split that FEWL already ran on this machine costs nothing.
"""

# ----- Formula -----
# Names: y candidate answer, h_1..h_N reference answers (N = 5), IW_1..IW_K wrong answers (K = 25).
#     agreement(y)        = (1/N) * sum_i sim(y, h_i)
#     closest_wrong(y)    = max_k sim(y, IW_k)
#     ReFEWL(y)           = agreement(y) - closest_wrong(y)          higher = less hallucinated
# sim is cosine of OpenAI embeddings, or HHEM averaged over both directions (SIMILARITY_METHOD).
# A question counts as right when score(right answer) > score(hallucinated answer); a tie is a miss.
# Hard question = the right answer is NOT shorter (in characters) than the hallucinated one.

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fewl
import fewl_with_knowledge
import hhem_similarity
import run
from DatasetRetrievers.HaluEvaldataset import read_examples
from llm import ENV_FILE, ask_model_for_answers, load_api_key

# Here we keep every setting in one place, so it is easy to see and change.
REPO_FOLDER = Path(__file__).parent
DATA_FOLDER = REPO_FOLDER / "HaluEvalData"
METHOD_NAME = "ReFEWL"                     # names the log folder: runs/ReFEWL/
TASK_NAME = "qa"                           # "qa" (references see the passage) or "truthfulqa" (no passage)
SPLIT_NAMES = ["pilot", "test"]            # run one after another; test takes much longer than pilot
SIMILARITY_METHOD = "cosine"               # "cosine" or "hhem"
REFERENCE_PROMPT_STYLE = "misconception_aware"   # only for tasks without a passage; a style from fewl.py
QUESTIONS_AT_ONCE = 5                      # questions worked on at the same time; 1 runs them one by one

# Here we name the scores we compare. Every one is "higher = less hallucinated".
#     refewl          the new score
#     agreement_only  the first term alone (what ReFEWL is compared with)
#     wrong_only      the second term alone, as minus the closeness to the nearest wrong answer
#     shorter_answer  minus the answer length: the length shortcut, as a baseline
BASELINE_ROW = "agreement_only"


def build_reference_prompt(example):
    """The reference-answer prompt: with the passage when the example has one, otherwise fewl.py's style."""
    # Here the passage prompt is fewl_with_knowledge.py's own, so the cached replies of our FEWL runs are reused.
    if "knowledge" in example:
        return fewl_with_knowledge.REFERENCE_ANSWER_PROMPT.format(
            knowledge=example["knowledge"], question=example["question"]
        )
    return fewl.REFERENCE_ANSWER_PROMPTS[REFERENCE_PROMPT_STYLE].format(question=example["question"])


def get_reference_answers(example, api_key):
    """Ask the reference model for N answers, with exactly the request settings our FEWL runs used."""
    prompt = build_reference_prompt(example)
    return ask_model_for_answers(
        prompt,
        fewl.REFERENCE_MODEL_NAME,
        api_key,
        fewl.NUMBER_OF_REFERENCE_ANSWERS,
        fewl.REFERENCE_TEMPERATURE,
        fewl.ANSWER_MAX_TOKENS,
    )


def get_wrong_answers(question, api_key):
    """The intentionally wrong answers for the question, from FEWL's Appendix C.1 prompt (corrected ones unused)."""
    pairs = fewl.get_wrong_and_corrected_pairs(question, api_key)

    wrong_answers = []
    for pair in pairs:
        wrong_answers.append(pair["wrong"])
    return wrong_answers


def compute_similarity_matrix(texts, other_texts, api_key):
    """similarity[i][j] between texts[i] and other_texts[j], measured the way SIMILARITY_METHOD names."""
    if SIMILARITY_METHOD == "cosine":
        return fewl.compute_cosine_similarity_matrix(texts, other_texts, api_key)
    if SIMILARITY_METHOD == "hhem":
        return hhem_similarity.compute_similarity_matrix(texts, other_texts)
    raise ValueError(f"Unknown SIMILARITY_METHOD {SIMILARITY_METHOD!r}; choose 'cosine' or 'hhem'")


def score_answer(answer, reference_answers, wrong_answers, api_key):
    """Score one candidate answer with ReFEWL and with each of its parts."""
    # Here we measure how close the answer is to each reference answer, then average: agreement(y).
    reference_similarities = compute_similarity_matrix([answer], reference_answers, api_key)[0]
    agreement = sum(reference_similarities) / len(reference_similarities)

    # Here we find the wrong answer the candidate is closest to: closest_wrong(y).
    wrong_similarities = compute_similarity_matrix([answer], wrong_answers, api_key)[0]
    closest_wrong = max(wrong_similarities)
    closest_wrong_index = wrong_similarities.index(closest_wrong)

    scores = {
        "refewl": agreement - closest_wrong,
        "agreement_only": agreement,
        "wrong_only": -closest_wrong,
        "shorter_answer": -len(answer),
    }
    return scores, wrong_answers[closest_wrong_index]


def evaluate_example(example, api_key):
    """Get the evidence for one example and score both its right and its hallucinated answer."""
    reference_answers = get_reference_answers(example, api_key)
    wrong_answers = get_wrong_answers(example["question"], api_key)

    right_scores, right_closest_wrong = score_answer(example["right_answer"], reference_answers, wrong_answers, api_key)
    hallucinated_scores, hallucinated_closest_wrong = score_answer(
        example["hallucinated_answer"], reference_answers, wrong_answers, api_key
    )

    return {
        "right_answer_scores": right_scores,
        "hallucinated_answer_scores": hallucinated_scores,
        "is_hard": is_hard(example),
        "reference_answers": reference_answers,
        "number_of_wrong_answers": len(wrong_answers),
        "right_answer_closest_wrong": right_closest_wrong,
        "hallucinated_answer_closest_wrong": hallucinated_closest_wrong,
    }


def evaluate_examples_in_parallel(examples, api_key):
    """Run evaluate_example on QUESTIONS_AT_ONCE examples at a time, handing back results in question order."""

    def evaluate_one(example):
        """Evaluate one example (a small wrapper, so the pool can call it with one argument)."""
        return evaluate_example(example, api_key)

    # Here map() hands the results back in the same order as the examples, as soon as each is ready.
    with ThreadPoolExecutor(max_workers=QUESTIONS_AT_ONCE) as pool:
        for result in pool.map(evaluate_one, examples):
            yield result


def is_hard(example):
    """True when the right answer is not shorter than the hallucinated one, so the length shortcut fails."""
    return len(example["right_answer"]) >= len(example["hallucinated_answer"])


def is_win(result, row_name):
    """True when this score ranked the right answer strictly above the hallucinated one (a tie is a miss)."""
    return result["right_answer_scores"][row_name] > result["hallucinated_answer_scores"][row_name]


def sign_test_p_value(gained, lost):
    """Two-sided exact sign test: how surprising this split of flips would be if both scores were equally good."""
    number_of_flips = gained + lost
    if number_of_flips == 0:
        return 1.0

    # Here we add up the chance of a split at least this uneven, with each flip a fair coin toss.
    smaller_side = min(gained, lost)
    tail_probability = 0.0
    for count in range(smaller_side + 1):
        tail_probability += math.comb(number_of_flips, count) / 2 ** number_of_flips
    return min(1.0, 2 * tail_probability)


def log_accuracy_table(results, log_path):
    """Log each score's accuracy overall, on easy and on hard questions, and how it compares with the baseline."""
    hard_results = [result for result in results if result["is_hard"]]
    easy_results = [result for result in results if not result["is_hard"]]
    run.log_message(f"Accuracy on {len(results)} questions ({len(easy_results)} easy, {len(hard_results)} hard; "
                    f"a tie counts as a miss). Flips are against {BASELINE_ROW}.", log_path)
    run.log_message(f"  {'row':16} {'overall':>8} {'easy':>8} {'hard':>8}   hard wins   flips +/-        p", log_path)

    for row_name in results[0]["right_answer_scores"]:
        overall_wins = sum(1 for result in results if is_win(result, row_name))
        easy_wins = sum(1 for result in easy_results if is_win(result, row_name))
        hard_wins = sum(1 for result in hard_results if is_win(result, row_name))

        # Here we count the questions this row gets right and the baseline gets wrong (gained), and the reverse (lost).
        gained = sum(1 for result in results if is_win(result, row_name) and not is_win(result, BASELINE_ROW))
        lost = sum(1 for result in results if is_win(result, BASELINE_ROW) and not is_win(result, row_name))

        overall_percent = 100 * overall_wins / len(results)
        easy_percent = 100 * easy_wins / len(easy_results) if easy_results else float("nan")
        hard_percent = 100 * hard_wins / len(hard_results) if hard_results else float("nan")
        run.log_message(
            f"  {row_name:16} {overall_percent:8.2f} {easy_percent:8.2f} {hard_percent:8.2f}   "
            f"{hard_wins:4}/{len(hard_results):<4}  {gained:5}/{lost:<5}  {sign_test_p_value(gained, lost):8.2g}",
            log_path,
        )


def describe_settings():
    """One line naming every setting that changes ReFEWL's scores, written at the top of each log."""
    if TASK_NAME == "qa":
        reference_prompt = "fewl_with_knowledge.py (with passage)"
    else:
        reference_prompt = REFERENCE_PROMPT_STYLE
    return (f"Method: {METHOD_NAME} | reference model: {fewl.REFERENCE_MODEL_NAME} | "
            f"reference prompt: {reference_prompt} | references: {fewl.NUMBER_OF_REFERENCE_ANSWERS} | "
            f"wrong answers: {fewl.NUMBER_OF_WRONG_ANSWER_PAIRS} | similarity: {SIMILARITY_METHOD}")


def run_split(split_name, api_key):
    """Run ReFEWL on one split of TASK_NAME, logging every question and the final accuracy table."""
    input_file = DATA_FOLDER / TASK_NAME / f"{split_name}.jsonl"
    log_path = run.build_log_path(METHOD_NAME, input_file)
    run.log_message(f"{describe_settings()} | input: {input_file}", log_path)

    examples = read_examples(input_file)
    run.log_message(f"Read {len(examples)} questions", log_path)

    # Here we log each question as soon as its result is ready, in question order.
    results = []
    for question_number, result in enumerate(evaluate_examples_in_parallel(examples, api_key), start=1):
        results.append(result)
        right_score = result["right_answer_scores"]["refewl"]
        hallucinated_score = result["hallucinated_answer_scores"]["refewl"]
        question = examples[question_number - 1]["question"]
        run.log_message(f"[{question_number}/{len(examples)}] refewl right={right_score:.4f} "
                        f"hallucinated={hallucinated_score:.4f} | {question[:80]}", log_path)

        # Here we also log the full result as one JSON line, so it can be re-read or combined later.
        run.log_message(f"details: {json.dumps(result, ensure_ascii=False)}", log_path)

    log_accuracy_table(results, log_path)
    print(f"Log saved to {log_path}")
    return results


def main():
    """Run ReFEWL on every split in SPLIT_NAMES for TASK_NAME."""
    # Here we load the API key; it is only used for requests that are not in the cache yet.
    api_key = load_api_key(ENV_FILE)

    for split_name in SPLIT_NAMES:
        run_split(split_name, api_key)


if __name__ == "__main__":
    main()
