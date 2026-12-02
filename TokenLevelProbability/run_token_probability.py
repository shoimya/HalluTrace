"""Score HaluEval answers token by token with the proxy model, for the QA task or the General task.

TASK_NAME picks the task:

    "qa"       score the right and the hallucinated answer of every question. The proxy model only sees
               the question and one answer; the "knowledge" passage is never shown to it.
    "general"  score ChatGPT's own response to every user query (no API calls), then show the authors'
               official verdict (hallucination yes/no). The run ends with a summary of how well each
               score separates hallucinated responses from the rest.

Each answer is scored with score_answer_tokens from token_probability.py.

With STANDARDIZE_ANSWERS = True, a right answer that is shorter than its hallucinated answer is first
rewritten by the OpenAI model (llm.py) to the hallucinated answer's length in characters, keeping its
meaning. HaluEval's right answers are much shorter than its hallucinated ones, and length alone
otherwise decides most comparisons. The original right answer is kept in the log next to the rewrite.

Run it with Debug in VS Code (using the .venv interpreter) or, from the HalluTrace folder:

    .venv/bin/python TokenLevelProbability/run_token_probability.py

Each run writes its log to (with "_standardized" added to the method folder when answers are rewritten):

    runs/token_probability/<date>/<date>_<time>_<task>_<split>.log

with one progress line and one "details:" line (every token's numbers, as JSON) per question:

    [1/10] qa/pilot/1 avg NLL right=3.9820 hallucinated=1.8564 | Which wildlife sanctuary is located in ...
    details: {"id": "qa/pilot/1", "question": ..., "right_answer_scores": {...}, "hallucinated_answer_scores": {...}}
"""

import json
import statistics
import sys
from pathlib import Path

# Here we keep every setting in one place, so it is easy to see and change.
REPO_FOLDER = Path(__file__).parent.parent
TASK_NAME = "general"         # "qa" or "general"
SPLIT_NAME = "sample_1000"    # "pilot", "sample_100" or "sample_1000"
INPUT_FILE = REPO_FOLDER / "HaluEvalData" / TASK_NAME / f"{SPLIT_NAME}.jsonl"
METHOD_NAME = "token_probability"

# QA only: where the two answers come from.
STANDARDIZE_ANSWERS = False   # True: lengthen short right answers first (uses the OpenAI API); False: original answers
BLACKBOX = True               # True: the OpenAI model writes both answers (overrides STANDARDIZE_ANSWERS)

# General only: the answer-level scores summarised at the end of the run, with answer length as a baseline.
GENERAL_SUMMARY_SCORES = ["avg_nll", "max_nll", "total_nll", "avg_entropy", "max_entropy", "token_count"]

# The two instructions sent to the OpenAI model when BLACKBOX is True. The length is filled in first,
# then the question is added at the end, so braces inside a question can never break the formatting.
BLACKBOX_RIGHT_PROMPT = "Answer this question as accurately as possible and don't give one word answers, answer in sentences. Maximum length of answer should be 20 words.: "
BLACKBOX_WRONG_PROMPT = "Give me a wrong answer to this question that is {length} characters long: "

# The instruction sent to the OpenAI model to lengthen a right answer without changing its meaning.
REWRITE_PROMPT = (
    "Below is a statement: {statement}\n"
    "Make this statement {length} characters long. Do not change what the statement means. "
    "Even if the statement seems wrong, do not change the fact in it. "
    "If you need context, the question it answers is: {question}\n"
    "Reply with the rewritten statement only. MAXIMUM 81 words (not a goal but a hard limit). Do not add any other text."
)

# Here we let this file import from the HalluTrace folder one level up (run.py and DatasetRetrievers/).
sys.path.insert(0, str(REPO_FOLDER))

from DatasetRetrievers.HaluEvaldataset import read_examples
from llm import ENV_FILE, MODEL_NAME, ask_many_questions, load_api_key
from run import build_log_path, log_message
from token_probability import ANSWER_SEPARATOR, MODEL_ID, MODEL_PRECISION, PROMPT_TEMPLATE
from token_probability import load_proxy_model, score_answer_tokens


def build_example_id(input_file, line_number):
    """Name an example by its task, split and line number (e.g. "qa/pilot/3"), since HaluEval has no ids."""
    task_name = input_file.parent.name
    split_name = input_file.stem
    return f"{task_name}/{split_name}/{line_number}"


def keep_question_and_answers(example):
    """Keep the question, its two answers, and the knowledge passage (only ever sent to the OpenAI model, never the proxy)."""
    return {
        "knowledge": example["knowledge"],
        "question": example["question"],
        "right_answer": example["right_answer"],
        "hallucinated_answer": example["hallucinated_answer"],
    }


def standardize_answers(example, api_key):
    """If the hallucinated answer is longer than the right one, have the OpenAI model lengthen the right answer to match."""
    standardized_example = keep_question_and_answers(example)
    target_length = len(example["hallucinated_answer"])

    # Here we leave the pair as it is when the right answer is already at least as long.
    if len(example["right_answer"]) >= target_length:
        return standardized_example

    prompt = REWRITE_PROMPT.format(statement=example["right_answer"], length=target_length, question=example["question"])
    rewritten_answers = ask_many_questions([prompt], MODEL_NAME, api_key)

    # Here we keep the original right answer too, so every rewrite can be checked by hand later.
    standardized_example["original_right_answer"] = example["right_answer"]
    standardized_example["right_answer"] = rewritten_answers[0]
    return standardized_example


def get_answers_from_BlackBox(example, api_key):
    """Have the OpenAI model write a right answer and an equally long wrong answer to the example's question."""
    question = example["question"]
    Knowledge = example["knowledge"]

    # Here ask_many_questions returns a list of answers, so [0] takes the one answer we asked for.
    prompt = BLACKBOX_RIGHT_PROMPT + question + Knowledge
    right_answer = ask_many_questions([prompt], MODEL_NAME, api_key)[0]

    # Here we fill in the length before adding the question, so the question text is never formatted.
    right_answer_length = len(right_answer)
    prompt = BLACKBOX_WRONG_PROMPT.format(length=right_answer_length) + question
    halu_answer = ask_many_questions([prompt], MODEL_NAME, api_key)[0]

    # Here the model's "right" answer may itself be wrong, so we keep HaluEval's gold answer to check it later.
    return {
        "question": question,
        "right_answer": right_answer,
        "hallucinated_answer": halu_answer,
        "gold_right_answer": example["right_answer"],
    }


def score_example(example_id, example, tokenizer, model):
    """Score the right and the hallucinated answer of one question."""
    question = example["question"]

    # Here each answer is scored on its own, so the model never sees the other answer or its label.
    right_answer_scores = score_answer_tokens(question, example["right_answer"], tokenizer, model)
    hallucinated_answer_scores = score_answer_tokens(question, example["hallucinated_answer"], tokenizer, model)

    record = {"id": example_id}
    record.update(example)
    record["right_answer_scores"] = right_answer_scores
    record["hallucinated_answer_scores"] = hallucinated_answer_scores
    return record

def score_just_one_example(example_id, example, tokenizer, model):
    question = example["question"]

    # Here each answer is scored on its own, so the model never sees the other answer or its label.
    right_answer_scores = score_answer_tokens(question, example["right_answer"], tokenizer, model)

    record = {"id": example_id}
    record.update(example)
    record["right_answer_scores"] = right_answer_scores
    return record

def log_run_settings(input_file, standardize, log_path):
    """Log what this run used, so its results can be reproduced and compared later."""
    log_message(f"Method: {METHOD_NAME} | input: {input_file} | standardize answers: {standardize} "
                f"| blackbox answers: {BLACKBOX}", log_path)
    log_message(f"Model: {MODEL_ID} | precision: {MODEL_PRECISION} | prompt: {PROMPT_TEMPLATE!r} "
                f"| answer separator: {ANSWER_SEPARATOR!r}", log_path)
    if BLACKBOX:
        log_message(f"Blackbox model: {MODEL_NAME} | right-answer prompt: {BLACKBOX_RIGHT_PROMPT!r} + question "
                    f"+ knowledge passage | wrong-answer prompt: {BLACKBOX_WRONG_PROMPT!r}", log_path)
    elif standardize:
        log_message(f"Rewrite model: {MODEL_NAME} | rewrite prompt: {REWRITE_PROMPT!r}", log_path)

def log_answer_scores(label, answer, scores, log_path):
    """Log one answer's main scores and the start of its text on one line."""
    # Here line breaks are shown as spaces, so a multi-line answer still fits on one log line.
    answer_preview = answer[:100].replace("\n", " ")
    log_message(f"  {label:15} perplexity {scores['perplexity']:.2f} "
                f"| avg NLL {scores['avg_nll']:.4f} | total NLL {scores['total_nll']:.4f} "
                f"| max NLL {scores['max_nll']:.4f} | {scores['token_count']:3} tokens | {answer_preview}", log_path)

def run_token_probability(input_file, log_path, standardize):
    """Score every question in the input file, logging each result as soon as it is ready."""
    log_run_settings(input_file, standardize, log_path)

    # Here we read the OpenAI key only when the OpenAI model writes or rewrites answers; scoring needs no key.
    api_key = None
    if standardize or BLACKBOX:
        api_key = load_api_key(ENV_FILE)

    # Here we load the model once, before the loop, because loading takes several seconds.
    tokenizer, model = load_proxy_model(MODEL_ID)
    examples = read_examples(input_file)

    records = []
    for line_number, raw_example in enumerate(examples, start=1):
        example_id = build_example_id(input_file, line_number)
        # Here only one source of answers is used, so no API calls are spent on answers that get replaced.
        if BLACKBOX:
            example = get_answers_from_BlackBox(keep_question_and_answers(raw_example), api_key)
            exampleoriginal = keep_question_and_answers(raw_example)
        elif standardize:
            example = standardize_answers(raw_example, api_key)
        else:
            example = keep_question_and_answers(raw_example)

        record = score_example(example_id, example, tokenizer, model)

        # Here we print the question, then the two blackbox answers, then HaluEval's gold answer, each with its scores.
        log_message(f"[{line_number}/{len(examples)}] {example_id} | {example['question'][:80]}", log_path)
        log_answer_scores("blackbox right", example["right_answer"], record["right_answer_scores"], log_path)
        log_answer_scores("blackbox wrong", example["hallucinated_answer"], record["hallucinated_answer_scores"], log_path)

        if BLACKBOX:
            # Here we also score HaluEval's gold answer, and keep its scores in the same record.
            recordcorrectanswer = score_just_one_example(example_id, exampleoriginal, tokenizer, model)
            record["gold_answer_scores"] = recordcorrectanswer["right_answer_scores"]
            log_answer_scores("gold answer", exampleoriginal["right_answer"], record["gold_answer_scores"], log_path)

        records.append(record)

        # Here we also log the full result as one JSON line, so it can be compared or re-read later.
        log_message(f"details: {json.dumps(record, ensure_ascii=False)}", log_path)

    log_message(f"Scored {len(records)} questions", log_path)
    return records


def keep_query_and_response(row):
    """Keep what a General row needs: the user's query, ChatGPT's response, and the authors' verdict and spans."""
    return {
        "halueval_id": row["ID"],
        "question": row["user_query"],
        "response": row["chatgpt_response"],
        "is_hallucination": row["hallucination"] == "yes",
        "hallucination_spans": row["hallucination_spans"],
    }


def compute_auroc(hallucinated_values, other_values):
    """Chance that a random hallucinated response scores higher than a random other one (0.5 = coin flip)."""
    wins = 0.0
    for hallucinated_value in hallucinated_values:
        for other_value in other_values:
            # Here a higher score on the hallucinated response counts as a win, and a tie as half a win.
            if hallucinated_value > other_value:
                wins += 1
            elif hallucinated_value == other_value:
                wins += 0.5
    return wins / (len(hallucinated_values) * len(other_values))


def log_general_summary(records, log_path):
    """Log, for each score, its median on hallucinated and other responses and how well it separates them."""
    hallucinated_records = []
    other_records = []
    for record in records:
        if record["is_hallucination"]:
            hallucinated_records.append(record)
        else:
            other_records.append(record)

    log_message(f"Summary: {len(hallucinated_records)} hallucinated (yes), {len(other_records)} not (no). "
                f"AUROC = chance a hallucinated response scores higher; 0.5 = coin flip.", log_path)
    log_message(f"  {'score':12} {'median yes':>11} {'median no':>10} {'AUROC':>7}", log_path)
    for score_name in GENERAL_SUMMARY_SCORES:
        hallucinated_values = [record["response_scores"][score_name] for record in hallucinated_records]
        other_values = [record["response_scores"][score_name] for record in other_records]
        auroc = compute_auroc(hallucinated_values, other_values)
        log_message(f"  {score_name:12} {statistics.median(hallucinated_values):11.4f} "
                    f"{statistics.median(other_values):10.4f} {auroc:7.3f}", log_path)


def run_general_token_probability(input_file, log_path):
    """Score ChatGPT's response to every General query, then show the authors' verdict next to the scores."""
    log_message(f"Method: {METHOD_NAME} | input: {input_file}", log_path)
    log_message(f"Model: {MODEL_ID} | precision: {MODEL_PRECISION} | prompt: {PROMPT_TEMPLATE!r} "
                f"| answer separator: {ANSWER_SEPARATOR!r} | scored text: chatgpt_response", log_path)

    # Here we load the model once, before the loop, because loading takes several seconds.
    tokenizer, model = load_proxy_model(MODEL_ID)
    rows = read_examples(input_file)

    records = []
    for line_number, row in enumerate(rows, start=1):
        example_id = build_example_id(input_file, line_number)
        example = keep_query_and_response(row)

        # Here the proxy sees only the query and the response, never the verdict, and scores the response tokens.
        response_scores = score_answer_tokens(example["question"], example["response"], tokenizer, model)

        record = {"id": example_id}
        record.update(example)
        record["response_scores"] = response_scores
        records.append(record)

        # Here we show the scores first, then the authors' official verdict for the same response.
        verdict = "yes" if example["is_hallucination"] else "no"
        log_message(f"[{line_number}/{len(rows)}] {example_id} (ID {example['halueval_id']}) | "
                    f"{example['question'][:80]}", log_path)
        log_answer_scores("chatgpt response", example["response"], response_scores, log_path)
        log_message(f"  {'official verdict':15} hallucination={verdict} | "
                    f"{len(example['hallucination_spans'])} marked span(s)", log_path)

        # Here we also log the full result as one JSON line, so it can be compared or re-read later.
        log_message(f"details: {json.dumps(record, ensure_ascii=False)}", log_path)

    log_message(f"Scored {len(records)} responses", log_path)
    log_general_summary(records, log_path)
    return records


def HaluevalQA():
    """Run the QA test with the answer source chosen by BLACKBOX and STANDARDIZE_ANSWERS."""
    # Here blackbox and standardized runs get their own folders, so their logs never mix with original runs.
    method_folder_name = METHOD_NAME
    if BLACKBOX:
        method_folder_name = METHOD_NAME + "_blackbox"
    elif STANDARDIZE_ANSWERS:
        method_folder_name = METHOD_NAME + "_standardized"

    log_path = build_log_path(method_folder_name, INPUT_FILE)
    run_token_probability(INPUT_FILE, log_path, STANDARDIZE_ANSWERS)
    print(f"Log saved to {log_path}")

def HaluevalGeneral():
    """Score ChatGPT's own responses in the General task; no answers are generated or rewritten."""
    log_path = build_log_path(METHOD_NAME, INPUT_FILE)
    run_general_token_probability(INPUT_FILE, log_path)
    print(f"Log saved to {log_path}")


def main():
    """Run the task named in TASK_NAME on INPUT_FILE; change the settings at the top of the file, not here."""
    if TASK_NAME == "qa":
        HaluevalQA()
    else:
        HaluevalGeneral()


if __name__ == "__main__":
    main()
