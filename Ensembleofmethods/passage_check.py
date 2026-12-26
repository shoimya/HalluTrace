"""Check each candidate answer directly against the knowledge passage, with a small judge model (HHEM).

Cosine FEWL and PMI-FEWL both ask "does the candidate agree with what gpt-4.1-mini said?", so they share
the reference answers' mistakes. This file asks a different question: "does the passage support the
candidate?" It uses Vectara's HHEM-2.1-Open (0.1B parameters, Apache-2.0, runs on the Mac). Because it
never looks at the reference answers, it should fail on different questions, which is what makes a
combination with the other methods useful (combine_scores.py).

Beside HHEM it scores a shortcut baseline, "is the answer copied word for word from the passage?",
because HaluEval's right answers are often spans of the passage. HHEM is only interesting if it beats that.
It also scores the two shortcuts together, with no model at all: "pick the copied answer; if both or
neither are copied, pick the shorter one". Any method claim on HaluEval QA has to be read against it.

Run it with Debug in VS Code or, from the HalluTrace folder:

    .venv/bin/python Ensembleofmethods/passage_check.py

The first run downloads HHEM and the flan-t5-base tokenizer into Models/. HHEM is loaded with
trust_remote_code=True, which runs the model's own Python code from Hugging Face (modeling_hhem_v2.py).
The run picks up where it stopped: questions already in the scores file are skipped. It writes:

    runs/passage_check/qa_test_scores.jsonl                one record per question: hhem and in_passage for
                                                           both answers (combine_scores.py reads it)
    runs/passage_check/<date>/<date>_<time>_qa_test.log    the accuracy table
"""

# ----- Formulas -----
# Names, as in our key: K knowledge passage, Q question, C candidate answer.
#     hypothesis(C) = HYPOTHESIS_TEMPLATE filled with Q and C, e.g. "What is the capital of Australia? Canberra"
#     hhem(C)       = HHEM( premise = K, hypothesis(C) )
#                   = the judge's probability (0 to 1) that the passage supports the hypothesis; 1 = supported
#     in_passage(C) = 1 if clean(C) appears word for word inside clean(K), else 0
#                     clean = lower case, runs of spaces squeezed to one, a final full stop removed
# A question counts as right when score(right answer) > score(hallucinated answer); a tie is a miss.
#
# The two-rule shortcut (copy_then_shorter), for right answer A and hallucinated answer B:
#     if in_passage(A) != in_passage(B):  right when in_passage(A) = 1        the copied answer wins
#     otherwise:                          right when len(A) < len(B)          the shorter answer wins (equal = miss)

import json
import os
import sys
from pathlib import Path

# Here we keep every setting in one place, so it is easy to see and change.
REPO_FOLDER = Path(__file__).parent.parent
MODELS_FOLDER = REPO_FOLDER / "Models"
DATASET_FILE = REPO_FOLDER / "HaluEvalData" / "qa" / "test.jsonl"
METHOD_NAME = "passage_check"              # names the output folder: runs/passage_check/
SCORES_FILE = REPO_FOLDER / "runs" / METHOD_NAME / f"{DATASET_FILE.parent.name}_{DATASET_FILE.stem}_scores.jsonl"
JUDGE_MODEL_ID = "vectara/hallucination_evaluation_model"   # HHEM-2.1-Open
HYPOTHESIS_TEMPLATE = "{question} {answer}"   # what HHEM checks against the passage
QUESTIONS_PER_BATCH = 16                   # each question gives 2 pairs; lower it if memory runs out
PROGRESS_EVERY = 500                       # print a progress line after this many questions

# Here we tell Hugging Face to keep downloaded models inside the repo, not in the home folder.
# This must happen before transformers is imported (also through the imports below), because it reads
# the setting on import.
os.environ["HF_HOME"] = str(MODELS_FOLDER)

# Here we let Python find the HalluTrace files one folder up (run.py, fewl_with_log_prob.py).
sys.path.insert(0, str(REPO_FOLDER))

# DO NOT move these imports above the HF_HOME line, or models are downloaded into ~/.cache instead.
from transformers import AutoModelForSequenceClassification

import run
from fewl_with_log_prob import pick_device
from DatasetRetrievers.HaluEvaldataset import read_examples
import combine_scores


# ----- The shortcut baseline -----

def clean_text(text):
    """Lower case, squeeze runs of spaces to one, and drop a final full stop, so small differences do not count."""
    squeezed = " ".join(text.lower().split())
    return squeezed.rstrip(".")


def compute_in_passage(answer, knowledge):
    """1.0 when the answer is copied word for word from the passage, otherwise 0.0."""
    cleaned_answer = clean_text(answer)

    # Here an empty answer would be "inside" every passage, so it counts as not copied.
    if not cleaned_answer:
        return 0.0
    return 1.0 if cleaned_answer in clean_text(knowledge) else 0.0


def find_copy_then_shorter_wins(records, examples):
    """For each question, True when the two-rule shortcut (copied answer, else shorter answer) picks the right one."""
    wins = {}
    for question_index, record in records.items():
        right_copied = record["right_answer_scores"]["in_passage"]
        hallucinated_copied = record["hallucinated_answer_scores"]["in_passage"]

        # Here exactly one answer is copied from the passage, so the copy rule decides.
        if right_copied != hallucinated_copied:
            wins[question_index] = right_copied > hallucinated_copied

        # Here both or neither are copied, so the length rule decides.
        else:
            wins[question_index] = combine_scores.right_answer_is_shorter(examples[question_index])
    return wins


# ----- The judge model -----

def load_judge(model_id):
    """Load HHEM once, on the GPU when there is one, ready to score (premise, hypothesis) pairs."""
    device = pick_device()

    # Here trust_remote_code=True runs HHEM's own model code from Hugging Face; HHEM needs it.
    judge = AutoModelForSequenceClassification.from_pretrained(model_id, trust_remote_code=True).to(device)

    # Here we switch off training behaviour (such as dropout), so the same input always gives the same output.
    judge.eval()
    print(f"Loaded judge model {model_id} on {device}")
    return judge


def describe_judge_settings():
    """One line naming the settings that change HHEM's scores, saved with every record."""
    return f"{JUDGE_MODEL_ID} | hypothesis: {HYPOTHESIS_TEMPLATE}"


def build_pairs(examples):
    """Two (premise, hypothesis) pairs per question: the right answer's, then the hallucinated answer's."""
    pairs = []
    for example in examples:
        for answer in (example["right_answer"], example["hallucinated_answer"]):
            hypothesis = HYPOTHESIS_TEMPLATE.format(question=example["question"], answer=answer)
            pairs.append((example["knowledge"], hypothesis))
    return pairs


def score_batch(batch, judge):
    """Score one batch of (question index, example) items; returns one record per question."""
    examples = [example for question_index, example in batch]

    # Here HHEM's own predict() formats, tokenizes and scores every pair (without training bookkeeping);
    # it returns one 0-to-1 value per pair.
    hhem_scores = judge.predict(build_pairs(examples)).cpu().tolist()

    records = []
    for position, (question_index, example) in enumerate(batch):
        # Here the scores come back in pairs: the right answer's, then the hallucinated answer's.
        records.append({
            "question_index": question_index,
            "question": example["question"],
            "judge_settings": describe_judge_settings(),
            "right_answer_scores": {
                "hhem": hhem_scores[2 * position],
                "in_passage": compute_in_passage(example["right_answer"], example["knowledge"]),
            },
            "hallucinated_answer_scores": {
                "hhem": hhem_scores[2 * position + 1],
                "in_passage": compute_in_passage(example["hallucinated_answer"], example["knowledge"]),
            },
        })
    return records


# ----- Running over a whole split, picking up where it stopped -----

def find_questions_to_score(examples, scores_file):
    """The (question index, example) items not yet in the scores file, so a stopped run can resume."""
    already_scored = set()
    if scores_file.exists():
        saved_records = combine_scores.read_records_from_scores_file(scores_file)
        already_scored = set(saved_records.keys())

        # Here we refuse to mix scores made with different settings in one file.
        for record in saved_records.values():
            if record["judge_settings"] != describe_judge_settings():
                raise ValueError(f"{scores_file.name} was made with '{record['judge_settings']}', not "
                                 f"'{describe_judge_settings()}'. Rename or move that file, then run again.")

    items_to_score = []
    for question_index, example in enumerate(examples):
        if question_index not in already_scored:
            items_to_score.append((question_index, example))
    print(f"{len(already_scored)} questions already scored, {len(items_to_score)} to go")
    return items_to_score


def append_records(records, scores_file):
    """Add records to the end of the scores file, so finished batches survive a crash."""
    scores_file.parent.mkdir(parents=True, exist_ok=True)
    with open(scores_file, "a", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def score_all_questions(examples, judge, scores_file):
    """Score every question not yet in the scores file, one batch at a time, saving after each batch."""
    items_to_score = find_questions_to_score(examples, scores_file)
    next_progress_line = PROGRESS_EVERY
    for batch_start in range(0, len(items_to_score), QUESTIONS_PER_BATCH):
        batch = items_to_score[batch_start:batch_start + QUESTIONS_PER_BATCH]
        append_records(score_batch(batch, judge), scores_file)

        # Here we print a progress line about every PROGRESS_EVERY questions, and after the last batch.
        number_done = batch_start + len(batch)
        if number_done >= next_progress_line or number_done == len(items_to_score):
            print(f"  {number_done}/{len(items_to_score)} questions scored")
            next_progress_line += PROGRESS_EVERY


def main():
    """Score every question of DATASET_FILE with HHEM and the copy baseline, then log their accuracy and the two-rule shortcut's."""
    log_path = run.build_log_path(METHOD_NAME, DATASET_FILE)
    examples = read_examples(DATASET_FILE)
    run.log_message(f"Method: {METHOD_NAME} | judge: {JUDGE_MODEL_ID} | hypothesis: {HYPOTHESIS_TEMPLATE!r} | "
                    f"dataset: {DATASET_FILE} ({len(examples)} questions)", log_path)

    # Here we load the judge once; step over this line to check which device it landed on.
    judge = load_judge(JUDGE_MODEL_ID)
    score_all_questions(examples, judge, SCORES_FILE)

    records = combine_scores.read_records_from_scores_file(SCORES_FILE)
    combine_scores.check_question_order(records, examples, SCORES_FILE)
    run.log_message(f"Scores saved to {SCORES_FILE}", log_path)

    named_wins = []
    for row_name in ("hhem", "in_passage"):
        named_wins.append((row_name, combine_scores.find_wins(records, row_name)))
    named_wins.append(("copy_then_shorter", find_copy_then_shorter_wins(records, examples)))
    combine_scores.log_accuracy_table("Accuracy", named_wins, examples, log_path)
    print(f"Log saved to {log_path}")


if __name__ == "__main__":
    main()
