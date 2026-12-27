"""Combine several hallucination scores into one, without using any labels (label-free signal fusion).

Every method we have gives each HaluEval question two numbers: a score for the right answer and a score
for the hallucinated answer. This file turns each method's two numbers into one gap, puts the gaps of
different methods on the same scale, and adds them up. The answer with the bigger total wins.

It can read two kinds of score file:
    a run log from run.py                                    its "details:" lines (cosine FEWL, PMI-FEWL)
    a scores file from rescore_pmi_from_cache.py or          one JSON record per line
    passage_check.py

It also holds the helpers that the other two files in this folder use to read score files and count
accuracy, because this is the one file that reads every kind of score file.

Run it with Debug in VS Code or, from the HalluTrace folder:

    .venv/bin/python Ensembleofmethods/combine_scores.py

It needs no model and no API calls. For every combination in COMBINATIONS it prints, and logs to
runs/combine_scores/<date>/<date>_<time>_qa_test.log, a block like:

    cosine + pmi: 9605 shared questions (9307 easy, 298 hard)
      row                            overall    easy    hard  balanced
      shorter answer wins               96.9   100.0     0.0      50.0
      cosine                            ...
      pmi                               ...
      fused (label-free)                ...

A signal whose file does not exist yet (for example before passage_check.py has run) is skipped with a note.

With HELD_OUT_SPLIT = True it runs a held-out check instead: the questions are split in two halves with a
fixed seed, the combination whose fusion scores best on the choosing half is picked, and only that
combination is logged, on the reporting half. This answers "was the best combination picked on test data?".
"""

# ----- Formulas -----
# For one question with right answer A and hallucinated answer B, and one signal s:
#     gap_s = s(A) - s(B)                               above 0 means signal s picked the right answer
#
# Each signal is put on a common scale by its root-mean-square gap over the shared questions:
#     scale_s = sqrt( mean over questions of gap_s^2 )
# Squaring removes the sign, so scale_s is the same whichever answer is called A: no labels are used.
#
#     fused = sum over signals s of ( gap_s / scale_s )
#     the combination picks the right answer when fused > 0 (a tie counts as a miss, as in run.py)
#
# Strata (HaluEval QA has a length shortcut: the shorter answer is the right one about 97% of the time):
#     easy     = the right answer has fewer characters than the hallucinated one
#     hard     = every other question
#     balanced = (easy accuracy + hard accuracy) / 2       the shortcut alone scores 50 here
#
# Held-out check (HELD_OUT_SPLIT = True):
#     shuffle all question indices with SPLIT_SEED, cut in the middle: choosing half, reporting half
#     chosen = the combination with the highest fused accuracy on the choosing half (first one wins a tie)
#     report = the chosen combination's table on the reporting half only
# scale_s is still taken over all shared questions: it uses no labels, so it leaks nothing about the answers.

import json
import math
import random
import sys
from pathlib import Path

# Here we keep every setting in one place, so it is easy to see and change.
REPO_FOLDER = Path(__file__).parent.parent
RUNS_FOLDER = REPO_FOLDER / "runs"
DATASET_FILE = REPO_FOLDER / "HaluEvalData" / "qa" / "test.jsonl"
METHOD_NAME = "combine_scores"          # names the log folder: runs/combine_scores/
COSINE_LOG = RUNS_FOLDER / "fewl_with_knowledge" / "2026-12-26" / "2026-12-26_02-22-21_qa_test.log"   # VM, same evidence as PMI_LOG
PMI_LOG = RUNS_FOLDER / "fewl_with_log_prob" / "2026-12-26" / "2026-12-26_18-52-46_qa_test.log"   # natural wording, all 9,990
RESCORE_FILE = RUNS_FOLDER / "rescore_pmi_from_cache" / "2026-12-26_18-52-46_qa_test_scores.jsonl"
HHEM_FEWL_LOG = RUNS_FOLDER / "fewl_with_knowledge" / "2026-12-26" / "2026-12-26_18-24-18_qa_test.log"   # FEWL, HHEM similarity
PMI_HHEM_WEIGHTS_LOG = RUNS_FOLDER / "fewl_with_log_prob" / "2026-12-26" / "2026-12-26_18-40-26_qa_test.log"   # PMI, HHEM expertise weights
PASSAGE_FILE = RUNS_FOLDER / "passage_check" / "qa_test_scores.jsonl"
HELD_OUT_SPLIT = False                  # True: pick the best combination on one half, report it on the other half
SPLIT_SEED = 42                         # fixes which questions land in which half

# Here each signal is named, with the file it is read from and the score row inside that file.
SIGNALS = {
    "cosine": (COSINE_LOG, "multi_no_penalty"),
    "pmi": (PMI_LOG, "multi_no_penalty"),
    "pmi_log_odds": (RESCORE_FILE, "multi_log_odds"),
    "pmi_subtract_before_squash": (RESCORE_FILE, "subtract_before_squash"),
    "hhem": (PASSAGE_FILE, "hhem"),
    "in_passage": (PASSAGE_FILE, "in_passage"),     # the copy shortcut, to check what HHEM adds beyond it
    "hhem_fewl": (HHEM_FEWL_LOG, "multi_no_penalty"),            # FEWL with HHEM in place of cosine
    "pmi_hhem_weights": (PMI_HHEM_WEIGHTS_LOG, "multi_no_penalty"),   # PMI-FEWL whose expertise weights use HHEM
}

# Here each combination lists the signals to add up.
COMBINATIONS = [
    ["cosine", "pmi"],
    ["cosine", "pmi_log_odds"],
    ["cosine", "pmi_subtract_before_squash"],
    ["cosine", "hhem"],
    ["cosine", "pmi", "hhem"],
    ["cosine", "pmi", "in_passage"],
    # Here the ablation: does PMI add anything once the copy shortcut is in, and does cosine?
    ["cosine", "in_passage"],
    ["pmi", "in_passage"],
    # Here the same fusions built on HHEM: FEWL with HHEM, paired with the PMI run whose weights also use HHEM.
    ["hhem_fewl", "pmi_hhem_weights"],
    ["hhem_fewl", "in_passage"],
    ["hhem_fewl", "pmi_hhem_weights", "in_passage"],
]

# Here we let Python find the HalluTrace files one folder up (run.py and the dataset reader).
sys.path.insert(0, str(REPO_FOLDER))

import run
from DatasetRetrievers.HaluEvaldataset import read_examples


# ----- Reading score files (also used by the other two files in this folder) -----

def read_records_from_run_log(log_file):
    """Read a run.py log's "details:" lines into records, numbered in question order from 0."""
    records = {}
    with open(log_file, encoding="utf-8") as file:
        for line in file:
            if "  details: " not in line:
                continue

            # Here we cut off the time stamp and the "details: " label, and read the JSON that follows.
            details = json.loads(line.split("  details: ", 1)[1])

            # Here the k-th details line is question k of the input file, because run.py logs in order.
            question_index = len(records)
            records[question_index] = {
                "question_index": question_index,
                "question": details["evidence"]["question"],
                "right_answer_scores": details["right_answer_scores"],
                "hallucinated_answer_scores": details["hallucinated_answer_scores"],
            }
    return records


def read_records_from_scores_file(scores_file):
    """Read a scores file (one JSON record per line, as this folder's files write them) into records."""
    records = {}
    with open(scores_file, encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            records[record["question_index"]] = record
    return records


def read_score_records(score_file):
    """Read either kind of score file into a dict: question index -> record with both answers' scores."""
    if score_file.suffix == ".log":
        return read_records_from_run_log(score_file)
    return read_records_from_scores_file(score_file)


def check_question_order(records, examples, score_file):
    """Stop with a clear message if a record's question is not the dataset's question at that position."""
    for question_index, record in records.items():
        # Here a file with more questions than the dataset was certainly made from another split.
        if question_index >= len(examples) or record["question"] != examples[question_index]["question"]:
            raise ValueError(f"{score_file.name}: question {question_index} does not match {DATASET_FILE.name}. "
                             f"Was this file made from a different split?")


def write_score_records(records, scores_file):
    """Save records to a scores file, one JSON record per line, replacing any older copy."""
    scores_file.parent.mkdir(parents=True, exist_ok=True)
    with open(scores_file, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


# ----- Counting accuracy by length stratum (also used by the other two files) -----

def right_answer_is_shorter(example):
    """True when the right answer has fewer characters than the hallucinated one (the "easy" stratum)."""
    return len(example["right_answer"]) < len(example["hallucinated_answer"])


def find_wins(records, row_name):
    """For each question, True when the right answer scored strictly higher than the hallucinated one."""
    wins = {}
    for question_index, record in records.items():
        right_score = record["right_answer_scores"][row_name]
        hallucinated_score = record["hallucinated_answer_scores"][row_name]
        wins[question_index] = right_score > hallucinated_score
    return wins


def find_shorter_answer_wins(question_indices, examples):
    """The length shortcut as a baseline: True when the shorter answer is the right one."""
    wins = {}
    for question_index in question_indices:
        wins[question_index] = right_answer_is_shorter(examples[question_index])
    return wins


def percent(number_correct, number_total):
    """A percentage, or "not a number" when there is nothing to count."""
    if number_total == 0:
        return float("nan")
    return 100 * number_correct / number_total


def compute_stratum_accuracy(wins, examples):
    """Accuracy overall, on the easy stratum, on the hard stratum, and their balanced mean."""
    counts = {"easy": [0, 0], "hard": [0, 0]}
    for question_index, won in wins.items():
        stratum = "easy" if right_answer_is_shorter(examples[question_index]) else "hard"

        # Here each count is [number right, number of questions].
        counts[stratum][0] += int(won)
        counts[stratum][1] += 1

    easy_accuracy = percent(*counts["easy"])
    hard_accuracy = percent(*counts["hard"])
    return {
        "overall": percent(counts["easy"][0] + counts["hard"][0], len(wins)),
        "easy": easy_accuracy,
        "hard": hard_accuracy,
        "balanced": (easy_accuracy + hard_accuracy) / 2,
        "hard_right": counts["hard"][0],
        "hard_total": counts["hard"][1],
    }


def log_accuracy_table(title, named_wins, examples, log_path):
    """Log one block: a title line, the shorter-answer baseline, then one line per (name, wins) row."""
    question_indices = list(named_wins[0][1].keys())
    shorter_wins = find_shorter_answer_wins(question_indices, examples)
    hard_count = len(question_indices) - sum(shorter_wins.values())

    run.log_message(f"{title}: {len(question_indices)} questions "
                    f"({len(question_indices) - hard_count} easy, {hard_count} hard)", log_path)
    run.log_message(f"  {'row':30} {'overall':>7} {'easy':>7} {'hard':>7} {'balanced':>9}", log_path)

    for name, wins in [("shorter answer wins", shorter_wins)] + named_wins:
        accuracy = compute_stratum_accuracy(wins, examples)
        run.log_message(f"  {name:30} {accuracy['overall']:7.1f} {accuracy['easy']:7.1f} {accuracy['hard']:7.1f} "
                        f"{accuracy['balanced']:9.1f}   hard {accuracy['hard_right']}/{accuracy['hard_total']}",
                        log_path)


# ----- Label-free fusion -----

def compute_gaps(records, row_name):
    """For each question, the right answer's score minus the hallucinated answer's score on one row."""
    gaps = {}
    for question_index, record in records.items():
        gaps[question_index] = record["right_answer_scores"][row_name] - record["hallucinated_answer_scores"][row_name]
    return gaps


def compute_scale(gaps, question_indices):
    """The root-mean-square gap: a size for the signal that does not depend on which answer is right."""
    total_of_squares = 0.0
    for question_index in question_indices:
        total_of_squares += gaps[question_index] ** 2
    return math.sqrt(total_of_squares / len(question_indices))


def fuse_gaps(gap_tables, question_indices):
    """Add up every signal's gap after dividing it by that signal's scale, for each question."""
    scales = []
    for gaps in gap_tables:
        scales.append(compute_scale(gaps, question_indices))

    fused_gaps = {}
    for question_index in question_indices:
        fused_gap = 0.0
        for gaps, scale in zip(gap_tables, scales):
            # Here a signal that never separates the two answers (scale 0) adds nothing.
            if scale > 0:
                fused_gap += gaps[question_index] / scale
        fused_gaps[question_index] = fused_gap
    return fused_gaps


def load_available_signals(signals, examples, log_path):
    """Read every signal whose file exists, as gaps per question; each file is read only once."""
    records_by_file = {}
    gap_tables = {}
    for signal_name, (score_file, row_name) in signals.items():
        if not score_file.exists():
            run.log_message(f"{signal_name}: skipped, {score_file} does not exist yet", log_path)
            continue

        # Here a file that holds several signals (such as the rescore file) is read the first time only.
        if score_file not in records_by_file:
            records = read_score_records(score_file)
            check_question_order(records, examples, score_file)
            records_by_file[score_file] = records

        gap_tables[signal_name] = compute_gaps(records_by_file[score_file], row_name)
        run.log_message(f"{signal_name}: {len(gap_tables[signal_name])} questions from {score_file.name} "
                        f"({row_name})", log_path)
    return gap_tables


def find_shared_questions(gap_tables):
    """The question indices that every given signal has a score for, in order."""
    shared_indices = set(gap_tables[0].keys())
    for gaps in gap_tables[1:]:
        shared_indices = shared_indices & set(gaps.keys())
    return sorted(shared_indices)


def can_combine(combination, gap_tables, log_path):
    """True when every signal of the combination was read and they share questions; otherwise log why not."""
    missing_signals = [signal_name for signal_name in combination if signal_name not in gap_tables]
    if missing_signals:
        run.log_message(f"\n{' + '.join(combination)}: skipped, missing {', '.join(missing_signals)}", log_path)
        return False

    chosen_gap_tables = [gap_tables[signal_name] for signal_name in combination]
    if not find_shared_questions(chosen_gap_tables):
        run.log_message(f"\n{' + '.join(combination)}: skipped, the signals share no questions", log_path)
        return False
    return True


def build_combination_wins(combination, gap_tables):
    """For one combination: each signal's wins and the fused wins, on the questions all its signals share."""
    chosen_gap_tables = [gap_tables[signal_name] for signal_name in combination]
    question_indices = find_shared_questions(chosen_gap_tables)

    # Here each signal on its own wins a question when its gap is above 0; the fusion likewise.
    named_wins = []
    for signal_name, gaps in zip(combination, chosen_gap_tables):
        wins = {question_index: gaps[question_index] > 0 for question_index in question_indices}
        named_wins.append((signal_name, wins))
    fused_gaps = fuse_gaps(chosen_gap_tables, question_indices)
    fused_wins = {question_index: fused_gaps[question_index] > 0 for question_index in question_indices}
    named_wins.append(("fused (label-free)", fused_wins))
    return named_wins


def score_combination(combination, gap_tables, examples, log_path):
    """Fuse one combination of signals and log its accuracy next to each signal on its own."""
    if not can_combine(combination, gap_tables, log_path):
        return
    named_wins = build_combination_wins(combination, gap_tables)
    log_accuracy_table("\n" + " + ".join(combination), named_wins, examples, log_path)


# ----- Held-out check: choose on one half, report on the other -----

def split_into_two_halves(number_of_questions):
    """Shuffle the question indices with a fixed seed and cut them in two: a choosing half and a reporting half."""
    question_indices = list(range(number_of_questions))

    # Here the fixed seed puts the same questions in the same half on every run and on every machine.
    random.Random(SPLIT_SEED).shuffle(question_indices)
    middle = number_of_questions // 2
    return set(question_indices[:middle]), set(question_indices[middle:])


def keep_questions(wins, kept_indices):
    """Only the wins of the questions in kept_indices."""
    kept_wins = {}
    for question_index, won in wins.items():
        if question_index in kept_indices:
            kept_wins[question_index] = won
    return kept_wins


def choose_and_report_on_held_out_half(gap_tables, examples, log_path):
    """Pick the combination whose fusion scores best on the choosing half, then log only it, on the reporting half."""
    choosing_half, reporting_half = split_into_two_halves(len(examples))
    run.log_message(f"\nHeld-out check (seed {SPLIT_SEED}): {len(choosing_half)} choosing questions, "
                    f"{len(reporting_half)} reporting questions", log_path)

    # Here every combination is scored on the choosing half only, and the best one is remembered.
    best_combination = None
    best_accuracy = -1.0
    best_named_wins = None
    for combination in COMBINATIONS:
        if not can_combine(combination, gap_tables, log_path):
            continue
        named_wins = build_combination_wins(combination, gap_tables)
        choosing_wins = keep_questions(named_wins[-1][1], choosing_half)
        accuracy = percent(sum(choosing_wins.values()), len(choosing_wins))
        run.log_message(f"  choosing half: {' + '.join(combination):45} fused {accuracy:5.1f}   "
                        f"({len(choosing_wins)} questions)", log_path)

        # Here a strictly higher accuracy is needed to replace the best so far, so the first one wins a tie.
        if accuracy > best_accuracy:
            best_combination = combination
            best_accuracy = accuracy
            best_named_wins = named_wins

    if best_combination is None:
        run.log_message("No combination could be scored, so there is nothing to report.", log_path)
        return

    # Here the chosen combination, and each of its signals, is scored on the reporting half only.
    reporting_named_wins = []
    for name, wins in best_named_wins:
        reporting_named_wins.append((name, keep_questions(wins, reporting_half)))
    log_accuracy_table(f"\nReporting half, chosen combination: {' + '.join(best_combination)}",
                       reporting_named_wins, examples, log_path)


def main():
    """Read every available signal, then fuse and score each combination (or run the held-out check)."""
    log_path = run.build_log_path(METHOD_NAME, DATASET_FILE)
    examples = read_examples(DATASET_FILE)
    run.log_message(f"Method: {METHOD_NAME} | dataset: {DATASET_FILE} ({len(examples)} questions) | "
                    f"held-out split: {HELD_OUT_SPLIT}", log_path)

    gap_tables = load_available_signals(SIGNALS, examples, log_path)
    if HELD_OUT_SPLIT:
        choose_and_report_on_held_out_half(gap_tables, examples, log_path)
    else:
        for combination in COMBINATIONS:
            score_combination(combination, gap_tables, examples, log_path)
    print(f"Log saved to {log_path}")


if __name__ == "__main__":
    main()
