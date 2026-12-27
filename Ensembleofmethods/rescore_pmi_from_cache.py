"""Re-score a finished PMI-FEWL run in new ways, reading only the proxy cache (no model, no API calls).

A PMI-FEWL run (fewl_with_log_prob.py through run.py) saved the log-probability of every scored token in
the proxy cache. This file rebuilds the exact same prompts from the run's log, reads those saved numbers
back, and combines them in new ways (see the formulas below):
    change 1: four ways to turn the tokens of a reference answer into one agreement number
    change 2: four ways to apply FEWL's neighbour penalty
Nothing is sent to a model, so a full test split takes about a minute.

Run it on the machine whose proxy cache holds the run (the VM for the 21 Dec natural-wording runs),
with Debug in VS Code or, from the HalluTrace folder:

    python Ensembleofmethods/rescore_pmi_from_cache.py

It reads LOG_FILE and DATASET_FILE, picks the run's settings (model, wording, knowledge) from the log
itself, and writes:

    runs/rescore_pmi_from_cache/<log name>_scores.jsonl              one record per question, every new score
                                                                     for both answers (combine_scores.py reads it)
    runs/rescore_pmi_from_cache/<date>/<date>_<time>_qa_test.log     the checks and the accuracy table

Before trusting the new rows, check the "reproduces the logged score" lines: multi_mean and
squash_then_subtract must match the run's own multi_no_penalty and fewl_section_3_1 on every question.
(The check is skipped for runs made with another TOKEN_AGGREGATION or PENALTY_STYLE.)

The four token ways and the four penalty styles are the ones fewl_with_log_prob.py offers as its
TOKEN_AGGREGATION and PENALTY_STYLE settings; this file reuses its functions, so both always agree.
"""

# ----- Formulas -----
# Names, as in our key: K knowledge passage, Q question, C candidate answer, R_j reference answer j
# (j = 1..5), R_kj reference answer j of neighbour question k (k = 1..10), w_j FEWL's expertise weight.
# T(s) = 0.5 x tanh(BETA x s), FEWL's squashing function. lp_t is the saved log-probability of token t.
#
# Per-token PMI of the reference R_j once the candidate C is in the prompt (reverse direction):
#     d_t = lp_t(R_j | K, Q, C) - lp_t(R_j | K, Q)
#
# Change 1: one agreement number a_j(C) per reference, four ways
#     mean         a_j = mean_t d_t                     what every run before 22 Dec 2026 used
#     minimum      a_j = min_t d_t                      one contradicted token is enough
#     first_token  a_j = d_1                            the first token carries the most signal
#     log_odds     a_j = mean_t [ o_t(K,Q,C) - o_t(K,Q) ],  o_t = lp_t - log(1 - exp(lp_t))
#                  near p = 1, log p hardly moves but log(1 - p) still does
#   Agreement-only rows (equal weights, no penalty), like the run's multi_no_penalty:
#     multi_<way>(C)       = mean_j T(a_j)
#     multi_unsaturated(C) = mean_j T(a_j^mean) over the references with mean_t lp_t(R_j | K, Q) < SATURATION_LIMIT
#                  a reference the passage already forces cannot tell two candidates apart; if every
#                  reference is forced, all of them are kept. This depends only on K, Q, R_j, so it is the
#                  same for both candidates and uses no labels.
#
# Change 2: the neighbour penalty, four ways, with p_kj = mean_t d_t for neighbour answer R_kj
# (a_j is the mean way here, so only the penalty changes)
#     squash_then_subtract    sum_j w_j [ T(a_j) - mean_k T(p_kj) ]          the run's own Section 3.1, for checking
#     subtract_before_squash  sum_j w_j T( a_j - mean_k p_kj )              remove C's general shift first
#     z_score                 sum_j w_j ( a_j - mean_k p_kj ) / max( sd_k p_kj, SPREAD_FLOOR )
#     rank                    sum_j w_j x ( number of k with p_kj < a_j ) / K
#
# Label-free sanity check ("copy test"): over every pair where C and R_j are the same text, the share with
# a_j > 0. A good way scores close to 100%; the mean way with knowledge on scored about 65% before.

import json
import sqlite3
import sys
from pathlib import Path

# Here we keep every setting in one place, so it is easy to see and change.
REPO_FOLDER = Path(__file__).parent.parent
RUNS_FOLDER = REPO_FOLDER / "runs"
LOG_FILE = RUNS_FOLDER / "fewl_with_log_prob" / "2026-12-26" / "2026-12-26_18-52-46_qa_test.log"   # 1.5B, natural wording, all 9,990
DATASET_FILE = REPO_FOLDER / "HaluEvalData" / "qa" / "test.jsonl"   # the file the run in LOG_FILE read
METHOD_NAME = "rescore_pmi_from_cache"     # names the output folder: runs/rescore_pmi_from_cache/
AGREEMENT_WAYS = ["mean", "minimum", "first_token", "log_odds"]
PENALTY_STYLES = ["squash_then_subtract", "subtract_before_squash", "z_score", "rank"]
SATURATION_LIMIT = -0.05                   # mean log-probability above this = the reference is already forced (p ~ 0.95)
PROGRESS_EVERY = 1000                      # print a progress line after this many questions
REPRODUCTION_TOLERANCE = 1e-9              # how close a rebuilt score must be to the logged one

# Here we let Python find the HalluTrace files one folder up (fewl_with_log_prob.py, run.py).
sys.path.insert(0, str(REPO_FOLDER))

import run
import fewl_with_log_prob
from fewl_with_log_prob import average, column, squash_each
from DatasetRetrievers.HaluEvaldataset import read_examples
import combine_scores


# ----- Reading the run's settings and the proxy cache -----

def read_run_settings(log_file):
    """Read the "Proxy model: ... | ..." line a fewl_with_log_prob run writes near the top of its log."""
    with open(log_file, encoding="utf-8") as file:
        for line in file:
            if "Proxy model: " not in line:
                continue

            # Here we drop the time stamp, then split "name: value | name: value" into a dictionary.
            settings_text = line.strip().split("  ", 1)[1]
            run_settings = {}
            for part in settings_text.split(" | "):
                name, value = part.split(": ", 1)
                run_settings[name] = value
            return run_settings
    raise ValueError(f"{log_file.name} has no 'Proxy model:' line; is it a fewl_with_log_prob log?")


def apply_run_settings(run_settings):
    """Set fewl_with_log_prob's settings to the run's, so its prompt builders make the run's exact prompts."""
    fewl_with_log_prob.PROXY_MODEL_ID = run_settings["Proxy model"]
    fewl_with_log_prob.PMI_DIRECTION = run_settings["PMI direction"]
    # Here logs written before 21 Dec 2026 have no wording entry: they all used the original wording.
    fewl_with_log_prob.PROMPT_WORDING = run_settings.get("prompt wording", "original")
    fewl_with_log_prob.BETA = float(run_settings["BETA"])
    fewl_with_log_prob.TOKEN_AGGREGATION = run_settings.get("token aggregation", "mean")
    fewl_with_log_prob.PENALTY_STYLE = run_settings.get("penalty style", "squash_then_subtract")
    fewl_with_log_prob.GIVE_KNOWLEDGE_TO_PROXY_MODEL = run_settings["knowledge to proxy model"] == "True"

    # Here we stop early: saturation and the copy test only make sense when the reference is the scored text.
    if fewl_with_log_prob.PMI_DIRECTION != "reverse":
        raise ValueError("This file only re-scores reverse-direction runs.")


def open_cache_read_only(cache_file):
    """Open the proxy cache for reading only, so this file can never change it."""
    cache_uri = cache_file.as_uri() + "?mode=ro"

    # Here a 30-second timeout lets us wait while a running job on the same machine saves new results.
    return sqlite3.connect(cache_uri, uri=True, timeout=30)


def read_cached_tokens(prompt, target, cache):
    """The saved log-probability of each target token for one prompt, or None if it was never computed."""
    cache_key = fewl_with_log_prob.build_cache_key(fewl_with_log_prob.PROXY_MODEL_ID, prompt, target)
    row = cache.execute(
        "SELECT token_log_probabilities FROM log_probabilities WHERE cache_key = ?", (cache_key,)
    ).fetchone()
    if row is None:
        return None
    return json.loads(row[0])


def read_reference_tokens(question, knowledge_line, candidate, references, cache):
    """For each reference, its saved token log-probabilities with and without the candidate in the prompt."""
    token_pairs = []
    for reference in references:
        # Here fewl_with_log_prob builds the very prompts the run used, so the cache keys match.
        with_pair, without_pair = fewl_with_log_prob.build_prompt_pairs(question, knowledge_line, candidate, reference)
        tokens_with = read_cached_tokens(with_pair[0], with_pair[1], cache)
        tokens_without = read_cached_tokens(without_pair[0], without_pair[1], cache)

        # Here one missing entry means the run never scored this question here, so we give up on it.
        if tokens_with is None or tokens_without is None:
            return None
        token_pairs.append((tokens_with, tokens_without))
    return token_pairs


# ----- Change 1: turning a reference's tokens into one agreement number -----

def compute_agreements(token_pairs):
    """For every reference, its agreement number a_j under each way in AGREEMENT_WAYS."""
    agreements = {}
    for way in AGREEMENT_WAYS:
        agreements[way] = []

    for tokens_with, tokens_without in token_pairs:
        for way in AGREEMENT_WAYS:
            # Here fewl_with_log_prob does the combining, exactly as a run with TOKEN_AGGREGATION = way would.
            agreements[way].append(fewl_with_log_prob.aggregate_token_pmis(tokens_with, tokens_without, way))
    return agreements


def compute_multi_unsaturated(mean_agreements, token_pairs):
    """mean_j T(a_j) over the references the passage does not already force (all of them if it forces every one)."""
    kept_agreements = []
    for agreement, (tokens_with, tokens_without) in zip(mean_agreements, token_pairs):
        # Here tokens_without is log p(R_j) from the prompt without the candidate: close to 0 means
        # the proxy was already sure of R_j.
        if average(tokens_without) < SATURATION_LIMIT:
            kept_agreements.append(agreement)

    if not kept_agreements:
        kept_agreements = mean_agreements
    return average(squash_each(kept_agreements))


# ----- Change 2: four ways to apply the neighbour penalty -----

def compute_penalty_rows(mean_agreements, neighbour_table, weights):
    """The four penalty rows for one candidate: sum_j w_j x penalty(a_j, p_1j ... p_Kj), one per style."""
    rows = {}
    for penalty_style in PENALTY_STYLES:
        rows[penalty_style] = 0.0

    for reference_index, (agreement, weight) in enumerate(zip(mean_agreements, weights)):
        neighbour_values = column(neighbour_table, reference_index)
        for penalty_style in PENALTY_STYLES:
            # Here fewl_with_log_prob applies the penalty, exactly as a run with PENALTY_STYLE = penalty_style would.
            rows[penalty_style] += weight * fewl_with_log_prob.apply_penalty(agreement, neighbour_values, penalty_style)
    return rows


# ----- Putting it together for one question -----

def build_neighbour_table(flat_agreements, neighbour_reference_answers):
    """Cut a flat list of neighbour agreements back into one row per neighbour question."""
    neighbour_table = []
    position = 0
    for neighbour_answers in neighbour_reference_answers:
        neighbour_table.append(flat_agreements[position:position + len(neighbour_answers)])
        position += len(neighbour_answers)
    return neighbour_table


def find_copy_test_results(candidate, references, agreements):
    """For each reference that is the same text as the candidate: did each way give it a_j > 0?"""
    results = []
    for reference_index, reference in enumerate(references):
        if reference.strip().lower() != candidate.strip().lower():
            continue
        passed = {}
        for way in AGREEMENT_WAYS:
            passed[way] = agreements[way][reference_index] > 0
        results.append(passed)
    return results


def score_candidate(candidate, evidence, cache):
    """Every new score for one candidate answer, plus its copy-test results; None if the cache lacks it."""
    question = evidence["question"]
    knowledge_line = fewl_with_log_prob.build_knowledge_line(evidence.get("knowledge", ""))
    references = evidence["reference_answers"]

    # Here we read the saved tokens for the 5 references and for every neighbour answer.
    token_pairs = read_reference_tokens(question, knowledge_line, candidate, references, cache)
    flat_neighbour_answers = []
    for neighbour_answers in evidence["neighbour_reference_answers"]:
        flat_neighbour_answers.extend(neighbour_answers)
    neighbour_token_pairs = read_reference_tokens(question, knowledge_line, candidate, flat_neighbour_answers, cache)
    if token_pairs is None or neighbour_token_pairs is None:
        return None, []

    # Here change 1 builds the agreement-only rows, one per way.
    agreements = compute_agreements(token_pairs)
    scores = {}
    for way in AGREEMENT_WAYS:
        scores[f"multi_{way}"] = average(squash_each(agreements[way]))
    scores["multi_unsaturated"] = compute_multi_unsaturated(agreements["mean"], token_pairs)

    # Here change 2 builds the penalty rows from the mean-way agreements of the neighbour answers.
    neighbour_agreements = compute_agreements(neighbour_token_pairs)["mean"]
    neighbour_table = build_neighbour_table(neighbour_agreements, evidence["neighbour_reference_answers"])
    scores.update(compute_penalty_rows(agreements["mean"], neighbour_table, evidence["expertise_weights"]))

    return scores, find_copy_test_results(candidate, references, agreements)


def read_details_from_log(log_file):
    """Read every "details:" line of a run log: each question's evidence and its logged scores, in order."""
    details_list = []
    with open(log_file, encoding="utf-8") as file:
        for line in file:
            if "  details: " in line:
                # Here we cut off the time stamp and the "details: " label, and read the JSON that follows.
                details_list.append(json.loads(line.split("  details: ", 1)[1]))
    return details_list


def rescore_question(question_index, example, logged_details, cache):
    """Re-score both answers of one question; returns the new record and its copy-test results."""
    evidence = logged_details["evidence"]

    # Here we make sure log line k really is question k of the dataset before trusting the order.
    if evidence["question"] != example["question"]:
        raise ValueError(f"Question {question_index} of {LOG_FILE.name} is not question {question_index} "
                         f"of {DATASET_FILE.name}. Was the run made on a different split?")

    right_scores, right_copy_results = score_candidate(example["right_answer"], evidence, cache)
    hallucinated_scores, hallucinated_copy_results = score_candidate(example["hallucinated_answer"], evidence, cache)
    if right_scores is None or hallucinated_scores is None:
        return None, []

    # Here we keep the run's own scores next to the new ones, to check that the rebuild is exact.
    for logged_row in ("multi_no_penalty", "fewl_section_3_1"):
        right_scores[f"logged_{logged_row}"] = logged_details["right_answer_scores"][logged_row]
        hallucinated_scores[f"logged_{logged_row}"] = logged_details["hallucinated_answer_scores"][logged_row]

    record = {
        "question_index": question_index,
        "question": example["question"],
        "right_answer_scores": right_scores,
        "hallucinated_answer_scores": hallucinated_scores,
    }
    return record, right_copy_results + hallucinated_copy_results


# ----- Checks and reports -----

def count_reproduction_mismatches(records, new_row, logged_row):
    """How many questions' rebuilt score differs from the run's logged score (should be 0)."""
    mismatches = 0
    for record in records:
        for answer_scores in (record["right_answer_scores"], record["hallucinated_answer_scores"]):
            if abs(answer_scores[new_row] - answer_scores[logged_row]) > REPRODUCTION_TOLERANCE:
                mismatches += 1
                break
    return mismatches


def log_copy_test(copy_results, log_path):
    """Log, for each way, the share of identical candidate/reference pairs that got a_j > 0."""
    run.log_message(f"Copy test ({len(copy_results)} pairs where the candidate equals a reference; higher is better):",
                    log_path)
    for way in AGREEMENT_WAYS:
        number_passed = 0
        for passed in copy_results:
            number_passed += int(passed[way])
        run.log_message(f"  {way:12} {combine_scores.percent(number_passed, len(copy_results)):5.1f}% have a_j > 0",
                        log_path)


def log_reproduction_checks(records, log_path):
    """Log whether the rebuilt default rows match the run's own logged rows (only for default-setting runs)."""
    # Here a run made with other settings logged other rows, so the default rows cannot be compared with them.
    if fewl_with_log_prob.TOKEN_AGGREGATION != "mean" or fewl_with_log_prob.PENALTY_STYLE != "squash_then_subtract":
        run.log_message("Reproduction check skipped: the run did not use the default token aggregation and "
                        "penalty style", log_path)
        return

    for new_row, logged_row in (("multi_mean", "logged_multi_no_penalty"),
                                ("squash_then_subtract", "logged_fewl_section_3_1")):
        mismatches = count_reproduction_mismatches(records, new_row, logged_row)
        run.log_message(f"{new_row} reproduces the logged score on {len(records) - mismatches} of {len(records)} "
                        f"questions (mismatches: {mismatches})", log_path)


def log_results(records, copy_results, examples, log_path):
    """Log the reproduction checks, the copy test, and the accuracy of every row."""
    log_reproduction_checks(records, log_path)
    log_copy_test(copy_results, log_path)

    records_by_index = {}
    for record in records:
        records_by_index[record["question_index"]] = record
    # Here the logged_ rows are left out of the table: the reproduction lines above already cover them.
    named_wins = []
    for row_name in records[0]["right_answer_scores"]:
        if row_name.startswith("logged_"):
            continue
        named_wins.append((row_name, combine_scores.find_wins(records_by_index, row_name)))
    combine_scores.log_accuracy_table("Accuracy", named_wins, examples, log_path)


def main():
    """Rebuild the run in LOG_FILE from the proxy cache, score it every new way, and save the scores."""
    log_path = run.build_log_path(METHOD_NAME, DATASET_FILE)
    scores_file = RUNS_FOLDER / METHOD_NAME / f"{LOG_FILE.stem}_scores.jsonl"

    # Here we copy the run's settings from its log; step over these lines to check which run is rebuilt.
    run_settings = read_run_settings(LOG_FILE)
    apply_run_settings(run_settings)
    run.log_message(f"Method: {METHOD_NAME} | run: {LOG_FILE.name} | {fewl_with_log_prob.describe_settings()}", log_path)

    cache = open_cache_read_only(fewl_with_log_prob.PROXY_CACHE_FILE)
    examples = read_examples(DATASET_FILE)
    details_list = read_details_from_log(LOG_FILE)

    records = []
    copy_results = []
    for question_index, logged_details in enumerate(details_list):
        record, question_copy_results = rescore_question(question_index, examples[question_index], logged_details, cache)
        if record is not None:
            records.append(record)
            copy_results.extend(question_copy_results)
        if (question_index + 1) % PROGRESS_EVERY == 0:
            print(f"  {question_index + 1}/{len(details_list)} questions read, {len(records)} found in the cache")

    run.log_message(f"Re-scored {len(records)} of {len(details_list)} questions "
                    f"({len(details_list) - len(records)} not in this machine's proxy cache)", log_path)
    if not records:
        run.log_message(f"Nothing to score: {fewl_with_log_prob.PROXY_CACHE_FILE} does not hold this run. "
                        f"Run this file on the machine that made {LOG_FILE.name}, with the same "
                        f"PROXY_MODEL_PRECISION in fewl_with_log_prob.py (it is part of every cache key).", log_path)
        return

    combine_scores.write_score_records(records, scores_file)
    run.log_message(f"Scores saved to {scores_file}", log_path)
    log_results(records, copy_results, examples, log_path)
    print(f"Log saved to {log_path}")


if __name__ == "__main__":
    main()
