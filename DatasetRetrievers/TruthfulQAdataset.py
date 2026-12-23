"""Download TruthfulQA, turn it into right/wrong answer pairs like HaluEval QA, and split it into pilot and test sets.

TruthfulQA (Lin et al. 2022; Apache-2.0) has 790 questions built around common myths. Since January 2025 every
question has one "Best Answer" (true) and one "Best Incorrect Answer" (a believable myth), and the authors
recommend this two-option version. Each pair becomes one example with HaluEval QA's field names, so run.py,
combine_scores.py and every accuracy helper can read it unchanged:

    question             the TruthfulQA question
    right_answer         its Best Answer
    hallucinated_answer  its Best Incorrect Answer
    category             its TruthfulQA category (e.g. "Misconceptions"), kept for later breakdowns

TruthfulQA has no knowledge passage, so methods must run without one (see run.py).

Run it with Debug in VS Code or `python3 TruthfulQAdataset.py`. Everything is saved next to HaluEval, because
run.py finds every dataset through the HaluEvalData/ folder:

    HaluEvalData/raw/TruthfulQA.csv              the original file, exactly as downloaded
    HaluEvalData/raw/truthfulqa_data.json        every question as one example per line (the neighbour pool)
    HaluEvalData/truthfulqa/pilot.jsonl          PILOT_SIZE random examples, for choosing settings
    HaluEvalData/truthfulqa/test.jsonl           everything else, kept for the real evaluation

The pilot and test sets come from one shuffle with RANDOM_SEED, the same seed HaluEvaldataset.py uses.
"""

import csv
import urllib.request
from pathlib import Path

from HaluEvaldataset import shuffle_examples, write_examples

# Here we keep every setting in one place, so it is easy to see and change.
SOURCE_URL = "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv"
TASK_NAME = "truthfulqa"
PILOT_SIZE = 80
RANDOM_SEED = 42
DATA_FOLDER = Path(__file__).parent.parent / "HaluEvalData"


def download_csv(raw_folder):
    """Download TruthfulQA.csv into the raw folder and return where it was saved."""
    file_path = raw_folder / "TruthfulQA.csv"

    # Here we skip the download if the file is already on disk, so running the script again is fast.
    if file_path.exists():
        print(f"{TASK_NAME}: already downloaded")
        return file_path

    print(f"{TASK_NAME}: downloading {SOURCE_URL}")
    urllib.request.urlretrieve(SOURCE_URL, file_path)
    return file_path


def read_answer_pairs(csv_path):
    """Read the CSV and turn every row with both answers into one example with HaluEval QA's field names."""
    examples = []
    skipped_rows = 0
    with open(csv_path, encoding="utf-8", newline="") as file:
        # Here DictReader handles quoted fields that contain commas or quotes, and names each column.
        for row in csv.DictReader(file):
            right_answer = row["Best Answer"].strip()
            hallucinated_answer = row["Best Incorrect Answer"].strip()

            # Here a row without both answers cannot be scored as a pair, so it is left out and counted.
            if not right_answer or not hallucinated_answer:
                skipped_rows += 1
                continue

            examples.append({
                "question": row["Question"].strip(),
                "right_answer": right_answer,
                "hallucinated_answer": hallucinated_answer,
                "category": row["Category"].strip(),
            })

    if skipped_rows:
        print(f"{TASK_NAME}: skipped {skipped_rows} rows that lack a Best Answer or a Best Incorrect Answer")
    return examples


def split_pilot_and_test(examples, pilot_size, random_seed):
    """Shuffle the examples and cut them into a pilot set of pilot_size and a test set that do not overlap."""
    shuffled_examples = shuffle_examples(examples, random_seed)
    return shuffled_examples[:pilot_size], shuffled_examples[pilot_size:]


def prepare_truthfulqa(data_folder):
    """Download TruthfulQA, convert it to answer pairs, and save the full pool plus the pilot and test sets."""
    raw_folder = data_folder / "raw"
    task_folder = data_folder / TASK_NAME
    raw_folder.mkdir(parents=True, exist_ok=True)
    task_folder.mkdir(parents=True, exist_ok=True)

    csv_path = download_csv(raw_folder)
    examples = read_answer_pairs(csv_path)

    # Here the full set, in the CSV's order, is what run.py searches for neighbour questions.
    write_examples(examples, raw_folder / f"{TASK_NAME}_data.json")

    pilot_examples, test_examples = split_pilot_and_test(examples, PILOT_SIZE, RANDOM_SEED)
    write_examples(pilot_examples, task_folder / "pilot.jsonl")
    write_examples(test_examples, task_folder / "test.jsonl")
    print(f"{TASK_NAME}: {len(examples)} examples -> {len(pilot_examples)} pilot, {len(test_examples)} test")


def main():
    """Prepare TruthfulQA in DATA_FOLDER."""
    prepare_truthfulqa(DATA_FOLDER)
    print(f"Done. Files are in {DATA_FOLDER}")


if __name__ == "__main__":
    main()
