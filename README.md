# HalluTrace

HalluTrace tests ways to **detect hallucinations**: answers from a language model that sound right but are false.

The starting point is **FEWL**, from Wei et al., *"Measuring and Reducing LLM Hallucination without Gold-Standard Answers"* ([arXiv 2402.10412](https://arxiv.org/abs/2402.10412)). FEWL scores an answer without knowing the right answer. It asks a reference model (here OpenAI's `gpt-4.1-mini`) the same question several times. Then it checks:

- how well the answer agrees with the model's answers;
- whether the answer is "lazy", meaning it would fit similar questions just as well.

We test FEWL and our own variants on two benchmarks, [HaluEval](https://github.com/RUCAIBox/HaluEval) and [TruthfulQA](https://github.com/sylinrl/TruthfulQA). Every question comes with one right answer and one hallucinated answer. A good method gives the right answer the higher score.

The README has three parts. Do them in order:

1. [Set up](#part-1-set-up): Python, a virtual environment and your API key (about 10 minutes).
2. [Get the datasets](#part-2-get-the-datasets): HaluEval and TruthfulQA (about 1 minute).
3. [Run one experiment at a time](#part-3-run-one-experiment-at-a-time).

---

## What you need

- **Python 3.10 or newer.**
- **An OpenAI API key** with some credit on the account. You can create one at <https://platform.openai.com/api-keys>.
- **About 8 GB of free disk space**:
  - the Python packages take 1–3 GB;
  - the open models take about 4 GB, and are downloaded only by the experiments that use them;
  - the datasets take about 120 MB;
  - the saved API replies grow with every run.
- *(Optional)* **[VS Code](https://code.visualstudio.com/)** with the Python extension, so you can step through the code with breakpoints.

---

## Part 1: Set up

### 1. Download the code

```bash
git clone https://github.com/shoimya/HalluTrace.git
cd HalluTrace
```

From now on, run every command from inside this `HalluTrace` folder.

### 2. Make the virtual environment

A virtual environment is a private folder of Python packages for this project only. It lives in `HalluTrace/.venv`, so nothing is installed anywhere else on your computer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers
```

The first two lines take a few seconds. The last line downloads PyTorch and Hugging Face Transformers, the only two packages the project needs. It takes a few minutes.

Notes:

- **Windows:** type `python` instead of `python3`, and use `.venv\Scripts\activate` instead of the `source` line.
- **tcsh shell** (for example the UMD VM): use `source .venv/bin/activate.csh`.
- When the environment is active, your prompt starts with `(.venv)`.
- **Every time you open a new terminal**, run the `source` line again before anything else.
- **VS Code:** choose *Python: Select Interpreter* and pick the one inside `.venv`, so the Debug button uses it too.

Check that it worked:

```bash
python -c "import torch, transformers; print('ready')"
```

You should see `ready`.

### 3. Add your OpenAI API key

Create a file called `.env` (the dot at the start matters) directly inside the `HalluTrace` folder. It should hold one line:

```
OPENAI_API_KEY=sk-your-key-here
```

The `.env` file is listed in `.gitignore`, so git will never upload it. **Never paste your key into any other file.**

> **About the address the code calls:** the code sends requests to `https://us.api.openai.com/...`. That address is for OpenAI projects set to **US data residency**. If your key comes from an ordinary project and step 4 fails with an authentication or project error, change the two addresses at the top of these files:
> - `API_URL` in [llm.py](llm.py) → `https://api.openai.com/v1/chat/completions`
> - `EMBEDDINGS_URL` in [embeddings.py](embeddings.py) → `https://api.openai.com/v1/embeddings`

### 4. Check that the key works

```bash
python llm.py
```

You should see:

```
Q: This is a test. Respond with "I can hear you."
A: I can hear you.
```

This costs a fraction of a cent. If you get an error instead, see [When something goes wrong](#when-something-goes-wrong).

---

## Part 2: Get the datasets

### 5. Download HaluEval

```bash
python DatasetRetrievers/HaluEvaldataset.py
```

This downloads the four HaluEval tasks from GitHub and splits each task into fixed pieces. You should see lines like:

```
qa: downloading https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json
qa: 10000 examples -> 10 pilot, 9990 test
qa: 100 examples saved to sample_100.jsonl
...
Done. Files are in .../HaluEvalData
```

### 6. Download TruthfulQA

```bash
python DatasetRetrievers/TruthfulQAdataset.py
```

This downloads TruthfulQA's 790 questions and turns each into a right/wrong pair ("Best Answer" against "Best Incorrect Answer"), with the same field names as HaluEval.

### What you now have

```
HaluEvalData/raw/                    the original downloads, never changed
HaluEvalData/qa/pilot.jsonl          10 questions: a quick, cheap first try
HaluEvalData/qa/sample_100.jsonl     100 random questions (the pilot's 10 are the first 10)
HaluEvalData/qa/test.jsonl           the other 9,990 questions, for the real evaluation
HaluEvalData/truthfulqa/pilot.jsonl  80 questions, for choosing settings
HaluEvalData/truthfulqa/test.jsonl   the other 710 questions, for the real evaluation
```

The same layout is made for HaluEval's `dialogue`, `summarization` and `general` tasks. Every shuffle uses the fixed seed 42, so everyone gets exactly the same files.

To make a 1,000-question sample, set `SAMPLE_SIZE = 1000` in [HaluEvaldataset.py](DatasetRetrievers/HaluEvaldataset.py) and run it again. It skips the download, because the files are already on disk. Note that 990 of those 1,000 questions are also in `test.jsonl`.

---

## Part 3: Run one experiment at a time

### How every experiment works

- **Settings are constants at the top of a file**, in `UPPER_CASE`, each with a comment saying what it does. You change a setting, save, and run the file. No command-line arguments are needed. Settings the paper doesn't give are marked `NOT IN PAPER`.
- **Start on the pilot** (`pilot.jsonl`), which takes minutes and costs cents. Move to `test.jsonl` only when the pilot looks right.
- **Each run writes one log file**, named on the last line it prints:
  ```
  runs/<method>/<date>/<date>_<time>_<task>_<split>.log
  ```
  The log starts with a line naming every setting, then has one line per question, and ends with an accuracy table.
- **The accuracy** of a row is how often the right answer scored *higher* than the hallucinated one, and a tie counts as a miss. 50% is a coin flip.
- **Re-runs are free.** Every OpenAI reply is saved in `APICache/`. The same request is never paid for twice, and a run that stops halfway can simply be started again.
- **Most FEWL-family experiments start from [run.py](run.py).** Its two main settings are `INPUT_FILE` (which questions) and `METHOD_NAME` (which method).

The experiments below are in the order we ran them. Each one says which settings to change, from what you get after the step before it.

### Experiment 1: FEWL, closed book (cosine similarity)

The paper's method as printed. The reference model sees only the question.

1. In [fewl.py](fewl.py), set `SIMILARITY_METHOD = "cosine"` and `REFERENCE_PROMPT_STYLE = "short_phrase"`.
2. In [run.py](run.py), set `METHOD_NAME = "fewl"` and point `INPUT_FILE` at `"qa" / "pilot.jsonl"`.
3. Run `python run.py`, or press **F5** in VS Code.

The first run embeds all 10,000 QA questions (about 100 cheap requests) to find each question's 10 most similar "neighbour" questions. After that, the embeddings come from the cache.

The table at the end has one row per variant of the paper's Table 10:

| Row | How the answer is scored |
|---|---|
| `single_no_penalty` | Similarity to **one** model answer (temperature 0). |
| `single_with_penalty` | The same, minus its similarity to the model's answers to the neighbour questions (the "lazy" penalty). |
| `multi_no_penalty` | Average similarity to **five** model answers. |
| `fewl` | The paper's Equation 1: five answers, each weighted by how expert it looks, minus the lazy penalty. |
| `fewl_section_3_1` | The same ingredients, with the weight applied the way the paper's Section 3.1 describes it. |

### Experiment 2: FEWL with the passage

The same as Experiment 1, but the reference model also reads HaluEval's knowledge passage. The paper doesn't say whether its references saw it.

- In [run.py](run.py), set `METHOD_NAME = "fewl_with_knowledge"`.

This works only for `qa` and `dialogue`, the tasks that have passages.

### Experiment 3: HHEM-FEWL

The same as Experiment 2, but answers are compared with Vectara's HHEM judge model instead of cosine similarity. The paper says it used "Vectara" without naming the model, so HHEM is our best reading.

1. In [fewl.py](fewl.py), set `SIMILARITY_METHOD = "hhem"`.
2. Keep `METHOD_NAME = "fewl_with_knowledge"` and run `python run.py`.

The first run downloads HHEM-2.1-Open (about 1 GB) into `Models/`. To try HHEM on its own first, run `python hhem_similarity.py`.

**Set `SIMILARITY_METHOD` back to `"cosine"` afterwards**, because the setting also reaches Experiments 1, 2 and 4.

### Experiment 4: PMI-FEWL

Cosine similarity is replaced by a small open model's log-probabilities (pointwise mutual information). The model is Qwen2.5-1.5B by default.

1. Check the settings at the top of [fewl_with_log_prob.py](fewl_with_log_prob.py). The defaults are the main version: `PROMPT_WORDING = "natural"`, and both `GIVE_KNOWLEDGE_...` settings set to `True`.
2. To try it on one made-up question first, run `python fewl_with_log_prob.py`. The first run downloads the model (about 3 GB) into `Models/`.
3. In [run.py](run.py), set `METHOD_NAME = "fewl_with_log_prob"` and run `python run.py`.

Its table has one extra row, `fewl_eq1_corrected`, which is our repair of Equation 1. Every forward pass is saved in `ProxyCache/`, so a re-run is fast.

### Experiment 5: Re-score a PMI-FEWL run (no model, no API)

This reads a finished Experiment 4 run back from `ProxyCache/` and scores it in new ways: four ways to combine the tokens, and four styles of penalty.

1. In [rescore_pmi_from_cache.py](Ensembleofmethods/rescore_pmi_from_cache.py), point `LOG_FILE` at your Experiment 4 log and `DATASET_FILE` at the file that run read.
2. Run `python Ensembleofmethods/rescore_pmi_from_cache.py` on the same computer as Experiment 4, because the cache is local.

### Experiment 6: Token-level probability

How surprised the open model is by each answer's words, with no reference answers.

1. In [run_token_probability.py](TokenLevelProbability/run_token_probability.py), set:
   - `TASK_NAME` (`"qa"` or `"general"`);
   - `SPLIT_NAME`;
   - `BLACKBOX`: with `True`, the OpenAI model writes the answers itself.
2. Run `python TokenLevelProbability/run_token_probability.py`.

### Experiment 7: Passage check and the two shortcut rules

This scores every QA test answer three ways:

- with HHEM against the passage;
- with "is the answer copied word for word from the passage?";
- with a rule that uses no model: "pick the copied answer, otherwise the shorter one".

Any method's HaluEval QA score should be read against that last rule. Run `python Ensembleofmethods/passage_check.py`. It reads `DATASET_FILE`, which is set to `test.jsonl`, and if it stops it picks up where it left off.

### Experiment 8: Label-free fusion

This combines the scores of earlier runs into one, without using any labels.

1. In [combine_scores.py](Ensembleofmethods/combine_scores.py), point the `..._LOG` and `..._FILE` settings at your own runs from Experiments 2–5 and 7.
2. Run `python Ensembleofmethods/combine_scores.py`.

It needs no model and no API calls. A signal whose file doesn't exist yet is skipped with a note. With `HELD_OUT_SPLIT = True`, it chooses the best combination on one half of the questions and reports it on the other half.

### Experiment 9: ReFEWL (our new method)

ReFEWL drops FEWL's expertise weights and lazy penalty. Instead it scores how much an answer agrees with the reference answers, minus how close it comes to one of FEWL's intentionally wrong answers to the same question. Everything runs from [ReFEWL.py](ReFEWL.py), not run.py.

1. At the top of [ReFEWL.py](ReFEWL.py), set:
   - `TASK_NAME` (`"qa"` or `"truthfulqa"`);
   - `SPLIT_NAMES` (`["pilot", "test"]` runs both, one after another);
   - `SIMILARITY_METHOD` (`"cosine"` or `"hhem"`).
2. Run `python ReFEWL.py`.

Logs go to `runs/ReFEWL/`. The table compares `refewl` with its agreement term alone, and reports gained and lost questions with a sign-test p-value.

### Experiment 10: TruthfulQA

TruthfulQA has no passage, and its questions are built around common myths.

1. In [run.py](run.py), point `INPUT_FILE` at `"truthfulqa" / "pilot.jsonl"`.
2. Pick a method:
   - **Cosine FEWL:** set `METHOD_NAME = "fewl"`.
   - **PMI-FEWL:** set `METHOD_NAME = "fewl_with_log_prob"`, and set both `GIVE_KNOWLEDGE_...` settings in fewl_with_log_prob.py to `False`.
3. Try both reference prompts in [fewl.py](fewl.py): `REFERENCE_PROMPT_STYLE = "short_phrase"`, and `"misconception_aware"`, which warns the model that the question may rest on a myth.
4. Run `python run.py`.

`fewl_with_knowledge` stops with a message here, because there is no passage to read. **Set `REFERENCE_PROMPT_STYLE` back to `"short_phrase"` before you run HaluEval again.**

### Reading the code step by step

**Every file can be run on its own** with `python <file>` or the Debug button. Each one ends with a small demo. Open a file in VS Code, click left of a line number to set a red breakpoint dot, and press F5. The run pauses there so you can inspect each variable.

---

## What is in the folder

```
HalluTrace/
├── README.md                 this file
├── run.py                    runs a FEWL-family method on one dataset file and prints the accuracy table
├── fewl.py                   FEWL itself (the paper's Algorithm 1 and Equation 1), closed book
├── fewl_with_knowledge.py    FEWL with the knowledge passage given to the reference model
├── fewl_with_log_prob.py     PMI-FEWL: FEWL scored with an open model's log-probabilities
├── hhem_similarity.py        compares two answers with Vectara's HHEM judge model
├── ReFEWL.py                 ReFEWL, our new method; runs on its own
├── llm.py                    sends questions to OpenAI, retries when it is busy, saves replies in APICache/
├── embeddings.py             turns text into numbers and measures how similar two texts are
├── DatasetRetrievers/
│   ├── HaluEvaldataset.py    downloads HaluEval and makes the pilot / sample / test files
│   ├── TruthfulQAdataset.py  downloads TruthfulQA and makes its pilot / test files
│   └── CHALEdataset.py       placeholder for the CHALE dataset (not written yet)
├── TokenLevelProbability/    token-level probability scores (Experiment 6)
├── Ensembleofmethods/        passage check, PMI re-scoring and label-free fusion (Experiments 5, 7, 8)
├── Notebook/
│   └── run_fewl_on_colab.ipynb   a notebook for running on Google Colab instead of your computer
│
│   Made by you or the code (not in git):
├── .venv/                    the virtual environment (step 2)
├── .env                      your API key (step 3)
├── HaluEvalData/             the datasets (steps 5 and 6)
├── Models/                   downloaded open models (Experiments 3, 4, 6, 7)
├── APICache/                 saved OpenAI replies
├── ProxyCache/               saved open-model results (Experiment 4)
└── runs/                     one log file per run
```

---

## When something goes wrong

| What you see | What it means and what to do |
|---|---|
| `ModuleNotFoundError: No module named 'torch'` (or `'transformers'`) | The virtual environment isn't active. Run the `source` line from step 2, or pick the `.venv` interpreter in VS Code. |
| `FileNotFoundError: Create .../.env containing the line OPENAI_API_KEY=sk-...` | The `.env` file is missing or in the wrong folder. It must sit directly inside `HalluTrace/`, next to `run.py` (step 3). |
| `No OPENAI_API_KEY line found` | The `.env` file exists but the line is misspelt. It must start exactly with `OPENAI_API_KEY=`, with no spaces. |
| An error mentioning `invalid_api_key`, `project` or `401` | The key is wrong, or it isn't a US data-residency key. See the note in step 3. |
| An error mentioning `insufficient_quota` | Your OpenAI account has no credit left. Add some on the OpenAI billing page. |
| `Request failed (try 1/5), trying again in 10 s` | OpenAI is busy for a moment. The code waits and tries again by itself, so you don't need to do anything. |
| `FileNotFoundError: ... HaluEvalData/...` | The dataset hasn't been downloaded yet (steps 5 and 6). |
| `FileNotFoundError: ... sample_1000.jsonl` | That file isn't made by default. See the end of Part 2. |
| `... has no knowledge passages, but ... is set to read them` | TruthfulQA has no passage. Use the settings in Experiment 10. |
| Out-of-memory error during Experiments 3, 4 or 7 | Lower the batch-size setting at the top of the file: `PAIRS_PER_BATCH`, `PROXY_BATCH_SIZE` or `QUESTIONS_PER_BATCH`. |
| `python3: command not found` | Python isn't installed, or on Windows it is called `python`. Install it from <https://www.python.org/downloads/>. |

---

## Where the project stands

- With the passage, FEWL's agreement rows match the paper on HaluEval QA test: `single_no_penalty` scores 94.4 (paper 94.33) and `multi_no_penalty` 95.1 (paper 95.52).
- HHEM-FEWL goes past the paper's `multi_no_penalty`, with 96.4.
- Equation 1 as printed never matches the paper's 98.15. The cause is how it scales the expertise weight against the lazy penalty, and the Section 3.1 form recovers about 93.7.
- HaluEval QA has two shortcuts. The shorter answer is right 96.9% of the time, and "pick the copied answer, otherwise the shorter one" scores 99.7% with no model at all.
- On TruthfulQA test, the misconception-aware prompt lifts cosine `multi_no_penalty` from 57.5 to 69.4.
- ReFEWL (Experiment 9) is the newest experiment, and its test results are pending.
