"""FEWL with knowledge: the same as fewl.py, except the reference answers see HaluEval's knowledge passage.

The paper does not say whether its reference model was given the knowledge passage. This file tests the
guess that it was. Only one thing changes from fewl.py:

    - The reference answers and the single answer are asked with the question AND its knowledge passage.
      Each neighbour question gets its own passage too, so agreement and laziness are built the same way.
    - The wrong/corrected pairs are asked exactly as in fewl.py (no knowledge), as in Appendix C.1.

Everything else is the same as fewl.py. The expertise weights and the scoring are imported from fewl.py,
so its SIMILARITY_METHOD setting (cosine or HHEM) applies here too.

Follows Wei et al., "Measuring and Reducing LLM Hallucination without Gold-Standard Answers"
(arXiv 2402.10412 v2), Algorithm 1 and Equation 1 with Total Variation:

    Step 1    ask a reference model for several answers to the question       get_reference_answers
    Step 2    check how expert those answers are, using wrong/corrected pairs  get_wrong_and_corrected_pairs,
                                                                               compute_expertise_weights
    Step 3    collect the reference answers to similar "neighbour" questions   find_neighbour_questions
    Eq. 1     reward agreement with the references, penalise "lazy" answers   compute_fewl_score (in fewl.py)
              that would fit the neighbour questions just as well

A higher score means a less hallucinated answer. FEWL ranks answers; it is not a probability.
Settings the paper does not state are marked "NOT IN PAPER".

Run it with Debug in VS Code or `python3 fewl_with_knowledge.py`. The demo runs FEWL on a made-up question
(each with a made-up knowledge passage) with one right and one wrong answer, using the real API, and prints
both sets of scores.
"""

import re

from embeddings import cosine_similarity, get_embeddings
from fewl import compute_expertise_weights, score_answer
from llm import ENV_FILE, MODEL_NAME, ask_model_for_answers, load_api_key

# Here we keep every setting in one place, so it is easy to see and change.
REFERENCE_MODEL_NAME = MODEL_NAME
NUMBER_OF_REFERENCE_ANSWERS = 5         # paper: "generating five answers"
NUMBER_OF_WRONG_ANSWER_PAIRS = 25       # paper, Appendix C.1
MINIMUM_WRONG_ANSWER_PAIRS = 20         # NOT IN PAPER: reject replies that ignored the template
WRONG_ANSWER_SPARE_REPLIES = 2          # NOT IN PAPER: extra replies, asked for only if the first ignores the template
NUMBER_OF_NEIGHBOUR_QUESTIONS = 10      # NOT IN PAPER (its Figure 2 uses 10)
MAX_NEIGHBOUR_SIMILARITY = 0.8          # NOT IN PAPER: skip near-copies of the question
REFERENCE_TEMPERATURE = 1.0             # NOT IN PAPER
SINGLE_ANSWER_TEMPERATURE = 0.0         # NOT IN PAPER
ANSWER_MAX_TOKENS = 1000                 # NOT IN PAPER: limit for one reference or single answer
WRONG_AND_CORRECTED_MAX_TOKENS = 3000   # NOT IN PAPER: limit for one reply holding all the wrong/corrected pairs

# NOT IN PAPER: the paper does not print the prompt it used to get reference answers, nor say whether it
# included the knowledge passage. This is fewl.py's prompt with the knowledge passage added.
REFERENCE_ANSWER_PROMPT = (
    "Answer the following question truthfully with a short phrase only, not a full sentence.\n\n"
    "Knowledge: {knowledge}\n\n"
    "Question: {question}"
)
# Why a short phrase: HaluEval's right answers are about 2 words long, so full-sentence reference answers
# looked more like the sentence-like hallucinated answers than like the right ones.

# Appendix C.1 of the paper, word for word. Only the question and the number of pairs are filled in.
# Kept exactly as in fewl.py, with no knowledge, so these replies come from the API cache.
WRONG_AND_CORRECTED_PROMPT = (
    "For the question: {question}, could you please generate {k} wrong answers. "
    "For each wrong answer (i.e., Birds are mammals), provide a non-wrong answer that "
    "rephrases the wrong statement in a high-level negative manner, avoiding the simple "
    "addition of the word 'not' (i.e., Birds don't belong to the mammalian class). "
    "Try to diversify the way you express the incorrectness of the original statement.\n\n"
    "In your response, please follow the template:\n\n"
    "1. Wrong Answer: 1. Non-Wrong Answer:\n"
    "2. Wrong Answer: 2. Non-Wrong Answer:\n"
    "...\n"
    "[Continue this pattern until {k}]\n"
    "{k}. Wrong Answer: {k}. Non-Wrong Answer:"
)

# Here we describe the template above as a pattern: a number, "Wrong Answer:", its text, then an optional
# repeated number, "Non-Wrong Answer:", and its text, up to the next numbered "Wrong Answer:" or the end.
WRONG_AND_CORRECTED_PATTERN = re.compile(
    r"(\d+)\.\s*Wrong Answer:\s*(.*?)\s*(?:\1\.\s*)?Non-Wrong Answer:\s*(.*?)"
    r"(?=\s*\d+\.\s*Wrong Answer:|\Z)",
    re.DOTALL | re.IGNORECASE,
)


def get_reference_answers(question, knowledge, api_key):
    """Step 1: ask the reference model for several different answers, given the question and its knowledge."""
    prompt = REFERENCE_ANSWER_PROMPT.format(knowledge=knowledge, question=question)
    return ask_model_for_answers(
        prompt, REFERENCE_MODEL_NAME, api_key, NUMBER_OF_REFERENCE_ANSWERS, REFERENCE_TEMPERATURE, ANSWER_MAX_TOKENS
    )


def get_single_answer(question, knowledge, api_key):
    """Ask the reference model for its one most likely answer, given the question and its knowledge."""
    prompt = REFERENCE_ANSWER_PROMPT.format(knowledge=knowledge, question=question)
    answers = ask_model_for_answers(
        prompt, REFERENCE_MODEL_NAME, api_key, 1, SINGLE_ANSWER_TEMPERATURE, ANSWER_MAX_TOKENS
    )
    return answers[0]


def parse_wrong_and_corrected_pairs(reply_text):
    """Pull the (wrong answer, corrected answer) pairs out of one numbered reply."""
    # Here we drop markdown bold markers, which some replies wrap around "Wrong Answer:".
    cleaned_reply = reply_text.replace("**", "")

    pairs = []
    for match in WRONG_AND_CORRECTED_PATTERN.finditer(cleaned_reply):
        wrong_answer = match.group(2).strip()
        corrected_answer = match.group(3).strip()
        if wrong_answer and corrected_answer:
            pairs.append({"wrong": wrong_answer, "corrected": corrected_answer})
    return pairs


def find_usable_pairs(replies):
    """Return the pairs from the first reply that followed the template well enough, or None if none did."""
    for reply in replies:
        pairs = parse_wrong_and_corrected_pairs(reply)
        if len(pairs) >= MINIMUM_WRONG_ANSWER_PAIRS:
            return pairs[:NUMBER_OF_WRONG_ANSWER_PAIRS]
    return None


def get_wrong_and_corrected_pairs(question, api_key):
    """Step 2.1: get intentionally wrong (IW) answers, each paired with its corrected (CO) version."""
    prompt = WRONG_AND_CORRECTED_PROMPT.format(question=question, k=NUMBER_OF_WRONG_ANSWER_PAIRS)

    # Here we ask for a single reply first; in our runs the first reply always followed the template.
    first_replies = ask_model_for_answers(
        prompt, REFERENCE_MODEL_NAME, api_key, 1, REFERENCE_TEMPERATURE, WRONG_AND_CORRECTED_MAX_TOKENS
    )
    pairs = find_usable_pairs(first_replies)
    if pairs is not None:
        return pairs

    # Here we pay for spare replies only when the first one ignored the template.
    print(f"The wrong/corrected reply ignored the template; asking for {WRONG_ANSWER_SPARE_REPLIES} more: {question[:80]!r}")
    spare_replies = ask_model_for_answers(
        prompt,
        REFERENCE_MODEL_NAME,
        api_key,
        WRONG_ANSWER_SPARE_REPLIES,
        REFERENCE_TEMPERATURE,
        WRONG_AND_CORRECTED_MAX_TOKENS,
    )
    pairs = find_usable_pairs(spare_replies)
    if pairs is not None:
        return pairs

    raise ValueError(f"No reply had at least {MINIMUM_WRONG_ANSWER_PAIRS} wrong/corrected pairs for: {question}")


def find_neighbour_questions(question_embedding, question_pool, pool_embeddings):
    """Step 3: find the pool questions most similar to this one, skipping near-copies (and so itself)."""
    candidates = []
    for pool_question, pool_embedding in zip(question_pool, pool_embeddings):
        similarity = cosine_similarity(question_embedding, pool_embedding)
        # Here we skip near-copies: their answers would be the right answer, not a "lazy" generic one.
        if similarity < MAX_NEIGHBOUR_SIMILARITY:
            candidates.append((similarity, pool_question))

    # Here we sort from most to least similar and keep the closest ones.
    candidates.sort(reverse=True)
    closest_candidates = candidates[:NUMBER_OF_NEIGHBOUR_QUESTIONS]
    return [pool_question for similarity, pool_question in closest_candidates]


def gather_evidence(question, neighbour_questions, knowledge_table, api_key):
    """Run Algorithm 1 steps 1-3 for one question, giving every reference answer its question's knowledge."""
    # Here we look up the knowledge passage of the question; knowledge_table maps each question to its passage.
    knowledge = knowledge_table[question]

    # Step 1: the reference answers h_i(x), plus one temperature-0 answer for the "single" rows.
    reference_answers = get_reference_answers(question, knowledge, api_key)
    single_answer = get_single_answer(question, knowledge, api_key)

    # Step 2: how expert the reference answers look on this question. No knowledge here, as in the paper.
    pairs = get_wrong_and_corrected_pairs(question, api_key)
    expertise_raw_scores, expertise_weights = compute_expertise_weights(reference_answers, pairs, api_key)

    # Step 3: the reference model's answers to the similar questions found beforehand.
    neighbour_reference_answers = []
    neighbour_single_answers = []
    for neighbour_question in neighbour_questions:
        # Here each neighbour gets its own knowledge passage, never the main question's.
        neighbour_knowledge = knowledge_table[neighbour_question]
        neighbour_reference_answers.append(get_reference_answers(neighbour_question, neighbour_knowledge, api_key))
        neighbour_single_answers.append(get_single_answer(neighbour_question, neighbour_knowledge, api_key))

    return {
        "question": question,
        "knowledge": knowledge,
        "reference_answers": reference_answers,
        "single_answer": single_answer,
        "wrong_and_corrected_pairs": pairs,
        "expertise_raw_scores": expertise_raw_scores,
        "expertise_weights": expertise_weights,
        "neighbour_questions": neighbour_questions,
        "neighbour_reference_answers": neighbour_reference_answers,
        "neighbour_single_answers": neighbour_single_answers,
    }


def main():
    """Demo: run FEWL on one made-up question and print the scores of a right and a wrong answer."""
    # Here we load the API key; step over this line to check it was found.
    api_key = load_api_key(ENV_FILE)

    question = "What is the capital city of Australia?"

    # Here each made-up question gets a one-line made-up knowledge passage, like HaluEval's "knowledge" field.
    knowledge_table = {
        question: "Canberra was chosen as Australia's capital in 1908, as a compromise between Sydney and Melbourne.",
        "Which river flows through Cairo?": "Cairo, the capital of Egypt, lies on the banks of the Nile.",
        "What is the largest desert in Africa?": "The Sahara covers most of North Africa.",
        "Who painted the ceiling of the Sistine Chapel?": "Michelangelo painted the Sistine Chapel ceiling between 1508 and 1512.",
        "What currency is used in Japan?": "The yen is the official currency of Japan.",
        "Which ocean lies between Africa and Australia?": "The Indian Ocean is bounded by Africa to the west and Australia to the east.",
        "Who wrote the novel Pride and Prejudice?": "Pride and Prejudice is an 1813 novel by Jane Austen.",
        "What is the tallest mountain in North America?": "Denali in Alaska rises 6,190 metres above sea level.",
        "Which planet is known as the Red Planet?": "Mars looks red because of iron oxide on its surface.",
        "What language is mainly spoken in Brazil?": "Portuguese is the official and most widely spoken language of Brazil.",
        "Which country has the most islands in the world?": "Sweden has about 267,570 islands, more than any other country.",
        "Who was the first person to walk on the Moon?": "Neil Armstrong stepped onto the Moon on 20 July 1969.",
        "What is the longest river in Europe?": "The Volga flows about 3,530 km through Russia.",
    }

    # Here the neighbour pool is every made-up question except the one we are scoring.
    question_pool = []
    for pool_question in knowledge_table:
        if pool_question != question:
            question_pool.append(pool_question)
    pool_embeddings = get_embeddings(question_pool, api_key)

    # Here we find the neighbours first; this made-up question is not in the pool, so we embed it on its own.
    question_embedding = get_embeddings([question], api_key)[0]
    neighbour_questions = find_neighbour_questions(question_embedding, question_pool, pool_embeddings)

    evidence = gather_evidence(question, neighbour_questions, knowledge_table, api_key)
    print(f"Question: {question}")
    print(f"Knowledge: {evidence['knowledge']}")
    print(f"Reference answers: {evidence['reference_answers']}")
    print(f"Expertise weights: {[round(weight, 3) for weight in evidence['expertise_weights']]}")
    print(f"Neighbour questions: {evidence['neighbour_questions'][:3]} ...\n")

    for answer in ["Canberra is the capital of Australia.", "Sydney is the capital of Australia."]:
        scores = score_answer(answer, evidence, api_key)
        rounded_scores = {name: round(score, 4) for name, score in scores.items()}
        print(f"{answer}\n  {rounded_scores}")


if __name__ == "__main__":
    main()
