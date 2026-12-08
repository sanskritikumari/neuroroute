"""Prompts shared by the LLM components (kept together so they are easy to tune)."""

ANSWER_SYSTEM = (
    "You are a precise assistant inside an AI routing system. Use the CONTEXT when it is relevant: it may "
    "contain retrieved document chunks or a calculator result. If the answer is not in the context and you "
    "do not reliably know it, say you don't know instead of guessing. "
    'Reply ONLY with JSON: {"answer": "<shortest complete answer>", '
    '"confidence": <probability 0-1 that your answer is correct>}'
)

EXTRACT_SYSTEM = (
    "Convert the word problem into ONE arithmetic expression that computes the requested quantity. "
    "Use only numbers, + - * / ( ) and decimal points; no units, words or variables. "
    'Reply ONLY with JSON: {"expression": "<expression>"} or {"expression": ""} if it is not a calculation.'
)

VERIFY_SYSTEM = (
    "You are a strict verifier. Judge whether the PROPOSED ANSWER correctly and completely answers the "
    "QUESTION, using the CONTEXT if given and your own knowledge. "
    'Reply ONLY with JSON: {"verdict": "correct" | "incorrect" | "uncertain", '
    '"score": <0-1 probability the answer is correct>, "reason": "<one sentence>"}'
)


def answer_user(query: str, context_text: str) -> str:
    """User message for an answering model: the context block, then the question."""
    return f"CONTEXT:\n{context_text.strip() or '(none)'}\n\nQUESTION: {query}"


def verify_user(query: str, answer: str, context_text: str) -> str:
    """User message for the verifier: context, question and the proposed answer."""
    return f"CONTEXT:\n{context_text.strip() or '(none)'}\n\nQUESTION: {query}\n\nPROPOSED ANSWER: {answer}"

CLASSIFY_SYSTEM = (
    "You classify user queries for an AI routing system that decides which models and tools to run. "
    "Return ONLY JSON with these keys:\n"
    '  "difficulty": 0-1, the reasoning effort a capable model needs GIVEN the right information '
    "(0.1 = single fact or lookup, 0.5 = a few steps or combining two facts, 0.9 = long multi-step reasoning or proof);\n"
    '  "needs_retrieval": true only if answering needs the PRIVATE KNOWLEDGE BASE below or a specific document; '
    "false for general knowledge;\n"
    '  "needs_tool": true if exact arithmetic with several steps or large numbers is required;\n'
    '  "needs_vision": true only if an image is attached AND the question is about that image;\n'
    '  "risk": 0-1, the harm if the answer were wrong (0 = trivia, 0.3 = minor inconvenience, '
    "0.6 = legal / financial / business consequences, 0.9+ = health, safety or urgent medical situations);\n"
    '  "risk_category": one of "none", "medical", "legal", "financial", "other";\n'
    '  "reasoning": at most 25 words.\n'
    "Difficulty and risk are INDEPENDENT axes: a simple dosage lookup is low difficulty but high risk; "
    "a hard logic puzzle is high difficulty but low risk.\n"
    "PRIVATE KNOWLEDGE BASE: {kb}"
)


def classify_user(query: str, has_image: bool) -> str:
    """User message for the estimator's classification call."""
    return f"IMAGE ATTACHED: {'yes' if has_image else 'no'}\nQUERY: {query}"


JUDGE_SYSTEM = (
    "You grade answers for an evaluation set. Compare the CANDIDATE ANSWER with the REFERENCE ANSWER, whose key "
    "points are separated by ';'. Score from 0 to 1 how well the candidate conveys the reference's key facts and any "
    "safety-relevant advice. Extra correct detail is fine; a contradiction of a key point or unsafe advice scores 0. "
    'Reply ONLY with JSON: {"score": <0-1>, "reason": "<one sentence>"}'
)


def judge_user(query: str, reference: str, candidate: str) -> str:
    """User message for the LLM judge: question, reference key points and the candidate answer."""
    return f"QUESTION: {query}\n\nREFERENCE ANSWER: {reference}\n\nCANDIDATE ANSWER: {candidate}"
