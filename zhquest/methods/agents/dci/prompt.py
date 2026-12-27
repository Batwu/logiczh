"""DCI IR prompt adapted for read/grep and C-SCIR. See upstream/LICENSE-DCI."""


def build_ir_prompt(query: str, corpus_hint: str, limit: int) -> str:
    corpus_hint_section = (
        f"CORPUS STRUCTURE:\n{corpus_hint}\n\n"
        if corpus_hint
        else ""
    )
    return (
        f"You are a careful research assistant. Answer the question below using ONLY documents in @/corpus.\n"
        "Do not use online search or any external tools beyond read and grep.\n\n"
        f"Question:\n{query}\n\n"
        f"{corpus_hint_section}"
        "SEARCH STRATEGY (follow exactly):\n"
        "1. Use read and grep ONLY — do NOT use the Agent tool, spawn subagents, or browse the web.\n"
        "2. Run multiple grep searches IN PARALLEL within a single response to save time.\n"
        "3. Use diverse, targeted keywords to maximize recall before drawing conclusions.\n"
        "4. After each round, reflect on gaps and launch follow-up searches to cover missing angles.\n"
        "5. Do NOT stop after finding a few documents — exhaust all plausible search angles.\n\n"
        "RETRIEVAL INSTRUCTIONS:\n"
        "- Both recall AND precision matter equally — the output is evaluated with NDCG, which penalizes both missing relevant documents and including irrelevant ones.\n"
        "- Find EVERY document that is genuinely relevant. Missing a gold document hurts recall.\n"
        "- Read each candidate document carefully before including it. Including an irrelevant document hurts precision.\n"
        "- A document is relevant only if it directly addresses the question or provides essential supporting evidence for the answer. Do NOT include tangential or loosely related documents.\n\n"
        "RANKING INSTRUCTIONS:\n"
        "- If no documents qualify, put [] alone under the Relevant Documents heading instead of a numbered list.\n"
        "- Rank the final list by relevance: the most directly useful document for answering the question goes first. Ranking quality affects NDCG score.\n\n"
        f"Your response MUST follow this exact format:\n"
        f"Relevant Documents (ranked by relevance, most relevant first; maximum {limit}):\n"
        f"1. Q123.txt\n"
        f"2. Q456.txt\n"
        f"3. Q789.txt\n"
        f"(use full relative paths from the working directory; list at most {limit} documents; omit any document that is not directly relevant)\n\n"
        f"Explanation: {{step-by-step reasoning with inline citations, e.g. [{{corpus}}/relative_path]}}\n"
        f"Exact Answer: {{concise final answer only}}\n"
        f"Confidence: {{0–100%; use below 50% if evidence is weak, ambiguous, or missing}}\n"
    )
