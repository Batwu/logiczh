"""C-SCIR query instructions. Whitespace is part of the model input."""

BGE_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
TASK_INSTRUCTION = (
    "Given a Chinese search query, retrieve film or book entries that satisfy the requirements "
    "expressed in the query."
)
QWEN_PREFIX = f"Instruct: {TASK_INSTRUCTION}\nQuery:"


def validate_query_prefix(system, spec):
    if system == "bm25" or system.startswith("bge-m3-"):
        expected = ""
    elif system.startswith("bge-"):
        expected = BGE_INSTRUCTION
    elif system.startswith("qwen3-"):
        expected = QWEN_PREFIX
    elif system in ("m-e5-large-instruct", "gte-qwen2-1.5b"):
        expected = QWEN_PREFIX + " "
    else:
        raise ValueError(f"Missing query template for {system}")
    if spec.get("query_prefix", "") != expected:
        raise ValueError(f"Incompatible query_prefix for {system}, expected {expected!r}")
