"""Every setting in one place: files, models, limits. The other files read these when they run."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

# files
DATA_DIR = PROJECT_DIR / "data"
ARTICLES_PATH = DATA_DIR / "articles.jsonl.gz"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl.gz"
VECTORS_PATH = DATA_DIR / "vectors.npy"
QUESTIONS_PATH = DATA_DIR / "questions.json"
WEAVIATE_DIR = DATA_DIR / "weaviate"
LOGS_DIR = PROJECT_DIR / "logs"
LEDGER_PATH = LOGS_DIR / "calls.jsonl"
ENV_FILES = (PROJECT_DIR / ".env", PROJECT_DIR.parents[2] / ".env")   # our own key file first, then the course's

# models
EMBEDDER = "Metric-AI/armenian-text-embeddings-2-large"
RERANKER = "BAAI/bge-reranker-v2-m3"
CHAT_MODEL = "openai/gpt-6-luna"
CHAT_PROVIDER = "openai"

# chunking
MAX_CHUNK_TOKENS = 512      # ATE-2 reads no more than this

# searching
RERANK_POOL = 50            # chunks the reranker reads for one question

# the prompt
MAX_ARTICLES = 6            # articles in the prompt
TOKEN_BUDGET = 4000         # chat tokens of article text in the prompt
MAX_ANSWER_TOKENS = 2500

# the agent
MAX_STEPS = 8               # model calls for one question
MAX_ARTICLE_CHARS = 6000    # how much of an article read_article returns
