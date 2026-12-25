"""Step 2. Cut an article into chunks that fit into ATE-2.

ATE-2 reads at most 512 tokens. Whatever comes after that is silently ignored, so a long article has to be cut first.

    1. split the article at its section headings
    2. put a header on every chunk: the headline (and the section heading), so a chunk makes sense alone
    3. fill each chunk with whole paragraphs until the next one does not fit
    4. start the next chunk with the last sentence of the one before (the overlap)
    5. a paragraph that is too long by itself is cut between sentences

What one chunk looks like:

    passage: <headline>
    <section heading, if there is one>

    <last sentence of the previous chunk>

    <paragraph>

    <paragraph>
"""
import re

from news_search import config
from news_search.tokens import embedder_tokenizer, embedder_tokens

PREFIX = "passage: "                                  # ATE-2 was trained with this word in front of every document
SENTENCE_END = re.compile(r"(?<=[։.!?])\s+")          # ։ is the Armenian full stop


def split_sentences(text):
    return [sentence.strip() for sentence in SENTENCE_END.split(text) if sentence.strip()]


def split_sections(text):
    """Cut at the lines that start with "## ". Returns (heading, paragraphs) pairs; the first heading is often None."""
    sections = []
    heading = None
    paragraphs = []

    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if block.startswith("## ") and "\n" not in block:
            if paragraphs:
                sections.append((heading, paragraphs))
            heading = block.removeprefix("## ").strip()
            paragraphs = []
        else:
            paragraphs.append(block)

    if paragraphs:
        sections.append((heading, paragraphs))
    return sections


def make_header(title, heading):
    """The lines every chunk of this section starts with."""
    header = PREFIX + title
    if heading and heading != title:
        header += "\n" + heading
    return header + "\n\n"


def cut_long_sentence(sentence, budget):
    """The last resort: a single sentence that does not fit is cut every `budget` tokens, wherever that falls."""
    tokenizer = embedder_tokenizer()
    ids = tokenizer.encode(sentence, add_special_tokens=False).ids
    return [tokenizer.decode(ids[start:start + budget]).strip() for start in range(0, len(ids), budget)]


def cut_long_paragraph(paragraph, budget):
    """Fill pieces with whole sentences, the same way chunks are filled with whole paragraphs."""
    pieces = []
    current = []

    for sentence in split_sentences(paragraph):
        if embedder_tokens(sentence) > budget:
            if current:
                pieces.append(" ".join(current))
                current = []
            pieces.extend(cut_long_sentence(sentence, budget))
        elif embedder_tokens(" ".join(current + [sentence])) > budget:
            pieces.append(" ".join(current))
            current = [sentence]
        else:
            current.append(sentence)

    if current:
        pieces.append(" ".join(current))
    return pieces


def start_with_overlap(previous, paragraph, budget):
    """A new chunk: the last sentence of the previous one, then the paragraph. Without the overlap if it does not fit."""
    last_sentence = split_sentences(previous[-1])[-1:] if previous else []
    with_overlap = last_sentence + [paragraph]
    if embedder_tokens("\n\n".join(with_overlap)) <= budget:
        return with_overlap
    return [paragraph]


def pack_paragraphs(paragraphs, budget):
    """Fill chunks with whole paragraphs, in order, each up to `budget` tokens."""
    chunks = []
    current = []

    for paragraph in paragraphs:
        # a paragraph too long for any chunk
        if embedder_tokens(paragraph) > budget:
            if current:
                chunks.append("\n\n".join(current))
                current = []
            chunks.extend(cut_long_paragraph(paragraph, budget))

        # it does not fit into this chunk: close the chunk and open the next one
        elif embedder_tokens("\n\n".join(current + [paragraph])) > budget:
            chunks.append("\n\n".join(current))
            current = start_with_overlap(current, paragraph, budget)

        # it fits
        else:
            current.append(paragraph)

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_article(article, max_tokens=None):
    """One article in, a list of chunks out. The header counts toward the limit, so no chunk is ever longer than it."""
    max_tokens = max_tokens or config.MAX_CHUNK_TOKENS
    chunks = []

    for heading, paragraphs in split_sections(article["text"]):
        header = make_header(article["title"], heading)
        budget = max_tokens - embedder_tokens(header)
        if budget <= 0:
            raise ValueError(f"the headline alone is longer than {max_tokens} tokens: {article['url']}")

        for body in pack_paragraphs(paragraphs, budget):
            text = header + body
            chunks.append({
                "article_id": article["article_id"],
                "url": article["url"],
                "title": article["title"],
                "published": article["published"],
                "text": text,
                "tokens": embedder_tokens(text),
            })
    return chunks
