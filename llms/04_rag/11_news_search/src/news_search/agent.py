"""Step 9. The agent loop of video 05, with our search as a tool: the model decides what to search and when to stop."""
import json
import logging
import time

from news_search import config
from news_search.llm import call_model

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You answer questions about Armenian news with the tools. The archive has Infocom's articles from
August 2025 to the first days of August 2026.

- Search first. If the results do not answer the question, search again with other words or other dates.
- Read the articles that look relevant before you answer: a headline is not enough.
- A question about a person, a case or a period often needs several articles.

Answer in Armenian and keep it short. Put the id of the article after every fact, like [10041827].
If you find nothing, say so."""

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": "Search the news archive. Returns the best articles: id, date, headline and the first lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, in Armenian"},
                    "date_from": {"type": "string", "description": "Only articles from this day on, YYYY-MM-DD"},
                    "date_to": {"type": "string", "description": "Only articles up to this day, YYYY-MM-DD"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_article",
            "description": "Read the full text of one article.",
            "parameters": {
                "type": "object",
                "properties": {"article_id": {"type": "string", "description": "An id from search_news"}},
                "required": ["article_id"],
            },
        },
    },
]


def make_tools(search, read):
    """search(query, date_from, date_to) returns hits; read(article_id) returns the article's text."""
    def search_news(query, date_from=None, date_to=None):
        return [{"id": hit["article_id"], "date": hit["published"][:10], "headline": hit["title"],
                 "start": hit["text"].removeprefix(hit["title"]).strip()[:200]}
                for hit in search(query, date_from, date_to)]

    def read_article(article_id):
        return read(article_id)[:config.MAX_ARTICLE_CHARS]

    return {"search_news": search_news, "read_article": read_article}


def run_tool(tools, tool_call):
    """Run one tool. A failure goes back to the model as text, so it can fix its own call."""
    try:
        arguments = json.loads(tool_call.function.arguments)
        return arguments, tools[tool_call.function.name](**arguments)
    except Exception as error:
        log.warning(f"tool call failed: {tool_call.function.name}: {type(error).__name__}: {error}")
        return tool_call.function.arguments, {"error": f"{type(error).__name__}: {error}"}


def run_agent(client, question, tools, verbose=False, label="agent"):
    """The loop: ask the model, run the tools it asks for, hand back the results, stop when it answers."""
    # 1. start the conversation
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    calls = []
    total_cost = 0.0
    started = time.time()

    for step in range(1, config.MAX_STEPS + 1):
        # 2. ask the model what to do next. The last step gets no tools, so it has to answer.
        offered = TOOL_SCHEMAS if step < config.MAX_STEPS else None
        reply, cost = call_model(client, messages, offered, label)
        total_cost += cost

        # 3. no tool requested: this is the answer
        if not reply.tool_calls:
            break

        # 4. run every tool the model asked for and hand back the results
        messages.append(reply.model_dump(exclude_none=True))
        for tool_call in reply.tool_calls:
            arguments, result = run_tool(tools, tool_call)
            result_text = json.dumps(result, ensure_ascii=False)
            calls.append({"step": step, "tool": tool_call.function.name, "arguments": arguments})
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result_text})
            if verbose:
                shown = json.dumps(arguments, ensure_ascii=False)
                log.info(f"step {step}: {tool_call.function.name}({shown})\n   -> {result_text[:220]}")

    return {"answer": reply.content, "calls": calls, "steps": step, "cost": total_cost,
            "seconds": time.time() - started}
