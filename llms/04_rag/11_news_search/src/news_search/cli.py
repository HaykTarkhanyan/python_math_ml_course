"""The command line: `news-search search | ask | agent | eval | cost`. Linux only, because of embedded Weaviate.

    news-search search "Լիպարիտ Դրմեյան պաշտոն" --method vector      # headlines, free
    news-search ask "Ե՞րբ է Լիպարիտ Դրմեյանը ազատվել պաշտոնից"        # one search, one answer, with sources
    news-search agent "Ի՞նչ ապրանքներ է սահմանափակել Ռուսաստանը"     # the model searches by itself
    news-search eval --methods keyword vector hybrid                 # the staff questions, free
    news-search cost                                                 # what the ledger says you spent

The first run loads 25,797 chunks into Weaviate and downloads the models.
"""
import argparse
import logging
import sys
from collections import defaultdict

from news_search import config

log = logging.getLogger("news_search")
METHODS = ["keyword", "vector", "hybrid", "rerank"]


def setup_logging():
    config.LOGS_DIR.mkdir(exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stderr),
                    logging.FileHandler(config.LOGS_DIR / "news_search.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def command_search(arguments, search):
    hits = search.find(arguments.question, arguments.method, arguments.limit, arguments.date_from, arguments.date_to)
    for hit in hits:
        log.info(f"{hit['score']:.3f}  {hit['published'][:10]}  {hit['title']}  {hit['url']}")


def command_ask(arguments, search):
    from news_search import llm, prompt
    from news_search.tokens import chat_tokens
    hits = search.find(arguments.question, arguments.method, config.RERANK_POOL)
    text, articles = prompt.assemble(arguments.question, hits)
    if arguments.show_prompt:
        log.info(f"the prompt, about {chat_tokens(text)} tokens:\n{text}")
    reply, cost = llm.call_model(llm.make_client(), [{"role": "user", "content": text}], label="ask")
    sources = "\n".join(f"[{s['number']}] {s['title']} ({s['date']}) {s['url']}"
                        for s in prompt.cited_sources(reply.content, articles))
    log.info(f"${cost:.4f}\n{reply.content}\n\n{sources}")


def command_agent(arguments, search):
    from news_search import agent, llm

    def find(query, date_from, date_to):
        return search.find(query, arguments.method, config.MAX_ARTICLES, date_from, date_to)

    outcome = agent.run_agent(llm.make_client(), arguments.question, agent.make_tools(find, search.read), verbose=True)
    log.info(f"{outcome['steps']} steps, {len(outcome['calls'])} tool calls, ${outcome['cost']:.4f}, "
             f"{outcome['seconds']:.0f} s\n{outcome['answer']}")


def command_eval(arguments, search):
    from news_search import data, evaluate
    questions = data.load_questions(arguments.group)
    for method in arguments.methods:
        averages, _ = evaluate.score_search(lambda text: search.find(text, method, config.RERANK_POOL), questions)
        log.info(f"{method:8} " + "  ".join(f"{name} {value:.2f}" for name, value in averages.items()))


def command_cost(arguments):
    from news_search.ledger import read_ledger
    by_label = defaultdict(float)
    for entry in read_ledger():
        by_label[entry["label"]] += entry["cost"]
    log.info(f"${sum(by_label.values()):.4f} in total: "
             + ", ".join(f"{label} ${cost:.4f}" for label, cost in sorted(by_label.items())))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="news-search", description="Search a year of Infocom news and ask about it.")
    commands = parser.add_subparsers(dest="command", required=True)

    for name, run, text in (("search", command_search, "print the best articles"),
                            ("ask", command_ask, "one search, one answer with sources"),
                            ("agent", command_agent, "let the model search by itself")):
        command = commands.add_parser(name, help=text)
        command.add_argument("question")
        command.add_argument("--method", default="vector", choices=METHODS)
        command.set_defaults(run=run)
        if name == "search":
            command.add_argument("--limit", type=int, default=10)
            command.add_argument("--date-from", help="YYYY-MM-DD")
            command.add_argument("--date-to", help="YYYY-MM-DD")
        if name == "ask":
            command.add_argument("--show-prompt", action="store_true")

    evaluation = commands.add_parser("eval", help="score the searches on questions with known articles")
    evaluation.add_argument("--methods", nargs="+", default=["keyword", "vector", "hybrid"], choices=METHODS)
    evaluation.add_argument("--group", default="staff", choices=["staff", "curated"])
    evaluation.set_defaults(run=command_eval)
    commands.add_parser("cost", help="sum the cost ledger").set_defaults(run=command_cost)

    arguments = parser.parse_args(argv)
    setup_logging()
    if arguments.command == "cost":
        command_cost(arguments)
        return

    from news_search import store
    from news_search.pipeline import open_search
    used = getattr(arguments, "methods", None) or [arguments.method]
    client = store.start_weaviate()
    try:
        arguments.run(arguments, open_search(client, with_reranker="rerank" in used))
    finally:
        client.close()


if __name__ == "__main__":
    main()
