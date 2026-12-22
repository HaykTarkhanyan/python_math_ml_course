# The same voice agent in LiveKit Agents

`bot.py` is video 14's agent built with LiveKit Agents 1.9.6 (Q95): the same ears, model, tool and voice as the notebook, in
the terminal, without a server or an account. It has its own environment, because LiveKit needs a newer `openai` package than
the course environment `ma` pins.

```
uv sync --project llms/06_voice/livekit_bot                                          # once, ~1-2 min
uv run --project llms/06_voice/livekit_bot python llms/06_voice/livekit_bot/bot.py console
```

Wear headphones: nothing here removes the echo of the bot's own voice. Ctrl+C ends it. Needs `OPENROUTER_API_KEY` in the
repository's `.env`. `console --list-devices` shows the microphones, `console --text` lets you type instead.

| File | What it does |
|---|---|
| `bot.py` | the agent |
| `check_splitters.py` | shows that LiveKit's own sentence splitters find 1 sentence in an Armenian text of 3; writes `../results/v14_livekit_splitter.json` (free) |
| `check_calls.py` | one real call to each service through the bot's own session objects, to see that they work with OpenRouter (~$0.002) |
