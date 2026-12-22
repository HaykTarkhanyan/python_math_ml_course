# 1. somebody else's image: a small Linux with Python 3.14
FROM python:3.14-slim-trixie

# 2. uv, copied out of its own image. The same version as on the laptop
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv
ENV UV_PYTHON_DOWNLOADS=0 UV_NO_CACHE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# 3. the packages: slow to install, change rarely, so they come first
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

# 4. our code: changes every day, so it comes last
COPY agent_app ./agent_app

# 5. run as an ordinary user, who may write only to logs/
RUN useradd --create-home visitor && mkdir logs && chown visitor logs
USER visitor

# 6. what happens at `docker run`. 0.0.0.0 = listen to the world outside the container
ENV HOST=0.0.0.0 PORT=8000 PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["python", "-m", "agent_app"]
