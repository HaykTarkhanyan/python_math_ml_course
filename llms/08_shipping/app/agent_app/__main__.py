"""Start the app:  uv run python -m agent_app"""
import uvicorn

from agent_app import config

if __name__ == "__main__":
    # access_log prints every visitor's address: we do not need it, so we do not keep it
    uvicorn.run("agent_app.main:app", host=config.HOST, port=config.PORT, access_log=False)
