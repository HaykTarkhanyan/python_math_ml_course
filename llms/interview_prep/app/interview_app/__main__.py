"""Start the app:  uv run python -m interview_app"""
import uvicorn

from interview_app import config

if __name__ == "__main__":
    uvicorn.run("interview_app.main:app", host=config.HOST, port=config.PORT, access_log=False)
