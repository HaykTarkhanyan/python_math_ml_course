"""What happened so far:  uv run python -m agent_app.report"""
from collections import Counter
from statistics import median

from agent_app.request_log import read_log

if __name__ == "__main__":
    lines = read_log()
    if not lines:
        raise SystemExit("the log is empty")
    answered = [line for line in lines if line["outcome"] == "answered"]
    print(f"{len(lines)} questions, {len(answered)} answered, ${sum(line['cost'] for line in lines):.4f} in total")
    print("how they ended:", dict(Counter(line["outcome"] for line in lines)))
    print("errors:", dict(Counter(line["error"] for line in lines if line["error"])))
    print("tools that failed:", dict(Counter(error for line in lines for error in line["tool_errors"])))
    if answered:
        seconds = sorted(line["seconds"] for line in answered)
        print(f"seconds: middle {median(seconds)}, slowest {seconds[-1]}")
        print(f"  of which the model: middle {median(line['model_seconds'] for line in answered)}, "
              f"the tools: middle {median(line['tool_seconds'] for line in answered)}")
        print(f"dollars per answer: {sum(line['cost'] for line in answered) / len(answered):.6f}")
