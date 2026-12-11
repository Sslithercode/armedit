"""A stand-in for the `claude` CLI in the agent-runner tests.

Reads its scenario from FAKE_CLAUDE_DIR/script.json: a list of endings, one per call (the n-th call takes item n,
the last item repeats). Each ending: {"result": "<final text>", "exit": 0, "is_error": false, "sleep": 0.2,
"hang": false, "no_result": false}. Every call appends its argv (JSON) to FAKE_CLAUDE_DIR/argv.jsonl first.
Prints stream-json lines like the real CLI: a system init carrying session_id, an assistant text, a Bash
tool_use, its tool_result, and a final result line.
"""
import json
import os
import sys
import time
import uuid


def out(d):
    sys.stdout.write(json.dumps(d) + "\n")
    sys.stdout.flush()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())


def main():
    d = os.environ["FAKE_CLAUDE_DIR"]
    argv = sys.argv[1:]
    log = os.path.join(d, "argv.jsonl")
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(argv) + "\n")
    with open(log, encoding="utf-8") as f:
        n = sum(1 for _ in f) - 1
    with open(os.path.join(d, "script.json"), encoding="utf-8") as f:
        script = json.load(f)
    end = script[min(n, len(script) - 1)]
    sid = argv[argv.index("--resume") + 1] if "--resume" in argv else str(uuid.uuid4())
    out({"type": "system", "subtype": "init", "session_id": sid, "written_at": now()})
    out({"type": "assistant", "session_id": sid, "timestamp": now(),
         "message": {"role": "assistant", "content": [{"type": "text", "text": f"working (call {n})"}]}})
    out({"type": "assistant", "session_id": sid, "timestamp": now(),
         "message": {"role": "assistant", "content": [{"type": "tool_use", "id": f"t{n}", "name": "Bash",
                                                       "input": {"command": "ls tasks"}}]}})
    out({"type": "user", "session_id": sid, "timestamp": now(),
         "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{n}",
                                                  "content": "so100_sort.py"}]}})
    if end.get("hang"):
        time.sleep(120)
    time.sleep(float(end.get("sleep", 0.2)))
    if not end.get("no_result"):
        out({"type": "result", "subtype": "error_during_execution" if end.get("is_error") else "success",
             "is_error": bool(end.get("is_error")), "result": end.get("result", "done"), "session_id": sid,
             "written_at": now()})
    sys.exit(int(end.get("exit", 0)))


if __name__ == "__main__":
    main()
