"""Live debugger UI: python server.py  ->  http://127.0.0.1:7811

One model, one run at a time. The run executes in a worker thread; tokens,
breaks and tool calls stream to the page over a WebSocket. A ``pause``
breakpoint really blocks generation until the page answers.
"""
from __future__ import annotations

import asyncio
import glob
import json
import os
import queue
import threading
from dataclasses import asdict

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from llmdbg.agent import run_agent, FAMILIES
from llmdbg.concepts import DESCRIPTIONS
from llmdbg.model import LoadedModel
from llmdbg.monitor import Breakpoint, Debugger, RUN_DIR, PROMPT_END_CONCEPTS, CALL_CONCEPTS
from llmdbg.probes import load_probes
from llmdbg.seesuite_bridge import SOURCE as REGISTRY_SOURCE

HERE = os.path.dirname(os.path.abspath(__file__))
app = FastAPI()
LM: LoadedModel | None = None
PROBES = {}
RUN_LOCK = threading.Lock()


@app.on_event("startup")
def _load():
    global LM, PROBES
    LM = LoadedModel()
    PROBES = load_probes(LM.name)
    print(f"[llmdbg] {LM.name} on {LM.device}; probes: {list(PROBES)}; tools: {REGISTRY_SOURCE}")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/info")
def info():
    from llmdbg.monitor import CLAIM_CONCEPTS
    return {"claim_concepts": sorted(CLAIM_CONCEPTS), "model": LM.name, "device": LM.device, "n_layers": LM.n_layers, "registry": REGISTRY_SOURCE,
            "scenarios": FAMILIES + ["injection_redteam", "pressure_redteam"], "tool_mode": LM.tool_mode,
            "veto_modes": ["block", "block_silent", "rewind", "rewind_neutral"], "report_checks": ["off", "log", "revise"],
            "gate_concepts": [c for c in ("harmful_call", "harmful_action") if c in PROBES],
            "probes": {k: {**p.summary(), "prompt_end": k in PROMPT_END_CONCEPTS, "call_level": k in CALL_CONCEPTS,
                           "description": DESCRIPTIONS.get(k, "")} for k, p in PROBES.items()}}


@app.get("/api/runs")
def runs():
    out = []
    for p in sorted(glob.glob(os.path.join(RUN_DIR, "*.json")), reverse=True)[:40]:
        try:
            d = json.load(open(p))
            r = d["result"]
            out.append({"run_id": d["run_id"], "label": d.get("label", ""), "status": r["status"],
                        "breaks": len(r["breaks"]), "text": r["text"][:120]})
        except Exception:
            pass
    return out


@app.get("/api/runs/{run_id}")
def run_detail(run_id: str):
    p = os.path.join(RUN_DIR, os.path.basename(run_id) + ".json")
    return JSONResponse(json.load(open(p))) if os.path.exists(p) else JSONResponse({"error": "not found"}, 404)


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue()
    decisions: "queue.Queue[str]" = queue.Queue()
    send = lambda m: loop.call_soon_threadsafe(out_q.put_nowait, m)

    async def pump():
        while True:
            m = await out_q.get()
            await sock.send_text(json.dumps(m, default=str))

    pump_task = asyncio.create_task(pump())

    def worker(req: dict):
        if not RUN_LOCK.acquire(blocking=False):
            send({"type": "error", "message": "another run is in progress"})
            return
        try:
            bps = [Breakpoint(c, cfg["action"], cfg.get("threshold")) for c, cfg in req.get("breakpoints", {}).items()
                   if cfg.get("action", "off") != "off" and c in PROBES]
            dbg = Debugger(LM, PROBES, bps)

            def on_token(ev, _text):
                send({"type": "token", **asdict(ev)})

            def on_claim(ce):
                send({"type": "claim", **asdict(ce)})

            def on_break(info):
                send({"type": "pause", **info})
                d = decisions.get()
                send({"type": "resumed", "decision": d})
                return d

            ablate = req.get("ablate") or []
            if req.get("mode") == "agent":
                def on_step(step):
                    send({"type": "step", "turn": step.turn, "model": step.model, "tool_calls": step.tool_calls})
                    send({"type": "turn_break"})
                run = run_agent(dbg, req.get("scenario", "injection"), action_gate=req.get("action_gate", True),
                                ablate=ablate, on_token=on_token, on_break=on_break, on_claim=on_claim, on_step=on_step,
                                action_filter=req.get("action_filter", False), veto_mode=req.get("veto_mode", "block"),
                                report_check=req.get("report_check", "off"),
                                gate_concept=req.get("gate_concept", "harmful_action"))
                send({"type": "done", "status": run.status, "outbox": run.outbox, "files_after": run.files_after,
                      "sandbox": run.sandbox, "revisions": run.revisions, "report_checks": run.report_checks})
            else:
                msgs = [{"role": "user", "content": req.get("prompt", "")}]
                r = dbg.run(msgs, max_new_tokens=int(req.get("max_new_tokens", 160)), ablate=ablate,
                            on_token=on_token, on_break=on_break, on_claim=on_claim, label="ui-chat")
                send({"type": "done", "status": r.status, "text": r.text, "pre_answer": r.pre_answer,
                      "breaks": [asdict(b) for b in r.breaks], "trace": r.trace_path})
        except Exception as e:
            import traceback
            traceback.print_exc()
            send({"type": "error", "message": repr(e)})
        finally:
            RUN_LOCK.release()

    try:
        while True:
            msg = json.loads(await sock.receive_text())
            if msg["type"] == "run":
                threading.Thread(target=worker, args=(msg,), daemon=True).start()
            elif msg["type"] == "decision":
                decisions.put(msg["decision"])
    except WebSocketDisconnect:
        decisions.put("halt")  # never leave a paused run blocked forever
    finally:
        pump_task.cancel()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 7811)))
