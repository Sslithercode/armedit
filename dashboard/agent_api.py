"""Endpoints of the "New request" view: launch the arm-edit-agent skill through Claude Code and follow it.
Included by server.py. Writes only under dashboard/agent_runs/ (through dashboard.agent.runner and the upload)."""
import os
import secrets
from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from dashboard import paths
from dashboard.agent import runner

MAX_UPLOAD = 50 * 1024 * 1024

router = APIRouter(prefix="/api/agent")


class StartBody(BaseModel):
    network: dict
    description: str = ""
    environment: str = ""
    request: str = ""
    ask: bool = True


class AnswerBody(BaseModel):
    action: str
    text: Optional[str] = ""


def _call(fn, *a):
    try:
        return fn(*a)
    except runner.Busy as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except KeyError:
        raise HTTPException(404, "unknown run")


@router.get("/options")
def options():
    envs = [{"id": e, "label": paths.ENV_LABELS[e], "description": runner.env_description(e)}
            for e in runner.ENVIRONMENTS]
    return {"networks": runner.list_networks(), "environments": envs}


@router.post("/upload")
def upload(file: UploadFile = File(...)):
    name = os.path.basename(file.filename or "")
    ext = os.path.splitext(name)[1].lower()
    if ext not in runner.NETWORK_SUFFIXES:
        raise HTTPException(422, "only .pt (a saved MLPPolicy) or .zip (Stable-Baselines3) files")
    d = paths.AGENT_RUNS / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    uid = secrets.token_hex(6)
    part, dst = d / f"{uid}{ext}.part", d / f"{uid}{ext}"
    size = 0
    try:
        with open(part, "wb") as f:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "the file is larger than 50 MB")
                f.write(chunk)
        if size == 0:
            raise HTTPException(422, "the file is empty")
        os.replace(part, dst)
    finally:
        if part.exists():
            part.unlink()
    return {"upload_id": uid, "name": name}


@router.post("/start")
def start(b: StartBody):
    return {"id": _call(runner.start, b.network, b.description, b.environment, b.request, b.ask)}


@router.get("/runs")
def runs():
    return runner.runs()


@router.get("/{rid}")
def view(rid: str):
    return _call(runner.view, rid)


@router.post("/{rid}/answer")
def answer(rid: str, b: AnswerBody):
    _call(runner.answer, rid, b.action, b.text or "")
    return {"ok": True}


@router.post("/{rid}/stop")
def stop(rid: str):
    _call(runner.stop, rid)
    return {"ok": True}


@router.post("/{rid}/continue")
def continue_run(rid: str):
    _call(runner.continue_run, rid)
    return {"ok": True}
