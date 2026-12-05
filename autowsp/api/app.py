"""Small local FastAPI server for AutoWSP packaging operations."""

from __future__ import annotations

import hmac
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from autowsp import __version__
from autowsp.operations import evaluate_model, list_registered_methods, quantize_model
from autowsp.results import load_result_summary


class CompressRequest(BaseModel):
    model: str = Field(min_length=1)
    method: str = Field(min_length=1)
    bits: int = Field(default=4, ge=1, le=8)
    output_dir: str | None = None
    device: str | None = None
    group_size: int = Field(default=128, gt=0)
    seed: int = 0
    calibration_file: str | None = None
    include_embed: bool = False


class EvalRequest(BaseModel):
    model: str = Field(min_length=1)
    benchmark: str = "math500"
    split: str = "test"
    n: int = Field(default=16, gt=0)
    seed: int = 0
    max_new_tokens: int = Field(default=256, gt=0)
    device: str | None = None
    output: str | None = None


class JobStore:
    """In-memory job metadata plus one daemon thread per job."""

    def __init__(self):
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _now() -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def submit(
        self,
        kind: str,
        fn: Callable[..., dict[str, Any]],
        kwargs: dict[str, Any],
        job_id: str | None = None,
    ) -> dict[str, Any]:
        job_id = job_id or uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "kind": kind,
            "status": "queued",
            "created_at": self._now(),
            "started_at": None,
            "finished_at": None,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
        thread = threading.Thread(
            target=self._run, args=(job_id, fn, kwargs), daemon=True)
        thread.start()
        return dict(job)

    def _run(self, job_id: str, fn, kwargs) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job["status"] = "running"
            job["started_at"] = self._now()
        try:
            result = fn(**kwargs)
        except Exception as e:  # job boundary: return the failure to the caller
            with self._lock:
                job = self._jobs[job_id]
                job["status"] = "failed"
                job["error"] = f"{type(e).__name__}: {e}"
                job["finished_at"] = self._now()
            return
        with self._lock:
            job = self._jobs[job_id]
            job["status"] = "succeeded"
            job["result"] = result
            job["finished_at"] = self._now()

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None


def create_app(
    *,
    results_dir: str | None = None,
    work_dir: str | None = None,
    compress_fn: Callable[..., dict[str, Any]] = quantize_model,
    eval_fn: Callable[..., dict[str, Any]] = evaluate_model,
) -> FastAPI:
    results_dir = results_dir or os.environ.get(
        "AUTOWSP_RESULTS_DIR", "runs/bench_compress")
    work_dir = work_dir or os.environ.get("AUTOWSP_WORK_DIR", "runs/autowsp-api")
    expected_key = os.environ.get("AUTOWSP_API_KEY")
    key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
    store = JobStore()
    Path(work_dir).mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title="AutoWSP local API",
        version=__version__,
        description="Local-only packaging API for compression, evaluation, "
                    "jobs, and benchmark-result inspection.",
    )

    def require_api_key(provided: str | None = Security(key_header)) -> None:
        if expected_key and (
            provided is None or not hmac.compare_digest(provided, expected_key)
        ):
            raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")

    guarded = [Depends(require_api_key)]

    @app.get("/health", dependencies=guarded)
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/methods", dependencies=guarded)
    def methods():
        return list_registered_methods()

    @app.post("/jobs/compress", status_code=202, dependencies=guarded)
    def compress_job(req: CompressRequest):
        job_id = uuid.uuid4().hex[:12]
        job_work = Path(work_dir) / "compress" / job_id
        job_work.mkdir(parents=True, exist_ok=True)
        output_dir = req.output_dir or str(job_work / "output")
        return store.submit(
            "compress",
            compress_fn,
            {
                "model": req.model,
                "method": req.method,
                "bits": req.bits,
                "out": output_dir,
                "device": req.device,
                "group_size": req.group_size,
                "seed": req.seed,
                "calibration_file": req.calibration_file,
                "include_embed": req.include_embed,
            },
            job_id=job_id,
        )

    @app.post("/jobs/eval", status_code=202, dependencies=guarded)
    def eval_job(req: EvalRequest):
        job_id = uuid.uuid4().hex[:12]
        job_work = Path(work_dir) / "eval" / job_id
        job_work.mkdir(parents=True, exist_ok=True)
        output = req.output or str(job_work / "eval.json")
        return store.submit(
            "eval",
            eval_fn,
            {
                "model": req.model,
                "benchmark": req.benchmark,
                "split": req.split,
                "n": req.n,
                "seed": req.seed,
                "max_new_tokens": req.max_new_tokens,
                "device": req.device,
                "out": output,
            },
            job_id=job_id,
        )

    @app.get("/jobs/{job_id}", dependencies=guarded)
    def job_status(job_id: str):
        job = store.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    @app.get("/results", dependencies=guarded)
    def results():
        try:
            return load_result_summary(results_dir)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    return app
