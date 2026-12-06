# AutoWSP local API

`autowsp serve` starts a small FastAPI server for local compression and evaluation jobs. It is designed for localhost use first; nothing in the repository enables a remote deployment.

## Start

```bash
pip install "autowsp[api] @ git+https://github.com/Riyu-D1/autowsp-oss"
# or, from a checkout: pip install -e ".[api]"

autowsp serve                 # http://127.0.0.1:8765
# or configure with env vars / flags
AUTOWSP_PORT=8766 autowsp serve
```

Configuration is environment-variable first:

| Variable | Default | Meaning |
|---|---|---|
| `AUTOWSP_HOST` | `127.0.0.1` | bind host |
| `AUTOWSP_PORT` | `8765` | bind port |
| `AUTOWSP_RESULTS_DIR` | `runs/bench_compress` | bench directory used by `/results` |
| `AUTOWSP_WORK_DIR` | `runs/autowsp-api` | default job output parent |
| `AUTOWSP_API_KEY` | unset | when set, every API endpoint requires `X-API-Key` |

If `AUTOWSP_API_KEY` is unset the API is open and should remain bound to localhost. If you intentionally bind beyond localhost, set a strong key and pass it only through the environment — never commit it.

OpenAPI documentation is available at `/docs` and the schema at `/openapi.json`.

## Endpoints

### Health

```bash
curl -s http://127.0.0.1:8765/health
```

### Registered methods

```bash
curl -s http://127.0.0.1:8765/methods
```

### Submit a compression job

```bash
curl -s -X POST http://127.0.0.1:8765/jobs/compress \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B",
    "method": "hqq",
    "bits": 4,
    "output_dir": "runs/api-qwen-hqq4",
    "device": "cpu"
  }'
```

Response:

```json
{"id":"<job id>","kind":"compress","status":"queued", ...}
```

`method` is one of `affine`, `hqq`, `turboquant`, `gptq`, or `gptaq`. GPTQ/GPTAQ accept `calibration_file` (one prompt per line); without one, a small built-in neutral calibration set is used and recorded in the output metadata.

### Submit an evaluation job

```bash
curl -s -X POST http://127.0.0.1:8765/jobs/eval \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "runs/api-qwen-hqq4",
    "benchmark": "math500",
    "split": "test",
    "n": 16,
    "output": "runs/api-qwen-hqq4-eval.json"
  }'
```

### Poll a job

```bash
curl -s http://127.0.0.1:8765/jobs/<job id>
```

Jobs run in background threads inside the server process and are stored in memory only. Restarting the server loses job status, but files written under the job work directory remain.

### Read benchmark results

Set `AUTOWSP_RESULTS_DIR` to a bench output directory, then:

```bash
curl -s http://127.0.0.1:8765/results
```

The response separates `autowsp_certified_win` from `autowsp_compress_certified_win` and includes the compression bucket rows plus generation-quality metrics needed to interpret them.

### With an API key

```bash
AUTOWSP_API_KEY='replace-me' autowsp serve
curl -s -H 'X-API-Key: replace-me' http://127.0.0.1:8765/health
```

## Docker image definition

The repository includes a CPU-only `Dockerfile` definition using `python:3.11-slim` and a non-root user. It is not built or published by CI. To inspect the intended local build command:

```bash
docker build -t autowsp-local .
docker run --rm -p 127.0.0.1:8765:8765 autowsp-local
```

Mount a results directory only if needed:

```bash
docker run --rm -p 127.0.0.1:8765:8765 \
  -v "$PWD/runs/bench_compress:/data/bench_compress:ro" \
  autowsp-local
```
