#!/usr/bin/env python3
"""Run only the released DemonBrain v1.8 text benchmark; never load truth/.env.

Requires requests (already in requirements.txt). Non-streaming HTTP uses a
configurable one-hour read timeout. Provider usage is retained, never estimated.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

import requests


REPO = Path(__file__).resolve().parents[1]
PROMPTS = REPO / "benchmark/v1.8/prompts.jsonl"
OUTPUT_ROOT = REPO / "outputs/v1.8"
RELEASE_SHA256 = "8b0f0b76f80e4c281e8807fce9d9bffadeb57c2c41b9945f0db741afb9ec1af3"
SMOKE_IDS = ("U1V18_M1_012", "U3_13", "E4_01", "T2_01", "G1_01")
TERMINAL = {"stop", "length", "content_filter", "refusal"}
RETRY_HTTP = {408, 409, 425, 429, 500, 502, 503, 504}
FATAL_HTTP = {400, 401, 402, 403, 404, 405, 413, 422}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def load_benchmark(path: Path = PROMPTS) -> tuple[list[dict], dict]:
    """Validate release bytes AND all item request hashes before any HTTP."""
    raw = path.read_bytes()
    normalized = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    digest = hashlib.sha256(normalized).hexdigest()
    if digest != RELEASE_SHA256:
        raise ValueError(f"Not the released v1.8 prompt file: LF SHA-256={digest}; "
                         f"expected {RELEASE_SHA256}")
    rows = [json.loads(line) for line in normalized.splitlines() if line.strip()]
    if len(rows) != 1078 or len({r["item_id"] for r in rows}) != 1078:
        raise ValueError("The release must contain exactly 1078 unique item_id values")
    for row in rows:
        request = row["request"]
        if hashlib.sha256(canonical(request)).hexdigest() != row["request_sha256"]:
            raise ValueError(f"request_sha256 mismatch: {row['item_id']}")
        if set(request) != {"messages", "temperature", "max_tokens"}:
            raise ValueError("Unexpected request fields in released benchmark")
        # Reject external/image/tool content instead of enabling capabilities.
        for message in request["messages"]:
            if message["role"] not in {"system", "user"}:
                raise ValueError("Only original system/user text messages are allowed")
            content = message["content"]
            if not isinstance(content, str) and not (
                isinstance(content, list) and all(
                    isinstance(p, dict) and p.get("type") == "text"
                    and isinstance(p.get("text"), str) for p in content)):
                raise ValueError("Only plain text content is allowed")
    return rows, {"path": "benchmark/v1.8/prompts.jsonl", "items": len(rows),
                  "sha256_raw": hashlib.sha256(raw).hexdigest(),
                  "sha256_lf": digest, "bytes_raw": len(raw)}


def endpoint(base: str, api_mode: str) -> str:
    parts = urlsplit(base.rstrip("/"))
    if (parts.scheme not in {"http", "https"} or not parts.netloc
            or parts.username or parts.password or parts.query or parts.fragment):
        raise ValueError("OPENAI_BASE_URL must be an http(s) API root without credentials/query")
    path = parts.path.rstrip("/")
    if path.endswith(("/responses", "/chat/completions")):
        raise ValueError("OPENAI_BASE_URL must be an API root, e.g. https://host/v1")
    if not path.endswith("/v1"):
        path += "/v1"
    path += "/responses" if api_mode == "responses" else "/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def build_payload(row: dict, model: str, api_mode: str,
                  max_output_tokens: int, reasoning_effort: str | None) -> dict:
    messages = copy.deepcopy(row["request"]["messages"])
    if api_mode == "chat":
        body = {"model": model, "messages": messages,
                "max_completion_tokens": max_output_tokens, "stream": False}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
    elif api_mode == "responses":
        for message in messages:
            c = message["content"]
            # Preserve text bytes and part order; only change the API's part type.
            message["content"] = ([{"type": "input_text", "text": c}]
                                    if isinstance(c, str) else
                                    [{"type": "input_text", "text": p["text"]} for p in c])
        body = {"model": model, "input": messages,
                "max_output_tokens": max_output_tokens, "stream": False}
        if reasoning_effort:
            body["reasoning"] = {"effort": reasoning_effort}
    else:
        raise ValueError("api_mode must be chat or responses")
    # No temperature, tools, tool_choice, functions, web search, or code interpreter.
    return body


def normalize_usage(raw_usage, api_mode: str) -> tuple[dict, list[str]]:
    usage = copy.deepcopy(raw_usage) if isinstance(raw_usage, dict) else {}
    if api_mode == "responses":
        usage["prompt_tokens"] = usage.get("input_tokens")
        usage["completion_tokens"] = usage.get("output_tokens")
        details = copy.deepcopy(usage.get("output_tokens_details") or {})
    else:
        details = copy.deepcopy(usage.get("completion_tokens_details") or {})
    if not isinstance(details, dict):
        details = {}
    # Missing is unknown, NEVER zero. Keep the original provider usage separately.
    details.setdefault("reasoning_tokens", None)
    usage["completion_tokens_details"] = details
    required = {"prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "completion_tokens_details.reasoning_tokens": details["reasoning_tokens"]}
    missing = [k for k, v in required.items() if type(v) is not int or v < 0]
    return usage, missing


def text_parts(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content
                       if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def parse_response(obj: dict, api_mode: str) -> dict:
    usage, missing = normalize_usage(obj.get("usage"), api_mode)
    reasoning = ""
    refusal = ""
    incomplete = obj.get("incomplete_details")
    provider_status = obj.get("status")
    if api_mode == "chat":
        choices = obj.get("choices") or []
        choice = choices[0] if choices else {}
        message = choice.get("message") or {}
        raw = text_parts(message.get("content"))
        reasoning = text_parts(message.get("reasoning_content") or message.get("reasoning"))
        refusal = message.get("refusal") or ""
        finish = choice.get("finish_reason")
        if refusal and finish == "stop":
            finish = "refusal"
    else:
        output_text, summaries, refusals = [], [], []
        for item in obj.get("output") or []:
            if item.get("type") == "message":
                for part in item.get("content") or []:
                    if part.get("type") == "output_text":
                        output_text.append(part.get("text", ""))
                    elif part.get("type") == "refusal":
                        refusals.append(part.get("refusal", ""))
            elif item.get("type") == "reasoning":
                summaries.extend(p.get("text", "") for p in item.get("summary") or []
                                 if isinstance(p, dict))
        raw = "".join(output_text)
        refusal = "\n".join(refusals)
        reasoning = "\n".join(summaries)  # Only provider-exposed summaries, never hidden CoT.
        reason = (incomplete or {}).get("reason")
        if provider_status == "completed":
            finish = "refusal" if refusal else "stop"
        elif provider_status == "incomplete":
            finish = {"max_output_tokens": "length", "content_filter": "content_filter"}.get(reason, "incomplete")
        else:
            finish = provider_status
    think = "\n".join(re.findall(r"<think>(.*?)</think>", raw, re.I | re.S))
    visible = re.sub(r"<think>.*?</think>", "", raw, flags=re.I | re.S).strip()
    terminal = finish in TERMINAL
    # An empty length/refusal/filter outcome is final and must NOT be resampled.
    if finish == "stop" and not visible:
        terminal = False
    return {"status": "OK" if terminal else "ERROR", "raw_response": raw,
            "visible_answer": visible, "reasoning_content": reasoning,
            "think_block": think, "refusal": refusal,
            "finish_reason": finish, "provider_status": provider_status,
            "incomplete_details": incomplete, "usage": usage,
            "usage_raw": obj.get("usage"), "usage_estimated": False if isinstance(obj.get("usage"), dict) else None,
            "usage_missing_fields": missing, "provider_model": obj.get("model"),
            "model": obj.get("model"), "provider_response_id": obj.get("id"),
            "provider_error": obj.get("error"), "raw_response_envelope": obj,
            **({} if terminal else {"error_class": "NonterminalOrEmptyResponse",
                                    "error": "Missing/unsupported terminal state or empty stop; inspect raw_response_envelope"})}


def redact(text: str, api_key: str) -> str:
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    text = re.sub(r"(?i)Bearer\s+[^\s\"'<>]+", "Bearer [REDACTED]", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}", "[REDACTED]", text)
    return text


def scrub(value, api_key: str):
    """Protect logs AND saved provider envelopes if a gateway echoes credentials."""
    if isinstance(value, str):
        return redact(value, api_key)
    if isinstance(value, list):
        return [scrub(v, api_key) for v in value]
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if k.lower() in {"authorization", "api_key", "api-key", "x-api-key"}
                    else scrub(v, api_key)) for k, v in value.items()}
    return value


def run_item(row: dict, args, url: str, key: str, fingerprint: str,
             stop: threading.Event) -> dict:
    body = build_payload(row, args.model, args.api_mode,
                         args.max_output_tokens, args.reasoning_effort)
    started = time.monotonic()
    base = {"item_id": row["item_id"], "request_sha256": row["request_sha256"],
            "suite": "v1.8/prompts", "model_id": args.run_alias,
            "requested_model": args.model, "api_mode": args.api_mode,
            "model": None, "provider_model": None, "provider_response_id": None,
            "raw_response": "", "visible_answer": "", "reasoning_content": "", "think_block": "",
            "finish_reason": None, "incomplete_details": None, "usage_raw": None,
            "usage": {"completion_tokens_details": {"reasoning_tokens": None}},
            "usage_estimated": None,
            "usage_missing_fields": ["prompt_tokens", "completion_tokens", "completion_tokens_details.reasoning_tokens"],
            "reasoning_effort": args.reasoning_effort,
            "temperature_policy": "omitted", "max_tokens_used": args.max_output_tokens,
            "max_output_tokens_requested": args.max_output_tokens,
            "output_token_parameter": "max_completion_tokens" if args.api_mode == "chat" else "max_output_tokens",
            "run_fingerprint": fingerprint, "created_at": now()}
    attempts = []
    data = {"status": "ERROR", "error_class": "Cancelled", "error": "Not sent", "http_status": None}
    fatal = False
    # Deliberately no fallback token keys, lower token caps, or extra sampling.
    for attempt in range(args.max_retries + 1):
        if stop.is_set():
            break
        info = {"attempt": attempt + 1, "started_at": now(), "http_status": None}
        attempts.append(info)
        try:
            with requests.post(url, headers={"Authorization": "Bearer " + key,
                                             "Content-Type": "application/json"},
                               json=body, timeout=(args.connect_timeout, args.read_timeout),
                               allow_redirects=False) as response:
                info["http_status"] = response.status_code
                if not 200 <= response.status_code < 300:
                    # Preserve meaningful quota/parameter errors, redact credentials.
                    detail = redact(response.text, key)[:6000]
                    data = {"status": "ERROR", "http_status": response.status_code,
                            "error_class": "ProviderHTTPError", "error": detail}
                    fatal = response.status_code in FATAL_HTTP
                    if response.status_code not in RETRY_HTTP:
                        break
                else:
                    obj = response.json()
                    if not isinstance(obj, dict):
                        raise ValueError("Provider JSON must be an object")
                    data = parse_response(obj, args.api_mode)
                    data["http_status"] = response.status_code
                    # Do not resample any HTTP-200 terminal result, including length.
                    if data["status"] == "OK":
                        break
                    # Empty/malformed successful responses are preserved for diagnosis;
                    # a later explicit --resume can retry them after user inspection.
                    break
        except (requests.RequestException, ValueError, TypeError, AttributeError) as exc:
            info["error_class"] = type(exc).__name__
            data = {"status": "ERROR", "http_status": info["http_status"],
                    "error_class": type(exc).__name__, "error": redact(str(exc), key)[:6000]}
        if attempt < args.max_retries and stop.wait(min(60, 2 ** (attempt + 1))):
            break
    if fatal:
        stop.set()  # Do not send the remaining 1078 items after a parameter/auth error.
    return scrub({**base, **data, "attempts": len(attempts), "attempt_history": attempts,
                  "wire_requests": len(attempts), "fatal_error": fatal,
                  "wall_seconds": round(time.monotonic() - started, 3)}, key)


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def record_path(directory: Path, item_id: str) -> Path:
    return directory / "records" / (hashlib.sha256(item_id.encode()).hexdigest() + ".json")


def read_record(directory: Path, row: dict, fingerprint: str) -> dict | None:
    path = record_path(directory, row["item_id"])
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("item_id") != row["item_id"] or
            record.get("request_sha256") != row["request_sha256"] or
            record.get("run_fingerprint") != fingerprint):
        raise ValueError(f"Resume cache identity mismatch: {row['item_id']}")
    return record


def reusable(record: dict | None) -> bool:
    return bool(record and record.get("status") == "OK"
                and record.get("finish_reason") in TERMINAL)


def export_predictions(directory: Path, rows: list[dict], fingerprint: str) -> dict:
    """Stream records in benchmark order; never hold all long completions in RAM."""
    dest = directory / "predictions.jsonl"
    tmp = dest.with_suffix(".jsonl.tmp")
    counts = {"recorded": 0, "ok": 0, "errors": 0, "length": 0,
              "empty_visible": 0, "usage_incomplete": 0, "provider_model_missing": 0,
              "wire_requests_latest_records": 0}
    snapshots = set()
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            record = read_record(directory, row, fingerprint)
            if record is None:
                continue
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts["recorded"] += 1
            counts["ok" if reusable(record) else "errors"] += 1
            counts["length"] += record.get("finish_reason") == "length"
            counts["empty_visible"] += not bool(record.get("visible_answer"))
            counts["usage_incomplete"] += record.get("status") == "OK" and bool(record.get("usage_missing_fields"))
            counts["provider_model_missing"] += not bool(record.get("provider_model"))
            counts["wire_requests_latest_records"] += record.get("wire_requests", 0)
            if record.get("provider_model"):
                snapshots.add(record["provider_model"])
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, dest)
    return {**counts, "provider_models": sorted(snapshots)}


def git_head() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Exact provider snapshot ID; no model alias guessing")
    parser.add_argument("--run-alias", required=True, help="New directory name; isolate model/effort/endpoint/budget")
    parser.add_argument("--api-mode", choices=("chat", "responses"), default="chat")
    parser.add_argument("--max-output-tokens", type=int, default=65536)
    parser.add_argument("--reasoning-effort", default=None, help="Omit to use provider default")
    parser.add_argument("--smoke", type=int, choices=(5,), help="The fixed U/U/E/T/G smoke subset")
    parser.add_argument("--resume", action="store_true", help="Reuse terminal records, including length; retry ERROR")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--connect-timeout", type=float, default=30)
    parser.add_argument("--read-timeout", type=float, default=3600,
                        help="Non-streaming read timeout in seconds, default one hour")
    parser.add_argument("--max-retries", type=int, default=3, help="Retries for network/408/429/5xx; no token reduction")
    parser.add_argument("--dry-run", action="store_true", help="Validate benchmark/payload; no API key/HTTP/output files")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", args.run_alias):
        parser.error("--run-alias must be 1-100 safe letters/digits/._- and start with a letter/digit")
    if (args.max_output_tokens < 1 or args.concurrency < 1 or args.concurrency > 64
            or args.max_retries < 0 or args.connect_timeout <= 0 or args.read_timeout <= 0):
        parser.error("Positive token/timeouts, concurrency 1..64, and max-retries >= 0 required")
    if not args.model.strip() or (args.reasoning_effort is not None and not args.reasoning_effort.strip()):
        parser.error("Model and optional reasoning effort must not be empty")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    rows, source = load_benchmark()
    by_id = {r["item_id"]: r for r in rows}
    selected = [by_id[i] for i in SMOKE_IDS] if args.smoke else rows
    url = endpoint(os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1", args.api_mode)
    config = {"requested_model": args.model, "api_mode": args.api_mode, "endpoint": url,
              "max_output_tokens": args.max_output_tokens, "reasoning_effort": args.reasoning_effort,
              "temperature_policy": "omitted", "tools": "disabled",
              "benchmark_sha256_lf": source["sha256_lf"], "protocol_version": 1}
    fingerprint = hashlib.sha256(canonical(config)).hexdigest()
    if args.dry_run:
        for row in selected:
            build_payload(row, args.model, args.api_mode, args.max_output_tokens, args.reasoning_effort)
        print(json.dumps({"mode": "dry-run", "api_calls": 0, "benchmark": source,
                          "selected": len(selected), "sample_ids": [r["item_id"] for r in selected[:5]],
                          "config": config}, ensure_ascii=False, indent=2))
        return 0
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set OPENAI_API_KEY in the environment; this script never reads .env")
    directory = OUTPUT_ROOT / args.run_alias
    if directory.is_symlink() or (directory.exists() and directory.resolve().parent != OUTPUT_ROOT.resolve()):
        raise ValueError("Output alias must be a real directory directly inside outputs/v1.8")
    if directory.exists() and not args.resume:
        raise ValueError("Output alias already exists; use --resume with identical model/API/effort/budget")
    if directory.exists():
        meta = json.loads((directory / "run_meta.json").read_text(encoding="utf-8"))
        if meta.get("run_fingerprint") != fingerprint:
            raise ValueError("Resume configuration mismatch; use a NEW --run-alias")
    else:
        directory.mkdir(parents=True)
        meta = {"created_at": now(), "run_alias": args.run_alias,
                "run_fingerprint": fingerprint, "config": config, "invocations": []}
    # An exclusive process lock prevents two concurrent resumptions corrupting results.
    lock = directory / ".runner.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError("Run is locked; verify no runner is alive before removing a stale .runner.lock") from None
    stop = threading.Event()
    invocation = {"started_at": now(), "git_commit": git_head(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "scope": "smoke5" if args.smoke else "full1078", "selected_count": len(selected),
                  "resume": args.resume, "concurrency": args.concurrency,
                  "connect_timeout": args.connect_timeout, "read_timeout": args.read_timeout,
                  "max_retries": args.max_retries, "wire_requests": 0, "cache_hits": 0}
    exit_code = 1
    executor = None
    try:
        with os.fdopen(fd, "w", encoding="ascii") as handle:
            handle.write(str(os.getpid()))
        (directory / "records").mkdir(exist_ok=True)
        pending = []
        for row in selected:
            if reusable(read_record(directory, row, fingerprint)):
                invocation["cache_hits"] += 1
            else:
                pending.append(row)
        meta["invocations"].append(invocation)
        meta.update(benchmark=source, updated_at=now(), status="running")
        atomic_json(directory / "run_meta.json", meta)
        print(f"v1.8 hash verified; selected={len(selected)}, cached={invocation['cache_hits']}, "
              f"pending={len(pending)}, output={directory}", flush=True)
        executor = futures.ThreadPoolExecutor(max_workers=args.concurrency)
        jobs = {}
        source_iter = iter(pending)

        def submit_next():
            row = next(source_iter, None)
            if row is not None and not stop.is_set():
                job = executor.submit(run_item, row, args, url, key, fingerprint, stop)
                jobs[job] = row

        for _ in range(args.concurrency):
            submit_next()
        while jobs:
            done, _ = futures.wait(jobs, return_when=futures.FIRST_COMPLETED)
            # Persist the whole completed batch BEFORE any more submissions/fail-fast.
            for job in done:
                row = jobs.pop(job)
                record = job.result()
                atomic_json(record_path(directory, row["item_id"]), record)
                invocation["wire_requests"] += record["wire_requests"]
                print(f"{row['item_id']}: {record['status']} finish={record.get('finish_reason')} "
                      f"usage_missing={record.get('usage_missing_fields', [])}", flush=True)
                if record["status"] == "ERROR":
                    print(f"ERROR {record.get('http_status')}: {record.get('error', '')}", file=sys.stderr, flush=True)
            atomic_json(directory / "run_meta.json", meta)
            for _ in done:
                submit_next()
        exit_code = 0 if not stop.is_set() else 2
    except KeyboardInterrupt:
        stop.set()
        exit_code = 130
        print("Interrupted; saving completed/in-flight records before exit. Resume with the same alias.", file=sys.stderr)
    finally:
        try:
            if executor is not None:
                # Submitted work is bounded to concurrency; retain paid in-flight results.
                executor.shutdown(wait=True, cancel_futures=True)
                for job, row in list(jobs.items()):
                    if not job.cancelled() and job.done() and job.exception() is None:
                        record = job.result()
                        atomic_json(record_path(directory, row["item_id"]), record)
                        invocation["wire_requests"] += record["wire_requests"]
            summary = export_predictions(directory, rows, fingerprint)
            unresolved = sum(not reusable(read_record(directory, row, fingerprint)) for row in selected)
            if unresolved and exit_code == 0:
                exit_code = 2
            invocation.update(finished_at=now(), exit_code=exit_code, unresolved_selected=unresolved)
            meta.update(updated_at=now(), summary=summary,
                        status="complete" if summary["ok"] == 1078 else "partial")
            atomic_json(directory / "run_meta.json", meta)
            print(json.dumps({"exit_code": exit_code, "unresolved_selected": unresolved,
                              "summary": summary}, ensure_ascii=False, indent=2))
        finally:
            lock.unlink(missing_ok=True)
    return exit_code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError) as error:
        # Never emit environment variables or tracebacks containing request credentials.
        print("ERROR: " + redact(str(error), os.environ.get("OPENAI_API_KEY", "")), file=sys.stderr)
        raise SystemExit(2)
