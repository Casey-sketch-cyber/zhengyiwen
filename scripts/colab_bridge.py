"""Google Colab 远端 MCP 桥接命令行工具。

通过本机已授权的 Google Cloud CLI (ADC) 获取短期 OAuth 访问令牌，
向官方 Colab MCP 端点发送 JSON-RPC 指令或通过临时代理传输文件。
全程不打印、不落盘任何访问令牌或凭据。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

ENDPOINT = "https://colaboratory.googleapis.com/mcp"
GOOGLE_RUNTIME_SUFFIXES = (
    ".google.com",
    ".googleusercontent.com",
    ".colabusercontent.com",
    ".r.colab.dev",
)
CHUNK = 6 * 1024 * 1024


def access_token() -> str:
    """调用本地已授权 gcloud 获取短期 ADC OAuth 访问令牌。"""
    gcloud = os.environ.get("COLAB_GCLOUD") or shutil.which("gcloud")
    if not gcloud:
        raise RuntimeError("请先安装 Google Cloud CLI 或设置环境变量 COLAB_GCLOUD。")
    result = subprocess.run(
        [gcloud, "auth", "application-default", "print-access-token"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    token = result.stdout.strip()
    if result.returncode or not re.fullmatch(r"[A-Za-z0-9_.~/+=-]{20,}", token):
        raise RuntimeError("ADC 无法提供有效令牌，请检查本机已授权的 gcloud 配置。")
    return token


def parse_mcp(body: str, token: str) -> dict:
    """解析 Colab MCP 返回的 JSON 或 SSE 事件流，同时脱敏所有潜在令牌。"""
    events = [json.loads(line[5:]) for line in body.splitlines() if line.startswith("data:")]
    reply = (
        next((event for event in reversed(events) if event.get("id") == 1), None)
        if events
        else json.loads(body)
    )
    if reply is None:
        raise RuntimeError("Colab 仅返回进度事件，未返回最终 MCP 响应。")
    result = reply.get("result", {})
    if "error" in reply or result.get("isError"):
        detail = reply.get("error") or [x.get("text", "") for x in result.get("content", [])]
        safe = json.dumps(detail, ensure_ascii=True).replace(token, "[redacted]")
        safe = re.sub(r"https?://[^ \"\\]+", "[URL]", safe)
        safe = re.sub(r"ya29\.[A-Za-z0-9_.~-]+", "[redacted]", safe)
        raise RuntimeError(f"Colab 工具调用失败: {safe[:1100]}")
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    for item in result.get("content", []):
        if item.get("type") == "text":
            try:
                value = json.loads(item.get("text", ""))
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return result


def mcp_call(name: str, arguments: dict | None = None, timeout: int = 45) -> dict:
    """发送单次 Colab MCP tools/call JSON-RPC 请求。"""
    project = os.environ.get("COLAB_QUOTA_PROJECT", "").strip()
    if not project:
        raise RuntimeError("请设置环境变量 COLAB_QUOTA_PROJECT 为已授权的 Google Cloud 项目 ID。")
    token = access_token()
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            }
        ).encode(),
        headers={
            "Authorization": f"Bearer {token}",
            "x-goog-user-project": project,
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return parse_mcp(response.read().decode("utf-8"), token)
    except urllib.error.HTTPError as error:
        try:
            info = json.loads(error.read(16000)).get("error", {})
            labels = [info.get("status", ""), *(x.get("reason", "") for x in info.get("details", []))]
        except (AttributeError, ValueError, TypeError):
            labels = []
        labels = [
            label for label in labels if isinstance(label, str) and re.fullmatch("[A-Z0-9_]+", label)
        ]
        raise RuntimeError(f"Colab {name} HTTP {error.code} {' '.join(labels)}".strip()) from None


def runtime_profile(info: dict) -> dict:
    """仅保留运行时非敏感摘要字段（过滤连接 token）。"""
    return {k: info[k] for k in ("name", "runtimeSpec", "version") if k in info}


def validate_remote_content_path(path: str) -> list[str]:
    """校验远端路径必须位于 Colab VM 的 /content 之下且不含目录穿越。"""
    parts = path.strip("/").split("/")
    if (
        len(parts) < 2
        or parts[0] != "content"
        or any(p in ("", ".", "..") or "\\" in p for p in parts)
    ):
        raise ValueError("远端路径必须位于 Colab VM 的 content/ 目录下，且不能包含相对穿越。")
    return parts


def proxy(method: str, runtime: str, path: str, body: dict | None = None) -> bytes:
    """通过临时文件代理在 Colab VM 与本机之间读写文件。"""
    parts = validate_remote_content_path(path)
    info = mcp_call("get_runtime", {"name": runtime})["connectionInfo"]
    url = urllib.parse.urlsplit(info["url"])
    if (
        url.scheme != "https"
        or not url.hostname
        or not url.hostname.endswith(GOOGLE_RUNTIME_SUFFIXES)
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise RuntimeError("Colab 文件代理 URL 不在受信任的 Google 域名后缀下。")
    route = "/files/" if method == "GET" else "/api/contents/"
    request = urllib.request.Request(
        info["url"].rstrip("/") + route + "/".join(urllib.parse.quote(x, safe="") for x in parts),
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "X-Colab-Runtime-Proxy-Token": info["token"],
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Colab 文件代理 {method} HTTP {error.code}") from None


def upload(runtime: str, local: Path, remote: str) -> None:
    """将本地文件按 6 MiB 分块上传至 Colab VM。"""
    with local.open("rb") as stream:
        if local.stat().st_size <= CHUNK:
            body = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(stream.read()).decode(),
            }
            proxy("PUT", runtime, remote, body)
            return
        current = stream.read(CHUNK)
        index = 1
        while current:
            following = stream.read(CHUNK)
            body = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(current).decode(),
                "chunk": index if following else -1,
            }
            proxy("PUT", runtime, remote, body)
            current = following
            index += 1


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="op", required=True)
    for name in ("check", "specs", "runtimes"):
        ops.add_parser(name)
    for name in ("runtime", "sessions", "session"):
        item = ops.add_parser(name)
        item.add_argument("runtime", help="运行时资源名，如 runtimes/my-runtime")
        if name == "session":
            item.add_argument("session_id")
    create = ops.add_parser("create")
    create.add_argument("runtime_id")
    create.add_argument("request_id", help="用于幂等重试的 UUID")
    create.add_argument("--accelerator", required=True, help="specs 中的合法加速器，或 NONE")
    create.add_argument("--shape", required=True, help="specs 中的合法规格，如 SHAPE_HIGHMEM")
    run = ops.add_parser("run")
    run.add_argument("session", help="完整会话资源名")
    run.add_argument("script", type=Path)
    run.add_argument("--execution-id", help="仅在重连中断调用时复用")
    for name in ("mkdir", "upload", "download"):
        item = ops.add_parser(name)
        item.add_argument("runtime")
        item.add_argument("remote")
        if name != "mkdir":
            item.add_argument("local", type=Path)
        if name == "download":
            item.add_argument("--sha256")
            item.add_argument("--overwrite", action="store_true", help="允许覆盖已有本地文件")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口。"""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.op == "check":
        result: object = mcp_call("get_subscription")
    elif args.op == "specs":
        result = mcp_call("list_runtime_specs")
    elif args.op == "runtimes":
        result = [runtime_profile(row) for row in mcp_call("list_runtimes").get("runtimes", [])]
    elif args.op == "runtime":
        result = runtime_profile(mcp_call("get_runtime", {"name": args.runtime}))
    elif args.op in ("session", "sessions"):
        query = {"parent": args.runtime}
        if args.op == "session":
            query["sessionId"] = args.session_id
        result = mcp_call(
            "create_session" if args.op == "session" else "list_sessions", query, timeout=100
        )
    elif args.op == "create":
        spec = {
            "variant": "VARIANT_CPU" if args.accelerator == "NONE" else "VARIANT_GPU",
            "accelerator": args.accelerator,
            "shape": args.shape,
        }
        result = runtime_profile(
            mcp_call(
                "create_runtime",
                {
                    "runtimeId": args.runtime_id,
                    "requestId": args.request_id,
                    "runtime": {"runtimeSpec": spec},
                },
                timeout=200,
            )
        )
    elif args.op == "run":
        execution_id = args.execution_id or str(uuid4())
        print(f"Execution ID {execution_id}", file=sys.stderr, flush=True)
        data = mcp_call(
            "execute_code",
            {
                "session": args.session,
                "executionId": execution_id,
                "code": args.script.read_text(encoding="utf-8-sig"),
            },
            timeout=630,
        )
        result = {
            k: data[k]
            for k in ("stdout", "stderr", "result", "executionError", "outputTruncated")
            if k in data
        }
        print(json.dumps(result, ensure_ascii=True))
        return 1 if data.get("executionError") else 0
    elif args.op == "mkdir":
        proxy("PUT", args.runtime, args.remote, {"type": "directory"})
        result = {"directory": args.remote}
    elif args.op == "upload":
        upload(args.runtime, args.local, args.remote)
        result = {"uploaded": args.local.name, "bytes": args.local.stat().st_size}
    else:
        local = args.local.resolve()
        data_bytes = proxy("GET", args.runtime, args.remote)
        digest = sha256(data_bytes).hexdigest()
        if args.sha256 and digest != args.sha256.lower():
            raise ValueError("下载文件的 SHA-256 校验不匹配。")
        local.parent.mkdir(parents=True, exist_ok=True)
        mode = "wb" if args.overwrite else "xb"
        with local.open(mode) as handle:
            handle.write(data_bytes)
        result = {"downloaded": local.name, "bytes": len(data_bytes), "sha256": digest}
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from None
