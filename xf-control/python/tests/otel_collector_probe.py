"""Opt-in loopback export check. Requires grpcio and opentelemetry-proto."""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
import urllib.error

import grpc
from opentelemetry.proto.collector.trace.v1 import trace_service_pb2 as traces
from opentelemetry.proto.collector.metrics.v1 import metrics_service_pb2 as metrics

HOST = "127.0.0.1"
TOKEN = "collector-only-dummy"
SERVICES = {"trace": ("Trace", traces), "metrics": ("Metrics", metrics)}
ROOT = Path(__file__).resolve().parents[2]


class Collector:
    def __init__(self):
        self.items = []
        self.lock = threading.Lock()

    def accept(self, kind, raw, authorization):
        name, module = SERVICES[kind]
        decoded = getattr(module, f"Export{name}ServiceRequest").FromString(raw)
        with self.lock:
            self.items.append((kind, decoded, authorization == "Bearer " + TOKEN))
        return b""

    @contextlib.contextmanager
    def serve(self, protocol):
        if protocol == "grpc":
            server = grpc.server(ThreadPoolExecutor(max_workers=2))
            for kind, (name, _) in SERVICES.items():
                def receive(raw, ctx, signal=kind):
                    return self.accept(signal, raw, dict(ctx.invocation_metadata()).get("authorization"))
                service = f"opentelemetry.proto.collector.{kind}.v1.{name}Service"
                handler = grpc.unary_unary_rpc_method_handler(receive)
                server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(service, {"Export": handler}),))
            port = server.add_insecure_port(HOST + ":0")
            server.start()
            try:
                yield port
            finally:
                server.stop(0).wait()
            return

        collector = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                assert self.headers["Content-Type"] == "application/x-protobuf"
                kind = {"/custom-traces": "trace", "/v1/metrics": "metrics"}[self.path]
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                collector.accept(kind, raw, self.headers.get("Authorization"))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-protobuf")
                self.send_header("Content-Length", "0")
                self.end_headers()

        with ThreadingHTTPServer((HOST, 0), Handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                yield server.server_port
            finally:
                server.shutdown()

    def check(self, gpu, mode):
        with self.lock:
            items = self.items.copy()
        if mode in ("off", "invalid"):
            assert not items, "unexpected telemetry"
            return
        assert items and all(item[2] for item in items), "missing export or incorrect headers"
        spans, names, used = [], set(), []
        for kind, data, _ in items:
            assert "private-canary" not in str(data) and TOKEN not in str(data)
            if kind == "trace":
                for resource in data.resource_spans:
                    assert any(a.key == "service.name" and a.value.string_value == "xinference"
                               for a in resource.resource.attributes)
                    spans.extend(s for scope in resource.scope_spans for s in scope.spans)
            else:
                for resource in data.resource_metrics:
                    for scope in resource.scope_metrics:
                        for signal in scope.metrics:
                            names.add(signal.name)
                            if signal.name == "xinference.worker.gpu.memory.used":
                                used.extend(point.as_int for point in signal.gauge.data_points)
        routes = [s.name for s in spans]
        print("routes", sorted(set(routes)), "signals", sorted(names), flush=True)
        if mode == "metrics-only":
            assert not routes, "zero sampling must not export spans"
        else:
            assert "GET /status" in routes and "DELETE /v1/clusters" in routes
        assert all(s.end_time_unix_nano >= s.start_time_unix_nano for s in spans)
        assert {"xinference.worker.cpu.count", "xinference.worker.memory.used",
                "http.server.request.duration", "xinference.api.requests"} <= names
        if gpu:
            assert "POST /v1/chat/completions" in routes
            assert "DELETE /v1/models/:model_uid" in routes or any(
                s.startswith("DELETE /v1/models/") and "private-canary" not in s for s in routes)
            assert used and max(used) - min(used) > 256 * 1024**2
            print("gpu_used_min_max_MiB", min(used)//1024**2, max(used)//1024**2)


def run(args):
    collector = Collector()
    with tempfile.TemporaryDirectory() as home, collector.serve(args.protocol) as receiver:
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            port = sock.getsockname()[1]
        assert 9997 not in (port, receiver)
        endpoint = f"http://{HOST}:{receiver}"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("XF_", "XINFERENCE_", "OTEL_"))}
        env.update(XINFERENCE_HOME=home, XINFERENCE_ENABLE_OTEL="true",
                   XINFERENCE_OTLP_BASE_ENDPOINT=endpoint, XINFERENCE_OTLP_API_KEY=TOKEN,
                   XINFERENCE_OTEL_SAMPLING_RATE="1", XINFERENCE_OTEL_METRIC_EXPORT_INTERVAL="500",
                   XINFERENCE_OTEL_BATCH_EXPORT_SCHEDULE_DELAY="60000" if not args.gpu else "500",
                   XINFERENCE_OTEL_EXPORTER_OTLP_PROTOCOL=args.protocol,
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HOME=home + "/hf",
                   MODELSCOPE_CACHE=home + "/ms", PYTHONDONTWRITEBYTECODE="1")
        if args.protocol != "grpc":
            env["XINFERENCE_OTLP_TRACE_ENDPOINT"] = endpoint + "/custom-traces"
        if args.mode == "off":
            env["XINFERENCE_ENABLE_OTEL"] = "false"
        if args.mode == "invalid":
            env["XINFERENCE_OTLP_TRACE_ENDPOINT"] = "invalid-endpoint"
        if args.mode == "metrics-only":
            env["XINFERENCE_OTEL_SAMPLING_RATE"] = "0"
        cmd = [str(args.binary.resolve()), "-H", HOST, "-p", str(port), "--no-auth",
               "--xinference-home", home, "--model-dir", str(ROOT.parent / "xinference/model"),
               "--adapter-dir", str(ROOT / "python"), "--fallback-venv", str(args.venv.resolve())]
        if args.gpu:
            assert args.cache and args.virtualenvs and args.cache.is_dir() and args.virtualenvs.is_dir()
            env.update(XINFERENCE_VIRTUAL_ENV_DIR=str(args.virtualenvs.resolve()),
                       XINFERENCE_ABI_BASE_312=str(args.venv.resolve() / "Lib/site-packages"))
            cmd.extend(["--cache-dir", str(args.cache.resolve())])
        else:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        def request(path, method="GET", data=None):
            req = urllib.request.Request(f"http://{HOST}:{port}" + path,
                        data=json.dumps(data).encode() if data else None, method=method,
                        headers={"Content-Type": "application/json"})
            try:
                with opener.open(req, timeout=180) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                print("isolated request failed", error.code, error.read()[:300])
                raise
        with subprocess.Popen(cmd, env=env, cwd=home, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as child:
            ready = False
            try:
                for _ in range(100):
                    if child.poll() is not None:
                        raise RuntimeError("isolated server exited")
                    try:
                        request("/status?test=private-canary")
                        ready = True
                        break
                    except OSError:
                        time.sleep(0.1)
                assert ready
                config = json.loads(request("/v1/cluster/observability_settings"))
                assert config["runtime_enable_otel"] == (args.mode != "off")
                assert bool(config["restart_error"]) == (args.mode == "invalid")
                assert config["restart_required"] == (args.mode == "invalid")
                assert TOKEN not in str(config)
                time.sleep(1.2)
                if args.gpu:
                    uid = "private-canary"
                    request("/v1/models", "POST", dict(model_uid=uid, model_name="Hy-MT2-1.8B",
                        model_type="LLM", model_engine="llama.cpp", model_format="ggufv2",
                        model_size_in_billions=2, quantization="Q4_K_M", download_hub="modelscope",
                        replica=1, n_gpu=1, gpu_idx=["0"], enable_virtual_env=True, n_ctx=512,
                        n_gpu_layers=-1, n_parallel=1))
                    try:
                        time.sleep(1.2)
                        raw = request("/v1/chat/completions", "POST", dict(model=uid, stream=True,
                            messages=[dict(role="user", content="Translate hello to Chinese.")], max_tokens=12))
                        assert b"[DONE]" in raw and b"content" in raw
                        print("SSE bytes", len(raw))
                    finally:
                        request("/v1/models/" + uid, "DELETE")
            finally:
                if ready and child.poll() is None:
                    with contextlib.suppress(OSError):
                        request("/v1/clusters", "DELETE")
                try:
                    child.wait(timeout=20 if ready else 1)
                except subprocess.TimeoutExpired:
                    child.kill()
                    raise
            assert child.returncode == 0
        collector.check(args.gpu, args.mode)
    print(args.protocol, args.mode, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--protocol", choices=["grpc", "http/protobuf"], required=True)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--virtualenvs", type=Path)
    parser.add_argument("--mode", choices=["full", "off", "invalid", "metrics-only"], default="full")
    opts = parser.parse_args()
    if opts.gpu and opts.mode != "full":
        parser.error("--gpu requires full telemetry")
    run(opts)
