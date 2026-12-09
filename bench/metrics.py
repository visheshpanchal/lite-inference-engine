"""
Benchmark metrics computed from per-request RequestMetrics.

Timestamps recorded per request (see bench/data_models.py):
    t_send    - request handed to the scheduler
    t_process - prefill started (request left the waiting queue)
    t_1       - first output token ready
    t_i       - timestamp of every output token
    t_n       - last output token ready
    t_end     - request freed from its slot
    n_out     - number of output tokens

Per-request metrics:
    queue = t_process - t_send          time spent waiting for a free slot
    ttft  = t_1 - t_send                time to first token (includes queue)
    tpot  = (t_n - t_1) / (n_out - 1)   avg time per output token after the first
    itl   = diff(t_i)                   gaps between consecutive tokens
    e2e   = t_end - t_send              end-to-end latency

Run-level metrics:
    throughput = sum(n_out) / (max(t_end) - min(t_send))   output tokens / s
"""
from dataclasses import dataclass, field

import numpy as np

from bench.data_models import RequestMetrics

LATENCY_KEYS = ("queue", "ttft", "tpot", "itl", "e2e")


@dataclass
class RequestStats:
    """Derived metrics of one request; times in seconds, relative to the run start (t0)."""
    index: int
    n_out: int
    queue: float
    ttft: float
    tpot: float
    e2e: float
    itl: np.ndarray = field(repr=False)
    # Timeline (relative to t0), used for the Gantt chart
    start: float = 0.0     # t_send
    process: float = 0.0   # t_process
    first: float = 0.0     # t_1
    end: float = 0.0       # t_end
    token_times: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)


class Metrics:
    def __init__(self, metrics: list[RequestMetrics]):
        # Drop requests that never produced a token (e.g. long_prompt rejections)
        self.metrics = [m for m in metrics if m.n_out > 0]
        self.skipped = len(metrics) - len(self.metrics)
        self.t0 = min((m.t_send for m in self.metrics), default=0.0)
        self.requests: list[RequestStats] = []
        self.out: dict = {}

    def request_stats(self, i: int, m: RequestMetrics) -> RequestStats:
        t_i = np.asarray(m.t_i, dtype=np.float64)
        tpot = (m.t_n - m.t_1) / (m.n_out - 1) if m.n_out > 1 else np.nan
        return RequestStats(
            index=i,
            n_out=m.n_out,
            queue=m.t_process - m.t_send,
            ttft=m.t_1 - m.t_send,
            tpot=tpot,
            e2e=m.t_end - m.t_send,
            itl=np.diff(t_i),
            start=m.t_send - self.t0,
            process=m.t_process - self.t0,
            first=m.t_1 - self.t0,
            end=m.t_end - self.t0,
            token_times=t_i - self.t0,
        )

    def stats(self, name: str, values: np.ndarray):
        self.out[name] = values
        if values.size == 0 or np.all(np.isnan(values)):
            return
        self.out[f"{name}_avg"] = float(np.nanmean(values))
        self.out[f"{name}_p50"] = float(np.nanpercentile(values, 50))
        self.out[f"{name}_p99"] = float(np.nanpercentile(values, 99))

    def compute(self) -> dict:
        self.requests = [self.request_stats(i, m) for i, m in enumerate(self.metrics)]
        if not self.requests:
            return self.out

        for key in ("queue", "ttft", "tpot", "e2e"):
            self.stats(key, np.array([getattr(r, key) for r in self.requests]))
        self.stats("itl", np.concatenate([r.itl for r in self.requests]))

        total_tokens = sum(r.n_out for r in self.requests)
        wall = max(r.end for r in self.requests)  # t0 is min(t_send)
        self.out["num_requests"] = len(self.requests)
        self.out["skipped"] = self.skipped
        self.out["total_tokens"] = total_tokens
        self.out["wall_time"] = wall
        self.out["throughput"] = total_tokens / wall if wall > 0 else np.nan
        self.out["requests"] = self.requests
        return self.out

    def table(self) -> list[dict]:
        """One row per request (ms), handy for printing or pandas.DataFrame(...)."""
        if not self.requests:
            self.compute()
        return [
            {"request": r.index, "n_out": r.n_out,
             **{k: getattr(r, k) * 1000 for k in ("queue", "ttft", "tpot", "e2e")}}
            for r in self.requests
        ]
