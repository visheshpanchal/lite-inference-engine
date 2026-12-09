import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from bench.metrics import LATENCY_KEYS, RequestStats

COLORS = {"queue": "#9e9e9e", "prefill": "#f28e2b", "decode": "#4e79a7", "ttft": "#f28e2b", "e2e": "#4e79a7"}


class Graph:
    """Plots the dict returned by Metrics.compute()."""

    def __init__(self, out: dict):
        self.out = out
        self.requests: list[RequestStats] = out.get("requests", [])
        sns.set_theme(style="whitegrid")
        self.fig, self.axes = plt.subplot_mosaic(
            [["load", "load", "cdf"], ["itl_time", "itl_dist", "summary"]],
            figsize=(20, 11),
        )

    def ms(self, key):
        value = self.out.get(key)
        if value is None:
            return None
        return np.asarray(value, dtype=np.float64) * 1000

    def empty(self, ax, title):
        ax.set_title(title)
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])

    def load(self, ax):
        """System state over time: how many requests are queued / prefilling / decoding,
        with output throughput (tok/s) on a second axis. Scales to any number of requests."""
        if not self.requests:
            return self.empty(ax, "Load over time")
        start = np.array([r.start for r in self.requests])
        process = np.array([r.process for r in self.requests])
        first = np.array([r.first for r in self.requests])
        end = np.array([r.end for r in self.requests])
        wall = end.max()

        t = np.linspace(0, wall, 1000)[None, :]
        between = lambda a, b: ((a[:, None] <= t) & (t < b[:, None])).sum(axis=0)
        states = {"queue": between(start, process), "prefill": between(process, first), "decode": between(first, end)}
        ax.stackplot(t[0], *states.values(), labels=[f"{k}" for k in states],
                     colors=[COLORS[k] for k in states], step="post", alpha=0.85)
        ax.set_xlabel("time since first request (s)")
        ax.set_ylabel("requests")
        ax.set_xlim(0, wall)
        ax.set_title("Load over time: request states vs output throughput")

        # Output throughput: tokens emitted per time bin
        tokens = np.concatenate([r.token_times for r in self.requests])
        bin_s = max(wall / 100, 0.1)
        counts, edges = np.histogram(tokens, bins=np.arange(0, wall + bin_s, bin_s))
        ax2 = ax.twinx()
        ax2.plot(edges[:-1] + bin_s / 2, counts / bin_s, color="black", linewidth=1.2, label="throughput")
        ax2.set_ylabel("output tok/s")
        ax2.set_ylim(0, None)
        ax2.grid(False)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right")

    def itl_time(self, ax):
        """ITL against wall clock, with the number of running requests on a second axis."""
        if not self.requests or self.out.get("itl") is None or self.out["itl"].size == 0:
            return self.empty(ax, "ITL over time")
        t = np.concatenate([r.token_times[1:] for r in self.requests])
        itl = np.concatenate([r.itl for r in self.requests]) * 1000
        ax.scatter(t, itl, s=4, alpha=0.4, color=COLORS["decode"], label="ITL")
        ax.set_xlabel("time since first request (s)")
        ax.set_ylabel("ITL (ms)")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_title("ITL over time vs running requests")

        # Running requests = slots in use between t_process and t_end
        events = sorted([(r.process, 1) for r in self.requests] + [(r.end, -1) for r in self.requests])
        times, running = [0.0], [0]
        for when, delta in events:
            times.append(when)
            running.append(running[-1] + delta)
        ax2 = ax.twinx()
        ax2.step(times, running, where="post", color="black", linewidth=1.2, label="running")
        ax2.set_ylabel("running requests")
        ax2.set_ylim(0, max(running) + 1)
        ax2.grid(False)
        lines = ax.get_legend_handles_labels()
        lines2 = ax2.get_legend_handles_labels()
        ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="upper right")

    def itl_dist(self, ax):
        itl = self.ms("itl")
        if itl is None or itl.size == 0:
            return self.empty(ax, "ITL distribution")
        sns.histplot(itl, kde=True, ax=ax, color=COLORS["decode"])
        ax.axvline(self.ms("itl_p50"), color="green", linestyle="--", label=f"p50 {self.ms('itl_p50'):.1f} ms")
        ax.axvline(self.ms("itl_p99"), color="red", linestyle="--", label=f"p99 {self.ms('itl_p99'):.1f} ms")
        ax.set_title("ITL distribution")
        ax.set_xlabel("ms")
        ax.ticklabel_format(axis="x", useOffset=False)
        ax.legend()

    def latency_cdf(self, ax):
        """CDF of queue / TTFT / E2E across requests: read p50/p90/p99 straight off the y axis."""
        if not self.requests:
            return self.empty(ax, "Latency CDF")
        # TTFT ~= queue + prefill, so it usually sits on top of queue: draw it dashed to keep both visible
        for name, style in (("queue", "-"), ("ttft", "--"), ("e2e", "-")):
            sns.ecdfplot([getattr(r, name) for r in self.requests], ax=ax, color=COLORS[name],
                         linestyle=style, linewidth=2, label=name)
        ax.legend(loc="lower right")
        for q in (0.5, 0.9, 0.99):
            ax.axhline(q, color="black", linestyle=":", linewidth=0.8)
            ax.text(1.0, q, f" p{int(q * 100)}", transform=ax.get_yaxis_transform(), va="center", fontsize=9)
        ax.set_xlabel("seconds")
        ax.set_ylabel("fraction of requests")
        ax.set_title("Latency CDF (queue / TTFT / E2E)")

    def summary(self, ax):
        rows = []
        for name in LATENCY_KEYS:
            for stat in ("avg", "p50", "p99"):
                value = self.out.get(f"{name}_{stat}")
                if value is not None and value > 0:
                    rows.append({"metric": name, "stat": stat, "ms": float(value) * 1000})
        if not rows:
            return self.empty(ax, "Latency summary")
        sns.barplot(data=pd.DataFrame(rows), x="metric", y="ms", hue="stat", ax=ax)
        ax.set_yscale("log")
        ax.set_ylabel("ms (log)")
        ax.set_title("Latency summary")

    def title(self):
        o = self.out
        if "throughput" not in o:
            return
        tpot = f"{o['tpot_avg'] * 1000:.2f} ms" if "tpot_avg" in o else "n/a"
        self.fig.suptitle(
            f"{o['num_requests']} requests  |  {o['total_tokens']} tokens in {o['wall_time']:.2f}s  |  "
            f"throughput {o['throughput']:.1f} tok/s  |  avg TPOT {tpot}  |  avg TTFT {o['ttft_avg'] * 1000:.1f} ms",
            fontsize=14,
        )

    def save(self, path="bench/base.png"):
        self.load(self.axes["load"])
        self.latency_cdf(self.axes["cdf"])
        self.itl_time(self.axes["itl_time"])
        self.itl_dist(self.axes["itl_dist"])
        self.summary(self.axes["summary"])
        self.title()
        self.fig.tight_layout()
        self.fig.savefig(path, dpi=150)
        plt.close(self.fig)
        return path
