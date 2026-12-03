import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class Graph:
    def __init__(self, out: dict):
        self.out = out
        sns.set_theme(style="whitegrid")
        self.fig, self.axes = plt.subplot_mosaic(
            [["itl_steps", "itl_dist", "per_request"], ["tpot", "throughput", "summary"]],
            figsize=(18, 10),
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

    def itl_steps(self, ax):
        itl = self.ms("itl")
        if itl is None:
            return self.empty(ax, "ITL per step")
        sns.lineplot(x=np.arange(1, itl.size + 1), y=itl, ax=ax)
        ax.set_title("ITL per step")
        ax.set_xlabel("step")
        ax.set_ylabel("ms")

    def itl_dist(self, ax):
        itl = self.ms("itl")
        if itl is None:
            return self.empty(ax, "ITL distribution")
        sns.histplot(itl, kde=True, ax=ax)
        ax.axvline(self.ms("itl_p50"), color="green", linestyle="--", label="p50")
        ax.axvline(self.ms("itl_p99"), color="red", linestyle="--", label="p99")
        ax.set_title("ITL distribution")
        ax.set_xlabel("ms")
        ax.legend()

    def per_request(self, ax):
        rows = []
        for name in ("ttft", "e2e"):
            values = self.ms(name)
            if values is None:
                continue
            for i, v in enumerate(values):
                rows.append({"request": i, "metric": name, "ms": v})
        if not rows:
            return self.empty(ax, "TTFT vs E2E per request")
        sns.barplot(data=pd.DataFrame(rows), x="request", y="ms", hue="metric", ax=ax)
        ax.set_title("TTFT vs E2E per request")

    def tpot(self, ax):
        value = self.out.get("tpot_avg")
        if value is None:
            return self.empty(ax, "Avg TPOT")
        bars = ax.bar(["avg TPOT"], [float(value) * 1000], color="steelblue", width=0.5)
        ax.bar_label(bars, fmt="%.2f ms")
        ax.set_xlim(-1, 1)
        ax.set_ylim(0, float(value) * 1000 * 1.2)
        ax.set_ylabel("ms")
        ax.set_title("Avg TPOT")

    def throughput(self, ax):
        value = self.out.get("throughput")
        if value is None:
            return self.empty(ax, "Throughput")
        bars = ax.bar(["throughput"], [float(value)], color="darkorange", width=0.5)
        ax.bar_label(bars, fmt="%.1f tok/s")
        ax.set_xlim(-1, 1)
        ax.set_ylim(0, float(value) * 1.2)
        ax.set_ylabel("tokens/s")
        ax.set_title("Throughput")

    def summary(self, ax):
        rows = []
        for name in ("ttft", "tpot", "itl", "e2e"):
            for stat in ("avg", "p50", "p99"):
                value = self.out.get(f"{name}_{stat}")
                if value is not None:
                    rows.append({"metric": name, "stat": stat, "ms": float(value) * 1000})
        if not rows:
            return self.empty(ax, "Latency summary")
        sns.barplot(data=pd.DataFrame(rows), x="metric", y="ms", hue="stat", ax=ax)
        ax.set_yscale("log")
        ax.set_title("Latency summary")

    def save(self, path="bench/base.png"):
        self.itl_steps(self.axes["itl_steps"])
        self.itl_dist(self.axes["itl_dist"])
        self.per_request(self.axes["per_request"])
        self.tpot(self.axes["tpot"])
        self.throughput(self.axes["throughput"])
        self.summary(self.axes["summary"])
        self.fig.tight_layout()
        self.fig.savefig(path, dpi=150)
        plt.close(self.fig)
        return path
