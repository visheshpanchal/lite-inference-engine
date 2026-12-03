"""
t_1 - time the first output token arrives
t_send - time when client send request.
t_i - time when ith token arrives
t_n - time when last token arrives
n_out - number of output tokens
t_end - end of request time
"""
import numpy as np
import torch

class Metrics:
    def __init__(self, metrics: dict[str, torch.Tensor | np.ndarray] , batch_size: int):
        self.metrics = metrics
        self.batch_size = batch_size
        keys = ("t_1", "t_send", "t_i", "t_n", "t_end", "n_out")
        for key in keys:
            if key not in self.metrics:
                print(f"{key} is missing.")

        self.out = {}

    def get(self, key) -> np.ndarray:
        value = self.metrics.get(key)
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            value = value.cpu().numpy()
        return np.asarray(value, dtype=np.float64)

    def stats(self, name, values):
        self.out[name] = values
        self.out[f"{name}_avg"] = np.nanmean(values)
        self.out[f"{name}_p50"] = np.nanpercentile(values, 50)
        self.out[f"{name}_p99"] = np.nanpercentile(values, 99)

    def ttft(self):
        t_1 = self.get("t_1")
        t_send = self.get("t_send")
        if t_1 is not None and t_send is not None:
            self.stats("ttft", np.full(self.batch_size, t_1 - t_send))

    def itl(self):
        t_i = self.get("t_i")
        if t_i is not None and t_i.size > 1:
            self.stats("itl", np.diff(t_i))

    def tpot(self):
        t_1 = self.get("t_1")
        t_n = self.get("t_n")
        n_out = self.get("n_out")
        if t_1 is not None and t_n is not None and n_out is not None:
            tpot = np.full(self.batch_size, np.nan)
            mask = n_out > 1
            tpot[mask] = (t_n[mask] - t_1) / (n_out[mask] - 1)
            self.stats("tpot", tpot)

    def e2e(self):
        t_send = self.get("t_send")
        t_end = self.get("t_end")
        if t_send is not None and t_end is not None:
            self.stats("e2e", np.full(self.batch_size, t_end - t_send))

    def throughput(self):
        t_send = self.get("t_send")
        t_end = self.get("t_end")
        n_out = self.get("n_out")
        if t_send is not None and t_end is not None and n_out is not None:
            self.out["throughput"] = n_out.sum() / (t_end - t_send)

    def compute(self) -> dict:
        self.ttft()
        self.itl()
        self.tpot()
        self.e2e()
        self.throughput()
        return self.out
