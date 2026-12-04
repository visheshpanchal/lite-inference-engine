import torch

from bench.engine import Engine
from bench.graph import Graph
from bench.inference import Inference
from bench.kv_cache import KVCache, KVCacheConfig
from bench.metrics import Metrics
from model.config import Config

GLOBAL_METRICS = dict()


def main():
    config = Config()
    inference = Inference(config, GLOBAL_METRICS)
    engine = Engine(config)

    engine.add_prompt("Hello world")
    engine.add_prompt("I want good programming language to start coding.")
    cache = KVCache(KVCacheConfig(
        num_layers=config.num_layers,
        batch_size=engine.get_batch_size(),
        num_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        max_seq_len=512,
        device=torch.device(config.device),
        dtype=config.dtype,
    ))
    inference.process(engine, cache)

    # Metrics
    metrics = Metrics(GLOBAL_METRICS, engine.get_batch_size())
    out = metrics.compute()
    graph = Graph(out)
    graph.save("v1_kv_cache_implementation.png")


if __name__ == "__main__":
    main()
