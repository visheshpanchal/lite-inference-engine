import random

from bench.graph import Graph
from bench.metrics import Metrics
from bench.scheduler import ContinuousBatchScheduler, ContinuousBatchConfig
from model.config import Config as ModelConfig
from prompts import any_prompt

RANDOM_RNG = random.Random(42)


def main():
    model_config = ModelConfig()
    scheduler_config = ContinuousBatchConfig()
    scheduler = ContinuousBatchScheduler(model_config, scheduler_config)

    prompts = any_prompt(RANDOM_RNG, 100)
    scheduler.add_requests(prompts)

    while scheduler.wait():
        chunks = scheduler.get_chunk_batch()
        for c in chunks:
            if c.finished:
                print(f"[req {c.request_id}] finished ({c.finish_reason})")

    for req in sorted(scheduler.finished, key=lambda r: r.request_id):
        print(f"Request: {req.request_id} ({len(req.output_token_ids)} tokens, {req.finish_reason})")

    finished = sorted(scheduler.finished, key=lambda r: r.request_id)
    metrics = Metrics([r.metrics for r in finished])
    out = metrics.compute()
    print(f"graph saved to {Graph(out).save('v2_continuous_batch.png')}")


if __name__ == "__main__":
    main()
