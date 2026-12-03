from bench.graph import Graph

from bench.inference import Inference
from bench.engine import Engine
from model.config import Config
from bench.metrics import Metrics

GLOBAL_METRICS = dict()

def main():
    config = Config()
    inference = Inference(config, GLOBAL_METRICS)
    engine = Engine(config)
    engine.add_prompt("Hello world")
    engine.add_prompt("I want good programming language to start coding.")
    inference.process(engine)

    # Metrics
    metrics = Metrics(GLOBAL_METRICS, engine.get_batch_size())
    out = metrics.compute()
    graph = Graph(out)
    graph.save("base.png")

if __name__ == "__main__":
    main()