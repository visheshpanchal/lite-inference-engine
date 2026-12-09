# Inference Engine

## Stage

- Simple inference - 74 tok/s 
- With KV Cache - 141 tok/s
- Simple Continuous batch implementation - 181 tok/s



Notes: I am trying to increase throughput of tokens. TTFT I am voiding because it counts queue time and I am putting 100
requests so per batch it will take max 16 requests so maybe TTFT we will get high.