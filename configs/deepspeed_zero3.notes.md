# ZeRO-3 notes

ZeRO-3 shards parameters in addition to gradients and optimizer state, so the
peak memory per rank drops roughly linearly with world size. Use it when even
the model weights are too large to replicate, or when you need headroom for
long contexts and larger micro-batches on the 3B policy + critic.

To offload optimizer state to CPU (helps when GPU memory is tight but you have
spare host RAM), add inside `zero_optimization`:

```
"offload_optimizer": { "device": "cpu", "pin_memory": true }
```

For very tight setups you can also offload parameters with
`"offload_param": { "device": "cpu", "pin_memory": true }`, but expect a large
throughput hit. Keep ZeRO-3 for the cases where ZeRO-2 actually OOMs — the
extra all-gathers per layer are not free.
