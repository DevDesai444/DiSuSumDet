# ZeRO-2 notes

Use ZeRO-2 when the model fits in GPU memory but optimizer/gradient state does
not — it shards optimizer states and gradients across ranks while keeping
parameters replicated. Communication overhead is lower than ZeRO-3, so prefer
it for single-node multi-GPU runs on the 1.5B reward model and most SFT runs
of the 3B policy.

To enable CPU offload for the optimizer state, add the following inside
`zero_optimization` in `deepspeed_zero2.json`:

```
"offload_optimizer": { "device": "cpu", "pin_memory": true }
```

Expect a meaningful step-time slowdown but ~30-40% less GPU memory used by
optimizer state. Only reach for offload if a non-offloaded run OOMs.
