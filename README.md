# LatentRT

**A lightweight execution engine for predictive world models.**

LatentRT runs learned dynamics models, $z_{t+1} = f_\theta(z_t, a_t)$, as multi-step,
multi-candidate rollouts on constrained hardware. It runs from bare-metal microcontrollers
to Linux single-board computers. The application controls how much memory and compute
LatentRT uses.

> Status: early development (pre-v0.1). The public API in
> [`core/include/latentrt/lrt.h`](core/include/latentrt/lrt.h) is a draft contract.
> Implementation is in progress.

## Core ideas

- **Prediction job, not tensor.** A job takes an initial state, a dynamics model, N
  candidate action sequences, a horizon and a cost function. It returns the best
  completed candidate.
- **Cooperative rollouts.** Jobs execute in budgeted chunks (`lrt_job_step`) between
  other work in the application's main loop. Results are bit-identical however the
  work is chunked.
- **Static memory.** No heap. The application provides an arena whose size is known
  before the job starts.
- **Anytime results.** The best *completed* candidate is available at any point, even
  after cancellation.

LatentRT executes predictions. It never commands actuators: control and safety stay
with the application.

## Layout

```
core/       C11 runtime (public API in core/include/latentrt/lrt.h)
tests/      tests
```

More components (planner, Python exporter, examples) will be added as milestones
are reached.

## License

Apache-2.0. See [LICENSE](LICENSE).
