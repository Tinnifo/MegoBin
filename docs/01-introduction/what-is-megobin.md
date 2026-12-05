# What MegoBin is

MegoBin is a modular pipeline for metagenomic binning. Every slot can be swapped in YAML.

```
Dataset → features → embedder → filter → binner → [refiner] → bins/
                       ↑
          Sampler + Encoder + Loss + Trainer (Optimizer, Scheduler, Logger)

bins/ → python -m megobin.evaluate → completeness / contamination
```

- The encoder turns features into embeddings.
- The binner turns embeddings into cluster labels.
- The evaluator is a separate entry point (`python -m megobin.evaluate`) that takes a bins directory and returns completeness and contamination ([CheckM2](https://github.com/chklovski/CheckM2)). It is not part of the method run, so every method is judged the same way.

A run is a DAG of stages that declare their `needs` and `provides`. MegoBin resolves the order from the target and checks all contracts before it computes anything. See [Contracts and stages](../03-architecture/contracts-and-stages.md).

Run an experiment:

```bash
python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan
```

Swap a component:

```bash
python megobin/pipeline.py --config-name experiment/uncertain_gen_dbscan \
  binner=dbscan_ensemble filter=uncertainty
```

Adding a new encoder, loss or binner takes one Python file, one YAML file and one test. Two notebooks walk through a new binner and a new loss from start to finish: see [the notebooks](../04-tutorials/notebooks.md).
