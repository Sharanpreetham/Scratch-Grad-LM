# Backprop, by Hand

![Backprop, by Hand — Trace every derivative back to its source.](docs/banner.svg)

A character-level MLP used as a microscope for the chain rule. The backward pass is derived tensor by tensor and compared with PyTorch autograd.

**[Explore the visual demo](docs/index.html)** · **[Read the notebook](Automatore.ipynb)** · **[See the project collection](https://github.com/Sharanpreetham/SharanPreetham)**

The browser explorer runs locally: download this repository, then open `docs/index.html`. GitHub displays HTML source rather than executing it. The explorer is an educational companion; its toy examples are labelled separately from notebook results.

## What is implemented

The forward graph contains embeddings, a linear layer, manually computed batch normalization, tanh and cross-entropy. The backward pass covers broadcasting, reductions, repeated embedding indices and the variance calculation.

## Run it

Use Python 3.12 in a virtual environment. From this repository's root:

```shell
python -m pip install -r requirements.txt
python prepare_data.py
python -m jupyterlab Automatore.ipynb
```

The dataset is downloaded only by the explicit setup command. It is not bundled in this repository.

## Evidence and limits

The notebook records exact and approximate gradient comparisons for its sampled batch. This establishes a local numerical check, not a general proof or a language-generation benchmark.

The project is a gradient derivation notebook, not a completed training-and-serving system. The browser explorer uses a small scalar chain so each derivative can be inspected directly.



## A useful question to explore

**Where do gradients need to be summed after broadcasting or repeated indexing?** The source and visual explorer show the mechanics behind the answer.

## Learning context

This is a learning implementation in the progression covered by Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The repository demonstrates implementation practice and investigation; it is not presented as a novel architecture. External datasets and dependencies retain their own terms.
