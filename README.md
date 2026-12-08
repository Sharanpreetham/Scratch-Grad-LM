# Backprop, by Hand

![Values flow forward through a scalar example and gradients flow backward](docs/cover.png)

A character-level MLP used as a microscope for the chain rule. The backward pass is derived tensor by tensor and compared with PyTorch autograd.

**[Get the browser explorer](docs/index.html)** · **[Read the notebook](Automatore.ipynb)** · **[See the project collection](https://github.com/Sharanpreetham/SharanPreetham)**

To run the browser explorer, download this repository and open `docs/index.html`. It uses small examples you can change and replay.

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

<details>
<summary>Move the scalar into tanh saturation</summary>

Adjust the inputs until tanh is close to either extreme. Inspect how the local derivative shrinks and affects the gradients further back.

</details>

## Learning context

This is a learning implementation in the progression covered by Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) and [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The repository demonstrates implementation practice and investigation; it is not presented as a novel architecture. External datasets and dependencies retain their own terms.
