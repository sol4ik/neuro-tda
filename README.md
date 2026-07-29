# neuro-tda

Topologically regularized training of vision models for improved alignment with the ventral stream of macaque monkey brains.

## Local Development Setup

**Prerequisites:** Python 3.12+, [Poetry](https://python-poetry.org/docs/#installation)

```bash
git clone <repo-url>
cd neuro-tda
```

```bash
poetry install
```

```bash
poetry shell
```

### PyTorch with CUDA (optional)

By default Poetry installs the CPU-only torch build. To install a CUDA-enabled build, replace the torch/torchvision wheels after `poetry install`:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
