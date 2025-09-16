# Evolving Connectivity for Recurrent Spiking Neural Networks Repository

This repository contains the implementation of the paper [Evolving Connectivity for Recurrent Spiking Neural Networks](https://arxiv.org/abs/2305.17650). It includes the Evolutionary Connectivity (EC) algorithm, Recurrent Spiking Neural Networks (RSNN), and the Evolution Strategies (ES) baseline implemented in JAX.

## Getting Started

### Prerequisites

1. **Install JAX with CUDA support** (recommended for GPU acceleration):
   ```bash
   # For CUDA 12
   pip install jax[cuda12_pjrt] -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
   ```

2. **Install W&B** (optional for experiment tracking):
   ```bash
   pip install wandb
   wandb login  # Optional: only needed for experiment tracking
   ```

3. **Install the required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Version Compatibility

This repository has been updated for compatibility with:
- **JAX**: 0.7.1+ (with CUDA 12 PJRT plugin)
- **Flax**: 0.11.2+
- **Brax**: 0.13.0+

### Precautions

- **Brax Version**: This codebase uses Brax 0.13.0, which has updated APIs compared to earlier versions. The physics engine and reward functions remain consistent for reproducibility.
- **Numerical Stochasticity**: Due to the inherent numerical stochasticity in Brax's physics simulations, variations in results can occur even when using a fixed seed.
- **Non-interactive Environments**: The code automatically handles wandb initialization failures in non-interactive environments (e.g., cluster computing) by falling back to console logging.

## Usage

### Quick Start - Fast Testing Mode

For quick validation and testing (recommended for first-time users):

```bash
# Fast testing mode - completes in ~2-5 minutes
python ec.py task=humanoid quick_test=true
```

This mode uses reduced parameters for rapid validation:
- Population size: 100 (vs 10240 in full mode)
- Evaluation size: 20 (vs 128 in full mode)
- Episode length: 100 steps (vs 1000 in full mode)
- Generations: 10 (vs 1000 in full mode)

### Full-Scale Training

For production training and research results:

```bash
# Full-scale training - takes ~2-8 hours
python ec.py task=humanoid
```

### Training EC with RSNN

To set parameters, use the command-line format of [OmegaConf](https://omegaconf.readthedocs.io/en/2.3_branch/usage.html#id15). For example:

```bash
# Basic usage
python ec.py task=humanoid

# With custom parameters
python ec.py task=humanoid es_conf.pop_size=20480 total_generations=2000

# Fast testing with custom parameters
python ec.py task=humanoid quick_test=true es_conf.pop_size=50 total_generations=5
```

### Running experiment sets

To reproduce the Brax locomotion experiments using EC-RSNN:

```
python exp_launcher.py include=conf_experiment/ec_brax.yaml
```

To reproduce the ES experiments:

- Deep RNN (GRU, LSTM)

```
python exp_launcher.py include=conf_experiment/rnn_brax.yaml
```

- Densely weighted RSNN

```
python exp_launcher.py include=conf_experiment/dense_snn_brax.yaml
```

**Note**: The experiment launcher will automatically allocate all idle GPUs on your machine and run experiments in parallel.

### Environment Variables

You can control various aspects of the training process using environment variables:

```bash
# Disable wandb completely (useful for non-interactive environments)
export WANDB_MODE=disabled

# Enable detailed JAX error traces (useful for debugging)
export JAX_TRACEBACK_FILTERING=off

# Set CUDA device (if you have multiple GPUs)
export CUDA_VISIBLE_DEVICES=0
```

### Troubleshooting

#### Common Issues

1. **JAX Installation Issues**:
   ```bash
   # If you encounter JAX installation problems, try:
   pip install --upgrade pip
   pip install jax[cuda12_pjrt] -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
   ```

2. **Wandb Authentication Issues**:
   ```bash
   # If wandb login fails, you can disable it:
   export WANDB_MODE=disabled
   # Or clear existing credentials:
   wandb logout
   ```

3. **CUDA Memory Issues**:
   ```bash
   # Use fast testing mode for limited GPU memory:
   python ec.py task=humanoid quick_test=true
   ```

4. **Non-interactive Environment Issues**:
   - The code automatically handles wandb failures in non-interactive environments
   - If you encounter other issues, try setting `WANDB_MODE=disabled`

## Recent Updates

### Version Compatibility Update (Latest)

This repository has been updated for compatibility with modern JAX/Flax/Brax versions:

- **JAX 0.7.1+**: Updated API calls (`jax.tree_map` → `jax.tree.map`)
- **Flax 0.11.2+**: Fixed recurrent cell initialization
- **Brax 0.13.0+**: Removed deprecated wrappers, using `jax.vmap` directly
- **Fast Testing Mode**: Added `quick_test=true` parameter for quick validation
- **Wandb Fallback**: Automatic fallback for non-interactive environments

### Key Features

- ✅ **Backward Compatible**: Maintains original algorithm logic
- ✅ **Fast Testing**: Quick validation mode for development
- ✅ **Robust Logging**: Works in both interactive and non-interactive environments
- ✅ **Modern Dependencies**: Compatible with latest JAX/Flax/Brax versions
- ✅ **GPU Acceleration**: Full CUDA support with JAX

For detailed changelog, see [CHANGELOG.md](CHANGELOG.md).

## Citation

```
@inproceedings{wang2023evolving,
    title={Evolving Connectivity for Recurrent Spiking Neural Networks},
    author={Wang, Guan and Sun, Yuhao and Cheng, Sijie and Song, Sen},
    booktitle={Thirty-seventh Conference on Neural Information Processing Systems},
    year={2023},
    url={https://openreview.net/forum?id=30o4ARmfC3}
}
```

## License

This project is licensed under the Apache License 2.0.
