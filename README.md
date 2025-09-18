# Evolving Connectivity for Recurrent Spiking Neural Networks Repository

This repository contains the implementation of the paper [Evolving Connectivity for Recurrent Spiking Neural Networks](https://arxiv.org/abs/2305.17650). It includes the Evolutionary Connectivity (EC) algorithm, Recurrent Spiking Neural Networks (RSNN), and the Evolution Strategies (ES) baseline implemented in JAX with MJX physics engine.

## 🚀 MJX Physics Engine Migration

**Version 2.0.0** - This project has been fully migrated from Brax to MJX (MuJoCo XLA) physics engine for better performance and compatibility. See [CHANGELOG.md](CHANGELOG.md) for detailed migration information.

### Key Benefits of MJX Migration
- **Better Performance**: MJX provides superior JAX integration and performance
- **Mainstream Support**: MJX is the current standard for JAX-based physics simulation
- **Improved Stability**: Resolved training issues and numerical stability problems
- **Enhanced Compatibility**: Better integration with modern JAX ecosystem

## Getting Started

### Prerequisites

1. **Install JAX with CUDA support** (recommended for GPU acceleration):
   ```bash
   # For CUDA 12
   pip install jax[cuda12_pjrt] -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
   ```

2. **Install MJX Physics Engine**:
   ```bash
   pip install mujoco-mjx
   ```

3. **Install W&B** (optional for experiment tracking):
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
- **MJX**: 3.3.5+ (MuJoCo XLA physics engine) - **NEW in v2.0.0**
- **W&B**: 0.15.0+ (experiment tracking, optional)
- **Python**: 3.8+ (tested with 3.8, 3.9, 3.10, 3.11, 3.12)

### Migration from Brax

If you're upgrading from the previous Brax-based version:

1. **Update Dependencies**: Install `mujoco-mjx` instead of `brax`
2. **Configuration Files**: Use `*_mjx.yaml` instead of `*_brax.yaml`
3. **Task Support**: Currently only `humanoid` task is supported
4. **Environment Variables**: Set `JAX_PLATFORM_NAME=cpu` for CPU mode

See [CHANGELOG.md](CHANGELOG.md) for detailed migration information.

### Precautions

- **MJX Physics Engine**: This codebase uses MJX (MuJoCo XLA) for physics simulation, providing better performance and maintainability compared to Brax.
- **Task Limitations**: Currently only the `humanoid` task is supported. The `hopper` and `walker2d` tasks are not available in the MuJoCo MJX package.
- **Numerical Stochasticity**: Due to the inherent numerical stochasticity in physics simulations, variations in results can occur even when using a fixed seed.
- **Non-interactive Environments**: The code automatically handles wandb initialization failures in non-interactive environments (e.g., cluster computing) by falling back to console logging.
- **CPU Mode**: For stability, the code defaults to CPU mode. Set `JAX_PLATFORM_NAME=gpu` for GPU training if needed.

## Usage

### Quick Start - Fast Testing Mode

For quick validation and testing (recommended for first-time users):

```bash
# Fast testing mode with MJX - completes in ~2-5 minutes
python ec.py task=humanoid quick_test=true
```

This mode uses reduced parameters for rapid validation:
- Population size: 100 (vs 10240 in full mode)
- Evaluation size: 20 (vs 128 in full mode)
- Episode length: 100 steps (vs 1000 in full mode)
- Generations: 10 (vs 1000 in full mode)

**Note**: Currently only the `humanoid` task is supported with MJX physics engine.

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

To reproduce the MJX locomotion experiments using EC-RSNN:

```bash
python exp_launcher.py include=conf_experiment/ec_mjx.yaml
```

To reproduce the ES experiments:

- Deep RNN (GRU, LSTM)

```bash
python exp_launcher.py include=conf_experiment/rnn_mjx.yaml
```

- Densely weighted RSNN

```bash
python exp_launcher.py include=conf_experiment/dense_snn_mjx.yaml
```

**Note**: The experiment launcher will automatically allocate all idle GPUs on your machine and run experiments in parallel.

**Current MJX Support**: Currently only the `humanoid` task is supported with the official MJX environment. The `hopper` and `walker2d` tasks are not available in the MuJoCo MJX package.

### Environment Variables

You can control various aspects of the training process using environment variables:

```bash
# Disable wandb completely (useful for non-interactive environments)
export WANDB_MODE=disabled

# Enable detailed JAX error traces (useful for debugging)
export JAX_TRACEBACK_FILTERING=off

# Set CUDA device (if you have multiple GPUs)
export CUDA_VISIBLE_DEVICES=0

# MJX-specific variables (recommended for stability)
export JAX_PLATFORM_NAME=cpu
export TF_CPP_MIN_LOG_LEVEL=3
export JAX_ENABLE_X64=false
export JAX_DISABLE_JIT=false
```

### Troubleshooting

#### Common Issues

1. **JAX Installation Issues**:
   ```bash
   # If you encounter JAX installation problems, try:
   pip install --upgrade pip
   pip install jax[cuda12_pjrt] -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
   ```

2. **Wandb Timeout Issues**:
   ```bash
   # Run diagnostic tool to identify the problem:
   python wandb_diagnostic.py
   
   # Common solutions:
   # 1. Increase timeout (already implemented in code)
   # 2. Use offline mode:
   export WANDB_MODE=offline
   # 3. Re-login wandb:
   wandb logout
   wandb login
   # 4. Disable wandb completely:
   export WANDB_MODE=disabled
   ```

3. **CUDA Memory Issues**:
   ```bash
   # Use fast testing mode for limited GPU memory:
   python ec.py task=humanoid quick_test=true
   ```

4. **Non-interactive Environment Issues**:
   - The code automatically handles wandb failures in non-interactive environments
   - If you encounter other issues, try setting `WANDB_MODE=disabled`

5. **MJX-Specific Issues**:
   - **"Unknown task" error**: Currently only `humanoid` task is supported. Remove `hopper` and `walker2d` from configuration files.
   - **Training stuck at 0%**: This has been resolved in v2.0.0. If it occurs, check environment initialization.
   - **Extreme negative fitness**: This has been resolved with improved reward function and initialization.
   - **Multi-process compilation errors**: Ensure all JAX environment variables are set correctly in configuration files.
   - **GPU-related warnings**: Set `JAX_PLATFORM_NAME=cpu` for stability, or `TF_CPP_MIN_LOG_LEVEL=3` to suppress warnings.

## Recent Updates

### Version 2.0.0 - MJX Physics Engine Migration (Latest)

This repository has been fully migrated from Brax to MJX (MuJoCo XLA) physics engine:

- **MJX 3.3.5+**: Complete migration from Brax to MJX physics engine
- **JAX 0.7.1+**: Updated API calls (`jax.tree_map` → `jax.tree.map`)
- **Flax 0.11.2+**: Fixed recurrent cell initialization
- **Fast Testing Mode**: Added `quick_test=true` parameter for quick validation
- **Wandb Fallback**: Automatic fallback for non-interactive environments
- **Improved Stability**: Resolved training issues and numerical stability problems
- **Enhanced Performance**: Better JAX integration and performance with MJX

### Version Compatibility Update (Previous)

This repository has been updated for compatibility with modern JAX/Flax versions:

- **JAX 0.7.1+**: Updated API calls (`jax.tree_map` → `jax.tree.map`)
- **Flax 0.11.2+**: Fixed recurrent cell initialization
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
