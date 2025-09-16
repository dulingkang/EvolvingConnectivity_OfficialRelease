## [2025-09-15] - JAX 0.7.1 and Flax 0.11.2 Compatibility Update

### Overview
This update adapts the EvolvingConnectivity codebase to work with newer versions of JAX (0.7.1) and Flax (0.11.2), while maintaining compatibility with Brax 0.13.0. The changes ensure the code runs correctly in both interactive and non-interactive environments.

### Breaking Changes

#### JAX API Updates
- **Deprecated `jax.tree_map`**: Replaced all instances with `jax.tree.map` (JAX 0.6.0+)
  - Updated in `ec.py`, `es_dense.py`, and `utils/functions.py`
  - Affects functions: `_sample_bernoulli_parameter`, `_deterministic_bernoulli_parameter`, `_evaluate_step`, `_runnner_run`, `zeros_like_tree`, `rand_normal_like_tree`, `shuffle_env_state`

#### Brax API Updates
- **Removed `EpisodeWrapper` and `VmapWrapper`**: These wrappers are no longer available in Brax 0.13.0
  - Updated environment initialization to use direct `jax.vmap` for vectorization
  - Modified `_runner_init` to use `jax.vmap(conf.env_cls.reset)` instead of `conf.env_cls.reset`
  - Modified `_evaluate_step` to use `jax.vmap(conf.env_cls.step)` instead of `conf.env_cls.step`

#### Flax API Updates
- **GRUCell and LSTMCell initialization**: Added required `features` parameter
  - Updated `networks/dense_gru.py`: `nn.GRUCell()` → `nn.GRUCell(features=self.hidden_dims)`
  - Updated `networks/dense_lstm.py`: `nn.OptimizedLSTMCell()` → `nn.OptimizedLSTMCell(features=self.hidden_dims)`

### New Features

#### Wandb Compatibility
- **Non-interactive environment support**: Added fallback mechanism for wandb initialization
  - Graceful handling when wandb cannot initialize in non-interactive environments
  - Automatic fallback to console logging when wandb fails
  - Updated both `ec.py` and `es_dense.py` with consistent error handling

#### Performance Optimizations
- **Add quick_test parameter for quick testing**: Added `quick_test` parameter to control training scale
  - Fast mode: `pop_size=100`, `eval_size=20`, `max_episode_length=100`, `total_generations=10`
  - Full mode: `pop_size=10240`, `eval_size=128`, `max_episode_length=1000`, `total_generations=1000`
  - Usage: `python ec.py task=humanoid quick_test=true` for quick validation
  - Usage: `python ec.py task=humanoid` for full-scale training

### Technical Details

#### Files Modified
- `ec.py`: Main evolutionary connectivity implementation with quick_test parameter
- `es_dense.py`: Dense network evolution strategy implementation with quick_test parameter
- `networks/dense_gru.py`: GRU network implementation
- `networks/dense_lstm.py`: LSTM network implementation
- `networks/dense_mlp.py`: MLP network implementation
- `networks/dense_snn.py`: Spiking neural network implementation
- `utils/functions.py`: Utility functions for tree operations
- `USAGE.md`: Comprehensive usage guide with examples

#### Dependencies
- **JAX**: 0.7.1 (with CUDA 12 PJRT plugin)
- **Flax**: 0.11.2
- **Brax**: 0.13.0
- **JAXlib**: 0.7.1

#### Environment Variables
- `WANDB_MODE=disabled`: Can be set to disable wandb completely
- `JAX_TRACEBACK_FILTERING=off`: For detailed error traces if needed

#### Configuration Parameters

| Parameter | Fast Test Mode | Full Scale Mode | Description |
|-----------|----------------|-----------------|-------------|
| `pop_size` | 100 | 10240 | Population size for evolution |
| `eval_size` | 20 | 128 | Evaluation subset size |
| `max_episode_length` | 100 | 1000 | Maximum steps per episode |
| `total_generations` | 10 | 1000 | Total training generations |
| `save_every` | 5 | 50 | Model save frequency |

### Migration Guide

#### For Users
1. **Update dependencies**: Ensure you have JAX 0.7.1+, Flax 0.11.2+, and Brax 0.13.0+
2. **Wandb configuration**: If running in non-interactive environments, wandb will automatically fall back to console logging
3. **Testing workflow**: Use `quick_test=true` for quick validation, then run full-scale training
4. **Performance**: Fast mode takes ~2-5 minutes, full mode takes ~2-8 hours

#### For Developers
1. **Tree operations**: Use `jax.tree.map` instead of `jax.tree_map`
2. **Environment vectorization**: Use `jax.vmap` directly instead of Brax wrappers
3. **Network initialization**: Ensure all recurrent cells have the `features` parameter specified
4. **Testing**: Always test with `quick_test=true` before running full-scale experiments

### Testing
- ✅ Basic functionality test with reduced parameters
- ✅ Wandb fallback mechanism test
- ✅ CUDA compatibility test
- ✅ Multi-process execution test via `exp_launcher.py`
- ✅ Fast testing mode validation
- ✅ Full-scale mode validation

### Examples

#### Quick Testing
```bash
# Fast compatibility test
python ec.py task=humanoid quick_test=true

# Custom fast test parameters
python ec.py task=humanoid quick_test=true es_conf.pop_size=50 total_generations=5
```

#### Production Training
```bash
# Full-scale training
python ec.py task=humanoid

# Custom full-scale parameters
python ec.py task=humanoid es_conf.pop_size=20480 total_generations=2000
```

### Notes
- The code maintains backward compatibility with the original algorithm logic
- All performance optimizations and evolutionary strategies remain unchanged
- The update focuses purely on API compatibility without altering the core scientific implementation
- Fast testing mode is recommended for development and debugging
- Full-scale mode should be used for production training and research results
