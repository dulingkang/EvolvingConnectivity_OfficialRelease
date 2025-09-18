"""
MJX utilities - replacement for Brax training.acme modules
"""

import jax
import jax.numpy as jnp
from flax import struct
from typing import Any, Optional, Tuple


@struct.dataclass
class RunningStatisticsState:
    """Running statistics state for normalization"""
    mean: jnp.ndarray
    var: jnp.ndarray
    count: jnp.ndarray


def init_state(shape_or_array: Any, dtype: Any = None) -> RunningStatisticsState:
    """Initialize running statistics state"""
    # Handle both shape tuple and Array object
    if hasattr(shape_or_array, 'shape'):
        shape = shape_or_array.shape
    else:
        shape = shape_or_array
    
    # Always use float32 for simplicity and compatibility
    return RunningStatisticsState(
        mean=jnp.zeros(shape, dtype=jnp.float32),
        var=jnp.ones(shape, dtype=jnp.float32),
        count=jnp.array(0, dtype=jnp.int32)
    )


def update(state: RunningStatisticsState, batch: jnp.ndarray, 
           weights: Optional[jnp.ndarray] = None) -> RunningStatisticsState:
    """Update running statistics with new batch data"""
    if weights is None:
        weights = jnp.ones(batch.shape[0])
    
    # Compute batch statistics
    batch_mean = jnp.average(batch, axis=0, weights=weights)
    batch_var = jnp.average((batch - batch_mean) ** 2, axis=0, weights=weights)
    batch_count = jnp.sum(weights)
    
    # Update running statistics
    total_count = state.count + batch_count
    delta = batch_mean - state.mean
    
    new_mean = state.mean + delta * batch_count / total_count
    new_var = (state.var * state.count + batch_var * batch_count + 
               delta ** 2 * state.count * batch_count / total_count) / total_count
    
    return RunningStatisticsState(
        mean=new_mean,
        var=jnp.maximum(new_var, 1e-8),  # Prevent division by zero
        count=total_count
    )


def normalize(data: jnp.ndarray, state: RunningStatisticsState) -> jnp.ndarray:
    """Normalize data using running statistics"""
    std = jnp.sqrt(state.var)
    return (data - state.mean) / (std + 1e-8)


def denormalize(normalized_data: jnp.ndarray, state: RunningStatisticsState) -> jnp.ndarray:
    """Denormalize data using running statistics"""
    std = jnp.sqrt(state.var)
    return normalized_data * (std + 1e-8) + state.mean


# Simple specs replacement
class Array:
    """Simple array specification"""
    def __init__(self, shape: Tuple[int, ...], dtype: Any = jnp.float32):
        self.shape = shape
        self.dtype = dtype


# Create module-like objects for compatibility
class RunningStatisticsModule:
    """Module-like object for running statistics"""
    def __init__(self):
        self.RunningStatisticsState = RunningStatisticsState
        self.init_state = init_state
        self.update = update
        self.normalize = normalize
        self.denormalize = denormalize


class SpecsModule:
    """Module-like object for specs"""
    def __init__(self):
        self.Array = Array


# Create module instances
running_statistics = RunningStatisticsModule()
specs = SpecsModule()