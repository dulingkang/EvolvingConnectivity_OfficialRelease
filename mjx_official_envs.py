#!/usr/bin/env python3
"""
Official MJX Humanoid Environment using the built-in MuJoCo humanoid model
"""

import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
from flax import struct
from typing import Dict, Any


@struct.dataclass
class MJXState:
    """State of the MJX environment"""
    qpos: jnp.ndarray
    qvel: jnp.ndarray
    ctrl: jnp.ndarray
    time: jnp.ndarray
    done: jnp.ndarray
    obs: jnp.ndarray
    reward: jnp.ndarray
    info: Dict[str, Any]
    fitness_totrew: jnp.ndarray
    fitness_sum: jnp.ndarray
    fitness_n: jnp.ndarray


class MJXOfficialHumanoid:
    """Official MJX Humanoid Environment using built-in MuJoCo model"""
    
    def __init__(self, **kwargs):
        # Load the official humanoid model
        model_path = '/vepfs-dev/shawn/venv/py312/lib/python3.12/site-packages/mujoco/mjx/test_data/humanoid/humanoid.xml'
        self.mj_model = mujoco.MjModel.from_xml_path(model_path)
        self.mjx_model = mjx.put_model(self.mj_model)
        
        # Environment parameters
        self.dt = self.mj_model.opt.timestep
        self.observation_size = 67  # Standard humanoid observation size
        self.action_size = self.mj_model.nu  # 21 actuators
        
        print(f"✅ Official MJX Humanoid loaded: {self.action_size} actuators, {self.observation_size} obs")
    
    def reset(self, rngs: jax.random.PRNGKey) -> MJXState:
        """Reset environment(s) - supports both single and batch reset"""
        if rngs.ndim == 0:  # Single environment
            return self._single_reset(rngs)
        else:  # Batch environments
            return jax.vmap(self._single_reset)(rngs)
    
    def _single_reset(self, rng: jax.random.PRNGKey) -> MJXState:
        """Reset a single environment"""
        # Split the key for different random operations
        rng1, rng2 = jax.random.split(rng)
        
        # Initialize state with proper humanoid pose
        qpos = self.mj_model.qpos0.copy()
        qvel = jax.random.normal(rng1, (self.mj_model.nv,)) * 0.1
        ctrl = jnp.zeros(self.mj_model.nu)
        
        # Create MJX data
        mjx_data = mjx.make_data(self.mjx_model)
        mjx_data = mjx_data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        
        # Compute observation and reward
        obs = self._get_obs(mjx_data)
        reward = self._get_reward(mjx_data)
        
        return MJXState(
            qpos=qpos, qvel=qvel, ctrl=ctrl, time=jnp.array(0.0),
            done=jnp.array(False), obs=obs, reward=reward, info={},
            fitness_totrew=jnp.array(0.0), fitness_sum=jnp.array(0.0),
            fitness_n=jnp.array(0, dtype=jnp.int32)
        )
    
    def step(self, state: MJXState, action: jnp.ndarray) -> MJXState:
        """Step environment(s) - supports both single and batch step"""
        if state.qpos.ndim == 1:  # Single environment
            return self._single_step(state, action)
        else:  # Batch environments
            return jax.vmap(self._single_step)(state, action)
    
    def _single_step(self, state: MJXState, action: jnp.ndarray) -> MJXState:
        """Step a single environment"""
        # Create MJX data from state
        mjx_data = mjx.make_data(self.mjx_model)
        mjx_data = mjx_data.replace(
            qpos=state.qpos, qvel=state.qvel, ctrl=action, time=state.time
        )
        
        # Step physics
        mjx_data = mjx.step(self.mjx_model, mjx_data)
        
        # Check if done
        done = self._is_done(mjx_data, mjx_data.time)
        
        # Compute observation and reward
        obs = self._get_obs(mjx_data)
        reward = self._get_reward(mjx_data)
        
        # Update fitness tracking
        new_fitness_totrew = state.fitness_totrew + reward
        new_fitness_sum = jnp.where(done, state.fitness_sum + new_fitness_totrew, state.fitness_sum)
        new_fitness_n = jnp.where(done, state.fitness_n + 1, state.fitness_n)
        
        return state.replace(
            qpos=mjx_data.qpos, qvel=mjx_data.qvel, ctrl=action, time=mjx_data.time,
            done=done, obs=obs, reward=reward,
            fitness_totrew=jnp.where(done, jnp.array(0.0), new_fitness_totrew),
            fitness_sum=new_fitness_sum, fitness_n=new_fitness_n
        )
    
    def _get_obs(self, data: mjx.Data) -> jnp.ndarray:
        """Get observation from MJX data - standard humanoid observation"""
        # Get position and velocity
        qpos = data.qpos
        qvel = data.qvel
        
        # Basic state: position and velocity
        obs = jnp.concatenate([qpos, qvel])
        
        # Pad to expected size
        if len(obs) < self.observation_size:
            obs = jnp.pad(obs, (0, self.observation_size - len(obs)))
        elif len(obs) > self.observation_size:
            obs = obs[:self.observation_size]
            
        return obs
    
    def _get_reward(self, data: mjx.Data) -> jnp.ndarray:
        """Get reward from MJX data - Optimized humanoid reward function"""
        # Get position and velocity
        qpos = data.qpos
        qvel = data.qvel
        ctrl = data.ctrl
        
        # Extract key components
        height = qpos[2]
        forward_vel = qvel[0]
        
        # 1. Forward velocity reward (main objective) - more generous
        forward_reward = jnp.clip(forward_vel, -2, 2) * 0.5
        
        # 2. Height reward (encourage staying upright) - more generous
        height_reward = jnp.where(height > 1.0, 1.0, height * 0.5)
        
        # 3. Alive bonus (stay upright)
        alive_bonus = jnp.where(height > 0.8, 1.0, 0.0)
        
        # 4. Control penalty (encourage smooth control) - minimal
        ctrl_penalty = -0.0001 * jnp.sum(jnp.square(ctrl))
        
        # 5. Velocity penalty (encourage smooth movement) - minimal
        vel_penalty = -0.01 * jnp.sum(jnp.square(qvel[1:]))  # Exclude forward velocity
        
        # Combine all rewards - simplified and more positive
        reward = (
            1.0 * forward_reward +      # Main objective
            1.0 * height_reward +       # Stay upright
            1.0 * alive_bonus +         # Stay alive
            ctrl_penalty +              # Control smoothness
            vel_penalty                 # Velocity smoothness
        )
        
        return reward
    
    def _is_done(self, data: mjx.Data, time: jnp.ndarray, max_episode_length: int = 1000) -> jnp.ndarray:
        """Check if episode is done"""
        height = data.qpos[2]
        time_done = time >= max_episode_length * self.dt
        fall_done = height < 0.8
        return time_done | fall_done


def get_environment(task: str, **kwargs) -> MJXOfficialHumanoid:
    """Get environment by task name"""
    if task == "humanoid":
        return MJXOfficialHumanoid(**kwargs)
    else:
        raise ValueError(f"Unknown task: {task}")
