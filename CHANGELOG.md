# Changelog

## 2025-09-17 - MJX Physics Engine Migration

### 🚀 Major Changes

#### Physics Engine Migration
- **BREAKING CHANGE**: Migrated from Brax to MJX (MuJoCo XLA) physics engine
- **Reason**: MJX is the mainstream JAX-based physics engine, providing better performance and compatibility
- **Impact**: Complete rewrite of environment wrapper and physics simulation

#### New Dependencies
- **Added**: `mujoco-mjx` (3.3.5+) - MuJoCo XLA physics engine
- **Removed**: `brax` - Replaced with MJX implementation
- **Updated**: All physics-related imports and API calls

### 🔧 Technical Changes

#### Environment Implementation
- **New File**: `mjx_official_envs.py` - Official MJX humanoid environment wrapper
- **Removed**: `CHANGELOG.md` - Recreated with migration details

#### Core Files Updated
- **`ec.py`**: Updated imports, environment creation, and step calls
- **`es_dense.py`**: Updated imports, environment creation, and step calls
- **`requirements.txt`**: Replaced `brax` with `mujoco-mjx`
