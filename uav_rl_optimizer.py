"""
===========================================================================
 Q-Learning UAV Trajectory Optimizer Module
===========================================================================
 Implements a Reinforcement Learning (Q-Learning) framework for adaptive
 UAV repositioning in IoT networks. The agent learns to dynamically move
 UAVs to positions that minimize total IoT device transmit power.

 State:  Discretized UAV grid positions
 Action: 9-directional movement (8 compass + hover)
 Reward: Negative total transmit power (minimize power = maximize reward)

 Reference: Extension of Mozaffari et al. (IEEE TWC, 2017)
 Authors: IoT-UAV Research Group, IIIT Sri City
===========================================================================
"""

import numpy as np
from channel_models import compute_channel_gain_matrix
from sklearn.cluster import KMeans


class QLearningUAVOptimizer:
    """
    Q-Learning agent that optimizes UAV positions in a discretized grid
    to minimize the total uplink transmit power of IoT devices.
    """
    
    # 9-directional action space: 8 compass directions + hover
    ACTION_DELTAS = {
        0: (0, 0),     # Hover (stay)
        1: (1, 0),     # East
        2: (-1, 0),    # West
        3: (0, 1),     # North
        4: (0, -1),    # South
        5: (1, 1),     # North-East
        6: (-1, 1),    # North-West
        7: (1, -1),    # South-East
        8: (-1, -1),   # South-West
    }
    NUM_ACTIONS = 9
    
    def __init__(self, grid_size, num_uavs, num_grid_cells=20,
                 learning_rate=0.1, discount_factor=0.95,
                 epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.995):
        """
        Initialize Q-Learning UAV optimizer.
        
        Parameters:
            grid_size       : float — Physical simulation area dimension (m)
            num_uavs        : int — Number of UAVs to optimize
            num_grid_cells  : int — Discretization resolution per axis
            learning_rate   : float — Alpha: Q-value update step size
            discount_factor : float — Gamma: Future reward discount
            epsilon_start   : float — Initial exploration rate
            epsilon_end     : float — Minimum exploration rate
            epsilon_decay   : float — Multiplicative decay per episode
        """
        self.grid_size = grid_size
        self.num_uavs = num_uavs
        self.num_grid_cells = num_grid_cells
        self.cell_size = grid_size / num_grid_cells
        
        # Learning hyperparameters
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        
        # Q-table: maps (state_tuple, action_tuple) -> Q-value
        # State = tuple of (grid_x, grid_y) for each UAV
        # Action = tuple of action indices for each UAV
        self.q_table = {}
        
        # Training history
        self.reward_history = []
        self.power_history = []
        self.epsilon_history = []
        self.best_positions = None
        self.best_power = float('inf')
    
    def _position_to_grid(self, position):
        """Convert continuous position to discretized grid cell index."""
        gx = int(np.clip(position[0] / self.cell_size, 0, self.num_grid_cells - 1))
        gy = int(np.clip(position[1] / self.cell_size, 0, self.num_grid_cells - 1))
        return (gx, gy)
    
    def _grid_to_position(self, grid_cell):
        """Convert grid cell index back to continuous position (cell center)."""
        x = (grid_cell[0] + 0.5) * self.cell_size
        y = (grid_cell[1] + 0.5) * self.cell_size
        return np.array([x, y])
    
    def _encode_state(self, uav_positions):
        """Encode all UAV positions into a hashable state tuple."""
        state = tuple(self._position_to_grid(pos) for pos in uav_positions)
        return state
    
    def _get_q_value(self, state, action):
        """Retrieve Q-value for a state-action pair (default: 0)."""
        key = (state, action)
        return self.q_table.get(key, 0.0)
    
    def _set_q_value(self, state, action, value):
        """Set Q-value for a state-action pair."""
        key = (state, action)
        self.q_table[key] = value
    
    def _select_action(self, state):
        """
        Epsilon-greedy action selection.
        Each UAV independently selects from 9 movement options.
        """
        actions = []
        for uav_idx in range(self.num_uavs):
            if np.random.rand() < self.epsilon:
                # Explore: random action
                actions.append(np.random.randint(self.NUM_ACTIONS))
            else:
                # Exploit: best known action for this UAV
                best_action = 0
                best_q = -float('inf')
                for a in range(self.NUM_ACTIONS):
                    trial_actions = tuple(actions + [a] + [0] * (self.num_uavs - uav_idx - 1))
                    q = self._get_q_value(state, trial_actions)
                    if q > best_q:
                        best_q = q
                        best_action = a
                actions.append(best_action)
        return tuple(actions)
    
    def _apply_actions(self, uav_positions, actions):
        """Apply movement actions to UAV positions with boundary clamping."""
        new_positions = uav_positions.copy()
        for j in range(self.num_uavs):
            dx, dy = self.ACTION_DELTAS[actions[j]]
            new_positions[j, 0] += dx * self.cell_size
            new_positions[j, 1] += dy * self.cell_size
            # Clamp to grid boundaries
            new_positions[j, 0] = np.clip(new_positions[j, 0], 0, self.grid_size)
            new_positions[j, 1] = np.clip(new_positions[j, 1], 0, self.grid_size)
        return new_positions
    
    def _compute_reward(self, devices, uav_positions, device_channels,
                        uav_altitude, num_channels, noise_power,
                        min_sinr, max_power):
        """
        Compute reward = negative total transmit power.
        Lower power => higher reward => agent learns to minimize power.
        """
        num_devices = len(devices)
        num_uavs = len(uav_positions)
        
        # Compute channel gains (no fading for stable training)
        G = compute_channel_gain_matrix(devices, uav_positions, uav_altitude,
                                        include_fading=False)
        
        # Power control & association (same algorithm as base paper)
        device_powers = np.full(num_devices, max_power)
        associations = np.zeros(num_devices, dtype=int)
        total_power = 0.0
        
        for i in range(num_devices):
            best_uav = 0
            lowest_power = float('inf')
            
            same_ch = np.sum(device_channels == device_channels[i])
            interference = noise_power * same_ch
            
            for j in range(num_uavs):
                req_power = min_sinr * (interference + noise_power) / max(G[i, j], 1e-30)
                if req_power < lowest_power:
                    lowest_power = req_power
                    best_uav = j
            
            associations[i] = best_uav
            device_powers[i] = min(lowest_power, max_power)
            total_power += device_powers[i]
        
        # Reward: negative power (minimize power = maximize reward)
        reward = -total_power
        return reward, total_power, device_powers, associations
    
    def train(self, devices, device_channels, uav_init_positions,
              uav_altitude, num_channels, noise_power, min_sinr, max_power,
              num_episodes=500, steps_per_episode=30):
        """
        Train the Q-Learning agent over multiple episodes.
        
        Parameters:
            devices            : ndarray (N, 2)
            device_channels    : ndarray (N,)
            uav_init_positions : ndarray (M, 2)
            uav_altitude       : float
            num_channels       : int
            noise_power        : float
            min_sinr           : float
            max_power          : float
            num_episodes       : int
            steps_per_episode  : int
            
        Returns:
            best_positions : ndarray (M, 2) — Optimized UAV positions
        """
        print(f"\n{'='*60}")
        print(f"  Q-LEARNING UAV TRAJECTORY OPTIMIZATION")
        print(f"  Episodes: {num_episodes} | Steps/Episode: {steps_per_episode}")
        print(f"  Grid Resolution: {self.num_grid_cells}x{self.num_grid_cells}")
        print(f"{'='*60}")
        
        for episode in range(num_episodes):
            # Reset UAV positions each episode (with small perturbation)
            uav_positions = uav_init_positions.copy()
            if episode > 0:
                noise = np.random.randn(*uav_positions.shape) * self.cell_size * 2
                uav_positions = np.clip(uav_positions + noise, 0, self.grid_size)
            
            episode_reward = 0.0
            
            for step in range(steps_per_episode):
                state = self._encode_state(uav_positions)
                actions = self._select_action(state)
                
                # Execute actions
                new_positions = self._apply_actions(uav_positions, actions)
                
                # Compute reward
                reward, total_power, _, _ = self._compute_reward(
                    devices, new_positions, device_channels,
                    uav_altitude, num_channels, noise_power,
                    min_sinr, max_power
                )
                
                # Q-value update (Bellman equation)
                new_state = self._encode_state(new_positions)
                
                # Find max Q for next state
                max_next_q = -float('inf')
                for trial_actions in [tuple([a] + [0]*(self.num_uavs-1)) 
                                      for a in range(self.NUM_ACTIONS)]:
                    q = self._get_q_value(new_state, trial_actions)
                    if q > max_next_q:
                        max_next_q = q
                if max_next_q == -float('inf'):
                    max_next_q = 0.0
                
                # TD update: Q(s,a) <- Q(s,a) + alpha * [r + gamma*max_Q(s') - Q(s,a)]
                old_q = self._get_q_value(state, actions)
                new_q = old_q + self.alpha * (reward + self.gamma * max_next_q - old_q)
                self._set_q_value(state, actions, new_q)
                
                uav_positions = new_positions
                episode_reward += reward
                
                # Track best solution found
                if total_power < self.best_power:
                    self.best_power = total_power
                    self.best_positions = uav_positions.copy()
            
            # Decay exploration rate
            self.epsilon = max(self.epsilon_end, 
                             self.epsilon * self.epsilon_decay)
            
            self.reward_history.append(episode_reward / steps_per_episode)
            self.power_history.append(total_power)
            self.epsilon_history.append(self.epsilon)
            
            if (episode + 1) % 50 == 0:
                print(f"  Episode {episode+1:4d}/{num_episodes} | "
                      f"Avg Reward: {episode_reward/steps_per_episode:10.4f} | "
                      f"Power: {total_power:.6f} W | "
                      f"Epsilon: {self.epsilon:.4f}")
        
        print(f"\n  Training Complete. Best Power: {self.best_power:.6f} W")
        print(f"  Q-Table Size: {len(self.q_table)} entries")
        print(f"{'='*60}\n")
        
        return self.best_positions
    
    def get_training_curves(self):
        """Return training history for visualization."""
        return {
            'rewards': np.array(self.reward_history),
            'powers': np.array(self.power_history),
            'epsilons': np.array(self.epsilon_history),
        }
