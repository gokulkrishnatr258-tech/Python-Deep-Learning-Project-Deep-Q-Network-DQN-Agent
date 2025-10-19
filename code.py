
"""
Python Deep Learning Project: Deep Q-Network (DQN) Agent

This script implements a basic Deep Q-Network (DQN) agent using TensorFlow/Keras
to solve a simple 3x3 Grid World environment. This demonstrates Reinforcement Learning (RL).

:
pip install tensorflow numpy
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from collections import deque
import random
import time

# --- Configuration ---
RANDOM_SEED = 42
tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Environment setup
GRID_SIZE = 3
N_STATES = GRID_SIZE * GRID_SIZE  # 9 states (0 to 8)
N_ACTIONS = 4  # 0: Up, 1: Down, 2: Left, 3: Right

# RL Hyperparameters
GAMMA = 0.95        # Discount factor
LEARNING_RATE = 0.001
EPISODES = 500      # Number of training episodes
EPSILON_MAX = 1.0   # Exploration rate start
EPSILON_MIN = 0.01  # Exploration rate end
EPSILON_DECAY = 0.995 # Epsilon decay rate
BATCH_SIZE = 32     # Size of experience replay batch
MEMORY_SIZE = 2000  # Max size of the replay memory

# --- 1. ENVIRONMENT DEFINITION (Simple Grid World) ---

class GridWorld:
    def __init__(self):
        # Grid: 3x3. Start=0, Goal=8 (bottom right), Obstacle=4 (center)
        self.state = 0 # Agent starts at position 0 (top-left)
        self.goal_state = 8
        self.obstacle_state = 4
        self.max_steps = 20
        self.current_step = 0

    def reset(self):
        """Resets the environment for a new episode."""
        self.state = 0
        self.current_step = 0
        return self.state

    def step(self, action):
        """Performs one step in the environment."""
        self.current_step += 1
        
        # Calculate next position (row, col)
        row, col = divmod(self.state, GRID_SIZE)
        
        if action == 0:  # Up
            row = max(0, row - 1)
        elif action == 1:  # Down
            row = min(GRID_SIZE - 1, row + 1)
        elif action == 2:  # Left
            col = max(0, col - 1)
        elif action == 3:  # Right
            col = min(GRID_SIZE - 1, col + 1)
            
        next_state = row * GRID_SIZE + col
        reward = -0.1  # Small penalty for every move
        done = False
        
        # Check conditions
        if next_state == self.goal_state:
            reward = 10.0
            done = True
        elif next_state == self.obstacle_state:
            reward = -5.0 # Penalty for hitting the obstacle
            next_state = self.state # Stay in place or move back to a safe spot
        
        # Max steps reached (terminal condition)
        if self.current_step >= self.max_steps:
            done = True
        
        self.state = next_state
        return next_state, reward, done

# --- 2. DEEP Q-NETWORK MODEL DEFINITION ---

def build_q_model():
    """Creates the Keras model for the Q-Network."""
    print("--- Defining Deep Q-Network (DQN) Model ---")
    model = Sequential([
        # Input layer: N_STATES (one-hot encoding of the current state)
        Dense(24, input_dim=N_STATES, activation='relu'),
        # Hidden layer
        Dense(24, activation='relu'),
        # Output layer: N_ACTIONS (Q-values for each action)
        Dense(N_ACTIONS, activation='linear') 
    ])
    model.compile(loss='mse',
                  optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE))
    
    print("DQN Model architecture defined.")
    return model

# --- 3. DQN AGENT IMPLEMENTATION ---

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=MEMORY_SIZE) # Experience Replay Buffer
        self.gamma = GAMMA
        self.epsilon = EPSILON_MAX
        self.epsilon_min = EPSILON_MIN
        self.epsilon_decay = EPSILON_DECAY
        self.model = build_q_model()

    def remember(self, state, action, reward, next_state, done):
        """Stores experience in the replay memory."""
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        """Epsilon-greedy action selection."""
        # Exploration: Choose random action
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        
        # Exploitation: Choose action with highest predicted Q-value
        state_vector = np.identity(self.state_size)[state:state+1] # One-hot encode state
        q_values = self.model.predict(state_vector, verbose=0)
        return np.argmax(q_values[0])

    def replay(self, batch_size):
        """Trains the network using a random sample from the memory (Experience Replay)."""
        if len(self.memory) < batch_size:
            return
        
        # Sample a mini-batch from the memory
        minibatch = random.sample(self.memory, batch_size)
        
        # Extract features and targets
        for state, action, reward, next_state, done in minibatch:
            # One-hot encode states
            state_oh = np.identity(self.state_size)[state:state+1]
            next_state_oh = np.identity(self.state_size)[next_state:next_state+1]
            
            # Predict Q-values for the current state
            target_f = self.model.predict(state_oh, verbose=0)
            
            if done:
                # If terminal state, the target Q-value is just the reward
                target = reward
            else:
                # Bellman equation: target = reward + gamma * max(Q(next_state, a'))
                next_q_values = self.model.predict(next_state_oh, verbose=0)[0]
                target = reward + self.gamma * np.max(next_q_values)
            
            # Update the Q-value for the action taken
            target_f[0][action] = target
            
            # Train the network
            self.model.fit(state_oh, target_f, epochs=1, verbose=0)
            
        # Decay epsilon to reduce exploration over time
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            
# --- 4. TRAINING LOOP ---

print("\n--- Starting DQN Training ---")

env = GridWorld()
agent = DQNAgent(N_STATES, N_ACTIONS)
scores = deque(maxlen=100) # Keep track of the last 100 scores

for e in range(1, EPISODES + 1):
    state = env.reset()
    total_reward = 0
    
    # Run the episode
    for step in range(env.max_steps):
        action = agent.act(state)
        next_state, reward, done = env.step(action)
        
        # Store experience
        agent.remember(state, action, reward, next_state, done)
        
        state = next_state
        total_reward += reward
        
        if done:
            break

    # Train the agent after each episode
    agent.replay(BATCH_SIZE)
    
    scores.append(total_reward)
    mean_score = np.mean(scores)

    # Print status every 50 episodes
    if e % 50 == 0:
        print(f"Episode: {e}/{EPISODES} | Score: {total_reward:.2f} | Avg Score (Last 100): {mean_score:.2f} | Epsilon: {agent.epsilon:.4f}")

print("\n--- Training Complete ---")

# --- 5. DEMONSTRATION OF LEARNED POLICY ---

print("\n--- Demonstration of Learned Policy ---")

state = env.reset()
path = [state]
total_reward = 0
action_map = {0: 'Up', 1: 'Down', 2: 'Left', 3: 'Right'}
env.current_step = 0 # Reset steps for demonstration

for _ in range(env.max_steps):
    # Agent acts without exploration (pure exploitation)
    state_vector = np.identity(N_STATES)[state:state+1]
    q_values = agent.model.predict(state_vector, verbose=0)
    action = np.argmax(q_values[0])
    
    next_state, reward, done = env.step(action)
    path.append(next_state)
    total_reward += reward
    state = next_state
    
    if done:
        break

print(f"Goal State: {env.goal_state} (State 8)")
print(f"Obstacle State: {env.obstacle_state} (State 4)")
print(f"Learned Path (State Indices): {path}")
print(f"Total Reward Gained: {total_reward:.2f}")

if env.state == env.goal_state:
    print("SUCCESS: The agent reached the goal!")
else:
    print("FAILURE: The agent did not reach the goal within max steps or got stuck.")
