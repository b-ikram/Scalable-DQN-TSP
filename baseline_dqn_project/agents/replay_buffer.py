"""Fixed-capacity replay buffer for vector observations."""
from collections import deque
import random


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.data = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, next_mask):
        self.data.append((state, int(action), float(reward), next_state, bool(done), next_mask))

    def sample(self, batch_size: int):
        return random.sample(self.data, batch_size)

    def __len__(self):
        return len(self.data)
