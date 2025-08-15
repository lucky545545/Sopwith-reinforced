import socket
import json
import time
import gymnasium as gym
import numpy as np
from gymnasium import spaces

STATE_PORT = 5005
ACTION_PORT = 5006
AGENT_HOST = "127.0.0.1"  # game runs on same host

class SopwithStateEnv(gym.Env):
    """
    Receives game state via UDP (JSON) from instrumented Sopwith.
    Sends actions as ASCII ints via UDP back to the game.
    """
    metadata = {'render.modes': ['human']}
    def __init__(self, state_timeout=1.0):
        super().__init__()
        # Action space (discrete) - adapt to mapping in your C code
        self.action_space = spaces.Discrete(8)  # 0..6 as example
        # Observation: we'll return a compact vector:
        # [px, py, vx, vy, score, lives, enemy0_x, enemy0_y, ...] variable size -> use fixed max
        self.max_enemies = 20
        obs_len =  + self.max_enemies * 2  # px,py,vx,vy,score,lives + enemy positions
        # use high bounds; normalize in your agent or here
        self.observation_space = spaces.Box(low=-1e6, high=1e6, shape=(obs_len,), dtype=np.float32)

        # UDP sockets
        self.state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.state_sock.bind((AGENT_HOST, STATE_PORT))
        self.state_sock.settimeout(state_timeout)

        self.action_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self.last_state = None
        self.prev_score = 0

    def _parse_state(self, json_msg):
        # expected keys: px,py,vx,vy,score,lives,enemies(list of {x,y})
        try:
            s = json.loads(json_msg)
        except Exception as e:
            print("JSON parse error:", e)
            return None
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        obs[0] = s.get('px', 0)
        obs[1] = s.get('py', 0)
        obs[2] = s.get('vx', 0)
        obs[3] = s.get('vy', 0)
        obs[4] = s.get('score', 0)
        obs[5] = s.get('lives', 0)
        enemies = s.get('enemies', [])
        for i in range(min(self.max_enemies, len(enemies))):
            obs[6 + 2*i] = enemies[i].get('x', 0)
            obs[6 + 2*i + 1] = enemies[i].get('y', 0)
        return s, obs

    def reset(self):
        # Ask game to reset
        self.action_sock.sendto(b"RESET", (AGENT_HOST, ACTION_PORT))
        # wait for next state
        while True:
            try:
                data, _ = self.state_sock.recvfrom(8192)
                s, obs = self._parse_state(data.decode('utf-8'))
                if s is not None:
                    self.prev_score = s.get('score', 0)
                    self.last_state = s
                    return obs
            except socket.timeout:
                # keep trying until state arrives
                continue

    def step(self, action):
        # send action as ascii integer
        self.action_sock.sendto(str(int(action)).encode('utf-8'), (AGENT_HOST, ACTION_PORT))

        # wait for next state (blocking with timeout)
        try:
            data, _ = self.state_sock.recvfrom(8192)
        except socket.timeout:
            # if no state available, return last obs with small penalty
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            return obs, -1.0, False, {}

        s, obs = self._parse_state(data.decode('utf-8'))
        if s is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32), -1.0, False, {}

        # Simple reward: delta score + small survival reward
        cur_score = s.get('score', 0)
        reward = float(cur_score - self.prev_score)  # positive if score increased
        reward += 0.01  # small step reward for surviving
        self.prev_score = cur_score

        done = False
        # if lives decreased -> terminal
        if s.get('lives', 0) < self.last_state.get('lives', 0):
            done = True
            reward -= 10.0  # death penalty

        self.last_state = s
        return obs, reward, done, {}

    def render(self, mode='human'):
        pass

    def close(self):
        try:
            self.state_sock.close()
            self.action_sock.close()
        except:
            pass
