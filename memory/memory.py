"""
Source: https://github.com/openai/baselines/blob/master/baselines/ddpg/ddpg.py
"""
import numpy as np


class RingBuffer(object):
    def __init__(self, maxlen, shape, dtype='float32'):
        self.maxlen = maxlen
        self.start = 0
        self.length = 0
        self.data = np.zeros((maxlen,) + shape).astype(dtype)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.length:
            raise KeyError()
        return self.data[(self.start + idx) % self.maxlen]

    def get_batch(self, idxs):
        return self.data[(self.start + idxs) % self.maxlen]

    def append(self, v):
        if self.length < self.maxlen:
            # We have space, simply increase the length.
            self.length += 1
        elif self.length == self.maxlen:
            # No space, "remove" the first item.
            self.start = (self.start + 1) % self.maxlen
        else:
            # This should never happen.
            raise RuntimeError()
        self.data[(self.start + self.length - 1) % self.maxlen] = v

    def clear(self):
        self.start = 0
        self.length = 0
        self.data[:] = 0  # unnecessary, not freeing any memory, could be slow


def array_min2d(x):
    x = np.array(x)
    if x.ndim >= 2:
        return x
    return x.reshape(-1, 1)


# 新增：Dict动作转数组（适配PDQN/MPDQN的Dict动作）
def action_dict_to_array(action_dict):
    """
    将Dict格式动作转为数组存储
    :param action_dict: {"discrete": 离散动作, "continuous": 连续动作参数, "all_continuous": 全量连续参数}
    :return: 拼接后的数组 [discrete, continuous参数1, continuous参数2, ...]
    """
    if not isinstance(action_dict, dict):
        return np.array(action_dict)  # 本身是数组则直接返回

    # 核心：拼接离散动作 + 连续动作参数（兼容空的continuous）
    discrete = np.array([action_dict["discrete"]])
    continuous = action_dict["continuous"] if len(action_dict["continuous"]) > 0 else np.array([])
    return np.concatenate([discrete, continuous]).ravel()


# 新增：数组转Dict动作（可选，如需读取时转回Dict）
def array_to_action_dict(action_array, has_all_continuous=False, all_continuous_size=None):
    """
    将数组格式动作转回Dict
    :param action_array: [discrete, continuous参数1, ...]
    :param has_all_continuous: 是否需要返回all_continuous
    :param all_continuous_size: all_continuous的长度（仅has_all_continuous=True时需要）
    :return: Dict格式动作
    """
    action_dict = {
        "discrete": int(action_array[0]),
        "continuous": action_array[1:].ravel() if len(action_array) > 1 else np.array([])
    }
    if has_all_continuous and all_continuous_size is not None:
        # 若存储了all_continuous，需单独处理（建议Memory初始化时记录）
        action_dict["all_continuous"] = np.zeros(all_continuous_size)
    return action_dict


class Memory(object):
    def __init__(self, limit, observation_shape, action_shape, next_actions=False):
        self.limit = limit
        # 新增：记录动作形状，用于数组/Dict转换
        self.action_shape = action_shape
        self.has_all_continuous = False  # 默认不存储all_continuous

        self.states = RingBuffer(limit, shape=observation_shape)
        self.actions = RingBuffer(limit, shape=action_shape)
        self.rewards = RingBuffer(limit, shape=(1,))
        self.next_states = RingBuffer(limit, shape=observation_shape)
        self.next_actions = RingBuffer(limit, shape=action_shape) if next_actions else None
        self.terminals = RingBuffer(limit, shape=(1,))

    def sample(self, batch_size, random_machine=np.random):
        # 修复：原random_integers已废弃，改用choice（兼容新版numpy）
        if self.nb_entries == 0:
            raise ValueError("Memory is empty, cannot sample!")
        batch_idxs = random_machine.choice(self.nb_entries, size=batch_size, replace=False)

        states_batch = self.states.get_batch(batch_idxs)
        actions_batch = self.actions.get_batch(batch_idxs)
        rewards_batch = self.rewards.get_batch(batch_idxs)
        next_states_batch = self.next_states.get_batch(batch_idxs)
        next_actions = self.next_actions.get_batch(batch_idxs) if self.next_actions is not None else None
        terminals_batch = self.terminals.get_batch(batch_idxs)

        # 可选：将actions_batch转回Dict格式（如需算法直接用Dict）
        # actions_batch = [array_to_action_dict(act) for act in actions_batch]

        if next_actions is not None:
            return states_batch, actions_batch, rewards_batch, next_states_batch, next_actions, terminals_batch
        else:
            return states_batch, actions_batch, rewards_batch, next_states_batch, terminals_batch

    def append(self, state, action, reward, next_state, next_action=None, terminal=False, training=True):
        if not training:
            return

        # 核心修改：适配Dict格式的action，转为数组存储
        action_array = action_dict_to_array(action)
        # 校验动作形状（避免维度不匹配）
        if action_array.shape != self.action_shape:
            # 自动补0/截断以匹配shape（兼容不同长度的continuous参数）
            action_array = np.resize(action_array, self.action_shape)

        self.states.append(state)
        self.actions.append(action_array)
        self.rewards.append(reward)
        self.next_states.append(next_state)

        # 适配next_action的Dict格式
        if self.next_actions and next_action is not None:
            next_action_array = action_dict_to_array(next_action)
            if next_action_array.shape != self.action_shape:
                next_action_array = np.resize(next_action_array, self.action_shape)
            self.next_actions.append(next_action_array)

        self.terminals.append(terminal)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.next_states.clear()
        if self.next_actions:
            self.next_actions.clear()
        self.terminals.clear()

    @property
    def nb_entries(self):
        return len(self.states)


class MemoryV2(object):
    def __init__(self, limit, observation_shape, action_shape, next_actions=False, time_steps=False):
        self.limit = limit
        # 新增：记录动作形状，用于数组/Dict转换
        self.action_shape = action_shape
        self.has_all_continuous = False

        self.states = RingBuffer(limit, shape=observation_shape)
        self.actions = RingBuffer(limit, shape=action_shape)
        self.rewards = RingBuffer(limit, shape=(1,))
        self.next_states = RingBuffer(limit, shape=observation_shape)
        self.next_actions = RingBuffer(limit, shape=action_shape) if next_actions else None
        self.time_steps = RingBuffer(limit, shape=(1,)) if time_steps else None
        self.terminals = RingBuffer(limit, shape=(1,))

    def sample(self, batch_size, random_machine=np.random):
        if self.nb_entries == 0:
            raise ValueError("Memory is empty, cannot sample!")
        batch_idxs = random_machine.choice(self.nb_entries, size=batch_size, replace=False)

        states_batch = self.states.get_batch(batch_idxs)
        actions_batch = self.actions.get_batch(batch_idxs)
        rewards_batch = self.rewards.get_batch(batch_idxs)
        next_states_batch = self.next_states.get_batch(batch_idxs)
        next_actions = self.next_actions.get_batch(batch_idxs) if self.next_actions is not None else None
        terminals_batch = self.terminals.get_batch(batch_idxs)
        time_steps = self.time_steps.get_batch(batch_idxs) if self.time_steps is not None else None

        ret = [states_batch, actions_batch, rewards_batch, next_states_batch]
        if next_actions is not None:
            ret.append(next_actions)
        ret.append(terminals_batch)
        if time_steps is not None:
            ret.append(time_steps)
        return tuple(ret)

    def append(self, state, action, reward, next_state, next_action=None, terminal=False, time_steps=None):
        # 核心修改：适配Dict格式的action
        action_array = action_dict_to_array(action)
        if action_array.shape != self.action_shape:
            action_array = np.resize(action_array, self.action_shape)

        self.states.append(state)
        self.actions.append(action_array)
        self.rewards.append(reward)
        self.next_states.append(next_state)

        # 适配next_action
        if self.next_actions and next_action is not None:
            next_action_array = action_dict_to_array(next_action)
            if next_action_array.shape != self.action_shape:
                next_action_array = np.resize(next_action_array, self.action_shape)
            self.next_actions.append(next_action_array)

        self.terminals.append(terminal)

        # 适配time_steps
        if self.time_steps is not None and time_steps is not None:
            self.time_steps.append(time_steps)

    @property
    def nb_entries(self):
        return len(self.states)


class MemoryNStepReturns(object):
    def __init__(self, limit, observation_shape, action_shape, next_actions=False, time_steps=False,
                 n_step_returns=False):
        self.limit = limit
        # 新增：记录动作形状
        self.action_shape = action_shape
        self.has_all_continuous = False

        self.states = RingBuffer(limit, shape=observation_shape)
        self.actions = RingBuffer(limit, shape=action_shape)
        self.rewards = RingBuffer(limit, shape=(1,))
        self.next_states = RingBuffer(limit, shape=observation_shape)
        self.next_actions = RingBuffer(limit, shape=action_shape) if next_actions else None
        self.time_steps = RingBuffer(limit, shape=(1,)) if time_steps else None
        self.terminals = RingBuffer(limit, shape=(1,))
        self.n_step_returns = RingBuffer(limit, shape=(1,)) if n_step_returns else None

    def sample(self, batch_size, random_machine=np.random):
        if self.nb_entries == 0:
            raise ValueError("Memory is empty, cannot sample!")
        batch_idxs = random_machine.choice(self.nb_entries, size=batch_size, replace=False)

        states_batch = self.states.get_batch(batch_idxs)
        actions_batch = self.actions.get_batch(batch_idxs)
        rewards_batch = self.rewards.get_batch(batch_idxs)
        next_states_batch = self.next_states.get_batch(batch_idxs)
        next_actions = self.next_actions.get_batch(batch_idxs) if self.next_actions is not None else None
        terminals_batch = self.terminals.get_batch(batch_idxs)
        time_steps = self.time_steps.get_batch(batch_idxs) if self.time_steps is not None else None
        n_step_returns = self.n_step_returns.get_batch(batch_idxs) if self.n_step_returns is not None else None

        ret = [states_batch, actions_batch, rewards_batch, next_states_batch]
        if next_actions is not None:
            ret.append(next_actions)
        ret.append(terminals_batch)
        if time_steps is not None:
            ret.append(time_steps)
        if n_step_returns is not None:
            ret.append(n_step_returns)
        return tuple(ret)

    def append(self, state, action, reward, next_state, next_action=None, terminal=False, time_steps=None,
               n_step_return=None):
        # 核心修改：适配Dict格式的action
        action_array = action_dict_to_array(action)
        if action_array.shape != self.action_shape:
            action_array = np.resize(action_array, self.action_shape)

        self.states.append(state)
        self.actions.append(action_array)
        self.rewards.append(reward)
        self.next_states.append(next_state)

        # 适配next_action
        if self.next_actions and next_action is not None:
            next_action_array = action_dict_to_array(next_action)
            if next_action_array.shape != self.action_shape:
                next_action_array = np.resize(next_action_array, self.action_shape)
            self.next_actions.append(next_action_array)

        self.terminals.append(terminal)

        # 适配time_steps
        if self.time_steps is not None:
            assert time_steps is not None
            self.time_steps.append(time_steps)

        # 适配n_step_returns
        if self.n_step_returns is not None:
            assert n_step_return is not None
            self.n_step_returns.append(n_step_return)

    @property
    def nb_entries(self):
        return len(self.states)