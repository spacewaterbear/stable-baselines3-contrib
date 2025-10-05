.. _ppo_mask_recurrent:

.. automodule:: sb3_contrib.ppo_mask_recurrent

Maskable Recurrent PPO
======================

Implementation of recurrent policies (LSTM) with `invalid action masking <https://arxiv.org/abs/2006.14171>`_ for the Proximal Policy Optimization (PPO)
algorithm. This combines the features of both MaskablePPO and RecurrentPPO, allowing you to use LSTM policies in environments with invalid actions.


.. rubric:: Available Policies

.. autosummary::
    :nosignatures:

    MlpLstmPolicy
    CnnLstmPolicy
    MultiInputLstmPolicy


Notes
-----

- Invalid Action Masking Paper: https://arxiv.org/abs/2006.14171
- Blog post on Invalid Action Masking: https://costa.sh/blog-a-closer-look-at-invalid-action-masking-in-policy-gradient-algorithms.html
- Blog post on PPO Implementation: https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
- RecurrentPPO Report: https://wandb.ai/sb3/no-vel-envs/reports/PPO-vs-RecurrentPPO-aka-PPO-LSTM-on-environments-with-masked-velocity--VmlldzoxOTI4NjE4


Can I use?
----------

-  Recurrent policies: ✔️
-  Multi processing: ✔️
-  Gym spaces:


============= ====== ===========
Space         Action Observation
============= ====== ===========
Discrete      ✔️      ✔️
Box           ❌      ✔️
MultiDiscrete ✔️      ✔️
MultiBinary   ✔️      ✔️
Dict          ❌      ✔️
============= ====== ===========

.. warning::
  You must use ``MaskableEvalCallback`` from ``sb3_contrib.common.maskable.callbacks`` instead of the base ``EvalCallback`` to properly evaluate a model with action masks.
  Similarly, you must use ``evaluate_policy`` from ``sb3_contrib.common.maskable.evaluation`` instead of the SB3 one.


.. warning::
  In order to use ``SubprocVecEnv`` with ``MaskableRecurrentPPO``, you must implement the ``action_masks`` inside the environment (``ActionMasker`` cannot be used).
  You can have a look at the `built-in environments with invalid action masks <https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/master/sb3_contrib/common/envs/invalid_actions_env.py>`_ to have a working example.


.. note::

  It is particularly important to pass both the ``lstm_states`` (or ``state``) and ``episode_start`` arguments to the ``predict()`` method,
  so the cell and hidden states of the LSTM are correctly updated. Additionally, you must pass ``action_masks`` when using masking.


Example
-------

Train a MaskableRecurrentPPO agent on ``InvalidActionEnvDiscrete``. This example demonstrates how to properly use both LSTM states and action masks.

.. code-block:: python

  import numpy as np

  from sb3_contrib import MaskableRecurrentPPO
  from sb3_contrib.common.envs import InvalidActionEnvDiscrete
  from sb3_contrib.common.maskable.evaluation import evaluate_policy
  from sb3_contrib.common.maskable.utils import get_action_masks

  env = InvalidActionEnvDiscrete(dim=80, n_invalid_actions=60)
  model = MaskableRecurrentPPO("MlpLstmPolicy", env, verbose=1)
  model.learn(5000)

  # Evaluate using maskable evaluation
  mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=20, warn=False)
  print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")

  model.save("ppo_mask_recurrent")
  del model  # remove to demonstrate saving and loading

  model = MaskableRecurrentPPO.load("ppo_mask_recurrent")

  # Inference with both LSTM states and action masks
  obs = env.reset()
  # Cell and hidden state of the LSTM
  lstm_states = None
  num_envs = 1
  # Episode start signals are used to reset the lstm states
  episode_starts = np.ones((num_envs,), dtype=bool)

  while True:
      # Retrieve current action mask
      action_masks = get_action_masks(env)
      # Get action from model with both lstm_states and action_masks
      action, lstm_states = model.predict(
          obs,
          state=lstm_states,
          episode_start=episode_starts,
          deterministic=True,
          action_masks=action_masks
      )
      obs, reward, done, info = env.step(action)
      episode_starts = done


Using with custom environments
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If your environment implements invalid action masks but uses a different method name, you can use the ``ActionMasker`` wrapper:

.. code-block:: python

  import gymnasium as gym
  import numpy as np

  from sb3_contrib.common.maskable.policies import MaskableRecurrentActorCriticPolicy
  from sb3_contrib.common.wrappers import ActionMasker
  from sb3_contrib import MaskableRecurrentPPO


  def mask_fn(env: gym.Env) -> np.ndarray:
      # Do whatever you'd like in this function to return the action mask
      # for the current env. In this example, we assume the env has a
      # helpful method we can rely on.
      return env.valid_action_mask()


  env = ...  # Initialize env
  env = ActionMasker(env, mask_fn)  # Wrap to enable masking

  # MaskableRecurrentPPO behaves the same as RecurrentPPO unless the env is wrapped
  # with ActionMasker. If the wrapper is detected, the masks are automatically
  # retrieved and used when learning.
  model = MaskableRecurrentPPO(MaskableRecurrentActorCriticPolicy, env, verbose=1)
  model.learn(total_timesteps=10000)

  # Note that use of masks is manual and optional outside of learning,
  # so masking can be "removed" at testing time
  model.predict(observation, state=lstm_states, episode_start=episode_starts, action_masks=valid_action_array)


Parameters
----------

.. autoclass:: MaskableRecurrentPPO
  :members:
  :inherited-members:

.. _ppo_mask_recurrent_policies:

MaskableRecurrentPPO Policies
------------------------------

.. autoclass:: MlpLstmPolicy
  :members:
  :inherited-members:

.. autoclass:: sb3_contrib.common.maskable_recurrent.policies.MaskableRecurrentActorCriticPolicy
  :members:
  :noindex:

.. autoclass:: CnnLstmPolicy
  :members:

.. autoclass:: sb3_contrib.common.maskable_recurrent.policies.MaskableRecurrentActorCriticCnnPolicy
  :members:
  :noindex:

.. autoclass:: MultiInputLstmPolicy
  :members:

.. autoclass:: sb3_contrib.common.maskable_recurrent.policies.MaskableRecurrentMultiInputActorCriticPolicy
  :members:
  :noindex:
