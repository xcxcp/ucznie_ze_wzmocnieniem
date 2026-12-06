import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
import RobotEnv as re
from pathlib import Path

SKRYPT_DIR = Path(__file__).resolve().parent
modelPath = SKRYPT_DIR / ".." / "model" / "ramie.xml"
class SuccessCallback(BaseCallback):

    def __init__(self, verbose=0):
        super().__init__(verbose)

        self.successes = []
        self.total_episodes = 0

    def _on_step(self):

        infos = self.locals["infos"]
        dones = self.locals["dones"]

        for done, info in zip(dones, infos):

            if done:
                success = info.get("is_success", False)

                self.successes.append(int(success))
                self.total_episodes += 1

                recent = self.successes[-100:]

                success_rate = np.mean(recent)

                self.logger.record(
                    "custom/success_rate",
                    success_rate
                )

                self.logger.record(
                    "custom/total_episodes",
                    self.total_episodes
                )

        return True

env = re.RobotEnv(
    xml_path=str(modelPath),
    frame_skip=5
)

env = Monitor(
    env,
    info_keywords=("is_success",)
)

callback = SuccessCallback()

model = SAC(
    "MlpPolicy",
    env,
    learning_rate=0.0005,
    n_steps=2048,
    batch_size=64,
    gamma=0.95,
    verbose=1,
    tensorboard_log="./logs/"
)
try:
    model.learn(total_timesteps=1_600_000, callback=callback)
except KeyboardInterrupt:
    print("Learning stopped manually, saving model")
finally:
    model.save("../model_v02")