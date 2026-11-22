from stable_baselines3 import SAC
from src import RobotEnv as re
from pathlib import Path
import time

SKRYPT_DIR = Path(__file__).resolve().parent
modelPath = SKRYPT_DIR / ".." / "model" / "ramie.xml"

env = re.RobotEnv(
    xml_path=str(modelPath),
    frame_skip=5,
    render_mode="human"
)

model = SAC.load("prototype_v02")

obs, info = env.reset()

try:
    while True:
        action, _ = model.predict(
            obs,
            deterministic=True
        )

        # Wykonujemy krok symulacji
        obs, reward, terminated, truncated, info = env.step(action)

        # Aktualizujemy wizualizację
        env.render()

        if terminated or truncated:
            obs, info = env.reset()

        time.sleep(0.001)

finally:
    env.close()
