from stable_baselines3 import SAC
from src import RobotEnv as re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

SKRYPT_DIR = Path(__file__).resolve().parent
modelPath = SKRYPT_DIR / ".." / "model" / "ramie.xml"

env = re.RobotEnv(
    xml_path=str(modelPath),
    frame_skip=5,
    render_mode="human"
)

model = SAC.load("../model_v01")


joint_names = [
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5"
]

trajectories = {name: [] for name in joint_names}

obs, info = env.reset()

try:
    while True:
        action, _ = model.predict(
            obs,
            deterministic=True
        )

        # Wykonujemy krok symulacji
        obs, reward, terminated, truncated, info = env.step(action)

        for name in joint_names:
            trajectories[name].append(
                env.get_joint_position(name)
            )

        if terminated or truncated:
            obs, info = env.reset()
            break

finally:
    env.close()

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

for name, positions in trajectories.items():
    positions = np.array(positions)
    ax.plot(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        '-o',
        markersize = 3,
        label=name
    )
cord = list(trajectories.values())
ramie = cord[0]
ramie2 = cord[1]
nadgarstek = cord[2]
chwytak = cord[3]
for ra, ra2, nadg, chwy in zip(ramie, ramie2, nadgarstek, chwytak):
    listTmp = [ra, ra2, nadg, chwy]
    x, y, z = zip(*listTmp)
    ax.plot(x, y, z, 'k', alpha=0.1)

ax.set_xlabel("X [m]")
ax.set_ylabel("Y [m]")
ax.set_zlabel("Z [m]")

ax.legend()
plt.show()