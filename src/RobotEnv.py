from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import math
import mujoco
import mujoco.viewer
import numpy as np

SKRYPT_DIR = Path(__file__).resolve().parent
modelPath = SKRYPT_DIR / ".." / "model" / "ramie.xml"

class RobotEnv(gym.Env):

    metadata = {"render_modes": ["human"],
                "render_fps": 60
    }

    def __init__(
        self,
        xml_path=str(modelPath),
        frame_skip=5,
        max_episode_steps=1000,
        render_mode=None
    ):
        super().__init__()

        self.render_mode = render_mode

        # Wczytanie modelu MuJoCo
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.steps = 0

        # Liczba aktuatorów robota
        self.nu = self.model.nu

        # Zakres sterowania
        if not np.all(self.model.actuator_ctrllimited):
            raise ValueError(
                "Niektóre aktuatory nie mają zdefiniowanego "
                "zakresu ctrlrange. Ustal zakres sterowania."
            )

        ctrl_low = self.model.actuator_ctrlrange[:, 0]
        ctrl_high = self.model.actuator_ctrlrange[:, 1]

        self.action_space = spaces.Box(
            low=ctrl_low.astype(np.float32),
            high=ctrl_high.astype(np.float32),
            dtype=np.float32
        )

        # Obserwacja: pozycje i prędkości wszystkich DOF
        obs_size = self.model.nq + self.model.nv + 3

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float32
        )

        self.viewer = None

        self.object_joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "kostka_joint"
        )

        self.object_qpos_adr = self.model.jnt_qposadr[
            self.object_joint_id
        ]

        self.success_counter = 0
        self.required_success_steps = 20

    def _get_obs(self):
        positionObject = self.get_object_position("kostka_czerwona")
        positionArmCenter = self.get_object_position("chwytak")
        positionObject[2] += 0.15
        positionRelative = positionObject - positionArmCenter
        #print(f"rela: {positionRelative}")
        return np.concatenate([
            self.data.qpos,
            self.data.qvel,
            positionRelative
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        # Reset fizyki
        mujoco.mj_resetData(self.model, self.data)

        adr = self.object_qpos_adr

        # Losowanie pozycji
        x = self.np_random.uniform(-0.3, 0.6)
        y = self.np_random.uniform(0.3, 0.8)
        z = 0.055

        # Ustawienie pozycji
        self.data.qpos[adr:adr + 3] = [x, y, z]

        # Ustawienie orientacji (kwaternion jednostkowy)
        self.data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]

        # Zerowanie prędkości obiektu
        object_dof_adr = self.model.jnt_dofadr[
            self.object_joint_id
        ]

        self.data.qvel[object_dof_adr:object_dof_adr + 6] = 0

        self.data.ctrl[:] = 0

        mujoco.mj_forward(self.model, self.data)

        self.steps = 0

        return self._get_obs(), {}

    def step(self, action):

        # Ustawienie sterowania aktuatorami
        self.data.ctrl[:] = action

        # Wykonanie kilku kroków fizyki
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.steps += 1

        obs = self._get_obs()

        positionObject = self.get_object_position("kostka_czerwona")
        positionArm = self.get_object_position("chwytak")
        distance = math.sqrt((positionObject[0]-positionArm[0])**2+(positionObject[1]-positionArm[1])**2+(positionObject[2]+0.15-positionArm[2])**2)
        rotation = self.get_object_rotation("chwytak")
        z_axis = rotation[:, 2]
        angle = np.arccos(
            np.clip(np.dot(z_axis, [0, 0, 1]), -1.0, 1.0)
        )

        control_cost = 0.05 * np.sum(
            np.square(action)
        )

        reward = -distance - control_cost - max(0, 1.37 - angle, angle - 1.77)

        collision = self.check_collision_between("chwytak", "platforma")
        if not collision: collision = self.check_collision_between("palec1", "platforma")
        if not collision: collision = self.check_collision_between("palec2", "platforma")
        if not collision: collision = self.check_collision_between("palec3", "platforma")
        if not collision: collision = self.check_collision_between("ramie2", "platforma")
        if not collision: collision = self.check_collision_between("nadgarstek", "platforma")
        if not collision: collision = self.check_collision_between("palec1", "kostka")
        if not collision: collision = self.check_collision_between("palec2", "kostka")
        if not collision: collision = self.check_collision_between("palec3", "kostka")
        if not collision: collision = self.check_collision_between("chwytak", "kostka")

        if collision:
            reward -= 75.0

        # Kontrola poprawności symulacji
        terminated = not np.all(np.isfinite(obs))


        truncated = (
            self.steps >= self.max_episode_steps
        )

        success = False

        if positionObject[0]-0.05 < positionArm[0] < positionObject[0]+0.05 and \
            positionObject[1]-0.05 < positionArm[1] < positionObject[1]+0.05 and \
                positionObject[2]+0.05 < positionArm[2] < positionObject[2]+0.2 and 1.37 < angle < 1.77:
            self.success_counter += 1
            reward += 10.0
        else:
            self.success_counter = 0

        if self.success_counter >= self.required_success_steps:
            terminated = True
            success = True
            reward += 100.0

        info = {
            "distance": float(distance),
            "is_success": success
        }

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info
        )

    def get_object_position(self, name):

        body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            name
        )

        return self.data.geom_xpos[body_id].copy()

    def get_object_rotation(self, name):
        body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            name
        )

        return self.data.xmat[body_id].reshape(3, 3)

    def get_joint_position(self, name):
        return self.data.joint(name).xanchor.copy()
    def render(self):
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(
                    self.model,
                    self.data
                )
            self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def check_collision_between(self, geom_name1, geom_name2):

        id1 = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            geom_name1
        )

        id2 = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            geom_name2
        )

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            if (
                    (contact.geom1 == id1 and contact.geom2 == id2)
                    or
                    (contact.geom1 == id2 and contact.geom2 == id1)
            ):
                return True

        return False
