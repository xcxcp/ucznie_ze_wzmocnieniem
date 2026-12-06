import time

import numpy as np
import mujoco
from pathlib import Path
import RobotEnv as re


class IKAgent:

    def __init__(
        self,
        env,
        damping=0.1,
        perturbations=None,
        max_delta=None,
        probe_frames=None,
    ):
        self.env = env.unwrapped
        self.model = self.env.model
        self.data = self.env.data

        self.damping = damping

        self.actuator_names = [
            "podstawa",
            "silownik",
            "ramie2",
            "nadgarstek",
            "chwytak",
        ]

        self.actuator_ids = [
            mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )
            for name in self.actuator_names
        ]

        if any(i < 0 for i in self.actuator_ids):
            raise ValueError("Nie znaleziono któregoś actuatoru")

        self.ee_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "chwytak",
        )

        self.ctrl_low = self.model.actuator_ctrlrange[
            self.actuator_ids, 0
        ].copy()

        self.ctrl_high = self.model.actuator_ctrlrange[
            self.actuator_ids, 1
        ].copy()

        # Wspólny zakres actuatoru i jointu silownika.
        self.ctrl_high[1] = min(
            self.ctrl_high[1], 0.22
        )

        self.eps = np.array(
            perturbations if perturbations is not None
            else [0.01, 0.002, 0.01, 0.01, 0.01],
            dtype=float,
        )

        self.max_delta = np.array(
            max_delta if max_delta is not None
            else [0.05, 0.01, 0.05, 0.05, 0.05],
            dtype=float,
        )

        self.probe_frames = (
            probe_frames
            if probe_frames is not None
            else self.env.frame_skip
        )

        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state_size = mujoco.mj_stateSize(
            self.model, self.state_spec
        )

        self.last_ctrl = None
        self.phase = "approach"

    def reset(self):
        self.last_ctrl = None
        self.phase = "approach"

    # -----------------------------------------------
    # Stan symulacji
    # -----------------------------------------------

    def save_state(self):
        state = np.zeros(self.state_size)

        mujoco.mj_getState(
            self.model,
            self.data,
            state,
            self.state_spec,
        )

        # Ctrl zapisujemy osobno.
        ctrl = self.data.ctrl.copy()

        return state, ctrl

    def restore_state(self, saved):
        state, ctrl = saved

        mujoco.mj_setState(
            self.model,
            self.data,
            state,
            self.state_spec,
        )

        self.data.ctrl[:] = ctrl

        mujoco.mj_forward(self.model, self.data)

    # -----------------------------------------------
    # Pozycje
    # -----------------------------------------------

    def get_ee_position(self):
        return self.data.geom_xpos[self.ee_id].copy()

    def get_target(self):
        target = np.asarray(
            self.env.get_object_position("kostka_czerwona"),
            dtype=float,
        ).copy()

        if self.phase == "approach":
            return target + np.array([0.0, 0.0, 0.25])

        elif self.phase == "descend":
            return target + np.array([0.0, 0.0, 0.15])

        elif self.phase == "hold":
            return target + np.array([0.0, 0.0, 0.15])

        return target

    def update_phase(self):
        ee_pos = self.get_ee_position()
        cube_pos = self.env.get_object_position("kostka_czerwona")
        xy_error = np.linalg.norm(
            cube_pos[:2] - ee_pos[:2]
        )

        z_error = abs(
            (cube_pos[2] + 0.25) - ee_pos[2]
        )

        if self.phase == "approach":
            if xy_error < 0.03 and z_error < 0.02:
                self.phase = "descend"

        elif self.phase == "descend":
            if (
                abs(cube_pos[0] - ee_pos[0]) < 0.05
                and abs(cube_pos[1] - ee_pos[1]) < 0.05
                and cube_pos[2] + 0.05 < ee_pos[2] < cube_pos[2] + 0.20
            ):
                self.phase = "hold"

    def get_orientation_error(self):
        rotation = self.env.get_object_rotation("chwytak")

        z_axis = rotation[:, 2]
        world_z = np.array([0.0, 0.0, 1.0])

        angle = np.arccos(
            np.clip(np.dot(z_axis, world_z), -1.0, 1.0)
        )

        target_angle = np.pi / 2

        return target_angle - angle
    # -----------------------------------------------
    # Próba symulacyjna
    # -----------------------------------------------

    def simulate_probe(self, ctrl):

        self.data.ctrl[self.actuator_ids] = ctrl

        for _ in range(self.probe_frames):
            mujoco.mj_step(self.model, self.data)

        return self.get_ee_position()

    # -----------------------------------------------
    # Jacobian względem ctrl
    # -----------------------------------------------

    def numerical_jacobian(self, ctrl):

        saved = self.save_state()

        J = np.zeros((3, 5))

        try:
            for i in range(5):

                minus = ctrl.copy()
                plus = ctrl.copy()

                minus[i] = max(
                    self.ctrl_low[i],
                    ctrl[i] - self.eps[i],
                )

                plus[i] = min(
                    self.ctrl_high[i],
                    ctrl[i] + self.eps[i],
                )

                denominator = plus[i] - minus[i]

                if denominator < 1e-8:
                    continue

                self.restore_state(saved)
                p_minus = self.simulate_probe(minus)

                self.restore_state(saved)
                p_plus = self.simulate_probe(plus)

                J[:, i] = (
                    p_plus - p_minus
                ) / denominator

        finally:
            self.restore_state(saved)

        return J

    def orientation_jacobian(self, ctrl):

        saved = self.save_state()

        J = np.zeros((1, 5))

        try:
            for i in range(5):

                minus = ctrl.copy()
                plus = ctrl.copy()

                minus[i] = max(
                    self.ctrl_low[i],
                    ctrl[i] - self.eps[i],
                )

                plus[i] = min(
                    self.ctrl_high[i],
                    ctrl[i] + self.eps[i],
                )

                denominator = plus[i] - minus[i]

                if denominator < 1e-8:
                    continue

                self.restore_state(saved)
                p_minus = self.simulate_probe(minus)

                self.restore_state(saved)
                p_plus = self.simulate_probe(plus)

                J[0, i] = (
                    p_plus - p_minus
                ) / denominator

        finally:
            self.restore_state(saved)

        return J

    # -----------------------------------------------
    # Damped Least Squares
    # -----------------------------------------------

    def solve(self, J, error):

        A = (
            J @ J.T
            + self.damping**2 * np.eye(3)
        )

        return J.T @ np.linalg.solve(A, error)

    # -----------------------------------------------
    # Jedna korekta na jeden krok środowiska
    # -----------------------------------------------

    def predict(self, obs, deterministic=True):

        target = self.get_target()
        current = self.get_ee_position()

        error = target - current

        # Aktualne sterowania.
        ctrl = self.data.ctrl[
            self.actuator_ids
        ].copy()

        ctrl = np.clip(
            ctrl,
            self.ctrl_low,
            self.ctrl_high,
        )

        if np.linalg.norm(error) < 0.015:
            self.last_ctrl = ctrl.copy()
            return ctrl.astype(np.float32), None

        # Prawdziwy Jacobian względem actuator ctrl.
        J = self.numerical_jacobian(ctrl)

        delta = self.solve(J, error)

        delta *= 0.25

        # Ograniczenie zmian sterowania.
        delta = np.clip(
            delta,
            -self.max_delta,
            self.max_delta,
        )

        new_ctrl = np.clip(
            ctrl + delta,
            self.ctrl_low,
            self.ctrl_high,
        )

        self.last_ctrl = new_ctrl.copy()

        return new_ctrl.astype(np.float32), None


if __name__ == "__main__":
    SKRYPT_DIR = Path(__file__).resolve().parent
    modelPath = SKRYPT_DIR / ".." / "model" / "ramie.xml"

    env = re.RobotEnv(
        xml_path=str(modelPath),
        frame_skip=5,
        render_mode="human"
    )
    obs, info = env.reset(seed=42)
    ik_agent = IKAgent(env, damping=0.05, max_delta=[0.01, 0.001, 0.01, 0.01, 0.01])

    done = False
    success_rate = 0
    for i in range(20):
        while not done:
            action, _ = ik_agent.predict(obs)

            obs, reward, terminated, truncated, info = env.step(action)
            ik_agent.update_phase()
            env.render()
            done = terminated or truncated

            if info["is_success"]:
                print("Sukces IK!")
                success_rate += 1

            time.sleep(0.005)
        obs, info = env.reset()
        ik_agent.reset()
        done = False
print("IK success_rate: ", success_rate)