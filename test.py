import time

import mujoco
import mujoco.viewer
import numpy as np
from config import Config
import pinocchio as pin
import mujoco_menagerie as mm

from robotKinematicsandDynamics import RobotKinematicsandDynamics


def load_model(model_name="universal_robots_ur10e"):
    ur10e = mm.get(model_name)

    # Load MuJoCo model and data (use ur10e.model() if you want the full scene with floor/lights)
    mj_model = ur10e.model()
    mj_data = mujoco.MjData(mj_model)

    # Get the specific robot XML path and load it into Pinocchio
    xml_path = str(ur10e.xml(ur10e.default_model))
    pin_model = pin.buildModelFromMJCF(xml_path)
    pin_data = pin_model.createData()

    return mj_model, mj_data, pin_model, pin_data


class Simulation:
    def __init__(self, sim_end_time=930.0, mode="natural"):
        mj_model, mj_data, pin_model, pin_data = load_model()
        self.mujoco_model = mj_model
        self.mujoco_data = mj_data
        self.sim_end_time = sim_end_time
        self.mode = mode
        self.config = Config()
        
        self.robot_kinematics_dynamics = RobotKinematicsandDynamics(pin_model, pin_data)

    def reset(self):
        home_id = mujoco.mj_name2id(self.mujoco_model, mujoco.mjtObj.mjOBJ_KEY, "home")
        mujoco.mj_resetDataKeyframe(self.mujoco_model, self.mujoco_data, home_id)
        mujoco.mj_forward(self.mujoco_model, self.mujoco_data)
        
    def update(self):
        q = self.mujoco_data.qpos
        v = self.mujoco_data.qvel
        self.robot_kinematics_dynamics.update(q, v)
        
        # print("Current end-effector pose:", self.robot_kinematics_dynamics.get_end_effector_pose())
    
    def controller(self):
        xddot_des = np.zeros(6)
        xdot_des = np.zeros(6)
        x_des = np.array([0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0])  # [x, y, z, qx, qy, qz, qw]

        x_cur = self.robot_kinematics_dynamics.get_end_effector_pose()
        xdot_cur = self.robot_kinematics_dynamics.get_end_effector_velocity()
        
        M, h, g = self.robot_kinematics_dynamics.get_dynamics()
        J = self.robot_kinematics_dynamics.get_end_effector_jacobian()
        Jdot_dq = self.robot_kinematics_dynamics.get_end_effector_jacobian_time_derivative_times_dq()

        # 6D Velocity & Pose Error
        vel_error = xdot_cur - xdot_des
        pos_error = x_cur[:3] - x_des[:3]

        q_cur = pin.Quaternion(x_cur[6], x_cur[3], x_cur[4], x_cur[5])
        q_des = pin.Quaternion(x_des[6], x_des[3], x_des[4], x_des[5])
        dq = q_cur * q_des.conjugate()
        if dq.w < 0.0:
            dq = pin.Quaternion(-dq.w, -dq.x, -dq.y, -dq.z)
        ori_error = pin.log3(dq.toRotationMatrix())
        error = np.concatenate((pos_error, ori_error))
        
        # Dynamically consistent pseudoinverse J# (handles both 6-DOF and 7-DOF arms)
        M_inv = np.linalg.inv(M)
        Lambda = np.linalg.inv(J @ M_inv @ J.T)
        J_bar = M_inv @ J.T @ Lambda

        if self.mode == "full":
            F_ext = np.zeros(6)

            xddot_cmd = xddot_des - Jdot_dq + np.linalg.inv(self.config.Md) @ (
                F_ext - self.config.Dd @ vel_error - self.config.Kd @ error)
            tau = M @ J_bar @ xddot_cmd + h - J.T @ F_ext
        
        elif self.mode == "natural":
            xddot_cmd = xddot_des - Jdot_dq
            tau = M @ J_bar @ xddot_cmd + h - J.T @ (self.config.Dd @ vel_error + self.config.Kd @ error)
            
        self.mujoco_data.ctrl[:] = tau

    def run_live(self):
        with mujoco.viewer.launch_passive(self.mujoco_model, self.mujoco_data, show_left_ui=False, show_right_ui=False,) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = self.mujoco_model.body("base").id
            viewer.cam.distance = 2.5
            viewer.cam.elevation = 0
            viewer.cam.azimuth = 90
            
            start = time.perf_counter()
            while viewer.is_running() and (time.perf_counter() - start < self.sim_end_time):
                step_start = time.perf_counter()
                self.update()
                self.controller()
                mujoco.mj_step(self.mujoco_model, self.mujoco_data)
                viewer.sync()
                wait = self.mujoco_model.opt.timestep - (time.perf_counter() - step_start)
                if wait > 0:
                    time.sleep(wait)
                    
if __name__ == "__main__":
    sim = Simulation()
    sim.reset()
    sim.run_live()