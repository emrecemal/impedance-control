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
    robot_xml_path = str(ur10e.xml(ur10e.default_model))
    scene_xml_path = str(ur10e.xml("scene"))  # Includes floor, lights, and ur10e.xml

    # Load full scene into MjSpec and attach the F/T sensor to wrist_3_link
    spec = mujoco.MjSpec.from_file(scene_xml_path)
    wrist3 = spec.body("wrist_3_link")
    tool_body = wrist3.add_body(name="ee_tool", pos=[0, 0.1, 0], quat=[-1, 1, 0, 0])
    tool_body.mass = 0.001
    tool_body.inertia = [1e-6, 1e-6, 1e-6]

    tool_body.add_site(name="ft_site", pos=[0, 0, 0], size=[0.01, 0.01, 0.01])
    spec.add_sensor(name="ee_force", type=mujoco.mjtSensor.mjSENS_FORCE, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ft_site")
    spec.add_sensor(name="ee_torque", type=mujoco.mjtSensor.mjSENS_TORQUE, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ft_site")

    mj_model = spec.compile()
    mj_data = mujoco.MjData(mj_model)

    # Pinocchio loads only the robot model (without scene floor/lights)
    pin_model = pin.buildModelFromMJCF(robot_xml_path)
    pin_data = pin_model.createData()

    return mj_model, mj_data, pin_model, pin_data


class Simulation:
    def __init__(self, sim_end_time=930.0):
        mj_model, mj_data, pin_model, pin_data = load_model()
        self.mujoco_model = mj_model
        self.mujoco_data = mj_data
        self.sim_end_time = sim_end_time
        self.config = Config()
        
        self.robot_kinematics_dynamics = RobotKinematicsandDynamics(pin_model, pin_data)

    def reset(self):
        home_id = mujoco.mj_name2id(self.mujoco_model, mujoco.mjtObj.mjOBJ_KEY, "home")
        mujoco.mj_resetDataKeyframe(self.mujoco_model, self.mujoco_data, home_id)
        mujoco.mj_forward(self.mujoco_model, self.mujoco_data)
        
        # Sync Pinocchio to starting pose
        self.update()
        x_start = self.robot_kinematics_dynamics.get_end_effector_pose()

        # Initialize the imaginary compliant frame (x_c) and commanded joints (q_cmd) at the home pose
        self.p_c = x_start[:3].copy()
        self.quat_c = pin.Quaternion(x_start[6], x_start[3], x_start[4], x_start[5])
        self.vel_c = np.zeros(6)
        self.q_cmd = self.mujoco_data.qpos.copy()
        
    def update(self):
        q = self.mujoco_data.qpos
        v = self.mujoco_data.qvel
        self.robot_kinematics_dynamics.update(q, v)
        
    def controller(self, dt):
        # Nominal desired target (keep orientation aligned with home pose)
        p_des = np.array([0.5, 0.0, 0.5])
        quat_des = pin.Quaternion(0.0, 0.0, 0.7071068, 0.7071068)  # [w, x, y, z]
        vel_des = np.zeros(6)
        acc_des = np.zeros(6)

        # Read external force from wrist F/T sensor
        F_ext = self.get_ft_sensor_world()

        # =====================================================================
        # STAGE 1: Admittance ODE (Virtual Mass-Spring-Damper)
        # Computes how the imaginary compliant frame (p_c, quat_c) moves
        # =====================================================================
        pos_error = self.p_c - p_des
        dq = self.quat_c * quat_des.conjugate()
        if dq.w < 0.0:
            dq = pin.Quaternion(-dq.w, -dq.x, -dq.y, -dq.z)
        ori_error = pin.log3(dq.toRotationMatrix())

        error = np.concatenate((pos_error, ori_error))
        vel_error = self.vel_c - vel_des

        acc_c = acc_des + np.linalg.inv(self.config.Md) @ (
            F_ext - self.config.Dd @ vel_error - self.config.Kd @ error
        )

        # Integrate compliant velocity and compliant pose
        self.vel_c += acc_c * dt
        self.p_c += self.vel_c[:3] * dt
        self.quat_c = pin.Quaternion(pin.exp3(self.vel_c[3:] * dt)) * self.quat_c
        self.quat_c.normalize()

        # =====================================================================
        # STAGE 2: Closed-Loop Inverse Kinematics (CLIK)
        # Makes the robot's commanded joint angles q_cmd track (p_c, quat_c)
        # =====================================================================
        pin.forwardKinematics(self.robot_kinematics_dynamics.pin_model, self.robot_kinematics_dynamics.pin_data, self.q_cmd)
        pin.updateFramePlacements(self.robot_kinematics_dynamics.pin_model, self.robot_kinematics_dynamics.pin_data)

        frame_id = self.robot_kinematics_dynamics.pin_model.getFrameId("attachment_site")
        J = pin.computeFrameJacobian(
            self.robot_kinematics_dynamics.pin_model,
            self.robot_kinematics_dynamics.pin_data,
            self.q_cmd,
            frame_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )

        pose_ik = self.robot_kinematics_dynamics.pin_data.oMf[frame_id]
        err_ik_pos = self.p_c - pose_ik.translation
        err_ik_ori = pin.log3(self.quat_c.toRotationMatrix() @ pose_ik.rotation.T)
        err_ik = np.concatenate((err_ik_pos, err_ik_ori))

        lam = 1e-4
        J_pinv = J.T @ np.linalg.inv(J @ J.T + lam * np.eye(6))
        qdot_cmd = J_pinv @ (self.vel_c + self.config.Kik * err_ik)
        self.q_cmd += qdot_cmd * dt

        # Send joint position command to the unmodified UR10e position actuators
        self.mujoco_data.ctrl[:] = self.q_cmd
        
    def get_ft_sensor_world(self):
        site_id = self.mujoco_model.site("ft_site").id
        R_site = self.mujoco_data.site_xmat[site_id].reshape(3, 3)
        f_world = -R_site @ self.mujoco_data.sensordata[0:3]
        m_world = -R_site @ self.mujoco_data.sensordata[3:6]
        return np.concatenate((f_world, m_world))
        
    def run_live(self):
        dt = self.mujoco_model.opt.timestep  # Exact physics timestep (0.002 s)

        with mujoco.viewer.launch_passive(self.mujoco_model, self.mujoco_data, show_left_ui=False, show_right_ui=False) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = self.mujoco_model.body("base").id
            viewer.cam.distance = 2.5
            viewer.cam.elevation = 0
            viewer.cam.azimuth = 90

            start = time.perf_counter()
            while viewer.is_running() and (time.perf_counter() - start < self.sim_end_time):
                step_start = time.perf_counter()
                self.update()

                # Test: push with 30 N in +Y between t = 4s and t = 8s (moves 0.30 m since Kd_y = 100)
                self.mujoco_data.qfrc_applied[:] = 0.0
                if 4.0 < self.mujoco_data.time < 8.0:
                    tool_id = self.mujoco_model.body("ee_tool").id
                    site_pos = self.mujoco_data.site_xpos[self.mujoco_model.site("ft_site").id]
                    mujoco.mj_applyFT(
                        self.mujoco_model, self.mujoco_data,
                        np.array([0.0, 0.0, 1000.0]), np.zeros(3),
                        site_pos, tool_id, self.mujoco_data.qfrc_applied
                    )

                self.controller(dt)
                mujoco.mj_step(self.mujoco_model, self.mujoco_data)
                viewer.sync()

                wait = dt - (time.perf_counter() - step_start)
                if wait > 0:
                    time.sleep(wait)
                    
if __name__ == "__main__":
    sim = Simulation()
    sim.reset()
    sim.run_live()