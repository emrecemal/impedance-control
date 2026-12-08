import numpy as np
import pinocchio as pin


class RobotKinematicsandDynamics:
    def __init__(self, pin_model, pin_data):
        self.pin_model = pin_model
        self.pin_data = pin_data

    def update(self, q, v):
        self.q = q
        self.v = v
        # computeAllTerms computes FK (with a=0), Jacobians, M, C, g, nle, crba, ccrba
        pin.computeAllTerms(self.pin_model, self.pin_data, q, v)
        pin.forwardKinematics(self.pin_model, self.pin_data, q, v, np.zeros(self.pin_model.nv))
        pin.updateFramePlacements(self.pin_model, self.pin_data)
        pin.computeJointJacobiansTimeVariation(self.pin_model, self.pin_data, q, v)

    def get_end_effector_pose(self, frame_name="attachment_site"):
        frame_id = self.pin_model.getFrameId(frame_name)
        return pin.SE3ToXYZQUAT(self.pin_data.oMf[frame_id])  # [x, y, z, qx, qy, qz, qw]

    def get_end_effector_velocity(self, frame_name="attachment_site"):
        frame_id = self.pin_model.getFrameId(frame_name)
        vel = pin.getFrameVelocity(
            self.pin_model, self.pin_data, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        return np.concatenate((vel.linear, vel.angular))

    def get_end_effector_jacobian(self, frame_name="attachment_site"):
        frame_id = self.pin_model.getFrameId(frame_name)
        return pin.computeFrameJacobian(
            self.pin_model, self.pin_data, self.q, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )

    def get_end_effector_jacobian_time_derivative_times_dq(self, frame_name="attachment_site"):
        frame_id = self.pin_model.getFrameId(frame_name)
        acc = pin.getFrameClassicalAcceleration(
            self.pin_model, self.pin_data, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        return np.concatenate((acc.linear, acc.angular))

    def get_dynamics(self):
        M = self.pin_data.M
        h = self.pin_data.nle
        g = self.pin_data.g
        return M, h, g