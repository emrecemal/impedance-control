import numpy as np

class Config:
    def __init__(self):
        # Impedance control parameters
        self.Md = np.diag([5.0, 5.0, 5.0, 0.5, 0.5, 0.5])  # Desired virtual inertia
        self.Dd = np.diag([45.0, 45.0, 45.0, 5.0, 5.0, 5.0])  # Desired virtual damping
        self.Kd = np.diag([100.0, 100.0, 100.0, 20.0, 20.0, 20.0])  # Desired virtual stiffness
        self.Kik = 20.0  # IK gain