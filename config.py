import numpy as np

class Config:
    def __init__(self):
        # Impedance control parameters
        self.Md = np.diag([0.5, 0.5, 0.5, 0.1, 0.1, 0.1])  # Desired virtual inertia
        self.Dd = np.diag([20.0, 20.0, 20.0, 5.0, 5.0, 5.0])  # Desired virtual damping
        self.Kd = np.diag([100.0, 100.0, 100.0, 25.0, 25.0, 25.0])  # Desired virtual stiffness