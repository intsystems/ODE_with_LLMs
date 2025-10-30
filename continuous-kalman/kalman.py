import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov
from typing import Optional, Tuple


class DiscreteKalmanFilter:
    """
    Standard Discrete Kalman Filter (for comparison)

    Uses Euler discretization:
        Phi = I + A*dt
        Q_d = L*dt
    """

    def __init__(self, A: np.ndarray, L: np.ndarray, C: np.ndarray, R: np.ndarray,
                 x0: Optional[np.ndarray] = None, P0: Optional[np.ndarray] = None):
        self.A = A
        self.L = L
        self.C = C
        self.R = R
        self.n = A.shape[0]
        self.m = C.shape[0]

        self.x = x0 if x0 is not None else np.zeros(self.n)
        self.P = P0 if P0 is not None else np.eye(self.n)

        self.x_history = [self.x.copy()]
        self.P_history = [self.P.copy()]
        self.innovation_norms = []

    def predict(self, dt: float):
        """Euler-based prediction"""
        Phi = np.eye(self.n) + self.A * dt
        Q_d = self.L * dt

        self.x = Phi @ self.x
        self.P = Phi @ self.P @ Phi.T + Q_d
        self.P = 0.5 * (self.P + self.P.T)

    def update(self, y: np.ndarray):
        """Standard Kalman update"""
        innovation = y - (self.C @ self.x)
        self.innovation_norms.append(np.linalg.norm(innovation))

        S = self.C @ self.P @ self.C.T + self.R
        K = self.P @ self.C.T @ np.linalg.inv(S)

        self.x = self.x + K @ innovation
        I_KC = np.eye(self.n) - K @ self.C
        self.P = I_KC @ self.P @ I_KC.T + K @ self.R @ K.T

    def process_measurements(self, measurements: np.ndarray, dt: float):
        """Process measurement sequence"""
        for y in measurements:
            self.predict(dt)
            self.update(y)
            self.x_history.append(self.x.copy())
            self.P_history.append(self.P.copy())

    def get_history(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get estimation history"""
        return (np.array(self.x_history),
                np.array(self.P_history),
                np.array(self.innovation_norms))


class ContinuousTimeSpatialKalmanFilter:
    """
    Continuous Time-Spatial Kalman Filter

    Models continuous-time dynamics:
        dx/dt = A*x(t) + G*w(t),  where E[w(t)w(s)^T] = Q_c*delta(t-s)

    Discrete measurements:
        y_k = C*x(t_k) + v_k,  where v_k ~ N(0, R)

    Uses exact discretization via matrix exponential for state transition
    and solves Lyapunov equation for process noise covariance.
    """

    def __init__(self, A: np.ndarray, L: np.ndarray, C: np.ndarray, R: np.ndarray,
                 x0: Optional[np.ndarray] = None, P0: Optional[np.ndarray] = None):
        """
        Initialize the CT-SKF

        Parameters:
        -----------
        A : ndarray, shape (n, n)
            Continuous-time system matrix (e.g., spatial differential operator)
        L : ndarray, shape (n, n)
            Process noise intensity matrix L = G*Q_c*G^T
        C : ndarray, shape (m, n)
            Measurement matrix
        R : ndarray, shape (m, m)
            Measurement noise covariance
        x0 : ndarray, shape (n,), optional
            Initial state estimate
        P0 : ndarray, shape (n, n), optional
            Initial error covariance
        """
        self.A = A
        self.L = L
        self.C = C
        self.R = R
        self.n = A.shape[0]  # state dimension
        self.m = C.shape[0]  # measurement dimension

        # Initialize state and covariance
        self.x = x0 if x0 is not None else np.zeros(self.n)
        self.P = P0 if P0 is not None else np.eye(self.n)

        # Storage for history
        self.x_history = [self.x.copy()]
        self.P_history = [self.P.copy()]
        self.innovation_norms = []

    def discretize(self, dt: float, method: str = 'exact') -> Tuple[np.ndarray, np.ndarray]:
        """
        Discretize continuous-time system

        Parameters:
        -----------
        dt : float
            Time step
        method : str, default='exact'
            'exact': Matrix exponential and Lyapunov equation
            'euler': First-order approximation (for comparison)

        Returns:
        --------
        Phi : ndarray, shape (n, n)
            Discrete state transition matrix
        Q_d : ndarray, shape (n, n)
            Discrete process noise covariance
        """
        if method == 'exact':
            # Exact discretization using matrix exponential
            Phi = expm(self.A * dt)

            # Solve continuous Lyapunov equation: A*Q + Q*A^T + L = dQ/dt
            # For discrete covariance: Q_d = integral_0^dt Phi(tau)*L*Phi(tau)^T dtau
            # This can be computed via Van Loan method or iterative integration
            Q_d = self._discretize_Q_lyapunov(dt)

        elif method == 'euler':
            # Euler approximation (standard discrete KF approach)
            Phi = np.eye(self.n) + self.A * dt
            Q_d = self.L * dt

        else:
            raise ValueError(f"Unknown discretization method: {method}")

        return Phi, Q_d

    def _discretize_Q_lyapunov(self, dt: float, substeps: int = 50) -> np.ndarray:
        """
        Compute discrete Q via numerical integration of Lyapunov ODE

        Solves: dX/dt = A*X + X*A^T + L, X(0) = 0
        """
        h = dt / substeps
        X = np.zeros_like(self.A)

        for _ in range(substeps):
            X = X + h * (self.A @ X + X @ self.A.T + self.L)

        return X

    def predict(self, dt: float):
        """
        Prediction step: propagate state and covariance forward in time

        Parameters:
        -----------
        dt : float
            Time step since last measurement
        """
        Phi, Q_d = self.discretize(dt, method='exact')

        # State prediction
        self.x = Phi @ self.x

        # Covariance prediction
        self.P = Phi @ self.P @ Phi.T + Q_d

        # Ensure symmetry (numerical stability)
        self.P = 0.5 * (self.P + self.P.T)

    def update(self, y: np.ndarray):
        """
        Update step: incorporate measurement

        Parameters:
        -----------
        y : ndarray, shape (m,)
            Measurement vector
        """
        # Innovation
        innovation = y - (self.C @ self.x)
        self.innovation_norms.append(np.linalg.norm(innovation))

        # Innovation covariance
        S = self.C @ self.P @ self.C.T + self.R

        # Kalman gain
        K = self.P @ self.C.T @ np.linalg.inv(S)

        # State update
        self.x = self.x + K @ innovation

        # Covariance update (Joseph form for numerical stability)
        I_KC = np.eye(self.n) - K @ self.C
        self.P = I_KC @ self.P @ I_KC.T + K @ self.R @ K.T

    def process_measurements(self, measurements: np.ndarray, dt: float):
        """
        Process a sequence of measurements

        Parameters:
        -----------
        measurements : ndarray, shape (T, m)
            Sequence of measurements
        dt : float
            Time between measurements
        """
        for y in measurements:
            self.predict(dt)
            self.update(y)
            self.x_history.append(self.x.copy())
            self.P_history.append(self.P.copy())

    def get_state_estimate(self) -> np.ndarray:
        """Get current state estimate"""
        return self.x.copy()

    def get_covariance(self) -> np.ndarray:
        """Get current error covariance"""
        return self.P.copy()

    def get_history(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get estimation history"""
        return (np.array(self.x_history),
                np.array(self.P_history),
                np.array(self.innovation_norms))
