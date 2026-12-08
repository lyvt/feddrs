import numpy as np


class PxInjector:

    def __init__(self,
                 nu: float,
                 delta: float,
                 C_cont: list,
                 benign_label: int,
                 valid_range: tuple = (0.0, 1.0),
                 noise_scale: float = 0.01,
                 seed: int = 0,
                 mode: str = 'pc1'):
        if mode not in ('pc1', 'toward_attack'):
            raise ValueError(f"PxInjector: unknown mode '{mode}'")
        self.mode = mode
        self.nu = nu
        self.delta = delta
        self.C_cont = np.array(C_cont, dtype=int)
        self.benign_label = benign_label
        self.valid_lo, self.valid_hi = valid_range
        self.noise_scale = noise_scale
        self.rng = np.random.default_rng(seed)

        self._ready = False
        self._benign_X = None
        self._shift_vector = None


    def setup(self, benign_X: np.ndarray, attack_X: np.ndarray = None):
        benign_X = np.asarray(benign_X, dtype=np.float64)
        m = len(benign_X)
        if m < 2:
            raise ValueError(f"PxInjector.setup: need at least 2 benign rows, got {m}")

        B_cont = benign_X[:, self.C_cont]

        if self.mode == 'toward_attack':
            if attack_X is None or len(attack_X) < 1:
                print("[PxInjector] setup: no attack rows, 'toward_attack' injection disabled")
                return False
            A_cont = np.asarray(attack_X, dtype=np.float64)[:, self.C_cont]
            direction = A_cont.mean(axis=0) - B_cont.mean(axis=0)
            self._shift_vector = self.delta * direction
            self._benign_X = benign_X
            self._ready = True
            print(f"[PxInjector] setup (toward_attack): {m} benign rows, "
                  f"{len(A_cont)} attack rows, "
                  f"||mu_a - mu_b||={np.linalg.norm(direction):.4f}, "
                  f"||shift||={np.linalg.norm(self._shift_vector):.4f}")
            return True

        cov = np.cov(B_cont, rowvar=False)
        if cov.ndim == 0:
            cov = cov.reshape(1, 1)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        lambda1 = float(eigenvalues[-1])
        v1 = eigenvectors[:, -1]

        self._shift_vector = self.delta * np.sqrt(max(lambda1, 0.0)) * v1
        self._benign_X = benign_X
        self._ready = True

        print(f"[PxInjector] setup: {m} benign rows, "
              f"|C_cont|={len(self.C_cont)}, "
              f"lambda1={lambda1:.4f}, "
              f"||shift||={np.linalg.norm(self._shift_vector):.4f}")
        return True


    def inject(self, X_train: np.ndarray, Y_train: np.ndarray):
        if not self._ready:
            return X_train, Y_train

        n_inj = int(np.floor(self.nu * len(X_train)))
        if n_inj == 0:
            return X_train, Y_train

        idx = self.rng.integers(0, len(self._benign_X), size=n_inj)
        x_src = self._benign_X[idx].copy()

        x_src[:, self.C_cont] += self._shift_vector
        x_src[:, self.C_cont] += (
            self.noise_scale
            * self.rng.standard_normal((n_inj, len(self.C_cont)))
        )
        x_src[:, self.C_cont] = np.clip(
            x_src[:, self.C_cont], self.valid_lo, self.valid_hi
        )
        y_inj = np.full(n_inj, self.benign_label, dtype=Y_train.dtype)

        X_aug = np.concatenate([X_train, x_src], axis=0)
        Y_aug = np.concatenate([Y_train, y_inj], axis=0)
        return X_aug, Y_aug

    @property
    def is_ready(self):
        return self._ready
