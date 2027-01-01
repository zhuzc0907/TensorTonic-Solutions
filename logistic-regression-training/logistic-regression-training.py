import numpy as np

def _sigmoid_inplace(z, out):
    np.negative(z, out=out)
    np.exp(out, out=out)
    out += 1.0
    np.reciprocal(out, out=out)
    return out

def train_logistic_regression(X, y, lr=0.1, steps=1000):
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float32)
    N, D = X.shape

    w = np.zeros(D, dtype=np.float32)
    b = np.float32(0.0)
    X_T = np.ascontiguousarray(X.T)          # (D, N) C 连续

    z = np.empty(N, dtype=np.float32)
    p = np.empty(N, dtype=np.float32)
    e = np.empty(N, dtype=np.float32)
    dw = np.empty(D, dtype=np.float32)

    for _ in range(steps):
        np.matmul(X, w, out=z)
        z += b
        _sigmoid_inplace(z, p)
        np.subtract(p, y, out=e)
        np.matmul(X_T, e, out=dw)
        dw *= (lr / N)
        w -= dw
        b -= lr * e.mean()

    return w, b