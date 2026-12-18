"""Check the one-sided response of an identity STE and the local half quadratic."""
import numpy as np


def check_response():
    rng = np.random.default_rng(45)
    worst = 0.
    identity_error = 0.
    for trial in range(24):
        n = 32
        x = rng.standard_normal((n, 96))
        H = x@x.T / 96 + .01*np.eye(n)
        U = np.linalg.cholesky(np.linalg.inv(H)).T
        P = np.zeros_like(H)
        if trial % 2:
            T = .02*rng.standard_normal(H.shape)
            P = np.triu(T@U.T,1)@U
        W, noise, delta, G = rng.standard_normal((4, 8, n))

        def solve(offset):
            # Unit slope through downstream rounding, injecting an additive offset.
            X = W.copy()
            Q = np.zeros_like(W)
            for j in range(n):
                w = X[:,j:j+1]
                q = w + offset[:,j:j+1]
                Q[:,j:j+1] = q
                X[:,j+1:] -= ((w-q)/U[j,j]*U[j,j+1:] - w*P[j,j+1:])
            return Q

        I = np.eye(n)
        A = U/np.diag(U)[:,None]
        R = I+np.linalg.solve((I-P).T,(A-I).T).T
        eps = 1e-5
        fd = np.sum(G*(solve(noise+eps*delta)-solve(noise-eps*delta)))/(2*eps)
        predicted = np.sum(delta*(G@R.T))
        worst = max(worst,abs(fd-predicted))
        if not trial % 2:
            G_local = (solve(noise)-W) @ H
            idx = trial % n
            change = (G_local@R.T)[:,idx]*delta[:,idx]+.5*(delta[:,idx]/U[idx,idx])**2
            expected = .5*((noise[:,idx]+delta[:,idx])**2-noise[:,idx]**2)/U[idx,idx]**2
            identity_error=max(identity_error,np.max(abs(change-expected)))
    print("24 response checks. Max absolute errors", worst, identity_error)
    assert worst < 1e-6 and identity_error < 1e-10


if __name__ == "__main__":
    check_response()
