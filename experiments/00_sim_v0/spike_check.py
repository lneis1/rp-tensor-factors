# Mechanism check: size of the spurious "mean-noise" spike, vectorised vs Kronecker-constrained
import numpy as np
P1,P2,T,se=10,37,300,0.02
rng=np.random.default_rng(0)
vec,kron=[],[]
for _ in range(500):
    xb = se*rng.standard_normal((P2,P1)).mean(0) if False else se*rng.standard_normal((P2,P1))/np.sqrt(T)
    vec.append((xb**2).sum())                      # max_u (u'xbar)^2 over unit u  = ||xbar||^2
    kron.append(np.linalg.svd(xb,compute_uv=False)[0]**2)  # max over u = b kron a
print("theory  vec  N se^2/T            =", P1*P2*se**2/T)
print("sim     vec  ||xbar_noise||^2    =", np.mean(vec))
print("theory  kron (sqrt p1+sqrt p2)^2 se^2/T =", (np.sqrt(P1)+np.sqrt(P2))**2*se**2/T)
print("sim     kron sigma_max^2          =", np.mean(kron))
print("ratio vec/kron =", np.mean(vec)/np.mean(kron))
