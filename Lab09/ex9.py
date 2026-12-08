import numpy as np
import pymc as pm
import pytensor

# Workaround pentru compilarea PyTensor pe macOS
pytensor.config.cxx = ""

np.random.seed(42)

# a) Generarea datelor
N = 100

alpha_real = 2.5
beta_real = 0.5
sigma_real = 1.0

x = np.random.uniform(0, 20, N)
eps = np.random.normal(0, sigma_real, N)
y = alpha_real + beta_real * x + eps

# b) Regresie liniara Bayesiana
with pm.Model() as model:
    alpha = pm.Normal("alpha", mu=0, sigma=10)
    beta = pm.Normal("beta", mu=0, sigma=1)
    sigma = pm.HalfCauchy("sigma", beta=5)
    mu = alpha + beta * x
    pm.Normal("y_pred", mu=mu, sigma=sigma, observed=y)
    idata = pm.sample(2000, tune=2000, chains=4, random_seed=42)

alpha_est = idata.posterior["alpha"].mean().item()
beta_est = idata.posterior["beta"].mean().item()
sigma_est = idata.posterior["sigma"].mean().item()

print("Parametri reali vs estimati:")
print(f"Alpha: {alpha_real:.3f} | {alpha_est:.3f}")
print(f"Beta:  {beta_real:.3f} | {beta_est:.3f}")
print(f"Sigma: {sigma_real:.3f} | {sigma_est:.3f}")
