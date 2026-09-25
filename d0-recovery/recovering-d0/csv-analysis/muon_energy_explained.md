# Calculating muon energy from the CSV

The CSV gives each simulated muon's transverse momentum, `sim_pt`, and pseudorapidity, `sim_eta`. These determine the magnitude of its momentum. Combining that momentum with the muon mass gives its total relativistic energy.

## 1. Transverse momentum is only part of the momentum

Take the beam direction to be the z-axis. The transverse momentum is

$$
p_T = \sqrt{p_x^2+p_y^2}.
$$

It measures momentum perpendicular to the beam. The full momentum also includes the component along the beam:

$$
p = \sqrt{p_T^2+p_z^2}.
$$

Thus, knowing only `sim_pt` generally does not tell us the full momentum.

## 2. Pseudorapidity tells us the direction

Pseudorapidity is defined using the angle $\theta$ from the positive beam axis:

$$
\eta=-\ln\tan\left(\frac{\theta}{2}\right).
$$

Since $p_T=p\sin\theta$ and $p_z=p\cos\theta$,

$$
\frac{p_z}{p_T}=\cot\theta.
$$

To connect this with $\eta$, use $\tan(\theta/2)=e^{-\eta}$ and the half-angle identity:

$$
\cot\theta
=\frac{1-\tan^2(\theta/2)}{2\tan(\theta/2)}
=\frac{e^\eta-e^{-\eta}}{2}
=\sinh\eta.
$$

Therefore,

$$
p_z=p_T\sinh\eta.
$$

Substituting into the momentum magnitude gives

$$
p=\sqrt{p_T^2+(p_T\sinh\eta)^2}
=p_T\sqrt{1+\sinh^2\eta}
=\boxed{p_T\cosh\eta}.
$$

The last step uses $\cosh^2\eta-\sinh^2\eta=1$. This momentum relation is exact for pseudorapidity; it does not require neglecting the muon's mass.

At $\eta=0$, the particle travels perpendicular to the beam and $p=p_T$. At larger $|\eta|$, more momentum lies along the beam, so the total momentum is larger for the same $p_T$. The sign of $\eta$ determines the sign of $p_z$, but does not affect the energy at fixed $p_T$ because $\cosh\eta$ is even.

## 3. Convert momentum to energy

The relativistic energy–momentum relation is

$$
E^2=p^2c^2+m_\mu^2c^4.
$$

Using units where $c=1$ gives

$$
E=\sqrt{p^2+m_\mu^2}
=\boxed{\sqrt{(p_T\cosh\eta)^2+m_\mu^2}},
$$

with the muon mass $m_\mu\approx0.10566\ \mathrm{GeV}$ in this unit convention.

## 4. Why we can set c = 1

Setting $c=1$ is a choice of units, not an approximation. The speed of light still has its usual physical value; we express quantities in units that absorb the explicit factors of $c$.

With $c$ written explicitly, particle physics uses:

| Quantity | Units |
| --- | --- |
| Energy $E$ | $\mathrm{GeV}$ |
| Momentum $p$ | $\mathrm{GeV}/c$ |
| Mass $m$ | $\mathrm{GeV}/c^2$ |

For example, if

$$
p=100\ \mathrm{GeV}/c,
\qquad m_\mu=0.10566\ \mathrm{GeV}/c^2,
$$

then

$$
pc=100\ \mathrm{GeV},
\qquad m_\mu c^2=0.10566\ \mathrm{GeV}.
$$

The energy is therefore

$$
E=\sqrt{(pc)^2+(m_\mu c^2)^2}
=\sqrt{100^2+0.10566^2}\ \mathrm{GeV}.
$$

This is why the numerical momentum and mass values can go directly into the formula. In natural units, we simply label energy, momentum, and mass in GeV. There is no extra factor of $3\times10^8$ to multiply into the CSV calculation.

If momentum were instead expressed in $\mathrm{kg\,m/s}$ and mass in kilograms, we would need to insert $c$ in $\mathrm{m/s}$ explicitly; the energy would then come out in joules. The key is to use one consistent unit system.

## 5. Worked example

For

$$
p_T=100\ \mathrm{GeV},\qquad \eta=0.9,
$$

using $c=1$,

$$
\cosh(0.9)\approx1.433086,
$$

so

$$
p=100\times1.433086\approx143.308639\ \mathrm{GeV}.
$$

Then

$$
E=\sqrt{(100\cosh(0.9))^2+0.10566^2}
\approx143.308677\ \mathrm{GeV}.
$$

Thus, to one decimal place, $E\approx143.3\ \mathrm{GeV}$.

The mass correction is tiny because $p\gg m_\mu$. Expanding the square root shows why:

$$
E=p\sqrt{1+\frac{m_\mu^2}{p^2}}
\approx p+\frac{m_\mu^2}{2p}.
$$

Therefore $E\approx p_T\cosh\eta$ is an excellent approximation at these momenta. Unlike setting $c=1$, neglecting the mass term **is** an approximation.

## 6. Calculation in Python

Assuming the CSV uses the momentum convention described above:

```python
import numpy as np

muon_mass = 0.10566  # GeV, with c = 1
pt = df["sim_pt"].to_numpy()
eta = df["sim_eta"].to_numpy()

p = pt * np.cosh(eta)
df["sim_energy_GeV"] = np.sqrt(p**2 + muon_mass**2)
```

This calculates an energy for each row. Before making a track energy histogram, make sure each simulated muon track is represented only once. If the CSV has one row per detector hit, the same track may appear repeatedly; use the dataset's event and simulated-track identifiers together to select unique tracks.

## 7. What this energy represents

- Using `sim_pt` and `sim_eta` gives the simulated true muon energy. Using reconstructed $p_T$ and $\eta$ in the same formula gives a reconstructed energy.
- The result is the muon's **total energy**, including rest energy. Its kinetic energy is $K=E-m_\mu$ when $c=1$.
- It is not the energy deposited in an individual detector hit.
- A muon energy histogram should count each simulated muon track once, even when that muon produces many detector hits.


## old notes....

### How the muon energy is calculated

The CSV provides each simulated muon's transverse momentum `sim_pt` and
pseudorapidity `sim_eta`. We calculate the magnitude of its momentum and then
its total relativistic energy:

$$
p = p_T\cosh(\eta), \qquad
E = \sqrt{p^2 + m_\mu^2}
  = \sqrt{\bigl(p_T\cosh(\eta)\bigr)^2 + m_\mu^2}.
$$

Here $p_T=\texttt{sim\_pt}$, $\eta=\texttt{sim\_eta}$, and the muon mass is
$m_\mu=0.10566\ \mathrm{GeV}$. We use units where $c=1$, so momentum, mass,
and energy are all expressed in GeV.

For example, if $p_T=100\ \mathrm{GeV}$ and $\eta=0.9$, then
$E\approx143.3\ \mathrm{GeV}$. At these momenta the mass term is small, so
$E\approx p_T\cosh(\eta)$.

The energy histogram counts each simulated muon track once. This is the
muon's total energy, not the energy deposited in a detector hit.
