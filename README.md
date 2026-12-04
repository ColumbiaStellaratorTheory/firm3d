# firm3d

FIRM3D (Fast Ion Reduced Models in 3D) is a software suite for modeling of energetic particle dynamics in 3D magnetic fields. The guiding center equations of motion are integrated in magnetic fields represented in Boozer coordinates, including VMEC equilibria and Alfvén eigenmodes from AE3D or FAR3D. The core routines are based on [SIMSOPT](https://simsopt.readthedocs.io), but have been extended to include additional physics and diagnostics that are not typically required in the optimization context. This standalone framework enables more modular development of FIRM3D with minimal dependencies.

📖 **Documentation**: [Read the Docs](https://firm3d.readthedocs.io/) | 📚 **Examples**: See the `examples/` directory

- [Installation](#installation)
  - [macOS](#macos)
  - [Perlmutter](#perlmutter)
- [Magnetic field classes](#magnetic-field-classes)
  - [BoozerAnalytic](#boozeranalytic)
  - [BoozerRadialInterpolant](#boozerradialinterpolant)
  - [InterpolatedBoozerField](#interpolatedboozerfield)
- [Shear Alfvén wave field classes](#shear-alfvén-wave-field-classes)
  - [ShearAlfvenHarmonic](#shearalfvenharmonic)
  - [ShearAlfvenWavesSuperposition](#shearalfvenwavessuperposition)
- [Guiding center integration](#guiding-center-integration)
  - [Unperturbed guiding center integration](#unperturbed-guiding-center-integration)
  - [Perturbed guiding center integration](#perturbed-guiding-center-integration)
  - [Collisional tracing in Cartesian coordinates on the CPU](#collisional-tracing-in-cartesian-coordinates-on-the-cpu)
  - [Stopping criteria](#stopping-criteria)
  - [Trajectory saving](#trajectory-saving)
  - [Magnetic axis handling](#magnetic-axis-handling)
  - [Solvers and solver options](#solvers-and-solver-options)

## Installation

### macOS

All dependencies can be installed inside a conda environment using the provided install bash script located at `install/macOS/install_firm3d_osx.sh`.

### macOS on Apple Silicon, with the Metal GPU backend

```sh
bash install/macOS/install_firm3d_metal.sh
```

Builds FIRM3D with the Metal GPU backend into a uv-managed `.venv` at the
repository root, installs GSL and Open MPI through Homebrew (asking first),
and verifies the build with the Metal test suite. Re-run it after every
`git pull` to rebuild.

The Metal backend traces in single precision, since Apple GPUs have no FP64:
guiding centres in Boozer coordinates (vacuum, finite-beta and no-K fields,
with or without shear Alfvén waves, and with Coulomb collisions in vacuum and
finite-beta fields) and in vacuum Cartesian fields, with or without Coulomb
collisions. `docs/metal/` holds the design notes.

### Perlmutter (NERSC)

All dependencies can be installed inside a conda environment using the provided install bash script located at `install/perlmutter/install_firm3d_perlmutter.sh`.

## Equilibrium magnetic field classes

The equilibrium magnetic field in Boozer coordinates, an instance of ``BoozerMagneticField``, can be represented using a simple [analytic model](#boozeranalytic), a [radial interpolant](#boozerradialinterpolant) of a ``booz_xform`` equilibrium , or a [3D interpolant](#interpolatedboozerfield).

An important attribute of ``BoozerMagneticField`` classes is ``field_type``, which can be ``vac`` (vacuum field), ``no_k`` (does not retain the radial covariatn component), or an empty string (no assumptions made). By default, the ``field_type`` will determine the ``mode`` used for guiding center tracing, ``gc_vac``, ``gc_noK``, or ``gc``.

### BoozerAnalytic

Computes a `BoozerMagneticField` based on a first-order expansion in
distance from the magnetic axis (Landreman & Sengupta, Journal of Plasma
Physics 2018). A possibility to include a QS-breaking perturbation is added, so the magnetic field strength is expressed as,

```math
B(s,\theta,\zeta) = B_0 \left(1 + \overline{\eta} \sqrt{2s\psi_0/\overline{B}}\cos(\theta - N \zeta)\right) + B_{0z}\cos(m\theta-n\zeta),
```

the covariant components of equilibrium field are,

```math
G(s) = G_0 + s G_1 \\

I(s) = I_0 + s I_1 \\

K(s,\theta,\zeta) = \sqrt{2s\psi_0/\overline{B}} K_1 \sin(\theta - N \zeta),
```

and the rotational transform is,

```math
\iota(s) = \iota_0.
```

While formally $I_0 = I_1 = G_1 = K_1 = 0$, these terms have been included
in order to test the guiding center equations at finite beta.


### BoozerRadialInterpolant

The magnetic field can be computed at any point in Boozer coordinates using radial spline interpolation (``scipy.interpolate.make_interp_spline``) and an inverse Fourier transform in the two angles. While the Fourier representation is more accurate, typically [InterpolatedBoozerField](#interpolatedboozerfield) is used inside the tracing loop due to its efficiency. If given a `VMEC` output file, performs a Boozer coordinate transformation using ``booz_xform``. If given a ``booz_xform`` output file, the Boozer transformation must be performed with all surfaces on the VMEC half grid, and with `phip`, `chi`, `pres`, and `phi` saved in the file.

Field evaluations are parallelized over the number of Fourier harmonics over CPUs, given the communicator `comm`. In addition, the evaluations are parallelized over threads with OpenMP. Because the guiding center tracing routines
are also parallelized over CPUs with MPI, we don't recommend passing `comm` to ``BoozerRadialInterpolant`` if it is
being passed to a tracing routine.

### Preparing `booz_xform` equilibrium

As stated above, the `booz_xform` equilibrium must be performed with all surfaces on the VMEC half grid, and with `phip`, `chi`, `pres`, and `phi` saved in the file. This can be done using the [C++ implementation](https://github.com/hiddenSymmetries/booz_xform) with the main branch, by passing `flux=True` to `read_wout()`:

```
import booz_xform as bx

b = bx.Booz_xform()
b.read_wout(wout_filename,True)
b.mboz = mboz
b.nboz = nboz
b.run()
b.write_boozmn(boozmn_filename)
```
Equilibria produced with the [STELLOPT implementation](https://github.com/PrincetonUniversity/STELLOPT) can also be used.

### InterpolatedBoozerField

This field takes an existing ``BoozerMagneticField`` instance, such as [BoozerRadialInterpolant](#boozerradialinterpolant), and interpolates it on a regular grid in $(s,\theta,\zeta)$. This resulting interpolant can then be evaluated very quickly inside the tracing loop.

## Shear Alfvén wave field classes

Given an equilibrium field $\textbf{B}_0$, a shear Alfvén wave is modeled through the perturbed electrostatic potential, $\Phi$, and parameter $\alpha$ defining the perturbed vector potential $\delta \textbf{A} = \alpha \textbf{B}_0$. The perturbed electric and magnetic fields then satisfy:

```math
\delta \textbf{E} = -\nabla \Phi - B_0 \frac{\partial \alpha}{\partial t} \\
\delta \textbf{B} = \nabla \times \left(\alpha \textbf{B}_0 \right).
```

The parameter $\alpha$ is related to $\Phi$ given ideal Ohm's law:
```math
\nabla_{||} \Phi = -B_0 \frac{\partial \alpha}{\partial t}.
```

In the ``ShearAlfvenWave`` classes, the equilibrium field is prescribed as a ``BoozerMagneticField`` class in addition to input parameters determining $\Phi$.

### ShearAlfvenHarmonic

This class initializes a Shear Alfvén Wave with a scalar potential of the form:

```math
  \Phi(s, \theta, \zeta, t) = \hat{\Phi}(s) \sin(m \theta - n \zeta + \omega t + \phi_0),
```

where $\hat{\Phi}(s)$ is a radial profile, $m$ is the poloidal mode number, $n$ is the toroidal mode number, $\omega$ is the frequency, and $\phi_0$ is the phase shift. The perturbed parallel vector potential parameter, $\alpha$, is then determined by ideal Ohm's law. This representation is used to describe SAWs propagating in an equilibrium magnetic field $\textbf{B}_0$.

### ShearAlfvenWavesSuperposition

Class representing a superposition of multiple Shear Alfvén Waves (SAWs).

This class models the superposition of multiple Shear Alfvén waves, combining their scalar potentials $\Phi$, vector potential parameters $\alpha$, and their respective derivatives to represent a more complex wave structure in the equilibrium field $\textbf{B}_0$.

The superposition of waves is initialized with a base wave, which defines the reference equilibrium field $\textbf{B}_0$ for all subsequent waves added to the superposition. All added waves must have the same $\textbf{B}_0$ field.

See Paul et al., JPP (2023; 89(5):905890515. doi:10.1017/S0022377823001095) for more details.

## Unperturbed guiding center integration

Guiding center integration in Boozer coordinates is performed using equations of motion obtained from the Littlejohn Lagrangian,
```math
L(\psi,\theta,\zeta,\rho_{||})  = q\left(\left[\psi + I  \rho_{||}\right] \dot{\theta} + \left[- \chi + G \rho_{||} \right] \dot{\zeta} + \rho_{||} K \dot{\psi}\right)  - \frac{\rho_{||}^2 B^2q^2}{2m} - m\mu B ,
```
where $2\pi \psi$ is the toroidal flux, $2\pi \chi$ is the poloidal flux, $q$ is the charge, $m$ is the mass, $\rho_{||} = m v_{||}/(q B)$, $\mu = v_\perp^2/(2B)$ is the magnetic moment per unit mass (so that $m\mu B = \tfrac{1}{2}mv_\perp^2$, matching the convention used elsewhere in this document), and the covariant form of the magnetic field is,
```math
\textbf{B} = G(\psi) \nabla \zeta + I(\psi) \nabla \theta + K(\psi,\theta,\zeta) \nabla \psi.
```
See R. White, Theory of Tokamak Plasmas, Sec. 3.2.

The trajectory information is saved as $(s,\theta,\zeta,v_{||})$, where $s = \psi/\psi_0$ is the toroidal flux normalized to its (signed) value on the boundary, $2\pi\psi_0$.

Various integrators, equations of motion, and solver options are detailed below.

### Vacuum and general modes

The primary routine for unperturbed guiding center integration is ``trace_particles_boozer``.

In the case of ``mode='gc_vac'`` we solve the guiding center equations under the vacuum assumption, i.e $G =$ const. and $I = 0$

```math
\dot s = -B_{,\theta} \frac{m\left(\frac{v_{||}^2}{B} + \mu \right)}{q \psi_0} \\

\dot \theta = B_{,s} m\frac{\frac{v_{||}^2}{B} + \mu}{q \psi_0} + \frac{\iota v_{||} B}{G} \\

\dot \zeta = \frac{v_{||}B}{G} \\

\dot v_{||} = -(\iota B_{,\theta} + B_{,\zeta})\frac{\mu B}{G}, \\
```

where $q$ is the charge, $m$ is the mass, and $v_\perp^2 = 2\mu B$.

In the case of ``mode='gc'`` we solve the general guiding center equations for an MHD equilibrium:

```math
  \dot s = (I B_{,\zeta} - G B_{,\theta})\frac{m\left(\frac{v_{||}^2}{B} + \mu\right)}{\iota D \psi_0} \\
  \dot \theta = \left((G B_{,\psi} - K B_{,\zeta}) m\left(\frac{v_{||}^2}{B} + \mu\right) - C v_{||} B\right)\frac{1}{\iota D} \\
  \dot \zeta = \left(F v_{||} B - (B_{,\psi} I - B_{,\theta} K) m\left(\frac{v_{||}^2}{B}+ \mu\right)\right) \frac{1}{\iota D} \\
  \dot v_{||} = (CB_{,\theta} - FB_{,\zeta})\frac{\mu B}{\iota D} \\
  C = - \frac{m v_{||} K_{,\zeta}}{B}  - q \iota + \frac{m v_{||}G'}{B} \\
  F = - \frac{m v_{||} K_{,\theta}}{B} + q + \frac{m v_{||}I'}{B} \\
  D = (F G - C I)/\iota
```
where primes indicate differentiation wrt $\psi$. In the case ``mod='gc_noK'``, the above equations are used with $K=0$.

## Perturbed guiding center integration

In the case of ``mode='gc_vac'`` we solve the guiding center equations under the vacuum assumption, i.e. $G =$ const. and $I = 0$.

```math
\dot s      = \left(-B_{,\theta} m \frac{\frac{v_{||}^2}{B} + \mu}{q} + \alpha_{,\theta}B v_{||} - \Phi_{,\theta}\right)\frac{1}{\psi_0} \\
\dot \theta = B_{,\psi} m \frac{\frac{v_{||}^2}{B} + \mu}{q} + (\iota - \alpha_{,\psi} G) \frac{v_{||}B}{G} + \Phi_{,\psi} \\
\dot \zeta  = \frac{v_{||}B}{G} \\
\dot v_{||} = -\frac{B}{Gm} \Bigg(m\mu \left(B_{,\zeta} + \alpha_{,\theta}B_{,\psi}G + B_{,\theta}(\iota - \alpha_{,\psi}G)\right) \\
              + q \left(\dot\alpha G + \alpha_{,\theta}G\Phi_{,\psi} + (\iota - \alpha_{,\psi}G)\Phi_{,\theta} + \Phi_{,\zeta}\right)\Bigg) \\
              + \frac{v_{||}}{B} (B_{,\theta}\Phi_{,\psi} - B_{,\psi} \Phi_{,\theta})
```
where $q$ is the charge, $m$ is the mass, and $v_\perp^2 = 2\mu B$.

**Note:** the current implementation has no perturbed guiding-center RHS that retains a general $K(s,\theta,\zeta)$. For perturbed tracing, `mode='gc'` and `mode='gc_noK'` both evaluate the $K=0$ equations shown below; a full-$K$ equilibrium is silently treated as $K=0$ whenever a shear Alfvén wave perturbation is present. This differs from unperturbed tracing, where `mode='gc'` does retain the general $K$-dependent equations shown above.

In the case of ``mode='gc'`` we solve the guiding center equations with $K=0$:
```math
   \dot{s} = \Bigg(-G \Phi_{,\theta}q + I\Phi_{,\zeta}q
                    + B qv_{||}(\alpha_{,\theta}G-\alpha_{,\zeta}I)
                    + (-B_{,\theta}G + B_{,\zeta}I)
                    \left(\frac{mv_{||}^2}{B} + m\mu\right)\Bigg)\frac{1}{D \psi_0} \\
   \dot{\theta} = \Bigg(G q \Phi_{,\psi}
                   + B q v_{||} (-\alpha_{,\psi} G - \alpha G_{,\psi} + \iota)
                   - G_{,\psi} m v_{||}^2 + B_{,\psi} G \left(\frac{mv_{||}^2}{B} + m\mu\right)\Bigg)\frac{1}{D} \\
   \dot{\zeta} =  \Bigg(-I (B_{,\psi} m \mu + \Phi_{,\psi} q)
                    + B q v_{||} (1 + \alpha_{,\psi} I + \alpha I'(\psi))
                    + \frac{m v_{||}^2}{B} (B I'(\psi) - B_{,\psi} I)\Bigg)\frac{1}{D} \\
   \dot{v_{||}} = \Bigg(\frac{Bq}{m} \Big(-m \mu (B_{,\zeta}(1 + \alpha_{,\psi} I + \alpha I'(\psi))
                     + B_{,\psi} (\alpha_{,\theta} G - \alpha_{,\zeta} I)
                     + B_{,\theta} (\iota - \alpha G'(\psi) - \alpha_{,\psi} G)) \\
                     - q \Big(\dot{\alpha} \left(G + I (\iota - \alpha G'(\psi)) + \alpha G I'(\psi)\right)
                     + \left(\alpha_{,\theta} G - \alpha_{,\zeta} I\right) \Phi_{,\psi} \\
                     + \left(\iota - \alpha G_{,\psi} - \alpha_{,\psi} G\right) \Phi_{,\theta}
                     + \left(1 + \alpha I'(\psi) + \alpha_{,\psi} I\right) \Phi_{,\zeta}\Big) \Big) \\
                     + \frac{q v_{||}}{B} \left((B_{,\theta} G - B_{,\zeta} I) \Phi_{,\psi}
                     + B_{,\psi} \left(I \Phi_{,\zeta} - G \Phi_{,\theta}\right)\right) \\
                     + v_{||} \big(m \mu \left(B_{,\theta} G'(\psi) - B_{,\zeta} I'(\psi)\right) \\
                     + q \left(\dot \alpha \left(G'(\psi) I - G I'(\psi)\right) \\
                     + G'(\psi) \Phi_{,\theta} - I'(\psi)\Phi_{,\zeta}\right)\big)\Bigg)\frac{1}{D} \\
  D = q (G + I(-\alpha G'(\psi) + \iota) + \alpha G I'(\psi))
                + \frac{m v_{\|}}{B} \left(-G'(\psi)I + G I'(\psi)\right)
```

## Collisional tracing in Cartesian coordinates on the CPU

*Added in this fork.* `firm3d.field.cartesian_collisions` traces guiding
centres in a coil field in Cartesian coordinates, $(x, y, z, v_{||})$, with
Monte Carlo Coulomb collisions on Maxwellian backgrounds: the CPU counterpart
of the GPU's `trace_particles_cartesian_with_collisions_gpu`. Upstream firm3d
has no CPU tracer in Cartesian coordinates, and simsopt's has no collisions,
so this fork combines the two:

- **The orbit is simsopt's.** The vacuum guiding-centre equations, the field
  evaluation (an `InterpolatedField`'s interpolation and its stellarator
  symmetry and field-period maps), the step sizing and the dense-output
  Dormand-Prince stepper are ported from
  [simsopt](https://github.com/hiddenSymmetries/simsopt)
  (`src/simsoptpp/tracing.cpp`, `magneticfield_interpolated.h`,
  `tracing.h`), as are the losses: a particle stops where a
  `SurfaceClassifier`'s signed distance to the plasma boundary turns
  negative. simsopt is © Simsopt contributors and distributed under the MIT
  License; the ported C++ is `src/firm3dpp/cartesian_field.h`, which carries
  that licence's notice.
- **The collisions are firm3d's.** After every accepted step the kick of
  `trace_particles_boozer_with_collisions` (drift by explicit Euler plus the
  Milstein noise term, sub-cycled, following ASCOT5) is applied to
  $(v, \xi)$, with the background profiles read at a flux label tabulated
  beside the field, as the GPU kernels read theirs.

```python
from firm3d.field.cartesian_collisions import (
    cartesian_collision_field,
    classifier_stopping_criterion,
    trace_particles_cartesian_with_collisions,
)

# bsh: a simsopt InterpolatedField of the coils (degree 3, nfp, stellsym=True);
# sc: a SurfaceClassifier(surface, h=0.1, p=2); flux_label: (N, 3) (r, phi, z) -> s
field = cartesian_collision_field(bsh, 3, nfp, True, flux_label)
res_tys, res_hits = trace_particles_cartesian_with_collisions(
    field, xyz_inits, parallel_speeds, backgrounds, tmax=1e-2, tol=1e-6,
    stopping_criteria=[classifier_stopping_criterion(sc, 0.1, 2)], comm=comm,
)  # per particle, rows [t, x, y, z, v_par, v]
```

With no backgrounds it follows `simsopt.field.trace_particles(...,
mode="gc_vac")` to rounding over the first steps, after which the two part
by the integration error (`tests/field/test_cartesian_collisions.py`). By
design it differs where simsopt's field is not defined: off the
interpolation grids (which the stages of a step leaving the plasma reach)
firm3d's interpolant extrapolates from the nearest cell, as the GPU kernels
do. A lost particle's last row is the end of the step that left the plasma.
It runs about twice as fast as simsopt's tracer (measured on an Apple M4
across the benchmarks' Cartesian fields and tolerances), as it calls its
interpolants directly rather than through simsopt's field interface.
With `dt_save` it records each trajectory every `dt_save`, from the step's
dense output, as `trace_particles_boozer` does; a field built without a
`flux_label` traces without collisions only. The benchmarks' Cartesian CPU
legs run it, with and without collisions (`benchmarks/`).

## Stopping criteria

Guiding center integration is continued until the maximum integration time, `tmax`, is reached, or until one of the `StoppingCriteria` is hit. All of these are imported from `firm3d.field.tracing`. Available stopping criteria include:
- `MaxToroidalFluxStoppingCriterion`: stop when trajectory reaches a maximum value of normalized toroidal flux (e.g., $s=1$ indicates the plasma boundary)
- `MinToroidalFluxStoppingCriterion`: stop when trajectory reaches a minimum value of normalized toroidal flux. Sometimes a point close to the axis, e.g. $s = 10^{-3}$, is chosen to avoid numerical issues associated with the coordinate singularity.
- `ToroidalTransitStoppingCriterion`: stop when the toroidal angle increases by an integer multiple of $2\pi$. Useful for resonance detection.
- `IterationStoppingCriterion`: stop when a number of iterations is reached.
- `StepSizeStoppingCriterion`: stop when the step size gets too small. When using adaptive timestepping, can avoid particles getting "stuck" due to small step size.

To stop on a parallel-velocity crossing (e.g. when a particle mirrors), pass the target value(s) via the `vpars` argument to `trace_particles_boozer`/`trace_particles_boozer_perturbed` with `vpars_stop=True`, rather than a `StoppingCriterion` subclass; see [Trajectory saving](#trajectory-saving) below.

## Trajectory saving

There are two ways the trajectory information can be saved: by recording "hits" of user-defined coordinate planes (e.g., Poincaré sections), or by recording uniform time intervals of the trajectory. The routines `trace_particles_boozer` or `trace_particles_boozer_perturbed` return this information in the tuple `(res_tys,res_hits)`.

- If `forget_exact_path=False`, the parameter `dt_save` determines the time interval for trajectory saving. (Note that if this parameter is made too small, one may run into memory issues.) This trajectory information is returned in `res_tys`, which is a list (length = number of particles) of numpy arrays with shape `(nsave,5)`. Here `nsave` is the number of timesteps saved. Each row contains the time and the state, `[t, s, theta, zeta, v_par]`. If `forget_exact_path=True`, only the state at the initial and final time will be returned.
- The "hits" are defined through the input lists `phases`, `n_zetas`, `m_thetas`, `omegas`, and `vpars`. If `phases` is specified, the trajectory will be recorded when $n_\zeta \zeta + m_\theta \theta - \omega t$ hits the values given in the `phases` array, with $n_\zeta$, $m_\theta$, and $\omega$ given elementwise by the `n_zetas`, `m_thetas`, and `omegas` arrays (all four lists must have the same length). This feature is useful for defining the Poincaré map for passing particles (with or without a single-harmonic shear Alfvén wave). If `vpars` is specified, the trajectory will be recorded when the parallel velocity hits a given value. For example, the Poincaré map for trapped particles is defined by recording the points with $v_{||} = 0$. The hits are returned in `res_hits`, which is a list (length = number of particles) of numpy arrays with shape `(nhits,6)`, where `nhits` is the number of hits of a coordinate plane or stopping criteria. Each row of the array contains `[time] + [idx] + state`, where `idx` tells us which of the hit planes or stopping criteria was hit. If `idx>=0` and `idx<len(phases)`, then the `phases[idx]` plane was hit. If `idx>=len(phases)`, then the `vpars[idx-len(phases)]` plane was hit. If `idx<0`, then `stopping_criteria[int(-idx)-1]` was hit. The state vector is `[s, theta, zeta, v_par]`.

## Magnetic axis handling

The coordinate singularity at the magnetic axis can be handled in several ways using the keyword argument `axis` passed to
`trace_particles_boozer` and `trace_particles_boozer_perturbed`.
- If `axis=0`, the trajectory will be integrated in standard Boozer coordinates $(s,\theta,\zeta)$. If this is used, it is recommended that one passes a `MinToroidalFluxStoppingCriterion` to prevent particles from passing to $s < 0$.
- If `axis=1`, the trajectory will be integrated in the pseudo-Cartesian coordinates $(\sqrt{s}\cos(\theta),\sqrt{s}\sin(\theta),\zeta)$, but all trajectory information will be saved in the standard Boozer coordinates $(s,\theta,\zeta)$. This option prevents particles from passing to $s < 0$. Because the equations of motion are mapped from $(s,\theta,\zeta)$ to $(\sqrt{s}\cos(\theta),\sqrt{s}\sin(\theta),\zeta)$, a division by $\sqrt{s}$ is performed. Thus this option may be ill-behaved near the axis.
- If `axis=2`, the trajectory will be integrated in the pseudo-Cartesian coordinates $(s\cos(\theta),s\sin(\theta),\zeta)$, but all trajectory information will be saved in the standard Boozer coordinates $(s,\theta,\zeta)$. This option prevents particles from passing to $s < 0$. No division by $s$ is required to map to this coordinate system. This option is recommended if one would like to integrate near the magnetic axis.

## Solvers and solver options

By default the Runge-Kutta Dormand-Prince 5(4) method implemented in [Boost](https://www.boost.org/doc/libs/1_54_0/boost/numeric/odeint/stepper/runge_kutta_dopri5.hpp) is used to integrate the ODEs. Adaptive time stepping is performed to satisfy the user-prescribed relative and absolute error tolerance parameters, `reltol` and `abstol`.

If `ODE_solver="symplectic"` is passed to `trace_particles_boozer`, a symplectic solver is used with step size `dt`. The semi-implicit Euler scheme described in [Albert, C. G., et al. (2020). Symplectic integration with non-canonical quadrature for guiding-center orbits in magnetic confinement devices. Journal of computational physics, 403, 109065](https://doi.org/10.1016/j.jcp.2019.109065) is implemented. A root solve is performed to map from non-canonical to canonical variables, with tolerance given by `roottol`. If `predictor_step=True`, the initial guess for the next step is improved using first derivative information. A third option, `ODE_solver="dormand_prince"`, uses an alternative adaptive Dormand-Prince implementation with a configurable minimum timestep, `DP_hmin`.

## Parallel tracing with MPI

The CPU tracers (`trace_particles_boozer`, `trace_particles_boozer_perturbed`, the Boozer collisional tracers and
`trace_particles_cartesian_with_collisions`) trace particles in parallel across the ranks of the communicator `comm`.
In this fork they hand particles out one at a time to whichever rank is free (upstream gives each rank a fixed
block). Traces differ in cost: a lost particle stops early, and a slow one takes about twice the median. With fixed
blocks, the ranks that finish early sit idle. On 10 ranks of an M4 that cost 13–28% of the wall time at 100 particles
and 3–8% at 1,000; handed out one at a time, 4–7% and under 1%. Each node takes a contiguous block of particles, in
proportion to its ranks, and hands it out from a counter in the node's shared memory, so clusters spanning several
nodes work under any MPI. Every rank receives all results, in particle order, and each particle's trace (including a
collisional trace's random seed, `rng_seed` plus its index) depends only on its index, so results are identical
whatever the number of ranks. Once all ranks have finished, a failed particle's own exception is raised on the rank
that traced it (as in a serial run), and a `RuntimeError` naming the particle on the others.
