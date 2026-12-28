# Suzuki–Trotter simulation of two coupled qubits

**USC EE 520 · Optional quantum computing project**

How many Trotter steps does it take to reproduce excitation transfer between two qubits? At resonance, one step is exact. Away from resonance, the same circuit can predict complete transfer when the Hamiltonian predicts only 31.66%. This project traces that difference from the two-state solution through Qiskit Aer to measurements on IBM Quantum.

| Experiment | Scope | Result |
|---|---|---|
| [Noiseless simulation](#qiskit-aer-sweep) | 1,040 parameter combinations | At $\Delta/J=4$, increasing from 1 to 8 steps reduced mean ideal-to-exact total variation distance by **98.6%** across 65 times. |
| [IBM Quantum](#ibm-quantum-experiment) | 11 circuits, 11,264 shots on `ibm_boston` | At $\Delta/J=4$, increasing from 1 to 4 steps reduced mean hardware-to-exact distance by **94.2%** across two times. |

![Resonant exchange on IBM Boston. The measured excitation moves from q0 to q1 and back over five sampled times.](figures/hardware/01_resonant_exchange.png)

At resonance, the measured excitation probability reached **98.24%** on $q_1$ at $Jt=\pi/4$ and **98.44%** on $q_0$ at $Jt=\pi/2$. Each marker represents a separately prepared circuit with a 95% Wilson interval. The curves show the exact solution.

[Reproduce offline](#reproduce-offline) · [Simulation data](data/local_sweep.csv) · [Hardware counts](data/hardware/raw_counts.csv) · [Processed measurements](data/hardware/processed.csv)

## Physical model

The model represents each of two coupled superconducting transmons by its two lowest levels. The coupling, frequency difference and simulated time set digital gate angles. The experiment leaves the processor's physical frequencies and coupler settings under backend control.

With $\hbar=1$, exchange strength $J$ and detuning $\Delta=\omega_0-\omega_1$ have units of angular frequency. The scaled time $Jt$ is dimensionless. Splitting the Hamiltonian into exchange and detuning gives

$$
H=A+B,\qquad
A=J(X_0X_1+Y_0Y_1),\qquad
B=\frac{\Delta}{4}(Z_1-Z_0).
$$

In [Qiskit bit order](https://quantum.cloud.ibm.com/docs/en/qiskit/bit-ordering), the basis is $\lvert q_1q_0\rangle$. Applying `X` to $q_0$ prepares $\lvert01\rangle$. The $XX$ and $YY$ amplitudes add between $\lvert01\rangle$ and $\lvert10\rangle$ and cancel between $\lvert00\rangle$ and $\lvert11\rangle$. Both $A$ and $B$ conserve the excitation number.

### Excitation transfer

In the ordered basis $(\lvert01\rangle,\lvert10\rangle)$, the Hamiltonian reduces to

$$
H_1=\begin{pmatrix}
\Delta/2 & 2J \\
2J & -\Delta/2
\end{pmatrix},\qquad
H_1^2=\Omega^2 I,\qquad
\Omega=\sqrt{4J^2+\Delta^2/4}.
$$

Grouping even and odd powers of $H_1$ gives $e^{-iH_1t}=I\cos(\Omega t)-iH_1\sin(\Omega t)/\Omega$. The off-diagonal element is the transfer amplitude. Squaring its magnitude gives the excitation probability on $q_1$.

$$
\langle10\rvert e^{-iHt}\lvert01\rangle=-i\frac{2J}{\Omega}\sin(\Omega t),
\qquad
P_1(t)=\frac{16J^2}{16J^2+\Delta^2}\sin^2(\Omega t).
$$

In this sector $P_0=1-P_1$. When $J=\Delta=0$, the initial state is stationary. At resonance, $P_1=\sin^2(2Jt)$, so for positive $J$ the excitation first transfers completely at $Jt=\pi/4$ and returns at $\pi/2$. The [analytical detuning curves](figures/local/02_detuning.png) show how the maximum transfer falls from 100% to 80%, 50% and 20% for $\Delta/J=0,2,4,8$.

## First-order Suzuki–Trotter circuit

For $r$ steps of duration $h=t/r$, the first-order Lie–Trotter formula approximates the target unitary by

$$
e^{-iHt}\approx U_r(t)=\left(e^{-iBh}e^{-iAh}\right)^r.
$$

The rightmost factor acts first. Since $XX$ and $YY$ commute, the two exchange rotations together implement $e^{-iAh}$ exactly. The [Pauli rotation convention](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.RXXGate) is $R_P(\theta)=e^{-i\theta P/2}$. In time order, [`circuits.py`](circuits.py) applies

```text
                 ┌──────────── repeat r times ────────────┐
q0  |0⟩ ── X ────┤ RXX(2Jh) ── RYY(2Jh) ── RZ(−Δh/2)      ├── meas[0]
                 │    │           │                       │
q1  |0⟩ ─────────┤ RXX(2Jh) ── RYY(2Jh) ── RZ(+Δh/2)      ├── meas[1]
                 └────────────────────────────────────────┘
```

Each vertical connection denotes one two-qubit gate. At resonance $B=0$. With nonzero coupling and detuning, $[A,B]\ne0$ and the leading splitting error per step is of order $h^2$. For fixed $t$, the first-order operator error is bounded by a term of order $1/r$. Individual probability errors can fall faster.

**Why one step misses detuning.** The final $Z$ rotations change phases only. For $r=1$ there is no later exchange gate to convert that phase difference into a change in population. At $\Delta/J=4$ and $Jt=\pi/4$, the one-step circuit therefore gives $P_1=1$ while exact evolution gives $0.31656$. The [operator tests](tests/test_circuits.py) check relative phases as well as populations.

## Qiskit Aer sweep

[`theory.py`](theory.py) computes the **exact** reference by applying `scipy.linalg.expm` to the full $4\times4$ Hamiltonian. [`simulation.py`](simulation.py) uses the [Aer statevector simulator](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html) without a noise model. The **ideal** distribution comes from the statevector immediately before measurement. The **sampled** distribution comes from 1,024 shots of the same circuit.

The grid fixes $J=1$ and crosses four detunings $\Delta/J\in\lbrace 0,2,4,8\rbrace$ with four step counts $r\in\lbrace 1,2,4,8\rbrace$ and 65 times $Jt=k\pi/128$ for $k=0,\ldots,64$. This gives **1,040 combinations** and **1,064,960 simulated shots**. Each 65-circuit batch uses seed $520+65b$, where $b$ is the zero-based batch index with step count varying fastest. The [sweep CSV](data/local_sweep.csv) records the seed and time index for each circuit.

![At detuning four, ideal Aer transfer approaches the exact curve as the step count rises from one to eight.](figures/local/03_convergence.png)

For any two distributions, the total variation distance (TVD) over all four bitstrings is

$$
D(p,q)=\frac{1}{2}\sum_{x\in\lbrace 00,01,10,11\rbrace}\lvert p_x-q_x\rvert.
$$

The table averages each distance over all 65 times at $\Delta/J=4$, with equal weight per time.

| Steps | Ideal vs exact | Sampled vs ideal | Sampled vs exact |
|---:|---:|---:|---:|
| 1 | 0.341550 | 0.007793 | 0.341934 |
| 2 | 0.126833 | 0.010218 | 0.124562 |
| 4 | 0.019924 | 0.007763 | 0.024125 |
| 8 | 0.004777 | 0.007404 | 0.009354 |

The mean approximation error fell by **98.6%**, calculated as $100(1-\bar D_8/\bar D_1)$ using unrounded means. At eight steps, mean sampling error exceeded mean approximation error. The distances obey the triangle inequality and need not add. See the [mean error plot](figures/local/04_error.png) and the [resonant control](figures/local/01_resonance.png).

## IBM Quantum experiment

One [Sampler](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/get-started-with-sampler) job on `ibm_boston` mapped $q_0$ to physical qubit 43 and $q_1$ to 56. The selection procedure screened connected pairs using two-qubit gate error, readout error and coherence times. It ranked candidates using the calibrated costs of the compiled circuits. The [execution calibration](data/hardware/calibration.json) lists both qubits in logical order, with coherence times in seconds.

The transpiler used optimization level 1, seed 520 and a fixed initial layout. Before submission, the code verified native instructions, measurement wiring and the state on the two occupied wires against the ordered matrix product, up to global phase. The [compiled workload](data/hardware/workload.csv) contained 72 CZ gates across the 11 circuit definitions, with a maximum depth of 83.

| Setting | Steps | Simulated times $Jt$ | Circuits |
|---|---|---|---:|
| Resonance, $\Delta/J=0$ | 1 | $0,\ \pi/8,\ \pi/4,\ 3\pi/8,\ \pi/2$ | 5 |
| Detuned, $\Delta/J=4$ | 1, 2, 4 | $\pi/4,\ 3\pi/8$ | 6 |

### What the hardware measured

All **11,264 shots** enter the analysis, including `00` and `11`. With $p_x$ the observed frequency of bitstring $x$, the excited-state marginals are $P_0=p_{01}+p_{11}$ and $P_1=p_{10}+p_{11}$. The [raw counts](data/hardware/raw_counts.csv) give the following resonant results.

| Event | Excited qubit | Count | Probability | 95% Wilson interval |
|---|---|---:|---:|---:|
| Transfer at $Jt=\pi/4$ | $q_1$ | $(1004+2)/1024$ | **98.24%** | 97.24–98.89% |
| Return at $Jt=\pi/2$ | $q_0$ | $(1004+4)/1024$ | **98.44%** | 97.48–99.04% |

These are marginal excitation probabilities. The exclusive outcomes `10` at transfer and `01` at return each occurred 1,004 times. The additional `11` shots explain the difference between the two marginals.

![At both detuned times, the four-step hardware measurements are closest to the exact Hamiltonian transfer probability.](figures/hardware/03_trotter_convergence.png)

At $Jt=\pi/4$, the measured detuned transfer probability moved from 0.9912 with one step to 0.2920 with four, compared with the exact 0.3166. The ideal four-step circuit still overshoots the target at 0.3567. The [matched-time comparison](figures/hardware/02_detuning.png) shows both detunings.

### Approximation, sampling and hardware error

Comparing hardware with the ideal circuit captures device effects and shot noise. Comparing hardware with exact theory also includes the Trotter approximation. The [processed table](data/hardware/processed.csv) includes all three distances per circuit. These means use only the two detuned times, so the ideal-to-exact column has a different time grid from the Aer table.

| Steps | Ideal vs exact | Hardware vs ideal | Hardware vs exact |
|---:|---:|---:|---:|
| 1 | 0.582748 | 0.023438 | 0.567612 |
| 2 | 0.119360 | 0.031738 | 0.108139 |
| 4 | 0.026740 | 0.059842 | 0.033101 |

**Four steps gave the closest measured distribution to the target Hamiltonian at both times.** Mean hardware-to-exact TVD fell by **94.2%** relative to one step. Yet the four-step circuits had the largest measured distance from their own ideal outputs. Device effects and finite sampling can partly cancel the approximation error.

![The hardware-to-exact distance falls at both sampled times. Hardware-to-ideal differences have overlapping sampling bounds.](figures/hardware/04_discrepancy.png)

[`hardware_analysis.py`](hardware_analysis.py) computes pointwise [Wilson intervals](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) for the qubit marginals and $p_{00}+p_{11}$. For TVD, applying Hoeffding's inequality and a union bound over the 14 nonempty proper subsets of four outcomes gives a conservative 95% sampling radius

$$
\epsilon=\sqrt{\frac{\log(14/0.05)}{2n}}\approx 0.05245,\qquad n=1024.
$$

The triangle inequality carries this radius to the measured distance from either fixed reference, with endpoints clipped to $[0,1]$. The bounds assume independent, identically distributed shots within each circuit. They do not cover drift across runs or give a confidence interval for the percentage reduction.

## Reproduce offline

Tested with Python 3.14.7. From a terminal with Python 3.14 on the path, clone the project and create a virtual environment.

```sh
git clone https://github.com/zaminty13/Suzuki-Trotter-Decomposition.git
cd Suzuki-Trotter-Decomposition
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash or Zsh. Then run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python theory.py --J 1 --delta 4 --t 0.5
python simulation.py --output results/local
python hardware_analysis.py --output results/hardware
```

The theory example gives $P_1=0.4878407820$ by both methods. The Aer command writes `local_sweep.csv` and four plots. The hardware command **reads the archived counts**, prints the measured probabilities and mean distances, and rebuilds `processed.csv` and four plots. Reruns replace derived files in the selected output folders. The tracked `data/` and `figures/` directories remain unchanged.

### Tests

```sh
python -m unittest discover -s tests -b -v
```

The suite checks the analytical solution, conservation laws, full circuit operators, Aer sampling, layout and bit order, and the saved comparisons. Hardware workflow tests use local targets and simulated service responses. The tests and reproduction commands require no IBM account or hardware credits.

### Optional hardware workflow

[`run_hardware.py`](run_hardware.py) is separate from offline reproduction. It requires [`requirements-hardware.txt`](requirements-hardware.txt) and interactive access to a compatible IBM Quantum instance. The runner checks the instance name, CRN, US East region and Premium plan. Credentials are entered privately at the terminal.

The default mode reviews a candidate layout and asks before requesting a dry-run estimate. `--real` pins the Boston workload, checks for compilation changes and requires explicit confirmation before a potentially billable submission. `--retrieve` looks up a previously submitted job. The original device, calibration and access plan may be unavailable. Keep live job records in the ignored `results/` directory.

## Repository structure

| Path | Purpose |
|---|---|
| [`theory.py`](theory.py), [`circuits.py`](circuits.py) | Exact solution, matrix product and gate construction |
| [`simulation.py`](simulation.py), [`plots.py`](plots.py) | Seeded Aer sweep, CSV export and plotting |
| [`hardware.py`](hardware.py), [`pilot.py`](pilot.py) | Layout selection, transpilation, state checks and count decoding |
| [`run_hardware.py`](run_hardware.py), [`real_pilot.py`](real_pilot.py) | Optional submission, duplicate protection and retrieval |
| [`hardware_analysis.py`](hardware_analysis.py) | Offline statistics, uncertainty intervals and comparison figures |
| [`data/`](data/), [`figures/`](figures/) | Reference sweep, sanitized experimental records and original plots |
| [`tests/`](tests/) | Unit tests and [checks against the published data](tests/test_results.py) |

## Limitations and next experiments

This pilot used one physical pair in a single job, with two detuned times and no eight-step hardware run. The data cannot establish a generally optimal depth. Counts outside the single-excitation sector ranged from 3 to 26 per circuit. Computational-basis readout alone cannot separate preparation, gate, relaxation and readout effects or identify leakage into higher transmon levels. It also leaves relative phase unmeasured.

A follow-up could repeat randomized circuit orders across calibrations, sample more detuned times and compare first-order and symmetric second-order formulas at matched native gate counts. Measurements in additional bases would test the phase dynamics directly.

## Scientific references

- P. Krantz et al., [A Quantum Engineer's Guide to Superconducting Qubits](https://arxiv.org/abs/1904.06560), *Applied Physics Reviews* **6**, 021318 (2019).
- H. F. Trotter, *On the Product of Semi-Groups of Operators*, *Proceedings of the American Mathematical Society* **10**, 545–551 (1959). DOI `10.1090/S0002-9939-1959-0108732-6`.
- M. Suzuki, *Generalized Trotter's Formula and Systematic Approximants of Exponential Operators and Inner Derivations with Applications to Many-Body Problems*, *Communications in Mathematical Physics* **51**, 183–190 (1976). DOI `10.1007/BF01609348`.
- A. M. Childs et al., [Theory of Trotter Error with Commutator Scaling](https://arxiv.org/abs/1912.08854), *Physical Review X* **11**, 011020 (2021).
- W. Hoeffding, *Probability Inequalities for Sums of Bounded Random Variables*, *Journal of the American Statistical Association* **58**, 13–30 (1963). DOI `10.1080/01621459.1963.10500830`.
