# Ca(OH)₂ Digital Twin: Hybrid First-Principles & ML Surrogate

> **Status:** In silico demonstration / Proof of Concept  
> **Methodology:** Co-Simulation (DWSIM Thermodynamics + SciPy/ML) + Physics-Informed ML  
> **Domain:** Exothermic solid-liquid reaction (Lime slaking)

## 📌 Abstract
This repository demonstrates a hybrid architecture for an industrial Digital Twin of a continuous Ca(OH)₂ slaker. Instead of forcing a commercial simulator to handle both rigorous thermodynamics and dynamic ML inference (which often leads to latency issues), we use a **Co-Simulation approach**:
1. **DWSIM** acts as a thermodynamic engine, generating rigorous enthalpy and heat capacity lookup tables via Sensitivity Analysis.
2. **Python (Scikit-Learn)** trains an ML Surrogate (Soft Sensor) on synthetic IIoT data to predict the peak temperature (`T_max`) and outlet moisture in real-time.
3. **SHAP** is used to verify that the ML model relies on physically meaningful features, matching real-world production intuition.

## 🏗 System Architecture
```text
[ DWSIM GUI (Windows) ] --> (Sensitivity Analysis) --> [ CSV Ground Truth ]
                                                           |
[ Python LHS Sampler ] --> (Design Matrix) ---------------/
                                                           |
[ IIoT Noise Injector ] --> (Synthetic Sensor Data) --> [ ML Surrogate (RF/GBR) ]
                                                           |
                                                    [ SHAP Interpretability ]
```
*Note: This architecture reflects real-world enterprise environments where heavy engineering tools (Aspen/DWSIM) run on Windows OT-networks, while ML pipelines operate in Linux IT-clusters.*

## 🧪 First-Principles Model (DWSIM)
- **Kinetics:** Simplified conversion reactor with explicit heat of reaction ($\Delta H^\circ = -65.2$ kJ/mol).
- **Thermodynamics:** Raoult + Steam Tables for multiphase slurry.
- **Variables:** 
  - Inputs: Active CaO fraction, conversion rate, water temperature, feed rate.
  - Outputs: Peak slaker temperature ($T_{max}$), residual moisture.

## 📡 Data Generation & Physical Noise
The synthetic dataset is not just "clean" steady-state solutions. It includes IIoT realities:
- **Sensor Noise:** Additive Gaussian noise for thermocouples ($\sigma=0.5^\circ C$) and IR moisture analyzers ($\sigma=0.3\%$).
- **Actuator/Flow Noise:** Multiplicative noise ($\sigma=1\%$) for feed mass flow controllers.

## 🧠 ML Surrogate & Soft Sensor Analogy
In my production experience, soft sensors restore internal reactor states from indirect signs ($dT/dt$, shear rate, water flow). This ML surrogate does exactly the same, but on top of a physical DWSIM engine.
- **Target:** $T_{max}$ (Early Warning for thermal runaway) and `moisture_pct`.
- **Interpretability:** SHAP beeswarm plots verify that the model "understands" the physics (e.g., higher water flow predictably drops $T_{max}$).

## ⚠️ Limitations & Assumptions (Honest Engineering)
- **Steady-State Only:** The current DWSIM model is steady-state. Dynamic runaway requires ODE integration (planned for v2).
- **Thermodynamic Extrapolation:** ML models may predict unphysical temperatures outside the DWSIM training grid.
- **No Particle Size Distribution (PSD):** Real slakers require Population Balance Models (PBM), which are omitted here for MVP simplicity.

## 📂 Repository Structure
- `dwsim/`: Flowsheets and reaction definitions.
- `src/data_generation/`: LHS sampler and IIoT noise injector.
- `src/ml_surrogate/`: Training and SHAP analysis scripts.
- `notebooks/`: EDA, validation, and benchmarking.
```

