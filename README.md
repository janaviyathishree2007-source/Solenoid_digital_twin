# ⚙️ Physics-Informed LSTM Digital Twin: Pneumatic Solenoid Valve

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.29-FF4B4B)

## 📖 Overview
This repository contains the complete software pipeline and interactive digital twin for the research paper: **"Physics-Informed LSTM for Solenoid Valve Fault Diagnosis in Pneumatic Systems: A Simulation-Based Study."**

Industrial pneumatic solenoid valves are critical components, but data-driven predictive maintenance (PdM) is severely hindered by the scarcity of real-world run-to-failure data. This project solves that problem by embedding the **electromechanical dynamics (force-balance equation)** of the solenoid directly into the training loss function of a Long Short-Term Memory (LSTM) network. 

The result is a **Physics-Informed LSTM (PI-LSTM)** that achieves higher diagnostic accuracy in low-data regimes and maintains robustness under noisy sensor conditions compared to a purely data-driven baseline.

## 🚀 Live Interactive Digital Twin
You can interact with the live web dashboard here: **[Insert your Streamlit App URL here]**

**Features of the Digital Twin:**
*   **Live Valve Schematic:** Animated 3/2 normally-closed solenoid valve showing plunger movement and spring compression.
*   **Fault Injection:** Simulate Healthy, Sticking (plunger friction), Coil Degradation (resistance increase), and Orifice Blockage (flow restriction) at varying severity levels.
*   **Real-time Sensor Traces:** Dynamic Plotly graphs showing coil current and downstream pressure.
*   **AI Diagnosis:** Compare the classification predictions of the conventional Baseline LSTM against the Physics-Informed LSTM in real-time.
*   **Noise Robustness Testing:** Adjust the Sensor SNR (Signal-to-Noise Ratio) to see how the physics constraint keeps the AI stable when data gets corrupted.

## 🔬 Research Methodology

### The Gap
Prior physics-informed machine learning for valves has used physical knowledge for *pre-processing* (data augmentation) or *post-hoc interpretation*. The direct embedding of the solenoid's specific electromechanical differential equations into the neural network's training loss remained underexplored.

### The Solution
We model a 3/2 NC valve across three coupled domains: electrical (RL circuit), mechanical (Newton's second law), and pneumatic (isentropic orifice). Synthetic fault data is generated using a Runge-Kutta solver. 

The PI-LSTM uses a custom loss function: `Total Loss = Cross-Entropy Loss + (lambda * Physics Loss)`. 
The Physics Loss penalises the network if its internal representations violate the physical force-balance equation of the plunger (`m*a = F_mag - c*v - F_flow`).

### Key Findings
*   **Data Efficiency:** At 25% training data, the PI-LSTM achieved **65.67%** accuracy, outperforming the baseline LSTM's **64.67%**.
*   **Ablation:** The physics weight (`lambda`) was tuned, confirming that too strong a penalty causes underfitting, while an intermediate value allows the physics to guide the model toward mechanistically meaningful features.

## 📂 Repository Structure
```text
├── app/
│   └── dashboard.py        # Streamlit interactive digital twin
├── src/
│   ├── simulation.py       # Coupled electrical-mechanical-pneumatic ODE solver
│   ├── faults.py           # Fault injection logic (sticking, coil, blockage)
│   ├── data_gen.py         # Generates the 2000-sample synthetic dataset
│   ├── dataset.py          # PyTorch Dataset and normalisation
│   ├── models.py           # Baseline LSTM and PI-LSTM architectures
│   ├── physics_loss.py     # Force-balance residual penalty
│   ├── train.py            # Training loop with gradient clipping
│   └── evaluate.py         # Accuracy, noise, and confusion matrix metrics
├── requirements.txt        # Python dependencies
└── config.yaml             # Hyperparameters and simulation settings
```

## 💻 Local Installation & Usage
If you want to run this project locally on your own machine:

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/solenoid-digital-twin.git
   cd solenoid-digital-twin
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate  # On Windows
   pip install -r requirements.txt
   ```

3. **Run the simulation and training pipeline:**
   *(Note: This will generate the data, train all models, and save results to the `results/` folder)*
   ```bash
   python run_all.py
   ```

4. **Launch the Digital Twin dashboard:**
   ```bash
   streamlit run app/dashboard.py
   ```

## 👥 Authors
*   **Janavi D** (ENG25RA0020)
*   **Chittem Poojitha** (ENG25RA0008)
*   **Chandhan A** (ENG25RA0007)
*   **Karan** (ENG25RA0006)

## 📚 References
*   Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks. *Journal of Computational Physics*.
*   Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*.

***
*This project was developed as part of an academic research study on physics-informed predictive maintenance.*
