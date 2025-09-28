# Cross-Device-Federated-Intrusion-Detection-with-Model-Pruning-for-Resource-Constrained-IoT-Devices
This repository implements a lightweight FL framework for IDSs in IoT environments. It integrates model weight pruning, making it suitable for resource-constrained devices
# 🔎 Overview
In sensitive IoT domains such as smart homes and industrial infrastructures, maintaining data privacy and system security is essential. Traditional machine learning–based intrusion detection systems (IDS) rely on centralized training with large datasets, which is often restricted due to privacy concerns.
FL provides a decentralized solution, allowing multiple devices or organizations to collaboratively train a global IDS model without sharing raw data. Instead, only model updates are exchanged, preserving data privacy.
However, FL in IoT settings faces two major challenges:
- Data heterogeneity (non-IID data): Clients may experience different attack patterns, which degrades global model performance.
- Resource constraints: FL training is computationally and communicatively intensive for low-power IoT devices.
This work addresses these challenges by:
- Incorporating model pruning during training to reduce model size and computational cost.
- Designing a custom aggregation method to handle non-IID data more effectively.
- Improving energy efficiency during inference on resource-constrained IoT devices.
Extensive experiments on three modern IoT intrusion detection datasets show that this framework achieves high detection accuracy while significantly improving energy efficiency.
## 📂 Project Structure
```
Federated-Learning-System/
├── Client/
│ └── Client.py # Client-side implementation
│
├── DRL/
│ └── DRL.ipynb # Deep Reinforcement Learning experiments
│
├── Data/ # (CSV data files removed for size)
│
├── IID/ # Experiments in IID setting
│ ├── X-IIoTID/FL.ipynb # FL on X-IIoTID dataset (IID)
│ ├── Ton_Iot/FL.ipynb # FL on TON_IoT dataset (IID)
│ └── IDSIoT2024/FL.ipynb # FL on IDSIoT2024 dataset (IID)

│
├── NON_IID2/ # Alternative Non-IID experiments
│ ├── X-IIoTID/FL.ipynb
│ ├── Ton_Iot/FL.ipynb
│ └── IDSIoT2024/FL.ipynb
│
├── Pruning/
│ └── Pruning.py # Model pruning strategies
│
├── Model/
│ └── Model.py # Model architectures
│
├── Utils/
│ └── Utils.py # Utility functions
│
├── server/
│ └── server.py # Server-side implementation
│
└── README.md # Project documentation
```
## 🛠️ Usage
```
1. Before running the code, install all required libraries using:
pip install -r requirements.txt
```

```
2. Navigate to the relevant folder (IID/, NON_IID2/, and  DRL/) and run the notebooks to reproduce the experiments and obtain the results.

```
## 📊 Datasets
Place your CSV datasets inside the Data/ folder. You can download them from:
- X-IIoTID :
- IDSIoT2024 :You can download the idsiot2024 datasets  ( Preprocessed Balanced dataset.csv)   using the following links and place them in this folder:
https://ieee-dataport.org/documents/real-time-dataset-idsiot2024
  
- Ton_Iot : You can download the  X-IIoTID dataset datasets using the following links and place them in this folder:    https://www.kaggle.com/datasets/munaalhawawreh/xiiotid-iiot-intrusion-dataset
