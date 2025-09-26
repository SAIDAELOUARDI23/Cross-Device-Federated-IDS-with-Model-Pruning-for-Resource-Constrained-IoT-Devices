# Cross-Device-Federated-Intrusion-Detection-with-Model-Pruning-for-Resource-Constrained-IoT-Devices
This repository implements a lightweight FL framework for IDSs in IoT environments. It integrates model weight pruning, making it suitable for resource-constrained devices
# Overview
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
# Project Structure
Federated-Learning-System/
├── Client/
│   └── Client.py                # Client-side implementation
│
├── DRL/
│   └── DRL.ipynb                 # Deep Reinforcement Learning experiments
│
├── Data/                         # (CSV data files removed for size)
│
├── IID/
│   ├── X-IIoTID/FL.ipynb         # FL on X-IIoTID dataset (IID setting)
│   ├── Ton_Iot/FL.ipynb          # FL on TON_IoT dataset (IID setting)
│   └── IDSIoT2024/FL.ipynb       # FL on IDSIoT2024 dataset (IID setting)
│
├── NON_IID/
│   ├── X-IIoTID/FL.ipynb         # FL on X-IIoTID dataset (Non-IID setting)
│   ├── Ton_Iot/FL.ipynb          # FL on TON_IoT dataset (Non-IID setting)
│   └── IDSIoT2024/FL.ipynb       # FL on IDSIoT2024 dataset (Non-IID setting)
│
├── NON_IID2/
│   ├── X-IIoTID/FL.ipynb         # Alternative FL experiments (Non-IID2)
│   ├── Ton_Iot/FL.ipynb
│   └── IDSIoT2024/FL.ipynb
│
├── Pruning/
│   └── Pruning.py                # Model pruning strategies
│
├── Model/
│   └── Model.py                  # Model architectures
│
├── Utils/
│   └── Utils.py                  # Utility functions
│
├── server/
│   └── server.py                 # Server-side implementation
│
└── README.md                     # Project documentation


