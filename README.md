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

