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

Federated-Learning-System/
├── Client/
│   └── Client.py
│
├── DRL/
│   └── DRL.ipynb
│
├── Data/
│   ├── X-IIoTID/
│   │   └── X-IIoTID dataset.csv
│   ├── Ton_Iot/
│   │   └── train_test_network.csv
│   └── IDSIoT2024/
│       └── Preprocessed Balanced dataset.csv
│
├── IID/
│   ├── X-IIoTID/
│   │   └── FL.ipynb
│   ├── Ton_Iot/
│   │   └── FL.ipynb
│   └── IDSIoT2024/
│       └── FL.ipynb
│
├── NON_IID2/
│   ├── X-IIoTID/
│   │   └── FL.ipynb
│   ├── Ton_Iot/
│   │   └── FL.ipynb
│   └── IDSIoT2024/
│       └── FL.ipynb
│
├── Pruning/
│   └── Pruning.py
│
├── Model/
│   └── Model.py
│
├── Utils/
│   └── Utils.py
│
├── server/
│   └── server.py
│
└── README.md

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
Place your CSV datasets inside the Data/ folder. You can download them from the following sources:
- X-IIoTID:  Download from https://www.kaggle.com/datasets/munaalhawawreh/xiiotid-iiot-intrusion-dataset and place as Data/X-IIoTID/X-IIoTID_dataset.csv. 
- 
- IDSIoT2024 :Download from  https://ieee-dataport.org/documents/real-time-dataset-idsiot2024 ( Preprocessed Balanced dataset.csv)   and place as Data/IDSIoT2024/Preprocessed_Balanced_dataset.csv.
  
- Ton_Iot : Already placed as Data/Ton_IoT/train_test_network.csv
