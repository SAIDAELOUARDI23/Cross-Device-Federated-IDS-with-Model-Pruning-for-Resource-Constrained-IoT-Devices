import math  
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.init as init

# # Define the IoT_IDS_Net model 
# class IoT_IDS_Net(nn.Module):
#     def __init__(self, input_channels=1, num_features=None, hidden_size=128, num_classes=None, init_weight=True):
#         super(IoT_IDS_Net, self).__init__()
        
#         # Model parameters
#         self.input_channels = input_channels
#         self.num_features = num_features
#         self.hidden_size = hidden_size
#         self.num_classes = num_classes

#         # Conv1D layer
#         self.conv1 = nn.Conv1d(in_channels=input_channels, out_channels=64, kernel_size=3, stride=1, padding=1)
#         self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
#         self.relu1 = nn.ReLU()

#         # Additional Conv1D layer
#         self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
#         self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
#         self.relu2 = nn.ReLU()

#         # Fully Connected layer
#         self.fc1 = nn.Linear(128 * (num_features // 4), hidden_size)  
#         self.relu3 = nn.ReLU()
#         self.fc2 = nn.Linear(hidden_size, num_classes)  
#         # Weight initialization
#         if init_weight:
#             self.init_weights()

#     def forward(self, x):
#         # Conv1D + ReLU + Pooling
#         x = self.conv1(x)
#         x = self.relu1(x)
#         x = self.pool1(x)

#         # Conv1D + ReLU + Pooling
#         x = self.conv2(x)
#         x = self.relu2(x)
#         x = self.pool2(x)

#         # Reshape for Fully Connected layer
#         x = x.view(x.size(0), -1)  # Flatten the tensor

#         # Fully Connected layer
#         x = self.fc1(x)
#         x = self.relu3(x)
#         x = self.fc2(x)

#         return x
#     def init_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv1d):
#                 init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#                 if m.bias is not None:
#                     init.zeros_(m.bias)
#             elif isinstance(m, nn.Linear):
#                 init.xavier_uniform_(m.weight)
#                 init.zeros_(m.bias)
#     # def init_weights(self):
#     #     for m in self.modules():
#     #         if isinstance(m, nn.Conv1d):
#     #             n = m.kernel_size[0] * m.out_channels
#     #             m.weight.data.normal_(0, math.sqrt(2. / n))  
#     #             if m.bias is not None:
#     #                 m.bias.data.zero_()
#     #         elif isinstance(m, nn.Linear):
#     #             m.weight.data.normal_(0, 0.01)
#     #             m.bias.data.zero_()

class IoT_IDS_Net(nn.Module):
    def __init__(self, input_channels=1, num_features=None, hidden_size=1024, num_classes=None, init_weight=True):
        super(IoT_IDS_Net, self).__init__()

        self.input_channels = input_channels
        self.num_features = num_features
        self.hidden_size = hidden_size
        self.num_classes = num_classes

        # Conv1D layers
        self.conv1 = nn.Conv1d(in_channels=input_channels, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.relu2 = nn.ReLU()

        self.conv3 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.relu3 = nn.ReLU()

        # Flattened size
        flattened_size = 256 * (num_features // 8)

        # Fully Connected layers
        self.fc1 = nn.Linear(flattened_size, hidden_size)
        self.relu_fc1 = nn.ReLU()

        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.relu_fc2 = nn.ReLU()

        self.fc3 = nn.Linear(hidden_size // 2, hidden_size // 4)
        self.relu_fc3 = nn.ReLU()

        self.fc4 = nn.Linear(hidden_size // 4, hidden_size // 8)
        self.relu_fc4 = nn.ReLU()

        self.output_layer = nn.Linear(hidden_size // 8, num_classes)

        if init_weight:
            self.init_weights()

    def forward(self, x):
        x = self.relu1(self.pool1(self.conv1(x)))
        x = self.relu2(self.pool2(self.conv2(x)))
        x = self.relu3(self.pool3(self.conv3(x)))

        x = x.view(x.size(0), -1)

        x = self.relu_fc1(self.fc1(x))
        x = self.relu_fc2(self.fc2(x))
        x = self.relu_fc3(self.fc3(x))
        x = self.relu_fc4(self.fc4(x))
        x = self.output_layer(x)

        return x

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                init.zeros_(m.bias)
