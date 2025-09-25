import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
import os
import sys



sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from Pruning import get_model_sparsity
from Utils import get_num_parameters,get_model_size
# *****************************************FL*************************************************

#FedAvg
class Client_FL:
    def __init__(self, client_id, data, local_epochs=30, lr=0.0001):
        """
        Initialise un client pour l'apprentissage fédéré.

        Args:
            client_id (int): Identifiant unique du client.
            data (tuple): Données locales du client sous forme de tuple (X, y).
            local_epochs (int): Nombre d'époques pour l'entraînement local.
            lr (float): Taux d'apprentissage pour l'optimiseur.
        """
        self.client_id = client_id
        self.data = data  # Données locales (X, y)
        self.local_epochs = local_epochs
        self.lr = lr

    def train(self, global_model, device):
        """
        Entraîne le modèle localement sur les données du client.

        Args:
            global_model (nn.Module): Modèle global reçu du serveur.
            device (torch.device): Device (CPU ou GPU) sur lequel effectuer l'entraînement.

        Returns:
            dict: État du modèle local après entraînement.
            int: Nombre d'échantillons locaux (utilisé pour la mise à jour fédérée).
        """
        X_client, Y_client = self.data
        X_client = X_client.fillna(0)
        Y_client = Y_client.fillna(0)  
        X_client = torch.tensor(X_client.values, dtype=torch.float32).unsqueeze(1).to(device)
        Y_client = torch.tensor(Y_client.values, dtype=torch.long).to(device)
        local_model = copy.deepcopy(global_model)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(local_model.parameters(), lr=self.lr)
        local_model.train()
        for epoch in range(self.local_epochs):
            optimizer.zero_grad()
            outputs = local_model(X_client)
            loss = criterion(outputs, Y_client) 
            loss.backward()
            optimizer.step()
        return local_model.state_dict(), len(X_client)
    
    

  #************FedProx**********


class Client_FedProx:
    def __init__(self, client_id, data, local_epochs=5, lr=0.001, MU= 0.01):
        """
        Initialise un client pour l'apprentissage fédéré.

        Args:
            client_id (int): Identifiant unique du client.
            data (tuple): Données locales du client sous forme de tuple (X, y).
            local_epochs (int): Nombre d'époques pour l'entraînement local.
            lr (float): Taux d'apprentissage pour l'optimiseur.
        """
        self.client_id = client_id
        self.data = data  
        self.local_epochs = local_epochs
        self.lr = lr
        self.Mu = MU
    def train(self, global_model, device):
        """
        Entraîne le modèle localement sur les données du client.

        Args:
            global_model (nn.Module): Modèle global reçu du serveur.
            device (torch.device): Device (CPU ou GPU) sur lequel effectuer l'entraînement.

        Returns:
            dict: État du modèle local après entraînement.
            int: Nombre d'échantillons locaux (utilisé pour la mise à jour fédérée).
        """
        X_client, Y_client = self.data
        X_client = X_client.fillna(0)
        Y_client = Y_client.fillna(0)
        X_client = torch.tensor(X_client.values, dtype=torch.float32).unsqueeze(1).to(device)
        Y_client = torch.tensor(Y_client.values, dtype=torch.long).to(device)
        local_model = copy.deepcopy(global_model)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(local_model.parameters(), lr=self.lr)
        Mu = self.Mu
        local_model.train()
        for epoch in range(self.local_epochs):
            optimizer.zero_grad()
            outputs = local_model(X_client)
            loss = criterion(outputs, Y_client)
            fedprox_reg = 0.0
            fedprox_reg = sum(torch.norm(local_param - global_param, p=2) ** 2 for local_param, global_param in zip(local_model.parameters(), global_model.parameters()))
            loss += (self.Mu / 2) * fedprox_reg 
            loss.backward()
            optimizer.step()
        return local_model.state_dict(), len(X_client)
    
    
    
    
# ********************************** pruning  *********************************************
#                                     FedAVg

class Client_Pruning:
    def __init__(self, client_id, data, model, mode='one'):
        """
        Initialise un client pour FedAvg avec élagage.

        Args:
            client_id: Identifiant du client.
            data: Données du client (X, Y).
            model: Modèle global.
            mode: Mode de génération du masque ('one' pour un masque plein, 'zero' pour un masque vide).
        """
        self.client_id = client_id
        self.X, self.Y = data
        self.local_model = copy.deepcopy(model)  
        self.mask = self.make_mask(self.local_model, mode)

    def make_mask(self, model, mode='one'):
        """Génère un masque pour ce client."""
        mask = []
        for name, param in model.named_parameters():
            if 'weight' in name:
                tensor = param.data.cpu().numpy()  
                mask.append(np.ones_like(tensor) if mode == 'one' else np.zeros_like(tensor))
        return mask
    
    def apply_mask(self):
        """Applique le masque du client au modèle local."""
        step = 0
        for name, param in self.local_model.named_parameters():
            if 'weight' in name:
                weight_dev = param.device
                param.data = torch.from_numpy(self.mask[step] * param.data.cpu().numpy()).to(weight_dev)
                step += 1

    def prune_by_percentile(self, percent):
        """Effectue du pruning basé sur un seuil de percentile."""
        step = 0
        for name, param in self.local_model.named_parameters():
            if 'weight' in name:
                tensor = param.data.cpu().numpy()
                alive = tensor[np.nonzero(tensor)]
                if len(alive) == 0:
                    continue
                percentile_value = np.percentile(abs(alive), percent)
                weight_dev = param.device
                new_mask = np.where(abs(tensor) < percentile_value, 0, self.mask[step])
                param.data = torch.from_numpy(tensor * new_mask).to(weight_dev)
                self.mask[step] = new_mask
                step += 1

    def calculate_flops(self, model):
        flops = 0
        for name, layer in model.named_modules():
            if isinstance(layer, nn.Conv1d):
                in_channels = layer.in_channels
                out_channels = layer.out_channels
                kernel_size = layer.kernel_size[0]
                output_length = self.X.shape[1] // (2 ** self.get_pooling_count(name))  
                weight = layer.weight.data
                num_nonzero_weights = torch.sum(weight != 0)  
                flops += (output_length * kernel_size * in_channels * 2) * (num_nonzero_weights / (kernel_size * in_channels))
            elif isinstance(layer, nn.Linear):
                weight = layer.weight.data
                num_nonzero_weights = torch.sum(weight != 0)
                flops += num_nonzero_weights * 2  
        return flops

    def get_pooling_count(self, layer_name):
        """Compte le nombre de couches de pooling avant une couche donnée."""
        count = 0
        for name, layer in self.local_model.named_modules():
            if isinstance(layer, nn.MaxPool1d):
                count += 1
            if name == layer_name:
                break
        return count

    def train_model(self, device, local_epochs=30, lr=0.001, prune_percent=0, round_num=0):
        """
        Entraîne le modèle local avec les données du client et applique l'élagage sous certaines conditions.

        Args:
            device: Appareil (CPU ou GPU) sur lequel le modèle est entraîné.
            local_epochs: Nombre d'époques locales.
            lr: Taux d'apprentissage.
            prune_percent: Pourcentage d'élagage à appliquer.
            round_num: Numéro du round actuel.

        Returns:
            state_dict: Poids mis à jour du modèle local.
            sparsity: Sparsité du modèle après entraînement et élagage.
            model_size: Taille du modèle après entraînement et élagage.
            nonzero_params: Nombre de paramètres non nuls dans le modèle.
            flops_reduction: Réduction des FLOPs après élagage.
            final_flops: FLOPs finaux après élagage.
        """
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.local_model.parameters(), lr=lr)
        self.X = self.X.fillna(0)
        self.Y = self.Y.fillna(0)
        X_tensor = torch.tensor(self.X.values, dtype=torch.float32).unsqueeze(1).to(device)
        Y_tensor = torch.tensor(self.Y.values, dtype=torch.long).to(device)
        self.apply_mask()
        sparsity = get_model_sparsity(self.local_model)
        model_size = get_model_size(self.local_model, data_width=32, count_nonzero_only=True)
        nonzero_params = get_num_parameters(self.local_model, count_nonzero_only=True)
        initial_flops = self.calculate_flops(self.local_model)
        final_flops = initial_flops  
        if round_num == 0:
            self.local_model.train()
            for epoch in range(local_epochs):
                optimizer.zero_grad()
                outputs = self.local_model(X_tensor)
                loss = criterion(outputs, Y_tensor)
                loss.backward()
                optimizer.step()
            self.prune_by_percentile(prune_percent)
            self.apply_mask()
            sparsity = get_model_sparsity(self.local_model)
            model_size = get_model_size(self.local_model, data_width=32, count_nonzero_only=True)
            nonzero_params = get_num_parameters(self.local_model, count_nonzero_only=True)
            final_flops = self.calculate_flops(self.local_model)     
            for epoch in range(local_epochs):  
                optimizer.zero_grad()
                outputs = self.local_model(X_tensor)
                loss = criterion(outputs, Y_tensor)              
                loss.backward()
                optimizer.step()
        else:
            self.local_model.train()
            for epoch in range(local_epochs):
                optimizer.zero_grad()
                outputs = self.local_model(X_tensor)
                loss = criterion(outputs, Y_tensor)
                loss.backward()
                optimizer.step()
        flops_reduction =  final_flops/ initial_flops
        return self.local_model.state_dict(), sparsity, model_size, nonzero_params, flops_reduction, final_flops



    
# ********************************** pruning  *********************************************
#                                     FedFed
class Client_Pruning_FedProx:
    def __init__(self, client_id, data, model, mode='one', MU=0.001):
        self.client_id = client_id
        self.X, self.Y = data
        self.local_model = copy.deepcopy(model)  
        self.mask = self.make_mask(self.local_model, mode)
        self.MU = MU

    def make_mask(self, model, mode='one'):
        """Génère un masque pour ce client."""
        mask = []
        for name, param in model.named_parameters():
            if 'weight' in name:
                tensor = param.data.cpu().numpy()
                mask.append(np.ones_like(tensor) if mode == 'one' else np.zeros_like(tensor))
        return mask

    def apply_mask(self):
        """Applique le masque du client au modèle local."""
        step = 0
        for name, param in self.local_model.named_parameters():
            if 'weight' in name:
                weight_dev = param.device
                param.data = torch.from_numpy(self.mask[step] * param.data.cpu().numpy()).to(weight_dev)
                step += 1

    def prune_by_percentile(self, percent):
        """Effectue du pruning basé sur un seuil de percentile."""
        step = 0
        for name, param in self.local_model.named_parameters():
            if 'weight' in name:
                tensor = param.data.cpu().numpy()
                alive = tensor[np.nonzero(tensor)]
                if len(alive) == 0:
                    continue
                percentile_value = np.percentile(abs(alive), percent)
                weight_dev = param.device
                new_mask = np.where(abs(tensor) < percentile_value, 0, self.mask[step])
                param.data = torch.from_numpy(tensor * new_mask).to(weight_dev)
                self.mask[step] = new_mask
                step += 1 
    def calculate_flops(self, model):
        flops = 0
        for name, layer in model.named_modules():
            if isinstance(layer, nn.Conv1d):
                in_channels = layer.in_channels
                out_channels = layer.out_channels
                kernel_size = layer.kernel_size[0]
                output_length = self.X.shape[1] // (2 ** self.get_pooling_count(name))  
                weight = layer.weight.data
                num_nonzero_weights = torch.sum(weight != 0) 
                flops += (output_length * kernel_size * in_channels * 2) * (num_nonzero_weights / (kernel_size * in_channels))
            elif isinstance(layer, nn.Linear):
                weight = layer.weight.data
                num_nonzero_weights = torch.sum(weight != 0)
                flops += num_nonzero_weights * 2  
        return flops

    def get_pooling_count(self, layer_name):
        """Compte le nombre de couches de pooling avant une couche donnée."""
        count = 0
        for name, layer in self.local_model.named_modules():
            if isinstance(layer, nn.MaxPool1d):
                count += 1
            if name == layer_name:
                break
        return count

    def train_model(self, device, local_epochs=30, lr=0.001, prune_percent=30, round_num=0, global_model=None):
        self.global_model = global_model
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.local_model.parameters(), lr=lr)
        self.X = self.X.fillna(0)
        self.Y = self.Y.fillna(0)
        X_tensor = torch.tensor(self.X.values, dtype=torch.float32).unsqueeze(1).to(device)
        Y_tensor = torch.tensor(self.Y.values, dtype=torch.long).to(device)
        initial_flops = self.calculate_flops(self.local_model)
        final_flops = initial_flops  
        self.apply_mask()
        sparsity = get_model_sparsity(self.local_model)
        model_size = get_model_size(self.local_model, data_width=32, count_nonzero_only=True)
        nonzero_params = get_num_parameters(self.local_model, count_nonzero_only=True)
        if round_num == 0:
            self.local_model.train()
            for epoch in range(local_epochs):
                optimizer.zero_grad()
                outputs = self.local_model(X_tensor)
                loss = criterion(outputs, Y_tensor)
                loss.backward()
                optimizer.step()
            self.prune_by_percentile(prune_percent)
            self.apply_mask()
            sparsity = get_model_sparsity(self.local_model)
            model_size = get_model_size(self.local_model, data_width=32, count_nonzero_only=True)
            nonzero_params = get_num_parameters(self.local_model, count_nonzero_only=True)
            final_flops = self.calculate_flops(self.local_model)  
            for epoch in range(local_epochs):  
                optimizer.zero_grad()
                outputs = self.local_model(X_tensor)
                loss = criterion(outputs, Y_tensor)
                fedprox_reg = 0.0
                fedprox_reg = sum(torch.norm(local_param - global_param, p=2) ** 2 for local_param, global_param in zip(self.local_model.parameters(), self.global_model.parameters()))
                loss += (self.MU / 2) * fedprox_reg
                loss.backward()
                optimizer.step()
        else:
            self.local_model.train()
            for epoch in range(local_epochs):
                optimizer.zero_grad()
                outputs = self.local_model(X_tensor)
                loss = criterion(outputs, Y_tensor)
                fedprox_reg = 0.0
                fedprox_reg = sum(torch.norm(local_param - global_param, p=2) ** 2 for local_param, global_param in zip(self.local_model.parameters(), self.global_model.parameters()))
                loss += (self.MU / 2) * fedprox_reg
                loss.backward()
                optimizer.step()
        flops_reduction =  final_flops/ initial_flops
        return self.local_model.state_dict(), sparsity, model_size, nonzero_params, flops_reduction, final_flops