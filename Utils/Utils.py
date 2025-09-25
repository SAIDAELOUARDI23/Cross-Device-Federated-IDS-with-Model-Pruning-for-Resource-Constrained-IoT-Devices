
from cuml.preprocessing import LabelEncoder, StandardScaler
import cupy as cp
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List
import numpy as np

import sys
import os
import cudf
import torch.nn as nn

import json
import os
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../', 'Model')))

#from Model import create_model
 

# ----------------------------------------
# 2️⃣ Encode categorical columns (except the target column)
# ----------------------------------------

def encode_categorical_columns(df: cudf.DataFrame, target_column: str = 'attack') -> Tuple[cudf.DataFrame, Dict[str, LabelEncoder]]:
    """
    Encodes categorical columns except the target column.
    
    Args:
        df (cudf.DataFrame): Input DataFrame.
        target_column (str): Name of the target column.
    
    Returns:
        Tuple[cudf.DataFrame, Dict[str, LabelEncoder]]: Encoded DataFrame and dictionary of label encoders.
    """
    label_encoders = {}

    # Encode categorical columns
    for col in df.select_dtypes(include=['object']).columns:
        if col != target_column:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le

    return df, label_encoders

# Apply encoding
#data, label_encoders = encode_categorical_columns(data, target_column='attack')

# ----------------------------------------
# 3️⃣ Apply global mapping to the target column
# ----------------------------------------

def create_global_mapping(df: cudf.DataFrame, target_column: str = 'attack') -> Dict[str, int]:
    """
    Creates a global mapping for the target column.
    
    Args:
        df (cudf.DataFrame): Input DataFrame.
        target_column (str): Name of the target column.
    
    Returns:
        Dict[str, int]: A dictionary mapping each unique value of the target column to an integer.
    """
    unique_labels = df[target_column].unique().to_pandas().tolist()
    return {label: idx for idx, label in enumerate(sorted(unique_labels))}




# ----------------------------------------
# 4️⃣ Normalize numerical columns (except the target column)
# ----------------------------------------

def normalize_columns_except_target(df: cudf.DataFrame, target_column: str = 'attack') -> cudf.DataFrame:
    """
    Normalizes all columns except the target column.
    
    Args:
        df (cudf.DataFrame): Input DataFrame.
        target_column (str): Name of the target column to exclude from normalization.
    
    Returns:
        cudf.DataFrame: DataFrame with normalized columns.
    """
    # Columns to normalize (all except the target column)
    cols_to_normalize = [col for col in df.columns if col != target_column]

    # Apply normalization
    scaler = StandardScaler()
    df[cols_to_normalize] = scaler.fit_transform(df[cols_to_normalize])

    return df




# ----------------------------------------
# 6️⃣ Gamma distribution for data allocation among clients
# ----------------------------------------

def plot_class_distribution_comparison(class_counts_per_client: List[Dict[int, int]], num_classes: int, num_clients: int):
    """
    Displays the distribution of classes among clients.
    
    Args:
        class_counts_per_client (List[Dict[int, int]]): List of class counts per client.
        num_classes (int): Total number of classes.
        num_clients (int): Total number of clients.
    """
    # Prepare data for the plot
    client_labels = [f'Client {i+1}' for i in range(num_clients)]
    class_labels = [f'Class {i}' for i in range(num_classes)]

    # Create a matrix for class counts per client
    counts_matrix = np.zeros((num_classes, num_clients), dtype=int)

    for client_id in range(num_clients):
        class_counts = class_counts_per_client[client_id]
        for class_id, count in class_counts.items():
            counts_matrix[class_id][client_id] = count

    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 7))

    bar_width = 0.15  # Bar width
    index = np.arange(num_classes)  # Class positions on the x-axis

    # Add bars for each client
    for i in range(num_clients):
        ax.bar(index + i * bar_width, counts_matrix[:, i], bar_width, label=client_labels[i])

    ax.set_xlabel('Classes')
    ax.set_ylabel('Number of samples')
    ax.set_title('Class distribution among clients')
    ax.set_xticks(index + bar_width * (num_clients - 1) / 2)
    ax.set_xticklabels(class_labels)
    ax.legend()

    plt.tight_layout()
    plt.show()





import cupy as cp
from typing import Tuple, List, Dict # Import List here
import numpy as np
import matplotlib.pyplot as plt
# def gamma_distribution_for_csv(
#     ori_dataset: cudf.DataFrame,
#     num_clients: int,
#     alpha: float,
#     target_column: str = 'attack'
# ) -> Tuple[List[Tuple[cudf.DataFrame, cudf.Series]], List[Dict[int, int]]]:
#     # Extract features and labels
#     X = ori_dataset.drop(columns=[target_column])
#     Y = ori_dataset[target_column]

#     # Convert to CuPy
#     Y_cupy = cp.array(Y.values_host)
#     class_indices = [cp.where(Y_cupy == i)[0] for i in cp.unique(Y_cupy)]

#     # Gamma distribution
#     idx_batch = [cp.array([], dtype=cp.int32) for _ in range(num_clients)]

#     for k in range(len(class_indices)):
#         cp.random.shuffle(class_indices[k])
#         distributions = cp.random.gamma(shape=alpha, scale=1, size=num_clients)
#         distributions /= distributions.sum()

#         # Calculate split sizes
#         split_sizes = (distributions * len(class_indices[k])).astype(cp.float32)
#         fractional_parts, integer_parts = cp.modf(split_sizes)
#         integer_parts = integer_parts.astype(cp.int32)

#         # Distribute the remainder randomly
#         remainder = int(len(class_indices[k]) - integer_parts.sum())
#         if remainder > 0:
#             # Randomly select 'remainder' clients to receive +1 sample
#             chosen_indices = cp.random.choice(num_clients, size=remainder, replace=False)
#             integer_parts[chosen_indices] += 1

#         # Split indices
#         split_points = cp.cumsum(integer_parts)[:-1].tolist()
#         split_indices = cp.split(class_indices[k], split_points)

#         for i in range(num_clients):
#             idx_batch[i] = cp.hstack((idx_batch[i], split_indices[i]))

#     # Rest of the function remains the same...
#     class_counts_per_client = []
#     for i in range(num_clients):
#         client_labels = Y.iloc[idx_batch[i].get()]
#         unique_labels, counts = cp.unique(client_labels.values_host, return_counts=True)
#         class_counts_per_client.append(dict(zip(unique_labels.get(), counts.get())))



#     client_datasets = [(X.iloc[idx_batch[i]], Y.iloc[idx_batch[i]]) for i in range(num_clients)]
#     return client_datasets, class_counts_per_client



def gamma_distribution0_for_csv(
    ori_dataset: cudf.DataFrame,
    num_clients: int,
    alpha: float,
    target_column: str = 'attack'
) -> Tuple[List[Tuple[cudf.DataFrame, cudf.Series]], List[Dict[int, int]]]:
    import cupy as cp

    X = ori_dataset.drop(columns=[target_column])
    Y = ori_dataset[target_column]

    Y_cupy = cp.array(Y.values_host)
    class_labels = cp.unique(Y_cupy)
    num_classes = len(class_labels)

    idx_batch = [cp.array([], dtype=cp.int32) for _ in range(num_clients)]

    for cls in class_labels:
        indices = cp.where(Y_cupy == cls)[0]
        cp.random.shuffle(indices)

        # Tirer un seul vecteur Gamma (shape=alpha) pour chaque client
        gamma_samples = cp.random.gamma(shape=alpha, scale=1, size=num_clients)
        proportions = gamma_samples / gamma_samples.sum()

        # Calcul des tailles (float)
        split_sizes = proportions * len(indices)

        # Arrondi en entiers avec gestion de reste (plus précis)
        integer_parts = cp.floor(split_sizes).astype(cp.int32)
        remainder = int(len(indices) - integer_parts.sum())

        # Distribuer le reste aux plus grands restes fractionnaires
        fractional_parts = split_sizes - cp.floor(split_sizes)
        if remainder > 0:
            chosen = cp.argsort(-fractional_parts)[:remainder]
            integer_parts[chosen] += 1

        split_points = cp.cumsum(integer_parts)[:-1]
        split_indices = cp.split(indices, split_points.tolist())


        for i, part in enumerate(split_indices):
            idx_batch[i] = cp.hstack((idx_batch[i], part))

    client_datasets = [(X.iloc[idx_batch[i]], Y.iloc[idx_batch[i]]) for i in range(num_clients)]

    class_counts_per_client = []
    for i in range(num_clients):
        labels = Y.iloc[idx_batch[i].get()]
        unique_labels, counts = cp.unique(labels.values_host, return_counts=True)
        class_counts_per_client.append(dict(zip(unique_labels.get(), counts.get())))

    return client_datasets, class_counts_per_client




def gamma_distribution_for_csv(
    ori_dataset: cudf.DataFrame,
    num_clients: int,
    alpha: float,
    target_column: str = 'attack'
) -> Tuple[List[Tuple[cudf.DataFrame, cudf.Series]], List[Dict[int, int]], float]:
    import cupy as cp
    import time
    from typing import List, Tuple, Dict

    X = ori_dataset.drop(columns=[target_column])
    Y = ori_dataset[target_column]

    Y_cupy = cp.array(Y.values_host)
    class_labels = cp.unique(Y_cupy)
    class_indices = {int(cls): cp.where(Y_cupy == cls)[0] for cls in class_labels}

    idx_batch = [cp.array([], dtype=cp.int32) for _ in range(num_clients)]
    gamma_total_time = 0.0

    for cls in class_labels:
        indices = class_indices[int(cls)]
        cp.random.shuffle(indices)

        start_time = time.time()
        gamma_values = cp.random.gamma(shape=alpha, scale=1.0, size=num_clients)
        proportions = gamma_values / gamma_values.sum()
        cp.cuda.Stream.null.synchronize()
        gamma_total_time += time.time() - start_time

        raw_split_sizes = proportions * len(indices)
        int_parts = cp.floor(raw_split_sizes).astype(cp.int32)
        remainder = int(len(indices) - int_parts.sum())

        frac_parts = raw_split_sizes - int_parts
        sorted_indices = cp.argsort(-frac_parts)
        for i in range(remainder):
            int_parts[sorted_indices[i]] += 1

        split_points = cp.cumsum(int_parts)[:-1]
        split_indices = cp.split(indices, split_points.tolist())

        for client_id in range(num_clients):
            idx_batch[client_id] = cp.hstack((idx_batch[client_id], split_indices[client_id]))

    client_datasets = [(X.iloc[idx_batch[i]], Y.iloc[idx_batch[i]]) for i in range(num_clients)]

    class_counts_per_client = []
    for i in range(num_clients):
        client_labels = Y.iloc[idx_batch[i].get()]
        unique_labels, counts = cp.unique(client_labels.values_host, return_counts=True)
        class_counts_per_client.append(dict(zip(unique_labels.get(), counts.get())))

    return client_datasets, class_counts_per_client, gamma_total_time


def dirichlet_distribution_for_csv(
    ori_dataset: cudf.DataFrame,
    num_clients: int,
    alpha: float,
    target_column: str = 'attack'
) -> Tuple[List[Tuple[cudf.DataFrame, cudf.Series]], List[Dict[int, int]], float]:
    import cupy as cp
    import time
    from typing import List, Tuple, Dict

    X = ori_dataset.drop(columns=[target_column])
    Y = ori_dataset[target_column]

    Y_cupy = cp.array(Y.values_host)
    class_labels = cp.unique(Y_cupy)
    class_indices = {int(cls): cp.where(Y_cupy == cls)[0] for cls in class_labels}

    idx_batch = [cp.array([], dtype=cp.int32) for _ in range(num_clients)]
    dirichlet_total_time = 0.0

    for cls in class_labels:
        indices = class_indices[int(cls)]
        cp.random.shuffle(indices)

        start_time = time.time()
        proportions = cp.random.dirichlet(alpha=[alpha]*num_clients)
        cp.cuda.Stream.null.synchronize()
        dirichlet_total_time += time.time() - start_time

        raw_split_sizes = proportions * len(indices)
        int_parts = cp.floor(raw_split_sizes).astype(cp.int32)
        remainder = int(len(indices) - int_parts.sum())

        frac_parts = raw_split_sizes - int_parts
        sorted_indices = cp.argsort(-frac_parts)
        for i in range(remainder):
            int_parts[sorted_indices[i]] += 1

        split_points = cp.cumsum(int_parts)[:-1]
        split_indices = cp.split(indices, split_points.tolist())

        for client_id in range(num_clients):
            idx_batch[client_id] = cp.hstack((idx_batch[client_id], split_indices[client_id]))

    client_datasets = [(X.iloc[idx_batch[i]], Y.iloc[idx_batch[i]]) for i in range(num_clients)]

    class_counts_per_client = []
    for i in range(num_clients):
        client_labels = Y.iloc[idx_batch[i].get()]
        unique_labels, counts = cp.unique(client_labels.values_host, return_counts=True)
        class_counts_per_client.append(dict(zip(unique_labels.get(), counts.get())))

    return client_datasets, class_counts_per_client, dirichlet_total_time













#********************************** *********** For FL + Pruning *******************************************
def get_num_parameters(model: nn.Module, count_nonzero_only=False) -> int:
    """
    Calcule le nombre total de paramètres du modèle.
    :param count_nonzero_only: si True, ne compte que les poids non nuls.
    """
    num_counted_elements = sum(
        p.count_nonzero().item() if count_nonzero_only else p.numel()
        for p in model.parameters()
    )
    return num_counted_elements


def get_model_size(model: nn.Module, data_width=32, count_nonzero_only=True) -> int:
    """
    Calcule la taille du modèle en bits.
    :param data_width: nombre de bits par paramètre (32 bits par défaut pour float32).
    :param count_nonzero_only: si True, ne compte que les poids non nuls.
    """
    return get_num_parameters(model, count_nonzero_only) * data_width




def calculate_cumulative_importance(importances, rho):
    """Calcule la somme des rho*W plus petites importances."""
    W = len(importances)
    #k = int(np.floor(rho * W))
    k = int(rho * W)
    return np.sum(np.sort(importances)[:k])



def process_all_clients(rho, num_clients, base_dir="importances_FedAvg", base_filename="kept_importances_client_{}.json"):
    """
    Calcule la somme des importances pour tous les clients.

    Args:
        rho (float): Ratio de pruning.
        num_clients (int): Nombre total de clients.
        base_dir (str): Dossier où sont stockés les fichiers JSON.
        base_filename (str): Patron du nom de fichier.

    Returns:
        float: Somme totale des importances pour tous les clients.
    """
    total_importance = 0.0
    for client_id in range(num_clients):
        filepath = os.path.join(base_dir, base_filename.format(client_id))
        if os.path.exists(filepath):
            with open(filepath, "r") as f:
                importances = json.load(f)
            total_importance += calculate_cumulative_importance(np.array(importances), rho)
        else:
            print(f"[WARNING] Fichier {filepath} non trouvé.")
    
    return total_importance
