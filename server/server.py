import torch
import numpy as np
# ****************************************** FL *******************************************************
def FedAvg(global_model, client_weights, client_scales):
    avg_weights = {}
    for key in global_model.state_dict().keys():
        layer_weights = np.array([client_weights[j][key].cpu().numpy() for j in range(len(client_weights))])
        avg_layer_weights = np.average(layer_weights, weights=client_scales, axis=0)
        avg_weights[key] = torch.tensor(avg_layer_weights)
    return avg_weights




# def average_weights_with_masks(w, masks, client_scales, device):
#     w_avg = {}  
#     step = 0    
#     for key in w[0].keys():
#         if 'weight' in key:  
#             weighted_sum = torch.zeros_like(w[0][key]).to(device)  
#             for i in range(len(w)):
#                 if isinstance(masks[i][step], np.ndarray):
#                     mask_tensor = torch.from_numpy(masks[i][step]).float().to(device)
#                 else:
#                     mask_tensor = masks[i][step].clone().detach().to(device)  
#                 masked_weight = w[i][key] * mask_tensor
#                 weighted_sum += masked_weight * client_scales[i]
#             w_avg[key] = weighted_sum  
#             step += 1  
#             w_avg[key] = torch.zeros_like(w[0][key]).to(device)
#             for i in range(len(w)):
#                 w_avg[key] += w[i][key] * client_scales[i]
#     return w_avg



# def average_weights_with_masks(w, masks, client_scales, device):
#     w_avg = {}
#     step = 0
#     for key in w[0].keys():
#         if 'weight' in key:
#             # ➤ Appliquer le masque et faire la moyenne
#             weighted_sum = torch.zeros_like(w[0][key]).to(device)
#             for i in range(len(w)):
#                 mask_tensor = torch.from_numpy(masks[i][step]).float().to(device)
#                 masked_weight = w[i][key] * mask_tensor
#                 weighted_sum += masked_weight * client_scales[i]
#             w_avg[key] = weighted_sum
#             step += 1
#         else:
#             # ➤ Pour les biases, juste faire la moyenne (pas de masque)
#             weighted_sum = torch.zeros_like(w[0][key]).to(device)
#             for i in range(len(w)):
#                 weighted_sum += w[i][key] * client_scales[i]
#             w_avg[key] = weighted_sum
#     return w_avg

def average_weights_with_masks(w, masks, client_scales, device):
    w_avg = {}
    step = 0
    for key in w[0].keys():
        if 'weight' in key:
            # ➤ Appliquer le masque et faire la moyenne
            weighted_sum = torch.zeros_like(w[0][key], dtype=torch.float32).to(device)
            for i in range(len(w)):
                mask_tensor = torch.from_numpy(masks[i][step]).float().to(device)
                masked_weight = w[i][key].float() * mask_tensor  # assure-toi que c'est en float
                weighted_sum += masked_weight * client_scales[i]
            w_avg[key] = weighted_sum
            step += 1
        else:
            # ➤ Pour les biases, juste faire la moyenne (pas de masque)
            weighted_sum = torch.zeros_like(w[0][key], dtype=torch.float32).to(device)
            for i in range(len(w)):
                weighted_sum += w[i][key].float() * client_scales[i]
            w_avg[key] = weighted_sum
    return w_avg
