# import torch
# def get_model_sparsity(model):
#     num_nonzeros = sum(p.count_nonzero() for p in model.parameters())
#     num_elements = sum(p.numel() for p in model.parameters())
#     return 1 - (num_nonzeros / num_elements)

def get_model_sparsity(model):
    num_nonzeros = 0
    num_elements = 0
    for name, param in model.named_parameters():
        if 'weight' in name and param.requires_grad:
            num_nonzeros += param.count_nonzero()
            num_elements += param.numel()
    return 1 - (num_nonzeros / num_elements)


