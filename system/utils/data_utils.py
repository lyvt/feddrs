import random

import numpy as np
import os
import torch
import pdb


def read_data(dataset, idx, data_type, type, partition, alpha, poison_attack='0'):
    data_dirs = {
        'train': 'train',
        'test': 'test',
    }

    if data_type not in data_dirs:
        raise ValueError("Invalid data_type. Expected one of: 'train', 'test', 'mal'")

    
    if data_type == 'train':
        if partition == 'dir' and alpha != 100:
            data_dir = os.path.join('../dataset', dataset, partition + "-" + str(alpha) + "-"+ type, str(poison_attack) + "-attacked_train")
        else:
            data_dir = os.path.join('../dataset', dataset, type, str(poison_attack) + "-attacked_train")
    else:
        if partition == 'dir' and alpha != 100:
            data_dir = os.path.join('../dataset', dataset, partition + "-" + str(alpha) + "-"+ type, data_dirs[data_type])
        else:
            data_dir = os.path.join('../dataset', dataset, type, data_dirs[data_type])

    data_file = os.path.join(data_dir, f'{idx}.npz')

        
    with open(data_file, 'rb') as f:
        data = np.load(f, allow_pickle=True)['data'].tolist()
    

    return data


def read_client_data(dataset, idx,partition, alpha, data_type='train', type='noniid',is_train=True, poison_attack='0'):
    data = read_data(dataset=dataset, idx=idx, data_type=data_type, type=type, partition=partition, alpha=alpha, poison_attack=poison_attack)
    X, y = data['x'], data['y']
    X = torch.Tensor(X).type(torch.float32)
    y = torch.Tensor(y).type(torch.int64)

    data = [(x, y) for x, y in zip(X, y)]
    return data


