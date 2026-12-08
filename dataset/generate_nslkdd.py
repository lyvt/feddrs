import os
import sys
import random
import numpy as np
import pandas as pd
from utils.dataset_utils import check, separate_data, split_data, save_file
from sklearn.preprocessing import MinMaxScaler

random.seed(1)
np.random.seed(1)
num_clients = 20
dir_path = "nslkdd/"
alpha = 10.0
partition = "dir"


def generate_dataset(dir_path, num_clients, niid, balance, partition, alpha):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    if niid:
        data_type = 'noniid'
    else:
        data_type = 'iid'
    config_path = dir_path + partition + '-' + str(alpha) + '-' + data_type + "/config.json"
    train_path = dir_path + partition + '-' +  str(alpha) + '-' + data_type + "/train/"
    test_path = dir_path + partition + '-' +  str(alpha) + '-' + data_type + "/test/"

    if check(config_path, train_path, test_path, num_clients, balance):
        return

    train_data = np.genfromtxt(f'{dir_path}/rawdata/NSLKDD_Train.csv', delimiter=",")
    test_data = np.genfromtxt(f'{dir_path}/rawdata/NSLKDD_Test.csv', delimiter=",")
    data = np.concatenate((train_data, test_data), axis=0)
    print('Data size:', data.shape)

    X = data[:, :-1]
    y = data[:, -1]

    X = np.array(X, dtype=np.float64)

    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)


    num_classes = len(set(y))
    print("Original Size: ", (X.shape, y.shape))
    print(f'Number of classes: {num_classes}')
    X, y, statistic = separate_data((X, y), num_clients, num_classes, niid, balance, partition, alpha, class_per_client=2)
    train_data, test_data = split_data(X, y)
    save_file(config_path, train_path, test_path, train_data, test_data, num_clients,
              num_classes, statistic, niid, balance, partition)


if __name__ == "__main__":
    niid = True if sys.argv[1] == "noniid" else False
    balance = True if sys.argv[2] == "balance" else False
    partition = sys.argv[3] if sys.argv[3] != "-" else None
    alpha = float (sys.argv[4]) if sys.argv[4] != "-" else None

    generate_dataset(dir_path, num_clients, niid, balance, partition, alpha)
