import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import sys
from utils.dataset_utils import separate_data, split_data, save_file
import pdb

pd.options.mode.chained_assignment = None
fileDir = os.path.dirname(os.path.abspath("__file__"))
data_dir = "./nb_iot"
test_size = 0.2
random_state = 42
device_list = [
    "Ecobee_Thermostat",
    "Danmini_Doorbell",
    "Ennio_Doorbell",
    "Philips_B120N10_Baby_Monitor",
    "Provision_PT_737E_Security_Camera",
    "Provision_PT_838_Security_Camera",
    "Samsung_SNH_1011_N_Webcam",
    "SimpleHome_XCS7_1002_WHT_Security_Camera",
    "SimpleHome_XCS7_1003_WHT_Security_Camera",
]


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


    if not os.path.exists(train_path):
        os.makedirs(train_path)
    if not os.path.exists(test_path):
        os.makedirs(test_path)
   

    Data = pd.DataFrame()
    for i, device in enumerate(device_list):
        print("Loading data in device {}".format(device))
        benign_data = pd.read_csv(os.path.join(data_dir, device, "benign_traffic.csv"))
        benign_data["class"] = 0

        Data = pd.concat([Data, benign_data])

        g_attack_data_list = [
            os.path.join(data_dir, device, "gafgyt_attacks", f)
            for f in os.listdir(os.path.join(data_dir, device, "gafgyt_attacks"))
        ]
        if device == "Ennio_Doorbell" or device == "Samsung_SNH_1011_N_Webcam":
            attack_data_list = g_attack_data_list
        else:
            m_attack_data_list = [
                os.path.join(data_dir, device, "mirai_attacks", f)
                for f in os.listdir(os.path.join(data_dir, device, "mirai_attacks"))
            ]

        g_attack_data = pd.concat([pd.read_csv(f) for f in g_attack_data_list], ignore_index=True)
        g_attack_data["class"] = 1
        m_attack_data = pd.concat([pd.read_csv(f) for f in m_attack_data_list], ignore_index=True)
        m_attack_data["class"] = 2

        Data = pd.concat([Data, g_attack_data, m_attack_data])

    Data = Data.sample(frac=0.05, random_state=random_state)

    y = Data["class"]
    X = Data.drop("class", axis=1)
    print("Original Size: ", (X.shape, y.shape))

    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.float64)

    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)

    num_classes = len(set(y))
    print(f'Number of classes: {num_classes}')

    X, y, statistic = separate_data((X, y), num_clients, num_classes, niid, balance, partition, alpha, class_per_client=1)
    train_data, test_data = split_data(X, y)
    save_file(config_path, train_path, test_path, train_data, test_data, num_clients,
              num_classes, statistic, niid, balance, partition)


if __name__ == "__main__":
    dir_path = "nb_iot/"
    num_clients = 20
    niid = True if sys.argv[1] == "noniid" else False
    balance = True if sys.argv[2] == "balance" else False
    partition = sys.argv[3] if sys.argv[3] != "-" else None
    alpha = float(sys.argv[4]) if sys.argv[4] != "-" else None

    generate_dataset(dir_path, num_clients, niid, balance, partition, alpha)
