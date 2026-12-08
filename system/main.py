import argparse
import os
import time
import warnings

try:
    import numpy as np
    import torch
    from sklearn import metrics
except ImportError as e:
    print(f"\n❌ ERROR: Missing required package: {e}")
    print("\nPlease install required packages:")
    print("  pip3 install -r requirements.txt")
    print("\nOr install manually:")
    print("  pip3 install torch numpy scikit-learn pandas")
    exit(1)

from flcore.servers.serverAvg import FedAvg
from flcore.servers.serverPer import FedPer
from flcore.servers.serverRep import FedRep
from flcore.servers.serverGH import FedGH
from flcore.servers.serverAPFL import APFL
from flcore.servers.serverGPPFL import GPPFL

from flcore.servers.serverDRS import FedDRS
from flcore.trainmodel.models import *

warnings.simplefilter("ignore")
torch.manual_seed(0)

def run(args):
    time_list = []
    algorithm = args.algorithm
    binary = args.binary

    for i in range(args.prev, args.times):
        print(f"\n============= Running time: {i}th =============")
        print("Creating server and clients ...")
        start = time.time()

        if args.dataset == 'nslkdd':
            n_features, num_classes = 122, 5
        elif args.dataset == 'bot_iot_old59':
            n_features, num_classes = 34, 5
        elif args.dataset == 'toniot_binary':
            n_features, num_classes = 42, 2
        elif args.dataset == 'nb_iot':
            n_features, num_classes = 115, 3
        elif args.dataset == 'wsn_ds':
            n_features, num_classes = 15, 5
        else:
            raise NotImplementedError
        
        if algorithm in ['fedwapr']:
            args.num_classes = num_classes
        elif binary == 1:
            args.num_classes = 2
        else:
            args.num_classes = num_classes
        if args.model_type == 'mlp':
            args.model = MLP(n_features=n_features, num_classes=num_classes).to(args.device)
        elif args.model_type == 'rpz':
            args.model = RPZ(n_features=n_features, num_classes=num_classes).to(args.device)
        elif args.model_type == 'gppfl':
            args.model = GPPFL_MLP(n_features=n_features, num_classes=num_classes).to(args.device)
        elif args.model_type == 'drs':
            args.model = RPZ(n_features=n_features, num_classes=num_classes).to(args.device)


        if algorithm == 'fedavg':
            server = FedAvg(args, i)
        elif algorithm == 'fedper':
            server = FedPer(args, i)
        elif algorithm == 'fedrep':
            server = FedRep(args, i)
        elif algorithm == 'fedgh':
            server = FedGH(args, i)
        elif algorithm == 'apfl':
            server = APFL(args, i)
        elif algorithm == 'fedrp':
            server = FedDRS(args, i)
        elif algorithm == 'gppfl':
            server = GPPFL(args, i)
        else:
            raise NotImplementedError

        print('Algorithm', algorithm)
        server.train()
        server.save_results()
        time_list.append(time.time() - start)

    print(f"\nAverage time cost: {round(np.average(time_list), 2)}s.")
    print("All done!")

if __name__ == "__main__":
    total_start = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument('-algo', "--algorithm", type=str, default="fedclass")
    parser.add_argument('-seed', "--seed", type=int, default=0,
                        help="torch/numpy random seed; default 0 matches the module-level "
                             "seed every prior run implicitly used.")
    parser.add_argument('-pat', "--patition", type=str, default="dir")
    parser.add_argument('-alpha', "--alpha_dir", type=float, default="0.1")

    parser.add_argument('-poison', "--poison_attack", type=int, default="1")

    parser.add_argument('-dev', "--device", type=str, default="cpu",
                        choices=["cpu", "cuda"])
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('-data', "--dataset", type=str, default="bot_iot")
    parser.add_argument('-nb', "--num_classes", type=int, default=2)
    parser.add_argument('-m', "--model_type", type=str, default="ae")
    parser.add_argument('-lbs', "--batch_size", type=int, default=32)
    parser.add_argument('-lr', "--local_learning_rate", type=float, default=0.001,
                        help="Local learning rate")
    parser.add_argument('-gr', "--global_rounds", type=int, default=150)
    parser.add_argument('-ls', "--local_steps", type=int, default=10)
    parser.add_argument('-jr', "--join_ratio", type=float, default=1.0,
                        help="Ratio of clients per round")
    parser.add_argument('-rjr', "--random_join_ratio", type=bool, default=False,
                        help="Random ratio of clients per round")
    parser.add_argument('-nc', "--num_clients", type=int, default=20,
                        help="Total number of clients")
    parser.add_argument('-pv', "--prev", type=int, default=0,
                        help="Previous Running times")
    parser.add_argument('-eg', "--eval_gap", type=int, default=1,
                        help="Rounds gap for evaluation")
    parser.add_argument('-t', "--times", type=int, default=1,
                        help="Running times")
    parser.add_argument('-b', "--binary", type=int, default=1)


    parser.add_argument('-slr', "--server_learning_rate", type=float, default=1.0)

    parser.add_argument('-dt', "--data_type", type=str, default='noniid')


    parser.add_argument('-al', "--alpha", type=float, default=1.0)

    parser.add_argument ('-nr', "--number_of_representations", type=int, default=1)


    
    parser.add_argument('-ggamma', "--gppfl_gamma", type=float, default=-1.0,
                        help="Optional fixed gamma in [0, 1] for the GPPFL "
                             "direction-drift step. Negative => use the data-driven "
                             "gamma_i computed from Eq. (15). Paper reports rows for "
                             "gamma=0.3, 0.6, 1.0.")
    parser.add_argument('-ghist', "--gppfl_use_history", type=int, default=1,
                        help="Whether to include historical gradients of recently "
                             "absent clients when solving the QP (Sec. 3.2.2). "
                             "1=on (default, paper setting), 0=off.")
    parser.add_argument('-dmode', "--drift_mode", type=str, default="full",
                        choices=["uniform", "temporal", "consensus", "classcond", "full", "anchored"],
                        help="FedDRS drift channel combination. "
                             "'uniform'=no mechanism, 'temporal'=Channel T only (control), "
                             "'consensus'=Channel G only, 'classcond'=Channels A+C, "
                             "'full'=all channels (default).")
    parser.add_argument('-dtau', "--drift_tau", type=float, default=1.0,
                        help="Softmax temperature for FedDRS aggregation weights. "
                             "Sweep {0.25, 0.5, 1, 2, 4}. Lower = sharper exclusion.")
    parser.add_argument('-dmcc', "--min_class_count", type=int, default=5,
                        help="Minimum samples per class to include a centroid in S_k.")
    parser.add_argument('-dmcp', "--min_clients_per_class", type=int, default=3,
                        help="Minimum clients reporting a class to form a consensus (Channel C).")
    parser.add_argument('-dwf', "--weight_floor", type=float, default=0.0,
                        help="Optional floor on beta_k (0 = disabled). Prevents total exclusion.")
    parser.add_argument('-ddist', "--distance", type=str, default="cosine",
                        choices=["euclidean", "cosine"],
                        help="Distance function for centroid comparisons. "
                             "Use 'cosine' for high-dimensional latents.")
    parser.add_argument('-dcagg', "--channel_C_aggregate", type=str, default="mean",
                        choices=["mean", "max"],
                        help="Aggregation across classes for Channel C. "
                             "'max' is more sensitive but noisier.")
    parser.add_argument('-dfreeze', "--freeze_encoder_for_predictor", type=int, default=1,
                        help="1 (default): freeze encoder during predictor training (Stage 2). "
                             "0: ablation — allow gradients through encoder (breaks guarantee).")

    args = parser.parse_args()
    args.freeze_encoder_for_predictor = bool(args.freeze_encoder_for_predictor)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    if args.device == "cuda" and not torch.cuda.is_available():
        print("\ncuda is not avaiable.\n")
        args.device = "cpu"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run(args)


