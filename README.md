# FedDRS

Code for the experiments of the paper on FedDRS, a personalized federated intrusion-detection
method. FedDRS shares a label-independent Representer (encoder and decoder), keeps a Predictor
local, and weights clients during aggregation by the temporal drift of their mean latent vectors.

This folder holds only the code needed to reproduce the results reported in the paper. It holds
no data and no results.

## 1. Requirements

Python 3.12 on CPU. The paper results were produced with these versions:

```bash
pip install -r requirements.txt
```

| package      | version |
|--------------|---------|
| torch        | 2.11.0  |
| numpy        | 2.4.4   |
| scikit-learn | 1.8.0   |
| scipy        | 1.17.1  |
| pandas       | 3.0.2   |
| matplotlib   | 3.10.9  |
| ujson        | any     |

## 2. Layout

```
FedDRS_code/
├── dataset/                         data generators (data itself is not included)
│   ├── utils/dataset_utils.py       Dirichlet partitioner (separate_data, split_data)
│   ├── generate_nslkdd.py
│   ├── generate_bot_iot.py
│   ├── generate_nb_iot.py
│   ├── generate_wsn_ds_dir.py
│   ├── toniot/generate_toniot.py
│   └── toniot_binary/make_binary.py
├── system/                          run every command from this folder
│   ├── main.py                      Table 3 (non-IID, no attack)
│   ├── experiments/
│   │   ├── runner.py                attack experiments (FedExp)
│   │   ├── configs.py               dataset sizes, model and default arguments
│   │   ├── jnca_comm_cost.py        communication-cost table
│   │   └── jnca_inference_time.py   inference time column of the computation-cost table
│   ├── flcore/clients, flcore/servers, flcore/trainmodel/models.py
│   └── utils/                       data loading, P(x)-injection, drift metrics
```

All paths are relative: the code reads `../dataset/<name>/dir-<alpha>-noniid/` and writes
results to `../results-*/`, both relative to `system/`.

## 3. Data

Each dataset is split among K = 20 clients with Dirichlet label skew (alpha = 0.1 unless
stated otherwise, partition seed 1); each client keeps 80% of its samples for training and
20% for testing. The code expects this layout:

```
dataset/<name>/dir-<alpha>-noniid/
    0-attacked_train/<k>.npz    training set of client k = 0..19
    test/<k>.npz                test set of client k
    config.json
```

Each `.npz` file holds a dict `data` with keys `x` (features scaled to [0, 1]) and `y`
(integer labels). The benign label is 0 for NSL-KDD, N-BaIoT and TON_IoT, 2 for Bot-IoT and
3 for WSN-DS (`system/utils/column_schema.py`).

| name in code    | dataset  | features | classes | raw file expected by the generator |
|-----------------|----------|---------:|--------:|------------------------------------|
| `nslkdd`        | NSL-KDD  | 122 | 5 | `dataset/nslkdd/rawdata/NSLKDD_Train.csv`, `NSLKDD_Test.csv` |
| `bot_iot_old59` | Bot-IoT  |  34 | 5 | `dataset/bot_iot/rawdata/UNSW_2018_IoT_Botnet_Full5pc_{1,2,3,4}.csv` |
| `nb_iot`        | N-BaIoT  | 115 | 3 | `dataset/nb_iot/<device>/benign_traffic.csv`, `gafgyt_attacks/*.csv`, `mirai_attacks/*.csv` for the 9 devices |
| `toniot_binary` | TON_IoT  |  42 | 2 | `dataset/toniot/rawdata/train_test_network.csv` |
| `wsn_ds`        | WSN-DS   |  15 | 5 | `dataset/WSN-DS/WSN-DS.csv` |

Run the generators from `dataset/`:

**NSL-KDD.** `NSLKDD_Train.csv` and `NSLKDD_Test.csv` hold the NSL-KDD records with the
categorical features one-hot encoded (122 numeric columns) and the 5-class label in the last
column, without header. The generator merges the two files, scales the features to [0, 1]
(min-max), and partitions them:

```bash
cd dataset
python3 generate_nslkdd.py noniid balance dir 0.1
mv nslkdd/dir-0.1-noniid/train nslkdd/dir-0.1-noniid/0-attacked_train
```

**TON_IoT.** Put `train_test_network.csv` in `dataset/toniot/rawdata/`, then build the
10-class partition and relabel it to normal (0) / attack (1) with the same partition:

```bash
cd dataset
python3 toniot/generate_toniot.py --alphas 0.1
python3 toniot_binary/make_binary.py --alphas 0.1
```

**WSN-DS.** Put `WSN-DS.csv` in `dataset/WSN-DS/`, then:

```bash
cd dataset
python3 generate_wsn_ds_dir.py --alphas 0.1
```

These three generators reproduce the partitions of the paper exactly.

**Bot-IoT.** Put the four files of the 5% Bot-IoT release in `dataset/bot_iot/rawdata/`. The
generator drops the identifier, time, address and categorical columns (`pkSeqID`, `stime`,
`flgs`, `proto`, `saddr`, `daddr`, `state`, `ltime`, `seq`, `attack`, `category`,
`subcategory`), converts the hexadecimal ports, scales the 34 remaining features to [0, 1]
and labels the records by `category` (DDoS = 0, DoS = 1, Normal = 2, Reconnaissance = 3,
Theft = 4). This gives the full partition of 3,668,522 records:

```bash
cd dataset
python3 generate_bot_iot.py noniid balance dir 0.1
mv bot_iot/dir-0.1-noniid/train bot_iot/dir-0.1-noniid/0-attacked_train
```

The paper uses a lighter partition, `bot_iot_old59` (366,852 records): a random sample of
this full partition with 192,491 DDoS, 165,379 DoS, 59 Normal, 8,915 Reconnaissance and 8
Theft records, scaled again to [0, 1] and split among the 20 clients in the same way. It must
be placed in `dataset/bot_iot_old59/dir-0.1-noniid/`.

**N-BaIoT.** Put the N-BaIoT folders of the 9 devices in `dataset/nb_iot/`. The generator
labels benign traffic 0, Gafgyt attacks 1 and Mirai attacks 2, keeps a random 5% of the
records (`random_state = 42`), scales the 115 features to [0, 1] and partitions them:

```bash
cd dataset
for a in 0.1 0.5 1.0; do
  python3 generate_nb_iot.py noniid balance dir $a
  mv nb_iot/dir-$a-noniid/train nb_iot/dir-$a-noniid/0-attacked_train
done
```

The partitions of the paper hold 407,202 records. The Dirichlet split of this generator is
not seeded, so a new run gives the same records but a different assignment to clients. For
Ennio_Doorbell and Samsung_SNH_1011_N_Webcam, which have no Mirai traffic, the generator
reuses the Mirai files of the previous device in the list; the partitions of the paper were
built this way.

## 4. Settings shared by all experiments

* K = 20 clients, all clients take part in every round, 50 communication rounds,
  E = 5 local epochs, batch size 32, SGD without momentum.
* Learning rate eta in {0.001, 0.01}: for each method and dataset, run seed 0 without attack
  with both rates and keep the rate with the higher final F1 (mean of rounds 46–50). The
  selected rate is then used for all attacks and seeds. Ditto selects lambda in {0.1, 1}
  jointly with eta.
* Five runs per setting, seeds 0–4, on the same client partition.
* Attack experiments: 25% malicious clients, label flipping of 30% of the labels, and
  P(x)-injection from round t_onset = 20 (nu = 0.5, delta = 1, shift toward the attack
  centroid).

Set these environment variables in every shell that runs experiments. They select the
optimizer and the final FedDRS design (standardized latents, Predictor trained for
E_p = 10 E = 50 epochs on cached latents, summed reconstruction loss):

```bash
export FEDDRS_OPTIMIZER=sgd FEDDRS_ZNORM=1 FEDDRS_PRED_MULT=10 FEDDRS_PRED_CACHE=1 FEDDRS_RECON=sum
export BASELINE_OPTIMIZER=sgd
export FEDEXP_CLIENT_F1=1
```

Without them the code falls back to Adam and to an earlier FedDRS design.
`FEDEXP_CLIENT_F1=1` writes the per-client F1 file that the attack tables need.

## 5. Table 3: non-IID data without attack (`main.py`)

```bash
cd system
python3 main.py -algo <algo> -m <model> -data <dataset> -alpha 0.1 -poison 0 \
    -lr <eta> -gr 50 -ls 5 -lbs 32 -nc 20 -dev cpu -t 1 -pv 0 -seed <seed>
```

| method | `-algo` | `-m` | extra arguments |
|--------|---------|------|-----------------|
| FedAvg | `fedavg` | `mlp`   | |
| APFL   | `apfl`   | `mlp`   | |
| GPPFL  | `gppfl`  | `gppfl` | |
| FedPer | `fedper` | `mlp`   | |
| FedRep | `fedrep` | `mlp`   | |
| FedGH  | `fedgh`  | `mlp`   | |
| FedDRS | `fedrp`  | `drs`   | `-dmode temporal -dtau 4 -dmcc 10 -ddist euclidean` |

Ditto in Table 3 is the no-attack run of Section 6 (`--variant ditto --attack_type none`).

Results: `results-dir-0.1-attack-0/<dataset>/noniid/<algo>/<timestamp>-<pid>/`, with the
per-round test metrics in `metrics_results.pkl` (keys `f1`, `acc`, `precision`, `recall`;
entry `r` is round `r`, entry 0 is the model before training).

## 6. Attack experiments (`experiments/runner.py`)

```bash
cd system
python3 experiments/runner.py --dataset <dataset> --variant <variant> \
    --attack_type <none|label_flip|px_inject|both> --seed <seed> --lr <eta> \
    --malicious_ratio 0.25 --nu 0.5 --delta 1 --px_mode toward_attack --t_onset 20 --rounds 50
```

| method | `--variant` | extra arguments |
|--------|-------------|-----------------|
| FedDRS       | `feddrs`      | `--drift_mode temporal --drift_tau 4` |
| Krum         | `krum`        | |
| Trimmed Mean | `trimmedmean` | |
| Median       | `median`      | |
| FLAME        | `flame`       | |
| FoolsGold    | `foolsgold`   | |
| FedPer       | `fedper`      | |
| FedRep       | `fedrep`      | |
| FedGH        | `fedgh`       | |
| Ditto        | `ditto`       | `--ditto_lambda 0.1` |

Results: `results-exp-dir-0.1/<dataset>/<variant>/<attack>/seed<seed>/<timestamp>-<pid>/`:

* `metrics_results.pkl`: per-round F1 of all clients (entry `r` is round `r`);
* `client_test_f1.csv`: one row per round and client, columns
  `round, client_id, is_malicious, f1, n_test` (no header);
* `timing.json`: client training time and server time per round.

### Experiments and their settings

| paper result | runs |
|--------------|------|
| Table 4 (robust and personalized baselines) and the final-F1 table | all variants above, 5 datasets, 4 attacks, seeds 0–4 |
| Ablation figure (TON_IoT) | `--variant abl_sup_standard`, `abl_sup_decoupling`, `abl_decoupling`, and `feddrs` with `--drift_mode temporal --drift_tau 4`; attacks `none`, `label_flip`, `px_inject` |
| Malicious fraction table (N-BaIoT) | FedDRS, FedPer, Trimmed Mean with `--malicious_ratio 0.1` and `0.4`; attacks `label_flip`, `px_inject` (0.25 is Table 4) |
| Dirichlet alpha table (N-BaIoT) | FedDRS, FedPer, Trimmed Mean with `--alpha 0.5` and `1.0`; attacks `none`, `px_inject` (0.1 is Table 4) |
| Temperature table (N-BaIoT) | FedDRS with `--drift_tau` 1, 2, 8, 16 and 1e6 (tau = infinity, equal weights); attacks `none`, `px_inject` |
| Server-data defenses (NSL-KDD) | `--variant fltrust`, `lfguard`, `dprppfl`, `flare` with `--trusted_source train_frac --trusted_frac 0.1 --trusted_max_stimulus 1000`; eta = 0.01; 4 attacks |
| Computation cost (N-BaIoT) | every method, `--attack_type none --seed 0 --rounds 5`, run one at a time; times from `timing.json` |

## 7. Metrics

All scores are macro-F1 in percent, mean ± standard deviation over seeds 0–4.

* **Table 3:** best F1 over the rounds, from `metrics_results.pkl`.
* **Attack tables:** F1 of the benign clients in each round, i.e. the average of `f1` over
  the rows of `client_test_f1.csv` with `is_malicious = 0`, weighted by `n_test`.
  *Best F1* is the maximum over the rounds (over rounds 21–50 for P(x) and Both, after the
  injection starts). *Final F1* is the mean of rounds 46–50.
* **Unweighted F1** (Dirichlet alpha table): the same average without the `n_test` weights.

## 8. Cost

```bash
cd system
python3 experiments/jnca_comm_cost.py        # communication cost, writes experiments/jnca_comm_cost.json
python3 experiments/jnca_inference_time.py   # inference time on the N-BaIoT test sets
```
