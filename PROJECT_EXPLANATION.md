# Project explanation

**Project:** Federated Learning using LightGBM and Flower Framework for Real-Time Intrusion Detection in IoMT

This file explains the whole project in simple English. It describes the code after the clean-up on 31 December 2026.

**How to find an explanation in the code.** Press `Ctrl + Shift + F` in VS Code and search for one of these words:

| Search word | What it tells you |
|---|---|
| `PURPOSE:` | What this file or function does |
| `WHY:` | Why it is needed |
| `HOW:` | The steps |
| `INPUT:` and `OUTPUT:` | What goes in and what comes out |
| `VIVA:` | A question your guide may ask, with a short answer |

**Best reading order:** `federated_learning/fedlgbm.py` (overview), `splits.py`, `bins.py`, `gateway_trainer.py`, `privacy_noise.py`, `server_trees.py`, `flower_app.py`, then `backend/main.py`, `model_service.py`, `replay_service.py`.

**Contents**

1. The project in one minute
2. Basic concepts
3. How the complete project works
4. How one record becomes Normal or Attack
5. How the frontend connects to the backend
6. Do we need a physical IoMT device?
7. File by file explanation
8. Results you can safely say
9. Honest limits
10. Viva questions and answers
11. How to run the project
12. Words to remember

---

## 1. The project in one minute

Hospitals use small connected medical devices. Attackers can attack the network of these devices. We want to detect the attacks, but we do not want to collect all patient data in one place.

So our project does this:

1. Each hospital gateway keeps its own data.
2. All gateways train one shared LightGBM model together, using the Flower framework.
3. A gateway never sends its records. It sends only number totals. Noise is added to them and they are hidden from the server.
4. The finished model checks each network record and says **Normal** or **Attack**.
5. A website shows the results, checks single records, and plays recorded traffic like a live stream.

**One sentence for the viva:** "Our system lets many IoMT gateways train one intrusion detection model together, without sharing patient records."

---

## 2. Basic concepts

### What is IoMT, and what are IoMT devices?

IoMT means Internet of Medical Things. It means medical devices that are connected to a network.

Examples: a heart rate monitor, a blood oxygen (SpO2) sensor, a blood pressure monitor, a smart insulin pump.

**Example:** A sensor on a patient reads heart rate 80. It sends this to a small box near the bed, called a **gateway**. The gateway sends it to the hospital server, and the doctor sees it on a screen.

If an attacker changes 80 to 180 on the way, the doctor may give the wrong treatment. That is why security matters here.

### What is an Intrusion Detection System (IDS)?

An IDS watches network traffic and raises an alert when something looks like an attack.

**Example:** A security guard at a gate does not stop everyone. The guard watches, and calls for help when someone looks suspicious. Our IDS does the same for network records.

Our IDS **detects and alerts**. It does not block the traffic.

### What is Federated Learning?

In normal machine learning, all data is sent to one place and the model is trained there. In federated learning, the data stays where it is, and only what was learned is shared.

**Example:** Three students study from their own private notebooks. They do not show the notebooks to each other. They only share a summary of what they learned, and the teacher combines the summaries. The class learns from all three notebooks, but nobody saw another person's notebook.

In our project, the students are gateways, the notebooks are patient and network records, and the teacher is the Flower server.

### Why LightGBM?

LightGBM is a machine learning method that builds many small decision trees, one after another. Each new tree tries to correct the mistakes of the trees before it.

**Example of one small tree:**

```
Is SrcLoad more than 500?
  yes -> Is the flag value unusual?   yes -> looks like an attack
                                      no  -> looks normal
  no  -> looks normal
```

(This is only an example. The real trees choose their own questions from the data.)

Why we chose it:

- Our data is a table of numbers. Tree models work very well on tables.
- The model file is small and fast, so it fits a small gateway.
- LightGBM puts values into groups called **bins** and works with totals per bin. A total can be added across gateways, which is exactly what we need for federated learning.

### Why Flower?

Flower is an open-source Python framework for federated learning. It handles the communication between the server and the clients. We do not have to write the networking ourselves.

- **Flower** decides who talks to whom, and when.
- **LightGBM** is the model that learns.

Flower also has a ready protocol called **SecAgg+** for secure aggregation, which we use.

### Centralized, IID and Non-IID learning

| Type | Meaning | Simple example |
|---|---|---|
| Centralized | All data is in one place, one model is trained | All students put their notebooks in one box |
| Federated, IID | Data stays separate. Every gateway has a similar mix of records | Every student studied a little of every chapter |
| Federated, Non-IID | Data stays separate. Gateways have different mixes | One student studied only chapter 1, another mostly chapter 5 |

Real hospitals are Non-IID, because each hospital sees different traffic.

These are the real numbers in our project for WUSTL-EHMS-2020 with 3 gateways:

| Split | Gateway | Total | Normal | Spoofing | Data Alteration |
|---|---|---:|---:|---:|---:|
| IID | 1 | 4,352 | 3,806 | 300 | 246 |
| IID | 2 | 4,352 | 3,806 | 300 | 246 |
| IID | 3 | 4,350 | 3,805 | 299 | 246 |
| Non-IID | 1 | 6,083 | 5,422 | 3 | 658 |
| Non-IID | 2 | 783 | 583 | 183 | 17 |
| Non-IID | 3 | 6,188 | 5,412 | 713 | 63 |

See how gateway 1 in the Non-IID split has almost no Spoofing records. It can still learn about Spoofing from the shared model.

### Secure Aggregation (SecAgg+)

It hides each gateway's numbers from the server. The server can see only the total.

**Example:** Three friends want to know their total marks without telling anyone their own marks.

| Friend | Real mark | Secret mask | What is sent |
|---|---:|---:|---:|
| A | 5 | +20 | 25 |
| B | 7 | -8 | -1 |
| C | 3 | -12 | -9 |
| **Total** | **15** | **0** | **15** |

The masks cancel out. The total is correct, but nobody learned a single mark.

### Differential Privacy (DP)

Even a total can give away something about one person. DP adds a small amount of random noise, so nobody can tell if one particular record was in the data.

It has two steps in our code:

1. **Clip:** limit how much one record can change the total.
2. **Add noise:** add random numbers of the right size.

**Epsilon (ε)** is the privacy level. A smaller ε means more noise, more privacy and usually lower accuracy. We tested ε = 1, 5 and 10, and also no noise.

**Easy way to remember:** SecAgg+ hides *which gateway* sent a number. DP hides *whether one record* was used.

---

## 3. How the complete project works

The project has two halves. They meet only through saved files.

```
HALF 1: TRAINING (done once, before the demo)

  Dataset files (CSV / Excel)
        |
        v
  Read and clean            data/loaders/, data_processing/
        |
        v
  Split: train and test, then 3 gateways      federated_learning/splits.py
        |
        v
  Gateway 1    Gateway 2    Gateway 3         federated_learning/flower_app.py
        \          |          /
     totals per bin, clipped, with noise, masked
                   |
                   v
  Flower server grows the LightGBM trees      federated_learning/server_trees.py
        |
        v
  Saved model files (models/)  and  saved scores (results/)

HALF 2: WEBSITE (used in the demo)

  Browser (React, port 5173)
        |   sends JSON with a login token
        v
  FastAPI backend (port 8000)
        |   loads the saved models, does not train
        v
  Answer: Normal or Attack, with a probability
```

### The training steps in more detail

**Round 1: agree on the bins.** Every gateway counts how its values are spread. The server adds the counts and decides the bin borders, for example "SrcLoad below 100, 100 to 500, above 500".

**Every later round: grow one level of a tree.**

1. The server sends the current model to all gateways.
2. Each gateway tests the model on its own records and finds the mistakes. In LightGBM the mistake values are called **gradient** and **hessian**.
3. Each gateway adds up these values per bin. This table of totals is called a **histogram**.
4. The gateway clips each record's effect and adds noise (DP).
5. SecAgg+ hides the table, and the server gets only the sum of all three.
6. The server uses the sum to choose the best question for the tree, for example "SrcLoad more than 500?".

With privacy noise we use 20 trees with 5 levels. That is 20 x 5 = 100 rounds, plus round 1, so **101 rounds**.

---

## 4. How one record becomes Normal or Attack

A record is one row that describes one network connection. For WUSTL it also has the patient's body readings at that time.

The WUSTL file has 45 columns. We use 31 of them:

- **23 network values**, for example `SrcBytes` (bytes sent), `SrcLoad` (sending speed), `SrcJitter` (uneven delay), `Flgs` (connection flags).
- **8 body values:** `Temp`, `SpO2`, `Pulse_Rate`, `SYS`, `DIA`, `Heart_rate`, `Resp_Rate`, `ST`.

The other 14 are removed. 5 are addresses and a counter, because the model could memorise the attacker's address instead of learning attack behaviour. 7 have the same value in every row, so they teach nothing. 2 are the answers (labels).

**Steps for one record:**

1. Check that all 31 values are there and are valid numbers.
2. Change text to numbers. For example, `Flgs` text becomes a code.
3. Send the numbers through all the trees. The trees give a score.
4. Change the score to a probability between 0 and 1.
5. If the probability is **0.5 or more**, the answer is **Attack**. If not, it is **Normal**.

**A real example.** I sent two test records to the running backend, using the main model with SecAgg+ and privacy noise (`wustl_ehms__fedlgbm_secagg_dp`):

| Real type | SrcBytes | SrcLoad | SpO2 | Heart rate | Attack probability | Answer |
|---|---:|---:|---:|---:|---:|---|
| Normal | 496 | 160371 | 99 | 71 | 0.17 | Normal |
| Data Alteration | 496 | 20076 | 93 | 75 | 0.91 | Attack |

(Only 4 of the 31 values are shown.) Both heart rates look healthy, so a person looking at the heart rate would not notice anything. The model looks at all 31 values together.

**Alert level in the replay page:** probability 0.85 or more is a **high** alert. From 0.5 up to 0.85 it is **medium**.

**Binary and multiclass:** binary models answer Normal or Attack. Multiclass models also say which type, for example Spoofing or Data Alteration.

---

## 5. How the frontend connects to the backend

- **Frontend** is what you see in the browser. It is written in React and runs at `http://127.0.0.1:5173`.
- **Backend** does the work. It is written in Python with FastAPI and runs at `http://127.0.0.1:8000`.
- They talk by HTTP and send data as JSON text.

**Example: a restaurant.** The frontend is the waiter, the backend is the kitchen, and the API address (like `/predict`) is the item on the menu.

**What happens when you check one record:**

1. You log in. The page sends your email and password to `POST /auth/login`.
2. The backend checks the password and returns a **token**. A token is like an entry pass, and it is valid for one hour.
3. You press the predict button. `PredictPage.tsx` calls a function in `frontend/src/api/client.ts`.
4. `client.ts` sends the record to `POST /predict` and adds the token.
5. The backend checks the token and your role.
6. The backend runs the model and returns JSON.
7. The page shows Normal or Attack.

**Which page uses which address:**

| Page | Address | Who can use it |
|---|---|---|
| Login | `/auth/login`, `/auth/me` | everyone |
| Overview | `/metrics/dashboard` | admin, analyst, viewer |
| Privacy | `/metrics/dashboard` | admin, analyst, viewer |
| Replay | `/replay/status`, `/replay/events` | admin, analyst, viewer |
| Replay start and stop | `/replay/start`, `/replay/stop` | admin only |
| Prediction Lab | `/predict`, `/predict/batch`, `/predict/samples` (sample records) | admin, analyst |
| System | `/monitoring/system` | admin only |

---

## 6. Do we need a physical IoMT device?

**Short answer: No. You can complete and demonstrate this project without any hardware.**

### Can we complete the project using WUSTL-EHMS-2020 and CICIoMT2024?

Yes. Both were recorded by researchers in real test setups:

- **WUSTL-EHMS-2020:** medical sensors on a patient's body sent data to a gateway, and the gateway sent it to a server. An attacker laptop did the attacks. A tool called Argus recorded the traffic. It has 16,318 records. ([Dataset page](https://research.engineering.wustl.edu/~jain/ehms/index.html))
- **CICIoMT2024:** recorded from 40 IoMT devices, 25 real and 15 simulated. This is written in the dataset's own README file in our repo.

So the hardware part was already done by the dataset authors. Our work starts after that, with the learning and the detection.

Your abstract also names a third dataset, **ECU-IoHT**. Keep it, because the project must match the abstract. It is already in the code.

### Can we demonstrate it without hardware?

Yes, and the code already does this. The **Replay** page reads recorded rows in small groups, checks each group with the model, and shows alerts. It uses test rows that were not used for training: 3,264 from WUSTL, 19,458 from ECU-IoHT and a mix of 5,000 from CICIoMT2024. The three datasets take turns, and each group of rows goes to the model of its own dataset. It takes 20 rows, waits 300 milliseconds, and repeats.

Say this honestly: "This is recorded traffic played like a live stream. It is not live capture." The backend itself also sends this note.

### What represents the IoMT environment in our project?

| Real hospital | In our project |
|---|---|
| Patient sensors and network traffic | Rows of the datasets |
| Hospital gateways | 3 Flower clients (`IoMTGatewayClient` in `flower_app.py`) |
| Central server | Flower server (`FedLGBMStrategy` in `flower_app.py`) |
| Different hospitals with different traffic | The Non-IID split |
| Live traffic | The Replay page |
| Weak gateway hardware | Speed test on 1 CPU core with a 512 MB memory limit (`benchmarks/`) |

### Is an ESP32 necessary?

No. It is only an optional extra. From the actual code, there are three reasons:

1. **It cannot run our gateway.** The gateway code needs Python, Flower and LightGBM. In our own speed test, one training gateway used about 266 MB of memory at its highest. An ESP32 has about 0.5 MB of built-in memory.
2. **It cannot give the model what it needs.** Our WUSTL model needs all 31 values, and 23 of them are network values made by a traffic recording tool. An ESP32 with a heart rate sensor gives only 1 or 2 values. The backend rejects a record with missing values.
3. **It does not improve any result.** Scores come from the datasets.

An ESP32 could only play the part of a sensor that sends a reading. The detection would still run on your laptop.

### My recommendation

Do not build hardware. Use the time to understand the training steps and practise the demo.

If your guide asks for hardware, a **Raspberry Pi** fits better than an ESP32. It runs Linux and Python, so it could act as one gateway and run the saved model. This was not tested in the project, so call it future work until you try it.

**What to say in the viva:** "Our contribution is privacy-preserving learning and detection, not device building. We used public datasets recorded from medical device test setups, simulated three gateways with Flower, and replayed recorded traffic for the demo. Running on physical gateways is future work."

---

## 7. File by file explanation

Files are listed in the order that data moves through them. Learn the ones marked **(main)** well.

### 7.1 Reading and cleaning data

**`data_processing/cleaner.py` (main)**
- Does: removes columns that would mislead the model.
- Important function: `DataCleaner.clean()` trims spaces, turns port names into numbers, then drops 5 address-type columns and 7 constant columns.
- Input: raw WUSTL table. Output: clean table and a list of what was dropped.
- Used by: `data/loaders/wustl_ehms.py` and the backend.

**`data_processing/loader.py`**
- Does: finds and reads the WUSTL CSV file.
- Important function: `load_wustl_raw()`. Input: nothing. Output: a table of 16,318 rows.

**`data_processing/make_raw_test_split.py`**
- Does: saves only test rows of each dataset in `dataset/processed/` (`wustl_raw_test.csv`, `ecu_ioht_raw_test.csv`, `ciciomt2024_raw_test.csv`), so the replay shows records the models have never seen.
- The CICIoMT2024 file is a mix of 5,000 rows with every attack type, because the full test set has 1.6 million rows.

**`data/loaders/` (main)**
- `wustl_ehms.py`, `ecu_ioht.py`, `ciciomt2024.py`: one reader for each dataset. Each has a `load()` function.
- `base.py`: `DatasetBundle` is the common shape that all three return. `fit_transform_split()` changes text columns to numbers.
- Input: raw dataset files. Output: a `DatasetBundle` with features, labels and class names.
- Used by: `fl_data.py`.

### 7.2 The models used for comparison

**`federated_learning/multi_dataset.py`** trains two simpler kinds of model for each dataset, so we can compare:
- **All data in one place:** one normal LightGBM model.
- **Soft voting:** each gateway trains its own complete model. The final answer is the weighted average of the three answers. `strategy.py` collects the models and sets the weights by number of records.
- Output: `models/multi/`.
- Difference to remember: soft voting makes **three models that vote** and shares whole models. The main method makes **one shared model** and shares only protected totals.

### 7.3 The main federated learning

**`federated_learning/fedlgbm.py` (start reading here)**
- Does: gives an overview of the method and lists the files below. It has no calculations.

**`federated_learning/fl_data.py` (main)**
- Does: prepares each dataset and saves a copy, so the next run is fast.
- Important functions: `prepare_dataset()` gives a dataset that is ready for training. `make_partitions()` divides the training rows between the gateways.
- Input: dataset name. Output: a `PreparedDataset` and one list of row numbers per gateway.
- Used by: `flower_app.py`, `run_experiments.py`.

**`federated_learning/splits.py` (main)**
- Does: all splitting. First training and test, then one part per gateway.
- Important functions: `split_wustl()`, `split_ecu()`, `split_ciciomt()`, `partition_iid_stratified()` (same mix for every gateway) and `partition_dirichlet_non_iid()` (different mix for every gateway).
- Input: a loaded dataset or its labels. Output: row numbers.
- Used by: `fl_data.py`.

**`federated_learning/bins.py`**
- Does: puts values into groups (bins).
- Important functions: `build_fine_grid()` makes the fixed grid that all gateways use. `edges_from_counts()` chooses the final bin borders.
- Used by: `gateway_trainer.py`, `server_trees.py`.

**`federated_learning/gateway_trainer.py` (main)**
- Does: the work inside one gateway, class `ClientTrainer`.
  - `fine_grid_counts()` counts values for round 1.
  - `sync_global_model()` runs the shared model on local records.
  - `gradients()` finds how wrong the model is for each record.
  - `level_histogram()` clips, adds up per bin, and adds noise. **This is the only information a gateway shares during tree growing.**
- Input: the gateway's own records and the shared model. Output: totals with noise.
- Used by: `flower_app.py`.

**`federated_learning/privacy_noise.py` (main)**
- Does: everything about Differential Privacy.
  - `clip_records()` limits the effect of one record.
  - `calibrate_noise()` works out how much noise is needed for the chosen ε.
  - `add_noise()` adds it.
- Used by: `gateway_trainer.py`, `flower_app.py`.

**`federated_learning/server_trees.py` (main)**
- Does: the work of the server, class `TreeGrower`.
  - `set_bin_edges_from_counts()` decides the bin borders and the starting score.
  - `apply_level()` grows one level. `_split_node()` finds the best question for one node.
- Input: the sum of all gateways. Output: a bigger tree.
- Used by: `flower_app.py`.

**`federated_learning/tree_model.py`**
- Does: holds the trees. `to_lightgbm_text()` writes a normal LightGBM file, so the standard library can load it. `evaluate_model()` tests the model.

**`federated_learning/settings.py`**
- Does: keeps all training settings in one place. `default_config()` returns the final settings.

**`federated_learning/scores.py`**
- Does: calculates accuracy, precision, recall, F1 and more. All models use this same file.

**`federated_learning/flower_app.py` (main)**
- Does: connects the gateways and the server with Flower.
- Important parts:
  - `IoMTGatewayClient.fit()` is one gateway doing its work in one round.
  - `FedLGBMStrategy.configure_fit()` is the server sending the model and instructions.
  - `FedLGBMStrategy.aggregate_fit()` is the server using the total to grow the tree.
  - `build_server_app()` and `build_client_app()` switch on SecAgg+.
  - `run_federated()` runs the complete training.
- Input: dataset, task, split and ε. Output: a trained model and details of the run.

**`federated_learning/run_experiments.py`**
- Does: runs all combinations of dataset, task, split and ε, and saves every score.
- Important functions: `run_one()` trains and tests one model. `save_summary()` collects all scores in one file.
- Output: `models/fedlgbm/` and `results/metrics/fedlgbm/`.

**`federated_learning/report.py`**
- Does: makes `results/FEDERATED_RESULTS.md` from the saved scores. It does not train.

**`federated_learning/grouped_evaluation.py` (main)**
- Does: the main WUSTL test. All rows of one attack burst are in training or in testing, never in both.
- The attack bursts are divided into 5 parts. Each part is the test once. With noise this is repeated 3 times, so one score is the average of 15 runs.
- Output: `results/metrics/fedlgbm/grouped_split.json`.

### 7.4 The backend

**`backend/main.py` (main)**
- Does: starts the API. `start_services()` loads users, models and saved scores once. `create_app()` adds the safety checks and connects all addresses.

**`backend/security.py`**
- Does: refuses requests larger than 2 MB, adds safety headers, and decides which website may call the API. On the public website it also tells the browser to use only HTTPS and to run only our own scripts.

**`backend/error_handlers.py`**
- Does: gives every error the same shape, so the website can show a clear message.

**`backend/routes/`**
- Each file receives requests for one topic: `auth.py`, `health.py`, `models.py`, `metrics.py`, `predictions.py`, `replay.py`, `monitoring.py`.
- A route checks the role, calls a service, and returns the answer.

**`backend/schemas/`**
- Describes the correct shape of each request and answer. Wrong input is refused before it reaches the model.

**`backend/services/model_service.py` (main)**
- Does: decides Normal or Attack.
- Important functions: `predict_record()` for one record, `predict_batch()` for many. Inside, `_prepare()` checks the values, `_run_model()` runs the trees, and `_describe_results()` makes the answer.
- Input: records, model name, input type. Output: label, probability and time taken.

**`backend/services/model_loader.py`**
- Does: loads the 30 saved models when the backend starts: 3 datasets x 5 kinds x 2 questions (is it an attack, and which type is it). 12 are our federated LightGBM models. The other 18 are for comparison.

**`backend/services/record_preparation.py` (main)**
- Does: checks and prepares the records for all models. It refuses missing, extra or invalid values.

**`backend/services/replay_service.py` (main)**
- Does: plays recorded traffic. `start_replay()` starts it in the background and `stop_replay()` stops it. `_play_streams()` is the main loop. The datasets take turns in it: `_separate_labels()` removes the true labels, the model predicts, and `_save_results()` stores events and alerts.
- Good point for viva: the true label is removed before prediction. It is used only afterwards, to count right and wrong answers.

**`backend/services/inference_coordinator.py`**
- Does: allows only one prediction at a time, so replay and manual predictions do not disturb each other.

**`backend/services/auth.py`**
- Does: checks passwords, creates tokens, and checks roles. Passwords are stored as bcrypt hashes, not as plain text. After 5 wrong passwords, the account is blocked for one minute.

**`backend/services/demo_passwords.py`**
- Does: makes random passwords for the three demo accounts and saves them in `frontend/.env.development.local`. This file stays on your computer, so no password is on GitHub.

**`backend/services/metrics_service.py`**
- Does: reads saved scores from `results/`. It never trains. `get_dashboard()` collects the average scores of all three datasets for the Overview and Privacy pages. `get_samples()` gives the sample records for the Prediction Lab.

**`backend/services/system_service.py`**
- Does: reads CPU and memory of the laptop. This is not medical device data.

**`backend/services/security_utils.py`**
- Does: removes folder paths from error messages.

### 7.5 The website

All files are in `frontend/src/`. Each one starts with a short comment that says what it does.

- `main.tsx` starts the website. `App.tsx` decides which page is shown, by address and role.
- `api/client.ts` **(main)** is the only file that talks to the backend. `api/types.ts` describes the data.
- `context/AuthContext.tsx` remembers who is signed in. `context/RouterContext.tsx` remembers which page is open.
- `pages/` has one file per page: `LoginPage`, `OverviewPage`, `ReplayPage`, `PredictPage`, `PrivacyPage`, `SystemPage`, `AccessDeniedPage`. The bigger parts of the Overview are in `pages/overview/`.
- `components/` has small parts that many pages use, such as `Panel` and `Layout`. `components/charts/` has the charts, made with plain HTML and SVG. `components/graphics/` has the moving pictures (devices, sign-in, privacy, replay traffic). Their movement is in `styles/graphics.css`. People who switched animations off in their system see still pictures.
- `hooks/` loads data: `useDashboard.ts` for the scores, `useReplay.ts` for the replay.
- `datasets.ts` has the name, colour and key features of each dataset. `models.ts` has the names of the five kinds of model. `format.ts` writes all numbers with one decimal place.

### 7.6 Speed test

- `benchmarks/federated_efficiency.py` compares our model with XGBoost, RandomForest, ExtraTrees and DecisionTree on one CPU core. `--dataset ecu_ioht` or `--dataset ciciomt2024` runs the same test on another dataset.

### 7.7 How the files connect

```
data/loaders -> splits.py -> fl_data.py -> flower_app.py -> models/fedlgbm/*.txt
                                            |        |               |
                              gateway_trainer.py  server_trees.py    v
                              privacy_noise.py                 model_loader.py
                                                                     |
                                                                     v
React page -> client.ts -> routes/predictions.py -> inference_coordinator.py -> model_service.py
```

---

## 8. Results you can safely say

### Normal or Attack, main model (SecAgg+ and ε = 10)

| Dataset | Attack F1 (average) | Lowest to highest run |
|---|---:|---:|
| WUSTL-EHMS-2020 | **62.1%** (15 runs) | 55.8% to 74.2% |
| ECU-IoHT | **99.8%** (3 runs) | 99.7% to 99.9% |
| CICIoMT2024 | **99.8%** (3 runs) | 99.8% to 99.8% |

The noise is random in every training run, so we show the average of several runs and not one lucky run.

### Three ways to train

| Dataset | All data in one place | Federated, no noise | Federated with noise |
|---|---:|---:|---:|
| WUSTL-EHMS-2020 | 52.4% | 57.8% | 62.1% |
| ECU-IoHT | 97.0% | 97.0% | 99.8% |
| CICIoMT2024 | 99.9% | 99.9% | 99.8% |

### How many attacks are found by the main model

| Attack in the abstract | WUSTL-EHMS-2020 | ECU-IoHT | CICIoMT2024 |
|---|---:|---:|---:|
| DDoS (and DoS) | not in this dataset | 99.7% | 99.9% |
| Data Injection | 97.1% | not in this dataset | 58.2% |
| Man-in-the-Middle (Spoofing) | **5.2%** of 1,124 | 100% | 74.0% |

**The 5.2% is the most important number to prepare for.** Even without noise it is only 10.7%, and with all data in one place 12.7%. See viva question 30.

### Why F1 and not accuracy?

About 87% of the WUSTL records are normal. A model that always says "Normal" would get about 87% accuracy and catch no attack. F1 shows how well the attacks are found.

---

## 9. Honest limits

Say these before the guide finds them. It shows that you understand your work.

1. All three gateways run on one computer. Every gateway program can read the same dataset file, and then keeps only its own part.
2. The traffic is recorded, not live.
3. Spoofing on WUSTL is hardly found: 5.2% with noise, 10.7% without. We tried several fixes and they did not help.
4. In WUSTL, rows of one attack burst are almost equal. That is why we keep whole bursts apart in the main test. With a simple random split, the score without noise would be 84.5%, but that is too good to be true. The saved models of the website were trained with the random split, so the replay page can show slightly different results.
5. WUSTL has no DDoS records. DDoS results come from ECU-IoHT and CICIoMT2024.
6. Our model predicts very fast, but the comparison with XGBoost in the results table is not fully equal, because XGBoost was timed in a slower way. Say "faster in our test", and do not say an exact number of times.
7. The system is not tested on real patients or in a hospital.

---

## 10. Viva questions and answers

**Basics**

1. **What problem does your project solve?** It detects attacks on medical device networks without collecting patient records in one place.
2. **What is IoMT?** Medical devices that are connected to a network, such as heart rate and SpO2 monitors.
3. **What does an IDS do?** It watches traffic and raises an alert. Ours does not block traffic.
4. **Why not send all data to one server?** Patient data is private, and one server with everything is a big target.

**Federated learning**

5. **What does a gateway send?** Totals per bin, called histograms, after clipping, noise and masking. It never sends records.
6. **What does the server do?** It uses the total from all gateways to choose tree splits, then sends the improved model back.
7. **What is the difference between Flower and LightGBM?** Flower manages communication. LightGBM is the learning model.
8. **Is it FedAvg?** No. FedAvg averages neural network weights. Trees cannot be averaged like that, so we add histograms.
9. **What is IID and Non-IID?** IID means every gateway has a similar mix of data. Non-IID means the mixes are different.
10. **How did you make Non-IID data?** With a Dirichlet distribution with alpha 0.5, which divides each class unequally between gateways.
11. **Why is Non-IID almost the same as IID in your main method?** The server uses only the sum over all gateways. The sum is the same however the rows are divided.
12. **How many clients and rounds?** 3 clients. 101 rounds with noise: 1 for bins and 100 for 20 trees with 5 levels.

**Privacy**

13. **Why both SecAgg+ and DP?** SecAgg+ hides each gateway's numbers from the server. DP protects single records even in the final total and model.
14. **What is ε?** The privacy level. Smaller means more privacy and more noise.
15. **What is clipping?** A limit on how much one record can change the total.
16. **Who adds the noise?** Every gateway adds a part before sending.
17. **How do you know how much noise to add?** We use the RDP accountant from the Opacus library.

**Data and model**

18. **Why three datasets?** WUSTL is the main one. ECU-IoHT and CICIoMT2024 check that the method also works on other traffic.
19. **Why remove IP and MAC addresses?** The model would memorise the attacker's address and not learn attack behaviour.
20. **How many features?** 31 for WUSTL, 14 for ECU-IoHT, 45 for CICIoMT2024.
21. **Is one model used for all datasets?** No. Their features are different, so each dataset has its own models. The method is the same.
22. **Which attacks are detected?** Spoofing (Man-in-the-Middle), data alteration (data injection), DDoS and DoS, and scanning.
23. **How is the final answer decided?** If the attack probability is 0.5 or more, it is an attack.

**Website**

24. **Does the website train models?** No. It loads saved models.
25. **What is a token?** An entry pass given after login. The browser sends it with every request.
26. **What is the difference between 401 and 403?** 401 means you are not logged in. 403 means you are logged in but your role is not allowed.
27. **Is the traffic live?** No. It is recorded traffic played in small groups like a stream.

**Hardware**

28. **Where is your IoMT device?** We used datasets recorded from medical device test setups. Three Flower clients act as gateways.
29. **Can it run on real gateways?** It is designed for that, and we tested it on one CPU core with a 512 MB limit. We did not run it on physical gateways. That is future work.

**Difficult questions**

30. **Your main model misses spoofing on WUSTL. Why?** The spoofing records look very close to normal ones, and each attack burst looks a little different. So what the model learns from one burst does not help with the next. Without noise it finds 10.7%, so the noise is not the main reason. On the other datasets the same method finds 100% (ECU-IoHT) and 74% (CICIoMT2024).
31. **Then why use noise at all?** Because the goal is privacy. We measured the cost openly: naming the attack type on CICIoMT2024 goes from 85.8% to 78.5% (macro F1). Finding attacks stays above 99% on ECU-IoHT and CICIoMT2024.
32. **Why is WUSTL better with noise than without?** The model with noise is simpler and raises fewer false alarms. The model without noise learns small details of the training bursts, and these do not repeat in new bursts. This is called overfitting. It is one small dataset, so we do not say that noise always helps.
33. **Why is your WUSTL score lower than in other papers?** Many tests divide the rows randomly. Then almost equal rows of one attack burst are in training and in testing. Our test is harder and closer to real life.
34. **What would you improve?** Collect more spoofing records, test on physical gateways, and capture live traffic.

---

## 11. How to run the project

In Windows PowerShell, in the project folder.

**Backend:**

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Frontend, in a second window:**

```powershell
cd frontend
npm install
npm run dev
```

Start the backend first. At its first start it makes the demo passwords, and the demo buttons on the login page then work. To see or change a password, open `frontend/.env.development.local`.

Open `http://127.0.0.1:5173`. The API list is at `http://127.0.0.1:8000/docs`.

**One short federated training run (optional):**

```powershell
python federated_learning/flower_app.py --dataset wustl_ehms --epsilon 10
```

This took about one minute on my test computer. It prints the score and does not replace your saved models. It uses the same settings as the saved model. The score still changes a little each time, because the noise is new in every run. This command uses the simple random split, so its score is not the main result. The main WUSTL test is `python tasks.py wustl-test`.

**Run all tests (takes a few minutes):**

```powershell
python tasks.py test
```

---

## 12. Words to remember

| Word | Simple meaning |
|---|---|
| Gateway | Small computer between the devices and the server |
| Feature | One input value, for example heart rate |
| Label | The correct answer, Normal or Attack |
| Bin | A group of close values |
| Histogram | Totals for each bin |
| Gradient | How wrong the model is, and in which direction |
| Aggregation | Adding results from all gateways |
| Epsilon (ε) | Privacy level |
| Precision | Of all alerts, how many were real attacks |
| Recall | Of all real attacks, how many were found |
| F1 score | One score that joins precision and recall |
| API | The set of addresses the website can call |
| Inference | Using a trained model to get an answer |
