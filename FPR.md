# Machine-Learning Classification of Malicious Network Flows with Firebase-Integrated Security Monitoring

**Final Project Report (FPR) — evidence-based draft for student review**

**Student:** [Insert name and student number]  
**Course/module:** [Insert course and module]  
**Supervisor:** [Insert supervisor]  
**Submission date:** [Insert date]  
**Ethics reference/status:** [Insert the University's recorded decision and reference]  
**Repository URL:** [Insert the approved repository URL; confirm supervisor and coordinator access]

> **Academic and evidence note.** This report is based on the source code, prepared-data manifest, saved model reports, a benchmark executed for this report, and offline Firebase tests in the repository. It does not establish the student's identity, personal learning, ethics approval or project chronology. Complete all bracketed fields; verify dataset provenance, licence, University ethics status and word count under the module's counting rules. The benchmark is a single run on the existing balanced random holdout. Firebase's live service, deployed rules and two-account isolation have not been tested. Do not submit without reviewing the work, adding personal evidence and correcting any inaccurate project history.

## Abstract

This project evaluates a supervised network-flow classifier and integrates Firebase Authentication and Cloud Firestore monitoring into its Streamlit interface. Python remains responsible for data preparation, feature engineering, training, evaluation and prediction; Firebase stores compact user-scoped summaries, not raw uploads or flow-level records.

The fixed sample contains 14,684 training rows and 3,672 test rows with 81 features. A single benchmark run (4 December 2026; Python 3.10.0; scikit-learn 1.5.2) recorded 0.999455 accuracy for Decision Tree and Random Forest, 0.606481 for Logistic Regression and 0.563998 for Gaussian Naive Bayes. Logistic Regression emitted a convergence warning. Prefix sampling, skipped files, balancing and random row splitting prevent these within-sample scores from establishing real-world performance; timing results are also single-run measurements.

Eight offline unit tests passed, but live Firebase authentication, persistence, deployed rules and real-user isolation remain unverified. The artefact is therefore a research prototype rather than an operational detector. Its contribution is an integrated, data-minimizing monitoring extension and an evidence-based account of evaluation limits.

**Keywords:** network intrusion detection; DDoS; supervised learning; network flows; Firebase; Firestore; generalization; reproducibility

## 1. Introduction and problem definition

### 1.1 Context and problem

Distributed denial-of-service (DDoS) activity can disrupt network and service availability by consuming communication, processing or application resources. Network intrusion-detection research therefore explores supervised classification of flow records: each observation represents a network flow through statistics such as duration, packet counts, packet lengths, inter-arrival times, protocol and TCP flag counts. Flow summaries can be easier to process and less content-revealing than payloads, but remain dependent on how flows are captured and how the features are generated. Recent surveys describe machine-learning network intrusion detection as an active area while emphasizing methodological variation in datasets, feature engineering, metrics, and evaluation protocols (Ahmad et al., 2021; Mittal et al., 2023). The project archive includes file/member names associated with DDoS attack families, but the repository alone does not confirm its official identity or provenance; this report therefore avoids presenting a formal dataset attribution as established fact.

The central problem in this project is not whether a classifier can be fitted to a tabular dataset. It is whether a small, reproducible software artefact can prepare labelled network-flow data, train several established classifiers, report their performance on a held-out subset, and make the limitations of that performance visible. A classifier with high test accuracy may still fail in another network or on later traffic. Benchmark records may share collection conditions, software, attack generators and feature-extraction artefacts across training and test splits. A random split can therefore estimate performance on records drawn from a similar distribution without estimating performance on a new network, attack family or time period.

The repository implements an end-to-end research and demonstration workflow rather than a live defensive system. It does not capture packets, extract flow records from a live interface, block traffic, or operate as a real-time network monitor. It accepts labelled prepared data for training and an unlabeled CSV or ZIP for batch predictions. This boundary is important: a classification output is a model estimate, not a confirmed security incident.

### 1.2 Aim

The aim is to evaluate and document the existing network-flow classification prototype, run a reproducible comparison of its configured supervised classifiers, and integrate Firebase Authentication and user-scoped Firestore prediction monitoring into the Streamlit application without changing the existing ML algorithms, feature definitions, label mapping, or data-preparation procedure.

### 1.3 Research question

**RQ1:** How effectively can a reproducible supervised-learning pipeline distinguish BENIGN from MALICIOUS network-flow records in a bounded, balanced sample derived from the supplied archive, and what limits the interpretation of its held-out results?

**RQ2:** How do the recorded results for Gaussian Naive Bayes, logistic regression, a decision tree and a random forest compare under the repository's current split and evaluation procedure?

**RQ3:** How can Firebase Authentication and Firestore be integrated to provide user-scoped prediction history and monitoring while keeping raw network-flow data out of cloud storage, and what verification evidence supports that integration?

These questions are deliberately limited to the available evidence. They do not ask whether the model generalizes to live traffic, detects all DDoS variants, or outperforms operational security products. RQ3 is assessed through implementation and offline tests; live Firebase behaviour remains subject to external configuration and verification.

### 1.4 Objectives and success criteria

The target date for each objective is the student's approved final submission date, which must be entered on the cover page. The repository does not contain the approved project timetable, so this is a deliverable-based SMART specification rather than a claim about historical dates.

| Objective | Measurable success criterion and deadline | Evidence / status at report writing |
|---|---|---|
| O1. Produce bounded, reproducible binary data preparation. | By final submission, provide prepared train/test files and a manifest recording seed, sampling limits, features, included/skipped members and class counts. | `prepare_ml_data.py`, `data/ml-data_manifest.json`; achieved for the current prepared sample. |
| O2. Preserve a configurable ML pipeline. | By final submission, retain four configured classifiers, the available feature transformations, optional tuning and cross-validation, and callable CLI workflows. | `src/config.py`, `src/utils/`, `src/cli.py`; implementation present and CLI help verified. |
| O3. Compare all four classifiers on the same held-out data. | By final submission, report accuracy, balanced accuracy, malicious-class precision/recall/F1, macro-F1, confusion matrices and clearly qualified fit/prediction timings. | `scripts/run_fpr_benchmark.py`, `report_assets/FPR_benchmark.csv`, `report_assets/FPR_benchmark_metadata.json`; benchmark completed once. |
| O4. Integrate authenticated prediction monitoring. | By final submission, implement registration/login, active Streamlit session refresh/logout, compact user-scoped summaries and historical dashboard reads while excluding raw flows from Firestore. | `app.py`, `src/firebase/`, `firestore.rules`; implemented, live Firebase verification outstanding. |
| O5. Verify changes and protect existing functionality. | By final submission, pass offline unit tests, compilation and CLI help; retain existing ML entry points and report live cloud checks separately. | Eight offline tests passed; benchmark completed. Live Firebase and broad training regression tests remain outstanding. |
| O6. Critically evaluate validity and responsibility. | By final submission, discuss dataset provenance, sampling, generalization, privacy, ethics, security and practical limitations with recent sources and evidence. | Report analysis provided; ethics approval, licence and student-specific project-management records still require completion. |

### 1.5 Intended contribution

The contribution is a modular ML artefact and documented baseline joined to a user-scoped Firebase monitoring extension. Its value is methodological and educational: it demonstrates an end-to-end flow-classification experiment, applies data minimization to cloud history, and surfaces why benchmark accuracy is not equivalent to general detection capability. It does not claim a new learning algorithm or a production-ready detector.

## 2. Literature review and theoretical framework

### 2.1 Flow-based detection and benchmark datasets

Supervised network intrusion detection treats labelled traffic records as examples from which a decision boundary can be learned. In binary classification, the model predicts one of two labels, here BENIGN and MALICIOUS. Flow statistics can represent behaviours such as packet-rate or duration differences. Their relevance is conditional, however: a feature can correlate with a label in one collection environment without capturing a stable property of malicious behaviour. In a benchmark, traffic may have been generated in a controlled topology with a restricted set of benign activities and attack tools. A model can exploit properties of that collection process as easily as properties that recur in operational networks.

The supplied archive is called `ml-data.zip`; the repository contains no origin URL, publisher statement, checksum or licence declaration. Its member names include `DrDoS_DNS.csv`, `Syn.csv`, `Portmap.csv` and `UDPLag.csv`, which resemble DDoS benchmark naming, but resemblance is not proof of identity. The analysis therefore reports only what the manifest proves: sampled CSV members, a binary label transform and the measured row counts. It does not attribute the dataset to a particular benchmark or make claims about its representativeness until the student verifies the acquisition record and permission terms. This restraint is consistent with recent work showing that public intrusion datasets can differ in collection and label quality, and that dataset design can affect the validity of comparisons (Catillo et al., 2022; Flood et al., 2024).

A benchmark provides a common experimental substrate but cannot be assumed to represent every deployment. Mittal et al. (2023) systematically review deep-learning DDoS detection and categorize the varied datasets, attack classes, preprocessing strategies, hyperparameters and metrics used in prior work. Ahmad et al. (2021) similarly synthesize machine-learning and deep-learning NIDS studies and identify recurring evaluation challenges. These reviews are useful for mapping the field, but a survey cannot independently validate every primary study it summarizes; it also aggregates heterogeneous experimental choices that make simple leaderboard comparisons unsafe. Reported accuracy differences can result from data version, split, label definition or preprocessing rather than the learning algorithm. A more defensible comparison fixes the data and split, reports class-sensitive metrics, and states which population the test set represents.

### 2.2 Generalization and the meaning of high accuracy

Generalization is the ability to perform on data beyond the observations used for fitting and model selection. A conventional random holdout provides evidence about samples drawn from approximately the same source distribution, assuming observations are independent and identically distributed. Network flows violate this assumption when records are grouped by capture day, host, attack tool, source CSV or time window. A random record-level split may put highly related flows in both training and test data. That does not automatically mean there is direct target leakage, but it can make the test set easier than a genuinely independent future sample.

Recent research directly challenges the inference from within-dataset score to deployment performance. Verkerken et al. (2022) compare within-dataset and inter-dataset intrusion detection and report a substantial average accuracy decrease in their cross-dataset experiments. Catillo et al. (2022) test DoS detectors trained on CICIDS2017 against a related but distinct dataset and report that near-perfect benchmark results did not simply transfer. D'hooge et al. (2023) extend this concern across several related datasets and attack categories; they find that generalization varies by class and that strong in-dataset scores are not a dependable predictor of inter-dataset performance. The experiments differ in data, labels and models, so their numeric drops should not be transplanted to this project. Their shared implication is methodological: test distribution matters. A score can accurately describe a selected holdout and still provide weak evidence for other networks. These findings motivate the conservative interpretation here and a future external-validation objective.

Flood et al. (2024) audit widely used benchmark NIDS datasets and identify recurring data-design patterns that can create experimental bias. Their analysis supports examining how data capture, labels, traffic diversity and feature extraction interact rather than treating labels as unquestionable ground truth. This is not proof that the archive used here has the same problems: the original archive provenance and its preparation history are not sufficiently documented in this repository. It does, however, establish a strong reason to audit provenance and split construction. The exceptional tree results, when compared with lower Gaussian Naive Bayes and logistic regression performance, warrant investigation rather than celebration alone. Plausible explanations include genuine nonlinear separability, collection-source cues, dependence between related flows, or other dataset properties. The available evidence cannot distinguish these explanations. It would be wrong to assert leakage has been proven; it would also be unjustified to interpret 0.999455 accuracy as operational reliability.

### 2.3 Algorithms and transformations

The artefact compares four supervised classifiers. Gaussian Naive Bayes is a simple probabilistic baseline whose conditional-independence and Gaussian assumptions may not fit correlated flow attributes. Logistic regression offers a linear decision boundary, but may miss nonlinear interactions without transformations. Decision trees represent nonlinear rules but can overfit; random forests aggregate randomized trees and may reduce variance, while remaining less transparent and vulnerable to dataset-specific shortcuts. These distinctions motivate a same-split comparison, not a claim that one model family is universally superior.

The project offers standard scaling, min-max scaling, principal-component analysis (PCA), degree-two polynomial expansion and SelectKBest using ANOVA F-scores. Scaling is especially relevant to regularized linear methods because feature magnitudes influence optimization, while tree splits are generally less sensitive to monotonic rescaling. PCA compresses correlated features but its five components are less directly interpretable than original flow fields. Polynomial expansion can represent interactions at the cost of substantially increasing dimensionality. Selecting five features reduces dimensionality but risks discarding signals and can affect stability. The code places optional transformations inside a pipeline so that each estimator can apply a consistent transform. The current benchmark deliberately uses no transform to match the saved model reports and isolate the configured classifiers. Although feature-set generalizability and explainability have been evaluated across several datasets by Sarhan et al. (2022), this project does not reproduce their multi-dataset design. It therefore makes no claim about the best transformation or about feature importance across environments.

### 2.4 Evaluation framework

Accuracy can conceal asymmetric errors. Precision measures the correctness of positive predictions, recall measures the share of actual positives detected, and F1 is their harmonic mean. False negatives may miss malicious activity; false positives may create alert fatigue or unnecessary intervention. The project reports per-class metrics, but its balanced test set cannot estimate precision at natural network prevalence. An operational alert policy would also require calibration, a chosen threshold and an explicit cost model.

The theoretical framing combines supervised classification with an empirical generalization perspective. A classifier estimates a mapping from a feature vector to a label; observed performance depends jointly on that mapping and the distribution from which evaluation records were drawn. Accuracy is therefore conditional evidence, not an intrinsic property of a model independent of its data. The framework evaluates the artefact across four linked dimensions: (1) dataset construction and label validity; (2) split independence and representativeness; (3) class-specific error and computational cost; and (4) whether a proposed use is justified by the evidence. This perspective informs the conservative interpretation below and the recommendations for grouped, temporal and cross-dataset evaluation. It also applies to the Firebase component: a monitoring record improves observability but does not validate the model prediction stored in it.

## 3. Research design and methodology

### 3.1 Design

This is an experimental technical-development project. It develops a software artefact and uses a quantitative comparative experiment on existing labelled data. No participants were recruited, and the repository does not record a primary-data collection activity. The experimental unit is a network-flow row represented by 81 numeric features and a binary target. The data source is treated as secondary data supplied in an archive; its provenance and use terms must be verified before final submission.

A supervised binary-classification design is appropriate to RQ1 and RQ2 because the target labels already exist and the intended artefact predicts one of two categories. A fixed holdout makes runs comparable and reserves records that are not used for the final estimator fit. A stratified split preserves the class proportion in both partitions. However, the random split is not grouped by source file, day, host or capture session. It is suitable as an initial within-sample baseline, not a strong test of temporal or cross-environment generalization.

RQ3 is addressed through software verification, not a participant study. Email/password Authentication returns ID and refresh tokens stored in Streamlit session state (Google, n.d.-a). Before privileged operations, the Admin SDK verifies the ID token and the server derives the Firestore path from its verified UID. Admin SDK requests are privileged and are not constrained by client Security Rules (Google, n.d.-c; Google Cloud, n.d.), so offline mocks test only application-side scoping. Live project, deployed-rule and multi-account tests are still required.

### 3.2 Data preparation procedure

`prepare_ml_data.py` reads `data/ml-data.zip` without extracting the entire archive. The script inspects CSV members, checks for valid ZIP local headers and skips unreadable or malformed members with a recorded reason. It reads at most the first 100,000 rows from each readable member. Headers are stripped of surrounding whitespace; the target is located case-insensitively; empty labels are excluded. The label BENIGN remains BENIGN, while every other non-empty label is converted to MALICIOUS. This yields a binary task but removes the original attack-family distinctions.

The preprocessing drops fields identified in the script as identifiers or text, including flow ID, source and destination IP, timestamp, row index, and the HTTP-like field names. Remaining feature columns are cast to numeric, with invalid parses and infinite values replaced with zero. For each readable CSV member, the script samples up to 2,500 examples from each class using a seed derived from the fixed global seed and member index. It then combines member samples, limits both classes to the smaller class count (up to 15,000 per class), shuffles, and applies an 80:20 stratified split using seed 42. Compressed training and test CSVs and a JSON manifest are written. The original archive is left unchanged.

The manifest records 13 included members and five skipped members with invalid ZIP headers. The prepared data contains 14,684 training records and 3,672 test records, each split evenly between the two classes, with 81 numeric features. This is a sample from the readable prefixes of the archive, not a scan of all source records. Because sampling begins with each CSV's first 100,000 rows, it may reflect ordering in the source files. The reproducible random seed does not remove this possible selection bias.

**Table 1. Prepared dataset fields, data types and roles**

| Data component | Stored data type | Count / observed values | Role in the project |
|---|---|---|---|
| Flow-feature columns | `float64` (pandas) | 81 numeric predictors | Input to the existing preprocessing and ML model |
| `label` target column | `object` (string labels) | `BENIGN` or `MALICIOUS`; train: 7,342 each, test: 1,836 each | Supervised training target and held-out reference labels |
| Training rows | Compressed CSV (`.csv.zip`) | 14,684 records × 82 columns | Model fitting; includes 81 features plus target |
| Test rows | Compressed CSV (`.csv.zip`) | 3,672 records × 82 columns | Fixed holdout evaluation; includes 81 features plus target |
| Removed identifiers/text | Excluded from prepared feature matrix | IP addresses, flow ID, timestamp and specified text/index fields | Not used as model predictors |

The feature and target dtypes and class counts above were checked directly in both prepared CSV files. Identifiers are not a separate field in the prepared matrices because the preparation procedure removes them.

![Prepared training and test class balance](report_assets/FPR_dataset_split.svg)

**Figure 1.** Class composition in the prepared train and test partitions, using counts from `data/ml-data_manifest.json`. Both partitions are balanced by the preparation procedure; these proportions are not representative of naturally imbalanced network traffic.

### 3.3 Model and evaluation procedure

The pipeline exposes Gaussian Naive Bayes, Decision Tree, Logistic Regression and Random Forest, optional transformers, randomized tuning (up to ten combinations with three-fold CV), and optional five-fold evaluation. For this report, `scripts/run_fpr_benchmark.py` cloned the configured estimators, fitted them without transformations or tuning on the same 14,684 training rows, and evaluated 3,672 holdout rows. It saved classification metrics, confusion matrices and single-run timing in `report_assets/` without overwriting existing models. The command was `python -m scripts.run_fpr_benchmark` from the repository root. Metadata records Python 3.10.0, scikit-learn 1.5.2, Windows 10 and eight logical CPUs. Logistic regression emitted a convergence warning. The benchmark reproduces the saved reports' rounded accuracy pattern, but is not an independent test: timing has one repetition and the holdout is a random row-level split. The repository still lacks uncertainty estimates and source-group identifiers for prepared rows.

### 3.4 Reliability, validity and limitations of method

Deterministic seeds, a manifest and saved prepared files support repeatability, but Streamlit and Altair are range-pinned rather than exact, five source members are skipped, and no complete experiment registry exists. A held-out split supports internal evaluation, yet random row allocation may place related flows in both partitions. If hyperparameters are selected using the training data, a subsequent five-fold score on that same data is not an independent estimate; nested validation would be preferable. Construct validity is narrowed by collapsing every non-benign label into MALICIOUS. Replacing invalid values with zero is reproducible but can equate missing data with genuine zeros. Since there is no independent network test, external validity remains low.

### 3.5 Ethics approval status

The archive and repository do not contain a Coventry University ethics application, approval letter, exemption determination or reference. Therefore, the ethics status cannot be established from this project evidence. **Before submission, insert the exact status recorded by the University's process and attach or reference the appropriate evidence. Do not state that the project was approved or exempt unless this is documented.** The use of secondary data does not by itself determine institutional ethics requirements. The student must follow the supervisor and University process, verify the dataset's licence and terms, and avoid using any data beyond the approved scope.

## 4. Artefact design and development

### 4.1 Requirements and architecture

The functional requirements were to (1) create consistent train/test input files from a large archive within bounded resource limits; (2) allow the user to select an algorithm and feature transformation; (3) optionally tune model parameters and calculate cross-validation; (4) generate evaluation reports and save fitted models; (5) preserve the CLI and Streamlit training/inference workflows; (6) authenticate Streamlit users and retain a session during navigation; and (7) store and retrieve compact, per-user prediction summaries for a security dashboard. Non-functional requirements included reproducibility, modularity, local ML execution, data minimization, owner isolation and protection of credentials and the original archive.

The architecture separates data preparation (`prepare_ml_data.py`), model configuration (`src/config.py`), feature engineering, training/evaluation (`src/utils/`), and orchestration (`src/main.py`, `src/cli.py`). `app.py` provides the Streamlit training, exploration, prediction, authentication and dashboard views. Firebase concerns are isolated in `src/firebase/firebase_config.py`, `authentication.py` and `prediction_history.py`; `firestore.rules` scopes client reads and denies client writes. Dependencies and secret configuration are documented in `requirements.txt`, `.env.example` and `FIREBASE_SETUP.md`. The report benchmark script clones configured models and does not alter training logic or overwrite saved models. This modular boundary preserves the CLI and ML pipeline while adding cloud identity and summary storage.

![Machine-learning and Firebase integration architecture](report_assets/FPR_architecture.svg)

**Figure 2.** Application data flow. The diagram distinguishes the local ML path from cloud identity and summary persistence. Uploaded traffic and row-level model input/output remain outside Firestore; only the compact, authenticated scan summary is sent after a prediction.

### 4.2 Data-preparation decisions

The source archive reportedly expands to approximately 31 GB. Reading a bounded prefix of each CSV is a practical response to local resource limits and makes the prototype runnable without a full extraction. Checking ZIP signatures and recording skipped members makes failure visible rather than silently treating the archive as complete. The manifest records source member names, feature names, label mapping, row counts, sampling limits and seed, improving transparency.

The trade-off is that bounded sampling is not statistically equivalent to sampling across the entire archive. Prefix selection can omit later operating conditions and distributions; skipping five members means attack classes or capture patterns associated with those files may be absent. Per-file balancing followed by global balancing also changes class prevalence and can underrepresent variation within larger classes. Mapping all non-BENIGN values to MALICIOUS simplifies the target and reduces the task to binary detection, but it discards attack-family labels. These decisions support a bounded prototype, but their consequences limit claims.

### 4.3 Model pipeline and interface

Using a scikit-learn `Pipeline` to chain an optional transformer and classifier is appropriate because it binds transformations to the estimator and supports joint parameter selection. Candidate transformations include scaling, PCA, polynomial expansion and univariate selection. Four algorithms provide a baseline spread across probabilistic, linear and tree-based methods. The implementation is extensible, but it does not include threshold optimization, class weighting, probability calibration or interpretability analysis such as SHAP. Those are not required to demonstrate the current pipeline, but would be important follow-up work.

The CLI allows repeatable parameterized execution. The Streamlit interface retains its charts for class balance, feature distributions, correlations, confusion matrices and supported model importance, and its upload-based batch inference. `data/prediction_demo.csv` provides ten unlabeled sample flows with the model's 81 input features; it is a demonstration input, not live traffic or independent validation data. A new account registration/login view stores ID and refresh tokens in server-side Streamlit session state; refresh-token exchange renews the ID token during an active session, while logout clears that session. This survives ordinary Streamlit reruns/navigation, not a separate browser session. Users must configure Firebase before accessing the app. Existing model prediction remains in Python and still requires matching model feature columns; successful predictions save one compact summary containing UID, server timestamp, flow counts, aggregate class, model/algorithm names and proportions. No raw CSV or per-flow features/predictions are written to Firestore. The current model is binary, so attack category is unavailable and stored as null.

A batched Firestore write stores one summary and increments counters under `users/{verified_uid}`. Dashboard reads re-verify the ID token, retrieve aggregate counters and at most the latest 100 summaries, and show totals, a class breakdown, trends and recent scans; a refresh control and empty state are provided. Because Admin SDK calls bypass Security Rules, server-side token verification and UID-derived paths are essential (Google, n.d.-c). Rules separately restrict client reads to the owner and deny direct writes (Google, n.d.-b). Cloud errors warn the user without discarding the local prediction. The application is a batch interface, not a real-time monitor.

### 4.4 Testing, benchmark and verification

Eight offline tests in `tests/test_firebase_integration.py` cover input validation, mocked registration/login, safe errors, missing Admin credentials, verified-UID Firestore access, count validation and omission of flow-level records; all eight passed. `python -m compileall -q app.py src tests scripts`, `python -m src.cli --help` and `git diff --check` completed without reported errors. Streamlit `AppTest` first exceeded its default three-second harness timeout; rerunning with a 15-second timeout completed with zero app exceptions. These local checks do not validate cloud services. The four-model benchmark did not overwrite existing artifacts.

The benchmark reports balanced accuracy, malicious precision/recall/F1, macro-F1, confusion matrices, fit and prediction time. Confusion matrices use `[BENIGN, MALICIOUS]` order. The tree and forest each made two errors, both false negatives. Naive Bayes made 1,505 benign-to-malicious and 96 malicious-to-benign errors; logistic regression made 1,228 and 217. This shows why accuracy alone would hide materially different error profiles. Timing was measured once on Windows and is illustrative, not a load test or server service-level measure.

![Fixed-split benchmark metrics](report_assets/FPR_benchmark_scores.svg)

**Figure 3.** Observed classification metrics from the report benchmark. Scores are calculated on a deliberately balanced, random row-level holdout; the chart does not imply independent-network performance.

![Single-run benchmark timing](report_assets/FPR_benchmark_runtime.svg)

**Figure 4.** One local model fit and prediction timing per classifier. Runtime is sensitive to machine state, package builds and hardware; no repeated confidence interval is available.

![Classifier confusion matrices](report_assets/FPR_confusion_matrices.svg)

**Figure 5.** Confusion matrices for the four classifiers, using the benchmark metadata and the fixed test split. Green cells are correct predictions and red cells are errors; the values show why model comparison should include error types, not accuracy alone.

These are offline component and same-dataset checks. Live Firebase authentication, token revocation, Firestore persistence, deployed rules, real-user isolation and post-login outage handling remain unverified. The local configuration previously reported a missing service-account file, so no cloud save is claimed. Before submission, test two accounts with non-sensitive data in an isolated project or emulator. The benchmark validates execution and metric generation, not deployment performance. Investigate the logistic-regression convergence warning separately rather than changing this recorded comparison silently.

### 4.5 Development challenges and changes

A central technical constraint is the archive's size and damaged ZIP members. The bounded, member-by-member preparation and manifest preserve the original source and make excluded records visible. The Firebase work introduced separate configuration and service modules rather than changing model training or evaluation. Credentials are read from environment variables or Streamlit secrets; the Admin SDK initializes lazily and errors shown to users avoid returning credential contents. The application supports local predictions when the Firestore save fails, but the dashboard requires a valid signed-in session and working cloud configuration. Another challenge remains interpretation of near-perfect benchmark scores: the random split is not designed to establish real-world generalization.

The repository does not include a dated change log or development diary from which to reconstruct all design decisions, delays or personal learning. Add a truthful account of how the Firebase scope affected your own project plan and testing, using dated evidence where available. Do not infer personal events from model-file timestamps alone.

## 5. Project management

### 5.1 Planning and monitoring

The repository does not include an approved project schedule, milestone log, risk register, meeting notes or progress reviews. A final report must not present a retrospective invented timeline as fact. The table below makes the work packages and currently available evidence visible. It is not a substitute for the approved Gantt chart or actual progress log. The repository has no dates for planned milestones, supervision meetings, delays, or reviews; those fields are deliberately left for the student to complete from university records.

| Work package / dependency | Planned date and duration | Actual date/status supported by artefact | Evidence and variance to complete |
|---|---|---|---|
| Scope, research questions and ethics route | [Approved plan dates] | Status cannot be established from repository | Proposal, supervisor approval and ethics determination needed |
| Literature synthesis and data-source verification | [Approved plan dates] | Report synthesis drafted; data provenance remains unresolved | Annotated literature matrix, archive citation/licence and source validation needed |
| Archive inspection and bounded data preparation | [Approved plan dates] | Prepared data and manifest exist | Record actual completion date and any archive-processing delay |
| Model implementation and evaluation | [Approved plan dates] | Four estimators configured; report benchmark completed on fixed split | Add historical experiment schedule, baseline comparisons and review evidence |
| Firebase authentication/history integration | [Approved plan dates] | Source code, rules and eight offline tests exist; live service not verified | Add actual Firebase setup date and live two-account test record |
| Final report and artefact verification | [Approved plan dates] | FPR draft and supporting benchmark outputs prepared | Record feedback, revisions, actual proofread and submission dates |

A suitable risk register for the project should include at least: archive corruption or incomplete extraction; limited compute/storage; class-label and provenance uncertainty; leakage or overly optimistic evaluation; dependency/version incompatibility; Firebase credential exposure; unauthorized cross-user access; cloud outage or cost; loss of results; and insufficient time for independent validation. The repository demonstrates bounded processing, an immutable source archive, reproducible seeds, manifest logging, secret-file ignore rules, verified-UID paths and a summary-only data design. It does not establish whether risks were formally reviewed or how time and resources were monitored. Add the actual risk register and any real Firebase configuration review evidence.

### 5.2 Critical assessment

The development process appears modular and resource-aware, and the manifest, tests, benchmark metadata and saved outputs support repeatable inspection. Nevertheless, schedule adherence and progress monitoring cannot be evaluated fully without the approved baseline plan and actual dated records. The main management lesson evidenced by the artefact is that implementation and model fitting can absorb time while data provenance, external validity, ethics evidence and deployment verification remain unresolved. A stronger plan would set explicit milestones for these tasks and reserve time for integration failures, independent evaluation and report revision. The student must add actual planned-versus-achieved dates, delays and personal learning from contemporaneous records rather than reconstructing them from file timestamps.

## 6. Results, evaluation and discussion

### 6.1 Recorded results

The benchmark below was freshly run on 4 December 2026 with the four estimators instantiated from `src/config.py`, without feature transformations or hyperparameter tuning. All models used the same 14,684-row training sample and 3,672-row balanced test split. Metrics were computed from the class outputs using scikit-learn 1.5.2; exact outputs, classification reports, confusion matrices and runtime metadata are retained in `report_assets/FPR_benchmark.csv` and `report_assets/FPR_benchmark_metadata.json`.

**Table 2. Benchmark results on the fixed test split**

| Classifier | Accuracy | Balanced accuracy | BENIGN recall | MALICIOUS precision | MALICIOUS recall | MALICIOUS F1 | Macro-F1 | Fit (s) | Predict (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gaussian Naive Bayes | 0.5640 | 0.5640 | 0.1803 | 0.5362 | 0.9477 | 0.6849 | 0.4887 | 0.0464 | 0.0101 |
| Decision Tree | 0.9995 | 0.9995 | 1.0000 | 1.0000 | 0.9989 | 0.9995 | 0.9995 | 0.1441 | 0.0030 |
| Logistic Regression | 0.6065 | 0.6065 | 0.3312 | 0.5687 | 0.8818 | 0.6914 | 0.5742 | 1.7167 | 0.0040 |
| Random Forest | 0.9995 | 0.9995 | 1.0000 | 1.0000 | 0.9989 | 0.9995 | 0.9995 | 1.5517 | 0.0216 |

The tree and forest each classified 3,670 of 3,672 rows correctly: 1,836 BENIGN correct, zero BENIGN false alarms, 1,834 MALICIOUS correct and two missed malicious rows. Their rounded scores are tied; this test does not show the Random Forest to be more accurate than the Decision Tree. The tree fitted about 10.8 times faster than the forest in this run, while its prediction time was also lower. These ratios are not stable performance claims because the timing was measured once and no warm-up or repeated-run distribution was collected.

The Gaussian Naive Bayes result correctly identified 1,740 malicious samples but flagged 1,505 benign records as malicious, resulting in BENIGN recall of only 0.1803. Logistic Regression identified 1,619 malicious records and flagged 1,228 benign records as malicious. Its fit emitted a convergence warning, so the optimization configuration warrants separate analysis. Although both baselines show high malicious recall, their false-alarm burden is substantial on this balanced benchmark. Under a real, low attack prevalence, positive predictive value can be lower still. The near-perfect tree summary is therefore an observation on this holdout—not a confidence interval, proof of no overfitting, or estimate of performance on a new network.

### 6.2 Interpretation against objectives and research questions

O1 is achieved: deterministic bounded preparation and its manifest are present, though prefix sampling and skipped members limit representativeness. O2 is achieved in code: four classifiers, transformations, tuning and CV are available, but no complete factorial comparison identifies a best configuration. O3 is achieved for this benchmark only: Decision Tree and Random Forest tie at 0.999455 accuracy with two missed malicious rows and no benign false alarms. RQ2 is answered for this fixed holdout, not as a universal ranking. O4 is implemented—registration, login/session refresh, logout, summaries and dashboard—while live cloud operation is unverified. O5 is partially achieved: eight offline tests, compilation and four-model benchmarking passed; live authentication and rules did not receive verification. O6 is supported by the critical analysis, but no independent grouped, temporal or cross-dataset evaluation exists. RQ1 is therefore limited to this holdout; RQ3 is supported by implementation and mocks, not a production deployment.

### 6.3 Why the tree scores require scrutiny

A random stratified split distributes records from the pooled sample into train and test sets. It maintains class proportions but does not isolate source CSVs or collection days. The manifest identifies attack-family source files and sample counts, making source grouping a feasible future design. If a model learns stable flow patterns, high performance may reflect genuine signal. If it learns file-specific or collection-specific correlations, the same score may fail under a new source. The evidence currently cannot resolve which explanation dominates.

The contrast between 0.999455 for tree models and 0.563998–0.606481 for Naive Bayes/logistic regression may indicate useful nonlinear interactions, but it also motivates checks for duplicates, source-specific feature distributions, near-deterministic features and label-construction artefacts. Since all non-benign labels are collapsed, a file's capture context or feature range could become a proxy for the binary label. This is a hypothesis to test, not a finding established by the current data. Appropriate diagnostics include grouping test folds by CSV member, leave-one-attack-family-out experiments, temporal testing, duplicate detection, feature-label analysis and independent-dataset validation. Flood et al. (2024) provide a broader rationale for such a data audit, while their findings cannot be assumed to describe this particular archive without direct examination.

### 6.4 Comparison with literature and practical meaning

The results are consistent with the proposition that nonlinear tree models can exploit useful structure in tabular flow features, but they cannot establish why the trees perform so well. Direct comparisons with published scores are not methodologically sound unless data version, label mapping, sample construction, split and metrics align. Recent generalization studies caution that high within-dataset classification does not reliably transfer between intrusion-detection benchmarks (Verkerken et al., 2022; Catillo et al., 2022; D'hooge et al., 2023). Sarhan et al. (2022) additionally show why feature-set generalizability and explainability across environments matter. The project's findings reinforce that caution: the score supports a baseline claim only, and broader claims require new evidence.

The operational meaning also depends on class prevalence. The test set is exactly balanced by construction. If malicious flows are rare in a real network, even a model with high sensitivity and specificity can produce a large number of false alerts relative to true incidents. A deployment decision would require prevalence-sensitive precision estimates, a cost model for misses and false alarms, calibrated probabilities, a suitable alert threshold, and a human review process. The existing project reports do not provide those analyses, latency measurements beyond limited prediction timing in the CLI evaluator, or capacity/load tests.

### 6.5 Reliability, validity and limitations

Strengths include modular code, fixed sampling/split seeds, a manifest, a held-out set and class-sensitive metrics. Threats include prefix sampling, five skipped files, class balancing, row-level split dependence, coarse labels, zero imputation and no external evaluation. Firebase adds UID-scoped paths, server timestamps, batched aggregate writes and summary-only storage; mocks test these design boundaries.

The app requires Firebase configuration, while the CLI remains independent. Streamlit state survives reruns, not separate browser sessions. The dashboard fetches the latest 100 scans, although aggregate counters cover successful writes. Admin calls bypass Firestore rules; those rules were not deployed or emulator-tested, and no live multi-user, revocation, outage or concurrency scenario was tested. Existing reports also lack a complete experiment registry, and labels were not independently adjudicated. These limitations make the project a research prototype, not operational assurance.

### 6.6 Reflection and learning

The central lesson is that successful implementation and a high benchmark score do not by themselves justify deployment. The Admin SDK also creates a privileged trust boundary: verify identity and derive user paths on the server. If repeating the work, predefine grouped/external evaluation, test Firebase early with two accounts and failure scenarios, and log experiments without secrets or raw traffic. Add a personal reflection supported by dated evidence; the repository cannot supply the student's experience.

## 7. Legal, ethical, professional and social considerations

### 7.1 Data protection and privacy

Network traffic can contain personal or sensitive information. The preparation script removes source and destination IP addresses, flow identifiers, timestamps and a text field from model features. This reduces direct exposure in the prepared feature set but does not prove that the original archive is anonymous or that data-protection law does not apply. The Information Commissioner's Office guidance treats identifiability and the context of the information as central to determining whether data relates to an identifiable person (Information Commissioner's Office, n.d.). The original archive should be secured and used only for an approved purpose. For Firebase, the design deliberately sends only the authenticated UID, timestamp, aggregate BENIGN/MALICIOUS counts, model metadata and fractions; it does not upload the source CSV, feature rows or per-flow output. UIDs are still identifiers and should be treated as account-linked data. Firebase access, retention and project-region choices therefore remain relevant. `.env`, Streamlit secrets and service-account patterns are excluded from Git/container build context, but these safeguards do not replace secret-manager controls or careful deployment.

### 7.2 Ethics and responsible research

No participants are visible in the codebase, and the experiment appears to use existing labelled traffic data. This does not allow the writer to decide that ethics approval was unnecessary. The University requires the project to follow its ethics process, and the status is absent from the repository. Insert the correct documented determination and supporting evidence. Do not collect new traffic, obtain participant data or extend the project to a new dataset requiring review without prior approval.

### 7.3 Security, misuse and professional conduct

The artefact is intended for defensive research and classification, not attack generation or evasion. It performs no packet capture, mitigation or autonomous network action. The Streamlit interface now requires Firebase Authentication; prediction history and the monitoring dashboard are available only to an authenticated session. Email/password requests use Firebase Authentication REST endpoints. Before any privileged Firestore operation, the Admin SDK verifies the ID token with revocation checking, and code derives the UID-scoped path from that verified token. Firestore rules permit a signed-in user to read only their own user/history documents and deny client writes. Because Admin SDK calls bypass those rules, a compromised server credential or a code defect in UID verification remains a material risk. Private Admin credentials are never hard-coded; environment variables, `.env` (ignored by Git) or Streamlit secrets configure them. The Web API key is not a private key, but should be appropriately restricted. Tokens are held in server-side Streamlit session state and cleared on logout; this prototype does not implement browser-persistent storage, MFA, rate limiting beyond Firebase defaults, or an independent revocation monitor. Joblib/pickle files remain trusted-source-only because deserialization can execute code.

The NIST AI Risk Management Framework emphasizes validity, reliability, security, resilience, transparency, privacy and management of harmful bias (Tabassi, 2023). Applied here, this means documenting intended use, communicating uncertainty and measuring errors under relevant conditions. A further deployment review should test rules and server identity boundaries, secret rotation, backups, access logging, retention, account recovery, rate limits and incident response. Bias can arise because benchmark networks and traffic differ from deployment environments. Human review and clear accountability remain necessary; Firebase persistence records decisions but does not make them correct.

### 7.4 Intellectual property and licensing

The repository includes a software licence, but the licence and provenance of the source archive are separate questions. The final report should identify the software licence, the dataset's official terms, any attribution obligations and whether the archive can legally be redistributed. Do not assume that a public download is in the public domain. Include citations for the dataset and any borrowed code or figures. The project report should contain original analysis and appropriately attributed paraphrases, not uncredited copied text.

### 7.5 Social and environmental impact

A false negative can delay detection of disruptive traffic; a false positive can waste analyst time, interrupt legitimate activity or cause a service provider to block innocent users. The current batch prototype does not act automatically, which limits immediate operational harm. Any future deployment should use a defined threshold, human review, testing on the affected environment and a rollback mechanism. Bounded sampling and classical models keep the experiment relatively modest in compute compared with large deep-learning approaches, but no energy measurement is recorded. Avoid claims of environmental efficiency beyond the practical observation that the preparation pipeline bounds records read per member.

## 8. Conclusion and recommendations

This project produced a modular artefact for bounded data preparation, supervised learning, held-out evaluation, batch prediction and Firebase-integrated security monitoring. The manifest records 14,684 training and 3,672 test rows, 81 numeric features, balanced classes, 13 included source members and five skipped members. The CLI and Python ML components remain responsible for model training and predictions; Firebase adds email/password authentication, token refresh, per-user summary persistence and dashboard retrieval.

The fresh benchmark recorded 0.999455 accuracy for the Decision Tree and Random Forest, 0.606481 for Logistic Regression and 0.563998 for Gaussian Naive Bayes on the balanced holdout. These figures support a narrow within-sample comparison only. Eight offline Firebase unit tests passed, and no live Firebase account creation, cloud write, deployed-rule check or two-user isolation test is claimed. Thus, the overall aim was achieved as a research prototype and component-tested integration, not as a validated cloud service or deployable detector. RQ1 remains bounded by unknown generalization; RQ3 is supported by implementation and mocks but requires live integration tests.

The contribution is an inspectable ML workflow joined to a data-minimizing, user-scoped monitoring design. Key limitations include bounded prefix sampling, skipped archive members, label collapse, random row-level splitting, lack of external ML testing, no live Firebase validation, and session persistence limited to the active Streamlit session. Ethics approval, source licensing and personal project-management evidence still require confirmation before submission.

Recommendations follow directly from these limitations:

1. Verify and cite the exact data source, version, licence, label semantics and permitted use; retain the manifest and a checksum for the source archive.
2. Add group-aware evaluation that holds out source CSVs or attack families and temporal testing that separates collection periods. Report these alongside, not instead of, the existing baseline.
3. Validate on an independent dataset or an approved, representative local dataset with compatible features. Do not claim generalization until measured.
4. Audit duplicates, feature distributions by source member, label-feature associations and potential collection artefacts; investigate the exceptional tree performance without presuming its cause.
5. Add confusion matrices, balanced accuracy, per-class precision/recall/F1, PR-AUC, ROC-AUC where appropriate, calibration and threshold/cost analysis. Report class prevalence and uncertainty intervals.
6. Use nested cross-validation or a separate validation set when comparing tuned models; preserve a final test set untouched by feature/model selection.
7. Improve experiment logging and automated tests, pin the full runtime environment, and record commands, versions, parameters and artifact hashes.
8. Before deployment, run live Firebase integration tests with at least two test accounts and a Firebase Emulator or isolated project; deploy and test rules; exercise revoked/expired tokens, cloud outages and concurrent writes; and review secret rotation, account recovery, retention, access logging and backups.
9. If progressing toward operational detection, add flow extraction and security controls as separate, reviewed components; test latency, throughput, drift, privacy and human oversight before use.

The final conclusion is that the artefact is a useful academic prototype and the saved results are strong within the current test split, but the evidence does not justify operational claims. That distinction is the most important result of the project.

## References

The peer-reviewed academic studies and framework report cited here were published from 2021 through 2024. Firebase, Google Cloud and ICO pages are undated living technical guidance; APA 7 uses retrieval dates for these changeable sources. They are not presented as recent peer-reviewed studies.

Ahmad, Z., Khan, A. S., Wai Shiang, C., Abdullah, J., & Ahmad, F. (2021). Network intrusion detection system: A systematic study of machine learning and deep learning approaches. *Transactions on Emerging Telecommunications Technologies, 32*(1), Article e4150. https://doi.org/10.1002/ett.4150

Catillo, M., Del Vecchio, A., Pecchia, A., & Villano, U. (2022). Transferability of machine learning models learned from public intrusion detection datasets: The CICIDS2017 case study. *Software Quality Journal, 30*(4), 955–981. https://doi.org/10.1007/s11219-022-09587-0

D'hooge, L., Verkerken, M., Wauters, T., De Turck, F., & Volckaert, B. (2023). Investigating generalized performance of data-constrained supervised machine learning models on novel, related samples in intrusion detection. *Sensors, 23*(4), Article 1846. https://doi.org/10.3390/s23041846

Flood, R., Engelen, G., Aspinall, D., & Desmet, L. (2024). Bad design smells in benchmark NIDS datasets. In *2024 IEEE European Symposium on Security and Privacy (EuroS&P)* (pp. 658–675). IEEE. https://doi.org/10.1109/EuroSP60621.2024.00042

Google. (n.d.-a). *Firebase Authentication REST API*. Firebase. Retrieved December 4, 2026, from https://firebase.google.com/docs/reference/rest/auth

Google. (n.d.-b). *Get started with Cloud Firestore Security Rules*. Firebase. Retrieved December 4, 2026, from https://firebase.google.com/docs/firestore/security/get-started

Google. (n.d.-c). *Verify Firebase ID tokens*. Firebase. Retrieved December 4, 2026, from https://firebase.google.com/docs/auth/admin/verify-id-tokens

Google Cloud. (n.d.). *Firestore client libraries*. Retrieved December 4, 2026, from https://cloud.google.com/firestore/docs/reference/libraries

Information Commissioner's Office. (n.d.). *What is personal information? A guide*. Retrieved December 4, 2026, from https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/personal-information-what-is-it/what-is-personal-information-a-guide/

Mittal, M., Kumar, K., & Behal, S. (2023). Deep learning approaches for detecting DDoS attacks: A systematic review. *Soft Computing, 27*, 13039–13075. https://doi.org/10.1007/s00500-021-06608-1

Sarhan, M., Layeghy, S., & Portmann, M. (2022). Evaluating standard feature sets towards increased generalisability and explainability of ML-based network intrusion detection. *Big Data Research, 30*, Article 100359. https://doi.org/10.1016/j.bdr.2022.100359

Tabassi, E. (2023). *Artificial intelligence risk management framework (AI RMF 1.0)* (NIST AI 100-1). National Institute of Standards and Technology. https://doi.org/10.6028/NIST.AI.100-1

Verkerken, M., D'hooge, L., Wauters, T., Volckaert, B., & De Turck, F. (2022). Towards model generalization for intrusion detection: Unsupervised machine learning techniques. *Journal of Network and Systems Management, 30*(1), Article 12. https://doi.org/10.1007/s10922-021-09615-7

## Appendices to complete before submission

- **Appendix A:** Ethics application/approval or recorded determination, with University reference.
- **Appendix B:** Original proposal and SMART objective approval.
- **Appendix C:** Actual Gantt chart, milestone log, risk register and supervisor review evidence.
- **Appendix D:** Reproducible experiment table with commands, exact package versions, model settings, split and complete reports.
- **Appendix E:** Test evidence: eight offline test results, compilation output, CLI help and Streamlit AppTest output; clearly distinguish mocked checks from live Firebase tests.
- **Appendix F:** Dataset provenance, official download/source details, licence/terms and archive checksum.
- **Appendix G:** Figures 1–5 provide generated dataset, architecture and evaluation visuals. Add genuine interface screenshots of login, prediction and dashboard states if available; remove credentials, UIDs and sensitive traffic before inclusion.
- **Appendix H:** Firebase Console configuration evidence, deployed Firestore rules, redacted environment-variable names (never values), and results of a two-account end-to-end isolation test once completed.
