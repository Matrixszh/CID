# Machine-Learning Classification of Malicious Network Flows with Firebase-Integrated Security Monitoring

**Project report draft — adapt and verify before submission**

**Student:** [Insert name and student number]  
**Course/module:** [Insert course and module]  
**Supervisor:** [Insert supervisor]  
**Submission date:** [Insert date]  
**Ethics reference/status:** [Insert the University's recorded decision and reference]

> **Academic and evidence note.** This draft is based on the code, prepared-data manifest, evaluation reports and offline Firebase tests in the project repository. It is not evidence of your personal planning, learning, approval status or work chronology. Replace bracketed prompts with accurate information, check word count against the module's rules, verify dataset citations/licences, and add your own project records. Live Firebase behavior has not been tested. Do not submit this draft unchanged.

## Abstract

This project develops a supervised-learning workflow for classifying labelled network-flow records as BENIGN or MALICIOUS and extends its Streamlit interface with Firebase Authentication and Cloud Firestore-based security monitoring. The Python ML pipeline remains responsible for preparation, feature engineering, training, evaluation and predictions. Firebase provides email/password registration and login, session refresh, user-scoped persistence of compact scan summaries, and a dashboard for historical statistics. Uploaded flows and flow-level predictions are not sent to Firestore.

The bounded data preparation uses a fixed seed and produces a recorded sample of 14,684 training records and 3,672 test records with 81 numeric features. Saved reports show 0.9995 test accuracy for both the decision tree and random forest, compared with 0.6065 for logistic regression and 0.5640 for Gaussian Naive Bayes. These are within-sample results only: prefix-limited sampling, excluded archive members, class balancing, and a random row-level split do not establish real-world performance.

Seven offline tests cover authentication input/response handling, safe invalid-login messages, verified-UID Firestore scoping, summary validation and dashboard retrieval. Streamlit startup, Python compilation and CLI help were also checked. These tests use mocks or run without Firebase configuration; live Firebase registration, Firestore persistence, deployed security rules and end-to-end user isolation have not been verified. The project is therefore a research prototype, not an operational detector. Its contribution is a modular ML workflow with a cloud-backed, privacy-conscious monitoring extension and a critical account of evaluation and integration limits.

**Keywords:** network intrusion detection; DDoS; supervised learning; network flows; CIC-DDoS2019; generalization; reproducibility

## 1. Introduction and problem definition

### 1.1 Context and problem

Distributed denial-of-service (DDoS) activity can disrupt network and service availability by consuming communication, processing or application resources. Network intrusion-detection research has consequently explored supervised classification of flow records: an observation represents a network flow through summary statistics such as duration, packet counts, packet lengths, inter-arrival times, protocol and TCP flag counts. Such features are less information-rich than packet payloads, but can be more practical to process and can avoid the need to retain payload content. The Canadian Institute for Cybersecurity's CIC-DDoS2019 work presents a benchmark dataset and flow-feature approach for studying DDoS detection and attack families (Sharafaldin et al., 2019).

The central problem in this project is not whether a classifier can be fitted to a tabular dataset. It is whether a small, reproducible software artefact can prepare labelled network-flow data, train several established classifiers, report their performance on a held-out subset, and make the limitations of that performance visible. A classifier with high test accuracy may still fail in another network or on later traffic. Benchmark records may share collection conditions, software, attack generators and feature-extraction artefacts across training and test splits. A random split can therefore estimate performance on records drawn from a similar distribution without estimating performance on a new network, attack family or time period.

The repository implements an end-to-end research and demonstration workflow rather than a live defensive system. It does not capture packets, extract flow records from a live interface, block traffic, or operate as a real-time network monitor. It accepts labelled prepared data for training and an unlabeled CSV or ZIP for batch predictions. This boundary is important: a classification output is a model estimate, not a confirmed security incident.

### 1.2 Aim

The aim is to design, implement and critically evaluate a reproducible network-flow classification prototype that compares selected supervised classifiers and integrates Firebase Authentication and user-scoped Firestore prediction monitoring into the existing Streamlit application without changing the ML algorithms or data preparation.

### 1.3 Research question

**RQ1:** How effectively can a reproducible supervised-learning pipeline distinguish BENIGN from MALICIOUS network-flow records in a bounded, balanced sample derived from the supplied archive, and what limits the interpretation of its held-out results?

**RQ2:** How do the recorded results for Gaussian Naive Bayes, logistic regression, a decision tree and a random forest compare under the repository's current split and evaluation procedure?

**RQ3:** How can Firebase Authentication and Firestore be integrated to provide user-scoped prediction history and monitoring while keeping raw network-flow data out of cloud storage, and what verification evidence supports that integration?

These questions are deliberately limited to the available evidence. They do not ask whether the model generalizes to live traffic, detects all DDoS variants, or outperforms operational security products. RQ3 is assessed through implementation and offline tests; live Firebase behaviour remains subject to external configuration and verification.

### 1.4 Objectives and success criteria

| Objective | Measurable success criterion | Evidence in the repository |
|---|---|---|
| O1. Create bounded, reproducible binary data preparation. | A fixed-seed process creates separate train/test files and a manifest identifying source, sampling parameters, features, included/skipped members and class counts. | `prepare_ml_data.py`; `data/ml-data_manifest.json`. Achieved for the recorded prepared data. |
| O2. Implement configurable model training. | The CLI supports four specified classifiers and the listed feature transformations, with optional randomized tuning and cross-validation. | `src/config.py`, `src/utils/feature_engineering.py`, `src/utils/model_training.py`, `src/cli.py`. Implemented. |
| O3. Evaluate the classifiers on held-out data. | Reports include test accuracy and per-class precision, recall and F1 for each reported run. | Four saved reports in `results/`. Achieved for the recorded experiments, but the experiment log is incomplete. |
| O4. Integrate authenticated prediction monitoring into the Streamlit artefact. | Users can register/log in, retain an active session, save compact prediction summaries, and retrieve user-scoped dashboard statistics/history; raw flow records are excluded from Firestore. | `app.py`, `src/firebase/`, `firestore.rules`, and offline tests. Implemented; live Firebase end-to-end verification remains outstanding. |
| O5. Verify the integration and preserve the existing ML workflow. | Automated tests cover registration/login response handling, invalid-login messaging, UID-scoped writes/reads, summary validation and exclusion of flow-level data; CLI and app startup checks complete. | `tests/test_firebase_integration.py`; compile, CLI and Streamlit AppTest runs. Offline checks passed; no live Firebase credentials or full model training run were used. |
| O6. Critically assess validity, privacy and limitations. | The report evaluates sampling, split, model metrics, generalization, authentication, data minimization and operational risks. | This report's analysis. External ML validation and live Firebase security testing remain outstanding. |

### 1.5 Intended contribution

The contribution is a modular ML artefact and documented baseline joined to a user-scoped Firebase monitoring extension. Its value is methodological and educational: it demonstrates an end-to-end flow-classification experiment, applies data minimization to cloud history, and surfaces why benchmark accuracy is not equivalent to general detection capability. It does not claim a new learning algorithm or a production-ready detector.

## 2. Literature review and theoretical framework

### 2.1 Flow-based detection and benchmark datasets

Supervised network intrusion detection treats labelled traffic records as examples from which a decision boundary can be learned. In binary classification, the model predicts one of two labels, here BENIGN and MALICIOUS. Flow statistics can represent behaviours such as packet-rate or duration differences. Their relevance is conditional, however: a feature can correlate with a label in one collection environment without capturing a stable property of malicious behaviour. In a benchmark, traffic may have been generated in a controlled topology with a restricted set of benign activities and attack tools. A model can exploit properties of that collection process as easily as properties that recur in operational networks.

Sharafaldin et al. (2019) describe CIC-DDoS2019 as a dataset created to support DDoS detection and family classification using flow features. This makes it relevant to a project using flow-level features and attack-labelled CSV members. The source archive in this repository is named `ml-data.zip`, not by a formal dataset citation. Its manifest lists members such as `DrDoS_DNS.csv`, `Syn.csv`, `Portmap.csv` and `UDPLag.csv`, which are consistent with CIC-DDoS2019 naming. Nevertheless, the repository manifest alone does not establish provenance, version, licence or exact relationship to the official release. This report therefore treats the connection as probable but requires the student to verify the archive documentation and cite the actual source used.

A benchmark provides a common experimental substrate, but cannot be assumed to represent every deployment. Mittal, Kumar and Behal's systematic review of deep-learning approaches to DDoS detection reports diversity in datasets, preprocessing, evaluation and metrics across the literature (2022). Such diversity makes headline accuracy comparisons difficult: differences can arise from the data split, label mapping or class definition rather than the learning method. A more defensible comparison fixes the dataset and split, reports multiple class-sensitive metrics, and explains what population the test set represents.

### 2.2 Generalization and the meaning of high accuracy

Generalization is the ability to perform on data beyond the observations used for fitting and model selection. A conventional random holdout provides evidence about samples drawn from approximately the same source distribution, assuming observations are independent and identically distributed. Network flows violate this assumption when records are grouped by capture day, host, attack tool, source CSV or time window. A random record-level split may put highly related flows in both training and test data. That does not automatically mean there is direct target leakage, but it can make the test set easier than a genuinely independent future sample.

Recent research directly challenges the inference from within-dataset score to deployment performance. D'hooge et al. (2023) train and evaluate models across several related intrusion-detection datasets and find that strong results on a dataset do not reliably transfer to another. Their finding is particularly important for interpreting a score near 100%: it can be a true description of the selected test records and still provide weak evidence for other networks. Verkerken et al. (2021) similarly investigate generalization and find substantial drops in inter-dataset evaluation. These studies motivate a conservative interpretation of this project's results and an external validation objective for future work.

Flood et al. (2024) examine design weaknesses in benchmark NIDS datasets and identify data-design patterns that can create experimental bias. Their work supports auditing how labels, collection scenarios, records and feature extraction interact, rather than regarding benchmark labels as an unquestionable ground truth. In this project, the very high tree-based test results, particularly when compared with much lower linear and Gaussian Naive Bayes scores, warrant investigation rather than celebration alone. Possible explanations include genuine nonlinear separability, collection-source cues, correlations among related records, or other dataset properties. The existing reports cannot distinguish these explanations. It would be incorrect to assert that leakage has been proven; it would be equally unjustified to interpret the 0.9995 accuracy as proof of operational reliability.

### 2.3 Algorithms and transformations

The artefact uses four conventional supervised classifiers. Gaussian Naive Bayes assumes conditional independence of features within a class and models continuous features with class-conditional Gaussian distributions. Its simplicity makes it a useful baseline, but correlated flow attributes and non-Gaussian distributions can undermine its assumptions. Logistic regression estimates a linear decision boundary in the input representation. It is interpretable relative to more complex alternatives, but a raw linear model may not capture nonlinear interactions without transformations. Decision trees recursively partition feature space and can represent nonlinear rules, but can overfit if not constrained. Random forests aggregate randomized decision trees, often reducing variance relative to a single tree, although they can be less transparent and still learn dataset-specific shortcuts.

The project offers standard scaling, min-max scaling, principal-component analysis (PCA), degree-two polynomial expansion and SelectKBest using ANOVA F-scores. Scaling is especially relevant to distance- or regularization-sensitive methods; tree splits are generally less sensitive to monotonic scaling. PCA compresses correlated features but its five components are less directly interpretable than original flow features. Polynomial expansion can represent pairwise and higher-order interactions at the cost of increased dimensionality. Selecting five features reduces dimensionality but risks discarding signals and can affect stability. Transformations are placed inside a scikit-learn pipeline, so fitting and transforming can be performed consistently; this is a sound design pattern for model selection (Pedregosa et al., 2011; scikit-learn, n.d.). The repository results reviewed here do not provide a controlled comparison across every classifier-transformation pair, so no general claim about which transformation is best is supported.

### 2.4 Evaluation framework

Accuracy is the proportion of correct predictions, but it can conceal asymmetric error costs and poor minority-class detection. Precision asks what proportion of predicted positives are correct; recall asks what proportion of actual positives are detected; F1 is their harmonic mean. For a security classifier, false negatives may allow malicious activity to pass unnoticed, while false positives can create alert fatigue or trigger costly investigation. The appropriate balance depends on the deployment context. The repository's classification reports provide precision, recall and F1 for both labels, which is more informative than accuracy alone. The balanced test sample means these scores do not estimate predictive values under a naturally imbalanced deployment prevalence. A decision threshold, calibration and operational cost analysis would be needed for an operational alerting policy.

The theoretical framing combines supervised pattern recognition with a dataset-validity and generalization perspective. The central expectation is not that a model's score alone establishes quality, but that evidence must be interpreted against data construction, split independence, error types and intended use. This perspective informs both the cautious interpretation below and the recommendation for grouped, temporal and cross-dataset testing.

## 3. Research design and methodology

### 3.1 Design

This is an experimental technical-development project. It develops a software artefact and uses a quantitative comparative experiment on existing labelled data. No participants were recruited, and the repository does not record a primary-data collection activity. The experimental unit is a network-flow row represented by 81 numeric features and a binary target. The data source is treated as secondary data supplied in an archive; its provenance and use terms must be verified before final submission.

A supervised binary-classification design is appropriate to RQ1 and RQ2 because the target labels already exist and the intended artefact predicts one of two categories. A fixed holdout makes runs comparable and reserves records that are not used for the final estimator fit. A stratified split preserves the class proportion in both partitions. However, the random split is not grouped by source file, day, host or capture session. It is suitable as an initial within-sample baseline, not a strong test of temporal or cross-environment generalization.

RQ3 is addressed through design and software verification rather than a human-participant study. Firebase Authentication uses the email/password Identity Toolkit REST endpoints (Firebase, n.d.-a); Firebase Admin verifies ID tokens before Firestore operations (Firebase, n.d.-b). The server derives the Firestore path from the verified UID. Offline unit tests use mocked Firebase responses and Firestore objects to test these boundaries. They are useful component tests but cannot substitute for testing with a configured Firebase project, deployed rules or multiple real accounts.

### 3.2 Data preparation procedure

`prepare_ml_data.py` reads `data/ml-data.zip` without extracting the entire archive. The script inspects CSV members, checks for valid ZIP local headers and skips unreadable or malformed members with a recorded reason. It reads at most the first 100,000 rows from each readable member. Headers are stripped of surrounding whitespace; the target is located case-insensitively; empty labels are excluded. The label BENIGN remains BENIGN, while every other non-empty label is converted to MALICIOUS. This yields a binary task but removes the original attack-family distinctions.

The preprocessing drops fields identified in the script as identifiers or text, including flow ID, source and destination IP, timestamp, row index, and the HTTP-like field names. Remaining feature columns are cast to numeric, with invalid parses and infinite values replaced with zero. For each readable CSV member, the script samples up to 2,500 examples from each class using a seed derived from the fixed global seed and member index. It then combines member samples, limits both classes to the smaller class count (up to 15,000 per class), shuffles, and applies an 80:20 stratified split using seed 42. Compressed training and test CSVs and a JSON manifest are written. The original archive is left unchanged.

The manifest records 13 included members and five skipped members with invalid ZIP headers. The prepared data contains 14,684 training records and 3,672 test records, each split evenly between the two classes, with 81 numeric features. This is a sample from the readable prefixes of the archive, not a scan of all source records. Because sampling begins with each CSV's first 100,000 rows, it may reflect ordering in the source files. The reproducible random seed does not remove this possible selection bias.

### 3.3 Model and evaluation procedure

The code exposes Gaussian Naive Bayes, Decision Tree, Logistic Regression and Random Forest. The configuration contains specific parameter distributions for randomized search. `RandomizedSearchCV` samples up to ten parameter combinations with three-fold cross-validation, accuracy scoring and seed 42 when tuning is requested. Optional cross-validation in the evaluation function uses five folds on the training data. The saved model is a fitted scikit-learn pipeline containing the optional transformation and classifier.

The recorded reports examined for this draft cover no feature transformation and no hyperparameter tuning. Each report contains training and test sizes, test accuracy and a per-class classification report. The supplied test split has 3,672 records. The result files do not consistently capture all execution settings, software versions, exact invocation, date, run identifier or cross-validation outcomes. Consequently, the reports are evidence of saved experiments, but the repository does not yet provide a complete experiment log sufficient for exact forensic reproduction of each run.

### 3.4 Reliability, validity and limitations of method

Reliability is supported by deterministic seeds in sampling, splitting and model constructors, plus a manifest of the data preparation choices. The modular code and compressed prepared datasets support repeatable runs. Reliability remains incomplete because dependencies are not all pinned to exact versions (`streamlit` and `altair` are range-constrained), there is no complete experiment registry, and five source members are not included in the prepared sample.

Internal validity is strengthened by holding out a test split and fitting transformations within a pipeline. It is weakened by the possibility that flows from the same source member or collection context appear in both partitions. Hyperparameter search is conducted on training data, but if the optional five-fold score is computed after hyperparameters have been selected using all training records, that score is not an independent estimate of the tuning procedure's generalization: tuning has already used those records. Nested cross-validation or a separate validation split would provide a less biased estimate. This does not alter the held-out test score if the test set remained untouched, but the reports available do not document every run sufficiently to verify this distinction.

Construct validity is limited by merging all non-benign labels into a single malicious class. The binary task does not evaluate attack-family recognition or distinguish attack severities. Dropping addresses and timestamps is a privacy-conscious feature decision and may reduce memorization of direct identifiers, but it also removes information that might be useful in some detection settings. Replacing invalid and missing feature values with zero is reproducible yet can conflate a missing measurement with a real zero and may create a meaningful artificial pattern. External validity is low because the sample comes from one archive and does not include an independent network or live deployment. These limitations are discussed as constraints rather than hidden by the high accuracy.

### 3.5 Ethics approval status

The archive and repository do not contain a Coventry University ethics application, approval letter, exemption determination or reference. Therefore, the ethics status cannot be established from this project evidence. **Before submission, insert the exact status recorded by the University's process and attach or reference the appropriate evidence. Do not state that the project was approved or exempt unless this is documented.** The use of secondary data does not by itself determine institutional ethics requirements. The student must follow the supervisor and University process, verify the dataset's licence and terms, and avoid using any data beyond the approved scope.

## 4. Artefact design and development

### 4.1 Requirements and architecture

The functional requirements were to (1) create consistent train/test input files from a large archive within bounded resource limits; (2) allow the user to select an algorithm and feature transformation; (3) optionally tune model parameters and calculate cross-validation; (4) generate evaluation reports and save fitted models; (5) preserve the CLI and Streamlit training/inference workflows; (6) authenticate Streamlit users and retain a session during navigation; and (7) store and retrieve compact, per-user prediction summaries for a security dashboard. Non-functional requirements included reproducibility, modularity, local ML execution, data minimization, owner isolation and protection of credentials and the original archive.

The implementation separates preparation, configuration, training, evaluation and user interfaces. `prepare_ml_data.py` performs archive processing. `src/config.py` defines models and transformation names. `src/utils/feature_engineering.py` maps names to scikit-learn transformers. `src/utils/model_training.py` builds a pipeline and optional randomized search. `src/utils/evaluation.py` predicts on held-out data, calculates metrics and saves a model/report. `src/main.py` coordinates the CLI workflow. `app.py` provides Streamlit data exploration, training/evaluation, batch inference, authentication and dashboard screens. The new `src/firebase/firebase_config.py` loads environment/Streamlit secrets and initializes Firebase Admin lazily; `authentication.py` handles email/password REST requests, token refresh and server verification; `prediction_history.py` validates and stores summaries and returns dashboard data. `firestore.rules` restricts client reads to the signed-in user's path and denies direct client writes. `requirements.txt` adds Firebase Admin, Requests and python-dotenv; `.env.example` and `FIREBASE_SETUP.md` describe configuration without including credentials. This keeps Firebase concerns separate from the ML estimator and CLI.

### 4.2 Data-preparation decisions

The source archive reportedly expands to approximately 31 GB. Reading a bounded prefix of each CSV is a practical response to local resource limits and makes the prototype runnable without a full extraction. Checking ZIP signatures and recording skipped members makes failure visible rather than silently treating the archive as complete. The manifest records source member names, feature names, label mapping, row counts, sampling limits and seed, improving transparency.

The trade-off is that bounded sampling is not statistically equivalent to sampling across the entire archive. Prefix selection can omit later operating conditions and distributions; skipping five members means attack classes or capture patterns associated with those files may be absent. Per-file balancing followed by global balancing also changes class prevalence and can underrepresent variation within larger classes. Mapping all non-BENIGN values to MALICIOUS simplifies the target and reduces the task to binary detection, but it discards attack-family labels. These decisions support a bounded prototype, but their consequences limit claims.

### 4.3 Model pipeline and interface

Using a scikit-learn `Pipeline` to chain an optional transformer and classifier is appropriate because it binds transformations to the estimator and supports joint parameter selection. Candidate transformations include scaling, PCA, polynomial expansion and univariate selection. Four algorithms provide a baseline spread across probabilistic, linear and tree-based methods. The implementation is extensible, but it does not include threshold optimization, class weighting, probability calibration or interpretability analysis such as SHAP. Those are not required to demonstrate the current pipeline, but would be important follow-up work.

The CLI allows repeatable parameterized execution. The Streamlit interface retains its charts for class balance, feature distributions, correlations, confusion matrices and supported model importance, and its upload-based batch inference. A new account registration/login view stores ID and refresh tokens in server-side Streamlit session state; refresh-token exchange renews the ID token during an active session, while logout clears that session. This survives ordinary Streamlit reruns/navigation, not a separate browser session. Users must configure Firebase before accessing the app. Existing model prediction remains in Python and still requires matching model feature columns; successful predictions save one compact summary containing UID, server timestamp, flow counts, aggregate class, model/algorithm names and proportions. No raw CSV or per-flow features/predictions are written to Firestore. The current model is binary, so attack category is unavailable and stored as null.

Firestore writes use a batch to add the history document and increment aggregate counters under `users/{verified_uid}`. Dashboard retrieval verifies the ID token again, reads those counters and the latest 100 history summaries, then renders scan/flow totals, benign/malicious totals, class breakdown, trend and recent scans. A refresh control triggers a new retrieval, while an account with no scans receives zero-valued metrics and a meaningful empty-state message. The app uses the Firebase Admin SDK, which bypasses Firestore security rules; therefore, server code validates the token with revocation checking and constructs every path from the verified UID instead of trusting a submitted user ID (Firebase, n.d.-b). The repository rules deny direct client writes and restrict client reads to the matching UID, following Firebase's authenticated user-path model (Firebase, n.d.-c). These controls are complementary, not a claim that Admin SDK traffic is ruled by Firestore rules. Cloud failures display a safe warning; they do not discard the already generated local predictions/download. The detail guide correctly states that the system is not a real-time monitor.

### 4.4 Testing and verification

The repository includes seven offline unit tests in `tests/test_firebase_integration.py`. They check email/password validation, mocked registration and login responses, safe invalid-credential messaging, count validation, a Firestore summary write using a mocked Admin SDK, omission of flow-level data, and dashboard retrieval through the UID returned by mocked token verification. These tests passed with `python -m unittest discover -s tests -v`. `python -m compileall -q app.py src tests` also completed successfully. A Streamlit `AppTest` run raised no exceptions with Firebase unconfigured and displayed the expected configuration error; this verifies startup and the fail-closed login gate, not live authentication. `python -m src.cli --help` still returns the original command options, and `git diff --check` reported no whitespace errors.

These are component and startup checks only. No live Firebase project, account, Firestore database or deployed rules were configured, so registration/login against Firebase, ID-token revocation handling, real Firestore persistence, multi-user isolation under actual credentials and outage behaviour after login remain unverified. The full ML training workflow was not rerun, avoiding changes to existing models and reports; it was also not altered by the integration. A final project submission should attach exact test outputs and, after Firebase configuration, add a controlled end-to-end test using two test accounts and non-sensitive sample data. It should also execute ML prediction and training regression checks if the assessment environment permits.

### 4.5 Development challenges and changes

A central technical constraint is the archive's size and damaged ZIP members. The bounded, member-by-member preparation and manifest preserve the original source and make excluded records visible. The Firebase work introduced separate configuration and service modules rather than changing model training or evaluation. Credentials are read from environment variables or Streamlit secrets; the Admin SDK initializes lazily and errors shown to users avoid returning credential contents. The application supports local predictions when the Firestore save fails, but the dashboard requires a valid signed-in session and working cloud configuration. Another challenge remains interpretation of near-perfect benchmark scores: the random split is not designed to establish real-world generalization.

The repository does not include a dated change log or development diary from which to reconstruct all design decisions, delays or personal learning. Add a truthful account of how the Firebase scope affected your own project plan and testing, using dated evidence where available. Do not infer personal events from model-file timestamps alone.

## 5. Project management

### 5.1 Planning and monitoring

The repository does not include an approved project schedule, milestone log, risk register, meeting notes or progress reviews. A final report must not present a retrospective invented timeline as fact. The following table is a planning/evidence template: replace the planned dates and actual status with your own approved plan and records.

| Phase / milestone | Planned date | Actual date | Evidence / variance |
|---|---|---|---|
| Agree project scope, aim, questions and ethics route | [Insert] | [Insert] | [Proposal, supervisor approval, ethics record] |
| Review literature and confirm dataset provenance | [Insert] | [Insert] | [Reference manager, annotated literature matrix] |
| Inspect archive and prepare bounded dataset | [Insert] | [Insert] | `prepare_ml_data.py`, manifest, preparation logs |
| Implement/verify classifiers and interfaces | [Insert] | [Insert] | Git history, test records, screenshots |
| Integrate Firebase auth/history and verify security boundaries | [Insert] | [Insert] | Firebase setup, rules, offline tests and live-test record |
| Run controlled comparisons and preserve outputs | [Insert] | [Insert] | Commands, reports, versions, experiment log |
| Analyse findings and limitations | [Insert] | [Insert] | Results table, supervisor feedback |
| Draft, revise and proofread report | [Insert] | [Insert] | Draft history and feedback |

A suitable risk register for the project should include at least: archive corruption or incomplete extraction; limited compute/storage; class-label and provenance uncertainty; leakage or overly optimistic evaluation; dependency/version incompatibility; Firebase credential exposure; unauthorized cross-user access; cloud outage or cost; loss of results; and insufficient time for independent validation. The repository demonstrates bounded processing, an immutable source archive, reproducible seeds, manifest logging, secret-file ignore rules, verified-UID paths and a summary-only data design. It does not establish whether risks were formally reviewed or how time and resources were monitored. Add the actual risk register and any real Firebase configuration review evidence.

### 5.2 Critical assessment

The development process appears modular and resource-aware, and saved outputs support repeatable inspection. Nevertheless, project management cannot be evaluated fully without the baseline plan and actual progress record. The main management lesson evidenced by the artefact is that a technically successful model run can consume attention while unresolved data-provenance and evaluation questions remain. A stronger plan would reserve explicit time for data audit, external validation design, report interpretation and ethics documentation rather than treating them as tasks after implementation. Any final judgement on schedule adherence, delays and learning must be supplied by the student from contemporaneous records.

## 6. Results, evaluation and discussion

### 6.1 Recorded results

The following values are transcribed from saved repository reports. All use the recorded 14,684-row training set and 3,672-row balanced test set, no feature transformation and no hyperparameter tuning in the reports reviewed.

| Classifier | Accuracy | BENIGN precision | BENIGN recall | BENIGN F1 | MALICIOUS precision | MALICIOUS recall | MALICIOUS F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 0.9995 | 0.9989 | 1.0000 | 0.9995 | 1.0000 | 0.9989 | 0.9995 |
| Random Forest | 0.9995 | 0.9989 | 1.0000 | 0.9995 | 1.0000 | 0.9989 | 0.9995 |
| Logistic Regression | 0.6065 | 0.7370 | 0.3312 | 0.4570 | 0.5687 | 0.8818 | 0.6914 |
| Gaussian Naive Bayes | 0.5640 | 0.7752 | 0.1803 | 0.2925 | 0.5362 | 0.9477 | 0.6849 |

For the decision tree and random forest reports, the displayed class metrics imply one BENIGN record predicted as MALICIOUS and one MALICIOUS record predicted as BENIGN among 1,836 examples of each class. The near-perfect summary is therefore a very low observed error on this holdout, not a confidence interval or an estimate of performance on an independent network. Logistic regression and Gaussian Naive Bayes show substantially lower accuracy, and particularly low BENIGN recall. This indicates that, in the recorded runs, the linear and Gaussian assumptions did not model the current feature/label boundary as effectively as the tree-based estimators.

### 6.2 Interpretation against objectives and research questions

O1 is achieved for the prepared artefact: a deterministic bounded procedure and manifest are present, with explicit class counts and member decisions. Its limitation is that repeatability does not imply representativeness; first-prefix sampling and five skipped members remain material caveats.

O2 is achieved at implementation level: four model families and multiple transformations are configured, with optional tuning and cross-validation. The evidence here does not show a complete factorial experiment. It therefore does not establish the best transformation or tuned model.

O3 is achieved for the four saved no-transformation reports. Tree-based models tie for the highest recorded accuracy at 0.9995. RQ2 is answered within that narrow condition: decision tree and random forest perform almost identically in the stored reports, and both exceed the two baseline alternatives. This comparison is not sufficient to assert a general algorithm ranking because results across different transformations, seeds or independent datasets are not presented.

O4 is achieved at implementation level: the app adds registration/login, an active-session refresh mechanism, logout, Firestore prediction summaries and a per-user dashboard while retaining the existing local model workflow. Summaries are aggregated and raw flows are not sent to Firestore. However, actual cloud behavior has not been verified against a configured Firebase project, so this is implementation evidence rather than a validated deployment claim.

O5 is partially achieved. Seven offline tests passed, compilation completed, the Streamlit app started without runtime exceptions in AppTest, and CLI help remained available. These checks test local code paths and mocks; they do not establish live Firebase authentication or rule behavior. O6 is partially achieved through analysis of sampling, split, generalization and security risks, but there is no independent grouped, temporal or cross-dataset ML result. RQ1 therefore remains qualified: tree models distinguish the selected holdout extremely well, but performance on a genuinely novel distribution is unknown. RQ3 is answered at design/component-test level: a verified Firebase UID scopes each Firestore path and only summary counts are stored, but production security and service availability await live integration tests.

### 6.3 Why the tree scores require scrutiny

A random stratified split distributes records from the pooled sample into train and test sets. It maintains class proportions but does not isolate source CSVs or collection days. The manifest identifies attack-family source files and sample counts, making source grouping a feasible future design. If a model learns stable flow patterns, high performance may reflect genuine signal. If it learns file-specific or collection-specific correlations, the same score may fail under a new source. The evidence currently cannot resolve which explanation dominates.

The contrast between 0.9995 for tree models and approximately 0.56–0.61 for Naive Bayes/logistic regression may indicate useful nonlinear interactions, but it also motivates checks for duplicates, source-specific feature distributions, near-deterministic features and label construction artefacts. Since all malicious source labels are collapsed, a file's capture context or feature range could become a proxy for the binary label. This is a hypothesis to test, not a finding established by the current data. Appropriate diagnostics include grouping test folds by CSV member, leave-one-attack-family-out experiments, date-based testing, duplicate detection, feature-label analysis and independent dataset validation.

### 6.4 Comparison with literature and practical meaning

The results are consistent with the general observation that tree ensembles can perform strongly on structured tabular data. However, direct comparisons with published accuracy figures are not methodologically sound unless data version, label mapping, sample construction, split and metrics align. Recent generalization studies caution that high within-dataset classification does not reliably transfer between intrusion-detection benchmarks (Verkerken et al., 2021; D'hooge et al., 2023). The project's findings reinforce that caution: the score supports a baseline claim only, and more general claims require new evidence.

The operational meaning also depends on class prevalence. The test set is exactly balanced by construction. If malicious flows are rare in a real network, even a model with high sensitivity and specificity can produce a large number of false alerts relative to true incidents. A deployment decision would require prevalence-sensitive precision estimates, a cost model for misses and false alarms, calibrated probabilities, a suitable alert threshold, and a human review process. The existing project reports do not provide those analyses, latency measurements beyond limited prediction timing in the CLI evaluator, or capacity/load tests.

### 6.5 Reliability, validity and limitations

The ML evaluation's main strengths are modular implementation, fixed seeds, an explicit manifest, a held-out set and per-class metrics. Its threats include limited source coverage, prefix sampling, dependence across train/test, balancing, coarse labels, zero imputation and no independent evaluation. The Firebase extension adds separation of concerns, verified UID-scoped paths, server timestamps, batched aggregate updates, summary-only storage and explicit secret handling. Unit tests demonstrate the intended scoping and data minimization with mocks.

Important limitations remain. The app requires Firebase configuration before any Streamlit workflow is available; the CLI remains independent. Streamlit session state persists across reruns, but is not durable across unrelated browser sessions. Dashboard history and trend charts query only the latest 100 scans, while aggregate counters represent all successful stored scans. Admin SDK calls bypass Firestore rules, so application-side token verification remains critical; the rules were not deployed or emulator-tested. Tests use mocked identity and Firestore services, not real accounts. No live Firebase outage, revoked-token or simultaneous-write scenario was exercised. The prediction report files also do not fully identify every model run. Finally, labels are not independently adjudicated. Hence the result is useful as a research baseline and evidence of component functionality, not operational assurance.

### 6.6 Reflection and learning

The most consequential learning from the results is the difference between successful implementation, successful benchmark classification and justified deployment. A high metric can be technically correct and scientifically insufficient at the same time. The Firebase extension also demonstrates that a server-side Admin SDK creates a different trust boundary from client-side rules: identity must be verified and the user path derived on the server. If repeating the project, the evaluation design should be fixed before fitting; Firebase should be tested early in a sandbox with two accounts, deployed rules and failure scenarios; and both ML experiments and cloud operations should be logged without credentials or raw traffic. Add a personal reflection about your own decisions and skills, supported by dated evidence rather than generic statements.

## 7. Legal, ethical, professional and social considerations

### 7.1 Data protection and privacy

Network traffic can contain personal or sensitive information. The preparation script removes source and destination IP addresses, flow identifiers, timestamps and a text field from model features. This reduces direct exposure in the prepared feature set but does not prove that the original archive is anonymous or that data-protection law does not apply. The Information Commissioner's Office notes that an IP address can be personal data where it relates to an identifiable individual (ICO, n.d.). The original archive should be secured and used only for an approved purpose. For Firebase, the design deliberately sends only the authenticated UID, timestamp, aggregate BENIGN/MALICIOUS counts, model metadata and fractions; it does not upload the source CSV, feature rows or per-flow output. UIDs are still identifiers and should be treated as account-linked data. Firebase access, retention and project-region choices therefore remain relevant. `.env`, Streamlit secrets and service-account patterns are excluded from Git/container build context, but these safeguards do not replace secret-manager controls or careful deployment.

### 7.2 Ethics and responsible research

No participants are visible in the codebase, and the experiment appears to use existing labelled traffic data. This does not allow the writer to decide that ethics approval was unnecessary. The University requires the project to follow its ethics process, and the status is absent from the repository. Insert the correct documented determination and supporting evidence. Do not collect new traffic, obtain participant data or extend the project to a new dataset requiring review without prior approval.

### 7.3 Security, misuse and professional conduct

The artefact is intended for defensive research and classification, not attack generation or evasion. It performs no packet capture, mitigation or autonomous network action. The Streamlit interface now requires Firebase Authentication; prediction history and the monitoring dashboard are available only to an authenticated session. Email/password requests use Firebase Authentication REST endpoints. Before any privileged Firestore operation, the Admin SDK verifies the ID token with revocation checking, and code derives the UID-scoped path from that verified token. Firestore rules permit a signed-in user to read only their own user/history documents and deny client writes. Because Admin SDK calls bypass those rules, a compromised server credential or a code defect in UID verification remains a material risk. Private Admin credentials are never hard-coded; environment variables, `.env` (ignored by Git) or Streamlit secrets configure them. The Web API key is not a private key, but should be appropriately restricted. Tokens are held in server-side Streamlit session state and cleared on logout; this prototype does not implement browser-persistent storage, MFA, rate limiting beyond Firebase defaults, or an independent revocation monitor. Joblib/pickle files remain trusted-source-only because deserialization can execute code.

The NIST AI Risk Management Framework emphasizes validity, reliability, security, resilience, transparency, privacy and management of harmful bias (NIST, 2023). Applied here, this means documenting use, communicating uncertainty and monitoring errors. A further deployment review should test rules and server identity boundaries, secret rotation, backups, access logging, retention, account recovery, rate limits and incident response. Bias can arise because benchmark networks and traffic differ from deployment environments. Human review and clear accountability remain necessary; Firebase persistence records decisions but does not make them correct.

### 7.4 Intellectual property and licensing

The repository includes a software licence, but the licence and provenance of the source archive are separate questions. The final report should identify the software licence, the dataset's official terms, any attribution obligations and whether the archive can legally be redistributed. Do not assume that a public download is in the public domain. Include citations for the dataset and any borrowed code or figures. The project report should contain original analysis and appropriately attributed paraphrases, not uncredited copied text.

### 7.5 Social and environmental impact

A false negative can delay detection of disruptive traffic; a false positive can waste analyst time, interrupt legitimate activity or cause a service provider to block innocent users. The current batch prototype does not act automatically, which limits immediate operational harm. Any future deployment should use a defined threshold, human review, testing on the affected environment and a rollback mechanism. Bounded sampling and classical models keep the experiment relatively modest in compute compared with large deep-learning approaches, but no energy measurement is recorded. Avoid claims of environmental efficiency beyond the practical observation that the preparation pipeline bounds records read per member.

## 8. Conclusion and recommendations

This project produced a modular artefact for bounded data preparation, supervised learning, held-out evaluation, batch prediction and Firebase-integrated security monitoring. The manifest records 14,684 training and 3,672 test rows, 81 numeric features, balanced classes, 13 included source members and five skipped members. The CLI and Python ML components remain responsible for model training and predictions; Firebase adds email/password authentication, token refresh, per-user summary persistence and dashboard retrieval.

The stored reports show that the decision tree and random forest each achieved 0.9995 accuracy on the recorded balanced holdout, while logistic regression achieved 0.6065 and Gaussian Naive Bayes 0.5640. These results support only a narrow within-sample comparison. The new Firebase components passed seven offline unit tests and the app/CLI startup checks described above. Because Firebase credentials were not configured, actual account creation, cloud writes, deployed rules and live user isolation remain unverified. Thus the overall aim was achieved as a research prototype and component-tested integration, not as a validated cloud service or deployable detector. RQ1 remains bounded by dataset generalization; RQ3 is supported by design and mocks but requires live integration tests.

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

D'hooge, L., Verkerken, M., Wauters, T., De Turck, F. and Volckaert, B. (2023) ‘Investigating Generalized Performance of Data-Constrained Supervised Machine Learning Models on Novel, Related Samples in Intrusion Detection’, *Sensors*, 23(4), 1846. https://doi.org/10.3390/s23041846

Firebase (n.d.-a) *Firebase Auth REST API*. Available at: https://firebase.google.com/docs/reference/rest/auth (Accessed: [insert date]).

Firebase (n.d.-b) *Verify ID tokens*. Available at: https://firebase.google.com/docs/auth/admin/verify-id-tokens (Accessed: [insert date]).

Firebase (n.d.-c) *Writing conditions for Cloud Firestore Security Rules*. Available at: https://firebase.google.com/docs/firestore/security/rules-conditions (Accessed: [insert date]).

Flood, R., Engelen, G., Aspinall, D. and Desmet, L. (2024) ‘Bad Design Smells in Benchmark NIDS Datasets’, *2024 IEEE European Symposium on Security and Privacy (EuroS&P)*. https://doi.org/10.1109/EuroSP60621.2024.00042

Information Commissioner's Office (ICO) (n.d.) *What is personal information? A guide*. Available at: https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/personal-information-what-is-it/what-is-personal-information-a-guide/ (Accessed: [insert date]).

Mittal, M., Kumar, K. and Behal, S. (2022) ‘Deep learning approaches for detecting DDoS attacks: a systematic review’, *Soft Computing*. https://doi.org/10.1007/s00500-021-06608-1

National Institute of Standards and Technology (NIST) (2023) *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1. https://doi.org/10.6028/NIST.AI.100-1

Pedregosa, F. et al. (2011) ‘Scikit-learn: Machine Learning in Python’, *Journal of Machine Learning Research*, 12, pp. 2825–2830.

Scikit-learn (n.d.) *Pipelines and composite estimators*. Available at: https://scikit-learn.org/stable/modules/compose.html (Accessed: [insert date]).

Sharafaldin, I., Lashkari, A.H., Hakak, S. and Ghorbani, A.A. (2019) ‘Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy’, *2019 IEEE 53rd International Carnahan Conference on Security Technology (ICCST)*. https://doi.org/10.1109/CCST.2019.8888419

Verkerken, M., D'hooge, L., Wauters, T., Volckaert, B. and De Turck, F. (2021) ‘Towards Model Generalization for Intrusion Detection: Unsupervised Machine Learning Techniques’, *Journal of Network and Systems Management*, 30(1), 12. https://doi.org/10.1007/s10922-021-09615-7

## Appendices to complete before submission

- **Appendix A:** Ethics application/approval or recorded determination, with University reference.
- **Appendix B:** Original proposal and SMART objective approval.
- **Appendix C:** Actual Gantt chart, milestone log, risk register and supervisor review evidence.
- **Appendix D:** Reproducible experiment table with commands, exact package versions, model settings, split and complete reports.
- **Appendix E:** Test evidence: seven offline test results, compile output, CLI help and Streamlit AppTest output; clearly distinguish mock tests from live Firebase tests.
- **Appendix F:** Dataset provenance, official download/source details, licence/terms and archive checksum.
- **Appendix G:** Selected interface screenshots or architecture/data-flow diagram, including login, prediction workflow and dashboard states. Explain each item and avoid exposing credentials, UIDs or sensitive traffic.
- **Appendix H:** Firebase Console configuration evidence, deployed Firestore rules, redacted environment-variable names (never values), and results of a two-account end-to-end isolation test once completed.
