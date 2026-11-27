# Firebase integration setup

Firebase is used by the Streamlit application for email/password Authentication and compact, per-user prediction summaries in Cloud Firestore. The existing Python ML pipeline and CLI remain local and are not coupled to Firebase. Raw uploaded CSVs, flow features and individual flow predictions are not sent to Firestore.

## 1. Configure Firebase Console

1. Create or select a Firebase project.
2. In **Authentication → Sign-in method**, enable **Email/Password**.
3. In **Authentication → Settings → Authorized domains**, ensure the host used to run the Streamlit app is allowed. For local work, use `localhost` as required by Firebase.
4. In **Firestore Database**, create a database in the appropriate region. Deploy the repository's `firestore.rules` rules.
5. In **Project settings → General → Your apps**, register a Web app (if needed) and copy its Web API key. This key is used by Firebase's email/password Authentication REST API; it is not the Admin service-account credential. Apply Firebase API-key restrictions appropriate to the deployment.
6. Create a service account with only the server-side permissions needed for Authentication token verification and Firestore access, or use Application Default Credentials on a managed Google Cloud runtime. Never add a private service-account key to Git.

## 2. Configure local credentials (Windows walkthrough)

Complete these steps from the project root. Firebase needs two different credentials: the Web API key for email/password login, and a private Admin service-account credential for server-side token verification and Firestore. A successful login does not confirm that the Admin credential works.

### 2.1 Get the Firebase project ID and Web API key

1. In Firebase Console, select your project and open **Project settings → General**. Copy the **Project ID** (not the display name).
2. Under **Your apps**, register a **Web app** if the project does not have one. Copy its **Web API key** from the app configuration. This key is used for Firebase Authentication REST requests; it is not the service-account private key.
3. In **Authentication → Sign-in method**, enable **Email/Password**. In **Firestore Database**, create the database and deploy this repository's `firestore.rules` rules.

### 2.2 Create and safely store the Admin credential

1. In Firebase Console open **Project settings → Service accounts → Firebase Admin SDK** and generate a new private key. The downloaded JSON is a secret: do not paste its contents into chat, source code, screenshots, or logs.
2. Create a private directory outside this repository, for example:

   ```powershell
   New-Item -ItemType Directory -Force "$HOME\firebase-secrets"
   ```

3. Move the downloaded JSON into that directory and rename it `firebase-service-account.json`. For example, its location might be `C:\Users\YourName\firebase-secrets\firebase-service-account.json`. Keep it out of the project folder and do not commit or upload it.
4. Ensure the service account belongs to the same Google/Firebase project as the Project ID and Web API key. Its IAM permissions must allow Firebase Authentication user lookup/token revocation checks and Firestore reads/writes. Grant only the permissions required by this server-side app, following your organization's IAM policy.

### 2.3 Set the application's environment variables

Install the project dependencies and copy the sample environment file:

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` in a text editor and replace the placeholders with your own values. Example only (do not use these placeholder values):

```dotenv
FIREBASE_PROJECT_ID=your-firebase-project-id
FIREBASE_WEB_API_KEY=your-firebase-web-api-key
FIREBASE_SERVICE_ACCOUNT_PATH=C:/Users/YourName/firebase-secrets/firebase-service-account.json
```

Use forward slashes in the Windows path as shown, and make sure the file exists at exactly that location. Do not add the service-account JSON contents to `.env`; configure only the path. `.env` and service-account key files are excluded by the repository ignore rules, but still keep the private JSON outside the repository.

You can check that the path exists without displaying the key contents:

```powershell
Test-Path 'C:\Users\YourName\firebase-secrets\firebase-service-account.json'
```

Replace the example path with your actual path. The result must be `True`. If it is `False`, correct `FIREBASE_SERVICE_ACCOUNT_PATH` in `.env` or move the file to the configured location.

As an alternative to a service-account file, use Google Application Default Credentials by clearing `FIREBASE_SERVICE_ACCOUNT_PATH` and setting `GOOGLE_APPLICATION_CREDENTIALS` to a secured credential file path (or use the platform's managed identity on a supported hosted runtime). Keep `FIREBASE_PROJECT_ID` and `FIREBASE_WEB_API_KEY` configured either way. Never commit service-account files.

On hosted deployments, configure equivalent values in the host's secret manager or Streamlit secrets:

```toml
# .streamlit/secrets.toml (do not commit)
[firebase]
project_id = "your-firebase-project-id"
web_api_key = "your-firebase-web-api-key"
service_account_path = "./secrets/firebase-service-account.json"
# Or use service_account_json = '''{...}''' with a protected secret store.
```

The project loads `.env` automatically when `python-dotenv` is installed. `.env`, Streamlit secrets and service-account key files are excluded by `.gitignore` and `.dockerignore`. The Web API key is not an Admin private key, but should still be configured and restricted appropriately. Never put private credentials in source code, screenshots, logs or reports. After changing `.env` or moving the JSON key, stop and restart Streamlit so the process reloads the configuration.

### Troubleshooting: session could not be verified

A successful email/password login only confirms the Firebase Authentication REST API configuration; it does not confirm that the server-side Admin SDK can verify the ID token. If prediction history reports that the session could not be verified, ensure the service-account JSON exists at the path configured by `FIREBASE_SERVICE_ACCOUNT_PATH`, or correct that setting. You can instead clear that setting and configure `GOOGLE_APPLICATION_CREDENTIALS` (or use Application Default Credentials on a managed runtime). Confirm that `FIREBASE_PROJECT_ID`, the Web API key, and the Admin credentials all belong to the same Firebase project. Restart Streamlit after changing configuration. If the safe error indicates missing permissions, grant the service account the necessary Firebase Authentication user-lookup/token-verification and Firestore access permissions. Do not bypass ID-token verification to work around configuration errors.

## 3. Run the app

Prepare the existing dataset if training is needed, then start Streamlit from the project root:

```powershell
python prepare_ml_data.py
python -m streamlit run app.py
```

The browser app now requires Firebase sign-in. Users can create an account or log in; an authenticated session survives Streamlit reruns and navigation, and the refresh token is used to renew the ID token while the session is active. Logging out clears the current Streamlit session. Session state is not browser-independent durable storage: a new browser session may require signing in again. The existing command-line pipeline remains unchanged and does not require Firebase:

```powershell
python -m src.cli --algorithm "Random Forest" --feature-engineering "PCA"
```

## 4. Data flow and Firestore structure

After a successful batch prediction, the app calculates counts for the existing `BENIGN` and `MALICIOUS` labels. It stores one summary per scan, not a CSV, the uploaded rows, raw network data or flow-level records:

```text
users/{verified_uid}
  total_scans
  total_flows
  total_benign_predictions
  total_malicious_predictions
  updated_at

users/{verified_uid}/prediction_history/{prediction_id}
  user_id
  prediction_timestamp
  total_flows
  benign_flows
  malicious_flows
  predicted_class        # BENIGN, MALICIOUS, or MIXED
  attack_category        # null: current model predicts only binary labels
  algorithm
  model_name
  model_version
  prediction_summary
```

`prediction_timestamp` and aggregate update timestamps use Firestore server timestamps. The Admin SDK verifies the Firebase ID token with revocation checking before a database operation. The verified token's UID determines the Firestore path; no caller-supplied UID is trusted. Firestore Admin SDK calls bypass Firestore Security Rules, so application-side token verification and UID-scoped paths are essential. The rules also deny client writes and allow authenticated client reads only beneath that user's UID; the current app itself reads via the verified server service.

The dashboard reads aggregate counters and the most recent 100 summaries from Firestore. Historical line charts are based on those recent records. If Firebase is unavailable, a prediction remains available in the current UI and local download, but the app reports that the cloud history was not saved. Dashboard retrieval errors are shown without crashing the ML app.

## 5. Firestore security rules

Deploy `firestore.rules` in Firebase Console or with Firebase CLI. The rules scope reads to `request.auth.uid == userId` and deny direct client writes. Remember that these rules do not constrain Admin SDK calls; the server service verifies the ID token and derives the UID before reading or writing. Keep Admin credentials private and the Streamlit server trusted.

## 6. Authentication and operational security notes

- Email/password is handled by Firebase Authentication REST endpoints; passwords are not stored in Streamlit session state or Firestore.
- ID and refresh tokens are held in server-side Streamlit session state. The Admin SDK verifies ID tokens before privileged Firestore access.
- Configure Firebase password policy, API-key restrictions, authorized domains, backups and access monitoring in the console.
- Do not deploy the development Streamlit server to an untrusted network. Use TLS, authentication-aware hosting and suitable access controls.
- The current labels are binary; the app records no attack category when the model cannot provide one.
- Only the compact prediction summary is cloud-persisted. The existing app still saves the user's downloadable prediction CSV locally under `results/`, as before.
