# JARVIS Multimodal Assistant (Python, Windows, AWS Bedrock)

Production-ready multimodal assistant with:
- MediaPipe face authentication (single authorized user)
- Face tracking + live expression hints
- MediaPipe hand gesture control
- Voice input with `faster-whisper` primary STT and Google fallback + offline TTS (pyttsx3)
- Amazon Bedrock-backed conversational brain
- Local Qwen fallback if Bedrock is unavailable
- Extendable action engine for app and system commands

## Folder Structure

```text
Project/
+-- jarvis/
|   +-- __init__.py
|   +-- main.py
|   +-- face_auth.py
|   +-- hand_gesture.py
|   +-- voice_engine.py
|   +-- ai_brain.py
|   +-- actions.py
|   +-- utils.py
+-- data/
+-- logs/
+-- config.json
+-- config.example.json
+-- requirements.txt
+-- .gitignore
+-- README.md
```

## What Changed

The assistant uses Amazon Bedrock as its primary language model provider through Bedrock's OpenAI-compatible endpoint. You do not need to host a separate inference server for this mode.

## Windows Setup

1. Open PowerShell in the project directory.
2. Create and activate a virtual environment:

```powershell
python -m venv jarvis_env
.\jarvis_env\Scripts\Activate.ps1
```

3. Upgrade tooling and install dependencies:

```powershell
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

4. Set your Amazon Bedrock API key in the current shell:

```powershell
$env:AWS_BEARER_TOKEN_BEDROCK="paste_your_bedrock_api_key_here"
```

If you want the variable to persist across new terminals on Windows:

```powershell
setx AWS_BEARER_TOKEN_BEDROCK "paste_your_bedrock_api_key_here"
```

Open a new PowerShell window after `setx`.

5. The default speech-to-text backend is now `faster-whisper`. If dependency installation succeeds, it will run locally on CPU and generally give better results than the previous Google-only path.

6. Create your local runtime config from the safe example:

```powershell
Copy-Item .\config.example.json .\config.json
```

## Bedrock Configuration

The relevant `config.example.json` section is:

```json
"ai": {
  "provider": "aws_bedrock",
  "bedrock_region": "ap-south-1",
  "bedrock_model": "deepseek.v3.2",
  "bedrock_api_key_env": "AWS_BEARER_TOKEN_BEDROCK",
  "bedrock_base_url": "",
  "local_model_name": "Qwen/Qwen2.5-1.5B-Instruct",
  "max_context_turns": 4,
  "max_new_tokens": 128,
  "temperature": 0.45,
  "top_p": 0.9,
  "repetition_penalty": 1.1
}
```

Notes:
- `bedrock_region` should match the AWS Region where you enabled Bedrock model access.
- Leaving `bedrock_base_url` empty lets the app build it automatically as `https://bedrock-mantle.<region>.api.aws/v1`.
- `bedrock_model` must be a model ID available to your Bedrock account in that Region.

## How To Enable the Model in AWS

For Amazon Bedrock-managed models, you usually do not "deploy" the model yourself. The normal flow is:

1. Open the Amazon Bedrock console.
2. Choose the target Region, for example `ap-south-1` or `us-east-1`.
3. Open the model catalog.
4. Request or enable access to the model you want to use.
5. Use that model ID in `config.json`.
6. Run the assistant locally and send prompts to Bedrock from this app.

This is the simplest setup for a Bedrock-hosted foundation model.

## If You Want To Deploy Your Own Model on AWS

That is a different path from Bedrock-managed foundation models.

Use Amazon SageMaker when:
- you trained or fine-tuned your own model
- you want your own dedicated inference endpoint
- you need custom containers, custom code, or full hosting control

High-level SageMaker path:

1. Package model artifacts.
2. Upload them to Amazon S3.
3. Create a SageMaker model.
4. Create an endpoint configuration.
5. Create a real-time endpoint.
6. Update `jarvis/ai_brain.py` to call that endpoint instead of Bedrock.

For your current project and key, Bedrock is the right starting point.

## Run

```powershell
python -m jarvis.main
```

Optional custom config:

```powershell
python -m jarvis.main --config .\config.json
```

## First Run Behavior

1. If no face profile exists, assistant starts one-time enrollment and saves:
   - `data/authorized_face.npy`
2. Assistant then performs live authentication.
3. If authenticated, vision and voice loops run in parallel.
4. Voice prompts are sent to Amazon Bedrock for response generation.

If `authorized_user.reference_image_path` is configured, JARVIS first builds the face profile from that photo and saves the resulting embedding to `data/authorized_face.npy`.
It also builds a face appearance profile in `data/authorized_face_appearance.npy`, and authentication now requires both landmark similarity and appearance similarity. This makes covered or partially occluded faces much less likely to pass.
For public-safe setup, keep `auto_build_from_reference_image` disabled until you place your own face image locally and update `config.json`.

## Gesture Mapping

- `OPEN_PALM` -> voice on
- `FIST` -> voice off
- `POINT` -> mouse left click
- `TWO_FINGERS` -> air mouse mode
- `WAVE` -> close current window (`Alt+F4`)

You can customize gesture behavior in `config.json` under `actions.gesture_actions`.

## Voice Commands (examples)

- `open notepad`
- `open calculator`
- `activate voice mode`
- `deactivate voice mode`
- `what time is it`
- `help`
- `exit`

## Speech-To-Text Tuning

The `voice` block in `config.json` now supports:

- `stt_backend`: `faster_whisper` or `google`
- `stt_language`: `auto`, `en`, `hi`, `en-IN`, etc.
- `google_language`: language hint for the Google fallback recognizer
- `faster_whisper_model`: `tiny`, `base`, `small`, `medium`
- `faster_whisper_compute_type`: usually `int8` on CPU for Windows laptops
- `min_rms_energy`: lower this if soft speech is being ignored

Recommended starting point for mixed Hindi/English speech:

```json
"voice": {
  "stt_backend": "faster_whisper",
  "stt_language": "auto",
  "faster_whisper_model": "small",
  "faster_whisper_compute_type": "int8",
  "min_rms_energy": 0.0035
}
```

## Runtime Controls

- `q` or `Esc`: quit
- `d`: toggle debug mode
- `v`: toggle voice mode

## Operational Notes

- SpeechRecognition default recognizer uses Google Web Speech API for STT, so speech-to-text still needs internet access.
- With the new default setup, JARVIS first tries local `faster-whisper` STT and falls back to Google STT if needed.
- TTS is offline via pyttsx3.
- If Bedrock is unavailable or the API key is missing, the assistant attempts local fallback using the configured Hugging Face model.
- Logs are written to `logs/jarvis.log`.
