# Speech-to-Text with Vosk (Russian)

Transcribe WAV audio files to text using Vosk Russian model.

## Setup

```bash
# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Model Setup

The application requires a Vosk Russian model. Download and extract it to the `model/` directory:

```bash
wget https://alphacephei.com/vosk/models/vosk-model-ru-0.42.zip -O model.zip && unzip model.zip && rm model.zip
```

The model directory is already excluded from version control via `.gitignore`.

## Usage

### Command Line

```bash
# Basic usage
./transcribe.py input.wav

# Specify output file
./transcribe.py input.wav output.txt

# Demo mode - process only first 2 minutes (for testing)
./transcribe.py input.wav --demo

# Demo mode with custom output file
./transcribe.py input.wav output.txt --demo

# Cut audio from 0 to specified timestamp (HH:MM:SS)
./transcribe.py input.wav --cut 00:05:30

# Cut to timestamp with amplification
./transcribe.py input.wav --cut 00:10:00 --amp 5

# Full example: cut, amplify, and save to custom output
./transcribe.py input.wav output.txt --cut 00:15:00 --amp 8
```

### Web Interface

```bash
# Start web server on port 8001
python app.py
```

Then open http://localhost:8001 in your browser.

## Audio Requirements

- WAV format
- 16-bit PCM
- Sample rate: 8kHz, 16kHz, or 48kHz
- Mono or stereo (will be converted to mono automatically)

## Project Structure

```
.
├── venv/              # Virtual environment
├── model/             # Russian Vosk model
├── templates/         # Web templates
│   └── index.html     # Web interface
├── app.py             # Flask web server
├── transcriber.py     # Business logic
├── transcribe.py      # CLI transcription script
├── requirements.txt   # Python dependencies
└── README.md         # This file
```
