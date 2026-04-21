# Speech-to-Text (Vosk Russian) - Agent Guide

## Project Overview

Flask-based speech-to-text application that uses Vosk Russian model to transcribe WAV audio files. Supports CLI, file upload web interface, and live microphone recording mode.

## Project Structure

```
.
├── app.py                   # Flask web server (port 8001) + WebSocket handlers
├── transcriber.py           # Core business logic - Transcriber class
├── transcription_worker.py  # Worker thread: pre-loaded model, live sessions, offline queue
├── transcribe.py            # CLI transcription script
├── llm_postprocessor.py     # LLM-based text post-processor
├── templates/
│   └── index.html          # Web UI (English, File Upload + Live Recording modes)
├── static/js/
│   └── socket.io.min.js     # Socket.IO v4.6.1 client
├── model/                  # Vosk Russian model directory (required)
└── requirements.txt        # Python dependencies
```

## Essential Commands

### Setup

```bash
# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Application

```bash
# Start web server (runs on http://localhost:8001)
python app.py

# CLI transcription - basic usage
./transcribe.py input.wav

# CLI transcription with custom output
./transcribe.py input.wav output.txt

# Demo mode - process only first 2 minutes (for testing)
./transcribe.py input.wav --demo

# Demo mode with output file
./transcribe.py input.wav output.txt --demo

# Cut audio from 0 to timestamp (HH:MM:SS)
./transcribe.py input.wav --cut 00:05:30

# Cut audio between start and end timestamps (HH:MM:SS-HH:MM:SS)
./transcribe.py input.wav --cut 00:02:30-00:10:00

# Cut with amplification (boost speech frequencies)
./transcribe.py input.wav --cut 00:10:00 --amp 5

# Full example: cut range, amplify, save to custom output
./transcribe.py input.wav output.txt --cut 00:15:00-00:30:00 --amp 8

# Post-process transcription with LLM to restore punctuation
./transcribe.py input.wav --post-process

# Post-process with custom output
./transcribe.py input.wav output.txt --post-process
```

## Audio Requirements

**Critical**: The application accepts WAV files with specific parameters:
- **Format**: WAV (PCM or IEEE Float)
- **Bit depth**: 16-bit PCM (2 bytes/sample) or 32-bit IEEE Float (auto-converted to 16-bit PCM)
- **Sample rate**: 8kHz, 16kHz, or 48kHz only
- **Channels**: Mono or stereo (automatically converted to mono)

IEEE Float WAV files are automatically converted to 16-bit PCM format before transcription. Stereo audio is converted to mono by averaging channels during transcription.

## Dependencies

- `vosk` - Speech recognition engine
- `flask` - Web framework
- `psutil` - System monitoring (RAM/swap usage)
- `scipy` - Audio processing (filtering, amplification) and reading IEEE Float WAV files
- `numpy` - Numerical computing for audio data
- `requests` - HTTP client for LLM post-processing API calls
- `python-dotenv` - Load environment variables from .env file

## LLM Post-Processing

The application supports LLM-based post-processing to restore punctuation and capitalization to transcribed Russian text.

**Environment Variables** (configure in `.env` file):
- `LLM_API_URL` - OpenAI-compatible API endpoint URL (e.g., `http://localhost:11434`, `http://gpt.nicoit.ru`)
- `LLM_MODEL_NAME` - Model name to use (e.g., `llama3.2`, `mistral`, `qwen`)
- `LLM_CONTEXT_LENGTH` - Model's context length in tokens (default: 4096)
- `LLM_TIMEOUT` - API request timeout in seconds (default: 120, increased from 60 to prevent timeouts)

**Behavior**:
- If LLM is unavailable, the application uses raw transcription and displays a warning
- If post-processing fails partially, raw text is used for failed chunks and a warning is displayed
- Raw or best-available text is always saved to `output.txt`
- Post-processed text is saved to `output_post.txt` only when post-processing succeeds
- Errors are displayed in console and sent via WebSocket (web interface)

**CLI usage**:
```bash
./transcribe.py input.wav --post-process
```

**Web interface**: Enable "LLM Post-Processing" checkbox before uploading

**Important**: The default 120-second timeout should work for most cases. If you still experience timeout errors with long audio files or slow LLM servers, increase `LLM_TIMEOUT` in your `.env` file.

## Code Architecture

### Transcriber Class (`transcriber.py`)

Core class that handles speech recognition:

- `__init__(model_path='model', model=None)` - Initialize with Vosk model path or pre-loaded Model object
- `transcribe(audio_path)` - Transcribe audio file, return text as string
- `transcribe_to_file(audio_path, output_path)` - Transcribe and save to file
- `transcribe_with_progress(audio_path, progress_callback, stage)` - Transcribe with progress updates
- `post_process_text(text, progress_callback)` - Post-process text using LLM, returns tuple (processed_text, error)
- `_convert_to_mono(data, nchannels, sampwidth)` - Private method for stereo-to-mono conversion

**Key patterns**:
- Uses `wave` module to read WAV files
- Processes audio in 4000-frame chunks
- Calls `gc.collect()` after accepting each chunk to manage memory
- Displays progress bar with speed, RAM, and swap usage
- Returns JSON from Vosk, extracts text field from each result

### Flask App (`app.py`)

Web interface with routes and WebSocket handlers:
- `/` - Render web UI template
- `/transcribe` (POST) - Accept uploaded WAV file, return transcription JSON

**WebSocket events (client → server)**:
- `live_start` - Start live recording session
- `live_audio_chunk` - Send raw PCM audio data (Int16 binary)
- `live_stop` - Stop recording session
- `llm_post_process` - Request LLM post-processing of live text
- `cancel` - Cancel offline transcription

**WebSocket events (server → client)**:
- `live_started` / `live_error` - Session start response
- `live_partial_result` - Interim recognition result (while speaking)
- `live_final_result` - Finalized segment text + accumulated full text
- `live_stopped` - Session ended with complete text
- `llm_post_process_result` / `llm_post_process_error` - LLM response
- `progress`, `result`, `status`, `log` - Offline mode events

**Important**: The Vosk model is loaded once at startup in the TranscriptionWorker thread and shared across all requests.

### Transcription Worker (`transcription_worker.py`)

Manages the pre-loaded Vosk model in a dedicated thread:
- `TranscriptionWorker` - Loads model at startup, provides offline queue and live session management
- `LiveSession` - Per-session KaldiRecognizer for live streaming recognition

**Key methods**:
- `start()` - Start worker thread and load model (blocks until loaded)
- `submit_offline(audio_path, callbacks)` - Queue offline transcription job
- `create_live_session(session_id, sample_rate)` - Create live session
- `process_live_chunk(session_id, data)` - Feed audio to live session (called from SocketIO handler)
- `finalize_live_session(session_id)` - End session, return full text

**Architecture**:
- Model loads once in worker thread, shared via `model_loaded` event
- Offline jobs processed sequentially from a queue
- Live sessions handled directly from SocketIO handlers (AcceptWaveform is fast)
- Each live session has its own KaldiRecognizer (not thread-safe, but SocketIO serializes per-client)
- Offline transcription reuses the pre-loaded model via `Transcriber(model=worker.model)`

### CLI Script (`transcribe.py`)

Provides additional audio processing features:
- `amplify_speech()` - Bandpass filter (80Hz to 8kHz) + amplification
- `extract_audio_to_timestamp()` - Cut audio. Supports two formats:
  - `HH:MM:SS` - extract from 0 to timestamp
  - `HH:MM:SS-HH:MM:SS` - extract between start and end timestamps
- `extract_first_minutes()` - Extract first 2 minutes (demo mode)
- `transcribe_audio()` - Orchestrate processing pipeline

**Audio processing pipeline**:
1. Optionally extract portion of audio (demo or cut)
2. Optionally amplify speech frequencies
3. Transcribe using Transcriber class
4. Optionally post-process text with LLM
5. Save output to file

### LLM Post-Processor (`llm_postprocessor.py`)

Handles LLM-based text post-processing:
- `__init__()` - Initialize with API URL, model name, context length, and timeout from environment
- `is_available()` - Check if LLM API is accessible and model exists
- `get_context_length()` - Retrieve model context length from API or use default
- `chunk_text()` - Split text into chunks based on token limit
- `extract_result_text()` - Clean up LLM response (remove special tokens, markdown blocks)
- `post_process(text, progress_callback)` - Post-process text, returns tuple (processed_text, error)

**Key patterns**:
- Uses OpenAI-compatible API format (`/v1/chat/completions` endpoint)
- Splits text into chunks based on context length / 2 to stay within limits
- Returns error message on partial failures while still providing best available text
- Uses 1.3 average tokens per word for chunking
- Configurable timeout (default 120s) to prevent connection timeout errors

## Naming Conventions

- **Classes**: PascalCase (`Transcriber`)
- **Functions/methods**: snake_case (`transcribe`, `transcribe_to_file`, `_convert_to_mono`)
- **Private methods**: Leading underscore (`_convert_to_mono`)
- **Variables**: snake_case (`audio_path`, `amp_db`, `total_frames`)
- **Constants**: UPPERCASE_SNAKE_CASE (none defined, but follow this pattern)

## Code Style Patterns

### Memory Management

**Critical**: The application processes large audio files and requires careful memory handling:

```python
# Explicit garbage collection after processing chunks
gc.collect()

# Delete large objects explicitly
del data, samples, samples_float, filtered, amplified
gc.collect()
```

### Progress Reporting

Transcription progress is reported via stdout updates (in-place updates with `\r`):

```python
sys.stdout.write(f"\rTranscribing... {progress}% | Speed: {speed:.2f}x | RAM: {ram_percent:.1f}% | Swap: {swap_percent:.1f}%")
sys.stdout.flush()
```

### Error Handling

- `ValueError` for invalid audio format
- JSON response format for web API: `{'success': True/False, 'text': ...}` or `{'success': False, 'error': ...}`
- File existence checks before processing
- Temporary files cleaned up in `finally` blocks
- LLM post-processing errors return warnings and fall back to raw text, but don't fail the entire transcription
- All post-processing errors are logged to console and sent via WebSocket (web interface)

### Temporary File Handling

Uses `tempfile.NamedTemporaryFile(delete=False, suffix='.wav')` for intermediate audio files, then manually deletes them:

```python
temp_files = []
with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
    temp_file = tmp.name
    temp_files.append(temp_file)

# ... process ...

for f in temp_files:
    if os.path.exists(f):
        os.unlink(f)
```

## Important Gotchas

1. **Model directory**: The `model/` directory must exist and contain a valid Vosk Russian model before running. The application will exit with an error if missing.

2. **Audio validation**: The application supports both 16-bit PCM and 32-bit IEEE Float WAV formats at 8kHz/16kHz/48kHz. IEEE Float files are automatically converted to 16-bit PCM before transcription. Other formats will raise `ValueError`.

3. **Memory usage**: Long audio files can consume significant RAM. The code includes explicit garbage collection calls after each processing chunk.

4. **Sample rate limits**: For amplification, the high frequency limit is `min(8000, int(nyquist * 0.9))` to stay within the model's supported range.

5. **Mono conversion**: Stereo audio is always converted to mono by averaging channels, not by selecting one channel.

6. **No automated tests**: There are no test files in the repository. When making changes, test manually with valid WAV files.

7. **No linting/formatter configuration**: There is no `.flake8`, `.pylintrc`, `black`, or `ruff` configuration. Follow existing code style.

8. **UI language**: The web interface (`templates/index.html`) is in English. Any UI changes should maintain English language.

9. **Web server binding**: Flask app runs on `host='0.0.0.0'` (all interfaces) on port 8001 with debug mode enabled.

10. **Amplification safety**: Audio amplification includes clipping prevention - if amplified values exceed 32767, they are scaled back to prevent distortion.

11. **IEEE Float conversion**: WAV files with IEEE Float format are automatically converted to 16-bit PCM using scipy. The conversion is done in-place with temporary files that are cleaned up after processing. This applies to all audio processing functions (transcription, demo mode, cut mode, and amplification).

12. **Cut vs demo priority**: When both cut and demo parameters are provided (in web app or CLI), cut takes priority over demo. This means cut will be applied first, and demo will be ignored.

13. **Cut timestamp formats**: The cut parameter supports two formats:
    - `HH:MM:SS` - extracts from beginning (0) to the specified timestamp
    - `HH:MM:SS-HH:MM:SS` - extracts between start and end timestamps
    Start timestamp must be before end timestamp in range format.

14. **Post-processing fallback**: When post-processing fails due to timeout or API errors, the application shows a warning and uses the raw transcription. The text (either processed or raw) is always saved to the specified output file (default: `output.txt`). No separate `_post.txt` file is created.

15. **Post-processing return values**: The `post_process_text()` method returns a tuple `(processed_text, error)` where `error` is `None` on success or an error message string on failure. This allows the calling code to decide how to handle partial failures.

## Audio Processing Details

### Mono Conversion Algorithm

When converting stereo to mono, the code averages all channels:

```python
for i in range(samples_per_channel):
    channel_values = []
    for ch in range(nchannels):
        offset = (i * nchannels + ch) * sampwidth
        sample_bytes = data[offset:offset + sampwidth]
        value = struct.unpack('<h', sample_bytes)[0]
        channel_values.append(value)
    
    avg_value = sum(channel_values) // nchannels
    mono_data.extend(struct.pack('<h', avg_value))
```

### Cut Timestamp Functionality

The `extract_audio_to_timestamp()` function supports two timestamp formats:

**Single timestamp (0 to end)**:
```python
# Extract from beginning to 00:05:30
extract_audio_to_timestamp(input.wav, output.wav, "00:05:30")
```

**Range (start to end)**:
```python
# Extract from 00:02:30 to 00:10:00
extract_audio_to_timestamp(input.wav, output.wav, "00:02:30-00:10:00")
```

**Parsing logic**:
```python
if '-' in timestamp_str:
    # Range format: HH:MM:SS-HH:MM:SS
    start_timestamp, end_timestamp = timestamp_str.split('-')
    start_seconds = parse_timestamp(start_timestamp)
    end_seconds = parse_timestamp(end_timestamp)
    
    # Validate
    if start_seconds >= end_seconds:
        raise ValueError("Start timestamp must be before end timestamp")
else:
    # Single timestamp: from 0 to HH:MM:SS
    start_seconds = 0
    end_seconds = parse_timestamp(timestamp_str)
```

**Frame extraction**:
```python
# Calculate frame positions
start_frame = min(framerate * start_seconds, nframes)
end_frame = min(framerate * end_seconds, nframes)
frames_to_extract = max(0, end_frame - start_frame)

# Skip to start position, then read frames
wf_in.setpos(int(start_frame))
data = wf_in.readframes(int(frames_to_extract))
```

### Speech Amplification

Bandpass filter (80-8000Hz) + amplification applied:

```python
b, a = signal.butter(4, [low, high], btype='band')
zi = signal.lfilter_zi(b, a)

# For each chunk:
filtered, zi = signal.lfilter(b, a, samples_float, zi=zi)
amp_factor = 10 ** (amp_db / 20)
amplified = filtered * amp_factor

# Clipping protection
max_val = np.max(np.abs(amplified))
if max_val > 32767:
    amplified = amplified * (32767 / max_val)
```

### IEEE Float to PCM Conversion

When the application encounters a WAV file with IEEE Float format (format tag 3), it automatically converts it to 16-bit PCM:

```python
from scipy.io import wavfile
import numpy as np

# Read IEEE Float file
framerate, data = wavfile.read(input_path)

# Convert stereo to mono if needed
if len(data.shape) == 2:
    data = np.mean(data, axis=1)

# Convert to 16-bit PCM
data_int16 = (data * 32767).astype(np.int16)

# Save as PCM
wavfile.write(output_path, framerate, data_int16)
```

This conversion is applied in all audio processing functions:
- `Transcriber.transcribe_with_progress()` - Converts before transcription
- `extract_first_minutes()` - Converts before extracting first 2 minutes
- `extract_audio_to_timestamp()` - Converts before cutting audio
- `amplify_speech()` - Converts before applying amplification

## Working with the Web API

### Upload Endpoint

**URL**: `POST /transcribe`

**Request**: `multipart/form-data` with file field named `audio`

**Response format**:
```json
{
  "success": true,
  "text": "transcribed text here..."
}
```

Error response:
```json
{
  "success": false,
  "error": "Error message"
}
```

**Status codes**:
- `200` - Success
- `400` - Bad request (no file, wrong format, invalid audio)
- `500` - Internal server error during transcription

16. **Live recording mode**: The web UI has two modes - File Upload and Live Recording. Live mode uses the browser's microphone via `getUserMedia`, captures raw PCM audio, resamples to 16kHz, converts to Int16, and sends 1-second chunks over WebSocket. The backend maintains a per-session `KaldiRecognizer` and streams back partial/final results in real-time.

17. **Live audio pipeline**: Browser captures at native sample rate → resamples to 16kHz → converts Float32 to Int16 → buffers until 1 second of audio → sends as ArrayBuffer over Socket.IO → backend feeds to KaldiRecognizer → emits partial/final results back.

18. **LLM post-processing in live mode**: After recording stops, the user can click "LLM Post-process" to restore punctuation. This sends the accumulated text via WebSocket to the server, which processes it with the LLM and returns the result.

## Testing Recommendations

Since there are no automated tests:

1. Test with short WAV files in demo mode (`--demo`)
2. Test with various sample rates (8kHz, 16kHz, 48kHz)
3. Test stereo and mono files
4. Test amplification with quiet audio
5. Test timestamp cutting functionality
6. Test web interface by uploading WAV through browser
7. Verify temporary files are cleaned up after processing
8. Test LLM post-processing with and without the `--post-process` flag
9. Test post-processing with timeout errors (simulate by using a slow LLM server)
10. Verify that when post-processing fails, raw text is saved to `output.txt` and warnings are displayed
11. Test live recording mode: start/stop, verify real-time text appears
12. Test live mode LLM post-process button after recording
13. Test mode switching between File Upload and Live Recording
14. Test that mode switching while recording stops the recording

## Common Issues

1. **"Model directory not found"**: Ensure `model/` directory exists with valid Vosk model
2. **"Audio must be WAV format PCM, 16-bit..."**: Check audio file format with `file` command or audio editor
3. **High memory usage**: Expected with long audio files; code includes garbage collection
4. **Slow transcription**: Normal; Vosk is CPU-intensive. Monitor progress via stdout (CLI) or browser loading state (web)
5. **"LLM: Request failed for chunk X: HTTPSConnectionPool(host='xxx', port=443): Read timed out"**: The LLM API request timed out. Increase `LLM_TIMEOUT` in your `.env` file (default is 120 seconds). For long audio or slow LLM servers, try 180-300 seconds. Note: Ping working doesn't guarantee the API endpoint responds quickly.
6. **LLM post-processing errors**: Errors during post-processing now show warnings but don't fail the entire process. Raw or partial results are saved to `output.txt`. Post-processed output only goes to `output_post.txt` if all chunks succeed.
