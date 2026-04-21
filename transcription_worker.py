import json
import queue
import threading
import gc
from vosk import Model, KaldiRecognizer


class LiveSession:
    def __init__(self, session_id, model, sample_rate=16000):
        self.session_id = session_id
        self.sample_rate = sample_rate
        self.rec = KaldiRecognizer(model, sample_rate)
        self.rec.SetWords(True)
        self.finalized_text_parts = []
        self.last_partial = ''
        self._min_chunk_bytes = sample_rate * 2  # minimum ~1 second of 16-bit audio

    def process_chunk(self, data):
        if len(data) < self._min_chunk_bytes:
            return []
        results = []
        if self.rec.AcceptWaveform(data):
            result = json.loads(self.rec.Result())
            text = result.get('text', '')
            if text:
                self.finalized_text_parts.append(text)
            results.append({'type': 'final', 'text': text})
            self.last_partial = ''
        else:
            partial = json.loads(self.rec.PartialResult())
            partial_text = partial.get('partial', '')
            if partial_text:
                self.last_partial = partial_text
                results.append({'type': 'partial', 'text': partial_text})
        gc.collect()
        return results

    def finalize(self):
        if self.last_partial:
            self.finalized_text_parts.append(self.last_partial)
            self.last_partial = ''
        full_text = ' '.join(self.finalized_text_parts)
        return full_text

    def get_full_text(self):
        return ' '.join(self.finalized_text_parts)


class TranscriptionWorker:
    def __init__(self, model_path='model'):
        self.model_path = model_path
        self.model = None
        self.model_loaded = threading.Event()
        self._model_lock = threading.Lock()
        self.offline_queue = queue.Queue()
        self.live_sessions = {}
        self._sessions_lock = threading.Lock()
        self._thread = None
        self._running = False

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _ensure_model(self):
        if self.model_loaded.is_set():
            return
        with self._model_lock:
            if self.model_loaded.is_set():
                return
            print("Loading Vosk model in worker thread...")
            self.model = Model(self.model_path)
            self.model_loaded.set()
            print("Vosk model loaded. Worker ready.")

    def _run(self):
        self._ensure_model()
        while self._running:
            try:
                job = self.offline_queue.get(timeout=1.0)
                if job is None:
                    break
                self._process_offline_job(job)
            except queue.Empty:
                continue

    def _process_offline_job(self, job):
        from transcriber import Transcriber
        transcriber = Transcriber(model=self.model)

        audio_path = job['audio_path']
        progress_callback = job.get('progress_callback')
        result_callback = job.get('result_callback')
        error_callback = job.get('error_callback')

        try:
            text = transcriber.transcribe_with_progress(audio_path, progress_callback)
            if result_callback:
                result_callback(text)
        except Exception as e:
            if error_callback:
                error_callback(str(e))

    def submit_offline(self, audio_path, progress_callback=None, result_callback=None, error_callback=None):
        job = {
            'audio_path': audio_path,
            'progress_callback': progress_callback,
            'result_callback': result_callback,
            'error_callback': error_callback,
        }
        self.offline_queue.put(job)

    def create_live_session(self, session_id, sample_rate=16000):
        self._ensure_model()
        session = LiveSession(session_id, self.model, sample_rate)
        with self._sessions_lock:
            self.live_sessions[session_id] = session
        return session

    def get_live_session(self, session_id):
        with self._sessions_lock:
            return self.live_sessions.get(session_id)

    def remove_live_session(self, session_id):
        with self._sessions_lock:
            session = self.live_sessions.pop(session_id, None)
        return session

    def stop(self):
        self._running = False
        self.offline_queue.put(None)
