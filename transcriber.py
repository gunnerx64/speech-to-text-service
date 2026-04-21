import json
import sys
import time
import wave
import struct
import gc
import psutil
import os
import tempfile
import numpy as np
from scipy.io import wavfile
from vosk import Model, KaldiRecognizer
from llm_postprocessor import LLMPostProcessor

class Transcriber:
    def __init__(self, model_path='model', model=None):
        self.model_path = model_path
        self.model = model if model else Model(model_path)

    def transcribe(self, audio_path):
        """Transcribe audio file and return text."""
        return self.transcribe_with_progress(audio_path, None, 'transcribe')

    def transcribe_with_progress(self, audio_path, progress_callback=None, stage='transcribe'):
        """Transcribe audio file and return text with progress updates."""
        actual_audio_path = audio_path
        temp_file = None

        try:
            with wave.open(audio_path, 'rb') as wf:
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                total_frames = wf.getnframes()
        except wave.Error as e:
            if 'unknown format' in str(e):
                print(f"Converting unsupported audio format (IEEE Float) to PCM...")
                framerate, data = wavfile.read(audio_path)

                if len(data.shape) == 2:
                    nchannels = data.shape[1]
                    data = np.mean(data, axis=1)
                else:
                    nchannels = 1

                data_int16 = (data * 32767).astype(np.int16)

                with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
                    temp_file = tmp.name
                    wavfile.write(temp_file, framerate, data_int16)

                actual_audio_path = temp_file
                nchannels = 1
                sampwidth = 2
                total_frames = len(data_int16)
                print(f"Converted to PCM: {temp_file}")
            else:
                raise

        try:
            with wave.open(actual_audio_path, 'rb') as wf:
                print(f"Audio info - Channels: {nchannels}, Sample Width: {sampwidth} bytes, Sample Rate: {framerate} Hz")
                print(f"Total frames: {total_frames}")

                if sampwidth != 2 or framerate not in (8000, 16000, 48000):
                    raise ValueError("Audio must be WAV format PCM, 16-bit, 8kHz/16kHz/48kHz")

                rec = KaldiRecognizer(self.model, framerate)
                rec.SetWords(True)

                result = []
                processed_frames = 0
                start_time = time.time()
                last_update_time = start_time

                while True:
                    data = wf.readframes(4000)
                    if len(data) == 0:
                        break

                    processed_frames += 4000
                    progress = min(100, int((processed_frames / total_frames) * 100))

                    current_time = time.time()
                    elapsed_time = current_time - start_time
                    audio_seconds = processed_frames / framerate
                    speed = audio_seconds / elapsed_time if elapsed_time > 0 else 0

                    ram_percent = psutil.virtual_memory().percent
                    swap_percent = psutil.swap_memory().percent

                    sys.stdout.write(f"\rTranscribing... {progress}% | Speed: {speed:.2f}x | RAM: {ram_percent:.1f}% | Swap: {swap_percent:.1f}%")
                    sys.stdout.flush()

                    if progress_callback:
                        should_continue = progress_callback(progress, speed, ram_percent, swap_percent, stage)
                        if not should_continue:
                            raise Exception("Transcription cancelled")

                    if nchannels > 1:
                        data = self._convert_to_mono(data, nchannels, sampwidth)

                    if rec.AcceptWaveform(data):
                        result.append(rec.Result())
                        gc.collect()

                final_ram = psutil.virtual_memory().percent
                final_swap = psutil.swap_memory().percent
                sys.stdout.write(f"\rTranscribing... 100% | RAM: {final_ram:.1f}% | Swap: {final_swap:.1f}% | Completed\n")
                sys.stdout.flush()

                result.append(rec.FinalResult())
        finally:
            if temp_file and os.path.exists(temp_file):
                os.unlink(temp_file)

        text_parts = []
        for res in result:
            parsed = json.loads(res)
            if 'text' in parsed and parsed['text']:
                text_parts.append(parsed['text'])

        text = ' '.join(text_parts)
        del result, text_parts, parsed
        gc.collect()

        return text

    def _convert_to_mono(self, data, nchannels, sampwidth):
        """Convert multi-channel audio to mono by averaging channels."""
        samples_per_channel = len(data) // (nchannels * sampwidth)
        mono_data = bytearray()

        for i in range(samples_per_channel):
            channel_values = []
            for ch in range(nchannels):
                offset = (i * nchannels + ch) * sampwidth
                sample_bytes = data[offset:offset + sampwidth]
                value = struct.unpack('<h', sample_bytes)[0]
                channel_values.append(value)

            avg_value = sum(channel_values) // nchannels
            mono_data.extend(struct.pack('<h', avg_value))

        return bytes(mono_data)

    def transcribe_to_file(self, audio_path, output_path):
        """Transcribe audio file and save to file."""
        text = self.transcribe(audio_path)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(text)
        return text

    def post_process_text(self, text, progress_callback=None):
        """Post-process transcription text using LLM.
        
        Returns:
            tuple: (processed_text, error) where error is None on success
        """
        processor = LLMPostProcessor()
        return processor.post_process(text, progress_callback)
