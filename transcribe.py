#!/usr/bin/env python3
import sys
import os
import argparse
import wave
import tempfile
import gc
import numpy as np
from scipy import signal
from scipy.io import wavfile
from transcriber import Transcriber

def convert_ieee_float_to_pcm(input_path, output_path):
    """Convert IEEE Float WAV to 16-bit PCM WAV."""
    framerate, data = wavfile.read(input_path)

    if len(data.shape) == 2:
        nchannels = data.shape[1]
        data = np.mean(data, axis=1)
    else:
        nchannels = 1

    data_int16 = (data * 32767).astype(np.int16)
    wavfile.write(output_path, framerate, data_int16)
    return framerate, 1, 2

def amplify_speech(input_path, output_path, amp_db):
    """Amplify human speech frequencies by given decibels."""
    print(f"Amplifying speech by {amp_db} dB...")

    try:
        with wave.open(input_path, 'rb') as wf_in:
            nchannels = wf_in.getnchannels()
            sampwidth = wf_in.getsampwidth()
            framerate = wf_in.getframerate()
            nframes = wf_in.getnframes()

            if sampwidth != 2:
                raise ValueError("Only 16-bit audio is supported for amplification")

            low_freq = 80
            nyquist = framerate / 2
            high_freq = min(8000, int(nyquist * 0.9))

            low = low_freq / nyquist
            high = high_freq / nyquist

            print(f"Bandpass filter: {low_freq} Hz - {high_freq} Hz")

            b, a = signal.butter(4, [low, high], btype='band')

            zi = signal.lfilter_zi(b, a)

            with wave.open(output_path, 'wb') as wf_out:
                wf_out.setnchannels(1)
                wf_out.setsampwidth(2)
                wf_out.setframerate(framerate)

                chunk_size = framerate * 10
                processed_frames = 0

                while processed_frames < nframes:
                    frames_to_read = min(chunk_size, nframes - processed_frames)
                    data = wf_in.readframes(frames_to_read)

                    if len(data) == 0:
                        break

                    samples = np.frombuffer(data, dtype=np.int16)

                    if nchannels > 1:
                        samples = samples.reshape(-1, nchannels)
                        samples = np.mean(samples, axis=1)

                    samples_float = samples.astype(np.float32)

                    filtered, zi = signal.lfilter(b, a, samples_float, zi=zi)

                    amp_factor = 10 ** (amp_db / 20)
                    amplified = filtered * amp_factor

                    max_val = np.max(np.abs(amplified))
                    if max_val > 32767:
                        amplified = amplified * (32767 / max_val)

                    amplified_int16 = amplified.astype(np.int16)
                    wf_out.writeframes(amplified_int16.tobytes())

                    processed_frames += frames_to_read

                    del samples, samples_float, filtered, amplified, amplified_int16
                    gc.collect()

        print(f"Amplified audio saved to: {output_path}")
    except wave.Error as e:
        if 'unknown format' in str(e):
            print(f"Converting IEEE Float format to PCM before amplification...")
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
                temp_pcm = tmp.name

            try:
                framerate, data = wavfile.read(input_path)

                if len(data.shape) == 2:
                    data = np.mean(data, axis=1)

                data_int16 = (data * 32767).astype(np.int16)
                wavfile.write(temp_pcm, framerate, data_int16)

                with wave.open(temp_pcm, 'rb') as wf_in:
                    nchannels = 1
                    sampwidth = 2
                    nframes = wf_in.getnframes()

                    low_freq = 80
                    nyquist = framerate / 2
                    high_freq = min(8000, int(nyquist * 0.9))

                    low = low_freq / nyquist
                    high = high_freq / nyquist

                    print(f"Bandpass filter: {low_freq} Hz - {high_freq} Hz")

                    b, a = signal.butter(4, [low, high], btype='band')

                    zi = signal.lfilter_zi(b, a)

                    with wave.open(output_path, 'wb') as wf_out:
                        wf_out.setnchannels(1)
                        wf_out.setsampwidth(2)
                        wf_out.setframerate(framerate)

                        chunk_size = framerate * 10
                        processed_frames = 0

                        while processed_frames < nframes:
                            frames_to_read = min(chunk_size, nframes - processed_frames)
                            data = wf_in.readframes(frames_to_read)

                            if len(data) == 0:
                                break

                            samples = np.frombuffer(data, dtype=np.int16)
                            samples_float = samples.astype(np.float32)

                            filtered, zi = signal.lfilter(b, a, samples_float, zi=zi)

                            amp_factor = 10 ** (amp_db / 20)
                            amplified = filtered * amp_factor

                            max_val = np.max(np.abs(amplified))
                            if max_val > 32767:
                                amplified = amplified * (32767 / max_val)

                            amplified_int16 = amplified.astype(np.int16)
                            wf_out.writeframes(amplified_int16.tobytes())

                            processed_frames += frames_to_read

                            del samples, samples_float, filtered, amplified, amplified_int16
                            gc.collect()

                print(f"Amplified audio saved to: {output_path}")
            finally:
                if os.path.exists(temp_pcm):
                    os.unlink(temp_pcm)
        else:
            raise

def extract_audio_to_timestamp(input_path, output_path, timestamp_str):
    """Extract audio based on timestamp.
    
    Supports two formats:
    - HH:MM:SS - extract from 0 to timestamp
    - HH:MM:SS-HH:MM:SS - extract between start and end timestamps
    """
    def parse_timestamp(ts):
        try:
            parts = ts.split(':')
            if len(parts) != 3:
                raise ValueError(f"Invalid timestamp format: {ts}")
            hours, minutes, seconds = map(int, parts)
            return hours * 3600 + minutes * 60 + seconds
        except ValueError:
            raise ValueError("Invalid timestamp format. Use HH:MM:SS or HH:MM:SS-HH:MM:SS")
    
    # Check if it's a range format
    if '-' in timestamp_str:
        parts = timestamp_str.split('-')
        if len(parts) != 2:
            raise ValueError("Invalid range format. Use HH:MM:SS-HH:MM:SS")
        
        start_timestamp, end_timestamp = parts
        start_seconds = parse_timestamp(start_timestamp)
        end_seconds = parse_timestamp(end_timestamp)
        
        if start_seconds >= end_seconds:
            raise ValueError("Start timestamp must be before end timestamp")
        
        total_start_seconds = start_seconds
        total_end_seconds = end_seconds
        range_desc = f"from {start_timestamp} to {end_timestamp}"
    else:
        # Single timestamp mode: from 0 to timestamp
        total_seconds = parse_timestamp(timestamp_str)
        total_start_seconds = 0
        total_end_seconds = total_seconds
        range_desc = f"from 0 to {timestamp_str}"

    try:
        with wave.open(input_path, 'rb') as wf_in:
            nchannels = wf_in.getnchannels()
            sampwidth = wf_in.getsampwidth()
            framerate = wf_in.getframerate()
            nframes = wf_in.getnframes()

            start_frame = min(framerate * total_start_seconds, nframes)
            end_frame = min(framerate * total_end_seconds, nframes)
            frames_to_extract = max(0, end_frame - start_frame)

            if frames_to_extract == 0:
                raise ValueError(f"No frames to extract in range {range_desc}")

            print(f"Extracting audio {range_desc} ({frames_to_extract / framerate:.2f}s) from {nframes / framerate:.2f}s audio...")

            with wave.open(output_path, 'wb') as wf_out:
                wf_out.setnchannels(nchannels)
                wf_out.setsampwidth(sampwidth)
                wf_out.setframerate(framerate)
                wf_out.setnframes(frames_to_extract)

                # Skip to start frame
                wf_in.setpos(int(start_frame))
                data = wf_in.readframes(int(frames_to_extract))
                wf_out.writeframes(data)
                del data
                gc.collect()

            print(f"Extracted to: {output_path}")
    except wave.Error as e:
        if 'unknown format' in str(e):
            print(f"Converting IEEE Float format to PCM...")
            framerate, data = wavfile.read(input_path)

            if len(data.shape) == 2:
                data = np.mean(data, axis=1)

            start_frame = min(framerate * total_start_seconds, len(data))
            end_frame = min(framerate * total_end_seconds, len(data))
            frames_to_extract = max(0, end_frame - start_frame)

            if frames_to_extract == 0:
                raise ValueError(f"No frames to extract in range {range_desc}")

            data = data[start_frame:end_frame]

            data_int16 = (data * 32767).astype(np.int16)
            wavfile.write(output_path, framerate, data_int16)

            print(f"Converted and extracted to: {output_path}")
        else:
            raise

def extract_first_minutes(input_path, output_path):
    """Extract first 2 minutes from audio file, handling both mono and stereo."""
    try:
        with wave.open(input_path, 'rb') as wf_in:
            nchannels = wf_in.getnchannels()
            sampwidth = wf_in.getsampwidth()
            framerate = wf_in.getframerate()
            nframes = wf_in.getnframes()

            frames_to_extract = framerate * 120
            frames_to_extract = min(nframes, frames_to_extract)

            print(f"Extracting first 2 minutes ({frames_to_extract / framerate:.2f}s) from {nframes / framerate:.2f}s audio...")

            with wave.open(output_path, 'wb') as wf_out:
                wf_out.setnchannels(nchannels)
                wf_out.setsampwidth(sampwidth)
                wf_out.setframerate(framerate)
                wf_out.setnframes(frames_to_extract)

                data = wf_in.readframes(int(frames_to_extract))
                wf_out.writeframes(data)
                del data
                gc.collect()

            print(f"Extracted to: {output_path}")
    except wave.Error as e:
        if 'unknown format' in str(e):
            print(f"Converting IEEE Float format to PCM...")
            framerate, data = wavfile.read(input_path)

            if len(data.shape) == 2:
                data = np.mean(data, axis=1)

            frames_to_extract = framerate * 120
            frames_to_extract = min(len(data), frames_to_extract)
            data = data[:frames_to_extract]

            data_int16 = (data * 32767).astype(np.int16)
            wavfile.write(output_path, framerate, data_int16)

            print(f"Converted and extracted to: {output_path}")
        else:
            raise

def transcribe_audio(audio_path, output_path='output.txt', demo=False, amp_db=None, cut_timestamp=None, post_process=False):
    if not os.path.exists('model'):
        print("Error: Model directory 'model/' not found")
        sys.exit(1)

    if not os.path.exists(audio_path):
        print(f"Error: Audio file '{audio_path}' not found")
        sys.exit(1)

    input_file = audio_path
    temp_files = []

    if cut_timestamp is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
            cut_file = tmp.name
            temp_files.append(cut_file)

        try:
            extract_audio_to_timestamp(audio_path, cut_file, cut_timestamp)
            input_file = cut_file
            print(f"Processing audio using cut parameter: {cut_timestamp}")
        except Exception as e:
            print(f"Error creating cut file: {e}")
            os.unlink(cut_file)
            sys.exit(1)
    elif demo:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
            demo_file = tmp.name
            temp_files.append(demo_file)

        try:
            extract_first_minutes(audio_path, demo_file)
            input_file = demo_file
            print("Running in DEMO mode - processing first 2 minutes only")
        except Exception as e:
            print(f"Error creating demo file: {e}")
            os.unlink(demo_file)
            sys.exit(1)

    if amp_db is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
            amp_file = tmp.name
            temp_files.append(amp_file)

        try:
            amplify_speech(input_file, amp_file, amp_db)
            input_file = amp_file
        except Exception as e:
            print(f"Error amplifying audio: {e}")
            for f in temp_files:
                if os.path.exists(f):
                    os.unlink(f)
            sys.exit(1)

    if post_process:
        from llm_postprocessor import LLMPostProcessor
        processor = LLMPostProcessor()
        if not processor.is_available():
            print("LLM: Post-processing unavailable, will return raw text")
            post_process = False
        else:
            print("LLM: Post-processing enabled")

    print("Loading model...")
    transcriber = Transcriber()

    print(f"Transcribing {input_file}...")
    text = transcriber.transcribe(input_file)

    print(f"Text: {text[:100]}...")

    text_to_save = text

    if post_process:
        print("\nStarting LLM post-processing...")

        def post_progress_callback(progress, stage):
            sys.stdout.write(f"\rLLM Post-processing... {progress}%")
            sys.stdout.flush()

        post_processed_text, error = transcriber.post_process_text(text, post_progress_callback)
        sys.stdout.write("\rLLM Post-processing... 100%\n")
        sys.stdout.flush()

        if error:
            print(f"WARNING: {error}")
            print("Using raw transcription for output.")
        else:
            print(f"Post-processed: {post_processed_text[:100]}...")
            text_to_save = post_processed_text

    # Save to output file (post-processed or raw)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text_to_save)
    print(f"Text saved to {output_path}")

    for f in temp_files:
        if os.path.exists(f):
            os.unlink(f)

    gc.collect()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Transcribe WAV audio files to text using Vosk Russian model')
    parser.add_argument('audio_file', help='Input WAV audio file')
    parser.add_argument('output_file', nargs='?', default='output.txt', help='Output text file (default: output.txt)')
    parser.add_argument('--demo', action='store_true', help='Process only first 2 minutes of audio for testing')
    parser.add_argument('--cut', type=str, metavar='TIMESTAMP', help='Cut audio. Format: HH:MM:SS (0 to timestamp) or HH:MM:SS-HH:MM:SS (range between timestamps)')
    parser.add_argument('--amp', type=float, metavar='DB', help='Amplify human speech frequencies by DB decibels (e.g., --amp 10 for +10dB)')
    parser.add_argument('--post-process', action='store_true', help='Post-process transcribed text with LLM to restore punctuation and capitalization')

    args = parser.parse_args()

    transcribe_audio(args.audio_file, args.output_file, args.demo, args.amp, args.cut, args.post_process)
