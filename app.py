import os
import uuid
import tempfile
import threading
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
from transcription_worker import TranscriptionWorker
from transcribe import transcribe_audio, extract_first_minutes, extract_audio_to_timestamp, amplify_speech

app = Flask(__name__)
app.config['SECRET_KEY'] = 'speech-to-text-secret'
socketio = SocketIO(app, cors_allowed_origins="*")

worker = TranscriptionWorker()

transcription_active = False
transcription_thread = None
cancel_requested = False


@app.route('/')
def index():
    return render_template('index.html')


@socketio.on('connect')
def handle_connect():
    emit('status', {'active': transcription_active})


@socketio.on('cancel')
def handle_cancel():
    global cancel_requested
    if transcription_active:
        cancel_requested = True
        emit('status', {'active': False, 'cancelled': True})


@socketio.on('live_start')
def handle_live_start():
    session_id = request.sid
    try:
        worker.create_live_session(session_id, sample_rate=16000)
        emit('live_started')
    except Exception as e:
        emit('live_error', {'error': str(e)})


@socketio.on('live_audio_chunk')
def handle_live_audio_chunk(data):
    session_id = request.sid
    session = worker.get_live_session(session_id)
    if session is None:
        emit('live_error', {'error': 'No active session'})
        return

    results = session.process_chunk(data)
    for r in results:
        if r['type'] == 'partial':
            emit('live_partial_result', {'text': r['text']})
        elif r['type'] == 'final':
            emit('live_final_result', {
                'text': r['text'],
                'full_text': session.get_full_text(),
            })


@socketio.on('live_stop')
def handle_live_stop():
    session_id = request.sid
    session = worker.remove_live_session(session_id)
    if session is None:
        emit('live_error', {'error': 'No active session'})
        return

    full_text = session.finalize()
    emit('live_stopped', {'text': full_text})


@socketio.on('llm_post_process')
def handle_llm_post_process(data):
    text = data.get('text', '')
    if not text:
        emit('llm_post_process_error', {'error': 'No text to process'})
        return

    from llm_postprocessor import LLMPostProcessor
    processor = LLMPostProcessor()

    if not processor.is_available():
        emit('llm_post_process_error', {'error': 'LLM service unavailable'})
        return

    def post_progress_callback(progress):
        emit('progress', {
            'progress': progress,
            'speed': 0,
            'ram': 0,
            'swap': 0,
            'stage': 'post-process'
        })
        return True

    try:
        processed_text, error = processor.post_process(text, post_progress_callback)
        if error:
            emit('log', {'message': f'WARNING: {error}'})
        emit('llm_post_process_result', {'text': processed_text, 'warning': error})
    except Exception as e:
        emit('llm_post_process_error', {'error': str(e)})


@app.route('/transcribe', methods=['POST'])
def transcribe():
    global transcription_active, transcription_thread, cancel_requested

    if transcription_active:
        return jsonify({'success': False, 'error': 'Transcription already in progress'}), 400

    if 'audio' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'}), 400

    file = request.files['audio']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400

    if not file.filename.lower().endswith('.wav'):
        return jsonify({'success': False, 'error': 'File must be .wav format'}), 400

    demo = request.form.get('demo', 'false').lower() == 'true'
    cut_enabled = request.form.get('cut_enabled', 'false').lower() == 'true'
    cut_timestamp = request.form.get('cut_timestamp', '') if cut_enabled else None
    amp_str = request.form.get('amp', '')
    amp_db = float(amp_str) if amp_str else None
    post_process = request.form.get('post_process', 'false').lower() == 'true'

    cancel_requested = False
    transcription_active = True

    def progress_callback(progress, speed, ram, swap, stage='transcribe'):
        if cancel_requested:
            return False
        socketio.emit('progress', {
            'progress': progress,
            'speed': speed,
            'ram': ram,
            'swap': swap,
            'stage': stage
        })
        return True

    def run_transcription(tmp_path):
        global transcription_active, cancel_requested
        text = None
        error = None

        should_post_process = post_process
        if should_post_process:
            socketio.emit('log', {'message': 'LLM: Checking availability...'})
            from llm_postprocessor import LLMPostProcessor
            processor = LLMPostProcessor()
            if not processor.is_available():
                socketio.emit('log', {'message': 'LLM: Post-processing unavailable, will return raw text'})
                should_post_process = False
            else:
                socketio.emit('log', {'message': 'LLM: Post-processing enabled'})

        try:
            input_file = None
            temp_files = [tmp_path]

            try:
                if cut_timestamp:
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
                        cut_file = tmp.name
                        temp_files.append(cut_file)
                    extract_audio_to_timestamp(tmp_path, cut_file, cut_timestamp)
                    input_file = cut_file
                elif demo:
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
                        demo_file = tmp.name
                        temp_files.append(demo_file)
                    extract_first_minutes(tmp_path, demo_file)
                    input_file = demo_file
                else:
                    input_file = tmp_path

                if amp_db is not None:
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
                        amp_file = tmp.name
                        temp_files.append(amp_file)
                    amplify_speech(input_file, amp_file, amp_db)
                    input_file = amp_file

                worker._ensure_model()
                from transcriber import Transcriber
                transcriber = Transcriber(model=worker.model)
                text = transcriber.transcribe_with_progress(input_file, progress_callback)

                if cancel_requested:
                    socketio.emit('status', {'active': False, 'cancelled': True})
                    return

                if should_post_process:
                    socketio.emit('log', {'message': 'LLM: Starting post-processing...'})
                    def post_progress_callback(progress):
                        if cancel_requested:
                            return False
                        socketio.emit('progress', {
                            'progress': progress,
                            'speed': 0,
                            'ram': 0,
                            'swap': 0,
                            'stage': 'post-process'
                        })
                        return True

                    try:
                        text, post_error = transcriber.post_process_text(text, post_progress_callback)
                        socketio.emit('log', {'message': 'LLM: Post-processing completed'})
                    except Exception as e:
                        socketio.emit('log', {'message': f'LLM ERROR: {str(e)}'})
                        import traceback
                        socketio.emit('log', {'message': f'LLM Traceback: {traceback.format_exc()}'})
                        post_error = str(e)

                    if post_error:
                        socketio.emit('log', {'message': f'WARNING: {post_error}'})
                        socketio.emit('log', {'message': 'Using raw transcription for output.'})

                    if cancel_requested:
                        socketio.emit('status', {'active': False, 'cancelled': True})
                        return

                socketio.emit('result', {'success': True, 'text': text})
                socketio.emit('status', {'active': False})

            finally:
                for f in temp_files:
                    if os.path.exists(f):
                        os.unlink(f)

        except ValueError as e:
            error = str(e)
            socketio.emit('result', {'success': False, 'error': error})
            socketio.emit('status', {'active': False})
        except Exception as e:
            error = f'Transcription error: {str(e)}'
            socketio.emit('result', {'success': False, 'error': error})
            socketio.emit('status', {'active': False})
        finally:
            transcription_active = False

    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
        tmp_path = tmp.name
        file.save(tmp_path)

    transcription_thread = threading.Thread(target=run_transcription, args=(tmp_path,))
    transcription_thread.daemon = True
    transcription_thread.start()

    socketio.emit('status', {'active': True})

    return jsonify({'success': True, 'message': 'Transcription started'})


if __name__ == '__main__':
    import os as _os
    if _os.environ.get('WERKZEUG_RUN_MAIN') == 'true' or not app.debug:
        worker.start()
    try:
        socketio.run(app, host='0.0.0.0', port=8001, debug=True, use_reloader=False)
    finally:
        worker.stop()
