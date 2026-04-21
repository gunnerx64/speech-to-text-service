import os
import re
import requests
from dotenv import load_dotenv

load_dotenv()


class LLMPostProcessor:
    def __init__(self):
        self.api_url = os.getenv('LLM_API_URL', '')
        self.model_name = os.getenv('LLM_MODEL_NAME', '')
        self.context_length = int(os.getenv('LLM_CONTEXT_LENGTH', '4096'))
        self.timeout = int(os.getenv('LLM_TIMEOUT', '120'))
        self._api_url_with_v1 = None
        self._available = None

    @property
    def api_url_with_v1(self):
        if self._api_url_with_v1 is None and self.api_url:
            url = self.api_url.rstrip('/')
            if not url.endswith('/v1'):
                url += '/v1'
            self._api_url_with_v1 = url
        return self._api_url_with_v1

    def is_available(self):
        if self._available is not None:
            return self._available

        if not self.api_url or not self.model_name:
            self._available = False
            return False

        try:
            response = requests.get(f"{self.api_url_with_v1}/models", timeout=5)
            if response.status_code == 200:
                models = response.json().get('data', [])
                model_ids = [m.get('id', '') for m in models]
                self._available = any(self.model_name in mid for mid in model_ids)
                if not self._available:
                    print(f"LLM: Model '{self.model_name}' not found. Available: {model_ids}")
                return self._available
        except requests.RequestException as e:
            print(f"LLM: Cannot reach API at {self.api_url_with_v1}: {e}")

        self._available = False
        return False

    def get_context_length(self):
        if self.context_length != 4096:
            print(f"LLM: Using configured context length: {self.context_length} tokens")
            return self.context_length

        try:
            response = requests.get(f"{self.api_url_with_v1}/models", timeout=5)
            if response.status_code == 200:
                models = response.json().get('data', [])
                for model in models:
                    if model.get('id', '') == self.model_name:
                        context_length = model.get('context_length', 0)
                        if context_length:
                            print(f"LLM: Model context length: {context_length} tokens")
                            return context_length
                        break
        except requests.RequestException:
            pass

        print(f"LLM: Using default context length of 4096 tokens")
        return 4096

    def chunk_text(self, text, max_chunk_tokens):
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0

        avg_tokens_per_word = 1.3
        max_words_per_chunk = int(max_chunk_tokens / avg_tokens_per_word)

        for word in words:
            if current_length + 1 > max_words_per_chunk and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [word]
                current_length = 1
            else:
                current_chunk.append(word)
                current_length += 1

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    def extract_result_text(self, response_text):
        response_text = response_text.strip()

        patterns = [
            r'<\|.*?\|>',
            r'<思考>.*?</思考>',
            r'<thought>.*?</thought>',
            r'```.*?```',
        ]

        for pattern in patterns:
            response_text = re.sub(pattern, '', response_text, flags=re.DOTALL)

        response_text = re.sub(r'\n{3,}', '\n\n', response_text)
        response_text = re.sub(r' {2,}', ' ', response_text)

        return response_text.strip()

    def post_process(self, text, progress_callback=None):
        if not self.is_available():
            print("LLM: Post-processing unavailable, returning raw text")
            return text, "LLM service unavailable"

        context_length = self.get_context_length()
        chunk_size = context_length // 2

        chunks = self.chunk_text(text, chunk_size)
        total_chunks = len(chunks)
        print(f"LLM: Split text into {total_chunks} chunks (max {chunk_size} tokens each)")

        processed_chunks = []
        had_errors = False
        prompt_template = (
            "Context: given raw Russian text came after speech-to text operation, e.g. no punctuation, "
            "no upper-case leading sentences."
            "Task: restore punctuation and upper-case first char in sentences. "
            "Replace punctuation words to characters (e.g. 'запятая' = ',', 'точка с запятой' = ';'."
            "Replace word numbers to numeric values (e.g. 'триста шестьдесят' = '360')."
            "Replace english spoken words back to English (e.g. 'ю' = 'u')."
            "Do not use markdown, return only post-processed text."
        )

        for i, chunk in enumerate(chunks):
            chunk_progress = int(((i + 1) / total_chunks) * 100)

            full_prompt = f"{prompt_template}\n\nText: {chunk}"

            try:
                print(f"LLM: Requesting post-processing for chunk {i+1}/{total_chunks}...")
                response = requests.post(
                    f"{self.api_url_with_v1}/chat/completions",
                    json={
                        "model": self.model_name,
                        "messages": [
                            {"role": "user", "content": full_prompt}
                        ],
                        "temperature": 0.3
                    },
                    timeout=self.timeout
                )
                print(f"LLM: Response status: {response.status_code}")

                if response.status_code == 200:
                    result = response.json()
                    content = result.get('choices', [{}])[0].get('message', {}).get('content', '')
                    processed_text = self.extract_result_text(content)
                    processed_chunks.append(processed_text)
                    print(f"LLM: Chunk {i+1} processed, text length: {len(processed_text)}")

                    if progress_callback:
                        progress_callback(chunk_progress)
                else:
                    print(f"LLM: API error {response.status_code}: {response.text}")
                    processed_chunks.append(chunk)
                    had_errors = True

            except requests.Timeout as e:
                print(f"LLM: Request timeout for chunk {i+1}: {e}")
                processed_chunks.append(chunk)
                had_errors = True
            except requests.RequestException as e:
                print(f"LLM: Request failed for chunk {i+1}: {e}")
                processed_chunks.append(chunk)
                had_errors = True

            except (KeyError, IndexError) as e:
                print(f"LLM: Response parsing error for chunk {i+1}: {e}")
                processed_chunks.append(chunk)
                had_errors = True
            except Exception as e:
                print(f"LLM: Unexpected error for chunk {i+1}: {e}")
                import traceback
                print(f"LLM: Traceback: {traceback.format_exc()}")
                processed_chunks.append(chunk)
                had_errors = True

        result_text = ' '.join(processed_chunks)
        
        if had_errors:
            error_msg = "LLM post-processing partially failed (using raw text for failed chunks)"
            return result_text, error_msg
        else:
            return result_text, None
