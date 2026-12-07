"""Disk cache for OpenAI Responses API calls.

Every response is appended to a JSONL file as soon as it is received, keyed by a
hash of the full request (model, parameters and input). Re-running a script
therefore only calls the API for requests that are not cached yet, e.g. after a
crash or after changing a prompt or an input definition.

To force a request to be re-run, delete its line from the cache file (each line
also stores the request), or delete the whole file to re-run everything.
"""
import hashlib
import json
import os
import threading

DEFAULT_CACHE_PATH = "cache/openai_responses.jsonl"


class CachedOpenAI:
    def __init__(self, client, cache_path=DEFAULT_CACHE_PATH):
        self.client = client
        self.cache_path = cache_path
        self.cache = {}
        self.hits = 0
        self.misses = 0
        self.lock = threading.Lock()  # the experiments call the cache from several threads
        self.in_flight = {}  # key -> Event, so identical concurrent requests call the API only once
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # e.g. a line cut off by a crash
                    self.cache[entry["key"]] = entry["response"]
            # After a crash mid-write, start new entries on a fresh line
            with open(cache_path, "rb+") as f:
                f.seek(0, os.SEEK_END)
                if f.tell() > 0:
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b"\n":
                        f.write(b"\n")

    @staticmethod
    def _key(request):
        payload = json.dumps(request, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def create(self, cache_tag=None, **request):
        """Same arguments as client.responses.create(); returns the output text.

        cache_tag (not sent to the API) stores several responses to the same request
        separately, e.g. repeated samples: cache_tag="sample-3".
        """
        key = self._key(request if cache_tag is None else {**request, "_cache_tag": cache_tag})
        while True:
            with self.lock:
                if key in self.cache:
                    self.hits += 1
                    return self.cache[key]
                event = self.in_flight.get(key)
                if event is None:
                    event = self.in_flight[key] = threading.Event()
                    break
            # Another thread is already sending this request: wait for its response
            # (if that call fails, this thread tries itself in the next loop iteration)
            event.wait()

        try:
            text = self.client.responses.create(**request).output_text
            entry = {"key": key, "request": request, "response": text}
            if cache_tag is not None:
                entry["cache_tag"] = cache_tag
            with self.lock:
                self.misses += 1
                self.cache[key] = text
                os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return text
        finally:
            with self.lock:
                self.in_flight.pop(key, None)
            event.set()

    def stats(self):
        return f"cache hits: {self.hits}, new API calls: {self.misses}"
