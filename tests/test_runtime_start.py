"""Starting one runtime repeatedly must not allocate duplicate native resources."""

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from isaret_koprusu.application.runtime import LocalRuntime


class RuntimeStartTests(unittest.TestCase):
    def test_repeated_and_concurrent_start_loads_each_factory_once(self):
        counts = {"sign": 0, "speech": 0, "closed": 0}
        lock = threading.Lock()

        class Resource:
            def close(self):
                with lock:
                    counts["closed"] += 1

        def factory(name):
            with lock:
                counts[name] += 1
            return Resource()

        runtime = LocalRuntime(lambda: factory("sign"), lambda: factory("speech"))
        try:
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(lambda _: runtime.start(), range(20)))
            for _ in range(100):
                if runtime.status()["speech"] == "ready":
                    break
                time.sleep(0.01)
            for _ in range(10):
                runtime.start()
            self.assertEqual(counts["sign"], 1)
            self.assertEqual(counts["speech"], 1)
        finally:
            runtime.close()
        self.assertEqual(counts["closed"], 2)

    def test_closed_runtime_cannot_be_started(self):
        runtime = LocalRuntime(lambda: None, lambda: None)
        runtime.close()
        with self.assertRaises(RuntimeError):
            runtime.start()
