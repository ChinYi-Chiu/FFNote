import unittest
from unittest.mock import Mock, patch

import requests
from fastapi.testclient import TestClient

from core.guard import Budget, Guard, active, manage
from core.ollama import chat
from core.resources import limits, threads
from whisper_server import server
from whisper_server.hardware import server_guard


def machine(ram=7000, free=16000):
    return {
        "ram": ram,
        "total": 16384,
        "gpus": [{"index": 0, "total": 24576, "free": free}] if free else [],
    }


def api(resident=0, weight=5000):
    def lookup(url, **kwargs):
        item = {"name": "demo", "size": weight << 20, "size_vram": resident << 20}
        rows = [] if url.endswith("/ps") and not resident else [item]
        res = Mock()
        res.json.return_value = {"models": rows}
        return res

    return lookup


class GuardTest(unittest.TestCase):
    @patch("core.guard.snapshot", return_value=machine())
    @patch("core.guard.requests.get", side_effect=api())
    @patch("core.ollama.requests.post")
    def test_job_scope_and_ttl(self, post, get, probe):
        with manage(Budget()):
            chat("", {"model": "demo"}, 90)
            payload = post.call_args.kwargs["json"]
            self.assertEqual(payload["keep_alive"], "5s")
            self.assertEqual(payload["options"]["num_ctx"], 8192)
        self.assertIsNone(active.get())
        with manage(Budget("背景模式")):
            chat("", {"model": "demo"}, 90)
            self.assertEqual(post.call_args.kwargs["json"]["options"]["num_ctx"], 4096)
        with limits(budget=Budget("背景模式")):
            self.assertLessEqual(threads.get(), 4)
        self.assertEqual(threads.get(), 0)

    @patch("core.guard.snapshot", return_value=machine(12000, 6000))
    @patch("core.guard.requests.get", side_effect=api())
    @patch("core.ollama.requests.post")
    def test_cap_cpu_or_refuse(self, post, get, probe):
        with manage(Budget(cap=2048)):
            chat("", {"model": "demo"}, 90)
            self.assertEqual(post.call_args.kwargs["json"]["options"]["num_gpu"], 0)
        probe.return_value = machine(2100, 6000)
        with manage(Budget(cap=2048)), self.assertRaises(requests.RequestException):
            chat("", {"model": "demo"}, 90)
        post.assert_called_once()

    @patch("core.guard.snapshot", return_value=machine())
    @patch("core.guard.requests.get", side_effect=api(6000))
    @patch("core.ollama.requests.post")
    def test_resident_and_over_budget(self, post, get, probe):
        with manage(Budget()):
            chat("", {"model": "demo"}, 90)
            self.assertNotIn("keep_alive", post.call_args.kwargs["json"])
        with manage(Budget(cap=4096)), self.assertRaises(requests.RequestException):
            chat("", {"model": "demo"}, 90)
        post.assert_called_once()

    @patch("core.guard.snapshot", return_value=machine(100))
    @patch("core.remote_whisper.request", return_value=machine())
    @patch("core.guard.requests.get", side_effect=api())
    def test_remote_opt_in(self, get, probe, local):
        with manage(Budget(), "http://host:8000", "secret"):
            active.get().plan("http://host:11434", "demo")
            probe.assert_not_called()
        with manage(Budget(shared=True), "http://host:8000", "secret"):
            active.get().plan("http://host:11434", "demo")
            probe.assert_called_once_with(
                "http://host:8000", "secret", "/resources", timeout=(2, 3)
            )
        with (
            manage(Budget(shared=True), "http://other:8000", "secret"),
            self.assertRaises(ValueError),
        ):
            active.get().plan("http://host:11434", "demo")
        local.assert_not_called()

    @patch("core.guard.snapshot", return_value=machine())
    def test_whisper_guard(self, probe):
        g = Guard(Budget(cap=2048), "", "")
        self.assertEqual(g.whisper_device("large-v3", True), "cpu")
        self.assertEqual(g.whisper_device("small", True), "cuda")
        probe.return_value = machine(900, 0)
        with self.assertRaises(ValueError):
            g.whisper_device("small", False)

    @patch("whisper_server.hardware.snapshot", return_value=machine(9000, 1100))
    def test_server_refusal(self, probe):
        with self.assertRaises(MemoryError):
            server_guard("medium", False)

    @patch.object(server, "TOKEN", "abc")
    @patch.object(server, "snapshot", return_value=machine())
    def test_resources_auth(self, probe):
        with TestClient(server.app) as client:
            self.assertEqual(client.get("/resources").status_code, 401)
            res = client.get("/resources", headers={"Authorization": "Bearer abc"})
            self.assertEqual(res.json()["ram"], 7000)
            self.assertNotIn("abc", res.text)

    def test_unload(self):
        previous = Mock()
        with patch.object(server, "model", previous), patch.object(server, "loaded", "medium"):
            server.unload()
            server.unload()
            previous.model.unload_model.assert_called_once()
            self.assertIsNone(server.loaded)

    @patch("core.guard.snapshot", side_effect=[machine(), machine(700)])
    @patch("core.guard.requests.get", side_effect=api())
    @patch("core.ollama.requests.post")
    def test_recheck_after_load(self, post, get, probe):
        with manage(Budget()):
            chat("", {"model": "demo"}, 40)
            with self.assertRaisesRegex(requests.RequestException, "RAM"):
                chat("", {"model": "demo"}, 40)
        post.assert_called_once()

    @patch("whisper_server.hardware.snapshot", return_value=machine())
    def test_server_enforces_stricter_client_limit(self, probe):
        with self.assertRaises(MemoryError):
            server_guard("medium", False, cap=1024)
        with self.assertRaises(MemoryError):
            server_guard("medium", True, reserve_ram=9000)

    @patch("core.guard.snapshot", side_effect=[machine(), machine(7000, 10000)])
    def test_whisper_measure_after_load(self, probe):
        g = Guard(Budget(cap=4096), "", "")
        self.assertEqual(g.whisper_device("medium", True), "cuda")
        with self.assertRaisesRegex(ValueError, "顯存"):
            g.check_whisper("cuda")

    @patch("core.guard.snapshot", return_value=machine())
    @patch("core.guard.time.sleep")
    @patch("core.guard.requests.get")
    def test_restart_during_probe(self, get, sleep, probe):
        get.side_effect = [requests.ConnectionError(), api()("/ps"), api()("/tags")]
        with manage(Budget(cap=9000)):
            self.assertEqual(active.get().plan("http://localhost", "demo")["num_ctx"], 8192)
        sleep.assert_called_once_with(3)

    @patch("core.guard.requests.get")
    @patch("core.ollama.requests.post")
    def test_unmanaged_remote_preserves_options(self, post, get):
        payload = {"model": "demo", "options": {"num_ctx": 4096}}
        with manage(Budget()):
            chat("http://other:11434", payload, 10)
        get.assert_not_called()
        self.assertEqual(post.call_args.kwargs["json"], payload)
