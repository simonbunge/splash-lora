import http.client
import json
import tempfile
from pathlib import Path
from unittest import mock

from dev.tests.server.test_sampling import GENERATION_APIS
from dev.tests.server_fixtures import (
    FakeRuntime,
    HarnessTestCase,
    Plan,
    anthropic_body,
    chat_body,
)
from server.errors import APIError
from server.protocol import AdapterCommandKind


def model_fields(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "model":
                yield item
            else:
                yield from model_fields(item)
    elif isinstance(value, list):
        for item in value:
            yield from model_fields(item)


class AdapterModelTests(HarnessTestCase):
    def test_catalog_uses_current_native_registry_and_propagates_errors(self):
        harness = self.harness()
        registry = {"owner/adapter": "v1"}
        harness.server.lora_root = Path("/")

        def command(operation, *args, **kwargs):
            self.assertEqual(operation, AdapterCommandKind.LIST)
            return {
                "adapters": [{"name": k, "version": v} for k, v in registry.items()]
            }

        with mock.patch.object(harness.backend, "adapter_command", side_effect=command):
            status, _, payload = harness.request("GET", "/v1/models")
            self.assertEqual(status, 200)
            models = json.loads(payload)["data"]
            self.assertIn("test-model", [m["id"] for m in models])
            self.assertIn("owner/adapter", [m["id"] for m in models])
            status, _, payload = harness.request("GET", "/v1/models/owner/adapter")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(payload)["root"], "test-model")
            registry.clear()
            self.assertEqual(harness.request("GET", "/v1/models/owner/adapter")[0], 404)
            self.assertEqual(harness.request("GET", "/v1/models/test-model")[0], 200)
        with mock.patch.object(
            harness.backend, "adapter_command", side_effect=APIError(503, "unavailable")
        ):
            self.assertEqual(harness.request("GET", "/v1/models")[0], 503)
            self.assertEqual(harness.request("GET", "/v1/models/test-model")[0], 200)
            self.assertEqual(harness.request("GET", "/v1/models/other")[0], 503)

    def test_model_selects_and_echoes_on_all_generation_apis(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        commands = []
        harness.server.lora_root = Path("/")

        def command(operation, name="", **kwargs):
            commands.append((operation, name, kwargs["lease"]))
            return {"version": "one"} if operation == AdapterCommandKind.PIN else {}

        with mock.patch.object(harness.backend, "adapter_command", side_effect=command):
            for api, (path, body) in GENERATION_APIS.items():
                for streaming in (False, True):
                    with self.subTest(api=api, streaming=streaming):
                        status, _, payload = harness.request_and_wait(
                            "POST", path, body(model="owner/adapter", stream=streaming)
                        )
                        self.assertEqual(status, 200, payload)
                        if streaming:
                            events = [
                                json.loads(line[6:])
                                for line in payload.decode().splitlines()
                                if line.startswith("data: ") and line[6:] != "[DONE]"
                            ]
                            models = [
                                model
                                for event in events
                                for model in model_fields(event)
                            ]
                            self.assertTrue(models)
                            self.assertTrue(
                                all(model == "owner/adapter" for model in models)
                            )
                        else:
                            self.assertEqual(
                                json.loads(payload)["model"], "owner/adapter"
                            )
                        pin, release = commands[-2:]
                        self.assertEqual(
                            pin[:2], (AdapterCommandKind.PIN, "owner/adapter")
                        )
                        self.assertEqual(
                            release, (AdapterCommandKind.RELEASE, "", pin[2])
                        )
                        self.assertEqual(
                            runtime.requests[-1].frame.adapter_lease, pin[2]
                        )
                        self.assertEqual(runtime.requests[-1].frame.adapter, "")

    def test_conflicts_missing_and_static_models(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        calls = []
        harness.server.lora_root = Path("/")
        harness.app.model_names = (*harness.app.model_names, "static-alias")

        def command(operation, name="", **kwargs):
            calls.append((operation, name))
            if operation == AdapterCommandKind.PIN:
                return (
                    {"error": "unknown adapter: " + name}
                    if name == "missing"
                    else {"version": "v1"}
                )
            return {}

        with mock.patch.object(harness.backend, "adapter_command", side_effect=command):
            for explicit in ("base", "other"):
                self.assertEqual(
                    harness.request(
                        "POST",
                        "/v1/chat/completions",
                        chat_body(model="adapter", lora_adapter=explicit),
                    )[0],
                    400,
                )
            self.assertEqual(calls, [])
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", chat_body(model="static-alias")
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(payload)["model"], "test-model")
            self.assertEqual(calls, [])
            self.assertEqual(
                harness.request(
                    "POST", "/tokenize", {"model": "base", "text": "hello"}
                )[0],
                404,
            )
            self.assertEqual(
                harness.request(
                    "POST", "/v1/chat/completions", chat_body(model="missing")
                )[0],
                404,
            )
            self.assertEqual(
                harness.request_and_wait(
                    "POST",
                    "/v1/chat/completions",
                    chat_body(model="adapter", lora_adapter="adapter"),
                )[0],
                200,
            )
            status, _, payload = harness.request_and_wait(
                "POST", "/v1/chat/completions", chat_body(lora_adapter="adapter")
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(payload)["model"], "test-model")

    def test_replacement_and_unload_do_not_change_inflight_pin(self):
        plan = Plan([[4]], block=True)
        runtime = FakeRuntime(plan)
        harness = self.harness(runtime)
        registry = {"adapter": "old"}
        leases = {}
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "new").mkdir()
        harness.server.lora_root = root.resolve()

        def command(operation, name="", *args, **kwargs):
            lease = kwargs.get("lease", 0)
            if operation == AdapterCommandKind.PIN:
                if name not in registry:
                    return {"error": "unknown adapter: " + name}
                leases[lease] = registry[name]
                return {"version": registry[name]}
            if operation == AdapterCommandKind.RELEASE:
                leases.pop(lease)
                return {}
            if operation == AdapterCommandKind.LIST:
                return {
                    "adapters": [{"name": k, "version": v} for k, v in registry.items()]
                }
            if operation == AdapterCommandKind.REGISTER:
                registry[name] = Path(args[0]).name
                return {"name": name, "version": registry[name]}
            if operation == AdapterCommandKind.UNLOAD:
                del registry[name]
                return {}
            raise AssertionError(operation)

        with mock.patch.object(harness.backend, "adapter_command", side_effect=command):
            connection, response = harness.open_stream(
                "/v1/chat/completions", chat_body(model="adapter", stream=True)
            )
            self.addCleanup(connection.close)
            self.addCleanup(response.close)
            self.addCleanup(plan.release.set)
            self.assertEqual(response.status, 200)
            self.assertTrue(plan.started.wait(1))
            lease = runtime.requests[0].frame.adapter_lease
            self.assertEqual(
                harness.request(
                    "POST", "/v1/adapters", {"name": "adapter", "path": "new"}
                )[0],
                200,
            )
            self.assertEqual(
                harness.request(
                    "POST", "/v1/chat/completions", chat_body(model="adapter")
                )[0],
                200,
            )
            self.assertNotEqual(runtime.requests[1].frame.adapter_lease, lease)
            self.assertEqual(leases[lease], "old")
            self.assertEqual(
                harness.request("POST", "/v1/adapters/unload", {"name": "adapter"})[0],
                200,
            )
            self.assertEqual(harness.request("GET", "/v1/models/adapter")[0], 404)
            self.assertEqual(
                harness.request(
                    "POST", "/v1/chat/completions", chat_body(model="adapter")
                )[0],
                404,
            )
            self.assertEqual(leases[lease], "old")
            plan.release.set()
            self.assertIn(b'"adapter"', response.read())
            self.assertTrue(harness.server.connections.idle.wait(2))

    def test_disabled_management_does_not_query_native_registry(self):
        harness = self.harness()
        with mock.patch.object(harness.backend, "adapter_command") as command:
            self.assertEqual(harness.request("GET", "/v1/models")[0], 200)
            self.assertEqual(harness.request("GET", "/v1/models/missing")[0], 404)
            self.assertEqual(
                harness.request(
                    "POST", "/tokenize", {"model": "missing", "text": "hello"}
                )[0],
                404,
            )
            command.assert_not_called()

    def test_nonstring_models_keep_dialect_validation(self):
        harness = self.harness()
        for root in (None, Path("/")):
            harness.server.lora_root = root
            with mock.patch.object(harness.backend, "adapter_command") as command:
                for value in (12, {}, []):
                    with self.subTest(root=root, value=value):
                        status, _, _ = harness.request(
                            "POST", "/v1/messages", anthropic_body(model=value)
                        )
                        self.assertEqual(status, 400)
                        status, _, _ = harness.request(
                            "POST",
                            "/v1/systemone",
                            {"model": value, "state": {}, "questions": {}},
                        )
                        self.assertEqual(status, 422)
                command.assert_not_called()

    def test_dynamic_catalog_responses_are_not_cacheable(self):
        harness = self.harness()
        harness.server.lora_root = Path("/")
        with mock.patch.object(
            harness.backend, "adapter_command", return_value={"adapters": []}
        ):
            for method in ("GET", "HEAD"):
                for path, expected in (
                    ("/v1/models", 200),
                    ("/v1/models/test-model", 200),
                    ("/v1/models/missing", 404),
                ):
                    with self.subTest(method=method, path=path):
                        connection = http.client.HTTPConnection(
                            *harness.server.server_address, timeout=3
                        )
                        connection.request(method, path)
                        response = connection.getresponse()
                        self.assertEqual(response.status, expected)
                        self.assertEqual(
                            response.getheader("Cache-Control"), "no-store"
                        )
                        response.read()
                        connection.close()

    def test_registration_rejects_static_and_noncanonical_aliases(self):
        harness = self.harness()
        harness.app.model_names = (*harness.app.model_names, "static-alias")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "adapter").mkdir()
            harness.server.lora_root = root.resolve()
            with mock.patch.object(
                harness.backend, "adapter_command", return_value={}
            ) as command:
                for name in (
                    "test-model",
                    "static-alias",
                    "/x",
                    "x//y",
                    "a/../b",
                    "a/./b",
                    "trailing/",
                    "coding#v2",
                    "a?b",
                    "a%b",
                    "a\\b",
                    "a b",
                ):
                    self.assertEqual(
                        harness.request(
                            "POST", "/v1/adapters", {"name": name, "path": "adapter"}
                        )[0],
                        400,
                        name,
                    )
                command.assert_not_called()
                for name in ("owner/model", "coding-v2"):
                    self.assertEqual(
                        harness.request(
                            "POST", "/v1/adapters", {"name": name, "path": "adapter"}
                        )[0],
                        200,
                    )
