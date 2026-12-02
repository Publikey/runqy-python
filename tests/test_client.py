"""Tests for RunqyClient."""

import json
import unittest
from unittest import mock
from urllib.error import HTTPError

from runqy_python.client import (
    AuthenticationError,
    BatchResult,
    RunqyClient,
    RunqyError,
    TaskInfo,
    TaskNotFoundError,
)


class TestRunqyClientInit(unittest.TestCase):
    def test_stores_url_and_key(self):
        client = RunqyClient("http://localhost:3000", api_key="my-key")
        self.assertEqual(client.server_url, "http://localhost:3000")
        self.assertEqual(client.api_key, "my-key")
        self.assertEqual(client.timeout, 30)

    def test_strips_trailing_slash(self):
        client = RunqyClient("http://localhost:3000/", api_key="key")
        self.assertEqual(client.server_url, "http://localhost:3000")

    def test_custom_timeout(self):
        client = RunqyClient("http://localhost:3000", api_key="key", timeout=60)
        self.assertEqual(client.timeout, 60)


class TestRunqyClientEnqueue(unittest.TestCase):
    def setUp(self):
        self.client = RunqyClient("http://localhost:3000", api_key="test-key")

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_enqueue_success(self, mock_urlopen):
        response_data = json.dumps({
            "info": {
                "id": "task-123",
                "queue": "inference.default",
                "state": "pending",
            }
        }).encode("utf-8")

        mock_response = mock.MagicMock()
        mock_response.read.return_value = response_data
        mock_response.__enter__ = mock.MagicMock(return_value=mock_response)
        mock_response.__exit__ = mock.MagicMock(return_value=False)
        mock_urlopen.return_value = mock_response

        result = self.client.enqueue("inference.default", {"msg": "hello"})

        self.assertIsInstance(result, TaskInfo)
        self.assertEqual(result.task_id, "task-123")
        self.assertEqual(result.queue, "inference.default")
        self.assertEqual(result.state, "pending")

        # Verify the request was made correctly
        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        self.assertTrue(req.full_url.endswith("/queue/add"))
        self.assertEqual(req.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(req.get_header("Content-type"), "application/json")

        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(body["queue"], "inference.default")
        self.assertEqual(body["data"], {"msg": "hello"})
        self.assertEqual(body["timeout"], 300)

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_enqueue_auth_error(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            url="http://localhost:3000/queue/add",
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=mock.MagicMock(read=mock.MagicMock(return_value=b"invalid api key")),
        )

        with self.assertRaises(AuthenticationError):
            self.client.enqueue("inference.default", {"msg": "hello"})

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_enqueue_server_error(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            url="http://localhost:3000/queue/add",
            code=500,
            msg="Internal Server Error",
            hdrs=None,
            fp=mock.MagicMock(read=mock.MagicMock(return_value=b"internal error")),
        )

        with self.assertRaises(RunqyError):
            self.client.enqueue("inference.default", {"msg": "hello"})

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_enqueue_not_found(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            url="http://localhost:3000/queue/add",
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=mock.MagicMock(read=mock.MagicMock(return_value=b"queue not found")),
        )

        with self.assertRaises(TaskNotFoundError):
            self.client.enqueue("nonexistent", {"msg": "hello"})


class TestRunqyClientEnqueueBatch(unittest.TestCase):
    def setUp(self):
        self.client = RunqyClient("http://localhost:3000", api_key="test-key")

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_enqueue_batch_success(self, mock_urlopen):
        response_data = json.dumps({
            "enqueued": 2,
            "failed": 0,
            "task_ids": ["t1", "t2"],
            "errors": [],
        }).encode("utf-8")

        mock_response = mock.MagicMock()
        mock_response.read.return_value = response_data
        mock_response.__enter__ = mock.MagicMock(return_value=mock_response)
        mock_response.__exit__ = mock.MagicMock(return_value=False)
        mock_urlopen.return_value = mock_response

        result = self.client.enqueue_batch(
            "inference.default",
            [{"input": "a"}, {"input": "b"}],
        )

        self.assertIsInstance(result, BatchResult)
        self.assertEqual(result.enqueued, 2)
        self.assertEqual(result.failed, 0)
        self.assertEqual(result.task_ids, ["t1", "t2"])
        self.assertEqual(result.errors, [])

        # Verify request body structure
        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(body["queue"], "inference.default")
        self.assertEqual(len(body["jobs"]), 2)
        self.assertEqual(body["jobs"][0]["data"], {"input": "a"})


class TestRunqyClientGetTask(unittest.TestCase):
    def setUp(self):
        self.client = RunqyClient("http://localhost:3000", api_key="test-key")

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_get_task_completed(self, mock_urlopen):
        response_data = json.dumps({
            "info": {
                "id": "task-456",
                "queue": "inference.default",
                "state": "completed",
                "result": json.dumps({"output": "done"}),
                "payload": json.dumps({"input": "test"}),
            }
        }).encode("utf-8")

        mock_response = mock.MagicMock()
        mock_response.read.return_value = response_data
        mock_response.__enter__ = mock.MagicMock(return_value=mock_response)
        mock_response.__exit__ = mock.MagicMock(return_value=False)
        mock_urlopen.return_value = mock_response

        result = self.client.get_task("task-456")

        self.assertEqual(result.task_id, "task-456")
        self.assertEqual(result.state, "completed")
        self.assertEqual(result.result, {"output": "done"})
        self.assertEqual(result.payload, {"input": "test"})
        self.assertIsNone(result.queue_position)
        self.assertIsNone(result.timings)

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_get_task_pending_has_queue_position(self, mock_urlopen):
        response_data = json.dumps({
            "Info": {"id": "task-7", "queue": "inference.low", "state": "pending"},
            "queue_position": {
                "position": 3,
                "queue_pending": 5,
                "estimated_tasks_ahead": 12,
                "estimated_wait_seconds": 40.5,
                "estimated_wait_low_seconds": 30.0,
                "estimated_wait_high_seconds": 75.0,
                "assumption": "scale_up",
                "estimated_run_seconds": 4.0,
                "estimated_total_seconds": 44.5,
                "estimated_start_at": "2026-01-01T00:00:40Z",
                "estimated_completion_at": "2026-01-01T00:00:44Z",
                "workers": 2,
                "slots": 4,
            },
        }).encode("utf-8")

        mock_response = mock.MagicMock()
        mock_response.read.return_value = response_data
        mock_response.__enter__ = mock.MagicMock(return_value=mock_response)
        mock_response.__exit__ = mock.MagicMock(return_value=False)
        mock_urlopen.return_value = mock_response

        pos = self.client.get_task("task-7").queue_position

        self.assertEqual(pos.position, 3)
        self.assertEqual(pos.queue_pending, 5)
        self.assertEqual(pos.estimated_tasks_ahead, 12)
        self.assertEqual(pos.estimated_wait_seconds, 40.5)
        self.assertEqual(pos.estimated_total_seconds, 44.5)
        self.assertEqual(pos.slots, 4)
        self.assertEqual(pos.estimated_wait_low_seconds, 30.0)
        self.assertEqual(pos.estimated_wait_high_seconds, 75.0)
        self.assertEqual(pos.assumption, "scale_up")
        self.assertIsNone(pos.reason)

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_get_task_position_without_estimate(self, mock_urlopen):
        response_data = json.dumps({
            "Info": {"id": "task-8", "queue": "inference.low", "state": "pending"},
            "queue_position": {
                "position": 1, "queue_pending": 1,
                "estimated_tasks_ahead": None, "estimated_wait_seconds": None,
                "workers": 0, "slots": 0, "reason": "no_workers",
            },
        }).encode("utf-8")

        mock_response = mock.MagicMock()
        mock_response.read.return_value = response_data
        mock_response.__enter__ = mock.MagicMock(return_value=mock_response)
        mock_response.__exit__ = mock.MagicMock(return_value=False)
        mock_urlopen.return_value = mock_response

        pos = self.client.get_task("task-8").queue_position

        self.assertEqual(pos.position, 1)
        self.assertIsNone(pos.estimated_wait_seconds)
        self.assertEqual(pos.reason, "no_workers")

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_get_task_timings(self, mock_urlopen):
        response_data = json.dumps({
            "Info": {"id": "task-9", "queue": "inference.default", "state": "completed"},
            "timings": {
                "enqueued_at": "2026-01-01T00:00:00Z",
                "first_started_at": "2026-01-01T00:00:12Z",
                "started_at": "2026-01-01T00:00:12Z",
                "finished_at": "2026-01-01T00:00:16.5Z",
                "pending_seconds": 12.0,
                "run_seconds": 4.5,
                "last_run_seconds": 4.5,
                "total_seconds": 16.5,
                "estimated_wait_seconds": 10.0,
                "worker": "gpu-1:77",
                "attempts_count": 2,
                "attempts": [
                    {"outcome": "retry", "run_seconds": 2.0, "worker": "gpu-2:5", "error": "boom",
                     "started_at": "2026-01-01T00:00:05Z"},
                    {"outcome": "completed", "run_seconds": 4.5, "worker": "gpu-1:77"},
                ],
            },
        }).encode("utf-8")

        mock_response = mock.MagicMock()
        mock_response.read.return_value = response_data
        mock_response.__enter__ = mock.MagicMock(return_value=mock_response)
        mock_response.__exit__ = mock.MagicMock(return_value=False)
        mock_urlopen.return_value = mock_response

        t = self.client.get_task("task-9").timings

        self.assertEqual(t.enqueued_at, "2026-01-01T00:00:00Z")
        self.assertEqual(t.finished_at, "2026-01-01T00:00:16.5Z")
        self.assertEqual(t.pending_seconds, 12.0)
        self.assertEqual(t.run_seconds, 4.5)
        self.assertEqual(t.total_seconds, 16.5)
        self.assertEqual(t.estimated_wait_seconds, 10.0)
        self.assertEqual(t.worker, "gpu-1:77")
        self.assertEqual(t.attempts_count, 2)
        self.assertEqual([a.outcome for a in t.attempts], ["retry", "completed"])
        self.assertEqual(t.attempts[0].error, "boom")
        self.assertIsNone(t.attempts[1].error)

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_get_task_not_found(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            url="http://localhost:3000/queue/task-999",
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=mock.MagicMock(read=mock.MagicMock(return_value=b"not found")),
        )

        with self.assertRaises(TaskNotFoundError):
            self.client.get_task("task-999")


class TestCancel(unittest.TestCase):
    def setUp(self):
        self.client = RunqyClient("http://localhost:3000", api_key="test-key")

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_cancel(self, mock_urlopen):
        mock_response = mock.MagicMock()
        mock_response.read.return_value = json.dumps({
            "message": "task cancelled", "task_id": "task-1", "queue": "inference.low",
            "state": "archived", "cancelled_by": "client", "already_cancelled": False,
        }).encode("utf-8")
        mock_response.__enter__ = mock.MagicMock(return_value=mock_response)
        mock_response.__exit__ = mock.MagicMock(return_value=False)
        mock_urlopen.return_value = mock_response

        result = self.client.cancel("task-1")

        request = mock_urlopen.call_args[0][0]
        self.assertEqual(request.get_method(), "POST")
        self.assertTrue(request.full_url.endswith("/queue/task-1/cancel"))
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(result.task_id, "task-1")
        self.assertEqual(result.queue, "inference.low")
        self.assertEqual(result.state, "archived")
        self.assertEqual(result.cancelled_by, "client")
        self.assertFalse(result.already_cancelled)

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_cancel_running_task(self, mock_urlopen):
        from runqy_python.client import TaskNotCancellableError

        body = json.dumps({"errors": ["task is running and cannot be cancelled"]}).encode("utf-8")
        mock_urlopen.side_effect = HTTPError(
            url="http://localhost:3000/queue/task-2/cancel", code=409, msg="Conflict",
            hdrs=None, fp=mock.MagicMock(read=mock.MagicMock(return_value=body)),
        )

        with self.assertRaises(TaskNotCancellableError) as ctx:
            self.client.cancel("task-2")
        self.assertEqual(str(ctx.exception), "task is running and cannot be cancelled")

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_cancel_unknown_task(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            url="http://localhost:3000/queue/nope/cancel", code=404, msg="Not Found",
            hdrs=None, fp=mock.MagicMock(read=mock.MagicMock(return_value=b"{}")),
        )
        with self.assertRaises(TaskNotFoundError):
            self.client.cancel("nope")

    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_cancelled_task_timings(self, mock_urlopen):
        mock_response = mock.MagicMock()
        mock_response.read.return_value = json.dumps({
            "Info": {"id": "task-1", "queue": "inference.low", "state": "archived", "LastErr": "cancelled by client"},
            "timings": {"cancelled_by": "client", "cancelled_at": "2026-01-01T00:00:10Z"},
        }).encode("utf-8")
        mock_response.__enter__ = mock.MagicMock(return_value=mock_response)
        mock_response.__exit__ = mock.MagicMock(return_value=False)
        mock_urlopen.return_value = mock_response

        info = self.client.get_task("task-1")

        self.assertEqual(info.state, "archived")
        self.assertEqual(info.error, "cancelled by client")
        self.assertEqual(info.timings.cancelled_by, "client")
        self.assertEqual(info.timings.cancelled_at, "2026-01-01T00:00:10Z")


class TestModuleLevelFunctions(unittest.TestCase):
    @mock.patch("runqy_python.client.urllib.request.urlopen")
    def test_module_enqueue(self, mock_urlopen):
        from runqy_python.client import enqueue

        response_data = json.dumps({
            "info": {"id": "t1", "queue": "q", "state": "pending"}
        }).encode("utf-8")

        mock_response = mock.MagicMock()
        mock_response.read.return_value = response_data
        mock_response.__enter__ = mock.MagicMock(return_value=mock_response)
        mock_response.__exit__ = mock.MagicMock(return_value=False)
        mock_urlopen.return_value = mock_response

        result = enqueue(
            "q", {"key": "val"},
            server_url="http://localhost:3000",
            api_key="key",
        )
        self.assertIsInstance(result, TaskInfo)
        self.assertEqual(result.task_id, "t1")


if __name__ == "__main__":
    unittest.main()
