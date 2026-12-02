"""Client for enqueuing tasks to runqy server."""

import json
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class RunqyError(Exception):
    """Base exception for runqy client errors."""
    pass


class AuthenticationError(RunqyError):
    """Raised when API key is invalid or missing."""
    pass


class TaskNotFoundError(RunqyError):
    """Raised when a task is not found."""
    pass


class TaskNotCancellableError(RunqyError):
    """Raised by cancel() when the task cannot be cancelled anymore.

    A worker is running it (workers do not interrupt tasks), or it is already
    completed or failed.
    """
    pass


@dataclass
class QueuePosition:
    """Where a pending task stands in the queue.

    Only ``position`` and ``queue_pending`` are exact. Workers share their slots
    between several sub-queues according to their priorities, so the other fields
    are estimates computed by the server; they are None when it cannot estimate
    (see ``reason``).

    Attributes:
        position: Exact position in the task's sub-queue (1 = next one)
        queue_pending: Number of pending tasks in the sub-queue
        estimated_tasks_ahead: Estimated tasks picked before this one, counting
            the other queues served by the same workers (e.g. higher priorities)
        estimated_wait_seconds: Estimated time before a worker picks the task
        estimated_wait_low_seconds: Optimistic bound (median run times, no
            new task arriving in the other queues)
        estimated_wait_high_seconds: Pessimistic bound (90th percentile run
            times)
        estimated_run_seconds: Mean run time of the sub-queue's recent tasks
        estimated_total_seconds: Estimated time before the result is ready
            (wait + run)
        estimated_start_at: Estimated start time (RFC 3339, UTC)
        estimated_completion_at: Estimated completion time (RFC 3339, UTC)
        workers: Live workers serving the sub-queue
        slots: Total concurrency of those workers
        assumption: "scale_up" when no worker serves the queue yet and the
            estimate counts on the machine the autoscaler is bringing up
        reason: Why there is no estimate: "queue_paused", "no_workers",
            "no_duration_data" or "starved" (higher-priority queues take all
            the capacity)
    """
    position: int
    queue_pending: int
    estimated_tasks_ahead: Optional[int] = None
    estimated_wait_seconds: Optional[float] = None
    estimated_run_seconds: Optional[float] = None
    estimated_total_seconds: Optional[float] = None
    estimated_start_at: Optional[str] = None
    estimated_completion_at: Optional[str] = None
    workers: int = 0
    slots: int = 0
    reason: Optional[str] = None
    estimated_wait_low_seconds: Optional[float] = None
    estimated_wait_high_seconds: Optional[float] = None
    assumption: Optional[str] = None


def _parse_queue_position(response: Dict[str, Any]) -> Optional[QueuePosition]:
    """Build a QueuePosition from a server response (None when absent)."""
    raw = response.get("queue_position")
    if not isinstance(raw, dict) or "position" not in raw:
        return None
    return QueuePosition(
        position=raw["position"],
        queue_pending=raw.get("queue_pending", 0),
        estimated_tasks_ahead=raw.get("estimated_tasks_ahead"),
        estimated_wait_seconds=raw.get("estimated_wait_seconds"),
        estimated_run_seconds=raw.get("estimated_run_seconds"),
        estimated_total_seconds=raw.get("estimated_total_seconds"),
        estimated_start_at=raw.get("estimated_start_at"),
        estimated_completion_at=raw.get("estimated_completion_at"),
        workers=raw.get("workers", 0),
        slots=raw.get("slots", 0),
        reason=raw.get("reason") or None,
        estimated_wait_low_seconds=raw.get("estimated_wait_low_seconds"),
        estimated_wait_high_seconds=raw.get("estimated_wait_high_seconds"),
        assumption=raw.get("assumption") or None,
    )


@dataclass
class TaskAttempt:
    """One run of a task by a worker.

    Attributes:
        outcome: "completed", "retry" (failed, retried later), "failed"
            (failed for good), "pending_timeout" (archived without running)
            or "lease_expired" (its worker was lost)
        run_seconds: Run time of the attempt
        started_at: When the worker picked the task (RFC 3339, UTC)
        worker: Worker that ran it
        error: Error message, None on success
    """
    outcome: str
    run_seconds: float = 0.0
    started_at: Optional[str] = None
    worker: Optional[str] = None
    error: Optional[str] = None


@dataclass
class TaskTimings:
    """When a task went through each step and how long it spent there.

    Timestamps are RFC 3339 strings (UTC), durations are seconds. A value the
    server or the worker did not record is None. While the task is not
    finished, the duration of its current step and ``total_seconds`` are
    measured up to the time of the request.

    Attributes:
        enqueued_at: When the server accepted the task
        first_started_at: When a worker first picked the task
        started_at: Start of the latest attempt (same as first_started_at
            unless the task was retried)
        finished_at: When the task completed or failed for good
        pending_seconds: Time spent waiting for a worker, all attempts together
        run_seconds: Time spent running, all attempts together
        last_run_seconds: Run time of the latest finished attempt
        total_seconds: From enqueued_at to finished_at (or to now); with
            retries it also includes the delays between attempts
        estimated_wait_seconds: Wait the server estimated when the task was
            enqueued, to compare with pending_seconds
        worker: Worker that ran the latest attempt (or is running it)
        attempts: Attempts that ended, oldest first (the first 20)
        attempts_count: Number of attempts, including those not kept
        cancelled_by: "client" or "admin" when the task was cancelled before
            it ran (its state is then "archived"), None otherwise
        cancelled_at: When it was cancelled
    """
    enqueued_at: Optional[str] = None
    first_started_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    pending_seconds: Optional[float] = None
    run_seconds: Optional[float] = None
    last_run_seconds: Optional[float] = None
    total_seconds: Optional[float] = None
    estimated_wait_seconds: Optional[float] = None
    worker: Optional[str] = None
    attempts: List[TaskAttempt] = field(default_factory=list)
    attempts_count: int = 0
    cancelled_by: Optional[str] = None
    cancelled_at: Optional[str] = None


def _parse_timings(response: Dict[str, Any]) -> Optional[TaskTimings]:
    """Build a TaskTimings from a server response (None when absent)."""
    raw = response.get("timings")
    if not isinstance(raw, dict):
        return None
    return TaskTimings(
        enqueued_at=raw.get("enqueued_at"),
        first_started_at=raw.get("first_started_at"),
        started_at=raw.get("started_at"),
        finished_at=raw.get("finished_at"),
        pending_seconds=raw.get("pending_seconds"),
        run_seconds=raw.get("run_seconds"),
        last_run_seconds=raw.get("last_run_seconds"),
        total_seconds=raw.get("total_seconds"),
        estimated_wait_seconds=raw.get("estimated_wait_seconds"),
        worker=raw.get("worker") or None,
        attempts=[
            TaskAttempt(
                outcome=a.get("outcome", ""),
                run_seconds=a.get("run_seconds", 0.0),
                started_at=a.get("started_at"),
                worker=a.get("worker") or None,
                error=a.get("error") or None,
            )
            for a in raw.get("attempts") or []
            if isinstance(a, dict)
        ],
        attempts_count=raw.get("attempts_count", 0),
        cancelled_by=raw.get("cancelled_by") or None,
        cancelled_at=raw.get("cancelled_at"),
    )


@dataclass
class TaskInfo:
    """Task information returned from server.

    Attributes:
        task_id: Unique identifier for the task
        queue: Queue name the task was submitted to
        state: Task state (pending, active, completed, etc.)
        result: Task result data (if completed)
        error: Error message (if failed)
        payload: Original task payload
        queue_position: Position and estimated wait while the task is pending
            (None otherwise, or with a server that does not report it)
        timings: Enqueue/start/finish times and pending/run/total durations
            (get_task() only; None with a server that does not report them)
    """
    task_id: str
    queue: str
    state: str
    result: Optional[Any] = None
    error: Optional[str] = None
    payload: Optional[Dict[str, Any]] = None
    queue_position: Optional[QueuePosition] = None
    timings: Optional[TaskTimings] = None


@dataclass
class CancelResult:
    """Result of cancel().

    Attributes:
        task_id: The cancelled task
        queue: Queue it was in
        state: Its state after the call: "archived"
        cancelled_by: Who cancelled it: "client" or "admin"
        already_cancelled: True when it had been cancelled before this call
    """
    task_id: str
    queue: str = ""
    state: str = "archived"
    cancelled_by: Optional[str] = None
    already_cancelled: bool = False


@dataclass
class BatchResult:
    """Result of a batch enqueue operation.

    Attributes:
        enqueued: Number of successfully enqueued tasks
        failed: Number of failed tasks
        task_ids: List of task IDs for successful tasks
        errors: List of error messages for failed tasks
        queue_position: Position and estimated wait of the last task of the
            batch: by then every task of the batch has been picked
    """
    enqueued: int
    failed: int
    task_ids: list
    errors: list
    queue_position: Optional["QueuePosition"] = None


class RunqyClient:
    """Client for interacting with runqy server.

    Example:
        client = RunqyClient("http://localhost:3000", api_key="your-api-key")

        # Enqueue a task
        task = client.enqueue("inference.default", {"input": "hello"})
        print(f"Task ID: {task.task_id}")

        # Check result
        result = client.get_task(task.task_id)
        print(f"State: {result.state}, Result: {result.result}")
    """

    def __init__(self, server_url: str, api_key: str, timeout: int = 30):
        """Initialize the client.

        Args:
            server_url: Base URL of the runqy server (e.g., "http://localhost:3000")
            api_key: API key for authentication
            timeout: Default request timeout in seconds
        """
        self.server_url = server_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        data: Optional[Dict[str, Any]] = None,
        timeout: Optional[int] = None
    ) -> Dict[str, Any]:
        """Make an HTTP request to the server.

        Args:
            method: HTTP method (GET, POST, etc.)
            path: API path (e.g., "/queue/add")
            data: Request body data (for POST)
            timeout: Request timeout in seconds

        Returns:
            Parsed JSON response

        Raises:
            AuthenticationError: If API key is invalid
            RunqyError: For other HTTP errors
        """
        url = f"{self.server_url}{path}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        body = None
        if data is not None:
            body = json.dumps(data).encode("utf-8")

        req = urllib.request.Request(url, data=body, headers=headers, method=method)

        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                response_data = resp.read().decode("utf-8")
                return json.loads(response_data) if response_data else {}
        except urllib.error.HTTPError as e:
            response_body = e.read().decode("utf-8") if e.fp else ""

            if e.code == 401:
                raise AuthenticationError(f"Authentication failed: {response_body}")
            elif e.code == 404:
                raise TaskNotFoundError(f"Task not found: {response_body}")
            elif e.code == 409:
                message = response_body
                try:
                    errors = json.loads(response_body).get("errors") or []
                    if errors:
                        message = "; ".join(str(err) for err in errors)
                except (ValueError, AttributeError):
                    pass
                raise TaskNotCancellableError(message)
            else:
                raise RunqyError(f"HTTP {e.code}: {response_body}")
        except urllib.error.URLError as e:
            raise RunqyError(f"Connection error: {e.reason}")

    def enqueue(
        self,
        queue: str,
        payload: Dict[str, Any],
        timeout: int = 300
    ) -> TaskInfo:
        """Enqueue a task to a queue.

        Args:
            queue: Queue name (e.g., "inference.default")
            payload: Task payload data
            timeout: Task execution timeout in seconds (default: 300)

        Returns:
            TaskInfo with task_id and initial state

        Raises:
            AuthenticationError: If API key is invalid
            RunqyError: For other errors

        Example:
            task = client.enqueue("inference.default", {"input": "hello"})
            print(f"Enqueued task: {task.task_id}")
        """
        data = {
            "queue": queue,
            "timeout": timeout,
            "data": payload,
        }

        response = self._request("POST", "/queue/add", data)

        info = response.get("info", {})
        return TaskInfo(
            task_id=info.get("id", ""),
            queue=info.get("queue", queue),
            state=info.get("state", "pending"),
            payload=payload,
            queue_position=_parse_queue_position(response),
        )

    def enqueue_batch(
        self,
        queue: str,
        payloads: list,
        timeout: int = 300
    ) -> BatchResult:
        """Enqueue multiple tasks in a single request.

        Uses the batch endpoint for high-throughput job submission.
        This is significantly faster than calling enqueue() multiple times.

        Args:
            queue: Queue name (e.g., "inference.default")
            payloads: List of task payload dictionaries
            timeout: Task execution timeout in seconds (default: 300)

        Returns:
            BatchResult with counts and task IDs

        Raises:
            AuthenticationError: If API key is invalid
            RunqyError: For other errors

        Example:
            result = client.enqueue_batch("inference.default", [
                {"input": "hello"},
                {"input": "world"},
                {"input": "foo"},
            ])
            print(f"Enqueued: {result.enqueued}, Task IDs: {result.task_ids}")
        """
        # Build jobs array with proper structure
        jobs = [
            {"timeout": timeout, "data": payload}
            for payload in payloads
        ]

        data = {
            "queue": queue,
            "timeout": timeout,
            "jobs": jobs,
        }

        response = self._request("POST", "/queue/add-batch", data)

        return BatchResult(
            enqueued=response.get("enqueued", 0),
            failed=response.get("failed", 0),
            task_ids=response.get("task_ids", []),
            errors=response.get("errors", []),
            queue_position=_parse_queue_position(response),
        )

    def cancel(self, task_id: str) -> CancelResult:
        """Cancel a task that has not started.

        The task is not deleted: it is archived with "cancelled by client" as
        its error and kept for the queue's ttl_archived, so get_task() still
        returns it, with state "archived" and timings.cancelled_by set.

        Cancelling a task that was already cancelled succeeds and changes
        nothing (already_cancelled is True).

        Args:
            task_id: Task ID returned from enqueue()

        Returns:
            CancelResult

        Raises:
            TaskNotFoundError: If task doesn't exist
            TaskNotCancellableError: If a worker is running the task (workers
                do not interrupt tasks), or it is already completed or failed
            AuthenticationError: If API key is invalid
            RunqyError: For other errors

        Example:
            try:
                client.cancel(task.task_id)
            except TaskNotCancellableError:
                pass  # too late: it is running or done
        """
        response = self._request("POST", f"/queue/{task_id}/cancel")
        return CancelResult(
            task_id=response.get("task_id", task_id),
            queue=response.get("queue", ""),
            state=response.get("state", "archived"),
            cancelled_by=response.get("cancelled_by") or None,
            already_cancelled=bool(response.get("already_cancelled", False)),
        )

    def get_task(self, task_id: str) -> TaskInfo:
        """Get task status and result.

        Args:
            task_id: Task ID returned from enqueue()

        Returns:
            TaskInfo with current state and result (if completed)

        Raises:
            TaskNotFoundError: If task doesn't exist
            RunqyError: For other errors

        Example:
            result = client.get_task(task.task_id)
            if result.state == "completed":
                print(f"Result: {result.result}")
            elif result.queue_position:
                pos = result.queue_position
                print(f"Position {pos.position}, ~{pos.estimated_wait_seconds}s to wait")
        """
        response = self._request("GET", f"/queue/{task_id}")

        info = response.get("Info", response.get("info", {}))

        # Parse result if it's a string (JSON)
        result = info.get("Result", info.get("result"))
        if isinstance(result, str) and result:
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                pass  # Keep as string if not valid JSON

        # Parse payload if it's a string (JSON)
        payload = info.get("Payload", info.get("payload"))
        if isinstance(payload, str) and payload:
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                pass  # Keep as string if not valid JSON

        return TaskInfo(
            task_id=info.get("ID", info.get("id", task_id)),
            queue=info.get("Queue", info.get("queue", "")),
            state=info.get("State", info.get("state", "")),
            result=result,
            error=info.get("LastErr", info.get("last_err")),
            payload=payload,
            queue_position=_parse_queue_position(response),
            timings=_parse_timings(response),
        )


def enqueue(
    queue: str,
    payload: Dict[str, Any],
    server_url: str,
    api_key: str,
    timeout: int = 300
) -> TaskInfo:
    """Quick enqueue without creating a client instance.

    Args:
        queue: Queue name (e.g., "inference.default")
        payload: Task payload data
        server_url: Base URL of the runqy server
        api_key: API key for authentication
        timeout: Task execution timeout in seconds (default: 300)

    Returns:
        TaskInfo with task_id and initial state

    Example:
        from runqy_python import enqueue

        task = enqueue(
            "inference.default",
            {"input": "hello"},
            server_url="http://localhost:3000",
            api_key="your-api-key"
        )
        print(f"Task ID: {task.task_id}")
    """
    return RunqyClient(server_url, api_key).enqueue(queue, payload, timeout)


def enqueue_batch(
    queue: str,
    payloads: list,
    server_url: str,
    api_key: str,
    timeout: int = 300
) -> BatchResult:
    """Quick batch enqueue without creating a client instance.

    Args:
        queue: Queue name (e.g., "inference.default")
        payloads: List of task payload dictionaries
        server_url: Base URL of the runqy server
        api_key: API key for authentication
        timeout: Task execution timeout in seconds (default: 300)

    Returns:
        BatchResult with counts and task IDs

    Example:
        from runqy_python import enqueue_batch

        result = enqueue_batch(
            "inference.default",
            [{"input": "hello"}, {"input": "world"}],
            server_url="http://localhost:3000",
            api_key="your-api-key"
        )
        print(f"Enqueued {result.enqueued} tasks")
    """
    return RunqyClient(server_url, api_key).enqueue_batch(queue, payloads, timeout)
