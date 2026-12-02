<p align="center">
  <img src="assets/logo.svg" alt="runqy logo" width="80" height="80">
</p>

<h1 align="center">runqy-python</h1>

<p align="center">
  Python SDK for <a href="https://runqy.com">runqy</a> - write distributed task handlers with simple decorators.
  <br>
  <a href="https://runqy.com/docs/"><strong>Documentation</strong></a> · <a href="https://runqy.com"><strong>Website</strong></a>
</p>

## Installation

```bash
pip install runqy-python
```

## Task Handlers

Create tasks that run on [runqy-worker](https://github.com/publikey/runqy-worker) using simple decorators:

### Simple Task

```python
from runqy_python import task, run

@task
def process(payload: dict) -> dict:
    return {"message": "Hello!", "received": payload}

if __name__ == "__main__":
    run()
```

### With Model Loading

For ML inference tasks, use `@load` to load models once at startup:

```python
from runqy_python import task, load, run

@load
def setup():
    """Runs once before ready signal. Return value is passed to @task as ctx."""
    model = load_heavy_model()  # Load weights, etc.
    return {"model": model}

@task
def process(payload: dict, ctx: dict) -> dict:
    """Process tasks using the loaded model."""
    prediction = ctx["model"].predict(payload["input"])
    return {"prediction": prediction}

if __name__ == "__main__":
    run()
```

### Reloading Configuration

`@reload` lets the worker's `config_reload` command (`runqy control config-reload`) refresh
configuration between tasks, without restarting the process (requires runqy-worker 0.4.0+):

```python
from runqy_python import load, reload, task, run

@load
def setup():
    return {"models": fetch_models_yml()}

@reload
def refresh(ctx):
    ctx["models"] = fetch_models_yml()
    return ctx  # or None to keep the current context
```

### One-Shot Tasks

For lightweight tasks that don't need to stay loaded in memory, use `run_once()`:

```python
from runqy_python import task, run_once

@task
def process(payload: dict) -> dict:
    return {"result": payload["x"] * 2}

if __name__ == "__main__":
    run_once()  # Process one task and exit
```

| Function | Behavior | Use case |
|----------|----------|----------|
| `run()` | Loops forever, handles many tasks | ML inference (expensive load) |
| `run_once()` | Handles ONE task, exits | Lightweight tasks |

## Protocol

The SDK handles the runqy-worker stdin/stdout JSON protocol:

1. **Load phase**: Calls `@load` function (if registered)
2. **Ready signal**: Sends `{"status": "ready"}` after load completes (with `"capabilities": ["reload"]` when a `@reload` handler is registered)
3. **Task input**: Reads JSON from stdin: `{"task_id": "...", "payload": {...}}`
4. **Response**: Writes JSON to stdout: `{"task_id": "...", "result": {...}, "error": null, "retry": false}`

## Client (Optional)

The SDK also includes a client for enqueuing tasks to a runqy server:

```python
from runqy_python import RunqyClient

client = RunqyClient("http://localhost:3000", api_key="your-api-key")

# Enqueue a task
task = client.enqueue("inference.default", {"input": "hello"})
print(f"Task ID: {task.task_id}")

# Check result
result = client.get_task(task.task_id)
print(f"State: {result.state}, Result: {result.result}")
```

Or use the convenience function:

```python
from runqy_python import enqueue

task = enqueue(
    "inference.default",
    {"input": "hello"},
    server_url="http://localhost:3000",
    api_key="your-api-key"
)
```

### Client API

**RunqyClient(server_url, api_key, timeout=30)**
- `server_url`: Base URL of the runqy server
- `api_key`: API key for authentication
- `timeout`: Default request timeout in seconds

**client.enqueue(queue, payload, timeout=300)**
- `queue`: Queue name (e.g., `"inference.default"`)
- `payload`: Task payload as a dict
- `timeout`: Task execution timeout in seconds
- Returns: `TaskInfo` with `task_id`, `queue`, `state`

**client.get_task(task_id)**
- `task_id`: Task ID from enqueue
- Returns: `TaskInfo` with `task_id`, `queue`, `state`, `result`, `error`, `queue_position`, `timings`

**Queue position and estimated wait**

While a task is pending, `queue_position` (a `QueuePosition`) tells where it stands. `enqueue()` returns it too.

```python
info = client.get_task(task.task_id)
pos = info.queue_position
if pos:  # None once the task has started
    print(f"{pos.position} of {pos.queue_pending} in its sub-queue")
    if pos.estimated_wait_seconds is not None:
        print(f"~{pos.estimated_tasks_ahead} tasks before it, starts in ~{pos.estimated_wait_seconds:.0f}s, "
              f"result in ~{pos.estimated_total_seconds:.0f}s")
    else:
        print(f"no estimate: {pos.reason}")
```

- `position`, `queue_pending`: exact, within the task's sub-queue.
- `estimated_tasks_ahead`, `estimated_wait_seconds`, `estimated_run_seconds`, `estimated_total_seconds`, `estimated_start_at`, `estimated_completion_at`: estimates. Workers share their slots between sub-queues by priority, so tasks from higher-priority queues may run first; the server simulates that from the current queues, workers and recent run times.
- `estimated_wait_low_seconds`, `estimated_wait_high_seconds`: bracket of the wait (median run times and no new task, 90th percentile run times).
- `assumption`: `"scale_up"` when no worker serves the queue yet and the estimate counts on the machine the autoscaler is bringing up.
- `reason`: set when there is no estimate (`queue_paused`, `no_workers`, `no_duration_data`, `starved`).

`enqueue_batch()` returns the `queue_position` of the last task of the batch.

**Task timings**

`get_task()` also returns `timings` (a `TaskTimings`): when the task entered, started and finished, and how long it waited and ran.

```python
t = client.get_task(task.task_id).timings
if t:
    print(t.enqueued_at, t.started_at, t.finished_at)        # RFC 3339, UTC
    print(t.pending_seconds, t.run_seconds, t.total_seconds)  # seconds
```

- `pending_seconds` and `run_seconds` add up all attempts; `last_run_seconds` is the latest one alone; `first_started_at` differs from `started_at` only after a retry.
- `total_seconds` goes from `enqueued_at` to `finished_at`. While the task is not finished, it and the current step's duration are measured up to the request.
- `estimated_wait_seconds` is the wait the server estimated at enqueue, to compare with `pending_seconds`.
- `worker` is the worker running the task (or that ran its latest attempt); `attempts` lists each attempt that ended (`TaskAttempt`: `outcome`, `run_seconds`, `started_at`, `worker`, `error`).
- A value that was not recorded is `None`.

Requires a runqy server and workers that report it; with older ones `queue_position` is `None` or has no estimate.

**client.cancel(task_id)**
- Cancels a task that has not started. It is not deleted: it is archived with `cancelled by client` as its error and kept for the queue's `ttl_archived`, so `get_task()` still returns it (`state == "archived"`, `timings.cancelled_by == "client"`).
- Returns: `CancelResult` with `task_id`, `queue`, `state`, `cancelled_by`, `already_cancelled`
- Raises `TaskNotCancellableError` when a worker is running the task (workers do not interrupt tasks) or it is already completed or failed, `TaskNotFoundError` when it does not exist.

```python
from runqy_python import TaskNotCancellableError

try:
    client.cancel(task.task_id)
except TaskNotCancellableError:
    pass  # too late: it is running or done
```

### Exceptions

- `RunqyError`: Base exception for all client errors
- `AuthenticationError`: Invalid or missing API key
- `TaskNotFoundError`: Task ID doesn't exist
- `TaskNotCancellableError`: `cancel()` on a task that is running or already finished

## Development

```bash
# Install in editable mode
pip install -e .

# Test task execution
echo '{"task_id":"t1","payload":{"foo":"bar"}}' | python your_model.py

# Test client import
python -c "from runqy_python import RunqyClient; print('OK')"
```
