"""Focused regression checks for the cascade cancellation path."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
from starlette.requests import ClientDisconnect

from exo.api.generation_limits import RepetitionGuard
from exo.api.main import API, TextGenerationResponse
from exo.shared.types.chunks import ErrorChunk, TokenChunk
from exo.shared.types.commands import TaskCancelled, TaskFinished
from exo.shared.types.common import CommandId, ModelId, NodeId, SystemId
from exo.shared.types.events import IndexedEvent, RunnerStatusUpdated, TaskStatusUpdated
from exo.shared.types.state import State
from exo.shared.types.tasks import CancelTask, TaskStatus, TextGeneration
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.shared.types.worker.instances import InstanceId
from exo.shared.types.worker.runners import RunnerId, RunnerLoading, RunnerReady
from exo.utils.channels import channel
from exo.worker.main import Worker
from exo.worker.runner.llm_inference.batch_generator import Cancelled, SequentialGenerator


def test_queued_cancel():
    task = TextGeneration(
        command_id=CommandId(), instance_id=InstanceId(), task_status=TaskStatus.Cancelled,
        task_params=TextGenerationTaskParams(model=ModelId('test'), input=[]),
    )
    scheduler = SequentialGenerator(
        MagicMock(), MagicMock(), None, None, None, ModelId('test'), 0, MagicMock(), MagicMock()
    )
    scheduler.cancel_receiver.collect.return_value = []
    scheduler.submit(task)
    result = list(scheduler.step())
    assert len(result) == 1 and result[0][0] == task.task_id and isinstance(result[0][1], Cancelled)
    assert not scheduler._all_tasks and not scheduler._queue and not scheduler._maybe_queue
    assert not list(scheduler.step()) and not scheduler.event_sender.send.called


def test_repetition_guard():
    guard = RepetitionGuard()
    assert not any(guard.push(token_id) for token_id in [41, 42, 43] * 16)
    for period in range(1, 17):
        guard = RepetitionGuard()
        assert [guard.push(i % period) for i in range(256)] == [0] * 255 + [period]
    # One different token starts the count again.
    guard = RepetitionGuard()
    assert not any(guard.push(token_id) for token_id in [7] * 255 + [8] + [7] * 255)
    assert guard.push(7) == 1


async def test_cancel_before_dispatch(peer_status, forced):
    """A cancelled task reaches the runner only if every rank was ready when it was cancelled."""
    iid, local, peer = InstanceId(), RunnerId(), RunnerId()
    task = TextGeneration(
        command_id=CommandId(), instance_id=iid, task_status=TaskStatus.Pending,
        task_params=TextGenerationTaskParams(model=ModelId('test'), input=[]),
    )
    send, receive = channel()
    worker = Worker(NodeId(), event_receiver=receive, event_sender=AsyncMock(),
                    command_sender=AsyncMock(), download_command_sender=AsyncMock(), api_port=1)
    worker.state = State.model_construct(
        tasks={task.task_id: task}, runners={local: RunnerReady(), peer: peer_status},
        instances={iid: SimpleNamespace(shard_assignments=SimpleNamespace(runner_to_shard={local: 0, peer: 0}))},
        last_event_applied_idx=-1,
    )
    runner = worker.runners[local] = AsyncMock(status=RunnerReady(), in_progress={}, completed=set())
    cancel = CancelTask(instance_id=iid, cancelled_task_id=task.task_id, runner_id=local)
    # The peer becomes ready before this rank acts: the answer must not change.
    for idx, event in enumerate((
        TaskStatusUpdated(task_id=task.task_id, task_status=TaskStatus.Cancelled),
        RunnerStatusUpdated(runner_id=peer, runner_status=RunnerReady()),
    )):
        await send.send(IndexedEvent(idx=idx, event=event))
    send.close()
    await worker._event_applier()
    with patch('exo.worker.main.plan', side_effect=[cancel] + [None] * 99), \
            patch.dict(os.environ, EXO_NO_BATCH='1'), anyio.move_on_after(0.3):
        await worker.plan_step()
    runner.cancel_task.assert_awaited_once_with(task.task_id)
    assert runner.start_task.await_count == forced


async def test_election_pause(complete, new_master):
    """The client is gone and the election outlasts any request: deliver once, to the same master only."""
    api = object.__new__(API)
    owner = api._system_id = SystemId()
    api.state = State()
    api._event_log = api.event_receiver = MagicMock()
    api._image_generation_queues = {}
    api._text_generation_queues = {}
    api._cancelled_text_commands = set()
    api.command_sender = MagicMock(send=AsyncMock())
    api.paused, api.paused_ev = True, anyio.Event()
    command_id = CommandId()
    api._live_text_commands = {command_id}
    client = anyio.CancelScope()

    async def read():
        with client:
            async for _ in api._token_chunk_stream(command_id):
                pass

    async with anyio.create_task_group() as tg:
        api._tg = tg
        tg.start_soon(read)
        await anyio.wait_all_tasks_blocked()
        if complete:
            api._text_generation_queues[command_id].send_nowait(
                TokenChunk(model=ModelId('test'), text='OK', token_id=1, usage=None, finish_reason='stop')
            )
        else:
            client.cancel()
        await anyio.wait_all_tasks_blocked()
        # Move the event loop clock, so these 30 seconds pass at once and expire every shorter timeout.
        loop = asyncio.get_running_loop()
        now = loop.time
        loop.call_soon(setattr, loop, 'time', lambda: now() + 60)
        await anyio.sleep(30)
        await anyio.wait_all_tasks_blocked()
        assert not api.command_sender.send.called
        if new_master:
            with patch('exo.api.main.DiskEventLog'):
                api.reset(1, channel()[1])
        else:
            api.unpause(1)
        await anyio.wait_all_tasks_blocked()
        assert api.command_sender.send.await_count == (0 if new_master else 1)
        # Later calls for the same command must not send it again.
        await api._finish_text_response(command_id)
        if not complete and not new_master:
            await api._cancel_text_command(command_id)
        await anyio.wait_all_tasks_blocked()
        sent = [call.args[0] for call in api.command_sender.send.await_args_list]
        tg.cancel_scope.cancel()
    if new_master:
        assert not sent
    else:
        assert len(sent) == 1 and sent[0].origin == owner
        command = sent[0].command
        if complete:
            assert isinstance(command, TaskFinished) and command.finished_command_id == command_id
        else:
            assert isinstance(command, TaskCancelled) and command.cancelled_command_id == command_id


async def test_response_lifecycle():
    api = object.__new__(API)
    api._system_id = SystemId()
    api.paused = False
    api._live_text_commands = set()
    api._cancelled_text_commands = set()
    api._text_generation_queues = {}
    api._cancel_text_command = AsyncMock()
    api._send = AsyncMock()
    text_only = TextGenerationTaskParams(model=ModelId('test-model'), input=[])
    command = await api._send_text_generation_with_images(text_only)
    command_id = command.command_id
    assert api._live_text_commands == {command_id}
    api._send.reset_mock()

    async def never_started():
        raise AssertionError('This source should not be started')
        yield ''

    async def disconnect():
        return {'type': 'http.disconnect'}

    async def broken_socket(_message):
        raise OSError('fixture disconnect')

    response = TextGenerationResponse(
        never_started(), lambda: api._finish_text_response(command_id), media_type='text/event-stream'
    )
    try:
        await response({'type': 'http', 'asgi': {'spec_version': '2.4'}}, disconnect, broken_socket)
    except ClientDisconnect:
        pass
    api._cancel_text_command.assert_awaited_once_with(command_id)
    assert command_id not in api._live_text_commands

    command_id = CommandId()
    api._live_text_commands.add(command_id)
    stream = api._token_chunk_stream(command_id)

    async def push_terminal_chunk():
        while not api._text_generation_queues:
            await anyio.sleep(0)
        await api._text_generation_queues[command_id].send(
            TokenChunk(model=ModelId('test'), text='OK', token_id=1, usage=None, finish_reason='stop')
        )

    async with anyio.create_task_group() as api._tg:
        api._tg.start_soon(push_terminal_chunk)
        assert (await anext(stream)).finish_reason == 'stop'
        # The adapter can stop reading here.
        await anyio.wait_all_tasks_blocked()
        assert isinstance(api._send.await_args.args[0], TaskFinished)
        await stream.aclose()
        await anyio.wait_all_tasks_blocked()
        assert api._send.await_count == 1

    command_id = CommandId()
    api._live_text_commands.add(command_id)
    api._cancel_text_command.reset_mock()
    stream = api._token_chunk_stream(command_id)

    async def push_loop():
        while command_id not in api._text_generation_queues:
            await anyio.sleep(0)
        sender = api._text_generation_queues[command_id]
        for token_id in [41, 42, 43, 44] * 64:
            await sender.send(TokenChunk(
                model=ModelId('test'), text='abc', token_id=token_id, usage=None
            ))

    async with anyio.create_task_group() as tg:
        tg.start_soon(push_loop)
        result = [chunk async for chunk in stream]
    assert len(result) == 256 and isinstance(result[-1], ErrorChunk)
    assert 'repetition_detected' in result[-1].error_message
    api._cancel_text_command.assert_awaited_once_with(command_id)
    assert command_id not in api._live_text_commands
    assert command_id not in api._text_generation_queues


if __name__ == '__main__':
    test_queued_cancel()
    test_repetition_guard()
    anyio.run(test_response_lifecycle)
    anyio.run(test_cancel_before_dispatch, RunnerReady(), 1)
    anyio.run(test_cancel_before_dispatch, RunnerLoading(layers_loaded=0, total_layers=1), 0)
    for complete in (False, True):
        for new_master in (False, True):
            anyio.run(test_election_pause, complete, new_master)
    print('Early disconnect, terminal response finalization, cancelled queue cleanup,')
    print('cancellation while loading, repetition limit, and delivery after an election pause passed')
