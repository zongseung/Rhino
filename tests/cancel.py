"""Focused regression checks for the cascade cancellation path."""

from unittest.mock import AsyncMock, MagicMock

import anyio
from starlette.requests import ClientDisconnect

from exo.api.main import API, TextGenerationResponse
from exo.shared.types.chunks import ErrorChunk, TokenChunk
from exo.shared.types.commands import TaskFinished
from exo.shared.types.common import CommandId, ModelId
from exo.shared.types.tasks import TaskStatus, TextGeneration
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.shared.types.worker.instances import InstanceId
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


async def test_response_lifecycle():
    api = object.__new__(API)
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

    async with anyio.create_task_group() as tg:
        tg.start_soon(push_terminal_chunk)
        assert (await anext(stream)).finish_reason == 'stop'
        assert isinstance(api._send.await_args.args[0], TaskFinished)
        await stream.aclose()
        assert api._send.await_count == 1

    command_id = CommandId()
    api._live_text_commands.add(command_id)
    api._cancel_text_command.reset_mock()
    stream = api._token_chunk_stream(command_id)

    async def push_loop():
        while command_id not in api._text_generation_queues:
            await anyio.sleep(0)
        sender = api._text_generation_queues[command_id]
        for token_id in [41, 42, 43] * 8:
            await sender.send(TokenChunk(
                model=ModelId('test'), text='abc', token_id=token_id, usage=None
            ))

    async with anyio.create_task_group() as tg:
        tg.start_soon(push_loop)
        result = [chunk async for chunk in stream]
    assert len(result) == 24 and isinstance(result[-1], ErrorChunk)
    assert 'repetition_detected' in result[-1].error_message
    api._cancel_text_command.assert_awaited_once_with(command_id)
    assert command_id not in api._live_text_commands
    assert command_id not in api._text_generation_queues


if __name__ == '__main__':
    import sys
    assert "exo.api.tool_budget" not in sys.modules
    assert "exo.api.exo_tool_budget" not in sys.modules
    test_queued_cancel()
    anyio.run(test_response_lifecycle)
    print('Early disconnect, terminal response finalization, and cancelled queue cleanup passed')
