"""Operation-scoped cooperative cancellation for work inside a shared caller."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Event, current_thread

import zmq
from zmqruntime.config import TransportMode, ZMQConfig
from zmqruntime.messages import CancelRequest, CancelResponse, ProcessIdentity, ResponseType
from zmqruntime.timeouts import OperationDeadline

from nominal_refactor_advisor.operation_identity import OperationIdentity


@dataclass(frozen=True)
class LocalOperationCancellation:
    """One local operation's control address; it never identifies a process to kill."""

    operation: OperationIdentity

    @property
    def config(self) -> ZMQConfig:
        return ZMQConfig(
            app_name="nra-local-operation",
            ipc_socket_prefix=self.operation.hex,
        )

    @property
    def address(self) -> str:
        return TransportMode.IPC.declaration.endpoint_url(0, "", self.config)

    @contextmanager
    def receiving(self) -> Iterator[LocalOperationCancelEvent]:
        """Receive at existing cancellation checkpoints, without a polling thread."""
        socket: zmq.Socket = zmq.Context.instance().socket(zmq.ROUTER)
        with socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.bind(self.address)
            try:
                event = LocalOperationCancelEvent(self.operation, socket)
                yield event
                # The caller commits its terminal receipt after leaving its admission
                # context. Only normal return from that lifecycle permits an ACK.
                event.confirm_finished()
            finally:
                TransportMode.IPC.declaration.cleanup_endpoint(0, self.config)

    def request(self, seconds: float) -> bool:
        """Request cancellation once and bound the acknowledgment wait.

        A retained terminal receipt remains authoritative if completion won the
        connection race. The caller must check that receipt even after an ACK.
        """
        deadline = OperationDeadline.from_remaining_seconds(
            seconds, operation=f"cancel local operation {self.operation.hex}"
        )
        socket: zmq.Socket = zmq.Context.instance().socket(zmq.DEALER)
        try:
            socket.connect(self.address)
            socket.send_json(CancelRequest(execution_id=self.operation.hex).to_dict())
            if not socket.poll(deadline.remaining_milliseconds(), zmq.POLLIN):
                return False
            payload: object = socket.recv_json()
            if not isinstance(payload, Mapping):
                raise TypeError("Local cancellation response is not a mapping")
            response = CancelResponse.from_dict(payload)
            if response.status is not ResponseType.OK:
                raise RuntimeError(f"Local cancellation failed: {response.error}")
            return True
        finally:
            socket.close(linger=0)


class LocalOperationCancelEvent(Event):
    """An operation's existing cancellation token backed by its control socket."""

    def __init__(self, operation: OperationIdentity, socket: zmq.Socket) -> None:
        super().__init__()
        self.operation = operation
        self.socket = socket
        self.owner = ProcessIdentity.current()
        self.receiving_thread = current_thread()
        self.waiters: list[bytes] = []

    def is_set(self) -> bool:
        # Forked children must never read their parent's ZMQ socket. They keep
        # their own existing worker cancellation lifecycle instead.
        if not self.owner.is_current():
            return False
        # A copied execution context may share the token with another thread,
        # but only the socket's receiving thread may touch its ZMQ socket.
        if current_thread() is not self.receiving_thread:
            return super().is_set()
        # One control frame per checkpoint keeps cancellation checks bounded,
        # even when several observers request cancellation concurrently.
        try:
            peer, payload = self.socket.recv_multipart(flags=zmq.NOBLOCK)
        except zmq.Again:
            return super().is_set()
        value: object = json.loads(payload)
        if not isinstance(value, Mapping):
            raise TypeError("Local cancellation request is not a mapping")
        request = CancelRequest.from_dict(value)
        if request.execution_id != self.operation.hex:
            response = CancelResponse(
                status=ResponseType.ERROR,
                workers_killed=0,
                error="The cancellation request belongs to another operation",
            )
            self.socket.send_multipart([peer, json.dumps(response.to_dict()).encode()])
            return super().is_set()
        self.waiters.append(peer)
        self.set()
        return True

    def confirm_finished(self) -> None:
        """Acknowledge only after the owning operation's lifecycle has returned."""
        self.is_set()
        response = CancelResponse(
            status=ResponseType.OK,
            workers_killed=0,
            message=f"Local operation {self.operation.hex} finished; caller process retained",
        )
        payload = json.dumps(response.to_dict()).encode()
        for peer in self.waiters:
            self.socket.send_multipart([peer, payload])
