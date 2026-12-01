#!/usr/bin/env python3
import argparse
from collections import OrderedDict
import socket
import struct
import sys
import threading
import time

MAGIC = b"DFT3"
VERSION = 2
REQUEST = struct.Struct("<4sII32sQQQIIIIIIIQffII")
RESPONSE = struct.Struct("<4sIIQQ")
NODE = struct.Struct("<IIIIf")
FOOTER = struct.Struct("<8I4I")
ROOT_PARENT = 0xFFFFFFFF
STATUS_OK, STATUS_BAD_REQUEST = 0, 1
TOKEN_BYTES = 4
DEFAULT_MAX_COMMITTED_TOKENS = 262144
DEFAULT_MAX_RULES = 256
DEFAULT_MAX_CLIENTS = 64
DEFAULT_CLIENT_TIMEOUT_S = 30.0


class Replay:
    def __init__(self, capacity, max_rules=DEFAULT_MAX_RULES):
        self.capacity = capacity
        self.max_rules = max(1, max_rules)
        self.streams = OrderedDict()

    def continuation(self, rule, committed):
        streams = self.streams.get(rule)
        if not streams:
            return b""
        self.streams.move_to_end(rule)
        best = b""
        for stream in streams:
            if len(stream) > len(committed) and len(stream) > len(best) + len(committed) and stream.startswith(committed):
                best = stream[len(committed):]
        return best

    def learn(self, rule, committed):
        streams = self.streams.get(rule)
        if streams is None:
            while len(self.streams) >= self.max_rules:
                self.streams.popitem(last=False)
            streams = []
            self.streams[rule] = streams
        else:
            self.streams.move_to_end(rule)
        for index, stream in enumerate(streams):
            if stream.startswith(committed):
                return
            if committed.startswith(stream):
                streams[index] = committed
                return
        streams.append(committed)
        if len(streams) > self.capacity:
            del streams[0]
        while self.count() > self.capacity:
            oldest_rule, oldest_streams = next(iter(self.streams.items()))
            del oldest_streams[0]
            if not oldest_streams:
                self.streams.popitem(last=False)

    def count(self):
        return sum(len(streams) for streams in self.streams.values())

    def rule_count(self):
        return len(self.streams)


def read_exact(connection, count):
    if count < 0:
        return None
    chunks, got = [], 0
    while got < count:
        part = connection.recv(min(count - got, 1 << 20))
        if not part:
            return None
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def reply_bytes(status, nodes, sequence, generation, elapsed_us):
    return RESPONSE.pack(MAGIC, status, len(nodes), sequence, generation) + b"".join(NODE.pack(*node) for node in nodes) + \
        FOOTER.pack(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, elapsed_us, 0)


class Server:
    def __init__(self, args):
        self.args = args
        self.replay = Replay(args.streams, max_rules=args.max_rules)
        self.stats = {"requests": 0, "drafted": 0, "draft_tokens": 0, "unknown": 0, "bad": 0, "silent": 0}
        self.drafts_sent = 0
        self.lock = threading.Lock()
        self.client_slots = threading.BoundedSemaphore(args.max_clients)

    def answer(self, fields, body):
        (magic, version, mask, _target, sequence, generation, position, anchor, committed_count, tap_rows, depth, _budget, _max_depth, max_nodes,
         seed, inverse_temperature, nucleus, top_k, _reserved) = fields
        if magic != MAGIC or version != VERSION or mask == 0 or tap_rows != 0 or committed_count != position + 1 or depth == 0 or max_nodes == 0 or \
                len(body) != TOKEN_BYTES * committed_count or struct.unpack_from("<I", body, TOKEN_BYTES * position)[0] != anchor:
            with self.lock:
                self.stats["bad"] += 1
            return reply_bytes(STATUS_BAD_REQUEST, [], sequence, generation, 0)
        source_bit = mask & -mask
        rule = (seed, inverse_temperature, nucleus, top_k)
        with self.lock:
            following = self.replay.continuation(rule, body)
            self.replay.learn(rule, body)
            nodes = [(anchor, ROOT_PARENT, 0, source_bit, 1.0)]
            for index in range(min(depth, max_nodes - 1, len(following) // TOKEN_BYTES)):
                token = struct.unpack_from("<I", following, TOKEN_BYTES * index)[0]
                self.drafts_sent += 1
                if self.args.wrong_every != 0 and self.drafts_sent % self.args.wrong_every == 0:
                    token ^= 1
                nodes.append((token, index, index + 1, source_bit, self.args.confidence))
            self.stats["drafted" if len(nodes) > 1 else "unknown"] += 1
            self.stats["draft_tokens"] += len(nodes) - 1
        return reply_bytes(STATUS_OK, nodes, sequence, generation, int(self.args.delay_ms * 1000))

    def serve(self, connection):
        connection.settimeout(self.args.client_timeout)
        while True:
            header = read_exact(connection, REQUEST.size)
            if header is None or header[:4] != MAGIC:
                return
            fields = REQUEST.unpack(header)
            sequence, generation, committed_count = fields[4], fields[5], fields[8]
            if committed_count == 0 or committed_count > self.args.max_committed_tokens:
                with self.lock:
                    self.stats["requests"] += 1
                    self.stats["bad"] += 1
                connection.sendall(reply_bytes(STATUS_BAD_REQUEST, [], sequence, generation, 0))
                return
            body = read_exact(connection, TOKEN_BYTES * committed_count)
            if body is None:
                return
            with self.lock:
                self.stats["requests"] += 1
                request_number = self.stats["requests"]
            reply = self.answer(fields, body)
            if self.args.silent_every != 0 and request_number % self.args.silent_every == 0:
                with self.lock:
                    self.stats["silent"] += 1
                try:
                    while connection.recv(1 << 16):
                        pass
                except socket.timeout:
                    pass
                return
            if self.args.delay_ms > 0:
                time.sleep(self.args.delay_ms / 1000.0)
            connection.sendall(reply)
            if request_number % self.args.report_every == 0:
                self.report()

    def report(self):
        with self.lock:
            summary = " ".join(f"{key}={value}" for key, value in self.stats.items())
            stream_count = self.replay.count()
            rule_count = self.replay.rule_count()
        print(f"DRAFT-REPLAY {summary} streams={stream_count} rules={rule_count}", flush=True)

    def _handle_client(self, connection):
        try:
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.serve(connection)
        except (OSError, socket.timeout) as error:
            print(f"DRAFT-REPLAY-CLIENT-ERROR {error}", flush=True)
        finally:
            try:
                connection.close()
            except OSError:
                pass
            self.client_slots.release()
            self.report()

    def run(self):
        listener = socket.create_server((self.args.host, self.args.port))
        print(f"DRAFT-REPLAY-READY {self.args.host}:{listener.getsockname()[1]} delay_ms={self.args.delay_ms:g} confidence={self.args.confidence:g} "
              f"wrong_every={self.args.wrong_every} silent_every={self.args.silent_every}", flush=True)
        while True:
            connection, _peer = listener.accept()
            if not self.client_slots.acquire(blocking=False):
                try:
                    connection.close()
                except OSError:
                    pass
                continue
            worker = threading.Thread(target=self._handle_client, args=(connection,), daemon=True)
            worker.start()


def main():
    parser = argparse.ArgumentParser(description="DFT3 draft server that replays the token streams its requests have shown it")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--delay-ms", type=float, default=0.0)
    parser.add_argument("--confidence", type=float, default=0.9)
    parser.add_argument("--wrong-every", type=int, default=0)
    parser.add_argument("--silent-every", type=int, default=0)
    parser.add_argument("--streams", type=int, default=256)
    parser.add_argument("--max-rules", type=int, default=DEFAULT_MAX_RULES)
    parser.add_argument("--max-committed-tokens", type=int, default=DEFAULT_MAX_COMMITTED_TOKENS)
    parser.add_argument("--max-clients", type=int, default=DEFAULT_MAX_CLIENTS)
    parser.add_argument("--client-timeout", type=float, default=DEFAULT_CLIENT_TIMEOUT_S)
    parser.add_argument("--report-every", type=int, default=64)
    args = parser.parse_args()
    if (args.delay_ms < 0 or not 0.0 <= args.confidence <= 1.0 or args.wrong_every < 0 or args.silent_every < 0 or
            args.streams < 1 or args.max_rules < 1 or args.max_committed_tokens < 1 or args.max_clients < 1 or
            args.client_timeout <= 0.0 or args.report_every < 1):
        parser.error("invalid numeric parameter bounds")
    try:
        Server(args).run()
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
