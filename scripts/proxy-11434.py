#!/usr/bin/env python3
"""把 llama-server(127.0.0.1:18084) 代理到 10.126.126.127:11434 和 127.0.0.1:11434。
只监听 EasyTier 虚拟网卡和回环，不暴露物理网卡。纯 TCP 转发，支持 SSE 流式。"""
import asyncio
import sys

LISTEN = [("10.126.126.127", 11434), ("127.0.0.1", 11434)]
UPSTREAM = ("127.0.0.1", 18084)
BUF = 65536


async def pipe(reader, writer):
    try:
        while True:
            data = await reader.read(BUF)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
        pass
    finally:
        try:
            if writer.can_write_eof():
                writer.write_eof()
        except Exception:
            pass


async def handle(cr, cw):
    try:
        ur, uw = await asyncio.wait_for(asyncio.open_connection(*UPSTREAM), timeout=10)
    except Exception as e:
        print("upstream fail:", e, flush=True)
        cw.close()
        return
    await asyncio.gather(pipe(cr, uw), pipe(ur, cw))
    for w in (uw, cw):
        try:
            w.close()
        except Exception:
            pass


async def main():
    servers = []
    for host, port in LISTEN:
        try:
            s = await asyncio.start_server(handle, host, port, backlog=256)
            servers.append(s)
            print(f"listening {host}:{port} -> {UPSTREAM[0]}:{UPSTREAM[1]}", flush=True)
        except OSError as e:
            print(f"bind {host}:{port} failed: {e}", flush=True)
    if not servers:
        sys.exit(1)
    await asyncio.gather(*[s.serve_forever() for s in servers])


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
