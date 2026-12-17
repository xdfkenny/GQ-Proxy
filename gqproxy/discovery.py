"""UDP discovery responder: lets phone nodes find this proxy without a fixed IP.

A VREM-S phone configured with host ``0.0.0.0`` (or no host at all) sends a
UDP broadcast ``VREMDISCOVER`` to port 8730 from the same LAN. This responder
answers with ``GQPROXY <version>`` straight back to the sender, and the phone
learns the proxy's address from the reply's source IP - so the same APK works
against the 24/7 laptop, a Linux server, or any other box running the proxy.

Started by ``__main__.amain`` next to the other servers; failure to bind (e.g.
firewall/another instance) only costs discovery, never the proxy itself.
"""
from __future__ import annotations

import asyncio
import socket

DISCOVERY_PORT = 8730
MAGIC = b"VREMDISCOVER"
REPLY = b"GQPROXY 1"


class DiscoveryResponder:
    def __init__(self, port: int = DISCOVERY_PORT, log=lambda m: print(m, flush=True)):
        self.port = port
        self.log = log
        self._transport = None

    def _protocol(self):
        responder = self

        class _Proto(asyncio.DatagramProtocol):
            def datagram_received(self, data: bytes, addr):
                if data.strip().upper() == MAGIC:
                    try:
                        responder._transport.sendto(REPLY, addr)
                    except OSError:
                        pass

            def error_received(self, exc):
                pass

        return _Proto()

    async def start(self) -> None:
        try:
            loop = asyncio.get_running_loop()
            self._transport, _ = await loop.create_datagram_endpoint(
                self._protocol, local_addr=("0.0.0.0", self.port),
                reuse_port=False, allow_broadcast=True)
            self.log(f"[discovery] phone nodes can auto-find this proxy on UDP {self.port}")
        except OSError as e:
            self.log(f"[discovery] disabled ({e})")
