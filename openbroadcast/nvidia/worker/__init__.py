"""The NVIDIA worker process, which hosts NVIDIA's runtimes outside the application.

server.py   the worker (runs NVIDIA's runtimes; under ZLUDA on AMD GPUs)
client.py   start it, talk to it, proxies with the bindings' interfaces
service.py  the engine's owner of the worker: start, load models ahead of use, restart
protocol.py JSON control messages and shared-memory buffers
"""
