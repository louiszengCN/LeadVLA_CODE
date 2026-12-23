import socket
import time


def wait_for_carla(host, port, process, timeout):
    import carla

    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"CARLA exited during startup with code {process.returncode}")
        try:
            with socket.create_connection((host, port), timeout=1.0):
                pass
        except OSError:
            time.sleep(1.0)
            continue
        try:
            client = carla.Client(host, port)
            client.set_timeout(3.0)
            client.get_world().get_map()
            return
        except RuntimeError:
            time.sleep(1.0)
    raise TimeoutError(f"CARLA RPC port {port} was not ready after {timeout}s")
