import argparse
import subprocess
import time
import psutil
import shlex
import os

def parse_gpu_usage():
    try:
        output = subprocess.check_output(
            "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
            shell=True
        ).decode("utf-8")

        # Sum memory usage across GPUs
        total_used_mb = sum(int(x.strip()) for x in output.splitlines())
        return total_used_mb / 1024  # convert to GB
    except Exception as e:
        print(f"Error reading GPU usage: {e}")
        return 0.0


def kill_process_tree(pid):
    try:
        parent = psutil.Process(pid)
        for child in parent.children(recursive=True):
            child.kill()
        parent.kill()
    except psutil.NoSuchProcess:
        pass


def launch_carla(carla_exec, server_opts):
    """Starts the CARLA server and returns the Popen object."""
    cmd = f"{carla_exec} {server_opts}"
    print(f"[INFO] Launching CARLA: {cmd}")
    return subprocess.Popen(shlex.split(cmd))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--carla-root", default="~/carla", help="Path to CARLA installation")
    parser.add_argument("--server-opts", default="-RenderOffScreen --world-port=2000",
                        help="Options passed to CARLA server")
    parser.add_argument("--restart-delay", type=int, default=2,
                        help="Seconds to wait before restarting server")
    parser.add_argument("--gpu-threshold", type=float, default=12,
                        help="GPU usage threshold (in GB) to trigger restart")

    args = parser.parse_args()

    carla_root = os.path.expanduser(args.carla_root)
    carla_exec = os.path.join(carla_root, "CarlaUE4.sh")
    server_opts = args.server_opts

    while True:
        print(f"[{time.ctime()}] Starting CARLA server...")
        proc = launch_carla(carla_exec, server_opts)

        # monitor GPU usage while CARLA is running
        while proc.poll() is None:
            gpu_usage_gb = parse_gpu_usage()

            print(f"[GPU] Current usage: {gpu_usage_gb:.2f} GB")

            if gpu_usage_gb > args.gpu_threshold:
                print(f"[WARNING] GPU usage exceeded threshold "
                      f"({gpu_usage_gb:.2f} > {args.gpu_threshold})")
                print("[INFO] Restarting CARLA server...")
                
                kill_process_tree(proc.pid)
                break

            time.sleep(5)  # monitoring interval

        exit_code = proc.poll()
        print(f"[{time.ctime()}] CARLA exited with code {exit_code}")

        print(f"[{time.ctime()}] Restarting in {args.restart_delay} seconds...")
        time.sleep(args.restart_delay)


if __name__ == "__main__":
    main()
