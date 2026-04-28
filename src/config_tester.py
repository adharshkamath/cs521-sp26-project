import os
import sys
import numpy as np
import json
import subprocess
import os
import json
import socket
from config_sampler import ConfigSampler
import tempfile
import datetime
import time
import random
import signal
import threading
from copy import deepcopy as copy
from concurrent.futures import ProcessPoolExecutor, as_completed

MAX_RETRIES = 10
random.seed(42)


class ConfigTester:
    def __init__(self, num_reruns=1, model="transfuser"):

        self.model_path = ""
        self.runnner_cmd = ""

        if model == "latentTF" or model == "transfuser":
            self.model_path = "transfuser"
            self.runner_cmd = (
                "python leaderboard/leaderboard/leaderboard_evaluator_local.py "
                "--scenarios=${SCENARIOS}  "
                "--routes=${ROUTES} "
                "--repetitions=${REPETITIONS} "
                "--track=${CHALLENGE_TRACK_CODENAME} "
                "--checkpoint=${CHECKPOINT_ENDPOINT} "
                "--agent=${TEAM_AGENT} "
                "--agent-config=${TEAM_CONFIG} "
                "--debug=${DEBUG_CHALLENGE} "
            )
        elif model == "tf++":
            self.model_path = "carla_garage"
            self.runner_cmd = "python leaderboard/leaderboard/leaderboard_evaluator_local.py --routes=${ROUTES} --routes-subset {ROUTES_SUBSET} --checkpoint=${CHECKPOINT_ENDPOINT} --agent=${TEAM_AGENT}  --agent-config=${TEAM_CONFIG} "
        elif model == "lead":
            self.model_path = "lead"
            self.runner_cmd = "python lead/leaderboard_wrapper.py --routes=${ROUTES} --checkpoint=${CHECKPOINT_ENDPOINT} "
        self.root_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), f"models/{self.model_path}")
        )

        # get self process id
        self_pid = os.getpid()
        random.seed(self_pid)
        random_int = random.randint(20, 1000)
        # add random int to self pid to get unique port numbers for each instance of ConfigTester
        self.port = 2000 + random_int
        self.trafficManagerPort = 3000 + random_int
        self.num_reruns = num_reruns
        self.gpu_id = None  # will be set in test_config based on current usage

    def export_to_video(self, save_path="logs/"):
        """
        Export the simulation logs to video.
        """
        save_path = os.path.abspath(save_path)

        try:
            # run the command
            export_cmd = "ffmpeg -y -loglevel error -framerate 20 {input_options} -i %d.png -c:v libx264 -crf 18 -pix_fmt yuv420p {path}/recording.mp4"
            if self.model_path == "carla_garage":
                input_options = "-start_number 5"
            else:
                input_options = ""
            export_cmd_model = export_cmd.format(
                path=save_path, input_options=input_options
            )
            process = subprocess.Popen(
                export_cmd_model, shell=True, cwd=save_path, env=os.environ
            )
            process.communicate()
            if process.returncode != 0:
                print("Error exporting video.")
            else:
                print("Video exported successfully.")

            export_cmd = "ffmpeg -loglevel error -framerate 20 -i %d.png -c:v libx264 -crf 18 -pix_fmt yuv420p recording.mp4"
            process = subprocess.Popen(
                export_cmd,
                shell=True,
                cwd=os.path.join(save_path, "original_rgb"),
                env=os.environ,
            )
            process.communicate()
            if process.returncode != 0:
                print("Error exporting original video.")
            else:
                print("Original video exported successfully.")
            # move the video to save_path
            os.rename(
                os.path.join(save_path, "original_rgb", "recording.mp4"),
                os.path.join(save_path, "original_recording.mp4"),
            )
            # cleanup images
            for file in os.listdir(save_path):
                if file.endswith(".png"):
                    os.remove(os.path.join(save_path, file))
            original_rgb_path = os.path.join(save_path, "original_rgb")
            for file in os.listdir(original_rgb_path):
                if file.endswith(".png"):
                    os.remove(os.path.join(original_rgb_path, file))
            os.rmdir(original_rgb_path)
        except Exception as e:
            print(f"Exception occurred while exporting video: {str(e)}")

    def start_carla_server(self):
        """
        Start the CARLA server.
        """
        gpu_id = getattr(self, "gpu_id", None)
        carla_path = os.environ.get("CARLA_PATH", "/home/adharsh")
        if gpu_id is None:
            gpu_id = self.get_least_used_gpu()
        cmd = f"{carla_path}/CarlaUE4.sh -RenderOffScreen --world-port={self.port} -graphicsadapter={gpu_id}"
        dir = os.path.abspath(os.path.dirname(__file__))
        process = subprocess.Popen(
            cmd, shell=True, cwd=dir, env=os.environ, preexec_fn=os.setsid
        )
        return process

    def wait_for_carla(self, timeout=20):
        start = time.time()
        while time.time() - start < timeout:
            try:
                with socket.create_connection(("localhost", self.port), timeout=2):
                    return True
            except (ConnectionRefusedError, OSError):
                time.sleep(2)
        return False

    def stop_carla_server(self, process):
        """
        Stop the CARLA server.
        """
        if process is None:
            return

        try:
            pgid = os.getpgid(process.pid)
            os.killpg(pgid, signal.SIGTERM)  # graceful shutdown
            process.wait(timeout=5)  # wait for the process to exit
        except subprocess.TimeoutExpired:
            print("CARLA did not exit, killing forcefully.")
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # already dead
        finally:
            print("CARLA server stopped.")

    def run_simulation(
        self,
        dataset_path="datasets_v1/dataset.json",
        sim_id=0,
        expt_id=0,
        config_path="",
    ):
        """
        Run the simulation with specified parameters.
        """

        carla_proc = self.start_carla_server()
        if not self.wait_for_carla(timeout=20):
            print(f"CARLA server did not become ready on port {self.port} within 20s")
            self.stop_carla_server(carla_proc)
            return -1
        runner_cmd = copy(self.runner_cmd)
        runner_cmd = runner_cmd + f"--port={self.port} "
        save_path = f"{expt_id}/logs/simulation_{sim_id}"
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        save_path = os.path.abspath(save_path)

        if self.model_path == "transfuser":
            runner_cmd = (
                runner_cmd
                + f"--dataset-path={dataset_path} --trafficManagerPort={self.trafficManagerPort} "
            )
        elif self.model_path == "carla_garage":
            runner_cmd = (
                runner_cmd + f"--traffic-manager-port={self.trafficManagerPort} "
            )

        if self.model_path == "lead":
            gpu_id = self.get_least_used_gpu()
            runner_cmd = (
                runner_cmd
                + f"--traffic-manager-port={self.trafficManagerPort} --output-dir={save_path} --bench2drive --gpu {gpu_id} "
            )

        os.environ["SAVE_PATH"] = save_path
        if not config_path or not os.path.exists(config_path):
            raise ValueError("Config path must be provided to run the simulation.")
        os.environ["ROUTES"] = config_path
        if self.model_path == "lead":
            os.environ["CHECKPOINT_ENDPOINT"] = (
                "outputs/checkpoints/visiononly_resnet34"
            )
            os.environ["LEAD_PROJECT_ROOT"] = self.root_path
            os.environ["CARLA_ROOT"] = "/home/adharsh/"
            os.environ["PYTHONPATH"] = (
                "/home/adharsh/PythonAPI/carla" + ":" + os.environ.get("PYTHONPATH", "")
            )
            sys_path = os.environ["PATH"]
            os.environ["PATH"] = self.root_path + ":" + sys_path
            os.environ["PATH"] = self.root_path + "/scripts" + ":" + sys_path
            os.environ["LEAD_CLOSED_LOOP_CONFIG"] = (
                "produce_debug_video=true produce_input_video=true"
            )

        print(f"Using routes file: {config_path}")
        try:
            # run the command
            process = subprocess.Popen(
                runner_cmd, shell=True, cwd=self.root_path, env=os.environ
            )
            _, error = process.communicate()
            if process.returncode != 0 and process.returncode != 108:
                print(f"Error running simulation: {error}")
            elif process.returncode == 108:
                print(
                    f"Simulation completed with config unsafe result (return code 108)."
                )
            else:
                print("Simulation completed successfully.")
                if self.model_path != "lead":
                    self.export_to_video(save_path=os.environ["SAVE_PATH"])
        except Exception as e:
            print(f"Exception occurred while running simulation: {str(e)}")
        finally:
            if carla_proc:
                self.stop_carla_server(carla_proc)
            self.kill_process_on_port(self.port)
            self.kill_process_on_port(self.trafficManagerPort)
            return process.returncode

    def kill_process_on_port(self, port):
        try:
            pids = subprocess.check_output(["lsof", "-ti", f":{port}"]).decode().split()
            for pid in pids:
                os.kill(int(pid), signal.SIGKILL)
        except subprocess.CalledProcessError:
            pass

    def cleanup_video(self, save_path):
        """
        Cleanup original video if exists.
        """
        original_video_path = os.path.join(save_path, "original_recording.mp4")
        if os.path.exists(original_video_path):
            os.remove(original_video_path)

    def dump_config_to_xml(self, config: dict, file_path: str, lb_version=1):
        print(f"Dumping config to XML: {config}")
        xml_string = "<?xml version='1.0' encoding='UTF-8'?>\n"
        routes_begin = "<routes>\n"
        routes_end = "</routes>\n"

        weather_template = '  <weather cloudiness="{cloudiness}" precipitation="{precipitation}" precipitation_deposits="{precipitation_deposits}" wind_intensity="{wind_intensity}" sun_azimuth_angle="{sun_azimuth_angle}" sun_altitude_angle="{sun_altitude_angle}" fog_density="{fog_density}" wetness="{wetness}" dust_storm="{dust_storm}" route_percentage="{route_percentage}"/>\n'

        if lb_version == 1:
            route_begin = '  <route id="{id}" town="{town}">\n'
            route_end = "  </route>\n"
            waypoint_template = '    <waypoint x="{x}" y="{y}" z="{z}" pitch="{pitch}" roll="{roll}" yaw="{yaw}"/>\n'

            other_config_template = '  <other_config npc_speed="{npc_speed}" npc_min_starting_distance="{npc_min_starting_distance}" />\n'

            xml_string += routes_begin

            xml_string += route_begin.format(
                id=config.get("id", 0), town=config.get("town", "Town01")
            )
            for waypoint in config["waypoints"]:
                xml_string += waypoint_template.format(
                    x=waypoint["x"],
                    y=waypoint["y"],
                    z=waypoint["z"],
                    pitch=waypoint["pitch"],
                    roll=waypoint["roll"],
                    yaw=waypoint["yaw"],
                )
            xml_string += weather_template.format(
                cloudiness=config["cloudiness"],
                precipitation=config["precipitation"],
                precipitation_deposits=config["precipitation_deposits"],
                wind_intensity=config["wind_intensity"],
                sun_azimuth_angle=config["sun_azimuth_angle"],
                sun_altitude_angle=config["sun_altitude_angle"],
                fog_density=config["fog_density"],
                wetness=config["wetness"],
                dust_storm=config["dust_storm"],
            )
            xml_string += other_config_template.format(
                npc_speed=config["npc_speed"],
                npc_min_starting_distance=config["npc_min_starting_distance"],
            )
            xml_string += route_end
            xml_string += routes_end
        elif lb_version == 2:

            route_begin = '  <route id="{id}" road_id="{road_id}" town="{town}">\n'
            route_end = "  </route>\n"
            waypoints_start = "    <waypoints>\n"
            waypoints_end = "    </waypoints>\n"
            waypoint_template = '      <position x="{x}" y="{y}" z="{z}" />\n'

            scenarios_start = "    <scenarios>\n"
            scenarios_end = "    </scenarios>\n"
            scenario_template = '      <scenario name="{name}" type="{type}">\n'
            scenario_end = "      </scenario>\n"

            xml_string += routes_begin

            xml_string += route_begin.format(
                id=config.get("id", 0),
                road_id=config.get("road_id", "0"),
                town=config.get("town", "Town15"),
            )
            xml_string += waypoints_start
            for waypoint in config["waypoints"]:
                xml_string += waypoint_template.format(
                    x=waypoint["x"],
                    y=waypoint["y"],
                    z=waypoint["z"],
                )
            xml_string += waypoints_end
            xml_string += scenarios_start
            xml_string += scenario_template.format(
                name=config["scenarios"].get("name", "Scenario1"),
                type=config["scenarios"].get("type", "ScenarioType1"),
            )
            for param, value in config["scenarios"].get("parameters", {}).items():
                if isinstance(value, (int, float, str)):
                    xml_string += f'        <{param} value="{value}" />\n'
                elif isinstance(value, dict):
                    xml_string += f"        <{param} "
                    for sub_param, sub_value in value.items():
                        xml_string += f'{sub_param}="{sub_value}" '
                    xml_string += "/>\n"

            if "other_actors" in config["scenarios"]:
                for actor in config["scenarios"]["other_actors"]:
                    xml_string += (
                        f'        <other_actor speed="{actor.get("speed", 0)}" />\n'
                    )

            xml_string += scenario_end
            xml_string += scenarios_end
            weathers_start = "    <weathers>\n"
            weathers_end = "    </weathers>\n"
            xml_string += weathers_start

            xml_string += weather_template.format(
                cloudiness=config["weather"].get("cloudiness", 0),
                precipitation=config["weather"].get("precipitation", 0),
                precipitation_deposits=config["weather"].get(
                    "precipitation_deposits", 0
                ),
                wind_intensity=config["weather"].get("wind_intensity", 0),
                sun_azimuth_angle=config["weather"].get("sun_azimuth_angle", 0),
                sun_altitude_angle=config["weather"].get("sun_altitude_angle", 0),
                fog_density=config["weather"].get("fog_density", 0),
                wetness=config["weather"].get("wetness", 0),
                dust_storm=config["weather"].get("dust_storm", 0),
                route_percentage=0,
            )
            xml_string += weather_template.format(
                cloudiness=config["weather"].get("cloudiness", 0),
                precipitation=config["weather"].get("precipitation", 0),
                precipitation_deposits=config["weather"].get(
                    "precipitation_deposits", 0
                ),
                wind_intensity=config["weather"].get("wind_intensity", 0),
                sun_azimuth_angle=config["weather"].get("sun_azimuth_angle", 0),
                sun_altitude_angle=config["weather"].get("sun_altitude_angle", 0),
                fog_density=config["weather"].get("fog_density", 0),
                wetness=config["weather"].get("wetness", 0),
                dust_storm=config["weather"].get("dust_storm", 0),
                route_percentage=100,
            )
            xml_string += weathers_end
            xml_string += route_end
            xml_string += routes_end

        with open(file_path, "w") as file:
            file.write(xml_string)

    def simulated_test_config(self, config, sim_id, expt_id, scenario="Scenario4"):
        """
        Simulate the testing of the configuration without actually running the simulation.
        This is a placeholder for testing the logic of the test_config function.
        """
        print(f"Simulating test for config: {config}")
        # Simulate some processing time
        fog_density = config.get("fog_density", 0)
        npc_speed = config.get("npc_speed", 0)
        if fog_density > 30 or (npc_speed > 0.9 and npc_speed < 1.5):
            success = False
        else:
            success = True
        print(
            f"Simulated test result for {config}: {'SUCCESS' if success else 'FAILURE'}"
        )
        dataset = {"label": success}
        return (success, dataset)

    def get_least_used_gpu(self):
        # get usage of two gpus and return the one with less usage
        try:
            gpu_usage = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,nounits,noheader",
                ]
            ).decode()
            gpu_usage = [int(x) for x in gpu_usage.strip().split("\n")]
            return gpu_usage.index(min(gpu_usage))
        except Exception as e:
            print(f"Error getting GPU memory usage: {str(e)}")
            return 0  # default to gpu 0 if there's an error

    def test_config(self, config, sim_id, expt_id, scenario="Scenario4", lb_version=1):
        """
        Test the configuration by dumping it to XML and running a simulation.
        """
        # return self.simulated_test_config(config, sim_id, expt_id, scenario)
        # random file path inside models/transfuser/leaderboard/data/training/routes/Scenario4/
        with tempfile.NamedTemporaryFile(
            delete=True, suffix=".xml"
        ) as temp_config_file:
            self.dump_config_to_xml(
                config, temp_config_file.name, lb_version=lb_version
            )
            print(f"Configuration dumped to temporary file: {temp_config_file.name}")
            for i in range(self.num_reruns):
                print(
                    f"Running simulation for config {sim_id}, attempt {i+1}/{self.num_reruns}"
                )
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=".json"
                ) as temp_dataset_file:
                    dataset_path = temp_dataset_file.name
                    retries = 0
                    status = None
                    while retries < MAX_RETRIES:
                        status = self.run_simulation(
                            dataset_path=dataset_path,
                            sim_id=sim_id,
                            expt_id=expt_id,
                            config_path=temp_config_file.name,
                        )
                        if (
                            status == 0 or status == 108
                        ):  # success or specific failure code that indicates config is unsafe
                            break
                        print(
                            f"Retrying simulation. Attempts left: {MAX_RETRIES - retries}"
                        )
                        retries += 1
                        time.sleep(2)  # wait before retrying

                    # remove the temporary config file
                    if status != 0 and status != 108:
                        print(f"Simulation failed to run.")
                        return (False, None)
                    # try:
                    #     with open(dataset_path, "r") as f:
                    #         dataset = json.load(f)
                    # except Exception as e:
                    #     print(
                    #         f"Error loading dataset from {dataset_path}: {str(e)}. Need to rerun the simulation."
                    #     )
                    #     return (False, None)
                    if status == 0:
                        print(f"Simulation was safe.")
                        # self.cleanup_video(os.environ["SAVE_PATH"])
                        continue
                    else:
                        print(f"Simulation was unsafe.")
                        return (False, "config_unsafe")

        return (True, "config_safe")


def _test_config_worker(args):
    config, sim_id, expt_id, port, tm_port, gpu_id, model, route_id, lb_version = args
    tester = ConfigTester(model=model, num_reruns=1)
    tester.port = port
    tester.trafficManagerPort = tm_port
    tester.gpu_id = gpu_id
    return sim_id, tester.test_config(config, sim_id, expt_id, lb_version=lb_version)


def test_configs_parallel(
    configs,
    expt_id,
    max_workers=3,
    base_port=2100,
    port_step=20,
    model="transfuser",
    route_id=0,
    lb_version=1,
):
    try:
        gpu_count = len(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,nounits,noheader",
                ]
            )
            .decode()
            .strip()
            .split("\n")
        )
    except Exception:
        gpu_count = 1

    tasks = [
        (
            cfg[1],
            cfg[0],
            expt_id,
            base_port + i * port_step,
            3000 + i * port_step,
            i % gpu_count,
            model,
            0,
            lb_version,
        )
        for i, cfg in enumerate(configs)
    ]
    results = {}
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_test_config_worker, t): t for t in tasks}
        for future in as_completed(futures):
            sim_id, (success, dataset) = future.result()
            if dataset is None:
                success = None
            results[sim_id] = (success, dataset)
            print(f"Config {sim_id}: {'SUCCESS' if success else 'FAIL'}")

    final_results = [(cfg[0], cfg[1], results[cfg[0]][0]) for cfg in configs]
    return final_results


if __name__ == "__main__":
    tester = ConfigTester(model="lead")
    fixed_config = None
    with open("fixed_configs/fixed_config_24333.json", "r") as f:
        fixed_config = json.load(f)
    sampler = ConfigSampler(
        config_space={
            "cloudiness": (0, 100),
            "precipitation": (0, 100),
            "precipitation_deposits": (0, 100),
            "wind_intensity": (0, 100),
            "sun_azimuth_angle": (0, 360),
            "sun_altitude_angle": (0, 90),
            "fog_density": (0, 100),
            "wetness": (0, 100),
            "dust_storm": (0, 100),
            "npc_speed": (0.0, 5.0),
            "npc_min_starting_distance": (5.0, 10.0),
        },
        fixed_config=fixed_config,
    )
    config = {
        "weather": {
            "npc_speed": 1.0,
            "cloudiness": 50.0,
            "precipitation": 0.0,
            "wind_intensity": 0.0,
            "fog_density": 0.0,
            "sun_azimuth_angle": 0.0,
            "sun_altitude_angle": 70.0,
        },
        "scenarios": {"parameters": {"other_actors": {"speed": 1.0}}},
    }
    w_defaults = sampler.add_defaults_to_config(config)
    print("=" * 50)
    print(f"Config with defaults added: {w_defaults}")
    print("=" * 50)
    _ = tester.dump_config_to_xml(w_defaults, "test_config.xml", lb_version=2)
    exit(0)
    sampler = ConfigSampler(
        config_space={
            "cloudiness": (0, 100),
            "precipitation": (0, 100),
            "precipitation_deposits": (0, 100),
            "wind_intensity": (0, 100),
            "sun_azimuth_angle": (0, 360),
            "sun_altitude_angle": (0, 90),
            "fog_density": (0, 100),
            "wetness": (0, 100),
            "dust_storm": (0, 100),
            "npc_speed": (0.0, 5.0),
            "npc_min_starting_distance": (5.0, 10.0),
        },
        fixed_config={
            "waypoints": [
                {
                    "x": 154.060257,
                    "y": 16.197557,
                    "z": 0.0,
                    "pitch": 0.0,
                    "roll": 0.0,
                    "yaw": 90.069595,
                },
                {
                    "x": 114.989754,
                    "y": 55.497005,
                    "z": 0.0,
                    "pitch": 0.0,
                    "roll": 0.0,
                    "yaw": 179.993011,
                },
            ]
        },
    )
    sample_config = sampler.sample_config_from_space()
    print(f"Testing sample configuration: {sample_config}")
    success, dataset = tester.test_config(sample_config, sim_id=0, expt_id=0)
    if success:
        print("Configuration succeeded with dataset.")
    else:
        print("Configuration failed or simulation did not run.")
