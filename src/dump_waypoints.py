#!/usr/bin/env python3
"""Dump active waypoints from a route XML file to JSON."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def dump_waypoints(xml_path: Path) -> None:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    output = {}
    for route in root.findall("route"):
        route_id = route.get("id")
        waypoints = []
        for pos in route.findall("waypoints/position"):
            waypoints.append({
                "x": float(pos.get("x")),
                "y": float(pos.get("y")),
                "z": float(pos.get("z")),
            })
        output[route_id] = {
            "road_id": route.get("road_id"),
            "town": route.get("town"),
            "waypoints": waypoints,
        }

    out_path = xml_path.with_suffix(".json")
    out_path.write_text(json.dumps(output, indent=2))
    print(f"Wrote {sum(len(v['waypoints']) for v in output.values())} waypoints to {out_path}")


if __name__ == "__main__":
    xml_file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "24333.xml"
    dump_waypoints(xml_file)
