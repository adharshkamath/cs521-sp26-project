import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from src.config_sampler import ConfigSampler

with open("demos/figures/outer_points.json") as f:
    pts = json.load(f)

BOUNDS = ConfigSampler.CONFIG_VARS
precip = np.array([p["precipitation"] for p in pts])
speed  = np.array([p["npc_speed"]     for p in pts])

# distance to nearest decision boundary (precip=65 or speed=2.9)
dist = np.minimum(precip - 65.0, 2.9 - speed)

# background safe/unsafe regions
n = 400
pg = np.linspace(BOUNDS["precipitation"][0], BOUNDS["precipitation"][1], n)
sg = np.linspace(BOUNDS["npc_speed"][0],     BOUNDS["npc_speed"][1],     n)
P, S = np.meshgrid(pg, sg)
Z = ((P >= 65.0) & (S < 2.9)).astype(float)

fig, ax = plt.subplots(figsize=(6, 4))
ax.pcolormesh(P, S, Z,
              cmap=ListedColormap(["#c8e6c9", "#ffcdd2"]),
              vmin=0, vmax=1, shading="auto", alpha=0.5)

# decision boundary
ax.axvline(x=65.0, color="#555", lw=1.0, ls="--")
ax.hlines(y=2.9, xmin=65.0, xmax=100.0, color="#555", lw=1.0, ls="--")

# outer points coloured by distance to boundary
sc = ax.scatter(precip, speed, c=dist,
                cmap="RdYlGn", vmin=0, vmax=dist.max(),
                s=25, zorder=5, edgecolors="white", linewidths=0.4)
plt.colorbar(sc, ax=ax, label="distance to nearest boundary")

ax.set_xlim(BOUNDS["precipitation"])
ax.set_ylim(BOUNDS["npc_speed"])
ax.set_xlabel("precipitation")
ax.set_ylabel("npc_speed  (m/s)")
plt.tight_layout()
plt.savefig("demos/figures/outer_points.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved demos/figures/outer_points.png")
