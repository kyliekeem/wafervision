
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Create a 25x25 wafer map
wafer_map = np.zeros((25, 25), dtype=int)

# Generate wafer shape
rows, cols = np.indices((25, 25))

on_wafer = (rows - 12)**2 + (cols - 12)**2 <= 11**2

# 1 = Passing die
wafer_map[on_wafer] = 1

# 2 = Failing die (center defect pattern)
center_defect = (
    on_wafer
    & (np.abs(rows - 12) <= 2)
    & (np.abs(cols - 12) <= 2)
)

wafer_map[center_defect] = 2

# Visualize wafer map
colors = ListedColormap(["#303030", "#7BC8A4", "#F26B6B"])

plt.figure(figsize=(6, 6))
plt.imshow(
    wafer_map,
    cmap=colors,
    vmin=0,
    vmax=2,
    interpolation="nearest"
)

plt.title("WaferVision - Simulated Center Defect")
plt.axis("off")

plt.savefig("sample_wafer_map.png", dpi=150)
plt.show()
