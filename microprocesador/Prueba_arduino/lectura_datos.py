import io
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

raw_data = """x,y,z
1082.05,1339.03,875.97
715.83,-654.52,331.38
-321.31,-1087.02,-149.81
-1062.78,487.75,-626.97
-852.25,1180.99,-957.66
769.06,-1074.45,-956.54
1124.45,-709.27,-702.04
260.14,1190.29,-106.01
-784.72,492.48,376.19
-1057.98,-1334.98,885.20"""

data = np.loadtxt(io.StringIO(raw_data), delimiter=',', skiprows=1)

unvisited = set(range(len(data)))
current = 0
path = [current]
unvisited.remove(current)

while unvisited:
    distances = cdist([data[current]], data[list(unvisited)])[0]
    next_idx = np.argmin(distances)
    next_node = list(unvisited)[next_idx]
    path.append(next_node)
    unvisited.remove(next_node)
    current = next_node

path_coords = data[path]
path_closed = np.vstack([path_coords, path_coords[0]])

# Generar la gráfica 3D
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(data[:, 0], data[:, 1], data[:, 2], c='red', marker='o', s=50, label='Puntos')
#ax.plot(path_coords[:, 0], path_coords[:, 1], path_coords[:, 2], c='blue', linestyle='-', linewidth=2, label='Trayectoria')
ax.plot(path_closed[:, 0], path_closed[:, 1], path_closed[:, 2], c='blue', linestyle='-', linewidth=2, label='Trayectoria')

# Numerar los puntos en orden de recorrido
for i, idx in enumerate(path):
    ax.text(data[idx, 0], data[idx, 1], data[idx, 2], f' {idx}', fontsize=9, color='black')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Trayectoria 3D')
ax.set_zlim(-1000,1000)
ax.legend()
plt.show()