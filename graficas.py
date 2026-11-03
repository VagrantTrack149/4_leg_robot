import numpy as np
import matplotlib.pyplot as plt

# Parámetros de configuración globales
FACTOR_ESCALA = 100.0
n_puntos = 50  # Puedes ajustar el número de puntos según tus necesidades
tipos_trayectoria = ["lissajous", "helice", "circulo", "espiral"]

def generar_trayectoria_py(tipo, n_puntos):
    trayectoria = np.zeros((n_puntos, 3))
    
    for i in range(n_puntos):
        if tipo == "lissajous":
            t = 2.0 * np.pi * i / (n_puntos - 1)
            x = np.sin(2.0 * t)
            y = np.sin(3.0 * t)
            z = np.cos(t)
        elif tipo == "helice":
            t = 2.0 * np.pi * i / (n_puntos - 1)
            x = np.cos(t)
            y = np.sin(t)
            z = i / (n_puntos - 1)
        elif tipo == "circulo":
            t = 2.0 * np.pi * i / (n_puntos - 1)
            x = np.cos(t)
            y = np.sin(t)
            z = 0.0
        elif tipo == "espiral":
            t = 4.0 * np.pi * i / (n_puntos - 1)
            r = 0.1 + 0.9 * (i / (n_puntos - 1))
            x = r * np.cos(t)
            y = r * np.sin(t)
            z = i / (n_puntos - 1)

        # Aplicar el factor de escala y redondeo idéntico al C++
        trayectoria[i] = [
            round(x * FACTOR_ESCALA),
            round(y * FACTOR_ESCALA),
            round(z * FACTOR_ESCALA)
        ]
        
    return trayectoria

# Iterar sobre cada tipo para generar, graficar y guardar de forma automatizada
for tipo in tipos_trayectoria:
    # 1. Obtener los puntos base (análogo a data en tu estructura)
    data = generar_trayectoria_py(tipo, n_puntos)
    
    # Definir índices de recorrido y la ruta cerrada o continua
    path = np.arange(n_puntos)
    path_closed = data  # Para trazar la línea continua sobre los mismos puntos
    
    # 2. Inicializar la figura 3D
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 3. Representar dispersión de puntos y líneas de la trayectoria
    ax.scatter(data[:, 0], data[:, 1], data[:, 2], c='red', marker='o', s=50, label='Puntos')
    ax.plot(path_closed[:, 0], path_closed[:, 1], path_closed[:, 2], c='blue', linestyle='-', linewidth=2, label='Trayectoria')

    # 4. Numerar los puntos secuencialmente en orden de recorrido
    for i, idx in enumerate(path):
        ax.text(data[idx, 0], data[idx, 1], data[idx, 2], f' {int(idx)}', fontsize=9, color='black')

    # 5. Etiquetas y personalización de ejes
    ax.set_xlabel('Eje X (Escalado)')
    ax.set_ylabel('Eje Y (Escalado)')
    ax.set_zlabel('Eje Z (Escalado)')
    ax.set_title(f'Trayectoria 3D: {tipo.capitalize()}', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    
    # 6. Guardar el gráfico en disco antes de mostrarlo o cerrar la instancia
    nombre_archivo = f'trayectoria_{tipo}.png'
    plt.savefig(nombre_archivo, dpi=300, bbox_inches='tight')
    print(f'Gráfica guardada exitosamente como: {nombre_archivo}')
    
    # Mostrar la figura en pantalla (opcional, puedes comentar esta línea si procesas lotes grandes)
    plt.show()
    
    # Cerrar la figura actual para liberar memoria RAM y recursos de Matplotlib
    plt.close(fig)