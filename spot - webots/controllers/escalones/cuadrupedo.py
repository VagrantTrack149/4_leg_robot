"""
 CINEMATICA Y DINAMICA DE UNA PATA DEL CUADRUPEDO (3 GDL)
Contenido:
  1. Constantes geometricas y de montaje
  2. Matrices homogeneas elementales Rx, Ry, Rz, Tx, Ty, Tz
  3. Cinematica directa -
  4. Cinematica inversa - forma cerrada
  5. Montaje al cuerpo (Sec. "Montaje al cuerpo", formula de Rodrigues)
  6. Dinamica Euler-Lagrange: M(q), C(q,qd), G(q) (Sec. de
     Cinematica_y_Dinamica_de_actuadores.md: tau = M(q)qdd + C(q,qd)qd + g(q) + f(qd))
  7. Parametros reales de masa/COM/inercia extraidos de SpotLeg.proto
  8. Auto-verificacion (bloque __main__): FK vs producto de matrices, IK
     round-trip, simetria/pasividad/definida-positiva de M, conservacion
     de energia.

Convencion: s = -1 pata izquierda, s = +1 pata derecha
"""

import math
import numpy as np


# DATOS (constantes geometricas, limites, montaje)
# 
D1 = 0.0528             # desplazamiento lateral del hombro
D1_Y = 0.0006           # offset Y en abduccion
D2_Y = -0.00053         # offset Y en rotacion de hombro
D3 = 0.1122             # desplazamiento lateral entre hombro y codo
FEMUR_Y = -0.319729     # offset Y del femur
FEMUR_Z = 0.182338      # offset Z del femur
FOOT_OFFSET = np.array([0.001038, -0.271321, -0.225038])  # offset del pie relativo a la rodilla

LIMITS_IK = {
    'q1': (-0.6, 0.5),   # abduccion
    'q2': (-1.7, 1.7),   # rotacion de cadera
    'q3': (-0.45, 1.6),  # codo/rodilla
}

MOUNT_AXIS = np.array([0.577350, -0.577354, -0.577346])
MOUNT_ANGLE = 2.094389
MOUNT_TRANSLATION = {
    'FL': np.array([0.3635, 0.0, 0.0118]),
    'FR': np.array([0.3635, 0.0, 0.0118]),
    'RL': np.array([-0.3084, 0.0, 0.0117]),
    'RR': np.array([-0.3084, 0.0, 0.0117]),
}
LEFT_LEGS = {'FL', 'RL'}   # s=-1 ; FR/RR -> s=+1


def signo_pata(leg_name):
    return -1.0 if leg_name in LEFT_LEGS else 1.0



# MATRICES HOMOGENEAS ELEMENTALES
# 
def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def Tx(d):
    T = np.eye(4); T[0, 3] = d; return T


def Ty(d):
    T = np.eye(4); T[1, 3] = d; return T


def Tz(d):
    T = np.eye(4); T[2, 3] = d; return T


# 
# CINEMATICA DIRECTA 
# 
L1 = math.hypot(FEMUR_Y, FEMUR_Z)
PHI1 = math.atan2(FEMUR_Z, FEMUR_Y)
L2 = math.hypot(FOOT_OFFSET[1], FOOT_OFFSET[2])
PHI2 = math.atan2(FOOT_OFFSET[2], FOOT_OFFSET[1])


def cinematica_directa(q1, q2, q3, left=True, puntos_intermedios=False):
    s = -1.0 if left else 1.0
    a = s * D1
    b = D1_Y
    vx = s * (D3 + FOOT_OFFSET[0])
    vy = (D2_Y + FEMUR_Y * math.cos(q2) - FEMUR_Z * math.sin(q2)
          + FOOT_OFFSET[1] * math.cos(q2 + q3)
          - FOOT_OFFSET[2] * math.sin(q2 + q3))
    vz = (FEMUR_Y * math.sin(q2) + FEMUR_Z * math.cos(q2)
          + FOOT_OFFSET[1] * math.sin(q2 + q3)
          + FOOT_OFFSET[2] * math.cos(q2 + q3))

    px = a + vx * math.cos(q1) - vy * math.sin(q1)
    py = b + vx * math.sin(q1) + vy * math.cos(q1)
    pz = vz
    p_pie = np.array([px, py, pz])

    if not puntos_intermedios:
        return p_pie

    # Los puntos intermedios se obtienen con la FK matricial solo para
    # mantener la visualizacion de la pata; la FK del pie sigue siendo cerrada.
    T1 = Tx(s * D1) @ Ty(D1_Y) @ Rz(q1)
    T2 = T1 @ Ty(D2_Y) @ Rx(q2)
    T_rodilla = T2 @ Tx(s * D3) @ Ty(FEMUR_Y) @ Tz(FEMUR_Z)
    p_hombro = T1 @ np.array([0.0, 0.0, 0.0, 1.0])
    p_rodilla = T_rodilla @ np.array([0.0, 0.0, 0.0, 1.0])
    return p_hombro[:3], p_rodilla[:3], p_pie


LIMITS_IK = {
    'abduction': (-0.6, 0.5),
    'rotation': (-1.7, 1.7),
    'elbow': (-0.45, 1.6),
}


def _candidatas_ik(target, left=True):
    s = -1.0 if left else 1.0
    a = s * D1
    b = D1_Y
    vx = s * (D3 + FOOT_OFFSET[0])
    px, py, pz = np.asarray(target, dtype=float)

    r2 = (px - a) ** 2 + (py - b) ** 2
    disc = r2 - vx ** 2
    if disc < -1e-9:
        return []
    vy_mag = math.sqrt(max(disc, 0.0))

    soluciones = []
    for vy in (vy_mag, -vy_mag):
        q1 = math.atan2(py - b, px - a) - math.atan2(vy, vx)

        Zy = vy - D2_Y
        Zz = pz
        R2 = Zy ** 2 + Zz ** 2
        cosang = (R2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
        if abs(cosang) > 1 + 1e-6:
            continue
        cosang = max(-1.0, min(1.0, cosang))

        alpha = math.atan2(Zz, Zy)
        for signo in (1.0, -1.0):
            delta = signo * math.acos(cosang)

            # u = q2 + PHI1
            # v = q2 + q3 + PHI2
            # delta = v - u
            # [Zy, Zz] = L1*[cos(u), sin(u)] + L2*[cos(v), sin(v)]
            beta = math.atan2(L2 * math.sin(delta),
                              L1 + L2 * math.cos(delta))
            u = alpha - beta
            v = u + delta

            q2 = u - PHI1
            q3 = v - PHI2 - q2

            # Normalizar a [-pi, pi] porque las soluciones angulares son equivalentes modulo 2*pi
            # esto permite aplicar correctamente los limites articulares de Webots.
            q1 = (q1 + math.pi) % (2.0 * math.pi) - math.pi
            q2 = (q2 + math.pi) % (2.0 * math.pi) - math.pi
            q3 = (q3 + math.pi) % (2.0 * math.pi) - math.pi
            soluciones.append(np.array([q1, q2, q3]))

    return soluciones


def cinematica_inversa(target_pos, q_init, left=True, max_iter=100, tol=1e-4):
    candidatas = _candidatas_ik(target_pos, left)

    validas = []
    for q in candidatas:
        if (LIMITS_IK['abduction'][0] - 1e-9 <= q[0] <= LIMITS_IK['abduction'][1] + 1e-9 and
            LIMITS_IK['rotation'][0] - 1e-9 <= q[1] <= LIMITS_IK['rotation'][1] + 1e-9 and
            LIMITS_IK['elbow'][0] - 1e-9 <= q[2] <= LIMITS_IK['elbow'][1] + 1e-9):
            validas.append(q)

    if not validas:
        raise ValueError("Objetivo inalcanzable dentro de los limites articulares")

    q_ref = np.asarray(q_init, dtype=float)
    return min(validas, key=lambda q: np.linalg.norm(q - q_ref)).copy()


# 
# MONTAJE AL CUERPO (Sec. "Montaje al cuerpo", formula de Rodrigues)
# 
def rot3_from_axis_angle(axis, angle):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


MOUNT_ROTATION = rot3_from_axis_angle(MOUNT_AXIS, MOUNT_ANGLE)


def a_marco_cuerpo(p_local, leg_name):
    """P_cuerpo = P_mount + R_mount . P_local"""
    return MOUNT_TRANSLATION[leg_name] + MOUNT_ROTATION @ p_local


# DINAMICA - Euler-Lagrange, tau = M(q) qdd + C(q,qd) qd + g(q) + f(qd)
 
PARAMS_TEMPLATE = dict(
    s=-1.0, g=9.81,
    D1_Y=D1_Y, D2_Y=D2_Y, D3=D3, FEMUR_Y=FEMUR_Y, FEMUR_Z=FEMUR_Z,
    m1=1.0, m2=1.0, m3=1.0,
    c1x=0.0, c1y=0.0, c1z=0.0,
    c2x=0.0, c2y=0.0, c2z=0.0,
    c3x=0.0, c3y=0.0, c3z=0.0,
    I1zz=0.001,
    I2xx=0.01, I2yy=0.01, I2zz=0.01, I2xy=0.0, I2xz=0.0, I2yz=0.0,
    I3xx=0.005, I3yy=0.005, I3zz=0.005, I3xy=0.0, I3xz=0.0, I3yz=0.0,
    b1=0.0, b2=0.0, b3=0.0, fc1=0.0, fc2=0.0, fc3=0.0,
)


def matriz_inercia(q1, q2, q3, P):
    "Matriz inercial del robot (3x3) para la pata, M(q) = d2L/dqd2"
    ## Nota, no recuerdo porque todo lo defini como x0, x1, x2, ... en vez de usar nombres descriptivos.
    D2_Y, D3, FEMUR_Y, FEMUR_Z, I1zz, I2xx, I2xy, I2xz, I2yy, I2yz, I2zz, I3xx, I3xy, I3xz, I3yy, I3yz, I3zz, c1x, c1y, c2x, c2y, c2z, c3x, c3y, c3z, m1, m2, m3, s = (
        P['D2_Y'], P['D3'], P['FEMUR_Y'], P['FEMUR_Z'], P['I1zz'], P['I2xx'], P['I2xy'], P['I2xz'], P['I2yy'],
        P['I2yz'], P['I2zz'], P['I3xx'], P['I3xy'], P['I3xz'], P['I3yy'], P['I3yz'], P['I3zz'], P['c1x'], P['c1y'],
        P['c2x'], P['c2y'], P['c2z'], P['c3x'], P['c3y'], P['c3z'], P['m1'], P['m2'], P['m3'], P['s'],)
    x0 = (1 / 2) * I2yy
    x1 = (1 / 2) * I2zz
    x2 = (1 / 2) * I3yy
    x3 = (1 / 2) * I3zz
    x4 = 2 * q2
    x5 = math.sin(x4)
    x6 = q2 + q3
    x7 = 2 * x6
    x8 = math.sin(x7)
    x9 = D2_Y ** 2
    x10 = math.cos(x4)
    x11 = math.cos(x7)
    x12 = c2y ** 2 * m2
    x13 = (1 / 2) * x12
    x14 = c2z ** 2 * m2
    x15 = (1 / 2) * x14
    x16 = FEMUR_Y ** 2 * m3
    x17 = (1 / 2) * x16
    x18 = FEMUR_Z ** 2 * m3
    x19 = (1 / 2) * x18
    x20 = c3y ** 2 * m3
    x21 = (1 / 2) * x20
    x22 = c3z ** 2 * m3
    x23 = (1 / 2) * x22
    x24 = q3 + x4
    x25 = math.cos(x24)
    x26 = c3y * m3
    x27 = FEMUR_Y * x26
    x28 = FEMUR_Z * m3
    x29 = math.sin(x24)
    x30 = FEMUR_Y * m3
    x31 = c3z * x30
    x32 = FEMUR_Z * x26
    x33 = c3z * x28
    x34 = c2y * m2
    x35 = math.sin(q2)
    x36 = 2 * D2_Y
    x37 = x35 * x36
    x38 = c2z * m2
    x39 = math.sin(x6)
    x40 = c3z * m3
    x41 = math.cos(q2)
    x42 = x36 * x41
    x43 = math.cos(x6)
    x44 = D3 * s
    x45 = math.cos(q3)
    x46 = x27 * x45
    x47 = math.sin(q3)
    x48 = x32 * x47
    x49 = x33 * x45
    x50 = x31 * x47
    x51 = x46 + x48 + x49 - x50
    x52 = x30 * x35
    x53 = x28 * x41
    x54 = x26 * x39
    x55 = x40 * x43
    x56 = -I3xy * x39 - I3xz * x43 + c3x * x54 + c3x * x55 + x44 * x54 + x44 * x55
    x57 = I2xy * x35 + I2xz * x41 - c2x * x34 * x35 - c2x * x38 * x41 - c3x * x52 - c3x * x53 - x44 * x52 - x44 * x53 - x56
    x58 = -x56
    x59 = I3xx + x20 + x22
    x60 = x51 + x59
    out = np.empty((3, 3))
    out[0, 0] = D3 ** 2 * m3 * s ** 2 - FEMUR_Y * x28 * x5 + I1zz + I2yz * x5 + I3yz * x8 + c1x ** 2 * m1 + c1y ** 2 * m1 + c2x ** 2 * m2 - c2z * x34 * x5 + c3x ** 2 * m3 + 2 * c3x * m3 * x44 - c3z * x26 * x8 + m2 * x9 + m3 * x9 - x0 * x10 + x0 + x1 * x10 + x1 + x10 * x13 - x10 * x15 + x10 * x17 - x10 * x19 - x11 * x2 + x11 * x21 - x11 * x23 + x11 * x3 + x13 + x15 + x17 + x19 + x2 + x21 + x23 + x25 * x27 - x25 * x33 + x26 * x36 * x43 - x28 * x37 - x29 * x31 - x29 * x32 + x3 + x30 * x42 + x34 * x42 - x36 * x39 * x40 - x37 * x38 + x51
    out[0, 1] = x57
    out[0, 2] = x58
    out[1, 0] = x57
    out[1, 1] = I2xx + x12 + x14 + x16 + x18 + 2 * x46 + 2 * x48 + 2 * x49 - 2 * x50 + x59
    out[1, 2] = x60
    out[2, 0] = x58
    out[2, 1] = x60
    out[2, 2] = x59
    return out


def matriz_coriolis(q1, q2, q3, dq1, dq2, dq3, P):
    "Matriz de Coriolis del robot (3x3) para la pata, C(q,qd) = d2L/dqd dq"
    ## Nota, aqui tampoco recuerdo jaja, pero funciona decente.
    D2_Y, D3, FEMUR_Y, FEMUR_Z, I2xy, I2xz, I2yy, I2yz, I2zz, I3xy, I3xz, I3yy, I3yz, I3zz, c2x, c2y, c2z, c3x, c3y, c3z, m2, m3, s = (
        P['D2_Y'], P['D3'], P['FEMUR_Y'], P['FEMUR_Z'], P['I2xy'], P['I2xz'], P['I2yy'], P['I2yz'], P['I2zz'],
        P['I3xy'], P['I3xz'], P['I3yy'], P['I3yz'], P['I3zz'], P['c2x'], P['c2y'], P['c2z'], P['c3x'], P['c3y'],
        P['c3z'], P['m2'], P['m3'], P['s'],)
    x0 = math.sin(q3)
    x1 = FEMUR_Y * c3y
    x2 = x0 * x1
    x3 = 2 * q2
    x4 = q3 + x3
    x5 = m3 * math.sin(x4)
    x6 = x1 * x5
    x7 = math.cos(q3)
    x8 = FEMUR_Y * c3z
    x9 = x7 * x8
    x10 = m3 * math.cos(x4)
    x11 = x10 * x8
    x12 = FEMUR_Z * c3y
    x13 = x10 * x12
    x14 = FEMUR_Z * c3z
    x15 = x0 * x14
    x16 = x12 * x7
    x17 = x14 * x5
    x18 = q2 + q3
    x19 = 2 * x18
    x20 = math.sin(x19)
    x21 = 2 * math.cos(x19)
    x22 = m3 * x20
    x23 = math.sin(x18)
    x24 = 2 * D2_Y
    x25 = m3 * x24
    x26 = math.cos(x18)
    x27 = -I3yy * x20 - I3yz * x21 + I3zz * x20 + c3y ** 2 * x22 + c3y * c3z * m3 * x21 + c3y * x23 * x25 - c3z ** 2 * x22 + c3z * x25 * x26
    x28 = m3 * x15 - m3 * x16 + m3 * x2 + m3 * x9 + x11 + x13 - x17 + x27 + x6
    x29 = math.sin(x3)
    x30 = 2 * math.cos(x3)
    x31 = m2 * x29
    x32 = m3 * x29
    x33 = FEMUR_Y * m3
    x34 = math.sin(q2)
    x35 = x24 * x34
    x36 = math.cos(q2)
    x37 = x24 * x36
    x38 = c2y * m2
    x39 = FEMUR_Y ** 2 * x32 - FEMUR_Z ** 2 * x32 + FEMUR_Z * m3 * x37 + FEMUR_Z * x30 * x33 - I2yy * x29 - I2yz * x30 + I2zz * x29 + c2y ** 2 * x31 - c2z ** 2 * x31 + c2z * m2 * x37 + c2z * x30 * x38 + 2 * x11 + 2 * x13 - 2 * x17 + x27 + x33 * x35 + x35 * x38 + 2 * x6
    x40 = c3x * m3
    x41 = c3y * x26
    x42 = c3z * x23
    x43 = D3 * m3 * s
    x44 = -I3xy * x26 + I3xz * x23 + x40 * x41 - x40 * x42 + x41 * x43 - x42 * x43
    x45 = dq3 * x44
    x46 = FEMUR_Y * x36
    x47 = c2x * m2
    x48 = FEMUR_Z * x34
    x49 = (1 / 2) * dq1
    x50 = x39 * x49
    x51 = x28 * x49
    x52 = m3 * (x15 - x16 + x2 + x9)
    out = np.empty((3, 3))
    out[0, 0] = -1 / 2 * dq2 * x39 - 1 / 2 * dq3 * x28
    out[0, 1] = -dq2 * (
                -I2xy * x36 + I2xz * x34 + c2y * x36 * x47 - c2z * x34 * x47 + x40 * x46 - x40 * x48 + x43 * x46 - x43 * x48 + x44) - x45 - x50
    out[0, 2] = -dq2 * x44 - x45 - x51
    out[1, 0] = x50
    out[1, 1] = -dq3 * x52
    out[1, 2] = -x52 * (dq2 + dq3)
    out[2, 0] = x51
    out[2, 1] = dq2 * x52
    out[2, 2] = 0
    return out


def vector_gravedad(q1, q2, q3, P):
    """Vector de gravedad del robot (3,) para la pata, g(q)"""
    ## recordar colocar mejores nombres en las variables
    D2_Y, D3, FEMUR_Y, FEMUR_Z, c1x, c1y, c2x, c2y, c2z, c3x, c3y, c3z, g, m1, m2, m3, s = (
        P['D2_Y'], P['D3'], P['FEMUR_Y'], P['FEMUR_Z'], P['c1x'], P['c1y'], P['c2x'], P['c2y'], P['c2z'], P['c3x'],
        P['c3y'], P['c3z'], P['g'], P['m1'], P['m2'], P['m3'], P['s'],)
    x0 = math.cos(q1)
    x1 = math.sin(q1)
    x2 = D2_Y * x1
    x3 = math.cos(q2)
    x4 = x1 * x3
    x5 = math.sin(q2)
    x6 = x1 * x5
    x7 = q2 + q3
    x8 = math.sin(x7)
    x9 = math.cos(x7)
    x10 = c3y * x8 + c3z * x9
    x11 = g * x0
    out = np.empty((3,))
    out[0] = g * (m1 * (c1x * x0 - c1y * x1) - m2 * (-c2x * x0 + c2y * x4 - c2z * x6 + x2) + m3 * (
                D3 * s * x0 - FEMUR_Y * x4 + FEMUR_Z * x6 + c3x * x0 - c3y * x1 * x9 + c3z * x1 * x8 - x2))
    out[1] = -x11 * (m2 * (c2y * x5 + c2z * x3) + m3 * (FEMUR_Y * x5 + FEMUR_Z * x3 + x10))
    out[2] = -m3 * x10 * x11
    return out


def friccion(qd, P):
    """f(qd) = b.qd + fc.sign(qd)  (viscosa + Coulomb, ver .md)"""
    b = np.array([P.get('b1', 0.0), P.get('b2', 0.0), P.get('b3', 0.0)])
    fc = np.array([P.get('fc1', 0.0), P.get('fc2', 0.0), P.get('fc3', 0.0)])
    qd = np.asarray(qd, dtype=float)
    return b * qd + fc * np.sign(qd)


def dinamica_inversa(q, qd, qdd, P, con_friccion=True):
    """tau = M(q) qdd + C(q,qd) qd + g(q) [+ f(qd)]"""
    M = matriz_inercia(*q, P)
    C = matriz_coriolis(*q, *qd, P)
    G = vector_gravedad(*q, P)
    tau = M @ np.asarray(qdd, dtype=float) + C @ np.asarray(qd, dtype=float) + G
    if con_friccion:
        tau = tau + friccion(qd, P)
    return tau


def dinamica_directa(q, qd, tau, P, con_friccion=True):
    """qdd = M(q)^-1 (tau - C(q,qd) qd - g(q) [- f(qd)])"""
    M = matriz_inercia(*q, P)
    C = matriz_coriolis(*q, *qd, P)
    G = vector_gravedad(*q, P)
    rhs = np.asarray(tau, dtype=float) - C @ np.asarray(qd, dtype=float) - G
    if con_friccion:
        rhs = rhs - friccion(qd, P)
    return np.linalg.solve(M, rhs)



# ---------------------------------------------------------------------------
# VERSIONES POR LOTES (N muestras a la vez) -- optimizacion de la planificacion
# Mismas formulas y MISMO orden de operaciones que las funciones escalares de arriba.
# Las funciones trascendentes se evaluan con math.* (no np.*) para que el resultado sea
# bit a bit el mismo que el de las versiones escalares (np.arccos/np.sin pueden diferir 1 ulp).
# ---------------------------------------------------------------------------
def _vsin(a):
    a = np.asarray(a, dtype=float)
    return np.fromiter(map(math.sin, a.tolist()), dtype=float, count=a.size)


def _vcos(a):
    a = np.asarray(a, dtype=float)
    return np.fromiter(map(math.cos, a.tolist()), dtype=float, count=a.size)


def matriz_inercia_lote(q1, q2, q3, P):
    """M(q) para N muestras a la vez: q1,q2,q3 son arrays (N,). Mismas formulas que matriz_inercia."""
    ## Nota, no recuerdo porque todo lo defini como x0, x1, x2, ... en vez de usar nombres descriptivos.
    D2_Y, D3, FEMUR_Y, FEMUR_Z, I1zz, I2xx, I2xy, I2xz, I2yy, I2yz, I2zz, I3xx, I3xy, I3xz, I3yy, I3yz, I3zz, c1x, c1y, c2x, c2y, c2z, c3x, c3y, c3z, m1, m2, m3, s = (
        P['D2_Y'], P['D3'], P['FEMUR_Y'], P['FEMUR_Z'], P['I1zz'], P['I2xx'], P['I2xy'], P['I2xz'], P['I2yy'],
        P['I2yz'], P['I2zz'], P['I3xx'], P['I3xy'], P['I3xz'], P['I3yy'], P['I3yz'], P['I3zz'], P['c1x'], P['c1y'],
        P['c2x'], P['c2y'], P['c2z'], P['c3x'], P['c3y'], P['c3z'], P['m1'], P['m2'], P['m3'], P['s'],)
    x0 = (1 / 2) * I2yy
    x1 = (1 / 2) * I2zz
    x2 = (1 / 2) * I3yy
    x3 = (1 / 2) * I3zz
    x4 = 2 * q2
    x5 = _vsin(x4)
    x6 = q2 + q3
    x7 = 2 * x6
    x8 = _vsin(x7)
    x9 = D2_Y ** 2
    x10 = _vcos(x4)
    x11 = _vcos(x7)
    x12 = c2y ** 2 * m2
    x13 = (1 / 2) * x12
    x14 = c2z ** 2 * m2
    x15 = (1 / 2) * x14
    x16 = FEMUR_Y ** 2 * m3
    x17 = (1 / 2) * x16
    x18 = FEMUR_Z ** 2 * m3
    x19 = (1 / 2) * x18
    x20 = c3y ** 2 * m3
    x21 = (1 / 2) * x20
    x22 = c3z ** 2 * m3
    x23 = (1 / 2) * x22
    x24 = q3 + x4
    x25 = _vcos(x24)
    x26 = c3y * m3
    x27 = FEMUR_Y * x26
    x28 = FEMUR_Z * m3
    x29 = _vsin(x24)
    x30 = FEMUR_Y * m3
    x31 = c3z * x30
    x32 = FEMUR_Z * x26
    x33 = c3z * x28
    x34 = c2y * m2
    x35 = _vsin(q2)
    x36 = 2 * D2_Y
    x37 = x35 * x36
    x38 = c2z * m2
    x39 = _vsin(x6)
    x40 = c3z * m3
    x41 = _vcos(q2)
    x42 = x36 * x41
    x43 = _vcos(x6)
    x44 = D3 * s
    x45 = _vcos(q3)
    x46 = x27 * x45
    x47 = _vsin(q3)
    x48 = x32 * x47
    x49 = x33 * x45
    x50 = x31 * x47
    x51 = x46 + x48 + x49 - x50
    x52 = x30 * x35
    x53 = x28 * x41
    x54 = x26 * x39
    x55 = x40 * x43
    x56 = -I3xy * x39 - I3xz * x43 + c3x * x54 + c3x * x55 + x44 * x54 + x44 * x55
    x57 = I2xy * x35 + I2xz * x41 - c2x * x34 * x35 - c2x * x38 * x41 - c3x * x52 - c3x * x53 - x44 * x52 - x44 * x53 - x56
    x58 = -x56
    x59 = I3xx + x20 + x22
    x60 = x51 + x59
    out = np.empty((len(q2), 3, 3))
    out[:, 0, 0] = D3 ** 2 * m3 * s ** 2 - FEMUR_Y * x28 * x5 + I1zz + I2yz * x5 + I3yz * x8 + c1x ** 2 * m1 + c1y ** 2 * m1 + c2x ** 2 * m2 - c2z * x34 * x5 + c3x ** 2 * m3 + 2 * c3x * m3 * x44 - c3z * x26 * x8 + m2 * x9 + m3 * x9 - x0 * x10 + x0 + x1 * x10 + x1 + x10 * x13 - x10 * x15 + x10 * x17 - x10 * x19 - x11 * x2 + x11 * x21 - x11 * x23 + x11 * x3 + x13 + x15 + x17 + x19 + x2 + x21 + x23 + x25 * x27 - x25 * x33 + x26 * x36 * x43 - x28 * x37 - x29 * x31 - x29 * x32 + x3 + x30 * x42 + x34 * x42 - x36 * x39 * x40 - x37 * x38 + x51
    out[:, 0, 1] = x57
    out[:, 0, 2] = x58
    out[:, 1, 0] = x57
    out[:, 1, 1] = I2xx + x12 + x14 + x16 + x18 + 2 * x46 + 2 * x48 + 2 * x49 - 2 * x50 + x59
    out[:, 1, 2] = x60
    out[:, 2, 0] = x58
    out[:, 2, 1] = x60
    out[:, 2, 2] = x59
    return out

def matriz_coriolis_lote(q1, q2, q3, dq1, dq2, dq3, P):
    """C(q,qd) para N muestras a la vez. Mismas formulas que matriz_coriolis."""
    ## Nota, aqui tampoco recuerdo jaja, pero funciona decente.
    D2_Y, D3, FEMUR_Y, FEMUR_Z, I2xy, I2xz, I2yy, I2yz, I2zz, I3xy, I3xz, I3yy, I3yz, I3zz, c2x, c2y, c2z, c3x, c3y, c3z, m2, m3, s = (
        P['D2_Y'], P['D3'], P['FEMUR_Y'], P['FEMUR_Z'], P['I2xy'], P['I2xz'], P['I2yy'], P['I2yz'], P['I2zz'],
        P['I3xy'], P['I3xz'], P['I3yy'], P['I3yz'], P['I3zz'], P['c2x'], P['c2y'], P['c2z'], P['c3x'], P['c3y'],
        P['c3z'], P['m2'], P['m3'], P['s'],)
    x0 = _vsin(q3)
    x1 = FEMUR_Y * c3y
    x2 = x0 * x1
    x3 = 2 * q2
    x4 = q3 + x3
    x5 = m3 * _vsin(x4)
    x6 = x1 * x5
    x7 = _vcos(q3)
    x8 = FEMUR_Y * c3z
    x9 = x7 * x8
    x10 = m3 * _vcos(x4)
    x11 = x10 * x8
    x12 = FEMUR_Z * c3y
    x13 = x10 * x12
    x14 = FEMUR_Z * c3z
    x15 = x0 * x14
    x16 = x12 * x7
    x17 = x14 * x5
    x18 = q2 + q3
    x19 = 2 * x18
    x20 = _vsin(x19)
    x21 = 2 * _vcos(x19)
    x22 = m3 * x20
    x23 = _vsin(x18)
    x24 = 2 * D2_Y
    x25 = m3 * x24
    x26 = _vcos(x18)
    x27 = -I3yy * x20 - I3yz * x21 + I3zz * x20 + c3y ** 2 * x22 + c3y * c3z * m3 * x21 + c3y * x23 * x25 - c3z ** 2 * x22 + c3z * x25 * x26
    x28 = m3 * x15 - m3 * x16 + m3 * x2 + m3 * x9 + x11 + x13 - x17 + x27 + x6
    x29 = _vsin(x3)
    x30 = 2 * _vcos(x3)
    x31 = m2 * x29
    x32 = m3 * x29
    x33 = FEMUR_Y * m3
    x34 = _vsin(q2)
    x35 = x24 * x34
    x36 = _vcos(q2)
    x37 = x24 * x36
    x38 = c2y * m2
    x39 = FEMUR_Y ** 2 * x32 - FEMUR_Z ** 2 * x32 + FEMUR_Z * m3 * x37 + FEMUR_Z * x30 * x33 - I2yy * x29 - I2yz * x30 + I2zz * x29 + c2y ** 2 * x31 - c2z ** 2 * x31 + c2z * m2 * x37 + c2z * x30 * x38 + 2 * x11 + 2 * x13 - 2 * x17 + x27 + x33 * x35 + x35 * x38 + 2 * x6
    x40 = c3x * m3
    x41 = c3y * x26
    x42 = c3z * x23
    x43 = D3 * m3 * s
    x44 = -I3xy * x26 + I3xz * x23 + x40 * x41 - x40 * x42 + x41 * x43 - x42 * x43
    x45 = dq3 * x44
    x46 = FEMUR_Y * x36
    x47 = c2x * m2
    x48 = FEMUR_Z * x34
    x49 = (1 / 2) * dq1
    x50 = x39 * x49
    x51 = x28 * x49
    x52 = m3 * (x15 - x16 + x2 + x9)
    out = np.empty((len(q2), 3, 3))
    out[:, 0, 0] = -1 / 2 * dq2 * x39 - 1 / 2 * dq3 * x28
    out[:, 0, 1] = -dq2 * (
                -I2xy * x36 + I2xz * x34 + c2y * x36 * x47 - c2z * x34 * x47 + x40 * x46 - x40 * x48 + x43 * x46 - x43 * x48 + x44) - x45 - x50
    out[:, 0, 2] = -dq2 * x44 - x45 - x51
    out[:, 1, 0] = x50
    out[:, 1, 1] = -dq3 * x52
    out[:, 1, 2] = -x52 * (dq2 + dq3)
    out[:, 2, 0] = x51
    out[:, 2, 1] = dq2 * x52
    out[:, 2, 2] = 0
    return out

def vector_gravedad_lote(q1, q2, q3, P):
    """g(q) para N muestras a la vez. Mismas formulas que vector_gravedad."""
    ## recordar colocar mejores nombres en las variables
    D2_Y, D3, FEMUR_Y, FEMUR_Z, c1x, c1y, c2x, c2y, c2z, c3x, c3y, c3z, g, m1, m2, m3, s = (
        P['D2_Y'], P['D3'], P['FEMUR_Y'], P['FEMUR_Z'], P['c1x'], P['c1y'], P['c2x'], P['c2y'], P['c2z'], P['c3x'],
        P['c3y'], P['c3z'], P['g'], P['m1'], P['m2'], P['m3'], P['s'],)
    x0 = _vcos(q1)
    x1 = _vsin(q1)
    x2 = D2_Y * x1
    x3 = _vcos(q2)
    x4 = x1 * x3
    x5 = _vsin(q2)
    x6 = x1 * x5
    x7 = q2 + q3
    x8 = _vsin(x7)
    x9 = _vcos(x7)
    x10 = c3y * x8 + c3z * x9
    x11 = g * x0
    out = np.empty((len(q2), 3))
    out[:, 0] = g * (m1 * (c1x * x0 - c1y * x1) - m2 * (-c2x * x0 + c2y * x4 - c2z * x6 + x2) + m3 * (
                D3 * s * x0 - FEMUR_Y * x4 + FEMUR_Z * x6 + c3x * x0 - c3y * x1 * x9 + c3z * x1 * x8 - x2))
    out[:, 1] = -x11 * (m2 * (c2y * x5 + c2z * x3) + m3 * (FEMUR_Y * x5 + FEMUR_Z * x3 + x10))
    out[:, 2] = -m3 * x10 * x11
    return out



def dinamica_inversa_lote(q, qd, qdd, P):
    """Devuelve (M, C, G) para N muestras: M (N,3,3), C (N,3,3), G (N,3).
    tau_i = M[i] @ qdd[i] + C[i] @ qd[i] + G[i]  (se deja al llamador para conservar la misma ruta BLAS que
    dinamica_inversa)."""
    q = np.asarray(q, dtype=float); qd = np.asarray(qd, dtype=float)
    M = matriz_inercia_lote(q[:, 0], q[:, 1], q[:, 2], P)
    C = matriz_coriolis_lote(q[:, 0], q[:, 1], q[:, 2], qd[:, 0], qd[:, 1], qd[:, 2], P)
    G = vector_gravedad_lote(q[:, 0], q[:, 1], q[:, 2], P)
    return M, C, G


 
# PARAMETROS REALES (masa/COM/inercia)

def params_leg_reales(left=True):
    s = -1.0 if left else 1.0
    P = dict(s=s, g=9.81, D1_Y=D1_Y, D2_Y=D2_Y, D3=D3, FEMUR_Y=FEMUR_Y, FEMUR_Z=FEMUR_Z)

    # SHOULDER (link1, abduccion)
    P['m1'] = 2.131962264
    P['c1x'] = 0.000643
    P['c1y'] = s * -0.000985966468486107
    P['c1z'] = 0.000873
    P['I1zz'] = 0.004164087201524784

    # UPPERARM (link2, muslo/femur)
    P['m2'] = 0.934886792
    P['c2x'] = s * 0.11714932354424774
    P['c2y'] = -0.12276425577719878
    P['c2z'] = 0.08285389390894864
    P['I2xx'] = 0.1012996403729267
    P['I2yy'] = 0.09841956052568711
    P['I2zz'] = 0.06647528278171203
    P['I2xy'] = s * -0.02395093549986319
    P['I2xz'] = -0.04470786622876792
    P['I2yz'] = s * -0.03546126467713879

    # FOREARM (link3, tibia + pie)
    P['m3'] = 0.137150943
    P['c3x'] = s * 0.0010379999999999999
    P['c3y'] = -0.12989919535771882
    P['c3z'] = -0.12095184442508211
    P['I3xx'] = 0.014652279026458286
    P['I3yy'] = 0.026034033109202114
    P['I3zz'] = 0.011480093961576602
    P['I3xy'] = s * 6.107196767681762e-05
    P['I3xz'] = 0.012746451515841613
    P['I3yz'] = s * -6.558985205280841e-05

    P.update(b1=0.0, b2=0.0, b3=0.0, fc1=0.0, fc2=0.0, fc3=0.0)
    return P


# 
# AUTO-VERIFICACION

if __name__ == "__main__":
    
    def fk_matrices(q1, q2, q3, left=True):
        s = -1 if left else 1
        T1 = Tx(s * D1) @ Ty(D1_Y) @ Rz(q1)
        T2 = T1 @ Ty(D2_Y) @ Rx(q2)
        T_rodilla = T2 @ Tx(s * D3) @ Ty(FEMUR_Y) @ Tz(FEMUR_Z)
        T3 = T_rodilla @ Rx(q3)
        p_forearm = np.array([s * FOOT_OFFSET[0], FOOT_OFFSET[1], FOOT_OFFSET[2], 1.0])
        return (T3 @ p_forearm)[:3]

    rng = np.random.default_rng(0)
    err_fk = 0.0
    for left in (True, False):
        for _ in range(5000):
            q = rng.uniform([LIMITS_IK['q1'][0], LIMITS_IK['q2'][0], LIMITS_IK['q3'][0]],
                             [LIMITS_IK['q1'][1], LIMITS_IK['q2'][1], LIMITS_IK['q3'][1]])
            p1 = fk_matrices(*q, left)
            p2 = cinematica_directa(*q, left)
            err_fk = max(err_fk, np.linalg.norm(p1 - p2))
    print(f"error maximo (10000 puntos, ambas patas) = {err_fk:.3e}  (0 esperado)")

    fallos, err_ik = 0, 0.0
    for left in (True, False):
        for _ in range(3000):
            q = rng.uniform([LIMITS_IK['q1'][0], LIMITS_IK['q2'][0], LIMITS_IK['q3'][0]],
                             [LIMITS_IK['q1'][1], LIMITS_IK['q2'][1], LIMITS_IK['q3'][1]])
            target = cinematica_directa(*q, left)
            try:
                q_rec = cinematica_inversa(target, q_init=q, left=left)
                p_rec = cinematica_directa(*q_rec, left)
                err_ik = max(err_ik, np.linalg.norm(p_rec - target))
            except ValueError:
                fallos += 1
    print(f"fallos = {fallos}   error maximo reconstruccion = {err_ik:.3e}  (0 esperado)")

    for left in (True, False):
        P = params_leg_reales(left)
        err_sym, min_eig, err_skew = 0.0, 1e9, 0.0
        h = 1e-6
        for _ in range(300):
            q = rng.uniform(-1.0, 1.0, 3)
            qd = rng.uniform(-4, 4, 3)
            M = matriz_inercia(*q, P)
            err_sym = max(err_sym, np.abs(M - M.T).max())
            min_eig = min(min_eig, np.linalg.eigvalsh(M).min())
            Mdot = np.zeros((3, 3))
            for k in range(3):
                qp, qm = np.array(q), np.array(q)
                qp[k] += h; qm[k] -= h
                Mdot += (matriz_inercia(*qp, P) - matriz_inercia(*qm, P)) / (2 * h) * qd[k]
            C = matriz_coriolis(*q, *qd, P)
            S = Mdot - 2 * C
            err_skew = max(err_skew, np.abs(S + S.T).max())
        nombre = "izquierda" if left else "derecha"
        print(f"  pata {nombre}: max|M-M^T|={err_sym:.1e}  min_eig(M)={min_eig:.5f}  "
              f"max|Mdot-2C+(..)^T|={err_skew:.1e}")

        q_stance = np.array([0.0, 0.6, -1.1])
        tau_g = dinamica_inversa(q_stance, [0, 0, 0], [0, 0, 0], P, con_friccion=False)
        print(f"    par de gravedad en postura tipica q={q_stance}: "
              f"{np.round(tau_g, 3)} N*m  (limite motor real: 50 N*m)")

