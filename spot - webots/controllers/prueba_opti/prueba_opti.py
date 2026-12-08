"""
CONTROLADOR WEBOTS -- SPOT (CUADRUPEDO) CON CUATRO MODOS

  MODO_NPZ          : sigue la trayectoria del .npz (con soporte).
  MODO_CAMINAR      : crawl con control de posición + PIDs (original).
  MODO_CAMINAR_LENTO: igual pero tiempos x10 y PIDs apagados.
  MODO_CAMINAR_DIN  : PLANIFICACIÓN OFFLINE + CONTROL POR PAR PURO (computed torque):
                        fase 1 -> p_des(t), q_des(t), qd_des(t), tau_ff(t) [Euler-Lagrange]
                        fase 2 -> setPosition(inf)+setVelocity(max)+setTorque(tau_ff + Kp*e + Kd*ed)
  MODO_REPETIR      : REPRODUCE una corrida dinámica ya grabada, en tiempo real y SIN cálculos
                        (sin planificador, sin cinemática inversa, sin dinámica, sin replanificar).
                        Cada corrida dinámica guarda spot_repeticion_*.npz (ver GRABAR_REPETICION).
Requiere cuadrupedo.py en la misma carpeta.    
"""
from controller import Supervisor
import math, sys, os, unicodedata, json, glob, bisect, itertools
from datetime import datetime
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import cuadrupedo as cuad
except Exception as _e:
    cuad = None
    print(f"AVISO: no se pudo importar cuadrupedo.py ({_e}).")

TIME_STEP = 2

#  MODO
MODO_NPZ           = "Trayectoria NPZ"
MODO_CAMINAR       = "Caminar"
MODO_CAMINAR_LENTO = "Caminar lento"
MODO_CAMINAR_DIN   = "Caminar dinámico"            # = normal (compatibilidad)
MODO_DIN_RAPIDA    = "Caminar dinámico rápido"
MODO_DIN_NORMAL    = "Caminar dinámico normal"
MODO_DIN_LENTA     = "Caminar dinámico lento"
MODO_DIN_PUNTO     = "Ir a punto dinámico"
MODO_DIN_PUNTOS    = "Recorrer puntos dinámico"
MODO_REPETIR       = "Repetir"

#  destino para MODO_DIN_PUNTO 
OBJETIVO_XY     = (3.0, 0.0)    # [m]  (x adelante, y izquierda +)
OBJETIVO_MARCO  = 'mundo'        # 'inicio' = marco del robot al arrancar | 'mundo' = ejes del mundo
PERFIL_IR_A_PUNTO = 'normal'     # 'lenta' | 'normal' | 'rapida'
OBJETIVO_TOL    = 0.15          # [m] radio de llegada
#  MODO_DIN_PUNTOS: lista de puntos (x, y) que se recorren en orden (mismo marco que OBJETIVO_MARCO) 
PUNTOS_XY = [(0.0000, 0.0000),(0.0000, 0.0000),(0.0000, 0.0000),(0.0000, 0.0000),(0.0000, 0.0000),(0.0000, 0.0000),(0.0000, 0.0000),(0.0000, 0.0000),(0.0000, 0.0000),(0.0000, 0.0000),(0.0000, 0.0000),(5.0000, 3.0000)]

LIMITAR_RADIO_GIRO = True       # limita la velocidad al girar para que el radio de giro no supere dist/2 (evita orbitar un punto)
PUNTOS_PARAR    = False         # False = pasa de largo por los intermedios | True = se detiene en cada uno
PUNTOS_RADIO_PASO = 0.20        # [m] un punto intermedio cuenta como alcanzado al pasar a menos de esto
PAUSA_PUNTOS    = None          # [s] pausa en cada punto si PUNTOS_PARAR (None = un ciclo: recentra las patas)
#  Orquestación por VELOCIDAD / TIEMPO (None = usar el preset del modo) 
VELOCIDAD_OBJETIVO = None       # [m/s] velocidad de marcha deseada; manda sobre el tiempo
TIEMPO_OBJETIVO    = None       # [s]   ir a punto: tiempo para LLEGAR | rectas: tiempo para recorrer DISTANCIA_RECTA
DISTANCIA_RECTA    = None       # [m]   rectas: distancia a cubrir (None = la del preset: v_preset · T_CAMINATA_preset)
S_CAP = 0.20                    # [m] zancada máxima admisible (alcance de la pata)
V_MIN, V_MAX = 0.02, 0.125      # [m/s] rango de velocidades que el generador de marcha acepta
REPLAN_ACTIVO   = True          # corrige la ruta en lazo cerrado con la pose medida
REPLAN_CADA_CICLOS = 0.5        # cada cuántos ciclos de marcha se replanifica
SEGUIR_RUTA     = False         # sigue el plan inicial (pure pursuit) en vez de apuntar directo al destino
LOOKAHEAD       = 0.30          # [m] anticipación sobre la ruta de referencia (mayor = más suave, corta más)
SWAY_ADAPTATIVO = True          # lazo cerrado sobre el balanceo: reduce el vaivén del CoG mientras el margen real lo permita
SWAY_K0         = 0.80          # escala inicial del balanceo (1.0 = el calculado para margen estático de 20 mm)
SWAY_K_MIN      = 0.50
SWAY_K_MAX      = 1.00
MARGEN_REAL_OBJ = 0.010         # [m] margen de estabilidad real mínimo que se desea mantener (por ciclo)
ETA_PRIOR_AVANCE = 0.80         # eficiencia supuesta al planificar la ruta inicial (real/comandado)
ETA_PRIOR_GIRO   = 0.60         #   conservadora: así la ruta de referencia es alcanzable; se afina sola
                                #   con las líneas [REPLAN] η(avance,giro) de la consola

#  REPETICIÓN (grabar y reproducir sin cálculos) 
GRABAR_REPETICION   = True      # las corridas dinámicas guardan spot_repeticion_*.npz con todos los datos
CARPETA_GRABACIONES = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_REPETICION  = None      # .npz a reproducir con MODO_REPETIR (None = la grabación más reciente)
REPLAY_MODO         = 'par'     # 'par'         = el MISMO PD de la corrida original, pero con las referencias grabadas
                                #                 (q_des, qd_des, tau_ff): sin planificador, IK ni dinámica. Recomendado.
                                # 'posicion'    = control por posición hacia los q_des grabados (como Caminar); sin cálculos
                                # 'par_abierto' = reaplica los pares grabados sin realimentación. DIVERGE: la marcha es
                                #                 inestable en lazo abierto y cualquier diferencia mínima se amplifica
REPLAY_TIEMPO_REAL  = False      # pide a Webots el modo de simulación en tiempo real
REPLAY_RESTAURAR_POSE = True    # si la pose inicial difiere de la grabada, la restaura antes de empezar
REPLAY_VERIFICAR    = True      # mide cuánto se aleja la repetición de la corrida original (solo lectura de sensores)
REPLAY_TRAZAS       = True      # dibuja en Webots los rastros grabados (nodos WREP_*)

T_HOME          = 3.0           # [s] duración de la transición suave hacia home
T_HOME_ESPERA   = 1.5           # [s] tiempo extra sosteniendo home (control por posición) para que se asiente

FACTOR_TIEMPO_LENTO = 10.0
CONTROL_ACTIVO = True

###########################
MODO = MODO_DIN_PUNTOS
###########################
_NUMS = []
if len(sys.argv) > 1:
    def _es_num(s):
        try: float(s); return True
        except ValueError: return False
    _nums = [float(a) for a in sys.argv[1:] if _es_num(a)]
    _txt  = [a for a in sys.argv[1:] if not _es_num(a)]
    if _txt:       MODO = " ".join(_txt)
    _NUMS = _nums     # ir a punto: x y [tiempo]   |   rectas: [tiempo] [distancia]


def normalizar_modo(valor):
    txt = unicodedata.normalize('NFD', str(valor)).encode('ascii','ignore').decode().lower().strip()
    if txt.split()[:1] and txt.split()[0].startswith(('repet', 'replay', 'reprod')): return 'REPETIR'
    if 'npz' in txt or 'trayectoria' in txt: return 'NPZ'
    if 'puntos' in txt or 'recorr' in txt or 'waypoint' in txt: return 'DIN_PUNTOS'
    if 'dinam' in txt:
        if 'punto' in txt or 'goto' in txt or 'ir a' in txt: return 'DIN_PUNTO'
        if 'rapid' in txt:                                   return 'DIN_RAPIDA'
        if 'lent' in txt:                                    return 'DIN_LENTA'
        return 'DIN_NORMAL'                                  # "normal" o sin calificador
    if 'lento' in txt:                       return 'CAMINAR_LENTO'
    if 'camin' in txt:                       return 'CAMINAR'
    raise ValueError(f"MODO '{valor}' no reconocido.")


N_PUNTOS = 100
N_REF_RMSE = 20
TIPO_TRAYECTORIA = 'npz'
PAUSA_GRAFICO = 0.001
PASOS_ASENTAMIENTO = 4
NPZ_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "espiral_p10_g750_pop600_rep0.npz")
ESCALA_NPZ = 1e-4


#  PARÁMETROS CAMINAR
ALTURA_CUERPO = 0.50
DX_NOMINAL = None
LARGO_PASO = 0.15
ALTURA_PASO = 0.06
T_CICLO = 2.5
DUTY = 0.80
FASE_PATA = {'front left': 0.00, 'rear right': 0.25,
             'front right': 0.50, 'rear left': 0.75}
PERFIL_ELEVACION = 'seno_elevado'
ALTURA_MIN_AIRE = 0.003
MARGEN_ESTABILIDAD = 0.02
SWAY_MAX = 0.10
SWAY_EXTRA = 0.5

T_LEVANTAR = 3.0
T_ASENTAR  = 1.5
T_CAMINATA = 40.0
CICLOS_RAMPA = 1.0

PID_LAT   = dict(kp=4.0, ki=0.30, kd=0.0, limite_salida=0.35, limite_integral=0.30)
PID_RUMBO = dict(kp=2.0, ki=0.30, kd=0.20, limite_salida=0.30, limite_integral=0.25)
Y_LIM_GIRO = 0.045
U_MAX_VEL = 0.4
VELOCIDAD_AJUSTADA = 1.15
FILTRO_ACTITUD_CICLOS = 1.0
TAU_FILTRO_RUMBO = 0.0
FILTRO_LATERAL_CICLOS = 1.0

ACTITUD_ACTIVA = True
PID_ROLL  = dict(kp=0.15, ki=0.08, kd=0.0, limite_salida=0.05, limite_integral=0.05)
PID_PITCH = dict(kp=0.15, ki=0.08, kd=0.0, limite_salida=0.05, limite_integral=0.05)

DINAMICA_ACTIVA = True
TAU_MAX_DEFECTO = 50.0
USAR_TORQUE_FEEDBACK = True
ANALISIS_DINAMICA = True
ACELERACION_MOTOR = None

GRAFICO_EN_VIVO = False
LIVE_CADA = 60
TRAZA_CADA = 10
MOSTRAR_AL_FINAL = True
CARPETA_SALIDA = os.path.dirname(os.path.abspath(__file__))

#  Control por par puro (computed torque) 
KP_TORQUE_DIN   = 120.0   # [N·m/rad]
KD_TORQUE_DIN   = 12.0    # [N·m·s/rad]
TAU_CMD_MAX_DIN = 45.0    # [N·m]
ALPHA_QD_FILTRO = 0.35    # filtro exp. para qd estimado
N_WARMUP_TORQUE = 5       # pasos solo τ_ff antes del PD

#  Perfiles de marcha dinámica (la 'normal' son los valores configurados arriba) 
PERFILES_MARCHA = {
    'lenta':  dict(LARGO_PASO=0.10, ALTURA_PASO=0.05, T_CICLO=4.0, DUTY=0.80, T_CAMINATA=60.0),
    'normal': dict(LARGO_PASO=LARGO_PASO, ALTURA_PASO=ALTURA_PASO, T_CICLO=T_CICLO,
                   DUTY=DUTY, T_CAMINATA=T_CAMINATA),
    'rapida': dict(LARGO_PASO=0.18, ALTURA_PASO=0.06, T_CICLO=2.0, DUTY=0.80, T_CAMINATA=30.0),
}
PREFIJO_PERFIL = {'lenta': '_lenta', 'normal': '', 'rapida': '_rapida'}


def aplicar_perfil(nombre):
    """Fija los parámetros globales de marcha (los leen Marcha y el planificador)."""
    global LARGO_PASO, ALTURA_PASO, T_CICLO, DUTY, T_CAMINATA
    p = PERFILES_MARCHA[nombre]
    LARGO_PASO, ALTURA_PASO = p['LARGO_PASO'], p['ALTURA_PASO']
    T_CICLO, DUTY, T_CAMINATA = p['T_CICLO'], p['DUTY'], p['T_CAMINATA']
    print(f"[PERFIL '{nombre}'] paso={LARGO_PASO} m  alt={ALTURA_PASO} m  ciclo={T_CICLO} s  "
          f"duty={DUTY}  v≈{LARGO_PASO/(DUTY*T_CICLO):.3f} m/s")


def _anclas_marcha():
    """Puntos (v, largo de paso, altura) de los presets + extremos del rango; se interpola entre ellos."""
    pts = []
    for nom in ('lenta', 'normal', 'rapida'):
        p = PERFILES_MARCHA[nom]
        pts.append((p['LARGO_PASO'] / (p['DUTY'] * p['T_CICLO']), p['LARGO_PASO'], p['ALTURA_PASO']))
    pts += [(V_MIN, 0.08, 0.05), (V_MAX, S_CAP, 0.06)]
    pts.sort()
    return np.array(pts)


def perfil_para_velocidad(v):
    """Parámetros de marcha para avanzar a v [m/s]: el largo de paso y la altura se interpolan entre los
    presets y el ciclo sale de v = L/(duty·T). Con duty fijo, más velocidad = paso más largo y ciclo más corto."""
    v = float(np.clip(v, V_MIN, V_MAX)); A = _anclas_marcha()
    L = float(np.interp(v, A[:, 0], A[:, 1])); H = float(np.interp(v, A[:, 0], A[:, 2]))
    duty = PERFILES_MARCHA['normal']['DUTY']
    return dict(LARGO_PASO=L, ALTURA_PASO=H, T_CICLO=L / (duty * v), DUTY=duty)


def etiqueta_velocidad(v):
    return 'lenta' if v < 0.05 else ('normal' if v < 0.095 else 'rápida')


def aplicar_velocidad(v, T_caminata=None, verbose=True):
    """Fija los parámetros globales de marcha para la velocidad v (equivale a aplicar_perfil, pero continuo)."""
    global LARGO_PASO, ALTURA_PASO, T_CICLO, DUTY, T_CAMINATA
    p = perfil_para_velocidad(v)
    LARGO_PASO, ALTURA_PASO, T_CICLO, DUTY = p['LARGO_PASO'], p['ALTURA_PASO'], p['T_CICLO'], p['DUTY']
    if T_caminata is not None:
        T_CAMINATA = float(T_caminata)
    if verbose: print(f"[VELOCIDAD v={v:.3f} m/s ~ {etiqueta_velocidad(v)}] paso={LARGO_PASO:.3f} m  alt={ALTURA_PASO:.3f} m  "
          f"ciclo={T_CICLO:.2f} s  duty={DUTY}")


def velocidad_para_recta(D, T):
    """Velocidad de marcha para cubrir D metros en T segundos (descuenta la rampa de arranque de 1 ciclo)."""
    v = D / T
    for _ in range(12):
        p = perfil_para_velocidad(v)
        v = 0.5 * v + 0.5 * D / max(T - 0.5 * CICLOS_RAMPA * p['T_CICLO'], 0.25 * T)
    return float(np.clip(v, V_MIN, V_MAX))


def disenar_velocidad_para_tiempo(pts, t_obj, dt):
    """Velocidad de diseño (ciclo, paso) con la que el modelo de la RUTA COMPLETA llega en t_obj.
    Se busca por bisección sobre v porque en rutas con giros el cuello de botella es el giro, cuya velocidad
    máxima depende del ciclo: distancia/tiempo subestimaría la velocidad necesaria."""
    dx_ = centrar_postura(); nom_, _ = postura_nominal(dx_)
    def t_arr(v):
        aplicar_velocidad(v, verbose=False)
        r = RutaIrAPunto(pts, nom_, dt, tol=OBJETIVO_TOL, eta_v=ETA_PRIOR_AVANCE,
                         eta_w=ETA_PRIOR_GIRO).generar(verbose=False, solo_arribo=True)
        return r['t_arribo'] if r['t_arribo'] is not None else 1e9
    if t_arr(V_MAX) > t_obj: return V_MAX
    if t_arr(V_MIN) <= t_obj: return V_MIN
    lo, hi = V_MIN, V_MAX
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if t_arr(mid) > t_obj: lo = mid
        else: hi = mid
    return hi


def resolver_velocidad(perfil, d0=None, pts=None, dt=None):
    """Decide (v, T_caminata) según VELOCIDAD_OBJETIVO / TIEMPO_OBJETIVO. None = usar el preset tal cual."""
    p = PERFILES_MARCHA[perfil]
    v_pre = p['LARGO_PASO'] / (p['DUTY'] * p['T_CICLO']); T_def = p['T_CAMINATA']
    if d0 is None:                                              # - rectas -
        if VELOCIDAD_OBJETIVO is not None:
            return float(VELOCIDAD_OBJETIVO), (TIEMPO_OBJETIVO if TIEMPO_OBJETIVO else T_def), None
        if TIEMPO_OBJETIVO is not None:
            D = DISTANCIA_RECTA if DISTANCIA_RECTA is not None else v_pre * T_def
            v = velocidad_para_recta(D, float(TIEMPO_OBJETIVO))
            D_ach = v * (float(TIEMPO_OBJETIVO) - 0.5 * CICLOS_RAMPA * perfil_para_velocidad(v)['T_CICLO'])
            if abs(D_ach - D) > 0.03 * D:
                print(f"  AVISO: {D:.2f} m en {TIEMPO_OBJETIVO:.1f} s está fuera del rango de velocidades "
                      f"({V_MIN}-{V_MAX} m/s); con v={v:.3f} m/s se recorrerán ≈{D_ach:.2f} m.")
            return v, float(TIEMPO_OBJETIVO), D
        return None, None, None
    if VELOCIDAD_OBJETIVO is not None:                          # - ir a punto -
        return float(VELOCIDAD_OBJETIVO), None, None
    if TIEMPO_OBJETIVO is not None:
        if pts is not None and dt is not None:
            return float(disenar_velocidad_para_tiempo(pts, float(TIEMPO_OBJETIVO), dt)), None, None
        return float(np.clip((d0 / TIEMPO_OBJETIVO) / ETA_PRIOR_AVANCE, V_MIN, V_MAX)), None, None
    return None, None, None


#  CLASES DE PATAS
class SpotLeg:
    def __init__(self, robot, leg_name):
        self.name = leg_name
        self.robot = robot
        motor_names = {
            'abduction': f"{leg_name} shoulder abduction motor",
            'rotation':  f"{leg_name} shoulder rotation motor",
            'elbow':     f"{leg_name} elbow motor"}
        sensor_names = {
            'abduction': f"{leg_name} shoulder abduction sensor",
            'rotation':  f"{leg_name} shoulder rotation sensor",
            'elbow':     f"{leg_name} elbow sensor"}
        self.motors = {}
        for k, nm in motor_names.items():
            m = robot.getDevice(nm)
            if m is None:
                print(f"ERROR motor '{nm}' para {leg_name}"); sys.exit(1)
            self.motors[k] = m
        self.sensors = {}
        for k, nm in sensor_names.items():
            s = robot.getDevice(nm)
            if s is None: continue
            s.enable(TIME_STEP); self.sensors[k] = s
        self.limits = {'abduction': (-0.6, 0.5),
                       'rotation':  (-1.7, 1.7),
                       'elbow':     (-0.45, 1.6)}
        self.default_velocity = 3.5
        self.max_velocity = self._min_motor(lambda m: m.getMaxVelocity(), 6.0)
        self.max_torque   = self._min_motor(lambda m: m.getMaxTorque(),  TAU_MAX_DEFECTO)
        self.torque_feedback = False
        self.torque_mode = False

    def _min_motor(self, getter, fallback):
        vals = []
        for m in self.motors.values():
            try:
                v = float(getter(m))
                if v > 0 and math.isfinite(v): vals.append(v)
            except Exception: pass
        return min(vals) if vals else fallback

    def habilitar_torque_feedback(self):
        try:
            for m in self.motors.values(): m.enableTorqueFeedback(TIME_STEP)
            self.torque_feedback = True
        except Exception: self.torque_feedback = False

    def get_torque_feedback(self):
        if not self.torque_feedback: return np.full(3, np.nan)
        return np.array([self.motors[k].getTorqueFeedback()
                         for k in ('abduction','rotation','elbow')], dtype=float)

    def set_angles(self, abduction=None, rotation=None, elbow=None, velocity=None):
        """Control de POSICIÓN (PID interno normal)."""
        if velocity is None: velocity = self.default_velocity
        targets = {'abduction': abduction, 'rotation': rotation, 'elbow': elbow}
        vels = np.broadcast_to(np.asarray(velocity, dtype=float), (3,))
        for idx, (key, motor) in enumerate(self.motors.items()):
            if targets[key] is not None:
                lo, hi = self.limits[key]
                v = min(max(targets[key], lo), hi)
                motor.setPosition(v); motor.setVelocity(float(vels[idx]))

    def enable_torque_mode(self):
        for m in self.motors.values():
            try:
                # setPosition(inf) es lo ÚNICO necesario para activar modo par en Webots
                m.setPosition(float('inf'))    
                m.setVelocity(self.max_velocity) 
            except Exception as e:
                print(f"  AVISO: no se pudo entrar en modo torque en {self.name}: {e}")
        self.torque_mode = True
    
    def set_torques(self, taus):
        """Aplica par puro. 'taus' es dict {abduction, rotation, elbow}."""
        for key in ('abduction', 'rotation', 'elbow'):
            m = self.motors[key]
            try:
                m.setTorque(float(taus[key]))
            except Exception:
                pass

    def get_sensor_values(self):
        return {k: s.getValue() for k, s in self.sensors.items()}

    def error_maximo(self, objetivo):
        v = self.get_sensor_values()
        claves = ['abduction','rotation','elbow']
        return max(abs(v.get(k, objetivo[i]) - objetivo[i]) for i, k in enumerate(claves))


class SpotRobot:
    def __init__(self, robot):
        self.robot = robot
        self.leg_names = ['front left','front right','rear left','rear right']
        self.legs = {n: SpotLeg(robot, n) for n in self.leg_names}

    def set_leg(self, leg_name, abduction=None, rotation=None, elbow=None, velocity=None):
        if leg_name not in self.legs: raise ValueError(leg_name)
        self.legs[leg_name].set_angles(abduction, rotation, elbow, velocity)

    def set_all_legs(self, angles_dict, velocity=None):
        for n, a in angles_dict.items():
            if n in self.legs: self.legs[n].set_angles(**a, velocity=velocity)

    def get_all_sensors(self):
        return {n: l.get_sensor_values() for n, l in self.legs.items()}


#  TRANSFORMACIONES
def Rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]])
def Ry(a): c, s = math.cos(a), math.sin(a); return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]])
def Rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
def Tx(d): T = np.eye(4); T[0,3] = d; return T
def Ty(d): T = np.eye(4); T[1,3] = d; return T
def Tz(d): T = np.eye(4); T[2,3] = d; return T

def rot3_from_axis_angle(axis, angle):
    axis = np.array(axis, float); axis /= np.linalg.norm(axis)
    x,y,z = axis; c,s = math.cos(angle), math.sin(angle); C = 1-c
    return np.array([[x*x*C+c,   x*y*C-z*s, x*z*C+y*s],
                     [y*x*C+z*s, y*y*C+c,   y*z*C-x*s],
                     [z*x*C-y*s, z*y*C+x*s, z*z*C+c]])


#  CINEMÁTICA
D1 = 0.0528; D1_Y = 0.0006; D2_Y = -0.00053; D3 = 0.1122
FEMUR_Y = -0.319729; FEMUR_Z = 0.182338
FOOT_OFFSET = np.array([0.001038, -0.271321, -0.225038])
L1 = math.hypot(FEMUR_Y, FEMUR_Z); PHI1 = math.atan2(FEMUR_Z, FEMUR_Y)
L2 = math.hypot(FOOT_OFFSET[1], FOOT_OFFSET[2]); PHI2 = math.atan2(FOOT_OFFSET[2], FOOT_OFFSET[1])


def cinematica_directa(q1, q2, q3, left=True, puntos_intermedios=False):
    s = -1.0 if left else 1.0
    a = s * D1; b = D1_Y; vx = s * (D3 + FOOT_OFFSET[0])
    vy = (D2_Y + FEMUR_Y*math.cos(q2) - FEMUR_Z*math.sin(q2)
          + FOOT_OFFSET[1]*math.cos(q2+q3) - FOOT_OFFSET[2]*math.sin(q2+q3))
    vz = (FEMUR_Y*math.sin(q2) + FEMUR_Z*math.cos(q2)
          + FOOT_OFFSET[1]*math.sin(q2+q3) + FOOT_OFFSET[2]*math.cos(q2+q3))
    px = a + vx*math.cos(q1) - vy*math.sin(q1)
    py = b + vx*math.sin(q1) + vy*math.cos(q1)
    p_pie = np.array([px, py, vz])
    if not puntos_intermedios: return p_pie
    T1 = Tx(s*D1) @ Ty(D1_Y) @ Rz(q1)
    T2 = T1 @ Ty(D2_Y) @ Rx(q2)
    T_rod = T2 @ Tx(s*D3) @ Ty(FEMUR_Y) @ Tz(FEMUR_Z)
    p_hombro = T1 @ np.array([0.,0.,0.,1.])
    p_rodilla= T_rod @ np.array([0.,0.,0.,1.])
    return p_hombro[:3], p_rodilla[:3], p_pie


LIMITS_IK = {'abduction': (-0.6, 0.5), 'rotation': (-1.7, 1.7), 'elbow': (-0.45, 1.6)}


def _candidatas_ik(target, left=True):
    s = -1.0 if left else 1.0
    a = s*D1; b = D1_Y; vx = s*(D3+FOOT_OFFSET[0])
    px, py, pz = np.asarray(target, float)
    r2 = (px-a)**2 + (py-b)**2
    disc = r2 - vx**2
    if disc < -1e-9: return []
    vy_mag = math.sqrt(max(disc, 0.0))
    sols = []
    for vy in (vy_mag, -vy_mag):
        q1 = math.atan2(py-b, px-a) - math.atan2(vy, vx)
        Zy = vy - D2_Y; Zz = pz
        R2 = Zy**2 + Zz**2
        cosang = (R2 - L1**2 - L2**2) / (2*L1*L2)
        if abs(cosang) > 1 + 1e-6: continue
        cosang = max(-1.0, min(1.0, cosang))
        alpha = math.atan2(Zz, Zy)
        for signo in (1.0, -1.0):
            delta = signo * math.acos(cosang)
            beta = math.atan2(L2*math.sin(delta), L1 + L2*math.cos(delta))
            u = alpha - beta; v = u + delta
            q2 = u - PHI1; q3 = v - PHI2 - q2
            q1 = (q1+math.pi) % (2*math.pi) - math.pi
            q2 = (q2+math.pi) % (2*math.pi) - math.pi
            q3 = (q3+math.pi) % (2*math.pi) - math.pi
            sols.append(np.array([q1, q2, q3]))
    return sols


def cinematica_inversa(target_pos, q_init, left=True, max_iter=100, tol=1e-4):
    cands = _candidatas_ik(target_pos, left)
    validas = [q for q in cands
               if (LIMITS_IK['abduction'][0]-1e-9 <= q[0] <= LIMITS_IK['abduction'][1]+1e-9
                   and LIMITS_IK['rotation'][0]-1e-9 <= q[1] <= LIMITS_IK['rotation'][1]+1e-9
                   and LIMITS_IK['elbow'][0]-1e-9 <= q[2] <= LIMITS_IK['elbow'][1]+1e-9)]
    if not validas: raise ValueError("Objetivo inalcanzable")
    q_ref = np.asarray(q_init, float)
    return min(validas, key=lambda q: np.linalg.norm(q - q_ref)).copy()


#  MONTAJE
MOUNT_AXIS = (0.577350, -0.577354, -0.577346); MOUNT_ANGLE = 2.094389
MOUNT_ROTATION = rot3_from_axis_angle(MOUNT_AXIS, MOUNT_ANGLE)
MOUNT_TRANSLATION = {
    'front left':  np.array([ 0.3635, 0.0, 0.0118]),
    'front right': np.array([ 0.3635, 0.0, 0.0118]),
    'rear left':   np.array([-0.3084, 0.0, 0.0117]),
    'rear right':  np.array([-0.3084, 0.0, 0.0117])}
LEG_KEY = {'front left':'FL','front right':'FR','rear left':'RL','rear right':'RR'}
COLORES = {'front left':'b','front right':'r','rear left':'g','rear right':'m'}
COLORES_RGB = {'front left':(0,0,1),'front right':(1,0,0),
               'rear left':(0,1,0),'rear right':(1,0,1)}


def a_marco_cuerpo(p_local, leg_name):
    return MOUNT_TRANSLATION[leg_name] + MOUNT_ROTATION @ p_local
def cuerpo_a_local(p_cuerpo, leg_name):
    return MOUNT_ROTATION.T @ (np.asarray(p_cuerpo,float) - MOUNT_TRANSLATION[leg_name])
def pie_a_mundo(self_node, p_pie_local, leg_name):
    body_pos = np.array(self_node.getPosition())
    body_rot = np.array(self_node.getOrientation()).reshape(3,3)
    return body_pos + body_rot @ a_marco_cuerpo(p_pie_local, leg_name)


#  MASAS Y CoG
MASA_CUERPO = 14.40973585
COM_CUERPO = np.array([0.022374, 0.0, 0.02032])
G = 9.81


def eslabones_pata(left):
    s = -1.0 if left else 1.0
    return [(2.131962264, np.array([0.000643, s*-0.000985966468486107, 0.000873])),
            (0.934886792, np.array([s*0.11714932354424774, -0.12276425577719878, 0.08285389390894864])),
            (0.137150943, np.array([s*0.0010379999999999999, -0.12989919535771882, -0.12095184442508211]))]

MASA_PATA = sum(m for m,_ in eslabones_pata(True))
MASA_ROBOT = MASA_CUERPO + 4.0*MASA_PATA


def coms_eslabones_local(q, left):
    s = -1.0 if left else 1.0; q1,q2,q3 = q
    R1 = Rz(q1)[:3,:3]; R2 = R1 @ Rx(q2)[:3,:3]; R3 = R2 @ Rx(q3)[:3,:3]
    d1 = np.array([s*D1, D1_Y, 0.0]); d2 = d1 + R1 @ np.array([0.0, D2_Y, 0.0])
    d_rod = d2 + R2 @ np.array([s*D3, FEMUR_Y, FEMUR_Z])
    (m1,c1),(m2,c2),(m3,c3) = eslabones_pata(left)
    return [(m1, d1 + R1@c1), (m2, d2 + R2@c2), (m3, d_rod + R3@c3)]


def com_robot_cuerpo(q_por_pata):
    acc = MASA_CUERPO * COM_CUERPO; masa = MASA_CUERPO
    for leg, q in q_por_pata.items():
        for m, p in coms_eslabones_local(q, 'left' in leg):
            acc = acc + m * a_marco_cuerpo(p, leg); masa += m
    return acc / masa, masa


def _casco_convexo(pts):
    pts = sorted(map(tuple, pts))
    def cruz(o,a,b): return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    inf, sup = [], []
    for p in pts:
        while len(inf) >= 2 and cruz(inf[-2], inf[-1], p) <= 0: inf.pop()
        inf.append(p)
    for p in reversed(pts):
        while len(sup) >= 2 and cruz(sup[-2], sup[-1], p) <= 0: sup.pop()
        sup.append(p)
    return inf[:-1] + sup[:-1]


def margen_estabilidad(com_xy, pies_xy):
    if len(pies_xy) < 3: return -1.0
    h = _casco_convexo(pies_xy); mejor = 1e9
    for i in range(len(h)):
        a, b = np.array(h[i]), np.array(h[(i+1)%len(h)]); e = b - a
        mejor = min(mejor, (e[0]*(com_xy[1]-a[1]) - e[1]*(com_xy[0]-a[0]))/np.linalg.norm(e))
    return float(mejor)


def reparto_cargas(pies_xy, com_xy, peso):
    n = len(pies_xy); activos = list(range(n)); F = np.zeros(n)
    while activos:
        A = np.array([[1.0]*len(activos),
                      [pies_xy[i][0] for i in activos],
                      [pies_xy[i][1] for i in activos]])
        b = np.array([peso, peso*com_xy[0], peso*com_xy[1]])
        f = np.linalg.pinv(A) @ b
        if np.all(f >= -1e-9) or len(activos) <= 2:
            F[:] = 0.0
            for k, i in enumerate(activos): F[i] = max(0.0, f[k])
            return F
        activos.pop(int(np.argmin(f)))
    return np.full(n, peso/max(n,1))


def postura_nominal(dx):
    nominal, q_nom = {}, {}
    for leg in ['front left','front right','rear left','rear right']:
        left = 'left' in leg
        p0 = a_marco_cuerpo(cinematica_directa(0.0,0.0,0.0,left), leg)
        nominal[leg] = np.array([MOUNT_TRANSLATION[leg][0] + dx, p0[1], -ALTURA_CUERPO])
        q_nom[leg] = cinematica_inversa(cuerpo_a_local(nominal[leg], leg), [0.,0.,0.], left)
    return nominal, q_nom


def centrar_postura():
    if DX_NOMINAL is not None: return DX_NOMINAL
    dx = 0.0
    for _ in range(6):
        nominal, q_nom = postura_nominal(dx)
        com, _ = com_robot_cuerpo(q_nom)
        dx += com[0] - float(np.mean([p[0] for p in nominal.values()]))
    return dx


def calcular_sway(nominal, q_nom):
    legs = list(nominal.keys()); com0, _ = com_robot_cuerpo(q_nom)
    sway, margenes = {}, {}
    for L in legs:
        apoyo = [nominal[l][:2] for l in legs if l != L]
        d = com0[:2] - np.mean(apoyo, axis=0); d = d/np.linalg.norm(d)
        elegido, m_ok = np.zeros(2), margen_estabilidad(com0[:2], apoyo)
        for mag in np.arange(0.0, SWAY_MAX+1e-9, 0.002):
            dl = d * mag
            pies = {l: nominal[l] + np.array([dl[0], dl[1], ALTURA_PASO if l==L else 0.0]) for l in legs}
            try: q = {l: cinematica_inversa(cuerpo_a_local(pies[l], l), q_nom[l], 'left' in l) for l in legs}
            except ValueError: break
            com, _ = com_robot_cuerpo(q)
            m_ok = margen_estabilidad(com[:2], [pies[l][:2] for l in legs if l != L])
            elegido = dl
            if m_ok >= MARGEN_ESTABILIDAD: break
        sway[L], margenes[L] = elegido, m_ok
    return sway, margenes


#  MODO NPZ
def cargar_ruta_resultante_npz(npz_path, n_puntos=100):
    data = np.load(npz_path)
    ruta = data['vertices_opt'] if 'vertices_opt' in data else data[data.files[0]]
    if ruta.shape[0] != n_puntos:
        io = np.linspace(0, ruta.shape[0]-1, ruta.shape[0]); inew = np.linspace(0, ruta.shape[0]-1, n_puntos)
        return np.column_stack([np.interp(inew, io, ruta[:,k]) for k in range(3)])
    return ruta


def generar_trayectoria_desde_npz(npz_path, n_puntos, escala=ESCALA_NPZ):
    ruta = cargar_ruta_resultante_npz(npz_path, n_puntos=n_puntos)
    ruta = ruta - np.mean(ruta, axis=0)
    x, y, z = ruta[:,0], ruta[:,1], ruta[:,2]
    return escala * np.column_stack([x, z, y])


def generar_trayectoria(tipo, n_puntos):
    FE = 40.0
    if tipo == 'lissajous':
        t = np.linspace(0, 2*np.pi, n_puntos); x,y,z = np.sin(2*t), np.sin(3*t), np.cos(t)
    elif tipo == 'helice':
        t = np.linspace(0, 2*np.pi, n_puntos); x,y,z = np.cos(t), np.sin(t), np.linspace(0,1,n_puntos)
    elif tipo == 'circulo':
        t = np.linspace(0, 2*np.pi, n_puntos); x,y = np.cos(t), np.sin(t); z = 0.5*x+0.2*y
    elif tipo == 'espiral':
        t = np.linspace(0, 4*np.pi, n_puntos); r = np.linspace(0.1,1,n_puntos)
        x,y,z = r*np.cos(t), r*np.sin(t), np.linspace(0,1,n_puntos)
    else:
        t = np.linspace(0, 2*np.pi, n_puntos); x,y,z = np.cos(t), np.sin(2*t)/2, np.sin(t)
    return np.round(np.stack([x,y,z],-1)*FE)/1000.0


def espejear(traj):
    esp = traj.copy(); esp[:,0] = -esp[:,0]; return esp


def calcular_rmse(planeada, realizada, n_ref=N_REF_RMSE):
    n = planeada.shape[0]; idx = np.linspace(0, n-1, n_ref).astype(int)
    diff = realizada[idx] - planeada[idx]
    return np.sqrt(np.mean(np.sum(diff**2, axis=1))), idx


def crear_rastro_webots(robot, def_name, color_rgb, punto_inicial, n_puntos):
    x0,y0,z0 = punto_inicial
    pts = " ".join(f"{x0:.4f} {y0:.4f} {z0:.4f}" for _ in range(n_puntos+1))
    idx = " ".join(f"{i} {i+1} -1" for i in range(n_puntos))
    r,g,b = color_rgb
    vrml = (f"DEF {def_name} Shape {{\n appearance Appearance {{ material Material "
            f"{{ diffuseColor {r} {g} {b} emissiveColor {r} {g} {b} }} }}\n"
            f" geometry IndexedLineSet {{ coord Coordinate {{ point [ {pts} ] }} "
            f"coordIndex [ {idx} ] }}\n castShadows FALSE }}\n")
    robot.getRoot().getField('children').importMFNodeFromString(-1, vrml)
    nodo = robot.getFromDef(def_name)
    coord = nodo.getField('geometry').getSFNode().getField('coord').getSFNode()
    return coord.getField('point')


def actualizar_rastro(point_field, indice, punto_mundo):
    point_field.setMFVec3f(indice, [float(punto_mundo[0]), float(punto_mundo[1]), float(punto_mundo[2])])


def crear_figura(leg_names, planeadas, neutral):
    plt.ion(); fig = plt.figure(figsize=(10,8)); ax = fig.add_subplot(111, projection='3d')
    orden = ['front left','front right','rear right','rear left','front left']
    esq = np.array([MOUNT_TRANSLATION[p] for p in orden])
    ax.plot(esq[:,0], esq[:,1], esq[:,2], 'k-', linewidth=2, label='Cuerpo')
    artistas = {}
    for leg in leg_names:
        color = COLORES[leg]
        tpl = neutral[leg] + planeadas[leg]
        tp = np.array([a_marco_cuerpo(p, leg) for p in tpl])
        ax.plot(tp[:,0], tp[:,1], tp[:,2], '--', color=color, alpha=0.6, label=f'{LEG_KEY[leg]} planeada')
        bc = a_marco_cuerpo(np.zeros(3), leg); pc = a_marco_cuerpo(neutral[leg], leg)
        wf, = ax.plot([bc[0],pc[0]], [bc[1],pc[1]], [bc[2],pc[2]], color=color, marker='o', linewidth=2)
        rl, = ax.plot([], [], [], '-', color=color, alpha=0.9)
        artistas[leg] = {'wireframe': wf, 'realizada': rl, 'traj_p': tp}
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title('Spot: trayectorias NPZ'); ax.legend(loc='upper left', fontsize=6, ncol=2)
    plt.tight_layout(); fig.canvas.draw(); plt.pause(PAUSA_GRAFICO)
    return fig, ax, artistas


def actualizar_figura(artistas, leg_name, ph, pr, pp, real_hasta):
    bc = a_marco_cuerpo(np.zeros(3), leg_name)
    p1 = a_marco_cuerpo(ph, leg_name); p2 = a_marco_cuerpo(pr, leg_name); p3 = a_marco_cuerpo(pp, leg_name)
    pts = np.array([bc,p1,p2,p3]); wf = artistas[leg_name]['wireframe']
    wf.set_data(pts[:,0], pts[:,1]); wf.set_3d_properties(pts[:,2])
    if len(real_hasta) > 0:
        tr = np.array([a_marco_cuerpo(p, leg_name) for p in real_hasta])
        rl = artistas[leg_name]['realizada']
        rl.set_data(tr[:,0], tr[:,1]); rl.set_3d_properties(tr[:,2])


def main_npz():
    robot = Supervisor(); spot = SpotRobot(robot); self_node = robot.getSelf()
    neutral = {l: cinematica_directa(0.,0.,0., 'left' in l) for l in spot.leg_names}
    try:
        puntos = generar_trayectoria_desde_npz(NPZ_PATH, N_PUNTOS, escala=ESCALA_NPZ)
    except Exception as e:
        print(f"Error NPZ ({e}), uso circulo."); puntos = generar_trayectoria('circulo', N_PUNTOS)
    traj_FR = puntos.copy(); traj_FL = puntos.copy()
    traj_RL = espejear(traj_FR); traj_RR = espejear(traj_FL)
    planeadas = {'front right': traj_FR, 'front left': traj_FL, 'rear left': traj_RL, 'rear right': traj_RR}
    realizadas = {l: [] for l in spot.leg_names}; trazas_abs = {l: [] for l in spot.leg_names}
    q_init = {l: [0.,0.,0.] for l in spot.leg_names}
    fig, ax, artistas = crear_figura(spot.leg_names, planeadas, neutral)
    robot.step(TIME_STEP)
    rastros = {}
    for leg in spot.leg_names:
        p0 = pie_a_mundo(self_node, neutral[leg], leg)
        rastros[leg] = crear_rastro_webots(robot, f"RASTRO_{LEG_KEY[leg]}", COLORES_RGB[leg], p0, N_PUNTOS)
    terminado = False
    for i in range(N_PUNTOS):
        if terminado: break
        for leg in spot.leg_names:
            left = 'left' in leg; obj = neutral[leg] + planeadas[leg][i]
            try: q = cinematica_inversa(obj, q_init[leg], left)
            except ValueError: q = np.array(q_init[leg])
            q_init[leg] = q
            spot.set_leg(leg, abduction=q[0], rotation=q[1], elbow=q[2])
        for _ in range(PASOS_ASENTAMIENTO):
            if robot.step(TIME_STEP) == -1: terminado = True; break
        if terminado: break
        for leg in spot.leg_names:
            left = 'left' in leg
            v = spot.legs[leg].get_sensor_values()
            ang = (v.get('abduction', q_init[leg][0]), v.get('rotation', q_init[leg][1]), v.get('elbow', q_init[leg][2]))
            ph, pr, pp = cinematica_directa(*ang, left=left, puntos_intermedios=True)
            realizadas[leg].append(pp - neutral[leg]); trazas_abs[leg].append(pp.copy())
            actualizar_figura(artistas, leg, ph, pr, pp, trazas_abs[leg])
            actualizar_rastro(rastros[leg], i+1, pie_a_mundo(self_node, pp, leg))
        fig.canvas.draw_idle(); plt.pause(PAUSA_GRAFICO)
    for leg in realizadas: realizadas[leg] = np.array(realizadas[leg])
    print(f"RMSE ({N_REF_RMSE} pts):")
    idx_ref = None
    for leg in spot.leg_names:
        n = min(planeadas[leg].shape[0], realizadas[leg].shape[0])
        if n == 0: continue
        rmse, idx_ref = calcular_rmse(planeadas[leg][:n], realizadas[leg][:n])
        print(f"  {LEG_KEY[leg]}: {rmse:.5f} m")
    if idx_ref is not None:
        for leg in spot.leg_names:
            tp = artistas[leg]['traj_p']; iv = idx_ref[idx_ref < tp.shape[0]]
            ax.scatter(tp[iv,0], tp[iv,1], tp[iv,2], color=COLORES[leg], marker='x', s=40)
    fig.canvas.draw(); plt.savefig('spot_trayectorias.png', dpi=150); plt.ioff(); plt.show()


#  AUXILIARES CAMINAR
class PID:
    def __init__(self, kp, ki, kd, limite_salida, limite_integral=None, tau_d=0.15):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.lim = limite_salida
        self.lim_i = limite_integral if limite_integral is not None else limite_salida
        self.tau_d = tau_d; self.reset()
    def reset(self):
        self.integral = 0.; self.prev = None; self.d_filt = 0.
    def update(self, error, dt):
        d_raw = 0. if self.prev is None else (error - self.prev)/dt
        self.prev = error
        alfa = dt/(self.tau_d + dt)
        self.d_filt += alfa*(d_raw - self.d_filt)
        s_sin_i = self.kp*error + self.kd*self.d_filt
        salida = s_sin_i + self.ki*self.integral
        sat = abs(salida) > self.lim
        if not (sat and np.sign(error) == np.sign(salida)):
            self.integral += error*dt
            self.integral = float(np.clip(self.integral, -self.lim_i, self.lim_i))
        salida = s_sin_i + self.ki*self.integral
        return float(np.clip(salida, -self.lim, self.lim))


class MarcoReferencia:
    def __init__(self, origen, direccion, up):
        self.o = np.asarray(origen, float); self.up = np.asarray(up, float)
        d = np.asarray(direccion, float); d = d - (d @ self.up)*self.up
        self.d = d/np.linalg.norm(d); self.lat = np.cross(self.up, self.d)
    def a_ref(self, p):
        v = np.asarray(p, float) - self.o
        return np.array([v@self.d, v@self.lat, v@self.up])


def detectar_vertical(robot, self_node):
    try:
        wi = robot.getRoot().getField('children').getMFNode(0)
        cs = wi.getField('coordinateSystem').getSFString().upper()
        if cs == 'ENU': return np.array([0.,0.,1.])
        if cs in ('NUE','EUN'): return np.array([0.,1.,0.])
    except Exception: pass
    R = np.array(self_node.getOrientation(), float).reshape(3,3)
    k = int(np.argmax(np.abs(R[:,2]))); up = np.zeros(3); up[k] = np.sign(R[k,2]); return up


def leer_estado(self_node):
    pos = np.array(self_node.getPosition(), float)
    R = np.array(self_node.getOrientation(), float).reshape(3,3)
    try: com = np.array(self_node.getCenterOfMass(), float)
    except Exception: com = pos.copy()
    return pos, R, com


def actitud_y_rumbo(R, up, marco):
    u_b = R.T @ up
    pitch = math.asin(float(np.clip(-u_b[0], -1., 1.)))
    roll = math.atan2(u_b[1], u_b[2])
    f = R[:,0]; f_h = f - (f@up)*up; f_h /= (np.linalg.norm(f_h)+1e-12)
    psi = math.atan2(f_h@marco.lat, f_h@marco.d)
    return roll, pitch, psi


def perfil_elevacion(s):
    if PERFIL_ELEVACION == 'semiseno': return max(0.0, math.sin(math.pi*s))
    return 0.5*(1.0 - math.cos(2.0*math.pi*s))


class Marcha:
    def __init__(self, nominal, sway):
        self.nom = nominal; self.sway = sway
        self.x = {l: 0. for l in nominal}; self.x_ini = {l: 0. for l in nominal}
        self.y = {l: 0. for l in nominal}; self.y_ini = {l: 0. for l in nominal}
        self.en_bal = {l: False for l in nominal}
        self.sw = 1.0 - DUTY; self.hueco = max(0.02, 0.25 - self.sw)
    def estado(self):
        return dict(x=dict(self.x), x_ini=dict(self.x_ini), y=dict(self.y),
                    y_ini=dict(self.y_ini), en_bal=dict(self.en_bal))
    def restaurar(self, e):
        self.x, self.x_ini = dict(e['x']), dict(e['x_ini'])
        self.y, self.y_ini = dict(e['y']), dict(e['y_ini'])
        self.en_bal = dict(e['en_bal'])
    def _peso_sway(self, u):
        sw, g = self.sw, self.hueco
        ext = min(SWAY_EXTRA*sw, 0.5*sw); L = g + 2.0*ext
        v = u if u < 0.5 else u - 1.0
        if v < -(g+ext): return 0.0
        if v <= ext: return 0.5*(1.0 - math.cos(math.pi*(v+g+ext)/L))
        if v <= sw-ext: return 1.0
        if v < sw+g+ext: return 0.5*(1.0 + math.cos(math.pi*(v-(sw-ext))/L))
        return 0.0
    def paso(self, t, dt, S, omega, rampa, c_roll, c_pitch, sway_k=1.0):
        obj, info = {}, {}
        fases = {l: (t/T_CICLO - FASE_PATA[l]) % 1.0 for l in self.nom}
        sway = np.zeros(2)
        for l in self.nom: sway += self._peso_sway(fases[l])*self.sway[l]
        sway *= min(1.0, 3.0*rampa) * sway_k
        x_lim = max(0.11, 0.9*(max(LARGO_PASO, S_CAP)*1.5)/2.0)
        T_ap = DUTY*T_CICLO
        for leg in self.nom:
            left = 'left' in leg
            u = fases[leg]
            y_i, x_i = self.nom[leg][1], self.nom[leg][0]
            S_i = max(0.0, S - omega*y_i*T_ap)
            vy_i = -omega*x_i
            if u < self.sw:
                s = u/self.sw
                if not self.en_bal[leg]:
                    self.en_bal[leg] = True
                    self.x_ini[leg], self.y_ini[leg] = self.x[leg], self.y[leg]
                ease = 0.5*(1.0 - math.cos(math.pi*s))
                T_sw = self.sw*T_CICLO
                self.x[leg] = (self.x_ini[leg] + (S_i/2.0 - self.x_ini[leg])*ease
                               - (S_i/T_ap)*T_sw*(s - ease))
                self.y[leg] = (self.y_ini[leg] + (-vy_i*T_ap/2.0 - self.y_ini[leg])*ease
                               + vy_i*T_sw*(s - ease))
                z = ALTURA_PASO * rampa**2 * perfil_elevacion(s); swing = True
            else:
                self.en_bal[leg] = False
                self.x[leg] -= S_i/T_ap*dt; self.y[leg] += vy_i*dt
                z = 0.0; swing = False
            self.x[leg] = float(np.clip(self.x[leg], -x_lim, x_lim))
            self.y[leg] = float(np.clip(self.y[leg], -Y_LIM_GIRO, Y_LIM_GIRO))
            dz = (c_roll if left else -c_roll) + (-c_pitch if 'front' in leg else c_pitch)
            p = self.nom[leg] + np.array([self.x[leg]+sway[0], self.y[leg]+sway[1], z+dz])
            obj[leg] = p; info[leg] = dict(u=u, swing=swing, x=self.x[leg], y=self.y[leg], z=z)
        return obj, info

    def trayectoria(self, tl, dt, S_l, w_l, r_l, k_l, historial):
        """Version por lotes de paso() para el planificador (c_roll = c_pitch = 0)."""
        legs = list(self.nom.keys()); nl = len(legs)
        sw, hueco = self.sw, self.hueco
        ext = min(SWAY_EXTRA * sw, 0.5 * sw); Lw = hueco + 2.0 * ext
        lim_a = -(hueco + ext); sw_ext = sw - ext; lim_b = sw + hueco + ext
        T_ap = DUTY * T_CICLO
        T_sw = sw * T_CICLO
        x_lim = max(0.11, 0.9 * (max(LARGO_PASO, S_CAP) * 1.5) / 2.0)
        nx = [float(self.nom[l][0]) for l in legs]; ny = [float(self.nom[l][1]) for l in legs]
        nz = [float(self.nom[l][2]) for l in legs]
        sxl = [float(self.sway[l][0]) for l in legs]; syl = [float(self.sway[l][1]) for l in legs]
        fpa = [FASE_PATA[l] for l in legs]
        dzl = [((0.0 if 'left' in l else -0.0) + (-0.0 if 'front' in l else 0.0)) for l in legs]
        xs = [self.x[l] for l in legs]; xi = [self.x_ini[l] for l in legs]
        ys = [self.y[l] for l in legs]; yi = [self.y_ini[l] for l in legs]
        eb = [self.en_bal[l] for l in legs]
        ylim = Y_LIM_GIRO; nylim = -Y_LIM_GIRO; nxlim = -x_lim
        cos, pi, elev = math.cos, math.pi, perfil_elevacion
        rng = range(nl)
        PX = [[] for _ in rng]; PY = [[] for _ in rng]; PZ = [[] for _ in rng]; ZZ = [[] for _ in rng]
        hist = historial.append
        for t, S, omega, rampa, sway_k in zip(tl, S_l, w_l, r_l, k_l):
            fases = [(t / T_CICLO - fpa[j]) % 1.0 for j in rng]
            sx = 0.0; sy = 0.0
            for j in rng:                                   # _peso_sway inline
                u = fases[j]
                v = u if u < 0.5 else u - 1.0
                if v < lim_a: pw = 0.0
                elif v <= ext: pw = 0.5 * (1.0 - cos(pi * (v + hueco + ext) / Lw))
                elif v <= sw_ext: pw = 1.0
                elif v < lim_b: pw = 0.5 * (1.0 + cos(pi * (v - sw_ext) / Lw))
                else: pw = 0.0
                sx += pw * sxl[j]; sy += pw * syl[j]
            fac = min(1.0, 3.0 * rampa) * sway_k
            sx *= fac; sy *= fac
            for j in rng:
                u = fases[j]
                S_i = max(0.0, S - omega * ny[j] * T_ap)
                vy_i = -omega * nx[j]
                if u < sw:
                    s = u / sw
                    if not eb[j]:
                        eb[j] = True
                        xi[j], yi[j] = xs[j], ys[j]
                    ease = 0.5 * (1.0 - cos(pi * s))
                    xs[j] = (xi[j] + (S_i / 2.0 - xi[j]) * ease
                             - (S_i / T_ap) * T_sw * (s - ease))
                    ys[j] = (yi[j] + (-vy_i * T_ap / 2.0 - yi[j]) * ease
                             + vy_i * T_sw * (s - ease))
                    z = ALTURA_PASO * rampa ** 2 * elev(s)
                else:
                    eb[j] = False
                    xs[j] -= S_i / T_ap * dt; ys[j] += vy_i * dt
                    z = 0.0
                xv = min(max(xs[j], nxlim), x_lim); yv = min(max(ys[j], nylim), ylim)
                xs[j] = xv; ys[j] = yv
                PX[j].append(nx[j] + (xv + sx)); PY[j].append(ny[j] + (yv + sy))
                PZ[j].append(nz[j] + (z + dzl[j])); ZZ[j].append(z)
            hist((tuple(xs), tuple(xi), tuple(ys), tuple(yi), tuple(eb)))
        self.x = dict(zip(legs, xs)); self.x_ini = dict(zip(legs, xi))
        self.y = dict(zip(legs, ys)); self.y_ini = dict(zip(legs, yi))
        self.en_bal = dict(zip(legs, eb))
        return PX, PY, PZ, ZZ


#  DINÁMICA
def jacobiano_pie(q, left, h=1e-6):
    J = np.zeros((3,3))
    for k in range(3):
        qp, qm = np.array(q, float), np.array(q, float)
        qp[k] += h; qm[k] -= h
        J[:,k] = (cinematica_directa(*qp, left) - cinematica_directa(*qm, left)) / (2*h)
    return J


class DinamicaPata:
    def __init__(self, leg_name):
        self.left = 'left' in leg_name
        self.P = cuad.params_leg_reales(self.left)
        self.q_prev = None; self.qd_prev = np.zeros(3); self.qdd_f = np.zeros(3)
    def torque(self, q, dt, fuerza_apoyo):
        q = np.asarray(q, float)
        qd = np.zeros(3) if self.q_prev is None else (q - self.q_prev)/dt
        qd_f = 0.5*qd + 0.5*self.qd_prev
        qdd = (qd_f - self.qd_prev)/dt
        self.qdd_f = 0.5*qdd + 0.5*self.qdd_f
        self.q_prev, self.qd_prev = q.copy(), qd_f
        tau_din = cuad.dinamica_inversa(q, qd_f, self.qdd_f, self.P, con_friccion=False)
        F_local = MOUNT_ROTATION.T @ np.array([0., 0., fuerza_apoyo])
        return tau_din - jacobiano_pie(q, self.left).T @ F_local


#  TRAZAS WEBOTS
class TrazaWebots:
    def __init__(self, robot, def_name, color_rgb, punto_inicial, n_max):
        x0,y0,z0 = punto_inicial
        pts = " ".join(f"{x0:.4f} {y0:.4f} {z0:.4f}" for _ in range(n_max+1))
        idx = " ".join("0 0 -1" for _ in range(n_max))
        r,g,b = color_rgb
        vrml = (f"DEF {def_name} Shape {{\n appearance Appearance {{ material Material "
                f"{{ diffuseColor {r} {g} {b} emissiveColor {r} {g} {b} }} }}\n"
                f" geometry IndexedLineSet {{ coord Coordinate {{ point [ {pts} ] }} "
                f"coordIndex [ {idx} ] }}\n castShadows FALSE }}\n")
        robot.getRoot().getField('children').importMFNodeFromString(-1, vrml)
        nodo = robot.getFromDef(def_name)
        geom = nodo.getField('geometry').getSFNode()
        self.points = geom.getField('coord').getSFNode().getField('point')
        self.index  = geom.getField('coordIndex')
        self.n = 0; self.n_max = n_max
    def agregar(self, p):
        if self.n >= self.n_max: return False
        self.n += 1
        self.points.setMFVec3f(self.n, [float(p[0]), float(p[1]), float(p[2])])
        self.index.setMFInt32(3*(self.n-1), self.n-1)
        self.index.setMFInt32(3*(self.n-1)+1, self.n)
        return True


#  FIGURAS CAMINAR
def crear_figura_caminar(leg_names, L_ref, objetivo=None, puntos=None):
    plt.ion(); fig = plt.figure(figsize=(11,7)); ax = fig.add_subplot(111, projection='3d')
    if objetivo is None:
        ax.plot([0, L_ref], [0, 0], [0, 0], 'r--', linewidth=1.5, label='Linea recta ideal')
    elif puntos is not None and len(puntos) > 1:
        pp = np.vstack([[0.0, 0.0], puntos])
        ax.plot(pp[:, 0], pp[:, 1], np.zeros(len(pp)), 'r--', linewidth=1.5, label='Puntos a recorrer')
        ax.scatter(puntos[:, 0], puntos[:, 1], np.zeros(len(puntos)), color='r', s=60, marker='x')
    else:
        ax.plot([0, objetivo[0]], [0, objetivo[1]], [0, 0], 'r--', linewidth=1.5, label='Línea al destino')
        ax.scatter([objetivo[0]], [objetivo[1]], [0], color='r', s=60, marker='x', label='Destino')
    lineas = {}
    for leg in leg_names:
        lineas[leg], = ax.plot([], [], [], '-', color=COLORES[leg], alpha=0.8, linewidth=1,
                               label=f'Pie {LEG_KEY[leg]}')
    lineas['com'], = ax.plot([], [], [], 'k-', linewidth=2.5, label='CoG')
    lineas['com_ground'], = ax.plot([], [], [], '-', color='gray', linewidth=1.2, label='CoG proyectado')
    ax.set_xlabel('Avance [m]'); ax.set_ylabel('Lateral (izq +) [m]'); ax.set_zlabel('Vertical [m]')
    ax.set_title('Spot caminando: CoG vs linea recta ideal')
    ax.legend(loc='upper left', fontsize=7, ncol=2); plt.tight_layout()
    fig.canvas.draw(); plt.pause(PAUSA_GRAFICO)
    return fig, ax, lineas


def _set_line3d(line, arr):
    arr = np.asarray(arr)
    if len(arr) == 0: return
    line.set_data(arr[:,0], arr[:,1]); line.set_3d_properties(arr[:,2])


def actualizar_figura_caminar(ax, lineas, com_ref, pies_ref, L_ref, lim=None):
    _set_line3d(lineas['com'], com_ref)
    g = np.array(com_ref).copy(); g[:,2] = 0.0
    _set_line3d(lineas['com_ground'], g)
    for leg, arr in pies_ref.items(): _set_line3d(lineas[leg], arr)
    if lim is not None:      # ruta a un punto: límites fijos x/y cubriendo inicio y destino
        (x0, x1), (y0, y1) = lim
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(-0.55, 0.15)
        dx_, dy_ = x1 - x0, y1 - y0
        ax.set_box_aspect((dx_, dy_, 0.7*max(dx_, dy_)/2.0)); return
    xmax = max(L_ref*0.25, float(np.max(np.array(com_ref)[:,0])) + 0.3)
    ax.set_xlim(-0.3, xmax); ax.set_ylim(-0.35, 0.35); ax.set_zlim(-0.55, 0.15)
    ax.set_box_aspect((xmax+0.3, 0.7*(xmax+0.3)/3.0+0.35, 0.7*(xmax+0.3)/3.0+0.35))


def graficar_resultados(log, leg_names, L_ref, fig3d, ax3d, lineas3d, tau_max):
    t = np.array(log['t']); com_ref = np.array(log['com_ref']); e_lat = com_ref[:,1]
    psi = np.array(log['psi']); psi_ref = np.array(log['psi_ref'])
    u = np.array(log['u']); roll = np.array(log['roll']); pitch = np.array(log['pitch'])
    margen = np.array(log['margen'])
    pies_ref = {l: np.array(log['pie_ref'][l]) for l in leg_names}
    actualizar_figura_caminar(ax3d, lineas3d, com_ref, pies_ref, L_ref)
    ax3d.scatter(*com_ref[0], color='green', s=40, label='Inicio')
    ax3d.scatter(*com_ref[-1], color='red', s=40, label='Fin')
    rms = math.sqrt(float(np.mean(e_lat**2)))
    ax3d.set_title(f'RMS lateral = {rms*1000:.1f} mm, max = {np.max(np.abs(e_lat))*1000:.1f} mm')
    fig3d.canvas.draw()
    fig3d.savefig(os.path.join(CARPETA_SALIDA, 'spot_caminar_3d.png'), dpi=150)
    fig2, axs = plt.subplots(4, 2, figsize=(12,12), sharex=True)
    axs[0,0].plot(t, e_lat*1000, color='0.65', label='CoG (con balanceo)')
    axs[0,0].plot(t, np.array(log['e_ctrl'])*1000, 'k', lw=2, label='promedio por ciclo')
    axs[0,0].axhline(0, color='r', ls='--'); axs[0,0].legend(fontsize=7)
    axs[0,0].set_ylabel('Lateral CoG [mm]'); axs[0,0].set_title('CoG vs linea recta')
    axs[0,1].plot(t, np.degrees(psi), label='rumbo real'); axs[0,1].plot(t, np.degrees(psi_ref), '--', label='deseado')
    axs[0,1].set_ylabel('Rumbo [deg]'); axs[0,1].legend(); axs[0,1].set_title('PID externo -> rumbo')
    axs[1,0].plot(t, u, 'm'); axs[1,0].set_ylabel('u'); axs[1,0].set_title('PID interno -> paso diferencial')
    axs[1,1].plot(t, np.degrees(roll), label='roll'); axs[1,1].plot(t, np.degrees(pitch), label='pitch')
    axs[1,1].set_ylabel('Actitud [deg]'); axs[1,1].legend(); axs[1,1].set_title('Estabilidad de actitud')
    axs[2,0].plot(t, margen*1000, 'g'); axs[2,0].axhline(0, color='r', ls='--')
    axs[2,0].set_ylabel('Margen [mm]'); axs[2,0].set_title('Margen de estabilidad')
    tot = np.zeros(len(t))
    for leg in leg_names:
        c = np.array(log['carga'][leg]); tot += c
        axs[2,1].plot(t, c, color=COLORES[leg], label=LEG_KEY[leg])
    axs[2,1].plot(t, tot, 'k:', label=f'suma ({MASA_ROBOT*G:.0f} N)')
    axs[2,1].set_ylabel('Carga vertical [N]'); axs[2,1].legend(ncol=5, fontsize=7)
    axs[2,1].set_title('Reparto de peso por pata')
    for leg in leg_names:
        obj = np.array(log['obj_cuerpo'][leg])
        axs[3,0].plot(t, np.array(log['z_perfil'][leg]), color=COLORES[leg], label=LEG_KEY[leg])
        axs[3,1].plot(t, obj[:,0]-log['nominal'][leg][0], color=COLORES[leg], label=LEG_KEY[leg])
    axs[3,0].axhline(0, color='k', lw=0.5); axs[3,0].set_ylabel('Altura [m]'); axs[3,0].legend(ncol=4, fontsize=7)
    axs[3,0].set_title(f'Elevacion ({PERFIL_ELEVACION})'); axs[3,0].set_xlabel('t [s]')
    axs[3,1].set_ylabel('Avance pie [m]'); axs[3,1].set_xlabel('t [s]'); axs[3,1].set_title('Avance')
    fig2.tight_layout(); fig2.savefig(os.path.join(CARPETA_SALIDA, 'spot_caminar_control.png'), dpi=150)
    figs = [fig3d, fig2]
    t0 = min(2.0*T_CICLO, max(0.0, t[-1]-T_CICLO)); sel = (t >= t0) & (t <= t0+T_CICLO)
    if sel.sum() > 3:
        fig2b, (a1, a2) = plt.subplots(2, 1, figsize=(10,7), sharex=True)
        for leg in leg_names:
            obj = np.array(log['obj_cuerpo'][leg])
            a1.plot(t[sel]-t0, np.array(log['z_perfil'][leg])[sel]*1000, color=COLORES[leg], lw=2, label=LEG_KEY[leg])
            a2.plot(t[sel]-t0, (obj[sel,0]-log['nominal'][leg][0])*1000, color=COLORES[leg], lw=2, label=LEG_KEY[leg])
        a1.axhline(0, color='k', lw=1); a1.set_ylim(-0.05*ALTURA_PASO*1000, 1.15*ALTURA_PASO*1000)
        a1.set_ylabel('Altura [mm]'); a1.legend(ncol=4)
        a1.set_title(f'Un ciclo T={T_CICLO}s duty={DUTY}')
        a2.set_ylabel('Avance pie [mm]'); a2.set_xlabel('t [s]'); a2.set_title('Avance senoidal+lineal')
        fig2b.tight_layout(); fig2b.savefig(os.path.join(CARPETA_SALIDA, 'spot_perfil_senoidal.png'), dpi=150)
        figs.append(fig2b)
    if log['tau_model'] and len(log['tau_model'][leg_names[0]]) > 0:
        fig3, axd = plt.subplots(2, 2, figsize=(12,8), sharex=True)
        nombres = ['abduccion','rotacion','codo']
        for ax, leg in zip(axd.ravel(), leg_names):
            tm = np.array(log['tau_model'][leg]); tf = np.array(log['tau_meas'][leg])
            for j in range(3):
                l, = ax.plot(t, tm[:,j], label=f'{nombres[j]} (mod)')
                if np.isfinite(tf[:,j]).any(): ax.plot(t, tf[:,j], ':', color=l.get_color(), alpha=0.6)
            ax.axhline(tau_max, color='r', ls='--'); ax.axhline(-tau_max, color='r', ls='--')
            ax.set_title(f'Pata {LEG_KEY[leg]}'); ax.set_ylabel('tau [N*m]')
        axd[1,0].set_xlabel('t [s]'); axd[1,1].set_xlabel('t [s]'); axd[0,0].legend(fontsize=7)
        fig3.tight_layout(); fig3.savefig(os.path.join(CARPETA_SALIDA, 'spot_caminar_dinamica.png'), dpi=150)
        figs.append(fig3)
    return figs


#  DIAGNÓSTICO DINÁMICA
def _suavizar(x, n):
    x = np.asarray(x, float)
    if n <= 1 or len(x) < n: return x
    pad = n//2; xp = np.pad(x, ((pad,pad),(0,0)), mode='edge')
    k = np.ones(n)/n
    return np.stack([np.convolve(xp[:,j], k, mode='valid') for j in range(x.shape[1])], axis=1)


def _derivadas(q, dt, n_suav=5):
    qs = _suavizar(q, n_suav); qd = np.gradient(qs, dt, axis=0)
    qdd = _suavizar(np.gradient(qd, dt, axis=0), 3)
    return qs, qd, qdd


def dinamica_libre(q, qd, qdd, left):
    P = cuad.params_leg_reales(left)
    return np.array([cuad.dinamica_inversa(q[i], qd[i], qdd[i], P, con_friccion=False) for i in range(len(q))])


def fuerza_contacto(q, tau_libre, tau_med, left):
    F = np.full((len(q), 3), np.nan)
    for i in range(len(q)):
        J = jacobiano_pie(q[i], left)
        if abs(np.linalg.det(J)) < 1e-6: continue
        F[i] = MOUNT_ROTATION @ np.linalg.solve(J.T, tau_libre[i] - tau_med[i])
    return F


def analisis_dinamico(log, estat, legs, dt, tau_max, peso):
    t = np.array(log['t']); n = {1:'abduccion',2:'rotacion',3:'codo'}; out = {}
    print("\n DIAGNOSTICO DINAMICA ")
    if estat is not None and len(estat['q'][legs[0]]) > 3:
        print("A) DE PIE Y QUIETO:")
        q_m = {l: np.mean(estat['q'][l], axis=0) for l in legs}
        tau_m = {l: np.mean(estat['tau'][l], axis=0) for l in legs}
        com, _ = com_robot_cuerpo(q_m)
        pies = {l: a_marco_cuerpo(cinematica_directa(*q_m[l], left='left' in l), l) for l in legs}
        Fz_mod = reparto_cargas([pies[l][:2] for l in legs], com[:2], peso)
        sumF = np.zeros(3)
        print("   pata | tau med | tau modelo | F inf (Fx,Fy,Fz) | Fz mod")
        for i, l in enumerate(legs):
            left = 'left' in l; P = cuad.params_leg_reales(left)
            tl = np.array(cuad.dinamica_inversa(q_m[l], np.zeros(3), np.zeros(3), P, con_friccion=False))
            J = jacobiano_pie(q_m[l], left)
            tau_mod = tl - J.T @ (MOUNT_ROTATION.T @ np.array([0.,0.,Fz_mod[i]]))
            F = MOUNT_ROTATION @ np.linalg.solve(J.T, tl - tau_m[l]); sumF += F
            print(f"   {LEG_KEY[l]} | {tau_m[l][0]:7.1f} {tau_m[l][1]:7.1f} {tau_m[l][2]:7.1f} | "
                  f"{tau_mod[0]:7.1f} {tau_mod[1]:7.1f} {tau_mod[2]:7.1f} | "
                  f"{F[0]:7.1f} {F[1]:7.1f} {F[2]:7.1f} | {Fz_mod[i]:6.1f}")
        print(f"   SUMA F: Fx={sumF[0]:+.1f} Fy={sumF[1]:+.1f} Fz={sumF[2]:+.1f} N (peso={peso:.1f})")
        out['estatica_sumF'] = sumF
    print("B) PATA EN EL AIRE:")
    todos_m, todos_d = {1:[],2:[],3:[]}, {1:[],2:[],3:[]}
    qdd_all = []; datos = {}
    for l in legs:
        left = 'left' in l
        q = np.array(log['q_real'][l]); tm = np.array(log['tau_meas'][l])
        qs, qd, qdd = _derivadas(q, dt); tl = dinamica_libre(qs, qd, qdd, left)
        z = np.array(log['z_perfil'][l]); datos[l] = dict(q=qs, tau_libre=tl, tau_med=tm, z=z)
        qdd_all.append(np.abs(qdd[t > 2*T_CICLO]))
        sw = (z > 0.025) & (t > 2*T_CICLO)
        if sw.sum() < 8 or not np.isfinite(tm[sw]).all(): continue
        for j in (1,2,3):
            m, d = tm[sw,j-1], tl[sw,j-1]; todos_m[j].append(m); todos_d[j].append(d)
            k = float(np.dot(m,d)/max(np.dot(d,d),1e-9))
            c = float(np.corrcoef(m,d)[0,1]) if np.std(m)>1e-9 and np.std(d)>1e-9 else float('nan')
            print(f"   {LEG_KEY[l]} {n[j]:10s} | rms={np.sqrt(np.mean(m**2)):6.1f} {np.sqrt(np.mean(d**2)):6.1f} "
                  f"err={np.sqrt(np.mean((m-d)**2)):6.1f} | corr={c:5.2f} k={k:6.2f}")
    out['swing_stats'] = {j: (np.concatenate(todos_m[j]) if todos_m[j] else np.array([]),
                              np.concatenate(todos_d[j]) if todos_d[j] else np.array([])) for j in (1,2,3)}
    print("C) PATA EN APOYO:")
    Fest, ok = {}, (t > 2*T_CICLO)
    trans = np.zeros(len(t), dtype=bool)
    for l in legs:
        zl = np.array(log['z_perfil'][l])
        trans |= (zl > 1e-6) & (zl <= 0.025)
    trans = np.convolve(trans.astype(float), np.ones(7), mode='same') > 0
    ok_s = ok & ~trans; sumF = np.zeros((len(t),3))
    for l in legs:
        d = datos[l]
        F = fuerza_contacto(d['q'], d['tau_libre'], d['tau_med'], 'left' in l)
        apoyo = d['z'] <= ALTURA_MIN_AIRE; F[~apoyo] = 0.; F = np.nan_to_num(F)
        Fest[l] = F; sumF += F
        h = np.hypot(F[apoyo & ok,0], F[apoyo & ok,1])
        if h.size:
            print(f"   {LEG_KEY[l]}: Fz={np.mean(F[apoyo & ok, 2]):6.1f} |H| media={np.mean(h):6.1f} p95={np.percentile(h,95):6.1f}")
    print(f"   SUMA: Fz={np.mean(sumF[ok_s,2]):.1f}+-{np.std(sumF[ok_s,2]):.1f} "
          f"| Fx={np.mean(sumF[ok_s,0]):+.1f} | Fy={np.mean(sumF[ok_s,1]):+.1f}")
    out['F_est'] = Fest
    print("D) SATURACION:")
    for l in legs:
        tm = np.array(log['tau_meas'][l])
        sat = (np.abs(tm) >= 0.98*tau_max).any(axis=1)
        print(f"   {LEG_KEY[l]}: {100*np.mean(sat[ok]):5.1f}%")
    qdd99 = np.percentile(np.concatenate(qdd_all), 99, axis=0)
    print(f"   |qdd| p99: {qdd99}")
    fig5, ax = plt.subplots(2,2,figsize=(13,9))
    cj = {1:'tab:blue',2:'tab:orange',3:'tab:green'}
    for j in (1,2,3):
        m, d = out['swing_stats'][j]
        if m.size: ax[0,0].scatter(d, m, s=6, alpha=0.4, color=cj[j], label=n[j])
    lim = tau_max*1.05
    ax[0,0].plot([-lim,lim],[-lim,lim],'k--',lw=1)
    ax[0,0].set_xlabel('tau modelo'); ax[0,0].set_ylabel('tau medido')
    ax[0,0].set_title('B) Aire'); ax[0,0].legend(fontsize=8)
    for l in legs:
        ax[0,1].plot(t, Fest[l][:,2], color=COLORES[l], lw=1, label=LEG_KEY[l])
        ax[1,0].plot(t, Fest[l][:,0], color=COLORES[l], lw=1, label=LEG_KEY[l])
        ax[1,1].plot(t, Fest[l][:,1], color=COLORES[l], lw=1, label=LEG_KEY[l])
    ax[0,1].plot(t, sumF[:,2], 'k', lw=1.5, label='suma'); ax[0,1].axhline(peso, color='r', ls='--', label='peso')
    ax[0,1].set_title('C) Fz por pata'); ax[0,1].legend(ncol=3, fontsize=7)
    ax[1,0].set_title('C) Fx'); ax[1,1].set_title('C) Fy')
    for a in (ax[0,1],ax[1,0],ax[1,1]): a.set_xlabel('t [s]'); a.set_ylabel('F [N]')
    fig5.tight_layout(); fig5.savefig(os.path.join(CARPETA_SALIDA, 'spot_caminar_diagnostico_dinamica.png'), dpi=150)
    out['figura'] = fig5
    return out


def velocidad_ajustada(q_obj, q_actual, dt, v_max):
    if VELOCIDAD_AJUSTADA <= 0: return v_max
    err = np.abs(np.asarray(q_obj, float) - np.asarray(q_actual, float))
    return np.clip(VELOCIDAD_AJUSTADA * err / dt, 0.05, v_max)


#  UTILIDADES POR LOTES (planificador)
#  Las funciones trascendentes se evaluan con math.* (no np.*) y los cuadrados con ** de Python (libm pow), igual que el
#  codigo escalar original, para que los resultados sean bit a bit identicos a los del bucle muestra a muestra.
def _vmap1(f, a):
    a = np.asarray(a, dtype=float)
    return np.fromiter(map(f, a.tolist()), dtype=float, count=a.size)


def _vmap2(f, a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    return np.fromiter(map(f, a.tolist(), b.tolist()), dtype=float, count=a.size)


def _vmap2c(f, a, c):
    """f(a_i, c) con c escalar constante."""
    a = np.asarray(a, dtype=float)
    return np.fromiter(map(f, a.tolist(), itertools.repeat(float(c))), dtype=float, count=a.size)


def _vpow2(a):
    """a**2 elemento a elemento con libm pow (como 'float ** 2' de Python); NO es lo mismo que a*a en ~0.1% de los casos."""
    a = np.asarray(a, dtype=float)
    return np.fromiter(map(math.pow, a.tolist(), itertools.repeat(2.0)), dtype=float, count=a.size)


def _vwrap(q):
    return (q + math.pi) % (2.0 * math.pi) - math.pi


def _ik_candidatos_lote(P_loc, left):
    """Version por lotes de _candidatas_ik + filtro de limites. P_loc (n,3) en el marco local de la pata.
    Devuelve (cand (n,4,3), valida (n,4)); el orden de candidatas es el de _candidatas_ik:
    (vy+, signo+), (vy+, signo-), (vy-, signo+), (vy-, signo-)."""
    s = -1.0 if left else 1.0
    a = s * D1; b = D1_Y; vx = float(s * (D3 + FOOT_OFFSET[0]))
    px, py, pz = P_loc[:, 0], P_loc[:, 1], P_loc[:, 2]
    n = len(px)
    dxa = px - a; dyb = py - b
    disc = (_vpow2(dxa) + _vpow2(dyb)) - vx ** 2
    disc_ok = ~(disc < -1e-9)
    vy_mag = np.sqrt(np.maximum(disc, 0.0))
    ang_pt = _vmap2(math.atan2, dyb, dxa)
    (lo1, hi1), (lo2, hi2), (lo3, hi3) = [(LIMITS_IK[k][0] - 1e-9, LIMITS_IK[k][1] + 1e-9)
                                           for k in ('abduction', 'rotation', 'elbow')]
    MARG = 1e-6
    d13 = PHI1 - PHI2
    cand = np.full((n, 4, 3), np.nan); ok = np.zeros((n, 4), dtype=bool)
    c1_, c2_, c3_ = L1 ** 2, L2 ** 2, 2 * L1 * L2
    k = 0
    for vy in (vy_mag, -vy_mag):
        q1w = _vwrap(ang_pt - _vmap2c(math.atan2, vy, vx))
        ix = np.nonzero(disc_ok & (q1w >= lo1 - MARG) & (q1w <= hi1 + MARG))[0]
        if ix.size:
            vy_s, pz_s, q1_s = vy[ix], pz[ix], q1w[ix]
            Zy = vy_s - D2_Y
            cosang = (_vpow2(Zy) + _vpow2(pz_s) - c1_ - c2_) / c3_
            cos_ok = ~(np.abs(cosang) > 1 + 1e-6)
            alpha = _vmap2(math.atan2, pz_s, Zy)
            ac = _vmap1(math.acos, np.maximum(-1.0, np.minimum(1.0, cosang)))
            for signo in (1.0, -1.0):
                delta = signo * ac
                q3a = _vwrap(delta + d13)
                jx = np.nonzero(cos_ok & (q3a >= lo3 - MARG) & (q3a <= hi3 + MARG))[0]
                if k % 2 == 1:
                    q1_s = _vwrap(q1_s)          # el original re-normaliza q1 en la 2a pasada del bucle de signo
                if jx.size:
                    d = delta[jx]
                    beta = _vmap2(math.atan2, L2 * _vmap1(math.sin, d), L1 + L2 * _vmap1(math.cos, d))
                    u = alpha[jx] - beta; v = u + d
                    q2 = u - PHI1; q3 = v - PHI2 - q2
                    q1j = q1_s[jx]; q2n = _vwrap(q2); q3n = _vwrap(q3)
                    gi = ix[jx]
                    cand[gi, k, 0] = q1j; cand[gi, k, 1] = q2n; cand[gi, k, 2] = q3n
                    ok[gi, k] = ((lo1 <= q1j) & (q1j <= hi1) & (lo2 <= q2n) & (q2n <= hi2)
                                 & (lo3 <= q3n) & (q3n <= hi3))
                k += 1
        else:
            k += 2
    return cand, ok


def _fk_lote(q, left):
    """cinematica_directa para N muestras (q (N,3)) -> (N,3). Mismo orden de operaciones que la escalar."""
    q1, q2, q3 = q[:, 0], q[:, 1], q[:, 2]
    s = -1.0 if left else 1.0
    a = s * D1; b = D1_Y; vx = s * (D3 + FOOT_OFFSET[0])
    c2 = _vmap1(math.cos, q2); s2 = _vmap1(math.sin, q2)
    q23 = q2 + q3
    c23 = _vmap1(math.cos, q23); s23 = _vmap1(math.sin, q23)
    vy = (D2_Y + FEMUR_Y * c2 - FEMUR_Z * s2 + FOOT_OFFSET[1] * c23 - FOOT_OFFSET[2] * s23)
    vz = (FEMUR_Y * s2 + FEMUR_Z * c2 + FOOT_OFFSET[1] * s23 + FOOT_OFFSET[2] * c23)
    c1 = _vmap1(math.cos, q1); s1 = _vmap1(math.sin, q1)
    px = a + vx * c1 - vy * s1
    py = b + vx * s1 + vy * c1
    return np.column_stack([px, py, vz])


def _jacobiano_lote(q, left, h=1e-6):
    """jacobiano_pie para N muestras -> (N,3,3) (mismas diferencias centrales que la version escalar)."""
    q = np.asarray(q, dtype=float)
    J = np.zeros((len(q), 3, 3))
    for k in range(3):
        qp, qm = q.copy(), q.copy()
        qp[:, k] += h; qm[:, k] -= h
        J[:, :, k] = (_fk_lote(qp, left) - _fk_lote(qm, left)) / (2 * h)
    return J


#  PLANIFICADOR (fase 1 modo dinámico)
class PlanificadorCaminata:
    def __init__(self, nominal, q_nom, sway, duracion, dt_plan, consigna=None):
        self.consigna = consigna      # None = recta; dict con arrays S, omega, rampa
        self.nominal = {l: np.asarray(p, float) for l, p in nominal.items()}
        self.q_nom   = {l: np.asarray(q, float) for l, q in q_nom.items()}
        self.sway    = {l: np.asarray(v, float) for l, v in sway.items()}
        self.legs    = list(nominal.keys())
        self.dt      = float(dt_plan)
        self.N       = int(round(duracion/dt_plan)) + 1
        self.duracion= float(duracion)
        self.t       = np.linspace(0., self.duracion, self.N)
        self.p_des   = {l: np.zeros((self.N, 3)) for l in self.legs}
        self.z_perfil= {l: np.zeros(self.N)     for l in self.legs}
        self.q_des   = {l: np.zeros((self.N, 3)) for l in self.legs}
        self.qd_des  = {l: np.zeros((self.N, 3)) for l in self.legs}
        self.qdd_des = {l: np.zeros((self.N, 3)) for l in self.legs}
        self.tau_ff  = {l: np.zeros((self.N, 3)) for l in self.legs}
        self.Fz_des  = {l: np.zeros(self.N)     for l in self.legs}
        self._ms     = []          # estado de Marcha tras cada muestra (para replanificar)
        self.ff_hasta = 0

    def _planificar_cartesiana(self, i0=0):
        """Genera p_des (objetivo cartesiano de cada pie) desde la muestra i0 hasta el final.
        Optimizado: bucle escalar (Marcha.trayectoria), numericamente identico al bucle original con Marcha.paso."""
        marcha = Marcha(self.nominal, self.sway)
        legs = list(marcha.nom.keys())
        if i0 > 0:
            e = self._ms[i0 - 1]
            marcha.x = dict(zip(legs, e[0])); marcha.x_ini = dict(zip(legs, e[1]))
            marcha.y = dict(zip(legs, e[2])); marcha.y_ini = dict(zip(legs, e[3]))
            marcha.en_bal = dict(zip(legs, e[4]))
        del self._ms[i0:]
        N = self.N; n = N - i0
        tl = self.t[i0:N].tolist()
        cs = self.consigna
        if cs is None:
            r_l = []
            for t in tl:
                r = min(1.0, t / (CICLOS_RAMPA * T_CICLO))
                r_l.append(0.5 * (1.0 - math.cos(math.pi * r)))
            S_l = [LARGO_PASO * r for r in r_l]
            w_l = [0.0] * n; k_l = [1.0] * n
        else:
            S_l = cs['S'][i0:N].tolist(); w_l = cs['omega'][i0:N].tolist(); r_l = cs['rampa'][i0:N].tolist()
            k_l = cs['sway_k'][i0:N].tolist() if 'sway_k' in cs else [1.0] * n
            if min(len(S_l), len(w_l), len(r_l), len(k_l)) < n:
                raise IndexError("la consigna es mas corta que el plan")
        PX, PY, PZ, ZZ = marcha.trayectoria(tl, self.dt, S_l, w_l, r_l, k_l, self._ms)
        for j, l in enumerate(legs):
            self.p_des[l][i0:N, 0] = PX[j]; self.p_des[l][i0:N, 1] = PY[j]; self.p_des[l][i0:N, 2] = PZ[j]
            self.z_perfil[l][i0:N] = ZZ[j]

    def _planificar_articular(self, i0=0):
        """IK de todas las muestras desde i0. Los candidatos de la IK (forma cerrada) no dependen de q_prev, asi que se
        calculan por lotes; solo las muestras donde la eleccion depende de la muestra anterior (0 o >=2 candidatas
        validas) se resuelven una a una con cinematica_inversa() original. Resultado identico al bucle original."""
        for l in self.legs:
            left = 'left' in l
            N = self.N
            if i0 >= N:
                continue
            qdl = self.q_des[l]
            q_ini = self.q_des[l][i0 - 1].copy() if i0 > 0 else self.q_nom[l].copy()
            loc = (self.p_des[l][i0:N] - MOUNT_TRANSLATION[l]) @ MOUNT_ROTATION     # = cuerpo_a_local por muestra
            cand, ok = _ik_candidatos_lote(loc, left)
            nv = ok.sum(axis=1)
            uno = np.nonzero(nv == 1)[0]
            if uno.size:
                qdl[i0 + uno] = cand[uno, ok[uno].argmax(axis=1)]
            for j in np.nonzero(nv != 1)[0].tolist():
                i = i0 + j
                prev = qdl[i - 1] if j > 0 else q_ini
                try:
                    q = cinematica_inversa(cuerpo_a_local(self.p_des[l][i], l), prev, left)
                except ValueError:
                    q = prev
                qdl[i] = q

    def _derivar(self):
        for l in self.legs:
            q = self.q_des[l]
            qs = _suavizar(q, 5)
            qd = np.gradient(qs, self.dt, axis=0)
            qdd = _suavizar(np.gradient(qd, self.dt, axis=0), 3)
            self.qd_des[l] = qd
            self.qdd_des[l] = qdd

    def _par_ff(self, peso, i0=0, i1=None):
        """Par feedforward tau_ff en [i0, i1). Optimizado: M, C, g y el jacobiano se evaluan por lotes (mismas formulas,
        mismo orden de operaciones) y el CoG / reparto de cargas, que no dependen de la pata, se calculan una vez por
        muestra en lugar de una vez por pata en apoyo. Resultado identico al original."""
        i1 = self.N if i1 is None else min(int(i1), self.N)
        self.ff_hasta = i1
        if cuad is None:
            print("[PLAN] AVISO: cuadrupedo.py no disponible; tau_ff=0."); return
        if i1 <= i0:
            return
        n = i1 - i0; sl = slice(i0, i1); legs = self.legs
        apoyo_l = {l: (self.p_des[l][sl, 2] - self.nominal[l][2]) <= ALTURA_MIN_AIRE for l in legs}
        Fz = {l: np.zeros(n) for l in legs}
        for j in range(n):
            apoyo = [ll for ll in legs if apoyo_l[ll][j]]
            if not apoyo:
                continue
            i = i0 + j
            com, _ = com_robot_cuerpo({ll: self.q_des[ll][i] for ll in legs})
            Fz_all = reparto_cargas([self.p_des[ll][i][:2] for ll in apoyo], com[:2], peso)
            for k_, ll in enumerate(apoyo):
                Fz[ll][j] = float(Fz_all[k_])
        for l in legs:
            left = 'left' in l
            P = cuad.params_leg_reales(left)
            q, qd, qdd = self.q_des[l][sl], self.qd_des[l][sl], self.qdd_des[l][sl]
            M, C, G = cuad.dinamica_inversa_lote(q, qd, qdd, P)
            J = _jacobiano_lote(q, left)
            Fl = Fz[l]; tff = self.tau_ff[l]
            for j in range(n):
                tau_din = M[j] @ qdd[j] + C[j] @ qd[j] + G[j]
                F_local = MOUNT_ROTATION.T @ np.array([0., 0., Fl[j]])
                tff[i0 + j] = tau_din - J[j].T @ F_local
            self.Fz_des[l][sl] = Fl

    def planificar(self, peso, verbose=True, i_ff=None):
        """i_ff: hasta qué muestra calcular τ_ff (None = todo). Con replanificación basta ~2 ciclos."""
        if verbose: print("\n[PLAN] Calculando trayectoria + par feedforward ...")
        self._planificar_cartesiana()
        self._planificar_articular()
        self._derivar()
        self._par_ff(peso, 0, i_ff)
        if verbose: self._resumen()

    def _redimensionar(self, N):
        N_old = self.N
        m = min(N_old, N)
        def nuevo(a):
            b = np.zeros((N,) + a.shape[1:]); b[:m] = a[:m]; return b
        for nombre in ('p_des', 'z_perfil', 'q_des', 'qd_des', 'qdd_des', 'tau_ff', 'Fz_des'):
            d = getattr(self, nombre)
            for l in self.legs: d[l] = nuevo(d[l])
        self.N = N
        self.duracion = (N - 1) * self.dt
        self.t = np.arange(N) * self.dt

    def replanificar(self, i0, consigna, peso, i_ff):
        """Regenera la marcha desde la muestra i0 con una nueva consigna (S, ω, rampa).
        Las muestras < i0 no se tocan; el estado de la marcha se restaura del paso i0-1."""
        self.consigna = consigna
        self._redimensionar(len(consigna['S']))
        self._planificar_cartesiana(i0)
        self._planificar_articular(i0)
        self._derivar()
        self._par_ff(peso, i0, i_ff)

    def _resumen(self):
        print(f"[PLAN] OK: N={self.N} dt={self.dt*1000:.1f} ms dur={self.duracion:.2f} s")
        for l in self.legs:
            pico = np.max(np.abs(self.tau_ff[l]), axis=0)
            print(f"  {LEG_KEY[l]}: |tau_ff|pico = abd={pico[0]:5.2f} rot={pico[1]:5.2f} codo={pico[2]:5.2f} N·m")

    def interpolar(self, t):
        idx = t / self.dt
        i = int(np.floor(idx))
        if i >= self.N - 1:
            i, alpha = self.N - 2, 1.0
        else:
            alpha = idx - i
        q_des, qd_des, tau_ff = {}, {}, {}
        for l in self.legs:
            q_des[l]  = (1 - alpha) * self.q_des[l][i]   + alpha * self.q_des[l][i + 1]
            qd_des[l] = (1 - alpha) * self.qd_des[l][i]  + alpha * self.qd_des[l][i + 1]
            tau_ff[l] = (1 - alpha) * self.tau_ff[l][i]  + alpha * self.tau_ff[l][i + 1]
        return q_des, qd_des, tau_ff


#  CONTROLADOR POR PAR PURO (computed torque)
class ControladorTorque:
    """
    Aplica par puro:
        τ_cmd = τ_ff + Kp·(q_d − q) + Kd·(qd_d − qd)
    Requiere haber llamado antes a 'leg.enable_torque_mode()'.
    """
    def __init__(self, spot, kp=KP_TORQUE_DIN, kd=KD_TORQUE_DIN, tau_max=TAU_CMD_MAX_DIN,
                 alpha=ALPHA_QD_FILTRO):
        self.spot    = spot
        self.legs    = spot.leg_names
        self.kp      = kp
        self.kd      = kd
        self.tau_max = tau_max
        self.alpha   = alpha
        self._q_prev = {l: None for l in self.legs}
        self._qd_f   = {l: np.zeros(3) for l in self.legs}
        #  registro de errores (se llena solo en cada llamada) 
        self.t_err    = []                                  # tiempos [s]
        self.err_q    = {l: [] for l in self.legs}          # q_des  - q_real   [rad]
        self.err_qd   = {l: [] for l in self.legs}          # qd_des - qd_real  [rad/s]
        self.err_tau  = {l: [] for l in self.legs}          # tau_cmd - tau_med [N·m]
        self._tau_cmd_ult = {l: np.zeros(3) for l in self.legs}

    def leer_q(self, l):
        v = self.spot.legs[l].get_sensor_values()
        return np.array([v.get('abduction', 0.0),
                         v.get('rotation',  0.0),
                         v.get('elbow',     0.0)])

    def leer_qd(self, l, dt):
        q = self.leer_q(l)
        if self._q_prev[l] is None:
            self._q_prev[l] = q.copy()
            return np.zeros(3)
        qd_raw = (q - self._q_prev[l]) / dt
        self._qd_f[l] = (1 - self.alpha) * self._qd_f[l] + self.alpha * qd_raw
        self._q_prev[l] = q.copy()
        return self._qd_f[l].copy()

    def aplicar(self, q_des, qd_des, tau_ff, q_act, qd_act, solo_ff=False, t=None):
        """Aplica el par y registra el error de seguimiento de cada articulación."""
        taus = {}
        if t is not None:
            self.t_err.append(t)
        for l in self.legs:
            e  = q_des[l]  - q_act[l]
            ed = qd_des[l] - qd_act[l]
            self.err_q[l].append(e.copy())
            self.err_qd[l].append(ed.copy())
            if solo_ff:
                tau = tau_ff[l].copy()
            else:
                tau = tau_ff[l] + self.kp * e + self.kd * ed
            tau = np.clip(tau, -self.tau_max, self.tau_max)
            taus[l] = tau
            self._tau_cmd_ult[l] = tau.copy()
            self.spot.legs[l].set_torques({
                'abduction': float(tau[0]),
                'rotation':  float(tau[1]),
                'elbow':     float(tau[2])})
        return taus

    def registrar_tau(self, l, tau_med):
        """Guarda el error de par: τ_cmd (último aplicado) − τ_med (sensor)."""
        tm = np.asarray(tau_med, dtype=float).reshape(3)
        self.err_tau[l].append(self._tau_cmd_ult[l] - tm)

    # - consulta de errores -
    def historial(self, l, tipo='q'):
        """Devuelve array (N,3) con el error de la pata l. tipo: 'q' | 'qd' | 'tau'."""
        d = {'q': self.err_q, 'qd': self.err_qd, 'tau': self.err_tau}[tipo]
        return np.array(d[l]).reshape(-1, 3)

    def estadisticas(self, l, tipo='q'):
        """RMS / máx |e| / media por articulación (ignora NaN)."""
        e = self.historial(l, tipo)
        if e.size == 0:
            nan = np.full(3, np.nan); return dict(rms=nan, max=nan, media=nan)
        return dict(rms=np.sqrt(np.nanmean(e**2, axis=0)),
                    max=np.nanmax(np.abs(e), axis=0),
                    media=np.nanmean(e, axis=0))

    def resumen(self):
        """Imprime tabla de error por pata y articulación."""
        nombres = ['abducción', 'rotación', 'codo']
        print("\n ERROR DE SEGUIMIENTO (controlador) ")
        print("  q: deseada − real [°]   |   τ: cmd − medido [N·m]")
        for l in self.legs:
            sq, st = self.estadisticas(l, 'q'), self.estadisticas(l, 'tau')
            print(f"  {LEG_KEY[l]}")
            for j, n in enumerate(nombres):
                print(f"    {n:10s} q: rms={np.degrees(sq['rms'][j]):6.3f}  "
                      f"max={np.degrees(sq['max'][j]):6.3f}  "
                      f"media={np.degrees(sq['media'][j]):+7.3f}   |   "
                      f"τ: rms={st['rms'][j]:6.2f}  max={st['max'][j]:6.2f}")
        print("   Global (4 patas) ")
        for j, n in enumerate(nombres):
            e = np.concatenate([self.historial(l, 'q')[:, j] for l in self.legs])
            et = np.concatenate([self.historial(l, 'tau')[:, j] for l in self.legs])
            print(f"    {n:10s} rms(q)={np.degrees(np.sqrt(np.mean(e**2))):6.3f}°  "
                  f"rms(τ)={np.sqrt(np.nanmean(et**2)):6.2f} N·m")


_NOMBRES_J = ['abducción', 'rotación', 'codo']
_ARCH_J    = ['abduccion', 'rotacion', 'codo']


def graficar_por_joint(ctrl, log, legs, tau_max_motor, carpeta=None, guardar=True, sufijo=''):
    """
    Una VENTANA por articulación. Dentro, una FILA por pata y 3 columnas:
      q deseada (—) vs real (--)  |  error q = deseada − real  |  τ_ff, τ_cmd, τ_med
    """
    carpeta = carpeta or CARPETA_SALIDA
    t = np.array(log['t']); figs = []
    for j, (name, arch) in enumerate(zip(_NOMBRES_J, _ARCH_J)):
        fig, axs = plt.subplots(len(legs), 3, figsize=(16, 10), sharex=True,
                                num=f'Joint: {name}', squeeze=False)
        fig.suptitle(f'Articulación: {name}  (una fila por pata)', fontsize=13)
        for i, l in enumerate(legs):
            c, k = COLORES[l], LEG_KEY[l]
            qd_ = np.array(log['q_des'][l])[:, j];  qr_ = np.array(log['q_real'][l])[:, j]
            tf_ = np.array(log['tau_ff'][l])[:, j]; tc_ = np.array(log['tau_cmd'][l])[:, j]
            tm_ = np.array(log['tau_med'][l])[:, j]
            eq  = ctrl.historial(l, 'q')[:, j];     sq = ctrl.estadisticas(l, 'q')
            a0, a1, a2 = axs[i]
            a0.plot(t, qd_, '-',  color=c, alpha=0.5, label='deseada')
            a0.plot(t, qr_, '--', color=c, alpha=0.95, label='real')
            a0.set_ylabel(f'{k}\nq [rad]')
            a1.plot(t[:len(eq)], eq, color=c, lw=0.8,
                    label=f"rms={sq['rms'][j]:.4f} rad ({np.degrees(sq['rms'][j]):.2f}°)  "
                          f"max={sq['max'][j]:.4f}")
            a1.axhline(0, color='k', lw=0.5); a1.set_ylabel('e_q [rad]')
            a2.plot(t, tf_, ':',  color='gray', alpha=0.8, label='τ_ff')
            a2.plot(t, tc_, '-',  color=c, alpha=0.6, label='τ_cmd')
            a2.plot(t, tm_, '--', color='k', alpha=0.7, lw=0.8, label='τ_med')
            a2.axhline( tau_max_motor, color='r', ls='--', lw=0.7)
            a2.axhline(-tau_max_motor, color='r', ls='--', lw=0.7)
            a2.set_ylabel('τ [N·m]')
            for a in (a0, a1, a2):
                a.grid(alpha=0.3)
            a0.legend(fontsize=7, loc='upper right', ncol=2)
            a1.legend(fontsize=7, loc='upper right')
            a2.legend(fontsize=7, loc='upper right', ncol=3)
            if i == 0:
                a0.set_title('posición (—deseada, --real)')
                a1.set_title('error = deseada − real')
                a2.set_title('par')
        for a in axs[-1]: a.set_xlabel('t [s]')
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        if guardar:
            fig.savefig(os.path.join(carpeta, f'spot_caminar_joint_{arch}{sufijo}.png'), dpi=150)
        figs.append(fig)
    return figs


def graficar_histogramas(ctrl, legs, carpeta=None, guardar=True, bins=60, sufijo=''):
    """
    Una VENTANA por articulación con histogramas del error por pata:
      fila 1: error de posición [°]   fila 2: error de par τ_cmd − τ_med [N·m]
    (línea negra = media, líneas punteadas = ±RMS).
    Más una ventana resumen con diagramas de caja del error de q por articulación.
    """
    carpeta = carpeta or CARPETA_SALIDA
    figs = []
    for j, (name, arch) in enumerate(zip(_NOMBRES_J, _ARCH_J)):
        fig, axs = plt.subplots(2, len(legs), figsize=(16, 7), num=f'Histograma: {name}',
                                squeeze=False)
        fig.suptitle(f'Distribución del error — {name}', fontsize=13)
        for i, l in enumerate(legs):
            c, k = COLORES[l], LEG_KEY[l]
            for r, (tipo, fac, unidad) in enumerate([('q', 180/np.pi, '°'), ('tau', 1.0, 'N·m')]):
                e = ctrl.historial(l, tipo)[:, j] * fac
                e = e[np.isfinite(e)]
                ax = axs[r, i]
                if e.size == 0: continue
                ax.hist(e, bins=bins, color=c, alpha=0.65, edgecolor='none')
                mu, rms = e.mean(), np.sqrt(np.mean(e**2))
                ax.axvline(mu, color='k', lw=1.2)
                ax.axvline(mu - rms, color='k', ls=':', lw=1); ax.axvline(mu + rms, color='k', ls=':', lw=1)
                ax.set_title(f'{k}  media={mu:+.2f}{unidad}  rms={rms:.2f}{unidad}', fontsize=9)
                ax.set_xlabel(f"e_{'q' if tipo=='q' else 'τ'} [{unidad}]")
                if i == 0: ax.set_ylabel('muestras')
                ax.grid(alpha=0.3)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        if guardar:
            fig.savefig(os.path.join(carpeta, f'spot_error_hist_{arch}{sufijo}.png'), dpi=150)
        figs.append(fig)

    #  resumen: caja por articulación, agrupado por pata 
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), num='Resumen error por joint')
    for ax, (tipo, fac, unidad, tit) in zip(axs, [('q', 180/np.pi, '°', 'error de posición'),
                                                   ('tau', 1.0, 'N·m', 'error de par τ_cmd − τ_med')]):
        w = 0.8 / len(legs)
        for i, l in enumerate(legs):
            datos = []
            for j in range(3):
                e = ctrl.historial(l, tipo)[:, j] * fac
                datos.append(e[np.isfinite(e)])
            pos = np.arange(3) + (i - (len(legs) - 1) / 2) * w
            bp = ax.boxplot(datos, positions=pos, widths=w * 0.9, patch_artist=True,
                            showfliers=False)
            for box in bp['boxes']: box.set(facecolor=COLORES[l], alpha=0.6)
            for med in bp['medians']: med.set(color='k')
            ax.plot([], [], color=COLORES[l], lw=6, alpha=0.6, label=LEG_KEY[l])
        ax.set_xticks(range(3)); ax.set_xticklabels(_NOMBRES_J)
        ax.axhline(0, color='k', lw=0.5); ax.set_ylabel(f'[{unidad}]')
        ax.set_title(tit); ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=8)
    fig.tight_layout()
    if guardar:
        fig.savefig(os.path.join(carpeta, f'spot_error_resumen_joints{sufijo}.png'), dpi=150)
    figs.append(fig)
    return figs


def graficar_velocidad(log, legs, carpeta=None, guardar=True, prefijo='spot_velocidad'):
    """
    Una VENTANA por articulación. Para cada pata, dos columnas:
      q̇ deseada (—) vs q̇ estimada (--)   |   error q̇ = deseada − estimada
    Usa únicamente log['qd_des'] y log['qd_real'] (no necesita ctrl).
    """
    carpeta = carpeta or CARPETA_SALIDA
    t = np.array(log['t']); figs = []
    for j, (name, arch) in enumerate(zip(_NOMBRES_J, _ARCH_J)):
        fig, axs = plt.subplots(len(legs), 2, figsize=(13, 10), sharex=True,
                                num=f'Velocidad: {name}', squeeze=False)
        fig.suptitle(f'Velocidad articular estimada: {name}', fontsize=13)
        for i, l in enumerate(legs):
            c, k = COLORES[l], LEG_KEY[l]
            qd_d = np.array(log['qd_des'][l])[:, j]
            qd_r = np.array(log['qd_real'][l])[:, j]
            a0, a1 = axs[i]
            a0.plot(t, qd_d, '-',  color=c, alpha=0.5, label='deseada')
            a0.plot(t, qd_r, '--', color=c, alpha=0.95, label='estimada')
            a0.set_ylabel(f'{k}\nq̇ [rad/s]')
            n = min(len(qd_d), len(qd_r))
            e = qd_d[:n] - qd_r[:n]
            a1.plot(t[:n], e, color=c, lw=0.8,
                    label=f"rms={np.sqrt(np.mean(e**2)):.3f}  max={np.max(np.abs(e)):.3f}")
            a1.axhline(0, color='k', lw=0.5)
            a1.set_ylabel('e_q̇ [rad/s]')
            for a in (a0, a1):
                a.grid(alpha=0.3)
            a0.legend(fontsize=7, loc='upper right')
            a1.legend(fontsize=7, loc='upper right')
            if i == 0:
                a0.set_title('velocidad (—deseada, --estimada)')
                a1.set_title('error = deseada − estimada')
        for a in axs[-1]:
            a.set_xlabel('t [s]')
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        if guardar:
            fig.savefig(os.path.join(carpeta, f'{prefijo}_{arch}.png'), dpi=150)
        figs.append(fig)
    return figs


#  HOME: postura de pie nominal, mantenida por posición
def ir_a_home(robot, spot, q_home, dt):
    """Pasa de control por par a control por POSICIÓN y lleva las 4 patas a q_home (interpolación coseno desde los
    ángulos medidos); después las sostiene unos segundos. Al volver a setPosition(finito) los motores dejan el modo par,
    así que el robot queda sujeto en home y ya no se mueve. Devuelve False si la simulación terminó."""
    legs = spot.leg_names
    q0 = {l: _q_pata(spot, l) for l in legs}
    qh = {l: np.asarray(q_home[l], float) for l in legs}
    n = max(1, int(T_HOME / dt))
    print(f"\n[HOME] yendo a la postura de pie en {T_HOME:.1f} s ...")
    for k in range(n):
        a = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / n))
        for l in legs:
            q = q0[l] + (qh[l] - q0[l]) * a
            spot.set_leg(l, *q, velocity=velocidad_ajustada(q, _q_pata(spot, l), dt, spot.legs[l].max_velocity))
        if robot.step(TIME_STEP) == -1:
            return False
    for _ in range(max(0, int(T_HOME_ESPERA / dt))):
        for l in legs:
            spot.set_leg(l, *qh[l], velocity=velocidad_ajustada(qh[l], _q_pata(spot, l), dt, spot.legs[l].max_velocity))
        if robot.step(TIME_STEP) == -1:
            return False
    err = max(float(np.abs(_q_pata(spot, l) - qh[l]).max()) for l in legs)
    print(f"[HOME] listo: error articular máx = {math.degrees(err):.2f}°. El robot queda en home, sin moverse.")
    return True


#  MAIN CAMINAR (posición + PIDs)
def main_caminar():
    global TIME_STEP
    robot = Supervisor()
    TIME_STEP = max(1, int(round(robot.getBasicTimeStep())))
    escala_paso = max(1, int(round(32.0/TIME_STEP)))
    spot = SpotRobot(robot); self_node = robot.getSelf()
    dt = TIME_STEP/1000.0; legs = spot.leg_names
    if ACELERACION_MOTOR:
        for leg in legs:
            for m in spot.legs[leg].motors.values():
                try: m.setAcceleration(float(ACELERACION_MOTOR))
                except Exception as e: print(f"AVISO acc: {e}")
    robot.step(TIME_STEP)
    up = detectar_vertical(robot, self_node)
    print(f"[MODO CAMINAR] up={up}")
    print(f"Masas: cuerpo={MASA_CUERPO:.4f} pata={MASA_PATA:.4f} robot={MASA_ROBOT:.4f} kg (peso {MASA_ROBOT*G:.1f} N)")
    dinamica_on = DINAMICA_ACTIVA and cuad is not None
    din = {l: DinamicaPata(l) for l in legs} if dinamica_on else {}
    if USAR_TORQUE_FEEDBACK:
        for l in legs: spot.legs[l].habilitar_torque_feedback()
    tau_max = min(spot.legs[l].max_torque for l in legs)
    dx = centrar_postura(); nominal, q_nom = postura_nominal(dx)
    q_cmd = {l: q_nom[l].copy() for l in legs}
    com_nom, _ = com_robot_cuerpo(q_nom); sway, margenes = calcular_sway(nominal, q_nom)
    print(f"Postura: DX={dx*1000:+.1f} mm CoG={com_nom*1000}")
    for l in legs:
        print(f"  sway {LEG_KEY[l]}: dx={sway[l][0]*1000:+6.1f} dy={sway[l][1]*1000:+6.1f} margen={margenes[l]*1000:.0f} mm")
    def q_sensores():
        out = {}
        for l in legs:
            v = spot.legs[l].get_sensor_values()
            out[l] = np.array([v.get('abduction', q_cmd[l][0]), v.get('rotation', q_cmd[l][1]),
                               v.get('elbow', q_cmd[l][2])])
        return out
    q_ini = {}
    for l in legs:
        v = spot.legs[l].get_sensor_values()
        q_ini[l] = np.array([v.get('abduction',0.), v.get('rotation',0.), v.get('elbow',0.)])
    n_lev = max(1, int(T_LEVANTAR/dt)); terminado = False
    for k in range(n_lev):
        a = 0.5*(1.0 - math.cos(math.pi*(k+1)/n_lev))
        for l in legs:
            q = q_ini[l] + (q_nom[l] - q_ini[l])*a
            va = spot.legs[l].get_sensor_values()
            qa = np.array([va.get('abduction', q[0]), va.get('rotation', q[1]), va.get('elbow', q[2])])
            spot.set_leg(l, *q, velocity=velocidad_ajustada(q, qa, dt, spot.legs[l].max_velocity))
        if robot.step(TIME_STEP) == -1: terminado = True; break
    estat = dict(q={l: [] for l in legs}, tau={l: [] for l in legs})
    n_asent = int(T_ASENTAR/dt)
    for i_as in range(n_asent):
        if terminado or robot.step(TIME_STEP) == -1: terminado = True; break
        if i_as >= n_asent//2:
            qs_ = q_sensores()
            for l in legs:
                estat['q'][l].append(qs_[l])
                estat['tau'][l].append(spot.legs[l].get_torque_feedback())
    if terminado: return
    pos, R, com = leer_estado(self_node); marco = MarcoReferencia(com, R[:,0], up)
    com_med = R.T @ (com - pos); com_mod, _ = com_robot_cuerpo(q_sensores())
    print(f"CoG en reposo medido={com_med*1000} modelo={com_mod*1000}")
    pies0 = [pie_a_mundo(self_node, cinematica_directa(*q_nom[l], left='left' in l), l) for l in legs]
    h_suelo = min(float(p@up) for p in pies0)
    def a_suelo(p, extra=0.0): return p - (float(p@up) - h_suelo - extra)*up
    v_avance = LARGO_PASO/(DUTY*T_CICLO)
    L_ref = 1.3*v_avance*T_CAMINATA + 0.6
    n_traza = int(T_CAMINATA/dt/(TRAZA_CADA*escala_paso)) + 5
    trazas = {}
    for l in legs:
        trazas[l] = TrazaWebots(robot, f"WALK_{LEG_KEY[l]}", COLORES_RGB[l],
                                pie_a_mundo(self_node, cinematica_directa(*q_nom[l], left='left' in l), l), n_traza)
    p_ref0 = a_suelo(com, 0.004)
    traza_com = TrazaWebots(robot, "WALK_COM", (1,1,0), p_ref0, n_traza)
    traza_ref = TrazaWebots(robot, "WALK_REF", (1,1,1), p_ref0, 1)
    traza_ref.agregar(p_ref0 + marco.d*L_ref)
    fig3d, ax3d, lineas3d = crear_figura_caminar(legs, L_ref)
    pid_lat, pid_rumbo = PID(**PID_LAT), PID(**PID_RUMBO)
    pid_roll, pid_pitch = PID(**PID_ROLL), PID(**PID_PITCH)
    marcha = Marcha(nominal, sway)
    OMEGA_POR_U = 2.0*LARGO_PASO/(DUTY*T_CICLO*(nominal['front left'][1]-nominal['front right'][1]))
    n_filtro = max(1, int(round(FILTRO_LATERAL_CICLOS*T_CICLO/dt))) if FILTRO_LATERAL_CICLOS > 0 else 1
    buf_lat = deque(maxlen=n_filtro)
    n_fil_act = max(1, int(round(FILTRO_ACTITUD_CICLOS*T_CICLO/dt))) if FILTRO_ACTITUD_CICLOS > 0 else 1
    buf_roll, buf_pitch = deque(maxlen=n_fil_act), deque(maxlen=n_fil_act)
    psi_f = 0.0; u_ctrl = 0.0
    log = dict(z_perfil={}, q_real={l: [] for l in legs},
               qd_real={l: [] for l in legs}, qd_des={l: [] for l in legs},
               t=[], com_ref=[], psi=[], psi_ref=[], u=[], e_ctrl=[], roll=[], pitch=[], margen=[],
               nominal={l: nominal[l].copy() for l in legs},
               carga={l: [] for l in legs}, eventos_balanceo=[],
               pie_ref={l: [] for l in legs}, obj_cuerpo={l: [] for l in legs},
               tau_model={l: [] for l in legs}, tau_meas={l: [] for l in legs}, ik_fallos=0)
    # estado del estimador de velocidad (diferencia finita + filtro exp.)
    qd_prev    = {l: None        for l in legs}
    qd_filt    = {l: np.zeros(3) for l in legs}
    q_cmd_prev = {l: None        for l in legs}
    print(f"Caminando {T_CAMINATA:.0f}s paso={LARGO_PASO} ciclo={T_CICLO} duty={DUTY} v~{v_avance:.3f} tau_max={tau_max:.1f}")
    n_pasos = int(T_CAMINATA/dt); peso = MASA_ROBOT*G
    info = {l: dict(swing=False) for l in legs}; swing_prev = {l: False for l in legs}
    for k in range(n_pasos):
        t = k*dt
        pos, R, com = leer_estado(self_node)
        roll, pitch, psi = actitud_y_rumbo(R, up, marco)
        com_r = marco.a_ref(com); e_lat = com_r[1]; q_real = q_sensores()
        #  velocidad articular estimada (q̇_real) 
        for l in legs:
            if qd_prev[l] is None:
                qd_prev[l] = q_real[l].copy()
                qd_est = np.zeros(3)
            else:
                qd_raw = (q_real[l] - qd_prev[l]) / dt
                qd_filt[l] = (1 - ALPHA_QD_FILTRO) * qd_filt[l] + ALPHA_QD_FILTRO * qd_raw
                qd_prev[l] = q_real[l].copy()
                qd_est = qd_filt[l].copy()
            log['qd_real'][l].append(qd_est.copy())
        if CONTROL_ACTIVO:
            buf_lat.append(e_lat)
            if len(buf_lat) == buf_lat.maxlen:
                e_ctrl = float(np.mean(buf_lat)); psi_ref = -pid_lat.update(e_ctrl, dt)
            else: e_ctrl = 0.; psi_ref = 0.
            psi_f += (dt/(TAU_FILTRO_RUMBO+dt))*(psi-psi_f) if TAU_FILTRO_RUMBO > 0 else (psi - psi_f)
            u_cmd = pid_rumbo.update(psi_ref - psi_f, dt)
            u_ctrl += float(np.clip(u_cmd - u_ctrl, -U_MAX_VEL*dt, U_MAX_VEL*dt))
            buf_roll.append(roll); buf_pitch.append(pitch)
            if ACTITUD_ACTIVA and len(buf_roll) == buf_roll.maxlen:
                c_roll = pid_roll.update(float(np.mean(buf_roll)), dt)
                c_pitch = pid_pitch.update(float(np.mean(buf_pitch)), dt)
            else: c_roll = c_pitch = 0.
        else:
            e_ctrl = 0.; psi_ref = 0.; u_ctrl = 0.; c_roll = c_pitch = 0.
        rampa = min(1.0, t/(CICLOS_RAMPA*T_CICLO)); rampa = 0.5*(1.0 - math.cos(math.pi*rampa))
        S_eff = LARGO_PASO*rampa
        obj, info = marcha.paso(t, dt, S_eff, u_ctrl*OMEGA_POR_U, rampa, c_roll, c_pitch)
        for l in legs:
            if info[l]['swing'] and not swing_prev[l]: log['eventos_balanceo'].append((t, l))
            swing_prev[l] = info[l]['swing']
        com_m, _ = com_robot_cuerpo(q_real)
        pies_b = {l: a_marco_cuerpo(cinematica_directa(*q_real[l], left='left' in l), l) for l in legs}
        apoyo = [l for l in legs if info[l]['z'] <= ALTURA_MIN_AIRE]
        margen = margen_estabilidad(com_m[:2], [pies_b[l][:2] for l in apoyo])
        F = reparto_cargas([pies_b[l][:2] for l in apoyo], com_m[:2], peso)
        carga = {l: 0. for l in legs}
        for l, f in zip(apoyo, F): carga[l] = float(f)
        for l in legs:
            left = 'left' in l
            try: q = cinematica_inversa(cuerpo_a_local(obj[l], l), q_cmd[l], left)
            except ValueError: log['ik_fallos'] += 1; q = q_cmd[l]
            q_cmd[l] = q
            #  velocidad articular deseada (q̇_des, derivada de la consigna q_cmd) 
            if q_cmd_prev[l] is None:
                q_cmd_prev[l] = q_cmd[l].copy()
                qd_d = np.zeros(3)
            else:
                qd_d = (q_cmd[l] - q_cmd_prev[l]) / dt
                q_cmd_prev[l] = q_cmd[l].copy()
            log['qd_des'][l].append(qd_d.copy())
            spot.set_leg(l, *q, velocity=velocidad_ajustada(q, q_real[l], dt, spot.legs[l].max_velocity))
            tau = din[l].torque(q, dt, carga[l]) if dinamica_on else np.full(3, np.nan)
            log['tau_model'][l].append(tau); log['tau_meas'][l].append(spot.legs[l].get_torque_feedback())
            log['obj_cuerpo'][l].append(obj[l].copy()); log['carga'][l].append(carga[l])
            log['q_real'][l].append(q_real[l].copy()); log['z_perfil'].setdefault(l, []).append(info[l]['z'])
        log['t'].append(t); log['com_ref'].append(com_r)
        log['psi'].append(psi); log['psi_ref'].append(psi_ref); log['u'].append(u_ctrl); log['e_ctrl'].append(e_ctrl)
        log['roll'].append(roll); log['pitch'].append(pitch); log['margen'].append(margen)
        pies_mundo = {}
        for l in legs:
            pies_mundo[l] = pie_a_mundo(self_node, cinematica_directa(*q_real[l], left='left' in l), l)
            log['pie_ref'][l].append(marco.a_ref(pies_mundo[l]))
        if k % (TRAZA_CADA*escala_paso) == 0:
            for l in legs: trazas[l].agregar(pies_mundo[l])
            traza_com.agregar(a_suelo(com, 0.008))
        if GRAFICO_EN_VIVO and k % (LIVE_CADA*escala_paso) == 0:
            actualizar_figura_caminar(ax3d, lineas3d, log['com_ref'],
                                      {l: log['pie_ref'][l] for l in legs}, L_ref)
            fig3d.canvas.draw_idle(); plt.pause(PAUSA_GRAFICO)
        if k % int(5.0/dt) == 0:
            print(f"  t={t:5.1f}s avance={com_r[0]:.2f} e_lat={e_lat*1000:+6.1f}mm "
                  f"rumbo={math.degrees(psi):+5.1f} u={u_ctrl:+.2f} margen={margen*1000:+5.0f}mm "
                  f"roll={math.degrees(roll):+4.1f} pitch={math.degrees(pitch):+4.1f}")
        if robot.step(TIME_STEP) == -1: break
    if len(log['t']) < 2: return
    com_ref = np.array(log['com_ref']); e = com_ref[:,1]
    print("\n RESULTADOS ")
    print(f"Avance total: {com_ref[-1,0]-com_ref[0,0]:.3f} m | IK fallidas: {log['ik_fallos']}")
    print(f"Lateral CoG: RMS={math.sqrt(float(np.mean(e**2)))*1000:.1f} mm max={np.max(np.abs(e))*1000:.1f} mm")
    e_c = np.array(log['e_ctrl'])
    print(f"Camino medio: max={np.max(np.abs(e_c))*1000:.1f} mm")
    marg = np.array(log['margen'])
    print(f"Margen min: {np.min(marg)*1000:.0f} mm")
    orden = [LEG_KEY[l] for _, l in log['eventos_balanceo'][:8]]
    print("Secuencia: " + " -> ".join(orden))
    if dinamica_on:
        for l in legs:
            pico = np.max(np.abs(np.array(log['tau_model'][l])), axis=0)
            flag = " EXCEDE" if np.any(pico > tau_max) else ""
            print(f"  {LEG_KEY[l]}: abd={pico[0]:6.2f} rot={pico[1]:6.2f} codo={pico[2]:6.2f} N*m{flag}")
    np.savez(os.path.join(CARPETA_SALIDA, 'spot_caminar_log.npz'),
             t=np.array(log['t']), com_ref=com_ref, psi=np.array(log['psi']),
             psi_ref=np.array(log['psi_ref']), u=np.array(log['u']),
             roll=np.array(log['roll']), pitch=np.array(log['pitch']), margen=marg)
    diag = None
    if ANALISIS_DINAMICA and dinamica_on:
        try: diag = analisis_dinamico(log, estat, legs, dt, tau_max, peso)
        except Exception as e: print(f"AVISO analisis: {e}")
    extra = {}
    for l in legs:
        k_ = LEG_KEY[l]
        extra[f'q_real_{k_}'] = np.array(log['q_real'][l])
        extra[f'qd_real_{k_}'] = np.array(log['qd_real'][l])
        extra[f'qd_des_{k_}']  = np.array(log['qd_des'][l])
        extra[f'tau_meas_{k_}'] = np.array(log['tau_meas'][l])
        extra[f'tau_modelo_{k_}'] = np.array(log['tau_model'][l])
        extra[f'carga_{k_}'] = np.array(log['carga'][l])
        extra[f'z_perfil_{k_}'] = np.array(log['z_perfil'][l])
        extra[f'estatica_q_{k_}'] = np.array(estat['q'][l])
        extra[f'estatica_tau_{k_}'] = np.array(estat['tau'][l])
        if diag is not None: extra[f'F_est_{k_}'] = diag['F_est'][l]
    np.savez(os.path.join(CARPETA_SALIDA, 'spot_caminar_diagnostico.npz'), dt=dt, peso=peso,
             t=np.array(log['t']), **extra)
    figs = graficar_resultados(log, legs, L_ref, fig3d, ax3d, lineas3d, tau_max)
    graficar_velocidad(log, legs, prefijo='spot_caminar_velocidad')
    plt.ioff()
    if MOSTRAR_AL_FINAL: plt.show()


#  MAIN CAMINAR LENTO
def main_caminar_lento():
    global T_CICLO, T_CAMINATA, T_LEVANTAR, T_ASENTAR, CONTROL_ACTIVO
    T_CICLO *= FACTOR_TIEMPO_LENTO; T_CAMINATA *= FACTOR_TIEMPO_LENTO
    T_LEVANTAR *= FACTOR_TIEMPO_LENTO; T_ASENTAR *= FACTOR_TIEMPO_LENTO
    CONTROL_ACTIVO = False
    print(f"\n[CAMINAR LENTO] PID off. ciclo={T_CICLO:.1f}s caminata={T_CAMINATA:.1f}s")
    main_caminar()


#  MAIN CAMINAR DINÁMICO (por par puro)
#  IR A UN PUNTO (planificación de ruta por dead-reckoning)
def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class RutaIrAPunto:
    """
    Genera, offline, la consigna (S, ω, rampa) por muestra que lleva al robot a (x, y)
    expresado en el marco del robot al arrancar (x adelante, y izquierda +).

    Modelo cinemático del paso diferencial de Marcha:
        v = S / T_apoyo          (avance del cuerpo)       ω = yaw rate (+ = antihorario)
    Control virtual (dentro del planificador):  ω = K·(rumbo al destino − ψ),
    S se reduce si hay error de rumbo y se frena con perfil al acercarse.
    Se impone S ≥ 1.15·|ω|·y_pata·T_apoyo para que la pata interior nunca invierta su zancada
    (Marcha recorta S_i a ≥ 0), por eso los giros son arcos de radio == 0.19 m, no giros en sitio.
    Al llegar, S→0 y se da un ciclo extra "en sitio" para recentrar las patas y terminar con
    las 4 apoyadas.
    """
    K_RUMBO = 0.6

    def __init__(self, objetivo, nominal, dt, tol=0.05, t_max=600.0, eta_v=1.0, eta_w=1.0, ref=None, S_cruise=None,
                 parar=None, r_paso=None, pausa=None):
        self.S_cruise = float(S_cruise) if S_cruise is not None else LARGO_PASO   # zancada de crucero [m]
        self.ref = None
        if ref is not None and len(ref[0]) > 2:
            xr, yr = np.asarray(ref[0], float), np.asarray(ref[1], float)
            sr = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xr), np.diff(yr)))])
            self.ref = (xr, yr, sr)
        self.eta_v, self.eta_w = float(eta_v), float(eta_w)   # real/comandado (avance, giro)
        self.pts = np.atleast_2d(np.asarray(objetivo, float))      # puntos a recorrer; el último es el final
        self.obj = self.pts[-1].copy()
        self.parar = PUNTOS_PARAR if parar is None else bool(parar)
        self.r_paso = PUNTOS_RADIO_PASO if r_paso is None else float(r_paso)
        self.pausa = (T_CICLO if PAUSA_PUNTOS is None else PAUSA_PUNTOS) if pausa is None else float(pausa)
        if len(self.pts) > 1:
            self.ref = None            # el seguimiento de ruta de referencia solo aplica a un destino
        self.dt, self.tol, self.t_max = float(dt), float(tol), float(t_max)
        self.t_max = max(self.t_max, 400.0 * len(self.pts))
        self.y_half = max(abs(p[1]) for p in nominal.values())
        self.x_max  = max(abs(p[0]) for p in nominal.values())
        self.T_ap   = DUTY * T_CICLO
        self.sw     = 1.0 - DUTY
        x_lim = max(0.11, 0.9 * (max(LARGO_PASO, S_CAP) * 1.5) / 2.0)
        w_lat = 2.0 * Y_LIM_GIRO / (self.x_max * self.T_ap)                       # límite y de pie
        w_x   = (1.9 * x_lim - self.S_cruise) / (self.y_half * self.T_ap)            # límite x (zancada exterior)
        self.omega_max = 0.9 * min(w_lat, w_x)

    def _todas_apoyadas(self, t):
        return all(((t / T_CICLO - FASE_PATA[l]) % 1.0) >= self.sw for l in FASE_PATA)

    def generar(self, i0=0, estado=(0.0, 0.0, 0.0), S0=0.0, w0=0.0, verbose=True, t_llegada0=None,
                wp0=0, fase0=0, t_stop0=None, solo_arribo=False, t_corte=None):
        """Ruta desde la muestra i0 con pose estimada 'estado'=(x,y,ψ) y consigna inicial (S0, ω0).
        wp0/fase0/t_stop0 restauran el estado de la lista de puntos (índice actual, 0=aproximando,
        1=frenando, 2=en pausa) al replanificar a mitad de recorrido.
        solo_arribo=True: se detiene en cuanto detecta la llegada y devuelve solo {'t_arribo': ...}. El valor es el mismo
        que en la corrida completa (t_arribo se fija una sola vez y nada posterior lo modifica); lo usan las bisecciones
        (elegir_crucero, disenar_velocidad_para_tiempo), que solo necesitan ese dato.
        t_corte (solo con solo_arribo): si hasta ese instante no ha llegado, se detiene y t_arribo queda en None. Es exacto
        cuando el llamador solo compara t_arribo con t_corte (como elegir_crucero: t_arribo > t_obj).
        (Bucle escalar optimizado: mismas operaciones y orden que la versión original con np.clip por muestra.)"""
        dt, T_ap = self.dt, self.T_ap
        tau_f  = 0.35 * T_CICLO
        a_f    = dt / (tau_f + dt)
        dS_max = LARGO_PASO / (CICLOS_RAMPA * T_CICLO)       # [m/s] rampa de S (igual a la de arranque)
        dw_max = self.omega_max / (0.75 * T_CICLO)           # [rad/s²]
        a_frenado = 0.5 * dS_max / T_ap                      # [m/s²] (con margen)
        S_min_frac = 0.15 * LARGO_PASO
        n_wp = len(self.pts)
        pts_l = [(float(p[0]), float(p[1])) for p in self.pts]
        ref_l = None
        if self.ref is not None:
            ref_l = (self.ref[0].tolist(), self.ref[1].tolist(), self.ref[2].tolist())
        hypot, atan2, cos, sqrt = math.hypot, math.atan2, math.cos, math.sqrt
        pi, dos_pi = math.pi, 2.0 * math.pi
        K_RUMBO, om_max = self.K_RUMBO, self.omega_max
        n_om = -om_max
        S_cr, eta_v, eta_w, y_half = self.S_cruise, self.eta_v, self.eta_w, self.y_half
        tol_, r_paso, parar = self.tol, self.r_paso, self.parar
        n_dS, p_dS = -dS_max * dt, dS_max * dt
        n_dw, p_dw = -dw_max * dt, dw_max * dt
        t_rampa = CICLOS_RAMPA * T_CICLO
        rampa_1 = 0.5 * (1.0 - cos(pi * 1.0))
        t_max = self.t_max
        t_lim = t_max if (t_corte is None or not solo_arribo) else min(t_max, t_corte)

        S, w = float(S0), float(w0); x, y, psi = (float(v) for v in estado)
        j_ref = 0
        llegado, t_llegada = False, t_llegada0      # la llegada persiste entre replanes (con histéresis)
        t_arribo = None                             # primer instante a < tol del destino final
        idx, fase, t_stop = int(min(wp0, n_wp - 1)), int(fase0), t_stop0
        filas = []
        i = int(i0)
        while True:
            t = i * dt
            idx_i, fase_i, tstop_i = idx, fase, t_stop            # estado al inicio de la muestra (para replanificar)
            final = (idx == n_wp - 1)
            if not final and not parar:             # intermedio sin parada: alcanzado al pasar a < r_paso
                while idx < n_wp - 1 and hypot(pts_l[idx][0] - x, pts_l[idx][1] - y) < r_paso:
                    idx += 1
                final = (idx == n_wp - 1)
            tgt = pts_l[idx]
            dx, dy = tgt[0] - x, tgt[1] - y
            dist = hypot(dx, dy)
            bx, by = dx, dy
            if ref_l is not None and not llegado:
                xr, yr, sr = ref_l; n_r = len(xr)
                d_j = hypot(xr[j_ref] - x, yr[j_ref] - y)
                while j_ref + 1 < n_r:                       # punto de la ruta más cercano (monótono)
                    d_n = hypot(xr[j_ref + 1] - x, yr[j_ref + 1] - y)
                    if d_n > d_j: break
                    j_ref += 1; d_j = d_n
                k_c = bisect.bisect_left(sr, sr[j_ref] + LOOKAHEAD)
                if k_c < n_r:                                # punto de anticipación
                    bx, by = xr[k_c] - x, yr[k_c] - y
            err = (atan2(by, bx) - psi + pi) % dos_pi - pi
            detenido = False
            if final:
                tol_i = tol_ * (1.6 if (i == i0 and t_llegada0 is not None) else 1.0)
                if not llegado and dist < tol_i:
                    llegado = True; t_arribo = t
                    if solo_arribo:
                        return dict(t_arribo=t_arribo)
                if i == i0 and not llegado:
                    t_llegada = None                    # la pose estimada dice que aún no llegó
                detenido = llegado
            elif parar:                                 # intermedio con parada: frena, pausa y sigue
                if fase == 0 and dist < tol_:
                    fase = 1
                if fase == 1 and S < 0.003:
                    fase = 2; t_stop = t
                detenido = fase >= 1
                if fase == 2 and t >= t_stop + self.pausa:
                    idx += 1; fase = 0; t_stop = None
            if detenido:
                S_t, w_t = 0.0, 0.0
            else:
                w_t = min(max(K_RUMBO * err, n_om), om_max)
                S_geo = S_cr * max(0.0, cos(err)) ** 2
                if final or parar:                      # solo se frena donde hay que detenerse
                    S_fre = max(T_ap * sqrt(2.0 * a_frenado * dist / eta_v), S_min_frac)
                    S_t = min(S_geo, S_fre)
                else:
                    S_t = S_geo
                if LIMITAR_RADIO_GIRO and abs(err) > 0.15 and dist > 1e-3:   # que el radio de giro (v/ω real) no supere dist/2: si no, se orbita el punto
                    S_t = min(S_t, T_ap * eta_w * abs(w_t) * 0.5 * dist / eta_v)
                S_t = max(S_t, 1.15 * abs(w) * y_half * T_ap)     # evita invertir zancada interior
                S_t = min(S_t, S_cr)
            S += min(max(a_f * (S_t - S), n_dS), p_dS)
            w += min(max(a_f * (w_t - w), n_dw), p_dw)
            if not solo_arribo:
                u_r = t / t_rampa
                rampa = rampa_1 if u_r >= 1.0 else 0.5 * (1.0 - cos(pi * u_r))
                filas.append((t, S, w, rampa, x, y, psi, dist, idx_i, fase_i,
                              float('nan') if tstop_i is None else tstop_i))
            # integra el modelo
            v = eta_v * S / T_ap
            x += v * cos(psi) * dt; y += v * math.sin(psi) * dt; psi += eta_w * w * dt
            i += 1
            if llegado:
                if t_llegada is None and S < 0.003:
                    t_llegada = t
                if t_llegada is not None and t >= t_llegada + T_CICLO and self._todas_apoyadas(t):
                    break
            if t > t_lim:
                if verbose and t > t_max: print(f"[RUTA] AVISO: no llegó al destino en {self.t_max:.0f} s (¿destino muy cerca/atrás?)")
                break
        if solo_arribo:
            return dict(t_arribo=t_arribo)
        arr = np.array(filas)
        r = dict(t=arr[:, 0], S=arr[:, 1], omega=arr[:, 2], rampa=arr[:, 3],
                 x=arr[:, 4], y=arr[:, 5], psi=arr[:, 6], dist=arr[:, 7],
                 wp=arr[:, 8], fase=arr[:, 9], t_stop=arr[:, 10], pts=self.pts.copy(),
                 duracion=float(arr[-1, 0]), objetivo=self.obj.copy(), tol=self.tol,
                 omega_max=self.omega_max, t_llegada=t_llegada, t_arribo=t_arribo,
                 eta_v=self.eta_v, eta_w=self.eta_w, S_cruise=self.S_cruise)
        if verbose:
            d_ruta = float(np.sum(np.hypot(*np.diff(np.vstack([[0.0, 0.0], self.pts]), axis=0).T)))
            pts_txt = (f"{n_wp} puntos, " if n_wp > 1 else "") + f"final=({self.obj[0]:+.2f}, {self.obj[1]:+.2f}) m"
            print(f"[RUTA] {pts_txt}  recorrido≈{d_ruta:.2f} m  duración={r['duracion']:.1f} s  "
                  f"ω_max={math.degrees(self.omega_max):.1f}°/s  "
                  f"fin plan: x={r['x'][-1]:+.3f} y={r['y'][-1]:+.3f} ψ={math.degrees(r['psi'][-1]):+.1f}°")
        return r


def objetivo_a_marco(obj_xy, sistema, marco, com0, up):
    """Devuelve el destino en el marco de arranque (x adelante, y izquierda)."""
    obj_xy = np.asarray(obj_xy, float)
    if sistema != 'mundo':
        return obj_xy
    e1 = np.array([1., 0., 0.])
    e2 = np.array([0., 1., 0.]) if abs(up[2]) > 0.5 else np.array([0., 0., 1.])
    dw = (obj_xy[0] - float(com0 @ e1)) * e1 + (obj_xy[1] - float(com0 @ e2)) * e2
    return np.array([float(dw @ marco.d), float(dw @ marco.lat)])


def graficar_ruta_xy(log, ruta, legs, carpeta=None, guardar=True, sufijo=''):
    """Vista superior (ruta planeada vs real) + series de rumbo/distancia/error."""
    carpeta = carpeta or CARPETA_SALIDA
    t = np.array(log['t']); com = np.array(log['com_ref']); psi = np.array(log['psi'])
    tp = ruta.get('t_plan', ruta['t'])
    n = min(len(t), len(tp))
    obj = ruta['objetivo']
    # - ventana 1: vista superior -
    fig, ax = plt.subplots(figsize=(8, 7), num='Ir a punto: ruta XY')
    for l in legs:
        pr = np.array(log['pie_ref'][l]); ax.plot(pr[:, 0], pr[:, 1], color=COLORES[l], lw=0.6, alpha=0.5)
    ax.plot(ruta['x'], ruta['y'], color='0.45', ls='--', lw=1.5, label='plan inicial (lazo abierto)')
    if 'replans' in ruta and len(ruta['replans']):
        ax.plot(ruta['replans'][:, 1], ruta['replans'][:, 2], 'm.', ms=6, label='pose estimada (replan)')
    ax.plot(com[:, 0], com[:, 1], 'b-', lw=1.2, alpha=0.7, label='CoG real')
    if 'prom' in ruta:
        ax.plot(ruta['prom'][:, 0], ruta['prom'][:, 1], color='c', lw=2.5, label='CoG promedio (1 ciclo)')
    ax.plot(0, 0, 'go', ms=8, label='inicio')
    pts_ = ruta.get('pts', np.atleast_2d(obj))
    ax.plot(pts_[:, 0], pts_[:, 1], 'rx', ms=12, mew=2, label='destino' if len(pts_) == 1 else 'puntos')
    for j_, p_ in enumerate(pts_):
        r_ = ruta['tol'] if (j_ == len(pts_) - 1 or PUNTOS_PARAR) else PUNTOS_RADIO_PASO
        ax.add_patch(plt.Circle(p_, r_, fill=False, color='r', ls=':'))
        if len(pts_) > 1:
            ax.annotate(str(j_ + 1), p_, textcoords='offset points', xytext=(7, 7), color='r', fontsize=11)
    paso = max(1, int(5.0 / (t[1] - t[0])))
    for k in range(0, len(t), paso):
        ax.annotate('', xy=(com[k, 0] + 0.06*math.cos(psi[k]), com[k, 1] + 0.06*math.sin(psi[k])),
                    xytext=(com[k, 0], com[k, 1]), arrowprops=dict(arrowstyle='->', color='b', lw=1))
    e_fin = float(np.hypot(*(com[-1, :2] - obj)))
    ax.set_title(f"{'Recorrido de puntos' if len(pts_) > 1 else 'Ir a punto'}: error final al último punto = {e_fin*100:.1f} cm")
    ax.set_xlabel('x (adelante) [m]'); ax.set_ylabel('y (izquierda) [m]')
    ax.axis('equal'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    if guardar: fig.savefig(os.path.join(carpeta, f'spot_ir_a_punto_ruta{sufijo}.png'), dpi=150)
    # - ventana 2: series -
    fig2, axs = plt.subplots(4, 1, figsize=(11, 10), sharex=True, num='Ir a punto: series')
    axs[0].plot(t, np.degrees(psi), label='ψ real'); axs[0].plot(tp, np.degrees(ruta['psi']), '--', label='ψ plan inicial')
    axs[0].set_ylabel('rumbo [°]'); axs[0].legend(fontsize=8)
    d_real = np.hypot(com[:, 0] - obj[0], com[:, 1] - obj[1])
    axs[1].plot(t, d_real, label='real'); axs[1].plot(tp, ruta['dist'], '--', label='plan inicial')
    axs[1].axhline(ruta['tol'], color='r', ls=':'); axs[1].set_ylabel('dist. al destino [m]'); axs[1].legend(fontsize=8)
    e_ruta = np.hypot(com[:n, 0] - ruta['x'][:n], com[:n, 1] - ruta['y'][:n])
    axs[2].plot(t[:n], e_ruta * 1000, 'm'); axs[2].set_ylabel('|real − plan inicial| [mm]')
    axs[3].plot(ruta['t'], ruta['S'] / (DUTY * T_CICLO), label='v [m/s]')
    axs[3].plot(ruta['t'], np.degrees(ruta['omega']) / 10.0, label='ω [°/s]/10')
    axs[3].set_ylabel('consigna'); axs[3].set_xlabel('t [s]'); axs[3].legend(fontsize=8)
    for a in axs: a.grid(alpha=0.3)
    fig2.tight_layout()
    if guardar: fig2.savefig(os.path.join(carpeta, f'spot_ir_a_punto_series{sufijo}.png'), dpi=150)
    return [fig, fig2]


def medir_margen_real(com_xy, pies_xy):
    """Margen de estabilidad REAL: CoG medido (mundo) vs polígono de los pies de apoyo reales (FK de q medido)."""
    return margen_estabilidad(com_xy, pies_xy)


def cog_planeado(plan):
    """CoG que el plan implica en el marco de arranque: pose del cuerpo reconstruida de los pies de apoyo
    (ajuste rígido 2D entre muestras) + CoG del modelo en el marco del cuerpo. Sirve para separar el
    balanceo ordenado del exceso de oscilación medido."""
    N, sw = plan.N, 1.0 - DUTY
    x = y = psi = 0.0
    out = np.zeros((N, 2))
    for i in range(N):
        cb, _ = com_robot_cuerpo({l: plan.q_des[l][i] for l in plan.legs})
        c, s = math.cos(psi), math.sin(psi)
        out[i] = [x + c * cb[0] - s * cb[1], y + s * cb[0] + c * cb[1]]
        if i == N - 1:
            break
        ap = [l for l in plan.legs if ((plan.t[i] / T_CICLO - FASE_PATA[l]) % 1.0) >= sw
              and ((plan.t[i + 1] / T_CICLO - FASE_PATA[l]) % 1.0) >= sw]
        if len(ap) < 2:
            continue
        P = np.array([plan.p_des[l][i][:2] for l in ap]); Q = np.array([plan.p_des[l][i + 1][:2] for l in ap])
        pm, qm = P.mean(0), Q.mean(0); Pc, Qc = P - pm, Q - qm
        dpsi = -math.atan2(np.sum(Pc[:, 0] * Qc[:, 1] - Pc[:, 1] * Qc[:, 0]), np.sum(Pc * Qc))
        Rd = np.array([[math.cos(dpsi), -math.sin(dpsi)], [math.sin(dpsi), math.cos(dpsi)]])
        d = pm - Rd @ qm
        x += c * d[0] - s * d[1]; y += s * d[0] + c * d[1]; psi += dpsi
    return out - out[0]


def integrar_comandos(S, w, dt, T_ap, n, eta_v=1.0, eta_w=1.0):
    """Dead-reckoning de los comandos (S, ω) ya ejecutados en índices 0..n, con eficiencias real/comandado.
    (Bucle escalar: mismas operaciones que la versión con indexado de arrays, pero sin el costo de np.float64 por muestra.)"""
    Sl = np.asarray(S, dtype=float)[:n].tolist(); wl = np.asarray(w, dtype=float)[:n].tolist()
    if len(Sl) < n or len(wl) < n: raise IndexError("S/ω más cortos que n")
    xs = [0.0] * (n + 1); ys = [0.0] * (n + 1); ps = [0.0] * (n + 1)
    x = y = p = 0.0
    cos, sin = math.cos, math.sin
    for i in range(n):
        v = eta_v * Sl[i] / T_ap
        x = x + v * cos(p) * dt
        y = y + v * sin(p) * dt
        p = p + eta_w * wl[i] * dt
        xs[i + 1] = x; ys[i + 1] = y; ps[i + 1] = p
    return np.array(xs), np.array(ys), np.array(ps)


def elegir_crucero(obj, nominal, dt, eta_v, eta_w, ref, i0, est, S0, w0, t_llegada0, t_obj, ws=None):
    """Zancada de crucero mínima con la que el modelo llega al destino antes de t_obj (bisección).
    Devuelve (S_cruise, estado) con estado 'ok' | 'limite' (ni a S_CAP se llega a tiempo) | 'holgado'."""
    S_hi, S_lo = S_CAP, max(0.25 * LARGO_PASO, 0.03)
    def t_arr(Sc):
        r = RutaIrAPunto(obj, nominal, dt, tol=OBJETIVO_TOL, eta_v=eta_v, eta_w=eta_w, ref=ref,
                         S_cruise=Sc).generar(i0=i0, estado=est, S0=S0, w0=w0, verbose=False,
                                              t_llegada0=t_llegada0, solo_arribo=True, t_corte=t_obj, **(ws or {}))
        return r['t_arribo'] if r['t_arribo'] is not None else 1e9
    if t_arr(S_hi) > t_obj:
        return S_hi, 'limite'
    if t_arr(S_lo) <= t_obj:
        return S_lo, 'holgado'
    lo, hi = S_lo, S_hi
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if t_arr(mid) > t_obj: lo = mid
        else: hi = mid
    return hi, 'ok'


def replanificar_ruta(ruta, plan, nominal, log, k, dt, peso, obj_rel):
    """
    Estima la pose real y regenera la ruta restante desde ahí.
      pose_est(i0) = pose_comandada(i0) + media_ventana(real − comandada)
    La media sobre un ciclo completo cancela el balanceo (sway) de la marcha. Devuelve info del replan.
    """
    T_ap = DUTY * T_CICLO
    nW = max(1, int(round(T_CICLO / dt)))
    i0 = k + 2
    S, w = ruta['S'], ruta['omega']
    # pista predicha con las eficiencias estimadas: así la extrapolación mantiene la dirección real
    xc, yc, pc = integrar_comandos(S, w, dt, T_ap, i0, ruta.get('eta_v', 1.0), ruta.get('eta_w', 1.0))
    j1 = len(log['t']) - 1; j0 = j1 - nW
    com = np.array(log['com_ref'][j0:j1 + 1])
    psi_r = np.array(log['psi'][j0:j1 + 1])
    ex = float(np.mean(com[:, 0] - xc[j0:j1 + 1]))
    ey = float(np.mean(com[:, 1] - yc[j0:j1 + 1]))
    epsi = float(np.mean([_wrap(a - b) for a, b in zip(psi_r, pc[j0:j1 + 1])]))
    est = (xc[i0] + ex, yc[i0] + ey, _wrap(pc[i0] + epsi))
    # eficiencia real/comandada (pendientes por mínimos cuadrados sobre un ciclo completo: el balanceo se cancela)
    tt = np.arange(j0, j1 + 1) * dt
    pend = lambda yy: float(np.polyfit(tt, yy, 1)[0])
    v_real = math.hypot(pend(com[:, 0]), pend(com[:, 1]))
    w_real = pend(np.unwrap(psi_r))
    v_cmd = float(np.mean(S[j0:j1 + 1])) / T_ap
    w_cmd = float(np.mean(w[j0:j1 + 1]))
    eta_v, eta_w = ruta.get('eta_v', 1.0), ruta.get('eta_w', 1.0)
    if v_cmd > 0.004:
        eta_v = float(np.clip(0.7 * eta_v + 0.3 * v_real / v_cmd, 0.3, 1.3))
    if abs(w_cmd) > 0.01:
        eta_w = float(np.clip(0.7 * eta_w + 0.3 * w_real / w_cmd, 0.3, 1.3))
    #  lazo de balanceo: k sube si el margen real es bajo, baja si sobra 
    sk_old = ruta.get('sway_k')
    k_old = float(sk_old[min(i0, len(sk_old) - 1)]) if sk_old is not None else 1.0
    k_new, m_min = k_old, float('nan')
    if SWAY_ADAPTATIVO and 'margen_real' in log:
        mr = np.array(log['margen_real'][j0:j1 + 1], float)
        if np.isfinite(mr).any():
            m_min = float(np.nanmin(mr))
            dk = 0.15 if m_min < 0.003 else float(np.clip(-30.0 * (m_min - MARGEN_REAL_OBJ), -0.04, 0.08))
            k_new = float(np.clip(k_old + dk, SWAY_K_MIN, SWAY_K_MAX))
    pts_r = ruta['pts']
    ws = {}
    if 'wp' in ruta:                  # estado de la lista de puntos en la muestra de arranque del replan
        ts_ = ruta['t_stop'][i0]
        ws = dict(wp0=int(ruta['wp'][i0]), fase0=int(ruta['fase'][i0]), t_stop0=(None if np.isnan(ts_) else float(ts_)))
    #  lazo de velocidad: ajusta la zancada de crucero para llegar en TIEMPO_OBJETIVO 
    S_c, t_obj, est_c = ruta.get('S_cruise', LARGO_PASO), ruta.get('t_obj'), ''
    if t_obj is not None and (ruta.get('t_arribo') is None or k * dt < ruta['t_arribo']):
        S_new, est_c = elegir_crucero(pts_r, nominal, dt, eta_v, eta_w, ruta.get('ref'), i0, est,
                                      float(S[i0]), float(w[i0]), ruta.get('t_llegada'), t_obj, ws)
        S_c = float(np.clip(0.5 * S_c + 0.5 * S_new, max(0.25 * LARGO_PASO, 0.03), S_CAP))
    nueva = RutaIrAPunto(pts_r, nominal, dt, tol=OBJETIVO_TOL, eta_v=eta_v, eta_w=eta_w,
                         ref=ruta.get('ref'), S_cruise=S_c).generar(
        i0=i0, estado=est, S0=float(S[i0]), w0=float(w[i0]), verbose=False,
        t_llegada0=ruta.get('t_llegada'), **ws)
    claves = ('t', 'S', 'omega', 'rampa', 'x', 'y', 'psi', 'dist', 'wp', 'fase', 't_stop')
    ruta_n = {kk: np.concatenate([ruta[kk][:i0], nueva[kk]]) for kk in claves}
    for kk in ('duracion', 'objetivo', 'tol', 'omega_max', 't_llegada', 'eta_v', 'eta_w', 't_arribo', 'S_cruise'):
        ruta_n[kk] = nueva[kk]
    ruta_n['t_obj'] = t_obj
    ruta_n['pts'] = pts_r
    ruta_n['ref'] = ruta.get('ref')
    n_t = len(nueva['S']); n_r = max(1, int(round(0.4 * T_CICLO / dt)))
    u_ = np.clip(np.arange(n_t) / n_r, 0.0, 1.0); u_ = 0.5 * (1.0 - np.cos(np.pi * u_))
    k_head = sk_old[:i0] if sk_old is not None else np.ones(i0)
    ruta_n['sway_k'] = np.concatenate([k_head, k_old + (k_new - k_old) * u_])   # cambio suave de k
    N_new = len(ruta_n['S'])
    i_ff = N_new if (N_new - i0) <= int(2.0 * T_CICLO / dt) else i0 + int(1.25 * T_CICLO / dt)
    plan.replanificar(i0, ruta_n, peso, i_ff)
    info = dict(t=k * dt, est=est, cmd=(xc[i0], yc[i0], pc[i0]), err=(ex, ey, epsi), eta=(eta_v, eta_w), wp=int(ws.get('wp0', 0)), k_sway=k_new, m_min=m_min, S_cruise=S_c, t_arribo=nueva['t_arribo'], est_c=est_c,
                duracion=ruta_n['duracion'], final=(i_ff >= N_new))
    return ruta_n, info


#  CAMINAR DINÁMICO (perfil lenta/normal/rápida  o  ir a un punto)
def main_caminar_dinamico(perfil='normal', objetivo=None):
    global TIME_STEP
    aplicar_perfil(perfil)
    pts_in = None if objetivo is None else np.atleast_2d(np.asarray(objetivo, float))
    multi = pts_in is not None and len(pts_in) > 1
    sufijo = ('_puntos' if multi else '_ir_a_punto') if objetivo is not None else PREFIJO_PERFIL[perfil]
    prefijo = 'spot_caminar_dinamico' + sufijo
    robot = Supervisor()
    TIME_STEP = max(1, int(round(robot.getBasicTimeStep())))
    dt = TIME_STEP / 1000.0
    spot = SpotRobot(robot); self_node = robot.getSelf()
    legs = spot.leg_names
    robot.step(TIME_STEP)
    up = detectar_vertical(robot, self_node)
    rec = Grabadora(legs) if GRABAR_REPETICION else None
    if rec is not None:
        pos_i, R_i, _ = leer_estado(self_node)
        rec.meta['pose_ini'] = dict(pos=pos_i, R=R_i)
        rec.meta['q_ini'] = {l: _q_pata(spot, l) for l in legs}
    etiqueta = ((f"RECORRER {len(pts_in)} PUNTOS ({perfil})" if multi else f"IR A PUNTO ({perfil})")
                if objetivo is not None else f"CAMINAR DINÁMICO ({perfil})")
    print(f"[MODO {etiqueta}] up={up}  dt={dt*1000:.1f} ms")

    #  ORQUESTACIÓN POR VELOCIDAD / TIEMPO 
    d0 = None
    if objetivo is not None:
        pos0, R0, com0 = leer_estado(self_node)
        marco0 = MarcoReferencia(com0, R0[:, 0], up)
        pts0 = np.array([objetivo_a_marco(p_, OBJETIVO_MARCO, marco0, com0, up) for p_ in pts_in])
        d0 = float(np.sum(np.hypot(*np.diff(np.vstack([[0.0, 0.0], pts0]), axis=0).T)))   # longitud de la poligonal
    v_res, T_res, D_res = resolver_velocidad(perfil, d0, (pts0 if objetivo is not None else None), dt)
    t_obj_activo = (objetivo is not None and TIEMPO_OBJETIVO is not None and VELOCIDAD_OBJETIVO is None)
    if v_res is not None:
        aplicar_velocidad(v_res, T_res)
        if objetivo is not None and t_obj_activo:
            print(f"  ruta de {d0:.2f} m, llegar en {TIEMPO_OBJETIVO:.1f} s -> velocidad de diseño {v_res:.3f} m/s "
                  f"(con eficiencia supuesta {ETA_PRIOR_AVANCE:.2f}); la zancada de crucero se ajusta en línea")
        elif objetivo is None and D_res is not None:
            print(f"  {D_res:.2f} m en {T_res:.1f} s")

    if cuad is None:
        print("AVISO: cuadrupedo.py no disponible, τ_ff = 0 (solo PD).")

    dx = centrar_postura()
    nominal, q_nom = postura_nominal(dx)
    com_nom, _ = com_robot_cuerpo(q_nom)
    sway, margenes = calcular_sway(nominal, q_nom)
    peso = MASA_ROBOT * G
    if rec is not None:
        rec.meta.update(dx=dx, nominal=nominal, q_nom=q_nom, sway=sway, margenes_sway=margenes, peso=peso,
                        com_nominal=com_nom, up=up)
    print(f"  DX={dx*1000:+.1f} mm  CoG modelo={com_nom*1000}")
    for l in legs:
        print(f"  sway {LEG_KEY[l]}: dx={sway[l][0]*1000:+6.1f} dy={sway[l][1]*1000:+6.1f} "
              f"margen={margenes[l]*1000:.0f} mm")

    #  LEVANTARSE POR POSICIÓN 
    q_ini = {}
    for l in legs:
        v = spot.legs[l].get_sensor_values()
        q_ini[l] = np.array([v.get('abduction', 0.0), v.get('rotation', 0.0), v.get('elbow', 0.0)])
    n_lev = max(1, int(T_LEVANTAR / dt))
    for k in range(n_lev):
        a = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / n_lev))
        g_cmd, g_vel, g_q = {}, {}, {}
        for l in legs:
            q = q_ini[l] + (q_nom[l] - q_ini[l]) * a
            va = spot.legs[l].get_sensor_values()
            qa = np.array([va.get('abduction', q[0]), va.get('rotation', q[1]), va.get('elbow', q[2])])
            vel_l = velocidad_ajustada(q, qa, dt, spot.legs[l].max_velocity)
            spot.set_leg(l, *q, velocity=vel_l)
            g_cmd[l], g_vel[l], g_q[l] = q, vel_l, qa
        if rec is not None:
            p_, R_, _ = leer_estado(self_node)
            rec.pre(dict(pre_cmd=1.0, pre_t=robot.getTime(), pre_pos=p_, pre_R=R_),
                    dict(pre_q_cmd=g_cmd, pre_vel=g_vel, pre_q_real=g_q))
        if robot.step(TIME_STEP) == -1:
            return
    n_asent = int(T_ASENTAR / dt)
    nan3 = np.full(3, np.nan)
    for _ in range(n_asent):
        if rec is not None:
            p_, R_, _ = leer_estado(self_node)
            rec.pre(dict(pre_cmd=0.0, pre_t=robot.getTime(), pre_pos=p_, pre_R=R_),
                    dict(pre_q_cmd={l: nan3 for l in legs}, pre_vel={l: nan3 for l in legs},
                         pre_q_real={l: _q_pata(spot, l) for l in legs}))
        if robot.step(TIME_STEP) == -1:
            return

    #  MARCO DE REFERENCIA (pose de arranque) 
    pos, R, com = leer_estado(self_node)
    marco = MarcoReferencia(com, R[:, 0], up)

    #  FASE 1: PLANIFICACIÓN (con el robot ya de pie; el tiempo de simulación no avanza) 
    ruta, obj_rel, pts_rel = None, None, None
    if objetivo is not None:
        pts_rel = np.array([objetivo_a_marco(p_, OBJETIVO_MARCO, marco, com, up) for p_ in pts_in])
        obj_rel = pts_rel[-1]
        if multi and not PUNTOS_PARAR:
            sep = np.hypot(*np.diff(np.vstack([[0.0, 0.0], pts_rel]), axis=0).T)
            if np.any(sep[1:] < PUNTOS_RADIO_PASO):
                print(f"  AVISO: hay puntos consecutivos a menos de {PUNTOS_RADIO_PASO} m (radio de paso): "
                      f"se saltarán; separa los puntos o usa PUNTOS_PARAR = True.")
        Sc0 = LARGO_PASO
        if t_obj_activo:
            Sc0, est0 = elegir_crucero(pts_rel, nominal, dt, ETA_PRIOR_AVANCE, ETA_PRIOR_GIRO, None, 0,
                                       (0.0, 0.0, 0.0), 0.0, 0.0, None, float(TIEMPO_OBJETIVO))
            if est0 == 'limite':
                print(f"  AVISO: llegar en {TIEMPO_OBJETIVO:.1f} s excede la velocidad máxima (zancada {S_CAP} m); "
                      f"se usa el máximo y se llegará más tarde.")
            elif est0 == 'holgado':
                print(f"  AVISO: {TIEMPO_OBJETIVO:.1f} s es más lento que la zancada mínima; llegará antes.")
        ruta = RutaIrAPunto(pts_rel, nominal, dt, tol=OBJETIVO_TOL, eta_v=ETA_PRIOR_AVANCE,
                            eta_w=ETA_PRIOR_GIRO, S_cruise=Sc0).generar()
        ruta['S_cruise'] = Sc0
        ruta['t_obj'] = float(TIEMPO_OBJETIVO) if t_obj_activo else None
        if t_obj_activo:
            print(f"  crucero inicial {Sc0/(DUTY*T_CICLO):.3f} m/s -> llegada prevista t={ruta['t_arribo']:.1f} s")
        if SEGUIR_RUTA and len(pts_rel) == 1:      # el plan inicial pasa a ser la ruta de referencia a seguir
            i_fin = (int(np.searchsorted(ruta['t'], ruta['t_llegada']))
                     if ruta.get('t_llegada') is not None else len(ruta['x']) - 1)
            ruta['ref'] = (ruta['x'][:i_fin + 1].copy(), ruta['y'][:i_fin + 1].copy())
        ruta['sway_k'] = np.full(len(ruta['S']), SWAY_K0 if SWAY_ADAPTATIVO else 1.0)
        duracion = ruta['duracion']
    else:
        duracion = T_CAMINATA
    plan = PlanificadorCaminata(nominal, q_nom, sway, duracion=duracion, dt_plan=dt, consigna=ruta)
    i_ff0 = None
    if ruta is not None and REPLAN_ACTIVO:
        i_ff0 = int(2.25 * T_CICLO / dt)      # τ_ff solo ~2 ciclos; el resto se calcula al replanificar
    plan.planificar(peso=peso, verbose=True, i_ff=i_ff0)

    #  CAMBIO A MODO PAR PURO 
    print("\n[CAMBIO A CONTROL POR PAR]  setPosition(inf) + setVelocity(max) + setTorque(τ)")
    for l in legs:
        spot.legs[l].enable_torque_mode()
    if USAR_TORQUE_FEEDBACK:
        for l in legs:
            spot.legs[l].habilitar_torque_feedback()
    tau_max_motor = min(spot.legs[l].max_torque for l in legs)
    ctrl = ControladorTorque(spot, kp=KP_TORQUE_DIN, kd=KD_TORQUE_DIN, tau_max=TAU_CMD_MAX_DIN)

    #  FASE 2: EJECUCIÓN POR PAR 
    pies0 = [pie_a_mundo(self_node, cinematica_directa(*q_nom[l], left='left' in l), l) for l in legs]
    h_suelo = min(float(p @ up) for p in pies0)
    def a_suelo(p, extra=0.0): return p - (float(p @ up) - h_suelo - extra) * up

    v_avance = LARGO_PASO / (DUTY * T_CICLO)
    if obj_rel is None:
        L_ref = 1.3 * v_avance * duracion + 0.6
        lim = None
    else:
        allp = np.vstack([[0.0, 0.0], pts_rel])
        L_ref = float(np.sum(np.hypot(*np.diff(allp, axis=0).T))) + 0.6
        lim = ((allp[:, 0].min() - 0.4, allp[:, 0].max() + 0.4), (allp[:, 1].min() - 0.4, allp[:, 1].max() + 0.4))
    escala_paso = max(1, int(round(32.0 / TIME_STEP)))
    n_traza = int(1.8 * duracion / dt / (TRAZA_CADA * escala_paso)) + 50   # holgura por replanificación

    trazas = {}
    for l in legs:
        trazas[l] = TrazaWebots(robot, f"WDYN_{LEG_KEY[l]}", COLORES_RGB[l],
                                pie_a_mundo(self_node, cinematica_directa(*q_nom[l], left='left' in l), l),
                                n_traza)
    p_ref0 = a_suelo(com, 0.004)
    traza_com = TrazaWebots(robot, "WDYN_COM", (1, 1, 0), p_ref0, n_traza)
    traza_ref = TrazaWebots(robot, "WDYN_REF", (1, 1, 1), p_ref0, 1 if obj_rel is None else len(pts_rel))
    if obj_rel is None:
        traza_ref.agregar(p_ref0 + marco.d * L_ref)
    else:
        for p_ in pts_rel:
            traza_ref.agregar(p_ref0 + marco.d * p_[0] + marco.lat * p_[1])

    if rec is not None:
        rec.meta.update(h_suelo=h_suelo, p_ref0=p_ref0, L_ref=L_ref, pts_rel=pts_rel, obj_rel=obj_rel,
                        marco_o=marco.o, marco_d=marco.d, marco_lat=marco.lat,
                        n_lev=n_lev, n_asentar=n_asent, escala_paso=escala_paso)

    fig3d, ax3d, lineas3d = crear_figura_caminar(legs, L_ref, objetivo=obj_rel, puntos=pts_rel)

    log = dict(t=[], com_ref=[], psi=[], roll=[], pitch=[], margen=[], margen_real=[],
               q_des={l: [] for l in legs}, q_real={l: [] for l in legs},
               qd_des={l: [] for l in legs}, qd_real={l: [] for l in legs},
               tau_ff={l: [] for l in legs}, tau_cmd={l: [] for l in legs},
               tau_med={l: [] for l in legs}, pie_ref={l: [] for l in legs})

    print(f"[EJECUCIÓN POR PAR] {duracion:.1f} s | paso={LARGO_PASO} m "
          f"ciclo={T_CICLO}s v~{v_avance:.3f} m/s")
    print(f"  Kp={ctrl.kp:.0f}  Kd={ctrl.kd:.0f}  τ_cmd_max={ctrl.tau_max:.0f} N·m | "
          f"motor={tau_max_motor:.1f} N·m")
    print(f"  τ_ff pico del plan = {max(np.max(np.abs(plan.tau_ff[l])) for l in legs):.1f} N·m")
    print(f"  Warmup: {N_WARMUP_TORQUE} pasos solo con τ_ff antes de conectar el PD")

    ruta0 = None if ruta is None else {kk: (v.copy() if hasattr(v, 'copy') else v) for kk, v in ruta.items()}
    replans = []
    nW = max(1, int(round(T_CICLO / dt)))
    n_rep = max(1, int(round(REPLAN_CADA_CICLOS * T_CICLO / dt)))
    k_rep_ult = 0
    k = -1
    while True:
        k += 1
        if k >= plan.N - 1:
            break
        t = k * dt
        solo_ff = (k < N_WARMUP_TORQUE)

        #  REPLANIFICACIÓN EN LAZO CERRADO (solo ir a punto) 
        llegada_ok = (ruta is not None and ruta.get('t_llegada') is not None
                      and t > ruta['t_llegada'] + 0.5 * T_CICLO)
        if (ruta is not None and REPLAN_ACTIVO and not llegada_ok
                and len(log['t']) > nW and k - k_rep_ult >= n_rep and k + 3 < len(ruta['S'])):
            k_rep_ult = k
            ruta, inf = replanificar_ruta(ruta, plan, nominal, log, k, dt, peso, obj_rel)
            replans.append(inf)
            print(f"  [REPLAN t={inf['t']:5.1f}s] real−comandado: dx={inf['err'][0]*100:+5.1f} cm "
                  f"dy={inf['err'][1]*100:+5.1f} cm dψ={math.degrees(inf['err'][2]):+5.1f}° "
                  f"η(avance,giro)=({inf['eta'][0]:.2f},{inf['eta'][1]:.2f}) "
                  f"k_sway={inf['k_sway']:.2f} (margen real mín={inf['m_min']*1000:.1f} mm) "
                  f"{'punto '+str(inf['wp']+1)+'/'+str(len(ruta['pts']))+' ' if len(ruta['pts']) > 1 else ''}"
                  f"v_crucero={inf['S_cruise']/(DUTY*T_CICLO):.3f} m/s llegada prev={(inf['t_arribo'] if inf['t_arribo'] is not None else float('nan')):.1f} s{(' ['+inf['est_c']+']') if inf['est_c'] else ''} "
                  f"-> pose est=({inf['est'][0]:+.2f},{inf['est'][1]:+.2f},{math.degrees(inf['est'][2]):+.0f}°) "
                  f"nueva duración={inf['duracion']:.1f} s{'  (último)' if inf['final'] else ''}")

        q_d, qd_d, tau_ff = plan.interpolar(t)

        q_act  = {l: ctrl.leer_q(l)      for l in legs}
        qd_act = {l: ctrl.leer_qd(l, dt) for l in legs}

        tau_cmd = ctrl.aplicar(q_d, qd_d, tau_ff, q_act, qd_act, solo_ff=solo_ff, t=t)

        pos_k, R_k, com = leer_estado(self_node)        # R actual (antes se reutilizaba la inicial)
        roll, pitch, psi = actitud_y_rumbo(R_k, up, marco)
        com_r = marco.a_ref(com)

        com_m, _ = com_robot_cuerpo(q_act)
        pies_b = {l: a_marco_cuerpo(cinematica_directa(*q_act[l], left='left' in l), l) for l in legs}
        z_des = {l: plan.p_des[l][min(k, plan.N - 1)][2] - plan.nominal[l][2] for l in legs}
        apoyo = [l for l in legs if z_des[l] <= ALTURA_MIN_AIRE]
        margen = margen_estabilidad(com_m[:2], [pies_b[l][:2] for l in apoyo]) if len(apoyo) >= 3 else float('nan')

        log['t'].append(t); log['com_ref'].append(com_r)
        log['psi'].append(psi); log['roll'].append(roll); log['pitch'].append(pitch)
        log['margen'].append(margen)
        pie_w, tau_med_k = {}, {}
        for l in legs:
            log['q_des'][l].append(q_d[l].copy())
            log['q_real'][l].append(q_act[l].copy())
            log['qd_des'][l].append(qd_d[l].copy())
            log['qd_real'][l].append(qd_act[l].copy())
            log['tau_ff'][l].append(tau_ff[l].copy())
            log['tau_cmd'][l].append(tau_cmd[l].copy())
            tau_m_l = spot.legs[l].get_torque_feedback()
            log['tau_med'][l].append(tau_m_l)
            ctrl.registrar_tau(l, tau_m_l)
            tau_med_k[l] = tau_m_l
            pie_w[l] = pie_a_mundo(self_node, cinematica_directa(*q_act[l], left='left' in l), l)
            log['pie_ref'][l].append(marco.a_ref(pie_w[l]))

        mr_ = (medir_margen_real(com_r[:2], [log['pie_ref'][l][-1][:2] for l in apoyo])
               if len(apoyo) >= 3 else float('nan'))
        log['margen_real'].append(mr_)

        if rec is not None:
            kp_ = min(k, plan.N - 1)
            rec.paso(
                dict(t=t, t_sim=robot.getTime(), solo_ff=float(solo_ff), pos=pos_k, R=R_k, com_mundo=com,
                     com_ref=com_r, vel_cuerpo=_vel_cuerpo(self_node), psi=psi, roll=roll, pitch=pitch,
                     margen=margen, margen_real=mr_,
                     consigna_S=_valor_ruta(ruta, 'S', k), consigna_omega=_valor_ruta(ruta, 'omega', k),
                     consigna_rampa=_valor_ruta(ruta, 'rampa', k), consigna_sway_k=_valor_ruta(ruta, 'sway_k', k),
                     consigna_x=_valor_ruta(ruta, 'x', k), consigna_y=_valor_ruta(ruta, 'y', k),
                     consigna_psi=_valor_ruta(ruta, 'psi', k)),
                dict(tau_cmd=tau_cmd, tau_ff=tau_ff, q_des=q_d, qd_des=qd_d,
                     qdd_des={l: plan.qdd_des[l][kp_] for l in legs},
                     q_real=q_act, qd_real=qd_act, tau_med=tau_med_k,
                     pie_ref={l: log['pie_ref'][l][-1] for l in legs}, pie_mundo=pie_w,
                     p_des={l: plan.p_des[l][kp_] for l in legs},
                     z_perfil={l: plan.z_perfil[l][kp_] for l in legs},
                     Fz_des={l: plan.Fz_des[l][kp_] for l in legs},
                     apoyo={l: float(l in apoyo) for l in legs}))

        if k % (TRAZA_CADA * escala_paso) == 0:
            for l in legs:
                trazas[l].agregar(pie_a_mundo(self_node,
                    cinematica_directa(*q_act[l], left='left' in l), l))
            traza_com.agregar(a_suelo(com, 0.008))
        if GRAFICO_EN_VIVO and k % (LIVE_CADA * escala_paso) == 0:
            actualizar_figura_caminar(ax3d, lineas3d, log['com_ref'],
                                      {l: log['pie_ref'][l] for l in legs}, L_ref, lim=lim)
            fig3d.canvas.draw_idle(); plt.pause(PAUSA_GRAFICO)

        if k % int(5.0 / dt) == 0:
            e_max = max(np.max(np.abs(q_d[l] - q_act[l])) for l in legs)
            tau_med_list = [spot.legs[l].get_torque_feedback() for l in legs]
            tau_med_max = max((np.nanmax(np.abs(tm)) for tm in tau_med_list
                               if np.isfinite(tm).any()), default=0.0)
            tau_cmd_max = max(np.max(np.abs(tau_cmd[l])) for l in legs)
            extra_txt = ""
            if ruta is not None:
                kk = min(k, len(ruta['x']) - 1)
                extra_txt = (f" pos=({com_r[0]:+.2f},{com_r[1]:+.2f}) plan=({ruta['x'][kk]:+.2f},{ruta['y'][kk]:+.2f}) "
                             f"ψ={math.degrees(psi):+5.1f}°")
            print(f"  t={t:5.1f}s avance={com_r[0]:.2f} m  |e_q|max={math.degrees(e_max):5.2f}°  "
                  f"|τ_cmd|max={tau_cmd_max:5.1f}  |τ_med|max={tau_med_max:5.1f} N·m  "
                  f"margen={margen*1000:+5.0f} mm  roll={math.degrees(roll):+4.1f} pitch={math.degrees(pitch):+4.1f}"
                  + extra_txt)

        if robot.step(TIME_STEP) == -1:
            break

    ir_a_home(robot, spot, q_nom, dt)

    #  GRABACIÓN PARA REPETIR (se guarda antes de graficar, por si un gráfico falla) 
    if rec is not None and rec.n_pasos >= 2:
        extra_rec = {'plan_t': plan.t}
        for l in legs:
            k_ = LEG_KEY[l]
            for nombre in ('p_des', 'z_perfil', 'q_des', 'qd_des', 'qdd_des', 'tau_ff', 'Fz_des'):
                extra_rec[f'plan_{nombre}_{k_}'] = getattr(plan, nombre)[l]
        if ruta is not None:
            for nombre, a in _numericos(ruta).items(): extra_rec['ruta_' + nombre] = a
            for nombre, a in _numericos(ruta0).items(): extra_rec['ruta0_' + nombre] = a
        rec.meta.update(
            dt=dt, time_step_ms=TIME_STEP, perfil=perfil, etiqueta=etiqueta, sufijo=sufijo,
            creado=datetime.now().isoformat(timespec='seconds'), script=os.path.basename(__file__),
            argv=sys.argv[1:], objetivo=objetivo, multi=multi, replans=replans,
            usar_torque_feedback=bool(USAR_TORQUE_FEEDBACK), tau_max_motor=tau_max_motor,
            n_warmup=N_WARMUP_TORQUE, duracion_plan=duracion, v_diseno=v_res,
            config={n_: globals()[n_] for n_ in _CONFIG_GRABADA if n_ in globals()})
        try:
            archivo_rep = rec.guardar(CARPETA_GRABACIONES, sufijo, extra_rec)
            print(f"\n[REPETICIÓN] grabación guardada: {archivo_rep}  "
                  f"({os.path.getsize(archivo_rep) / 1e6:.1f} MB, {rec.n_pasos} pasos)\n"
                  f"  Para reproducirla: MODO = MODO_REPETIR  (o argumento: Repetir \"{archivo_rep}\")")
        except Exception as e_:
            print(f"[REPETICIÓN] ERROR al guardar la grabación: {e_}")

    #  RESULTADOS 
    if len(log['t']) < 2: return
    t = np.array(log['t']); com_ref = np.array(log['com_ref']); e_lat = com_ref[:, 1]
    print(f"\n RESULTADOS ({etiqueta} -- par puro) ")
    print(f"Avance total: {com_ref[-1, 0] - com_ref[0, 0]:.3f} m")
    ruta_plot = None
    if ruta is not None:
        ruta_plot = dict(ruta)                      # S, ω, t = comandos realmente ejecutados
        ruta_plot.update(x=ruta0['x'], y=ruta0['y'], psi=ruta0['psi'], dist=ruta0['dist'],
                         t_plan=ruta0['t'],         # x, y, ψ, dist = plan inicial en lazo abierto
                         replans=np.array([[r['t'], r['est'][0], r['est'][1]] for r in replans]).reshape(-1, 3))
    if ruta is None and v_res is not None:
        av_ = com_ref[-1, 0] - com_ref[0, 0]
        print(f"Velocidad media medida={av_/t[-1]:.3f} m/s (objetivo de diseño {v_res:.3f} m/s)"
              + (f" | distancia objetivo {D_res:.2f} m en {T_res:.1f} s -> recorrida {av_:.2f} m" if D_res else ""))
    if ruta is None:
        print(f"Lateral CoG: RMS={np.sqrt(np.mean(e_lat**2))*1000:.1f} mm  "
              f"max={np.max(np.abs(e_lat))*1000:.1f} mm")
    else:
        e_fin = float(np.hypot(*(com_ref[-1, :2] - obj_rel)))
        n = min(len(t), len(ruta_plot['t_plan']))
        e_ruta = np.hypot(com_ref[:n, 0] - ruta_plot['x'][:n], com_ref[:n, 1] - ruta_plot['y'][:n])
        print(f"Destino=({obj_rel[0]:+.2f},{obj_rel[1]:+.2f}) m | final=({com_ref[-1,0]:+.3f},{com_ref[-1,1]:+.3f}) m "
              f"-> error al destino = {e_fin*100:.1f} cm (tolerancia {OBJETIVO_TOL*100:.0f} cm)")
        nW_ = max(1, int(round(T_CICLO / dt)))
        k_ = np.ones(nW_) / nW_
        prom = np.stack([np.convolve(np.pad(com_ref[:, j], (nW_ // 2, nW_ - 1 - nW_ // 2), mode='edge'), k_, mode='valid')
                         for j in (0, 1)], axis=1)
        ref_xy = np.stack([ruta0['x'], ruta0['y']], axis=1)
        ct = np.array([np.min(np.hypot(ref_xy[:, 0] - p[0], ref_xy[:, 1] - p[1])) for p in prom])
        osc = np.hypot(*(com_ref[:, :2] - prom).T)
        ruta_plot['prom'] = prom
        cogp = cog_planeado(plan)
        nP = min(len(cogp), len(com_ref))
        kP = np.ones(nW_) / nW_
        promP = np.stack([np.convolve(np.pad(cogp[:, j], (nW_ // 2, nW_ - 1 - nW_ // 2), mode='edge'), kP, mode='valid')
                          for j in (0, 1)], axis=1)
        osc_p = np.hypot(*(cogp - promP).T)
        ruta_plot['cog_plan'] = cogp
        ini_ = int(1.5 * nW_)                       # sin el arranque
        print(f"Oscilación RMS del CoG (sin arranque): planeada={np.sqrt(np.mean(osc_p[ini_:]**2))*1000:.0f} mm | "
              f"medida={np.sqrt(np.mean(osc[ini_:]**2))*1000:.0f} mm   (el exceso sobre lo planeado es lo que un control puede corregir)")
        d_prom = np.hypot(prom[:, 0] - obj_rel[0], prom[:, 1] - obj_rel[1])
        idx_ar = np.where(d_prom <= 1.5 * OBJETIVO_TOL)[0]
        if idx_ar.size:
            msg = f"Llegada real (CoG promedio a <{1.5*OBJETIVO_TOL*100:.0f} cm del destino): t={t[idx_ar[0]]:.1f} s"
            if ruta.get('t_obj') is not None:
                msg += f"  | objetivo {ruta['t_obj']:.1f} s  (diferencia {t[idx_ar[0]] - ruta['t_obj']:+.1f} s)"
            print(msg)
        if len(pts_rel) > 1:
            for j_, p_ in enumerate(pts_rel):
                dj = np.hypot(prom[:, 0] - p_[0], prom[:, 1] - p_[1]); kj = int(np.argmin(dj))
                print(f"  Punto {j_+1} ({p_[0]:+.2f},{p_[1]:+.2f}): el CoG promedio pasó a {dj[kj]*100:.1f} cm en t={t[kj]:.1f} s")
        mrr = np.array(log['margen_real'], float); mrr = mrr[np.isfinite(mrr)]
        if mrr.size:
            print(f"Margen de estabilidad REAL: mín={np.min(mrr)*1000:.1f} mm  p5={np.percentile(mrr,5)*1000:.1f} mm  "
                  f"| escala de balanceo final k={ruta['sway_k'][-1]:.2f}")
        print(f"Camino promedio (1 ciclo) vs ruta de referencia: RMS={np.sqrt(np.mean(ct**2))*1000:.0f} mm "
              f"max={np.max(ct)*1000:.0f} mm | oscilación del CoG alrededor del camino promedio: "
              f"RMS={np.sqrt(np.mean(osc**2))*1000:.0f} mm  max={np.max(osc)*1000:.0f} mm")
        print(f"Desviación real vs plan inicial (lazo abierto): RMS={np.sqrt(np.mean(e_ruta**2))*1000:.0f} mm "
              f"max={np.max(e_ruta)*1000:.0f} mm")
    mm = np.array(log['margen']); mm = mm[np.isfinite(mm)]
    if mm.size:
        print(f"Margen estabilidad mín: {np.min(mm)*1000:.0f} mm")
    for l in legs:
        tau = np.array(log['tau_med'][l])
        if np.isfinite(tau).any():
            pico = np.nanmax(np.abs(tau), axis=0)
            sat  = np.nanmean(np.abs(tau) >= 0.98 * tau_max_motor) * 100
        else:
            pico = np.array([np.nan]*3); sat = float('nan')
        err_q   = np.array(log['q_real'][l]) - np.array(log['q_des'][l])
        rms_q   = np.sqrt(np.mean(err_q**2, axis=0))
        err_tau = np.array(log['tau_cmd'][l]) - np.array(log['tau_med'][l])
        rms_tau = np.sqrt(np.nanmean(err_tau**2, axis=0))
        print(f"  {LEG_KEY[l]}: |τ_med|pico=({pico[0]:.2f},{pico[1]:.2f},{pico[2]:.2f}) N·m  "
              f"saturado={sat:4.1f}%  "
              f"rms(q_err)={np.degrees(rms_q[0]):.2f}/{np.degrees(rms_q[1]):.2f}/{np.degrees(rms_q[2]):.2f}°  "
              f"rms(τ_cmd−τ_med)={rms_tau[0]:.2f}/{rms_tau[1]:.2f}/{rms_tau[2]:.2f} N·m")

    ctrl.resumen()

    # - gráficos -
    fig = plt.figure(figsize=(9, 7), num='Trayectoria 3D')
    ax3d2 = fig.add_subplot(1, 1, 1, projection='3d')
    if obj_rel is None:
        ax3d2.plot([0, L_ref], [0, 0], [0, 0], 'r--', label='ideal')
        titulo = f'Caminar por par 3D ({perfil}) | RMS lateral = {np.sqrt(np.mean(e_lat**2))*1000:.1f} mm'
    else:
        pp_ = np.vstack([[0.0, 0.0], pts_rel])
        ax3d2.plot(pp_[:, 0], pp_[:, 1], np.zeros(len(pp_)), 'r--', label='puntos' if multi else 'línea al destino')
        ax3d2.scatter(pts_rel[:, 0], pts_rel[:, 1], np.zeros(len(pts_rel)), color='r', marker='x', s=60)
        titulo = f"{'Recorrido de puntos' if multi else 'Ir a punto'} 3D ({perfil}) | error final = {e_fin*100:.1f} cm"
    for l in legs:
        pr = np.array(log['pie_ref'][l])
        ax3d2.plot(pr[:, 0], pr[:, 1], pr[:, 2], color=COLORES[l], lw=1, label=LEG_KEY[l])
    ax3d2.plot(com_ref[:, 0], com_ref[:, 1], com_ref[:, 2], 'k-', lw=2, label='CoG')
    ax3d2.legend(fontsize=7, ncol=3)
    ax3d2.set_title(titulo)
    ax3d2.set_xlabel('x'); ax3d2.set_ylabel('y'); ax3d2.set_zlabel('z')

    graficar_por_joint(ctrl, log, legs, tau_max_motor, sufijo=sufijo)
    graficar_histogramas(ctrl, legs, sufijo=sufijo)
    graficar_velocidad(log, legs, prefijo=f'spot_velocidad{sufijo}')
    if ruta is not None:
        graficar_ruta_xy(log, ruta_plot, legs, sufijo=('_puntos' if multi else ''))

    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_SALIDA, prefijo + '.png'), dpi=150)

    extra = {'t': t, 'com_ref': com_ref, 'dt': dt, 'tau_max_motor': tau_max_motor,
             'psi': np.array(log['psi']), 'roll': np.array(log['roll']), 'pitch': np.array(log['pitch'])}
    if ruta is not None:
        for kk in ('S', 'omega', 'x', 'y', 'psi', 'dist'):
            extra[f'ruta_{kk}'] = ruta_plot[kk]
        extra['replans'] = ruta_plot['replans']
        extra['sway_k'] = ruta['sway_k']
        extra['margen_real'] = np.array(log['margen_real'], float)
        extra['cog_plan'] = ruta_plot['cog_plan']
        extra['objetivo'] = obj_rel
        extra['puntos'] = pts_rel
    for l in legs:
        k_ = LEG_KEY[l]
        extra[f'q_des_{k_}']  = np.array(log['q_des'][l])
        extra[f'q_real_{k_}'] = np.array(log['q_real'][l])
        extra[f'qd_des_{k_}'] = np.array(log['qd_des'][l])
        extra[f'qd_real_{k_}']= np.array(log['qd_real'][l])
        extra[f'tau_ff_{k_}'] = np.array(log['tau_ff'][l])
        extra[f'tau_cmd_{k_}']= np.array(log['tau_cmd'][l])
        extra[f'tau_med_{k_}']= np.array(log['tau_med'][l])
        extra[f'pie_ref_{k_}']= np.array(log['pie_ref'][l])
        extra[f'err_q_{k_}']  = ctrl.historial(l, 'q')
        extra[f'err_qd_{k_}'] = ctrl.historial(l, 'qd')
        extra[f'err_tau_{k_}']= ctrl.historial(l, 'tau')
    np.savez(os.path.join(CARPETA_SALIDA, prefijo + '.npz'), **extra)

    plan_dict = {'t': plan.t}
    for l in legs:
        k_ = LEG_KEY[l]
        plan_dict[f'p_des_{k_}']   = plan.p_des[l]
        plan_dict[f'z_perfil_{k_}']= plan.z_perfil[l]
        plan_dict[f'q_des_{k_}']   = plan.q_des[l]
        plan_dict[f'qd_des_{k_}']  = plan.qd_des[l]
        plan_dict[f'qdd_des_{k_}'] = plan.qdd_des[l]
        plan_dict[f'tau_ff_{k_}']  = plan.tau_ff[l]
        plan_dict[f'Fz_des_{k_}']  = plan.Fz_des[l]
    np.savez(os.path.join(CARPETA_SALIDA, 'spot_caminar_plan' + sufijo + '.npz'), **plan_dict)

    plt.ioff()
    if MOSTRAR_AL_FINAL: plt.show()


#  REPETICIÓN: GRABACIÓN COMPLETA Y REPRODUCCIÓN SIN CÁLCULOS
#
#  Durante una corrida dinámica (cualquier modo "Caminar dinámico ...", "Ir a punto ...",
#  "Recorrer puntos ...") la clase Grabadora guarda, paso a paso, TODO lo que se mandó y se midió.
#  El archivo resultante (spot_repeticion_*.npz) es autosuficiente: con él, main_repeticion() vuelve a
#  ejecutar la corrida sin planificar, sin cinemática inversa, sin dinámica y sin replanificar.
#  Solo lee las referencias ya calculadas (q_des, qd_des, tau_ff) y, en el modo 'par', mantiene el mismo
#  PD de la corrida original: reaplicar los pares sin realimentación NO funciona (marcha inestable en lazo abierto).
#
#  Contenido del archivo (np.load):
#    meta_json              : JSON con configuración, parámetros, pose inicial, replanificaciones, etc.
#    pre_*                  : fase de levantarse + asentarse (control por posición), un valor por paso
#        pre_cmd (n,)            1 = se mandó posición ese paso, 0 = solo se esperó
#        pre_q_cmd_<P> (n,3)     objetivo articular mandado          (NaN si pre_cmd = 0)
#        pre_vel_<P>   (n,3)     velocidad mandada a cada motor      (NaN si pre_cmd = 0)
#        pre_q_real_<P> (n,3)    ángulos medidos al inicio del paso
#        pre_pos (n,3), pre_R (n,3,3), pre_t : pose del cuerpo en el mundo y tiempo de simulación
#    fase por par (un valor por paso, <P> = FL/FR/RL/RR):
#        t, t_sim, solo_ff       tiempo de la corrida, tiempo de Webots, paso solo con τ_ff (warmup)
#        tau_cmd_<P> (N,3)       PAR APLICADO a los motores (ya saturado)  <- es lo que se reproduce
#        tau_ff_<P>, q_des_<P>, qd_des_<P>, qdd_des_<P>   consignas del plan usadas en ese paso
#        q_real_<P>, qd_real_<P>, tau_med_<P>             estado medido (ángulos, velocidades, par)
#        pie_ref_<P>, pie_mundo_<P>, p_des_<P>            pie real (marco ref. / mundo) y objetivo cartesiano
#        z_perfil_<P>, Fz_des_<P>, apoyo_<P>              perfil de elevación, fuerza de apoyo, 1 = en apoyo
#        pos (N,3), R (N,3,3), vel_cuerpo (N,6)           pose y velocidad del cuerpo en el mundo
#        com_mundo, com_ref, psi, roll, pitch, margen, margen_real
#        consigna_S, consigna_omega, consigna_rampa, consigna_sway_k, consigna_x, consigna_y, consigna_psi
#                                consigna de ruta vigente en ese paso (NaN si no hay ruta: modos de línea recta)
#    plan_*  : plan final completo (p_des, q_des, qd_des, qdd_des, tau_ff, Fz_des, z_perfil por pata)
#    ruta_*, ruta0_* : ruta ejecutada (tras replanificar) y plan inicial en lazo abierto
FORMATO_GRABACION = 1

_CONFIG_GRABADA = [
    'TIME_STEP', 'ALTURA_CUERPO', 'DX_NOMINAL', 'LARGO_PASO', 'ALTURA_PASO', 'T_CICLO', 'DUTY', 'FASE_PATA',
    'PERFIL_ELEVACION', 'ALTURA_MIN_AIRE', 'MARGEN_ESTABILIDAD', 'SWAY_MAX', 'SWAY_EXTRA', 'T_LEVANTAR',
    'T_ASENTAR', 'T_CAMINATA', 'CICLOS_RAMPA', 'Y_LIM_GIRO', 'VELOCIDAD_AJUSTADA', 'KP_TORQUE_DIN',
    'KD_TORQUE_DIN', 'TAU_CMD_MAX_DIN', 'ALPHA_QD_FILTRO', 'N_WARMUP_TORQUE', 'USAR_TORQUE_FEEDBACK',
    'TAU_MAX_DEFECTO', 'OBJETIVO_XY', 'OBJETIVO_MARCO', 'PERFIL_IR_A_PUNTO', 'OBJETIVO_TOL', 'PUNTOS_XY',
    'LIMITAR_RADIO_GIRO', 'PUNTOS_PARAR', 'PUNTOS_RADIO_PASO', 'PAUSA_PUNTOS', 'VELOCIDAD_OBJETIVO',
    'TIEMPO_OBJETIVO', 'DISTANCIA_RECTA', 'S_CAP', 'V_MIN', 'V_MAX', 'REPLAN_ACTIVO', 'REPLAN_CADA_CICLOS',
    'SEGUIR_RUTA', 'LOOKAHEAD', 'SWAY_ADAPTATIVO', 'SWAY_K0', 'SWAY_K_MIN', 'SWAY_K_MAX', 'MARGEN_REAL_OBJ',
    'ETA_PRIOR_AVANCE', 'ETA_PRIOR_GIRO', 'MASA_ROBOT', 'G', 'TRAZA_CADA', 'PERFILES_MARCHA',
]


def _a_json(x):
    """Convierte arrays/escalares numpy, tuplas y NaN a algo que json pueda escribir."""
    if isinstance(x, dict):             return {str(k): _a_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):    return [_a_json(v) for v in x]
    if isinstance(x, np.ndarray):       return _a_json(x.tolist())
    if isinstance(x, np.generic):       return _a_json(x.item())
    if isinstance(x, float):            return x if math.isfinite(x) else None
    if isinstance(x, (bool, int, str)) or x is None: return x
    return str(x)


def _numericos(d):
    """De un dict (p. ej. la ruta) se queda solo con lo que sea array numérico no vacío."""
    out = {}
    for nombre, v in d.items():
        try:
            a = np.asarray(v, dtype=float)
        except (TypeError, ValueError):
            continue
        if a.ndim >= 1 and a.size > 0:
            out[nombre] = a
    return out


def _valor_ruta(ruta, nombre, k):
    """Valor de la consigna de ruta en la muestra k (NaN si no hay ruta o no existe ese campo)."""
    if ruta is None or nombre not in ruta:
        return float('nan')
    a = ruta[nombre]
    try:
        return float(a[min(k, len(a) - 1)])
    except (TypeError, ValueError, IndexError):
        return float('nan')


def _vel_cuerpo(self_node):
    try:
        return np.array(self_node.getVelocity(), float)
    except Exception:
        return np.full(6, np.nan)


def _q_pata(spot, l):
    v = spot.legs[l].get_sensor_values()
    return np.array([v.get('abduction', 0.0), v.get('rotation', 0.0), v.get('elbow', 0.0)])


def R_a_eje_angulo(R):
    """Matriz de rotación 3x3 -> [x, y, z, ángulo] (formato del campo 'rotation' de Webots)."""
    R = np.asarray(R, float)
    ang = math.acos(float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    if ang < 1e-9:
        return [0.0, 0.0, 1.0, 0.0]
    if math.pi - ang < 1e-6:                      # ~180°: el eje sale de la diagonal (R = 2aaᵀ − I)
        a = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        i = int(np.argmax(a))
        for j in range(3):
            if j != i:
                a[j] = math.copysign(a[j], R[i, j] + R[j, i])
        a /= np.linalg.norm(a)
        return [float(a[0]), float(a[1]), float(a[2]), math.pi]
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(ang))
    ax /= np.linalg.norm(ax)
    return [float(ax[0]), float(ax[1]), float(ax[2]), float(ang)]


class Grabadora:
    """Acumula en memoria todo lo ejecutado y lo escribe en un único .npz comprimido."""
    def __init__(self, legs):
        self.legs = list(legs)
        self.meta = {}
        self._pre = {}
        self._pas = {}

    def _reg(self, destino, escalares, patas):
        for nombre, v in escalares.items():
            destino.setdefault(nombre, []).append(np.array(v, dtype=float))     # np.array copia
        for nombre, d in patas.items():
            for l in self.legs:
                destino.setdefault(f"{nombre}_{LEG_KEY[l]}", []).append(np.array(d[l], dtype=float))

    def pre(self, escalares, patas):
        """Un paso de la fase de levantarse / asentarse."""
        self._reg(self._pre, escalares, patas)

    def paso(self, escalares, patas):
        """Un paso de la fase por par."""
        self._reg(self._pas, escalares, patas)

    @property
    def n_pre(self):
        return len(self._pre.get('pre_cmd', []))

    @property
    def n_pasos(self):
        return len(self._pas.get('t', []))

    def guardar(self, carpeta, sufijo='', extra=None):
        arrays = {}
        for nombre, lista in self._pre.items():
            arrays[nombre if nombre.startswith('pre_') else 'pre_' + nombre] = np.stack(lista)
        for nombre, lista in self._pas.items():
            arrays[nombre] = np.stack(lista)
        for nombre, a in (extra or {}).items():
            if nombre in arrays:
                raise KeyError(f"nombre repetido en la grabación: '{nombre}'")
            arrays[nombre] = np.asarray(a)
        meta = dict(self.meta)
        meta.update(formato=FORMATO_GRABACION, legs=self.legs, n_pre=self.n_pre, n_pasos=self.n_pasos,
                    claves=sorted(arrays.keys()))
        arrays['meta_json'] = np.array(json.dumps(_a_json(meta)))
        os.makedirs(carpeta, exist_ok=True)
        marca = datetime.now().strftime('%Y%m%d_%H%M%S')
        ruta = os.path.join(carpeta, f"spot_repeticion{sufijo}_{marca}.npz")
        tmp = ruta[:-4] + '.tmp.npz'
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, ruta)
        return ruta


def cargar_grabacion(ruta):
    """Devuelve (meta, datos): 'meta' dict de la configuración, 'datos' dict de arrays."""
    with np.load(ruta, allow_pickle=False) as d:
        datos = {k: d[k] for k in d.files}
    meta = json.loads(datos.pop('meta_json').item())
    if meta.get('formato', 0) > FORMATO_GRABACION:
        print(f"[REPETICIÓN] AVISO: el archivo es de un formato más nuevo ({meta['formato']}) que este script.")
    return meta, datos


def _resolver_archivo_repeticion(archivo):
    if archivo:
        archivo = os.path.expanduser(str(archivo).strip().strip('"'))
        for cand in (archivo, os.path.join(CARPETA_GRABACIONES, archivo)):
            if os.path.isfile(cand):
                return cand
        raise FileNotFoundError(f"no existe la grabación '{archivo}'")
    cands = [c for c in glob.glob(os.path.join(CARPETA_GRABACIONES, 'spot_repeticion*.npz'))
             if not c.endswith('.tmp.npz')]
    if not cands:
        raise FileNotFoundError(f"no hay grabaciones spot_repeticion*.npz en {CARPETA_GRABACIONES}")
    return max(cands, key=os.path.getmtime)


def _trazas_repeticion(robot, meta, D, legs, n_max):
    """Trazas de Webots (prefijo WREP_) a partir de lo grabado. None si REPLAY_TRAZAS = False."""
    if not REPLAY_TRAZAS:
        return None
    up = np.array(meta['up'], float); h_suelo = float(meta['h_suelo'])
    def a_suelo(p, extra=0.0): return p - (float(p @ up) - h_suelo - extra) * up
    trazas = {l: TrazaWebots(robot, f"WREP_{LEG_KEY[l]}", COLORES_RGB[l], D[f'pie_mundo_{LEG_KEY[l]}'][0], n_max)
              for l in legs}
    traza_com = TrazaWebots(robot, "WREP_COM", (1, 1, 0), a_suelo(D['com_mundo'][0], 0.008), n_max)
    pts = meta.get('pts_rel')
    p_ref0 = np.array(meta['p_ref0'], float)
    d_ref, lat = np.array(meta['marco_d'], float), np.array(meta['marco_lat'], float)
    traza_ref = TrazaWebots(robot, "WREP_REF", (1, 1, 1), p_ref0, 1 if not pts else len(pts))
    if not pts:
        traza_ref.agregar(p_ref0 + d_ref * float(meta['L_ref']))
    else:
        for p_ in pts:
            traza_ref.agregar(p_ref0 + d_ref * p_[0] + lat * p_[1])
    return dict(trazas=trazas, com=traza_com, a_suelo=a_suelo)


def _agregar_trazas(tr, D, legs, j):
    for l in legs:
        tr['trazas'][l].agregar(D[f'pie_mundo_{LEG_KEY[l]}'][j])
    tr['com'].agregar(tr['a_suelo'](D['com_mundo'][j], 0.008))


def _restaurar_pose(self_node, pos, R):
    f_t, f_r = self_node.getField('translation'), self_node.getField('rotation')
    if f_t is None or f_r is None:
        print("  AVISO: el nodo del robot no expone translation/rotation; no se puede restaurar la pose.")
        return
    f_t.setSFVec3f([float(v) for v in pos])
    f_r.setSFRotation(R_a_eje_angulo(R))
    self_node.resetPhysics()


def main_repeticion(archivo=None):
    """Reproduce una grabación en tiempo real, sin planificar, sin cinemática inversa y sin dinámica."""
    global TIME_STEP
    try:
        archivo = _resolver_archivo_repeticion(archivo)
    except FileNotFoundError as e:
        print(f"[REPETICIÓN] ERROR: {e}")
        return
    meta, D = cargar_grabacion(archivo)
    legs = list(meta['legs'])
    modo_rep = str(REPLAY_MODO).lower().strip()
    if modo_rep == 'visual':
        print("[REPETICIÓN] El modo 'visual' (teletransporte) fue retirado; se usa 'posicion'.")
        modo_rep = 'posicion'
    if modo_rep not in ('par', 'par_abierto', 'posicion'):
        print(f"[REPETICIÓN] REPLAY_MODO '{REPLAY_MODO}' no válido; se usa 'par'.")
        modo_rep = 'par'

    robot = Supervisor()
    TIME_STEP = max(1, int(round(robot.getBasicTimeStep())))
    dt = TIME_STEP / 1000.0
    dt_rec = float(meta['dt'])
    mismo_dt = abs(dt - dt_rec) < 1e-9
    spot = SpotRobot(robot); self_node = robot.getSelf()
    if set(legs) != set(spot.leg_names):
        print(f"[REPETICIÓN] ERROR: las patas de la grabación {legs} no coinciden con las del robot.")
        return
    n_pre, N = int(meta['n_pre']), int(meta['n_pasos'])
    if N < 2:
        print("[REPETICIÓN] ERROR: la grabación no tiene pasos de ejecución.")
        return
    Nk = N if mismo_dt else int(round(N * dt_rec / dt))
    print(f"[MODO REPETICIÓN] {os.path.basename(archivo)}  (REPLAY_MODO='{modo_rep}')\n"
          f"  grabada: {meta.get('creado', '?')} | {meta.get('etiqueta', '?')} | "
          f"{N * dt_rec:.1f} s de marcha + {n_pre * dt_rec:.1f} s de preparación | dt grabado={dt_rec * 1000:.1f} ms")
    if not mismo_dt:
        print(f"  AVISO: basicTimeStep actual ({dt * 1000:.1f} ms) != grabado ({dt_rec * 1000:.1f} ms). "
              f"Las referencias se interpolan por tiempo; la repetición no será idéntica.")
        if modo_rep == 'par_abierto':
            print("  'par_abierto' exige el mismo basicTimeStep -> se usa 'par'.")
            modo_rep = 'par'
    if n_pre > 0 and not mismo_dt:
        print("  AVISO: la fase de levantarse se repite paso a paso, así que durará distinto con otro basicTimeStep.")
    if REPLAY_TIEMPO_REAL:
        try:
            robot.simulationSetMode(Supervisor.SIMULATION_MODE_REAL_TIME)
            #print("123")
        except Exception as e:
            print(f"  AVISO: no se pudo fijar el modo tiempo real ({e}); ajusta la velocidad en Webots.")

    robot.step(TIME_STEP)                      # igual que la corrida original (los sensores empiezan a medir)
    pos_i, R_i, _ = leer_estado(self_node)
    pose_g = meta.get('pose_ini')
    if pose_g is not None:
        d_pos = float(np.linalg.norm(pos_i - np.array(pose_g['pos'])))
        d_rot = float(np.abs(R_i - np.array(pose_g['R'])).max())
        if d_pos > 1e-3 or d_rot > 1e-3:
            print(f"  La pose inicial difiere de la grabada (Δpos={d_pos * 1000:.1f} mm, ΔR={d_rot:.3f}).")
            if REPLAY_RESTAURAR_POSE:
                _restaurar_pose(self_node, pose_g['pos'], pose_g['R'])
                print("pose restaurada")
        q_g = meta.get('q_ini')
        if q_g:
            d_q = max(float(np.abs(_q_pata(spot, l) - np.array(q_g[l])).max()) for l in legs)
            if d_q > 1e-3:
                print(f"  AVISO: los ángulos iniciales difieren de los grabados (máx {math.degrees(d_q):.2f}°).")

    # levantarse + asentarse: exactamente los mismos comandos de posición grabados
    for i in range(n_pre):
        if D['pre_cmd'][i] > 0.5:
            for l in legs:
                kk = LEG_KEY[l]
                spot.set_leg(l, *D[f'pre_q_cmd_{kk}'][i], velocity=D[f'pre_vel_{kk}'][i])
        if robot.step(TIME_STEP) == -1:
            return

    # referencias grabadas, (N, 4, 3): solo se leen, no se calcula nada
    def apilar(nombre): return np.stack([D[f'{nombre}_{LEG_KEY[l]}'] for l in legs], axis=1)
    q_des_a, qd_des_a, tau_ff_a = apilar('q_des'), apilar('qd_des'), apilar('tau_ff')
    tau_cmd_a, q_rec = apilar('tau_cmd'), apilar('q_real')
    pos_rec = D['pos']
    cfg = meta.get('config', {})
    kp = float(cfg.get('KP_TORQUE_DIN', KP_TORQUE_DIN)); kd = float(cfg.get('KD_TORQUE_DIN', KD_TORQUE_DIN))
    tau_lim = float(cfg.get('TAU_CMD_MAX_DIN', TAU_CMD_MAX_DIN)); alpha = float(cfg.get('ALPHA_QD_FILTRO', ALPHA_QD_FILTRO))
    n_warm = int(meta.get('n_warmup', N_WARMUP_TORQUE))

    def indice(k):
        """(i, a): muestra grabada anterior y fracción hacia la siguiente. Con el mismo dt es exacto (a = 0)."""
        if mismo_dt:
            return min(k, N - 1), 0.0
        x = min(k * dt / dt_rec, N - 1.0)
        i = min(int(x), N - 2)
        return i, x - i
    def ref(A, i, a): return A[i] if a == 0.0 else (1 - a) * A[i] + a * A[i + 1]

    torque = modo_rep in ('par', 'par_abierto')
    if torque:
        print("\n[CAMBIO A CONTROL POR PAR]  (repetición)  setPosition(inf) + setVelocity(max) + setTorque(τ)")
        for l in legs:
            spot.legs[l].enable_torque_mode()
        if meta.get('usar_torque_feedback', USAR_TORQUE_FEEDBACK):
            for l in legs:
                spot.legs[l].habilitar_torque_feedback()
    descr = {'par': f"PD con las referencias grabadas (Kp={kp:g}, Kd={kd:g}; sin planificador ni dinámica)",
             'par_abierto': "pares grabados en lazo abierto",
             'posicion': "control por posición hacia los q_des grabados (sin cálculos)"}[modo_rep]
    print(f"[REPETICIÓN] {Nk * dt:.1f} s | {descr}")

    escala_paso = max(1, int(round(32.0 / TIME_STEP)))
    paso_traza = TRAZA_CADA * escala_paso
    tr = _trazas_repeticion(robot, meta, D, legs, Nk // paso_traza + 20)

    dev_q, dev_pos = [], []
    q_prev = None; qd_f = np.zeros((len(legs), 3)); cada5 = max(1, int(5.0 / dt))
    for k in range(Nk):
        i, a = indice(k)
        q_m = np.stack([_q_pata(spot, l) for l in legs])
        j = min(i + (1 if a >= 0.5 else 0), N - 1)                 # muestra grabada más cercana (solo para verificar)
        if REPLAY_VERIFICAR:
            dev_q.append(float(np.abs(q_m - q_rec[j]).max()))
            dev_pos.append(float(np.linalg.norm(np.array(self_node.getPosition(), float) - pos_rec[j])))
        if modo_rep == 'par_abierto':
            tau = tau_cmd_a[k]
        elif modo_rep == 'par':
            qd_raw = np.zeros_like(q_m) if q_prev is None else (q_m - q_prev) / dt
            qd_f = (1 - alpha) * qd_f + alpha * qd_raw             # mismo filtro que ControladorTorque.leer_qd
            q_prev = q_m
            tff = ref(tau_ff_a, i, a)
            if k < n_warm:
                tau = tff
            else:
                tau = tff + kp * (ref(q_des_a, i, a) - q_m) + kd * (ref(qd_des_a, i, a) - qd_f)
            tau = np.clip(tau, -tau_lim, tau_lim)
        if torque:
            for n_, l in enumerate(legs):
                spot.legs[l].set_torques({'abduction': float(tau[n_, 0]), 'rotation': float(tau[n_, 1]),
                                          'elbow': float(tau[n_, 2])})
        else:
            q_t = ref(q_des_a, i, a)
            for n_, l in enumerate(legs):
                spot.set_leg(l, *q_t[n_], velocity=velocidad_ajustada(q_t[n_], q_m[n_], dt, spot.legs[l].max_velocity))
        if tr is not None and k % paso_traza == 0:
            _agregar_trazas(tr, D, legs, j)
        if k % cada5 == 0:
            txt = (f"  |Δq|máx={math.degrees(dev_q[-1]):6.2f}°  Δpos={dev_pos[-1] * 1000:7.1f} mm" if REPLAY_VERIFICAR else "")
            tx2 = f"  |τ|máx={np.abs(tau).max():5.1f} N·m" if torque else ""
            print(f"  t={k * dt:5.1f}s ({100.0 * k / Nk:3.0f} %){tx2}{txt}")
        if robot.step(TIME_STEP) == -1:
            return
    print("[REPETICIÓN] terminada.")
    if meta.get('q_nom'):
        ir_a_home(robot, spot, {l: np.array(meta['q_nom'][l], float) for l in legs}, dt)
    if dev_q:
        dq, dp = np.array(dev_q), np.array(dev_pos)
        print(f"  Diferencia vs. corrida original: |Δq| medio={math.degrees(dq.mean()):.3f}° máx={math.degrees(dq.max()):.3f}° | "
              f"Δpos medio={dp.mean() * 1000:.1f} mm máx={dp.max() * 1000:.1f} mm (final {dp[-1] * 1000:.1f} mm)")


#  MAIN
def main():
    global OBJETIVO_XY, TIEMPO_OBJETIVO, DISTANCIA_RECTA, PUNTOS_XY, ARCHIVO_REPETICION
    modo = normalizar_modo(MODO)
    if modo == 'REPETIR':
        partes = str(MODO).split(None, 1)
        if len(partes) > 1: ARCHIVO_REPETICION = partes[1].strip().strip('"')
        main_repeticion(ARCHIVO_REPETICION)
        return
    if modo == 'DIN_PUNTO':
        if len(_NUMS) >= 2: OBJETIVO_XY = (_NUMS[0], _NUMS[1])
        if len(_NUMS) >= 3: TIEMPO_OBJETIVO = _NUMS[2]
    elif modo == 'DIN_PUNTOS':        # x1 y1 x2 y2 ... [tiempo]   (un número sobrante = tiempo)
        n_ = list(_NUMS)
        if len(n_) % 2 == 1: TIEMPO_OBJETIVO = n_.pop()
        if len(n_) >= 2: PUNTOS_XY = [(n_[j], n_[j + 1]) for j in range(0, len(n_), 2)]
    elif modo in ('DIN_RAPIDA', 'DIN_LENTA', 'DIN_NORMAL'):
        if len(_NUMS) >= 1: TIEMPO_OBJETIVO = _NUMS[0]
        if len(_NUMS) >= 2: DISTANCIA_RECTA = _NUMS[1]
    """
    if   modo == 'NPZ':           main_npz()
    elif modo == 'CAMINAR_LENTO': main_caminar_lento()
    elif modo == 'DIN_RAPIDA':    main_caminar_dinamico('rapida')
    elif modo == 'DIN_LENTA':     main_caminar_dinamico('lenta')
    elif modo == 'DIN_NORMAL':    main_caminar_dinamico('normal')
    elif modo == 'DIN_PUNTO':     main_caminar_dinamico(PERFIL_IR_A_PUNTO, objetivo=OBJETIVO_XY)
    elif modo == 'DIN_PUNTOS':    main_caminar_dinamico(PERFIL_IR_A_PUNTO, objetivo=PUNTOS_XY)
    else:                         main_caminar()
    """
    match modo:
        case 'NPZ': main_npz()
        case 'CAMINAR_LENTO': main_caminar_lento()
        case 'DIN_RAPIDA': main_caminar_dinamico('rapida')
        case 'DIN_LENTA': main_caminar_dinamico('lenta')
        case 'DIN_NORMAL': main_caminar_dinamico('normal')
        case 'DIN_PUNTO': main_caminar_dinamico(PERFIL_IR_A_PUNTO, objetivo=OBJETIVO_XY)
        case 'DIN_PUNTOS': main_caminar_dinamico(PERFIL_IR_A_PUNTO, objetivo=PUNTOS_XY)
        case _: main_caminar()
    

if __name__ == "__main__":

    main()