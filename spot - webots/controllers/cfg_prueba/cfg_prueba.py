#!/usr/bin/env python3
"""
spot_marcha_cfg.py -- CONTROLADOR WEBOTS INDEPENDIENTE PARA SPOT, MARCHA 100 % POR CFG

  Modos ([nav] mode):
    straight   marcha recta durante walk_time (o indefinida si walk_time = 0)
    goto       caminar a UN punto   ([nav] target)
    waypoints  caminar a VARIOS puntos en orden ([nav] points)

  * Solo necesita numpy (+ matplotlib para las gráficas). Archivos de la carpeta:
        spot_marcha_cfg.py   spot_graficas.py   marcha.cfg
  * Todo lo que define la marcha y la navegación sale del .cfg. En el código no hay ningún valor de
    marcha por defecto: si falta una clave, el controlador se detiene y dice cuál.
  * Lo único fijo en el código es la geometría del robot (viene de SpotLeg.proto).
  * Para goto/waypoints y para las gráficas el robot debe ser Supervisor (supervisor TRUE en el .wbt).
  * Posición de motores + IK cerrada; la corrección de rumbo usa la pose medida (sin PIDs de actitud).

Uso: controller "spot_marcha_cfg".  Otro cfg:  controllerArgs ["otra.cfg"]  (o variable SPOT_CFG).
Verificación sin Webots:  python3 spot_marcha_cfg.py [archivo.cfg]
"""
import configparser
import math
import os
import sys
from types import SimpleNamespace

import numpy as np

try:
    from controller import Supervisor
except ImportError:                      # fuera de Webots: solo verificación
    Supervisor = None

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

PATAS = ['front left', 'front right', 'rear left', 'rear right']
CLAVE = {'front left': 'FL', 'front right': 'FR', 'rear left': 'RL', 'rear right': 'RR'}
FIGURAS_VALIDAS = ('3d', 'control', 'cycle', 'joints', 'velocity', 'hist', 'route')


# ==============================================================================
#  1. LECTURA Y VALIDACIÓN DEL CFG  (sin valores por defecto: todo es obligatorio)
# ==============================================================================
def _f(x):  return float(x)
def _i(x):  return int(float(x))

def _b(x):
    t = x.strip().lower()
    if t in ('true', 'yes', 'si', 'sí', '1', 'on'):  return True
    if t in ('false', 'no', '0', 'off'):             return False
    raise ValueError(f"booleano inválido: {x!r}")

def _opcion(*validas):
    def p(x):
        t = x.strip().lower()
        if t not in validas: raise ValueError(f"debe ser uno de {validas}, llegó {x!r}")
        return t
    return p

def _lista(*validas):
    def p(x):
        v = [s.strip().lower() for s in x.split(',') if s.strip()]
        mal = [s for s in v if s not in validas]
        if mal: raise ValueError(f"valores desconocidos {mal}; válidos: {validas}")
        return v
    return p

def _auto_o_f(x):  return 'auto' if x.strip().lower() == 'auto' else float(x)
def _none_o_f(x):  return None if x.strip().lower() in ('none', 'ninguno', '') else float(x)

def _vec2(x):
    a = [float(v) for v in x.replace('(', '').replace(')', '').split(',')]
    if len(a) != 2: raise ValueError(f"se esperaban 2 números 'x, y', llegó {x!r}")
    return np.array(a)

def _puntos(x):
    pts = [_vec2(s) for s in x.split('|') if s.strip()]
    if not pts: raise ValueError("lista de puntos vacía; formato: 'x1, y1 | x2, y2 | ...'")
    return np.array(pts)

ESQUEMA = {
    'robot':  {'body_height': _f, 'dx_nominal': _auto_o_f, 'motor_velocity_gain': _f,
               'motor_min_velocity': _f, 'motor_acceleration': _none_o_f},
    'gait':   {'name': str, 'cycle_time': _f, 'duty': _f, 'step_length_x': _f, 'step_length_y': _f,
               'step_height': _f, 'swing_profile': _opcion('seno_elevado', 'semiseno'),
               'min_air_height': _f},
    'limits': {'foot_x_limit': _f, 'foot_y_limit': _f},
    'timing': {'stand_time': _f, 'settle_time': _f, 'ramp_up_cycles': _f, 'ramp_down_cycles': _f,
               'walk_time': _f},
    'sway':   {'mode': _opcion('auto', 'manual', 'off'), 'margin_target': _f, 'max': _f,
               'extra': _f, 'scale': _f},
    'nav':    {'mode': _opcion('straight', 'goto', 'waypoints'), 'frame': _opcion('start', 'world'),
               'tolerance': _f, 'pass_radius': _f, 'stop_at_points': _b, 'pause_time': _none_o_f,
               'yaw_gain': _f, 'max_yaw_rate': _auto_o_f, 'cruise_step': _auto_o_f,
               'limit_turn_radius': _b, 'forward_efficiency': _f, 'turn_efficiency': _f,
               'command_filter': _f, 'yaw_ramp_cycles': _f, 'brake_factor': _f,
               'min_step_fraction': _f, 'inner_leg_margin': _f, 'timeout': _f},
    'check':  {'preflight': _b, 'abort_on_fail': _b, 'samples': _i, 'print_every': _f},
    'plots':  {'enabled': _b, 'live': _b, 'live_every': _i, 'show_at_end': _b, 'save': _b,
               'output_dir': str, 'figures': _lista(*FIGURAS_VALIDAS), 'webots_trace': _b,
               'trace_every': _i, 'qd_filter': _f},
}
OPCIONAL = {'nav': {'target': _vec2, 'points': _puntos}}
FASES_SEC = 'phase'
SWAY_MAN_SEC = 'sway_manual'


def cargar_cfg(ruta):
    if not os.path.isfile(ruta):
        sys.exit(f"[CFG] ERROR: no existe {ruta}")
    cp = configparser.ConfigParser(inline_comment_prefixes=(';', '#'), interpolation=None)
    cp.optionxform = str
    cp.read(ruta, encoding='utf-8')
    errores, cfg = [], {}

    for s in cp.sections():
        if s not in set(ESQUEMA) | {FASES_SEC, SWAY_MAN_SEC}:
            errores.append(f"sección desconocida [{s}]")
    for sec, claves in ESQUEMA.items():
        ns = SimpleNamespace(); opc = OPCIONAL.get(sec, {})
        if not cp.has_section(sec):
            errores.append(f"falta la sección [{sec}]"); cfg[sec] = ns; continue
        for k in cp[sec]:
            if k not in claves and k not in opc: errores.append(f"[{sec}] clave desconocida '{k}'")
        for k, parser in {**claves, **opc}.items():
            if k not in cp[sec]:
                if k in claves: errores.append(f"[{sec}] falta '{k}'")
                continue
            try: setattr(ns, k, cp[sec][k].strip() if parser is str else parser(cp[sec][k]))
            except ValueError as e: errores.append(f"[{sec}] {k}: {e}")
        cfg[sec] = ns

    fase = {}
    if cp.has_section(FASES_SEC):
        for p in PATAS:
            if p not in cp[FASES_SEC]: errores.append(f"[{FASES_SEC}] falta la pata '{p}'")
            else:
                try: fase[p] = float(cp[FASES_SEC][p]) % 1.0
                except ValueError: errores.append(f"[{FASES_SEC}] {p}: número inválido")
        for k in cp[FASES_SEC]:
            if k not in PATAS: errores.append(f"[{FASES_SEC}] pata desconocida '{k}'")
    else:
        errores.append(f"falta la sección [{FASES_SEC}]")
    cfg['fase'] = fase

    sway_man = {}
    if getattr(cfg['sway'], 'mode', None) == 'manual':
        if not cp.has_section(SWAY_MAN_SEC): errores.append(f"mode=manual pero falta [{SWAY_MAN_SEC}]")
        else:
            for p in PATAS:
                try: sway_man[p] = _vec2(cp[SWAY_MAN_SEC][p])
                except (KeyError, ValueError) as e: errores.append(f"[{SWAY_MAN_SEC}] {p}: {e}")
    cfg['sway_manual'] = sway_man

    if not errores:
        g, t, r, nv = cfg['gait'], cfg['timing'], cfg['robot'], cfg['nav']
        if g.cycle_time <= 0:              errores.append("[gait] cycle_time debe ser > 0")
        if not 0.5 < g.duty < 1.0:         errores.append("[gait] duty debe estar en (0.5, 1.0)")
        if g.step_height <= 0:             errores.append("[gait] step_height debe ser > 0")
        if r.body_height <= 0:             errores.append("[robot] body_height debe ser > 0")
        if cfg['limits'].foot_x_limit <= 0 or cfg['limits'].foot_y_limit <= 0:
            errores.append("[limits] los límites deben ser > 0")
        if cfg['sway'].mode != 'off' and cfg['sway'].max < 0: errores.append("[sway] max debe ser >= 0")
        for k in ('stand_time', 'settle_time', 'ramp_up_cycles', 'ramp_down_cycles', 'walk_time'):
            if getattr(t, k) < 0: errores.append(f"[timing] {k} no puede ser negativo")
        if nv.mode == 'straight' and t.walk_time > 0 \
                and (t.ramp_up_cycles + t.ramp_down_cycles) * g.cycle_time > t.walk_time:
            errores.append("[timing] las rampas duran más que walk_time")
        if nv.mode == 'goto' and not hasattr(nv, 'target'):
            errores.append("[nav] mode=goto requiere 'target = x, y'")
        if nv.mode == 'waypoints' and (not hasattr(nv, 'points') or len(nv.points) < 2):
            errores.append("[nav] mode=waypoints requiere 'points = x1, y1 | x2, y2 | ...' (mínimo 2)")
        if not (0 < nv.forward_efficiency <= 1.5 and 0 < nv.turn_efficiency <= 1.5):
            errores.append("[nav] las eficiencias deben estar en (0, 1.5]")
        if nv.tolerance <= 0 or nv.pass_radius <= 0 or nv.timeout <= 0:
            errores.append("[nav] tolerance, pass_radius y timeout deben ser > 0")
        if len(set(round(v, 6) for v in fase.values())) < 4:
            print("[CFG] AVISO: hay patas con la misma fase en [phase].")
    if errores:
        print(f"[CFG] {ruta} inválido:")
        for e in errores: print("   - " + e)
        sys.exit(1)
    cfg['ruta'] = ruta
    return SimpleNamespace(**cfg)


# ==============================================================================
#  2. GEOMETRÍA DEL ROBOT (de SpotLeg.proto; no es parte del patrón de marcha)
# ==============================================================================
D1, D1_Y, D2_Y, D3 = 0.0528, 0.0006, -0.00053, 0.1122
FEMUR_Y, FEMUR_Z = -0.319729, 0.182338
FOOT_OFFSET = np.array([0.001038, -0.271321, -0.225038])
L1, PHI1 = math.hypot(FEMUR_Y, FEMUR_Z), math.atan2(FEMUR_Z, FEMUR_Y)
L2, PHI2 = math.hypot(FOOT_OFFSET[1], FOOT_OFFSET[2]), math.atan2(FOOT_OFFSET[2], FOOT_OFFSET[1])
LIMITES = np.array([[-0.6, 0.5], [-1.7, 1.7], [-0.45, 1.6]])       # abducción, rotación, codo
VEL_MAX_DEFECTO, TAU_MAX_DEFECTO = 6.0, 50.0

def _rot_eje_angulo(eje, ang):
    x, y, z = np.array(eje, float) / np.linalg.norm(eje); c, s = math.cos(ang), math.sin(ang); C = 1 - c
    return np.array([[x*x*C+c, x*y*C-z*s, x*z*C+y*s],
                     [y*x*C+z*s, y*y*C+c, y*z*C-x*s],
                     [z*x*C-y*s, z*y*C+x*s, z*z*C+c]])

MOUNT_R = _rot_eje_angulo((0.577350, -0.577354, -0.577346), 2.094389)
MOUNT_T = {'front left': np.array([0.3635, 0.0, 0.0118]), 'front right': np.array([0.3635, 0.0, 0.0118]),
           'rear left': np.array([-0.3084, 0.0, 0.0117]),  'rear right': np.array([-0.3084, 0.0, 0.0117])}

def a_cuerpo(p_local, pata):  return MOUNT_T[pata] + MOUNT_R @ np.asarray(p_local, float)
def a_local(p_cuerpo, pata):  return MOUNT_R.T @ (np.asarray(p_cuerpo, float) - MOUNT_T[pata])

def fk(q1, q2, q3, izq):
    s = -1.0 if izq else 1.0
    vx = s * (D3 + FOOT_OFFSET[0])
    vy = (D2_Y + FEMUR_Y*math.cos(q2) - FEMUR_Z*math.sin(q2)
          + FOOT_OFFSET[1]*math.cos(q2+q3) - FOOT_OFFSET[2]*math.sin(q2+q3))
    vz = (FEMUR_Y*math.sin(q2) + FEMUR_Z*math.cos(q2)
          + FOOT_OFFSET[1]*math.sin(q2+q3) + FOOT_OFFSET[2]*math.cos(q2+q3))
    return np.array([s*D1 + vx*math.cos(q1) - vy*math.sin(q1),
                     D1_Y + vx*math.sin(q1) + vy*math.cos(q1), vz])

def _ik_candidatas(p, izq):
    s = -1.0 if izq else 1.0
    a, b, vx = s*D1, D1_Y, s*(D3 + FOOT_OFFSET[0])
    px, py, pz = p
    disc = (px-a)**2 + (py-b)**2 - vx**2
    if disc < -1e-9: return []
    vm = math.sqrt(max(disc, 0.0)); sols = []
    for vy in (vm, -vm):
        q1 = math.atan2(py-b, px-a) - math.atan2(vy, vx)
        Zy, Zz = vy - D2_Y, pz
        c = (Zy**2 + Zz**2 - L1**2 - L2**2) / (2*L1*L2)
        if abs(c) > 1 + 1e-6: continue
        c = max(-1.0, min(1.0, c)); al = math.atan2(Zz, Zy)
        for sg in (1.0, -1.0):
            d = sg * math.acos(c); be = math.atan2(L2*math.sin(d), L1 + L2*math.cos(d))
            u = al - be; v = u + d; q2 = u - PHI1; q3 = v - PHI2 - q2
            sols.append(np.array([(x + math.pi) % (2*math.pi) - math.pi for x in (q1, q2, q3)]))
    return sols

def ik(p_local, q_ref, izq):
    ok = [q for q in _ik_candidatas(np.asarray(p_local, float), izq)
          if np.all(q >= LIMITES[:, 0] - 1e-9) and np.all(q <= LIMITES[:, 1] + 1e-9)]
    if not ok: raise ValueError("objetivo inalcanzable")
    return min(ok, key=lambda q: np.linalg.norm(q - q_ref)).copy()

def ik_cuerpo(p_cuerpo, q_ref, pata):
    return ik(a_local(p_cuerpo, pata), q_ref, 'left' in pata)


# ---- masas y centro de gravedad (dx automático, sway automático, margen y reparto de cargas)
M_CUERPO, COM_CUERPO = 14.40973585, np.array([0.022374, 0.0, 0.02032])
G = 9.81

def _eslabones(izq):
    s = -1.0 if izq else 1.0
    return [(2.131962264, np.array([0.000643, s*-0.000985966468486107, 0.000873])),
            (0.934886792, np.array([s*0.11714932354424774, -0.12276425577719878, 0.08285389390894864])),
            (0.137150943, np.array([s*0.001038, -0.12989919535771882, -0.12095184442508211]))]

MASA_ROBOT = M_CUERPO + 4.0 * sum(m for m, _ in _eslabones(True))

def _Rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def _Rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1., 0, 0], [0, c, -s], [0, s, c]])

def com_robot(q_por_pata):
    acc, masa = M_CUERPO * COM_CUERPO, M_CUERPO
    for pata, (q1, q2, q3) in q_por_pata.items():
        izq = 'left' in pata; s = -1.0 if izq else 1.0
        R1 = _Rz(q1); R2 = R1 @ _Rx(q2); R3 = R2 @ _Rx(q3)
        d1 = np.array([s*D1, D1_Y, 0.0]); d2 = d1 + R1 @ np.array([0, D2_Y, 0.0])
        dr = d2 + R2 @ np.array([s*D3, FEMUR_Y, FEMUR_Z])
        (m1, c1), (m2, c2), (m3, c3) = _eslabones(izq)
        for m, p in ((m1, d1 + R1@c1), (m2, d2 + R2@c2), (m3, dr + R3@c3)):
            acc = acc + m * a_cuerpo(p, pata); masa += m
    return acc / masa

def _casco(pts):
    pts = sorted(map(tuple, pts))
    cr = lambda o, a, b: (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    inf, sup = [], []
    for p in pts:
        while len(inf) >= 2 and cr(inf[-2], inf[-1], p) <= 0: inf.pop()
        inf.append(p)
    for p in reversed(pts):
        while len(sup) >= 2 and cr(sup[-2], sup[-1], p) <= 0: sup.pop()
        sup.append(p)
    return inf[:-1] + sup[:-1]

def margen_estabilidad(com_xy, pies_xy):
    if len(pies_xy) < 3: return -1.0
    h = _casco(pies_xy); mejor = 1e9
    for i in range(len(h)):
        a, b = np.array(h[i]), np.array(h[(i+1) % len(h)]); e = b - a
        mejor = min(mejor, (e[0]*(com_xy[1]-a[1]) - e[1]*(com_xy[0]-a[0])) / np.linalg.norm(e))
    return float(mejor)

def reparto_cargas(pies_xy, com_xy, peso):
    n = len(pies_xy); activos = list(range(n)); F = np.zeros(n)
    while activos:
        A = np.array([[1.0]*len(activos), [pies_xy[i][0] for i in activos], [pies_xy[i][1] for i in activos]])
        b = np.array([peso, peso*com_xy[0], peso*com_xy[1]])
        f = np.linalg.pinv(A) @ b
        if np.all(f >= -1e-9) or len(activos) <= 2:
            F[:] = 0.0
            for k, i in enumerate(activos): F[i] = max(0.0, f[k])
            return F
        activos.pop(int(np.argmin(f)))
    return np.full(n, peso / max(n, 1))


# ==============================================================================
#  3. GENERADOR DE MARCHA  (todo parametrizado por el cfg)
#     Velocidad del cuerpo (Sx/T_apoyo, Sy/T_apoyo, ω): cada pata recibe su propia zancada
#       Sx_i = Sx - ω·y_i·T_ap        Sy_i = Sy + ω·x_i·T_ap     (marco del cuerpo, y izquierda +)
# ==============================================================================
class Marcha:
    def __init__(self, cfg):
        self.c = cfg; g = cfg.gait
        self.T, self.duty = g.cycle_time, g.duty
        self.sw = 1.0 - g.duty
        self.T_ap, self.T_sw = g.duty * g.cycle_time, self.sw * g.cycle_time
        self.hueco = max(0.02, 0.25 - self.sw)
        self.H, self.fase = g.step_height, cfg.fase
        self.x_lim, self.y_lim = cfg.limits.foot_x_limit, cfg.limits.foot_y_limit
        self.q_nom = {}
        self.nominal = self._postura_nominal(self._dx(cfg.robot.dx_nominal))
        self.dx = self.nominal['front left'][0] - MOUNT_T['front left'][0]
        self.sway = self._sway()
        self.reiniciar()

    def reiniciar(self):
        z = lambda: {p: 0.0 for p in PATAS}
        self.x, self.y, self.x_ini, self.y_ini = z(), z(), z(), z()
        self.en_vuelo = {p: False for p in PATAS}; self.recortes = 0

    # -- postura de pie
    def _postura_nominal(self, dx):
        nom, qn = {}, {}
        for p in PATAS:
            p0 = a_cuerpo(fk(0, 0, 0, 'left' in p), p)
            nom[p] = np.array([MOUNT_T[p][0] + dx, p0[1], -self.c.robot.body_height])
            qn[p] = ik_cuerpo(nom[p], np.zeros(3), p)
        self.q_nom = qn
        return nom

    def _dx(self, dx_cfg):
        if dx_cfg != 'auto': return float(dx_cfg)
        dx = 0.0
        for _ in range(6):
            nom = self._postura_nominal(dx)
            dx += com_robot(self.q_nom)[0] - float(np.mean([v[0] for v in nom.values()]))
        return dx

    def com_nominal(self): return com_robot(self.q_nom)

    # -- balanceo del cuerpo
    def _sway(self):
        sc = self.c.sway; self.margen_sway = {}
        if sc.mode == 'off': return {p: np.zeros(2) for p in PATAS}
        if sc.mode == 'manual': return {p: v.copy() for p, v in self.c.sway_manual.items()}
        com0 = self.com_nominal(); out = {}
        for L in PATAS:
            apoyo = [self.nominal[l][:2] for l in PATAS if l != L]
            d = com0[:2] - np.mean(apoyo, axis=0); d = d / np.linalg.norm(d)
            elegido, m_ok = np.zeros(2), margen_estabilidad(com0[:2], apoyo)
            for mag in np.arange(0.0, sc.max + 1e-9, 0.002):
                dl = d * mag
                pies = {l: self.nominal[l] + np.array([dl[0], dl[1], self.H if l == L else 0.0]) for l in PATAS}
                try: q = {l: ik_cuerpo(pies[l], self.q_nom[l], l) for l in PATAS}
                except ValueError: break
                m_ok = margen_estabilidad(com_robot(q)[:2], [pies[l][:2] for l in PATAS if l != L])
                elegido = dl
                if m_ok >= sc.margin_target: break
            out[L], self.margen_sway[L] = elegido, m_ok
        return out

    def _peso_sway(self, u):
        sw, g = self.sw, self.hueco
        ext = min(self.c.sway.extra * sw, 0.5 * sw); L = g + 2.0 * ext
        v = u if u < 0.5 else u - 1.0
        if v < -(g + ext): return 0.0
        if v <= ext:       return 0.5 * (1.0 - math.cos(math.pi * (v + g + ext) / L))
        if v <= sw - ext:  return 1.0
        if v < sw + g + ext: return 0.5 * (1.0 + math.cos(math.pi * (v - (sw - ext)) / L))
        return 0.0

    def _elevacion(self, s):
        if self.c.gait.swing_profile == 'semiseno': return max(0.0, math.sin(math.pi * s))
        return 0.5 * (1.0 - math.cos(2.0 * math.pi * s))

    # -- rampas
    def rampa_subida(self, t):
        n = self.c.timing.ramp_up_cycles
        return 1.0 if n <= 0 else 0.5 * (1.0 - math.cos(math.pi * min(1.0, t / (n * self.T))))

    def rampa(self, t):
        """Subida + bajada (modo straight con walk_time)."""
        tm = self.c.timing; r = self.rampa_subida(t)
        if tm.walk_time > 0:
            if tm.ramp_down_cycles > 0:
                r *= 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, tm.walk_time - t) / (tm.ramp_down_cycles * self.T))))
            elif t >= tm.walk_time:
                r = 0.0
        return r

    def todas_apoyadas(self, t):
        return all(((t / self.T - self.fase[p]) % 1.0) >= self.sw for p in PATAS)

    # -- un paso de tiempo: pies en marco del cuerpo
    def paso(self, t, dt, Sx, Sy, omega, rampa, sway_k=1.0):
        fases = {p: (t / self.T - self.fase[p]) % 1.0 for p in PATAS}
        sway = sum((self._peso_sway(fases[p]) * self.sway[p] for p in PATAS), np.zeros(2))
        sway = sway * min(1.0, 3.0 * rampa) * sway_k * self.c.sway.scale
        T_ap, T_sw = self.T_ap, self.T_sw
        out, info = {}, {}
        for p in PATAS:
            u = fases[p]; x_i, y_i = self.nominal[p][0], self.nominal[p][1]
            Sxi = Sx - omega * y_i * T_ap
            Sxi = max(0.0, Sxi) if Sx >= 0 else min(0.0, Sxi)
            Syi = Sy + omega * x_i * T_ap
            if u < self.sw:
                s = u / self.sw
                if not self.en_vuelo[p]:
                    self.en_vuelo[p] = True; self.x_ini[p], self.y_ini[p] = self.x[p], self.y[p]
                e = 0.5 * (1.0 - math.cos(math.pi * s))
                self.x[p] = self.x_ini[p] + (Sxi/2.0 - self.x_ini[p]) * e - (Sxi/T_ap) * T_sw * (s - e)
                self.y[p] = self.y_ini[p] + (Syi/2.0 - self.y_ini[p]) * e - (Syi/T_ap) * T_sw * (s - e)
                z = self.H * rampa**2 * self._elevacion(s); vuelo = True
            else:
                self.en_vuelo[p] = False
                self.x[p] -= Sxi / T_ap * dt; self.y[p] -= Syi / T_ap * dt
                z = 0.0; vuelo = False
            xc = float(np.clip(self.x[p], -self.x_lim, self.x_lim))
            yc = float(np.clip(self.y[p], -self.y_lim, self.y_lim))
            if abs(xc - self.x[p]) > 1e-9 or abs(yc - self.y[p]) > 1e-9: self.recortes += 1
            self.x[p], self.y[p] = xc, yc
            out[p] = self.nominal[p] + np.array([xc + sway[0], yc + sway[1], z])
            info[p] = dict(u=u, vuelo=vuelo, z=z)
        return out, info


# ==============================================================================
#  4. NAVEGACIÓN: caminar a punto / a puntos (lazo cerrado con la pose medida)
# ==============================================================================
def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Navegador:
    """Genera la consigna (S, ω) en cada paso a partir de la pose medida (x, y, ψ) en el marco de arranque.
    ω = K·(rumbo al destino − ψ); S baja con el error de rumbo y se frena con perfil √ al acercarse.
    Se impone S ≥ margen·|ω|·y_pata·T_ap para que la pata interior nunca invierta su zancada
    (los giros son arcos, no giros en sitio). Al llegar: S→0 y un ciclo extra para recentrar las patas."""

    def __init__(self, cfg, marcha, puntos):
        nv, g = cfg.nav, cfg.gait; self.nv, self.m = nv, marcha
        self.pts = np.atleast_2d(np.asarray(puntos, float)); self.n_wp = len(self.pts)
        self.T, self.T_ap, self.sw = g.cycle_time, marcha.T_ap, marcha.sw
        self.S_cruise = g.step_length_x if nv.cruise_step == 'auto' else float(nv.cruise_step)
        self.y_half = max(abs(p[1]) for p in marcha.nominal.values())
        self.x_max = max(abs(p[0]) for p in marcha.nominal.values())
        if nv.max_yaw_rate == 'auto':
            w_lat = 2.0 * marcha.y_lim / (self.x_max * self.T_ap)
            w_x = (1.9 * marcha.x_lim - self.S_cruise) / (self.y_half * self.T_ap)
            self.omega_max = 0.9 * min(w_lat, w_x)
        else:
            self.omega_max = float(nv.max_yaw_rate)
        if self.S_cruise <= 0 or self.omega_max <= 0:
            sys.exit(f"[NAV] cruise_step={self.S_cruise:.3f} / max_yaw_rate={self.omega_max:.3f} no válidos "
                     f"(con [limits] actuales no queda margen para girar; sube foot_x_limit/foot_y_limit "
                     f"o baja step_length_x).")
        self.tau_f = nv.command_filter * self.T
        self.dS_max = self.S_cruise / (max(cfg.timing.ramp_up_cycles, 0.25) * self.T)
        self.dw_max = self.omega_max / (max(nv.yaw_ramp_cycles, 0.05) * self.T)
        self.a_fren = nv.brake_factor * self.dS_max / self.T_ap
        self.S_min = nv.min_step_fraction * self.S_cruise
        self.pausa = self.T if nv.pause_time is None else nv.pause_time
        self.S = self.w = 0.0
        self.idx, self.fase, self.t_stop = 0, 0, None
        self.llegado, self.t_llegada, self.t_arribo = False, None, None
        self.agotado = False

    def comando(self, t, dt, x, y, psi):
        nv = self.nv
        final = (self.idx == self.n_wp - 1)
        if not final and not nv.stop_at_points:
            while self.idx < self.n_wp - 1 and math.hypot(self.pts[self.idx][0]-x, self.pts[self.idx][1]-y) < nv.pass_radius:
                self.idx += 1
            final = (self.idx == self.n_wp - 1)
        tgt = self.pts[self.idx]; dx, dy = tgt[0] - x, tgt[1] - y
        dist = math.hypot(dx, dy); err = _wrap(math.atan2(dy, dx) - psi)
        detenido = False
        if final:
            if not self.llegado and dist < nv.tolerance:
                self.llegado, self.t_arribo = True, t
            detenido = self.llegado
        elif nv.stop_at_points:
            if self.fase == 0 and dist < nv.tolerance: self.fase = 1
            if self.fase == 1 and self.S < 0.003: self.fase, self.t_stop = 2, t
            detenido = self.fase >= 1
            if self.fase == 2 and t >= self.t_stop + self.pausa:
                self.idx += 1; self.fase = 0; self.t_stop = None
        if detenido:
            S_t = w_t = 0.0
        else:
            w_t = float(np.clip(nv.yaw_gain * err, -self.omega_max, self.omega_max))
            S_geo = self.S_cruise * max(0.0, math.cos(err)) ** 2
            if final or nv.stop_at_points:
                S_fre = max(self.T_ap * math.sqrt(2.0 * self.a_fren * dist / nv.forward_efficiency), self.S_min)
                S_t = min(S_geo, S_fre)
            else:
                S_t = S_geo
            if nv.limit_turn_radius and abs(err) > 0.15 and dist > 1e-3:
                S_t = min(S_t, self.T_ap * nv.turn_efficiency * abs(w_t) * 0.5 * dist / nv.forward_efficiency)
            S_t = max(S_t, nv.inner_leg_margin * abs(self.w) * self.y_half * self.T_ap)
            S_t = min(S_t, self.S_cruise)
        a = dt / (self.tau_f + dt)
        self.S += float(np.clip(a * (S_t - self.S), -self.dS_max * dt, self.dS_max * dt))
        self.w += float(np.clip(a * (w_t - self.w), -self.dw_max * dt, self.dw_max * dt))
        terminado = False
        if self.llegado:
            if self.t_llegada is None and self.S < 0.003: self.t_llegada = t
            if self.t_llegada is not None and t >= self.t_llegada + self.T and self.m.todas_apoyadas(t):
                terminado = True
        if t > nv.timeout:
            terminado = self.agotado = True
        return self.S, self.w, terminado, dict(idx=self.idx, dist=dist, psi_des=psi + err, err=err)


# ==============================================================================
#  5. MARCO DE REFERENCIA Y POSE (Supervisor)
# ==============================================================================
class MarcoReferencia:
    def __init__(self, origen, direccion, up):
        self.o = np.asarray(origen, float); self.up = np.asarray(up, float)
        d = np.asarray(direccion, float); d = d - (d @ self.up) * self.up
        self.d = d / np.linalg.norm(d); self.lat = np.cross(self.up, self.d)
    def a_ref(self, p):
        v = np.asarray(p, float) - self.o
        return np.array([v @ self.d, v @ self.lat, v @ self.up])

def detectar_vertical(robot, nodo):
    try:
        wi = robot.getRoot().getField('children').getMFNode(0)
        cs = wi.getField('coordinateSystem').getSFString().upper()
        if cs == 'ENU': return np.array([0., 0., 1.])
        if cs in ('NUE', 'EUN'): return np.array([0., 1., 0.])
    except Exception: pass
    R = np.array(nodo.getOrientation(), float).reshape(3, 3)
    k = int(np.argmax(np.abs(R[:, 2]))); up = np.zeros(3); up[k] = np.sign(R[k, 2]); return up

def leer_estado(nodo):
    pos = np.array(nodo.getPosition(), float)
    R = np.array(nodo.getOrientation(), float).reshape(3, 3)
    try: com = np.array(nodo.getCenterOfMass(), float)
    except Exception: com = pos.copy()
    return pos, R, com

def actitud_y_rumbo(R, up, marco):
    u_b = R.T @ up
    pitch = math.asin(float(np.clip(-u_b[0], -1., 1.))); roll = math.atan2(u_b[1], u_b[2])
    f = R[:, 0]; fh = f - (f @ up) * up; fh /= (np.linalg.norm(fh) + 1e-12)
    return roll, pitch, math.atan2(fh @ marco.lat, fh @ marco.d)

def mundo_a_marco(xy, marco, com0, up):
    """Punto (x, y) de los ejes del mundo -> marco de arranque del robot (x adelante, y izquierda)."""
    e1 = np.array([1., 0., 0.]); e2 = np.array([0., 1., 0.]) if abs(up[2]) > 0.5 else np.array([0., 0., 1.])
    dw = (xy[0] - float(com0 @ e1)) * e1 + (xy[1] - float(com0 @ e2)) * e2
    return np.array([float(dw @ marco.d), float(dw @ marco.lat)])


class TrazaWebots:
    """Línea 3D en el mundo de Webots (rastro de pies / CoG)."""
    def __init__(self, robot, def_name, color, p0, n_max):
        pts = " ".join(f"{p0[0]:.4f} {p0[1]:.4f} {p0[2]:.4f}" for _ in range(n_max + 1))
        idx = " ".join("0 0 -1" for _ in range(n_max)); r, g, b = color
        vrml = (f"DEF {def_name} Shape {{\n appearance Appearance {{ material Material "
                f"{{ diffuseColor {r} {g} {b} emissiveColor {r} {g} {b} }} }}\n"
                f" geometry IndexedLineSet {{ coord Coordinate {{ point [ {pts} ] }} "
                f"coordIndex [ {idx} ] }}\n castShadows FALSE }}\n")
        robot.getRoot().getField('children').importMFNodeFromString(-1, vrml)
        geom = robot.getFromDef(def_name).getField('geometry').getSFNode()
        self.points = geom.getField('coord').getSFNode().getField('point')
        self.index = geom.getField('coordIndex'); self.n, self.n_max = 0, n_max
    def agregar(self, p):
        if self.n >= self.n_max: return False
        self.n += 1
        self.points.setMFVec3f(self.n, [float(p[0]), float(p[1]), float(p[2])])
        self.index.setMFInt32(3 * (self.n - 1), self.n - 1); self.index.setMFInt32(3 * (self.n - 1) + 1, self.n)
        return True


# ==============================================================================
#  6. VERIFICACIÓN PREVIA (IK, límites, estabilidad del patrón y de la navegación)
# ==============================================================================
def verificar(m, cfg):
    dt = 0.008; T = m.T; nciclos = int(math.ceil(cfg.timing.ramp_up_cycles)) + 3
    m.reiniciar()
    q_prev = {p: m.q_nom[p].copy() for p in PATAS}
    Sx, Sy = cfg.gait.step_length_x, cfg.gait.step_length_y
    fallos = 0; margen_min = 1e9; max_vuelo = 0; qs = []; eventos = []; previo = {p: False for p in PATAS}
    n = int(nciclos * T / dt); n_reg = int(2 * T / dt)
    for k in range(n):
        t = k * dt
        r_ = m.rampa_subida(t)                     # misma rampa de arranque que en la marcha real
        pies, info = m.paso(t, dt, Sx * r_, Sy * r_, 0.0, r_)
        q = {}
        for p in PATAS:
            try: q[p] = ik_cuerpo(pies[p], q_prev[p], p)
            except ValueError: q[p] = q_prev[p]; fallos += 1
        q_prev = q
        apoyo = [p for p in PATAS if info[p]['z'] <= cfg.gait.min_air_height]
        if k >= n - n_reg:
            qs.append(np.array([q[p] for p in PATAS]))
            max_vuelo = max(max_vuelo, len(PATAS) - len(apoyo))
            com = com_robot(q); pies_b = {p: a_cuerpo(fk(*q[p], 'left' in p), p) for p in PATAS}
            margen_min = min(margen_min, margen_estabilidad(com[:2], [pies_b[p][:2] for p in apoyo]))
            for p in PATAS:
                if info[p]['vuelo'] and not previo[p] and len(eventos) < 5: eventos.append((t, p))
                previo[p] = info[p]['vuelo']
    recortes = m.recortes; m.reiniciar()
    qs = np.array(qs); qd = np.abs(np.diff(qs, axis=0)) / dt
    r = dict(ik_fallos=fallos, margen_min=margen_min, max_vuelo=max_vuelo, recortes=recortes,
             q_min=qs.min(axis=(0, 1)), q_max=qs.max(axis=(0, 1)), qd_max=qd.max(axis=(0, 1)),
             secuencia=[CLAVE[p] for _, p in eventos])
    print(f"[CHECK] marcha '{cfg.gait.name}': ciclo={T}s duty={m.duty} paso=({Sx},{Sy}) m "
          f"alt={cfg.gait.step_height} m  v≈{math.hypot(Sx, Sy)/m.T_ap:.3f} m/s")
    print(f"[CHECK] dx_nominal={m.dx:+.4f} m   CoG nominal={np.round(m.com_nominal(), 4)}")
    if cfg.sway.mode != 'off':
        for p in PATAS:
            extra = f" margen={m.margen_sway[p]*1000:.0f} mm" if m.margen_sway else ""
            print(f"[CHECK] sway {CLAVE[p]}: dx={m.sway[p][0]*1000:+6.1f} dy={m.sway[p][1]*1000:+6.1f} mm{extra}")
    print(f"[CHECK] secuencia de vuelo: {' -> '.join(r['secuencia'])}   (máx. patas en vuelo a la vez: {max_vuelo})")
    print(f"[CHECK] IK fallidas: {fallos}   recortes por [limits]: {recortes}   "
          f"margen de estabilidad mínimo: {margen_min*1000:+.0f} mm")
    nombres = ['abducción', 'rotación', 'codo']
    for j in range(3):
        print(f"[CHECK] {nombres[j]:9s} q∈[{r['q_min'][j]:+.2f}, {r['q_max'][j]:+.2f}] rad "
              f"(límites {LIMITES[j][0]:+.2f}..{LIMITES[j][1]:+.2f})  |q̇|max={r['qd_max'][j]:.2f} rad/s")
    avisos = []
    if fallos:         avisos.append(f"{fallos} puntos inalcanzables por la IK (zancada/altura/body_height demasiado grandes)")
    if recortes:       avisos.append(f"{recortes} recortes por foot_x_limit/foot_y_limit: la zancada pedida no cabe")
    if max_vuelo > 1:  avisos.append("hay más de una pata en vuelo a la vez: el crawl estático no está garantizado")
    if margen_min < 0: avisos.append("el CoG sale del polígono de apoyo en algún instante")
    if cfg.nav.mode != 'straight':
        nv = cfg.nav
        pts = cfg.nav.target.reshape(1, 2) if nv.mode == 'goto' else nv.points
        nav = Navegador(cfg, m, pts)
        v_ef = nav.S_cruise / m.T_ap * nv.forward_efficiency
        ruta = np.vstack([[0.0, 0.0], pts]) if nv.frame == 'start' else pts
        largo = float(np.sum(np.hypot(*np.diff(ruta, axis=0).T))) if len(ruta) > 1 else float(np.hypot(*pts[0]))
        print(f"[CHECK] nav '{nv.mode}' ({nv.frame}): {len(pts)} punto(s)  S_crucero={nav.S_cruise:.3f} m  "
              f"ω_max={math.degrees(nav.omega_max):.1f}°/s  v_efectiva≈{v_ef:.3f} m/s  "
              f"duración estimada≳{largo/max(v_ef,1e-6):.0f} s (timeout {nv.timeout:.0f} s)")
        if nav.omega_max < math.radians(2.0): avisos.append("ω_max < 2°/s: giros muy lentos")
    for a in avisos: print(f"[CHECK] AVISO: {a}")
    r['avisos'] = avisos
    return r


# ==============================================================================
#  7. CONTROLADOR WEBOTS
# ==============================================================================
class Pata:
    def __init__(self, robot, nombre, dt_ms):
        self.nombre = nombre; self.motor = {}; self.sensor = {}
        for k, mot, sen in (('abduction', 'shoulder abduction motor', 'shoulder abduction sensor'),
                            ('rotation', 'shoulder rotation motor', 'shoulder rotation sensor'),
                            ('elbow', 'elbow motor', 'elbow sensor')):
            mo = robot.getDevice(f"{nombre} {mot}")
            if mo is None: sys.exit(f"[WEBOTS] ERROR: no existe el motor '{nombre} {mot}'")
            self.motor[k] = mo
            s = robot.getDevice(f"{nombre} {sen}")
            if s is not None: s.enable(dt_ms); self.sensor[k] = s
        v, tq = [], []
        for mo in self.motor.values():
            try:
                x = float(mo.getMaxVelocity()); y = float(mo.getMaxTorque())
                if x > 0 and math.isfinite(x): v.append(x)
                if y > 0 and math.isfinite(y): tq.append(y)
            except Exception: pass
        self.vmax = min(v) if v else VEL_MAX_DEFECTO
        self.tau_max = min(tq) if tq else TAU_MAX_DEFECTO
        self.claves = ('abduction', 'rotation', 'elbow'); self.tq_fb = False
        try:
            for mo in self.motor.values(): mo.enableTorqueFeedback(dt_ms)
            self.tq_fb = True
        except Exception: pass

    def q(self, fallback):
        return np.array([self.sensor[k].getValue() if k in self.sensor else fallback[i]
                         for i, k in enumerate(self.claves)])

    def torque(self):
        if not self.tq_fb: return np.full(3, np.nan)
        return np.array([self.motor[k].getTorqueFeedback() for k in self.claves], float)

    def comandar(self, q, q_act, dt, ganancia, vmin):
        err = np.abs(q - q_act)
        vel = np.clip(ganancia * err / dt, vmin, self.vmax) if ganancia > 0 else np.full(3, self.vmax)
        for i, k in enumerate(self.claves):
            self.motor[k].setPosition(float(np.clip(q[i], LIMITES[i][0], LIMITES[i][1])))
            self.motor[k].setVelocity(float(vel[i]))


def carpeta_salida(cfg):
    d = cfg.plots.output_dir
    d = AQUI if d.lower() in ('here', 'aqui', 'aquí', '.') else (d if os.path.isabs(d) else os.path.join(AQUI, d))
    os.makedirs(d, exist_ok=True); return d


def main_webots(cfg, m, robot=None):
    nv, pl = cfg.nav, cfg.plots
    robot = robot or Supervisor()
    dt_ms = max(1, int(round(robot.getBasicTimeStep()))); dt = dt_ms / 1000.0
    patas = {p: Pata(robot, p, dt_ms) for p in PATAS}
    if cfg.robot.motor_acceleration is not None:
        for pt in patas.values():
            for mo in pt.motor.values():
                try: mo.setAcceleration(float(cfg.robot.motor_acceleration))
                except Exception as e: print(f"[WEBOTS] AVISO aceleración: {e}")
    g, v = cfg.robot.motor_velocity_gain, cfg.robot.motor_min_velocity
    tau_max = min(pt.tau_max for pt in patas.values())

    nodo = None
    try: nodo = robot.getSelf()
    except Exception: pass
    pose_ok = nodo is not None
    if not pose_ok:
        if nv.mode != 'straight':
            sys.exit("[WEBOTS] ERROR: goto/waypoints necesitan la pose: pon 'supervisor TRUE' en el Spot del .wbt.")
        print("[WEBOTS] AVISO: sin Supervisor (supervisor FALSE): no habrá gráficas de pose.")
    robot.step(dt_ms)
    q_act = {p: patas[p].q(m.q_nom[p]) for p in PATAS}
    up = detectar_vertical(robot, nodo) if pose_ok else np.array([0., 0., 1.])

    # --- 1) levantarse y 2) asentarse
    q_ini = {p: q_act[p].copy() for p in PATAS}
    n = max(1, int(cfg.timing.stand_time / dt))
    for k in range(n):
        a = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / n))
        for p in PATAS:
            q = q_ini[p] + (m.q_nom[p] - q_ini[p]) * a
            patas[p].comandar(q, patas[p].q(q), dt, g, v)
        if robot.step(dt_ms) == -1: return
    for _ in range(int(cfg.timing.settle_time / dt)):
        if robot.step(dt_ms) == -1: return

    # --- marco de referencia y destinos (en el marco de arranque)
    marco = com0 = None; nav = None; pts_marco = None
    if pose_ok:
        pos, R, com0 = leer_estado(nodo); marco = MarcoReferencia(com0, R[:, 0], up)
    if nv.mode != 'straight':
        pts = nv.target.reshape(1, 2) if nv.mode == 'goto' else nv.points
        pts_marco = np.array([mundo_a_marco(p, marco, com0, up) for p in pts]) if nv.frame == 'world' else pts.copy()
        nav = Navegador(cfg, m, pts_marco)
        print(f"[NAV] {nv.mode}: " + "  ".join(f"({p[0]:+.2f},{p[1]:+.2f})" for p in pts_marco) +
              f"  (marco de arranque)  S={nav.S_cruise:.3f} m  ω_max={math.degrees(nav.omega_max):.1f}°/s")

    # --- gráficas / trazas
    import spot_graficas as gr
    if pl.enabled and not gr.configurar_backend(pl.live or pl.show_at_end):
        pl.enabled = False
    sal = carpeta_salida(cfg); t_max = (nv.timeout if nv.mode != 'straight'
                                         else (cfg.timing.walk_time if cfg.timing.walk_time > 0 else 600.0))
    L_ref = 1.3 * math.hypot(cfg.gait.step_length_x, cfg.gait.step_length_y) / m.T_ap * t_max + 0.6
    vivo = None
    if pl.enabled and pl.live and pose_ok:
        vivo = gr.Vivo(cfg, pts_marco, min(L_ref, 6.0))
    trazas = {}
    if pl.webots_trace and pose_ok:
        try:
            ev = max(pl.trace_every, int(math.ceil(t_max / dt / 20000)))
            n_tr = int(t_max / dt / ev) + 5
            col = {'front left': (0, 0, 1), 'front right': (1, 0, 0), 'rear left': (0, 1, 0), 'rear right': (1, 0, 1)}
            pie0 = lambda p: pos + R @ a_cuerpo(fk(*m.q_nom[p], 'left' in p), p)
            for p in PATAS: trazas[p] = TrazaWebots(robot, f"WALK_{CLAVE[p]}", col[p], pie0(p), n_tr)
            h_suelo = min(float(pie0(p) @ up) for p in PATAS)
            a_suelo = lambda q, extra=0.0: q - (float(q @ up) - h_suelo - extra) * up
            trazas['com'] = TrazaWebots(robot, "WALK_COM", (1, 1, 0), a_suelo(com0, 0.008), n_tr)
            trazas['_ev'] = ev
        except Exception as e:
            print(f"[WEBOTS] AVISO: no se pudieron crear las trazas 3D ({e})"); trazas = {}

    # --- 3) marcha
    log = gr.nuevo_log(m, nv.mode)
    q_cmd = {p: m.q_nom[p].copy() for p in PATAS}
    qd_prev = {p: None for p in PATAS}; qd_filt = {p: np.zeros(3) for p in PATAS}; qc_prev = {p: None for p in PATAS}
    m.reiniciar(); fallos = 0; peso = MASA_ROBOT * G
    paso_log = max(1, int(cfg.check.print_every / dt)); k = 0; terminada = False; wt = cfg.timing.walk_time
    print(f"[WEBOTS] marcha '{cfg.gait.name}' modo={nv.mode} iniciada")
    while True:
        t = k * dt
        q_real = {p: patas[p].q(q_cmd[p]) for p in PATAS}
        roll = pitch = psi = 0.0; com_r = np.zeros(3); com = None; R = np.eye(3); pos = np.zeros(3)
        if pose_ok:
            pos, R, com = leer_estado(nodo); roll, pitch, psi = actitud_y_rumbo(R, up, marco); com_r = marco.a_ref(com)
        # consigna de la marcha
        info_nav = dict(idx=0, dist=float('nan'), psi_des=0.0, err=0.0)
        if nv.mode == 'straight':
            r = m.rampa(t); S, w = cfg.gait.step_length_x * r, 0.0; Sy = cfg.gait.step_length_y * r; rampa = r
            fin = wt > 0 and t >= wt + m.T            # un ciclo extra con zancada 0 recentra las patas
        else:
            S, w, fin, info_nav = nav.comando(t, dt, com_r[0], com_r[1], psi); Sy = 0.0; rampa = m.rampa_subida(t)
        obj, info = m.paso(t, dt, S, Sy, w, rampa)
        for p in PATAS:
            try: q_cmd[p] = ik_cuerpo(obj[p], q_cmd[p], p)
            except ValueError: fallos += 1
            patas[p].comandar(q_cmd[p], q_real[p], dt, g, v)
        # velocidades articulares (deseada y estimada) para las gráficas
        qd_d, qd_r = {}, {}
        for p in PATAS:
            if qd_prev[p] is None: qd_prev[p] = q_real[p].copy(); qd_r[p] = np.zeros(3)
            else:
                qd_filt[p] = (1 - pl.qd_filter) * qd_filt[p] + pl.qd_filter * (q_real[p] - qd_prev[p]) / dt
                qd_prev[p] = q_real[p].copy(); qd_r[p] = qd_filt[p].copy()
            qd_d[p] = np.zeros(3) if qc_prev[p] is None else (q_cmd[p] - qc_prev[p]) / dt
            qc_prev[p] = q_cmd[p].copy()
        # estabilidad con el CoG del modelo y q medido
        com_m = com_robot(q_real)
        apoyo = [p for p in PATAS if info[p]['z'] <= cfg.gait.min_air_height]
        pies_b = {p: a_cuerpo(fk(*q_real[p], 'left' in p), p) for p in PATAS}
        margen = margen_estabilidad(com_m[:2], [pies_b[p][:2] for p in apoyo])
        F = reparto_cargas([pies_b[p][:2] for p in apoyo], com_m[:2], peso)
        carga = {p: 0.0 for p in PATAS}
        for p, f in zip(apoyo, F): carga[p] = float(f)
        if pose_ok:
            pies_mundo = {p: pos + R @ pies_b[p] for p in PATAS}
            pie_ref = {p: marco.a_ref(pies_mundo[p]) for p in PATAS}
        else:
            pies_mundo, pie_ref = None, {p: pies_b[p] for p in PATAS}
        gr.registrar(log, t, dict(com_ref=com_r, psi=psi, psi_des=info_nav['psi_des'], roll=roll, pitch=pitch,
                                  margen=margen, S=S, omega=w, dist=info_nav['dist'], idx=info_nav['idx']),
                     {p: dict(q_des=q_cmd[p], q_real=q_real[p], qd_des=qd_d[p], qd_real=qd_r[p],
                              tau_med=patas[p].torque(), carga=carga[p], z=info[p]['z'], obj=obj[p],
                              pie_ref=pie_ref[p]) for p in PATAS},
                     [p for p in PATAS if info[p]['vuelo'] and not log['_prev'][p]])
        log['_prev'] = {p: info[p]['vuelo'] for p in PATAS}
        if trazas and k % trazas['_ev'] == 0:
            for p in PATAS: trazas[p].agregar(pies_mundo[p])
            trazas['com'].agregar(a_suelo(com, 0.008))
        if vivo and k % max(1, pl.live_every) == 0: vivo.actualizar(log)
        if k % paso_log == 0:
            vuelo = ','.join(CLAVE[p] for p in PATAS if info[p]['z'] > cfg.gait.min_air_height) or '-'
            txt = f"  t={t:6.1f}s rampa={rampa:.2f} vuelo={vuelo:3s} IK fallidas={fallos} margen={margen*1000:+4.0f}mm"
            if pose_ok: txt += f" pos=({com_r[0]:+.2f},{com_r[1]:+.2f}) rumbo={math.degrees(psi):+5.1f}°"
            if nav: txt += f" wp={info_nav['idx']+1}/{nav.n_wp} dist={info_nav['dist']:.2f}m v={S/m.T_ap:.3f}m/s ω={math.degrees(w):+.1f}°/s"
            print(txt)
        if fin and not terminada:
            terminada = True; break
        if robot.step(dt_ms) == -1: break
        k += 1

    # --- resultados
    if nav is not None:
        if nav.agotado:   print(f"[NAV] TIMEOUT a los {nv.timeout:.0f} s sin llegar al destino final.")
        elif nav.llegado: print(f"[NAV] llegada al destino final en t={nav.t_arribo:.1f} s")
    elif terminada:
        print("[WEBOTS] marcha terminada; se mantiene la postura nominal.")
    gr.resumen(log, cfg, fallos, nav, pts_marco, pose_ok)
    if pl.enabled and len(log['t']) > 2:
        try:
            gr.graficar_todo(cfg, log, nav, pts_marco, sal, tau_max, L_ref, vivo)
        except Exception as e:
            print(f"[GRAFICAS] AVISO: fallo al graficar ({type(e).__name__}: {e})")
    print("[WEBOTS] fin; el robot mantiene la última postura.")
    while robot.step(dt_ms) != -1:
        pass


def main():
    ruta = next((a for a in sys.argv[1:] if a.lower().endswith('.cfg')), None) \
        or os.environ.get('SPOT_CFG') or os.path.join(AQUI, 'marcha.cfg')
    cfg = cargar_cfg(ruta)
    print(f"[CFG] {ruta}")
    m = Marcha(cfg)
    r = verificar(m, cfg) if (cfg.check.preflight or Supervisor is None) else None
    if Supervisor is None:
        print("[INFO] Fuera de Webots: solo verificación."); return
    if r and r['avisos'] and cfg.check.abort_on_fail:
        sys.exit("[CHECK] Abortado por abort_on_fail=true. Corrige el cfg o ponlo en false.")
    main_webots(cfg, m)


if __name__ == '__main__':
    main()