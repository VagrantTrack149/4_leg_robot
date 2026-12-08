"""
CONTROLADOR WEBOTS -- SPOT SUBIENDO ESCALONES GRANDE

Idea (un escalon a la vez, entra completo y luego el siguiente):
  1. Marcha crawl de prueba_opti (Marcha) pero con TERRENO: cada pie tiene su propia altura de apoyo.
  2. Aterrizaje adaptativo: si el pie caeria pegado al contrahuella o al borde, se corre unos cm
     (zona prohibida M_ANTES / M_DESPUES alrededor de cada borde).
  3. Elevacion "primero sube, luego avanza": el pie sube por encima del borde ANTES de cruzarlo.
  4. Altura del cuerpo h_ref: promedio de las alturas de apoyo previstas de los 4 pies, con limite de
     velocidad -> el cuerpo sube suave estirando las patas (cuerpo nivelado, sin picar).
  5. Maquina de estados: cuando los 4 pies estan sobre el escalon k y el pie trasero ya paso el
     borde (= el robot entra COMPLETO) congela la marcha en una ventana con 4 patas apoyadas, espera
     PAUSA_ESCALON s y continua con el siguiente.

El terreno se lee del mundo (DEF ESCALON_1, ESCALON_2, ... = Solid con boundingObject Box): spot_escalones.wbt.

Requiere en la misma carpeta: prueba_opti.py, cuadrupedo.py
"""
import math, os, sys
from collections import deque
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prueba_opti as po

# 
#  PARAMETROS (editables)
# 
# Solo se usan si el mundo no trae DEF ESCALON_n:  (x_min, x_max, altura_sobre_el_piso)  [m]
ESCALONES_DEFECTO = [(-1.2, 0.3, 0.20), (0.3, 1.8, 0.40), (1.8, 3.3, 0.60)]

ALTURA_CUERPO_ESC = 0.42     # [m] altura nominal cadera->pie (mas baja que 0.50: deja recorrido para estirar)
LARGO_PASO_ESC    = 0.14     # [m] zancada
T_CICLO_ESC       = 4.0      # [s] ciclo de marcha (lento: el pie sube ~0.25 m en cada balanceo)
DUTY_ESC          = 0.80
ALTURA_PASO_ESC   = 0.06     # [m] elevacion del pie en terreno plano
HOLGURA_ESCALON   = 0.06     # [m] el pie pasa esta distancia por ENCIMA del borde del escalon
M_ANTES           = 0.07     # [m] zona prohibida de aterrizaje antes del borde (contrahuella)
M_DESPUES         = 0.08     # [m] zona prohibida de aterrizaje despues del borde (no pisar el filo)
V_ALTURA_MAX      = 0.05     # [m/s] velocidad maxima de subida/bajada del cuerpo
ETA_AVANCE        = 0.85     # eficiencia supuesta (avance real / comandado) para predecir el aterrizaje
SWAY_K_ESC        = 1.00     # factor sobre el balanceo del CoG de prueba_opti (>1 = mas margen de estabilidad)
X_LIM_ESC         = 0.22     # [m] recorrido maximo del pie respecto al nominal (en prueba_opti ~0.11-0.14)
PAUSA_ESCALON     = 3.0      # [s] pausa con las 4 patas apoyadas cuando el robot ya esta completo en el escalon
MARGEN_COMPLETO   = 0.10     # [m] el pie trasero debe estar al menos esto pasado el borde
T_MAX_SIM         = 900.0    # [s] limite de seguridad
ROLL_MAX, PITCH_MAX = 0.60, 0.70   # [rad] si se pasa, se aborta (caida)
MOSTRAR_AL_FINAL  = False
CARPETA_SALIDA    = os.path.dirname(os.path.abspath(__file__))

PAR = dict(holgura=HOLGURA_ESCALON, m_antes=M_ANTES, m_despues=M_DESPUES, v_alt=V_ALTURA_MAX,
           eta=ETA_AVANCE, x_lim=X_LIM_ESC, sway_k=SWAY_K_ESC)


def configurar_marcha():
    """Fija en prueba_opti los parametros de marcha (Marcha, postura_nominal y calcular_sway los leen de ahi)."""
    po.ALTURA_CUERPO = ALTURA_CUERPO_ESC
    po.LARGO_PASO = LARGO_PASO_ESC
    po.ALTURA_PASO = ALTURA_PASO_ESC
    po.T_CICLO = T_CICLO_ESC
    po.DUTY = DUTY_ESC
    po.S_CAP = max(po.S_CAP, LARGO_PASO_ESC)


# #####
#  TERRENO
# #######3333
class Terreno:
    """Escalones como cajas (x_min, x_max, altura) sobre el piso. Altura = f(x mundo)."""

    def __init__(self, cajas):
        self.cajas = sorted((float(a), float(b), float(h)) for a, b, h in cajas)
        xs = []                                # fronteras de las cajas; las que difieren < 1 mm son la misma
        for x in sorted([c[0] for c in self.cajas] + [c[1] for c in self.cajas]):
            if not xs or x - xs[-1] > 1e-3: xs.append(x)
        self.bordes = []                       # (x, h_izq, h_der)
        for xe in xs:
            hl, hr = self.altura(xe - 2e-3), self.altura(xe + 2e-3)
            if abs(hr - hl) > 1e-3: self.bordes.append((xe, hl, hr))
        self.subidas = [b for b in self.bordes if b[2] > b[1]]     # bordes donde el terreno SUBE
        self.niveles = [b[2] for b in self.subidas]                # altura de cada escalon

    @classmethod
    def desde_lista(cls, lista):
        return cls(lista)

    @classmethod
    def desde_mundo(cls, robot, prefijo='ESCALON_', n_max=20):
        cajas = []
        for i in range(1, n_max + 1):
            nodo = robot.getFromDef(f"{prefijo}{i}")
            if nodo is None: continue
            tr = nodo.getField('translation').getSFVec3f()
            size = nodo.getField('boundingObject').getSFNode().getField('size').getSFVec3f()
            cajas.append((tr[0] - size[0] / 2, tr[0] + size[0] / 2, tr[2] - size[2] / 2, tr[2] + size[2] / 2))
        if not cajas:
            print("AVISO: el mundo no tiene DEF ESCALON_n; uso ESCALONES_DEFECTO.")
            return cls(ESCALONES_DEFECTO)
        z_piso = min(c[2] for c in cajas)
        return cls([(a, b, zt - z_piso) for a, b, zb, zt in cajas])

    def altura(self, x):
        h = 0.0
        for a, b, hh in self.cajas:
            if a <= x <= b and hh > h: h = hh
        return h

    def candidatos(self, x, m_antes, m_despues):
        """Desplazamientos dx (preferidos primero) para que el aterrizaje x+dx quede fuera de toda zona prohibida."""
        for xe, hl, hr in self.bordes:
            lo, hi = (xe - m_antes, xe + m_despues) if hr > hl else (xe - m_despues, xe + m_antes)
            if lo < x < hi:
                adel, atras = hi - x, lo - x
                return [adel, atras] if adel <= abs(atras) + 0.02 else [atras, adel]
        return [0.0]

    def en_zona_prohibida(self, x, m_antes, m_despues, tol=0.0):
        for xe, hl, hr in self.bordes:
            lo, hi = (xe - m_antes, xe + m_despues) if hr > hl else (xe - m_despues, xe + m_antes)
            if lo + tol < x < hi - tol: return True
        return False

    def borde_entre(self, x0, x1):
        for xe, hl, hr in self.subidas:
            if x0 < xe < x1: return xe
        return None

    def resumen(self):
        s = "[TERRENO] " + " | ".join(f"borde x={x:+.2f} m -> {h:.2f} m" for x, _, h in self.subidas)
        return s



#  MARCHA CON TERRENO 
class MarchaEscalon(po.Marcha):
    def __init__(self, nominal, sway, terreno, par=PAR):
        super().__init__(nominal, sway)
        self.terr, self.par = terreno, par
        L = list(nominal)
        self.pos, self.R, self.dt_real = np.zeros(3), np.eye(3), 0.002
        self.h_plant = {l: 0.0 for l in L}     # altura del terreno bajo el pie apoyado (sobre el piso)
        self.h_fin = {l: 0.0 for l in L}       # altura del terreno donde aterrizara el balanceo en curso
        self.asc = {l: False for l in L}
        self.s_a = {l: 0.3 for l in L}; self.s_b = {l: 0.7 for l in L}
        self.x_tgt = {l: 0.0 for l in L}
        self.h_ref = 0.0                       # altura (sobre el piso) a la que "esta parado" el cuerpo
        self.x_lim = par['x_lim']
        self._fac = 1.0
        self.aterrizajes = []                  # (t, pata, x_mundo, altura)
        self._hist = deque(); self._x_prev = None     # (dx, dt) del cuerpo mientras la marcha corre
        self.reajustes = 0

    #  utilidades -
    def _sway_en(self, t):
        s = np.zeros(2)
        for l in self.nom: s += self._peso_sway((t / po.T_CICLO - po.FASE_PATA[l]) % 1.0) * self.sway[l]
        return s * self._fac

    def _xw(self, p_cuerpo):
        return float(self.pos[0] + self.R[0] @ p_cuerpo)

    def en_hueco(self, t):
        """True si ninguna pata esta en balanceo (las 4 apoyadas): momento seguro para congelar la marcha."""
        return all((t / po.T_CICLO - po.FASE_PATA[l]) % 1.0 >= self.sw for l in self.nom)

    def todas_apoyadas_en(self, h, tol=2e-3):
        return all((not self.en_bal[l]) and abs(self.h_plant[l] - h) < tol for l in self.nom)

    def _medir_avance(self, dt_g):
        """Velocidad media REAL del cuerpo en el ultimo ciclo de marcha (ignora las pausas)."""
        if self._x_prev is not None and dt_g > 0.0:
            self._hist.append((float(self.pos[0] - self._x_prev), dt_g))
            while len(self._hist) > 1 and sum(d for _, d in self._hist) > po.T_CICLO:
                self._hist.popleft()
        self._x_prev = float(self.pos[0])

    def _v_est(self, S_i, T_ap):
        T = sum(d for _, d in self._hist)
        if T >= 0.9 * po.T_CICLO and S_i > 1e-6:
            return max(0.0, sum(x for x, _ in self._hist) / T)
        return (S_i / T_ap) * self.par['eta']          # arranque: aun no hay ciclo medido

    def _actualizar_href(self):
        obj = float(np.mean([self.h_fin[l] if self.en_bal[l] else self.h_plant[l] for l in self.nom]))
        m = self.par['v_alt'] * self.dt_real
        self.h_ref += float(np.clip(obj - self.h_ref, -m, m))

    #  planificacion del aterrizaje (al empezar cada balanceo) 
    def _planear(self, leg, t, S_i, sway_now, T_sw, T_ap):
        P, nom = self.par, self.nom[leg]
        x_nat = S_i / 2.0                                         # destino "natural" (como Marcha)
        # Los pies apoyados estan fijos en el mundo: si el sway cambia en dsway, el CUERPO se desplaza -dsway.
        # Por eso en el mundo el sway del instante de aterrizaje se cancela y solo cuenta el sway ACTUAL.
        p_land = np.array([nom[0] + x_nat + sway_now[0], nom[1] + self.y[leg] + sway_now[1], nom[2]])
        xw_land = self.pos[0] + self._v_est(S_i, T_ap) * T_sw + float(self.R[0] @ p_land)
        cands = self.terr.candidatos(xw_land, P['m_antes'], P['m_despues'])
        dx = next((c for c in cands if abs(x_nat + c) <= self.x_lim), cands[0])
        x_tgt = float(np.clip(x_nat + dx, -self.x_lim, self.x_lim))
        if abs(x_tgt - x_nat) > 1e-9: self.reajustes += 1
        xw_land += x_tgt - x_nat
        self.x_tgt[leg] = x_tgt
        h0, h1 = self.h_plant[leg], self.terr.altura(xw_land)
        self.h_fin[leg] = h1
        self.asc[leg] = h1 > h0 + 0.02
        if self.asc[leg]:
            p0 = np.array([nom[0] + self.x[leg] + sway_now[0], nom[1] + self.y[leg] + sway_now[1], nom[2]])
            xw0 = self._xw(p0)
            e = self.terr.borde_entre(xw0, xw_land)
            f = 0.5 if e is None else float(np.clip((e - xw0) / max(xw_land - xw0, 1e-6), 0.05, 0.95))
            s_c = math.acos(1.0 - 2.0 * f) / math.pi              # instante (0..1) en que cruza el borde
            self.s_a[leg] = float(np.clip(0.5 * s_c, 0.12, 0.40))       # ya arriba antes de llegar al borde
            self.s_b[leg] = float(np.clip(s_c + 0.12, self.s_a[leg] + 0.10, 0.85))

    def _altura_pie(self, leg, s, rampa):
        """Altura (sobre el piso) del pie durante el balanceo."""
        h0, h1, hol = self.h_plant[leg], self.h_fin[leg], self.par['holgura']
        if self.asc[leg]:
            top, sa, sb = h1 + hol, self.s_a[leg], self.s_b[leg]
            if s < sa: return h0 + (top - h0) * 0.5 * (1.0 - math.cos(math.pi * s / sa))
            if s <= sb: return top
            return h1 + hol * 0.5 * (1.0 + math.cos(math.pi * (s - sb) / (1.0 - sb)))
        ease = 0.5 * (1.0 - math.cos(math.pi * s))
        return h0 + (h1 - h0) * ease + po.ALTURA_PASO * rampa ** 2 * po.perfil_elevacion(s)

    #  paso de marcha (mismas ecuaciones que Marcha.paso, con terreno) 
    def paso(self, t, dt, S, omega, rampa, c_roll, c_pitch, sway_k=1.0):
        obj, info = {}, {}
        fases = {l: (t / po.T_CICLO - po.FASE_PATA[l]) % 1.0 for l in self.nom}
        self._fac = min(1.0, 3.0 * rampa) * sway_k * self.par.get('sway_k', 1.0)
        sway = np.zeros(2)
        for l in self.nom: sway += self._peso_sway(fases[l]) * self.sway[l]
        sway *= self._fac
        T_ap, T_sw = po.DUTY * po.T_CICLO, self.sw * po.T_CICLO
        self._medir_avance(dt)
        self._actualizar_href()
        for leg in self.nom:
            left = 'left' in leg
            u = fases[leg]
            y_i, x_i = self.nom[leg][1], self.nom[leg][0]
            S_i = max(0.0, S - omega * y_i * T_ap)
            vy_i = -omega * x_i
            if u < self.sw:
                s = u / self.sw
                if not self.en_bal[leg]:
                    self.en_bal[leg] = True
                    self.x_ini[leg], self.y_ini[leg] = self.x[leg], self.y[leg]
                    self._planear(leg, t, S_i, sway, T_sw, T_ap)
                ease = 0.5 * (1.0 - math.cos(math.pi * s))
                self.x[leg] = (self.x_ini[leg] + (self.x_tgt[leg] - self.x_ini[leg]) * ease
                               - (S_i / T_ap) * T_sw * (s - ease))
                self.y[leg] = (self.y_ini[leg] + (-vy_i * T_ap / 2.0 - self.y_ini[leg]) * ease
                               + vy_i * T_sw * (s - ease))
                hf, swing = self._altura_pie(leg, s, rampa), True
            else:
                if self.en_bal[leg]:                               # toque de suelo
                    self.en_bal[leg] = False
                    self.h_plant[leg] = self.h_fin[leg]
                    xw = self._xw(self.nom[leg] + np.array([self.x[leg] + sway[0], self.y[leg] + sway[1], 0.0]))
                    self.aterrizajes.append((t, leg, xw, self.h_plant[leg]))
                self.x[leg] -= S_i / T_ap * dt
                self.y[leg] += vy_i * dt
                hf, swing = self.h_plant[leg], False
            self.x[leg] = float(np.clip(self.x[leg], -self.x_lim, self.x_lim))
            self.y[leg] = float(np.clip(self.y[leg], -po.Y_LIM_GIRO, po.Y_LIM_GIRO))
            dz = (c_roll if left else -c_roll) + (-c_pitch if 'front' in leg else c_pitch)
            p = self.nom[leg] + np.array([self.x[leg] + sway[0], self.y[leg] + sway[1], (hf - self.h_ref) + dz])
            obj[leg] = p
            info[leg] = dict(u=u, swing=swing, x=self.x[leg], y=self.y[leg], hf=hf, xw=self._xw(p))
        return obj, info


#  MISION: "un escalon completo, despues el siguiente"
class Mision:
    def __init__(self, terreno, marcha, pausa=PAUSA_ESCALON, margen=MARGEN_COMPLETO):
        self.terr, self.marcha, self.pausa, self.margen = terreno, marcha, pausa, margen
        self.k = 0                      # escalones ya completados
        self.estado = 'AVANZA'          # AVANZA -> PAUSA_PENDIENTE -> PAUSA -> AVANZA ...
        self.t_pausa = 0.0
        self.fin = False
        self.eventos = []               # (t_sim, texto)

    def actualizar(self, t_sim, t_gait, xs_pies):
        """Devuelve True si la marcha debe estar congelada en este instante."""
        n = len(self.terr.subidas)
        if self.estado == 'AVANZA' and self.k < n:
            xe, _, h = self.terr.subidas[self.k]
            if self.marcha.todas_apoyadas_en(h) and min(xs_pies) >= xe + self.margen:
                self.estado = 'PAUSA_PENDIENTE'
        if self.estado == 'PAUSA_PENDIENTE' and self.marcha.en_hueco(t_gait):
            self.estado, self.t_pausa = 'PAUSA', t_sim
            self.eventos.append((t_sim, f"escalon {self.k + 1}/{n} COMPLETO (h={self.terr.subidas[self.k][2]:.2f} m)"))
            print(f"  [t={t_sim:6.1f}s] -> escalon {self.k + 1}/{n} completo: el robot esta entero sobre el, pausa {self.pausa:.1f} s")
        if self.estado == 'PAUSA' and t_sim - self.t_pausa >= self.pausa:
            self.k += 1
            self.estado = 'AVANZA'
            if self.k >= n: self.fin = True
        return self.estado == 'PAUSA'


#  MAIN (Webots)
def main():
    robot = po.Supervisor()
    po.TIME_STEP = max(1, int(round(robot.getBasicTimeStep())))
    TS = po.TIME_STEP; dt = TS / 1000.0
    escala_paso = max(1, int(round(32.0 / TS)))
    configurar_marcha()
    spot = po.SpotRobot(robot); self_node = robot.getSelf(); legs = spot.leg_names
    robot.step(TS)
    up = po.detectar_vertical(robot, self_node)
    terreno = Terreno.desde_mundo(robot)
    print(f"[ESCALONES] up={up}  H_cuerpo={ALTURA_CUERPO_ESC} m  paso={LARGO_PASO_ESC} m  ciclo={T_CICLO_ESC} s")
    print(terreno.resumen())
    if po.USAR_TORQUE_FEEDBACK:
        for l in legs: spot.legs[l].habilitar_torque_feedback()
    dx = po.centrar_postura(); nominal, q_nom = po.postura_nominal(dx)
    sway, margenes = po.calcular_sway(nominal, q_nom)
    for l in legs:
        print(f"  sway {po.LEG_KEY[l]}: dx={sway[l][0]*1000:+6.1f} dy={sway[l][1]*1000:+6.1f} margen={margenes[l]*1000:.0f} mm")
    q_cmd = {l: q_nom[l].copy() for l in legs}

    def q_sensores():
        out = {}
        for l in legs:
            v = spot.legs[l].get_sensor_values()
            out[l] = np.array([v.get('abduction', q_cmd[l][0]), v.get('rotation', q_cmd[l][1]),
                               v.get('elbow', q_cmd[l][2])])
        return out

    #  ponerse de pie (igual que main_caminar) -
    q_ini = q_sensores()
    n_lev = max(1, int(po.T_LEVANTAR / dt))
    for k in range(n_lev):
        a = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / n_lev))
        for l in legs:
            q = q_ini[l] + (q_nom[l] - q_ini[l]) * a
            spot.set_leg(l, *q, velocity=po.velocidad_ajustada(q, po._q_pata(spot, l), dt, spot.legs[l].max_velocity))
        if robot.step(TS) == -1: return
    for _ in range(int(po.T_ASENTAR / dt)):
        if robot.step(TS) == -1: return
    pos, R, com = po.leer_estado(self_node)
    marco = po.MarcoReferencia(com, R[:, 0], up)
    if abs(float(marco.d @ np.array([1.0, 0.0, 0.0]))) < 0.95:
        print("AVISO: el robot NO mira hacia +X; los escalones del mundo estan definidos a lo largo de +X.")

    #  controladores y marcha --
    pid_lat, pid_rumbo = po.PID(**po.PID_LAT), po.PID(**po.PID_RUMBO)
    pid_roll, pid_pitch = po.PID(**po.PID_ROLL), po.PID(**po.PID_PITCH)
    marcha = MarchaEscalon(nominal, sway, terreno)
    mision = Mision(terreno, marcha)
    OMEGA_POR_U = 2.0 * po.LARGO_PASO / (po.DUTY * po.T_CICLO * (nominal['front left'][1] - nominal['front right'][1]))
    from collections import deque
    n_fl = max(1, int(round(po.FILTRO_LATERAL_CICLOS * po.T_CICLO / dt)))
    n_fa = max(1, int(round(po.FILTRO_ACTITUD_CICLOS * po.T_CICLO / dt)))
    buf_lat, buf_roll, buf_pitch = deque(maxlen=n_fl), deque(maxlen=n_fa), deque(maxlen=n_fa)
    psi_f = u_ctrl = 0.0
    pies_mundo = {}
    peso = po.MASA_ROBOT * po.G
    log = dict(t=[], x=[], z=[], roll=[], pitch=[], margen=[], h_ref=[], estado=[], e_lat=[],
               pie_x={l: [] for l in legs}, pie_z={l: [] for l in legs})
    trazas = {l: po.TrazaWebots(robot, f"ESC_{po.LEG_KEY[l]}", po.COLORES_RGB[l],
                                po.pie_a_mundo(self_node, po.cinematica_directa(*q_nom[l], left='left' in l), l),
                                int(T_MAX_SIM / dt / (po.TRAZA_CADA * escala_paso)) + 5) for l in legs}
    ik_fallos, t_gait, abortado = 0, 0.0, False
    n_max = int(T_MAX_SIM / dt)
    print(f"\nSubiendo {len(terreno.subidas)} escalones ...")
    for k in range(n_max):
        t_sim = k * dt
        pos, R, com = po.leer_estado(self_node)
        roll, pitch, psi = po.actitud_y_rumbo(R, up, marco)
        com_r = marco.a_ref(com); e_lat = com_r[1]; q_real = q_sensores()
        # lazo lateral / rumbo / actitud (mismo esquema que main_caminar)
        buf_lat.append(e_lat)
        if len(buf_lat) == buf_lat.maxlen:
            psi_ref = -pid_lat.update(float(np.mean(buf_lat)), dt)
        else:
            psi_ref = 0.0
        psi_f = psi
        u_cmd = pid_rumbo.update(psi_ref - psi_f, dt)
        u_ctrl += float(np.clip(u_cmd - u_ctrl, -po.U_MAX_VEL * dt, po.U_MAX_VEL * dt))
        buf_roll.append(roll); buf_pitch.append(pitch)
        if po.ACTITUD_ACTIVA and len(buf_roll) == buf_roll.maxlen:
            c_roll = pid_roll.update(float(np.mean(buf_roll)), dt)
            c_pitch = pid_pitch.update(float(np.mean(buf_pitch)), dt)
        else:
            c_roll = c_pitch = 0.0
        # pies medidos (para la mision)
        for l in legs:
            pies_mundo[l] = po.pie_a_mundo(self_node, po.cinematica_directa(*q_real[l], left='left' in l), l)
        congelar = mision.actualizar(t_sim, t_gait, [pies_mundo[l][0] for l in legs])
        if mision.fin: break
        # marcha
        rampa = min(1.0, t_gait / (po.CICLOS_RAMPA * po.T_CICLO)); rampa = 0.5 * (1.0 - math.cos(math.pi * rampa))
        marcha.pos, marcha.R, marcha.dt_real = pos, R, dt
        dt_g = 0.0 if congelar else dt
        obj, info = marcha.paso(t_gait, dt_g, po.LARGO_PASO * rampa, u_ctrl * OMEGA_POR_U, rampa, c_roll, c_pitch)
        if not congelar: t_gait += dt
        # margen de estabilidad (con las patas apoyadas)
        com_m, _ = po.com_robot_cuerpo(q_real)
        apoyo = [l for l in legs if not info[l]['swing']]
        pies_b = {l: po.a_marco_cuerpo(po.cinematica_directa(*q_real[l], left='left' in l), l) for l in legs}
        margen = po.margen_estabilidad(com_m[:2], [pies_b[l][:2] for l in apoyo])
        # cinematica inversa y comandos
        for l in legs:
            try: q = po.cinematica_inversa(po.cuerpo_a_local(obj[l], l), q_cmd[l], 'left' in l)
            except ValueError: ik_fallos += 1; q = q_cmd[l]
            q_cmd[l] = q
            spot.set_leg(l, *q, velocity=po.velocidad_ajustada(q, q_real[l], dt, spot.legs[l].max_velocity))
        # registro
        log['t'].append(t_sim); log['x'].append(float(pos[0])); log['z'].append(float(com[2]))
        log['roll'].append(roll); log['pitch'].append(pitch); log['margen'].append(margen)
        log['h_ref'].append(marcha.h_ref); log['estado'].append(mision.estado); log['e_lat'].append(e_lat)
        for l in legs:
            log['pie_x'][l].append(float(pies_mundo[l][0])); log['pie_z'][l].append(float(pies_mundo[l][2]))
        if k % (po.TRAZA_CADA * escala_paso) == 0:
            for l in legs: trazas[l].agregar(pies_mundo[l])
        if k % int(5.0 / dt) == 0:
            print(f"  t={t_sim:6.1f}s x={pos[0]:+.2f} z={com[2]:+.3f} h_ref={marcha.h_ref:.3f} "
                  f"escalones={mision.k}/{len(terreno.subidas)} {mision.estado:<15s} "
                  f"roll={math.degrees(roll):+4.1f} pitch={math.degrees(pitch):+4.1f} margen={margen*1000:+4.0f}mm")
        if abs(roll) > ROLL_MAX or abs(pitch) > PITCH_MAX:
            print(f"\n el robot se cayo: roll={math.degrees(roll):.0f} pitch={math.degrees(pitch):.0f} ")
            abortado = True; break
        if robot.step(TS) == -1: break

    #  resultados 
    print("\n RESULTADOS ")
    print(f"Escalones completos: {mision.k}/{len(terreno.subidas)}   IK fallidas: {ik_fallos}   "
          f"aterrizajes reajustados: {marcha.reajustes}")
    if log['t']:
        print(f"Roll max={math.degrees(max(abs(np.array(log['roll'])))):.1f}°  "
              f"Pitch max={math.degrees(max(abs(np.array(log['pitch'])))):.1f}°  "
              f"Margen min={min(log['margen'])*1000:.0f} mm")
        for t_ev, txt in mision.eventos: print(f"  t={t_ev:6.1f}s  {txt}")
        np.savez(os.path.join(CARPETA_SALIDA, 'spot_escalones_log.npz'),
                 t=np.array(log['t']), x=np.array(log['x']), z=np.array(log['z']),
                 roll=np.array(log['roll']), pitch=np.array(log['pitch']), margen=np.array(log['margen']),
                 h_ref=np.array(log['h_ref']),
                 **{f'pie_x_{po.LEG_KEY[l]}': np.array(log['pie_x'][l]) for l in legs},
                 **{f'pie_z_{po.LEG_KEY[l]}': np.array(log['pie_z'][l]) for l in legs})
        graficar(log, terreno, legs)
    if mision.fin and not abortado:
        po.ir_a_home(robot, spot, q_nom, dt)


def graficar(log, terreno, legs, archivo='spot_escalones_resultado.png', mostrar=MOSTRAR_AL_FINAL):
    import matplotlib.pyplot as plt
    t = np.array(log['t'])
    fig, ax = plt.subplots(2, 2, figsize=(13, 8)); ax = ax.ravel()
    xs = np.linspace(min(log['x']) - 0.5, max(log['x']) + 1.0, 600)
    ax[0].fill_between(xs, [terreno.altura(x) for x in xs], -0.02, color='0.8', label='escalones')
    for l in legs: ax[0].plot(log['pie_x'][l], np.array(log['pie_z'][l]) - min(log['pie_z'][legs[0]]),
                              lw=0.8, label=po.LEG_KEY[l])
    ax[0].plot(log['x'], np.array(log['z']) - np.array(log['z'])[0] + 0.0, 'k', lw=1.5, label='CoG (rel.)')
    ax[0].set_xlabel('x mundo [m]'); ax[0].set_ylabel('altura [m]'); ax[0].set_title('Perfil'); ax[0].legend(ncol=3, fontsize=7)
    ax[1].plot(t, np.degrees(log['roll']), label='roll'); ax[1].plot(t, np.degrees(log['pitch']), label='pitch')
    ax[1].set_title('Actitud [°]'); ax[1].set_xlabel('t [s]'); ax[1].legend()
    ax[2].plot(t, np.array(log['margen']) * 1000); ax[2].axhline(0, color='r', lw=0.8)
    ax[2].set_title('Margen de estabilidad [mm]'); ax[2].set_xlabel('t [s]')
    ax[3].plot(t, log['h_ref'], label='h_ref (cuerpo)'); ax[3].plot(t, log['x'], label='x [m]')
    ax[3].set_title('Altura de referencia del cuerpo y avance'); ax[3].set_xlabel('t [s]'); ax[3].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_SALIDA, archivo), dpi=120)
    if mostrar: plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
