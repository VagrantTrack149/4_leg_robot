"""
spot_graficas.py -- registro y gráficas del controlador spot_marcha_cfg (matplotlib).

Figuras ([plots] figures en el cfg):
  3d        trayectoria 3D de pies y CoG (en vivo si live=true) -> spot_3d.png
  control   CoG vs recta / distancia, rumbo, consignas, actitud, margen, cargas, elevación, avance
  cycle     perfil de un ciclo (elevación y avance de cada pata)
  joints    una ventana por articulación: q deseada vs real | error | par medido
  velocity  una ventana por articulación: q̇ deseada vs estimada | error
  hist      histogramas del error de posición y del par medido (+ cajas resumen)
  route     (goto/waypoints) vista superior XY y series de rumbo/distancia/consignas
"""
import math
import os

import numpy as np

PATAS = ['front left', 'front right', 'rear left', 'rear right']
CLAVE = {'front left': 'FL', 'front right': 'FR', 'rear left': 'RL', 'rear right': 'RR'}
COLORES = {'front left': 'b', 'front right': 'r', 'rear left': 'g', 'rear right': 'm'}
NOMBRES_J = ['abducción', 'rotación', 'codo']
ARCH_J = ['abduccion', 'rotacion', 'codo']
CLAVES_PATA = ('q_des', 'q_real', 'qd_des', 'qd_real', 'tau_med', 'carga', 'z', 'obj', 'pie_ref')
CLAVES_GLOBAL = ('com_ref', 'psi', 'psi_des', 'roll', 'pitch', 'margen', 'S', 'omega', 'dist', 'idx')


# ------------------------------------------------------------------------------ registro
def nuevo_log(m, modo):
    log = {'t': [], 'eventos': [], 'modo': modo, '_prev': {p: False for p in PATAS},
           'nominal': {p: m.nominal[p].copy() for p in PATAS}}
    for k in CLAVES_GLOBAL: log[k] = []
    log['pata'] = {p: {k: [] for k in CLAVES_PATA} for p in PATAS}
    return log


def registrar(log, t, glob, patas, nuevos_vuelos):
    log['t'].append(t)
    for k in CLAVES_GLOBAL: log[k].append(glob[k])
    for p in PATAS:
        for k in CLAVES_PATA: log['pata'][p][k].append(patas[p][k])
    for p in nuevos_vuelos: log['eventos'].append((t, p))


def _arr(log, p, k): return np.array(log['pata'][p][k])


def configurar_backend(interactivo):
    """True si matplotlib está disponible. Sin ventanas (Agg) si no hay live ni show_at_end."""
    try:
        import matplotlib
    except ImportError:
        print("[GRAFICAS] AVISO: matplotlib no está instalado en el Python de Webots; sin gráficas.")
        return False
    if not interactivo:
        matplotlib.use('Agg')
    return True


def _plt():
    import matplotlib.pyplot as plt
    return plt


# ------------------------------------------------------------------------------ resumen en consola
def resumen(log, cfg, fallos, nav, pts, pose_ok):
    if len(log['t']) < 2: return
    print("\n===== RESULTADOS =====")
    print(f"Duración: {log['t'][-1]:.1f} s | IK fallidas: {fallos}")
    if pose_ok:
        com = np.array(log['com_ref'])
        print(f"Avance (marco de arranque): x={com[-1,0]:+.3f} m  y={com[-1,1]:+.3f} m  "
              f"recorrido={float(np.sum(np.hypot(*np.diff(com[:, :2], axis=0).T))):.3f} m")
        if log['modo'] == 'straight':
            e = com[:, 1]
            print(f"Lateral CoG: RMS={math.sqrt(float(np.mean(e**2)))*1000:.1f} mm  max={np.max(np.abs(e))*1000:.1f} mm")
        elif pts is not None:
            print(f"Error al último punto: {float(np.hypot(*(com[-1, :2] - pts[-1])))*100:.1f} cm")
    mg = np.array(log['margen']); print(f"Margen de estabilidad mínimo: {np.min(mg)*1000:+.0f} mm")
    print("Secuencia: " + " -> ".join(CLAVE[p] for _, p in log['eventos'][:8]))
    for p in PATAS:
        e = np.degrees(_arr(log, p, 'q_des') - _arr(log, p, 'q_real'))
        rms = np.sqrt(np.mean(e**2, axis=0)); tq = np.abs(_arr(log, p, 'tau_med'))
        tq_txt = "" if not np.isfinite(tq).any() else \
            f"  τ_pico abd={np.nanmax(tq[:,0]):5.1f} rot={np.nanmax(tq[:,1]):5.1f} codo={np.nanmax(tq[:,2]):5.1f} N·m"
        print(f"  {CLAVE[p]}: error q rms abd={rms[0]:.2f}° rot={rms[1]:.2f}° codo={rms[2]:.2f}°{tq_txt}")
    np.savez_compressed(os.path.join(_carpeta_log(cfg), 'spot_marcha_log.npz'),
                        t=np.array(log['t']), com_ref=np.array(log['com_ref']), psi=np.array(log['psi']),
                        S=np.array(log['S']), omega=np.array(log['omega']), margen=mg,
                        **{f"{CLAVE[p]}_{k}": _arr(log, p, k) for p in PATAS for k in ('q_des', 'q_real', 'tau_med')})


def _carpeta_log(cfg):
    d = cfg.plots.output_dir
    here = os.path.dirname(os.path.abspath(__file__))
    d = here if d.lower() in ('here', 'aqui', 'aquí', '.') else (d if os.path.isabs(d) else os.path.join(here, d))
    os.makedirs(d, exist_ok=True); return d


# ------------------------------------------------------------------------------ figura 3D (en vivo y final)
def _set3d(line, arr):
    arr = np.asarray(arr)
    if len(arr) == 0: return
    line.set_data(arr[:, 0], arr[:, 1]); line.set_3d_properties(arr[:, 2])


class Vivo:
    def __init__(self, cfg, pts, L_ref):
        plt = _plt(); from mpl_toolkits.mplot3d import Axes3D  # noqa
        self.cfg, self.pts, self.L_ref = cfg, pts, L_ref
        plt.ion(); self.fig = plt.figure(figsize=(11, 7)); self.ax = self.fig.add_subplot(111, projection='3d')
        ax = self.ax
        if pts is None:
            ax.plot([0, L_ref], [0, 0], [0, 0], 'r--', lw=1.5, label='Línea recta ideal'); self.lim = None
        else:
            pp = np.vstack([[0.0, 0.0], pts])
            ax.plot(pp[:, 0], pp[:, 1], np.zeros(len(pp)), 'r--', lw=1.5, label='Ruta a los puntos')
            ax.scatter(pts[:, 0], pts[:, 1], np.zeros(len(pts)), color='r', s=60, marker='x', label='Destino(s)')
            marg = 0.6
            x0, x1 = min(0.0, pts[:, 0].min()) - marg, max(0.0, pts[:, 0].max()) + marg
            y0, y1 = min(0.0, pts[:, 1].min()) - marg, max(0.0, pts[:, 1].max()) + marg
            self.lim = ((x0, x1), (y0, y1))
        self.lineas = {}
        for p in PATAS:
            self.lineas[p], = ax.plot([], [], [], '-', color=COLORES[p], alpha=0.8, lw=1, label=f'Pie {CLAVE[p]}')
        self.lineas['com'], = ax.plot([], [], [], 'k-', lw=2.5, label='CoG')
        self.lineas['com_ground'], = ax.plot([], [], [], '-', color='gray', lw=1.2, label='CoG proyectado')
        ax.set_xlabel('Avance [m]'); ax.set_ylabel('Lateral (izq +) [m]'); ax.set_zlabel('Vertical [m]')
        ax.set_title('Spot: CoG y pies'); ax.legend(loc='upper left', fontsize=7, ncol=2)
        self.fig.tight_layout(); self.fig.canvas.draw(); plt.pause(0.001)

    def actualizar(self, log, pausa=True):
        com = np.array(log['com_ref'])
        if len(com) == 0: return
        _set3d(self.lineas['com'], com)
        g = com.copy(); g[:, 2] = 0.0; _set3d(self.lineas['com_ground'], g)
        for p in PATAS: _set3d(self.lineas[p], _arr(log, p, 'pie_ref'))
        ax = self.ax
        if self.lim is not None:
            (x0, x1), (y0, y1) = self.lim
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(-0.55, 0.15)
            dx, dy = x1 - x0, y1 - y0; ax.set_box_aspect((dx, dy, 0.7 * max(dx, dy) / 2.0))
        else:
            xmax = max(self.L_ref * 0.25, float(com[:, 0].max()) + 0.3)
            ax.set_xlim(-0.3, xmax); ax.set_ylim(-0.35, 0.35); ax.set_zlim(-0.55, 0.15)
            ax.set_box_aspect((xmax + 0.3, 0.7 * (xmax + 0.3) / 3.0 + 0.35, 0.7 * (xmax + 0.3) / 3.0 + 0.35))
        if pausa:
            self.fig.canvas.draw_idle(); _plt().pause(0.001)


# ------------------------------------------------------------------------------ figuras finales
def _guardar(fig, cfg, carpeta, nombre):
    if cfg.plots.save: fig.savefig(os.path.join(carpeta, nombre), dpi=150)


def fig_3d(cfg, log, pts, carpeta, L_ref, vivo):
    v = vivo or Vivo(cfg, pts, min(L_ref, 6.0))
    v.actualizar(log, pausa=False)
    com = np.array(log['com_ref'])
    v.ax.scatter(*com[0], color='green', s=40, label='Inicio'); v.ax.scatter(*com[-1], color='red', s=40, label='Fin')
    if pts is None:
        v.ax.set_title(f"RMS lateral = {math.sqrt(float(np.mean(com[:,1]**2)))*1000:.1f} mm, "
                       f"max = {np.max(np.abs(com[:,1]))*1000:.1f} mm")
    else:
        v.ax.set_title(f"Error final al último punto = {float(np.hypot(*(com[-1,:2]-pts[-1])))*100:.1f} cm")
    v.fig.canvas.draw(); _guardar(v.fig, cfg, carpeta, 'spot_3d.png'); return v.fig


def fig_control(cfg, log, pts, carpeta, tau_max):
    plt = _plt(); t = np.array(log['t']); com = np.array(log['com_ref'])
    T_ap = cfg.gait.duty * cfg.gait.cycle_time
    fig, axs = plt.subplots(4, 2, figsize=(12, 12), sharex=True, num='Control')
    if pts is None:
        axs[0, 0].plot(t, com[:, 1] * 1000, 'k'); axs[0, 0].axhline(0, color='r', ls='--')
        axs[0, 0].set_ylabel('Lateral CoG [mm]'); axs[0, 0].set_title('CoG vs línea recta')
    else:
        axs[0, 0].plot(t, log['dist']); axs[0, 0].axhline(cfg.nav.tolerance, color='r', ls=':')
        axs[0, 0].set_ylabel('Dist. al punto actual [m]'); axs[0, 0].set_title('Distancia al objetivo')
    axs[0, 1].plot(t, np.degrees(log['psi']), label='rumbo real')
    if pts is not None: axs[0, 1].plot(t, np.degrees(log['psi_des']), '--', label='rumbo al objetivo')
    axs[0, 1].set_ylabel('Rumbo [°]'); axs[0, 1].legend(); axs[0, 1].set_title('Rumbo')
    axs[1, 0].plot(t, np.array(log['S']) / T_ap, label='v [m/s]')
    axs[1, 0].plot(t, np.degrees(log['omega']) / 10.0, label='ω [°/s]/10')
    axs[1, 0].set_ylabel('consigna'); axs[1, 0].legend(); axs[1, 0].set_title('Consignas de la marcha')
    axs[1, 1].plot(t, np.degrees(log['roll']), label='roll'); axs[1, 1].plot(t, np.degrees(log['pitch']), label='pitch')
    axs[1, 1].set_ylabel('Actitud [°]'); axs[1, 1].legend(); axs[1, 1].set_title('Estabilidad de actitud')
    axs[2, 0].plot(t, np.array(log['margen']) * 1000, 'g'); axs[2, 0].axhline(0, color='r', ls='--')
    axs[2, 0].set_ylabel('Margen [mm]'); axs[2, 0].set_title('Margen de estabilidad')
    tot = np.zeros(len(t))
    for p in PATAS:
        c = _arr(log, p, 'carga'); tot += c; axs[2, 1].plot(t, c, color=COLORES[p], label=CLAVE[p])
    axs[2, 1].plot(t, tot, 'k:', label='suma'); axs[2, 1].set_ylabel('Carga vertical [N]')
    axs[2, 1].legend(ncol=5, fontsize=7); axs[2, 1].set_title('Reparto de peso por pata')
    for p in PATAS:
        obj = _arr(log, p, 'obj')
        axs[3, 0].plot(t, _arr(log, p, 'z'), color=COLORES[p], label=CLAVE[p])
        axs[3, 1].plot(t, obj[:, 0] - log['nominal'][p][0], color=COLORES[p], label=CLAVE[p])
    axs[3, 0].set_ylabel('Altura [m]'); axs[3, 0].legend(ncol=4, fontsize=7)
    axs[3, 0].set_title(f'Elevación ({cfg.gait.swing_profile})'); axs[3, 0].set_xlabel('t [s]')
    axs[3, 1].set_ylabel('Avance pie [m]'); axs[3, 1].set_xlabel('t [s]'); axs[3, 1].set_title('Avance')
    fig.tight_layout(); _guardar(fig, cfg, carpeta, 'spot_control.png'); return fig


def fig_cycle(cfg, log, carpeta):
    plt = _plt(); t = np.array(log['t']); T = cfg.gait.cycle_time
    t0 = min(2.0 * T, max(0.0, t[-1] - T)); sel = (t >= t0) & (t <= t0 + T)
    if sel.sum() <= 3: return None
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, num='Perfil de un ciclo')
    for p in PATAS:
        obj = _arr(log, p, 'obj')
        a1.plot(t[sel] - t0, _arr(log, p, 'z')[sel] * 1000, color=COLORES[p], lw=2, label=CLAVE[p])
        a2.plot(t[sel] - t0, (obj[sel, 0] - log['nominal'][p][0]) * 1000, color=COLORES[p], lw=2, label=CLAVE[p])
    a1.axhline(0, color='k', lw=1); a1.set_ylabel('Altura [mm]'); a1.legend(ncol=4)
    a1.set_title(f'Un ciclo  T={T}s  duty={cfg.gait.duty}')
    a2.set_ylabel('Avance pie [mm]'); a2.set_xlabel('t [s]'); a2.set_title('Avance')
    fig.tight_layout(); _guardar(fig, cfg, carpeta, 'spot_perfil_ciclo.png'); return fig


def figs_joints(cfg, log, carpeta, tau_max):
    plt = _plt(); t = np.array(log['t']); figs = []
    for j, (name, arch) in enumerate(zip(NOMBRES_J, ARCH_J)):
        fig, axs = plt.subplots(len(PATAS), 3, figsize=(16, 10), sharex=True, num=f'Joint: {name}', squeeze=False)
        fig.suptitle(f'Articulación: {name}  (una fila por pata)', fontsize=13)
        for i, p in enumerate(PATAS):
            c, k = COLORES[p], CLAVE[p]
            qd, qr, tm = _arr(log, p, 'q_des')[:, j], _arr(log, p, 'q_real')[:, j], _arr(log, p, 'tau_med')[:, j]
            e = qd - qr; a0, a1, a2 = axs[i]
            a0.plot(t, qd, '-', color=c, alpha=0.5, label='deseada'); a0.plot(t, qr, '--', color=c, label='real')
            a0.set_ylabel(f'{k}\nq [rad]')
            a1.plot(t, e, color=c, lw=0.8, label=f"rms={np.sqrt(np.mean(e**2)):.4f} rad "
                    f"({math.degrees(np.sqrt(np.mean(e**2))):.2f}°)  max={np.max(np.abs(e)):.4f}")
            a1.axhline(0, color='k', lw=0.5); a1.set_ylabel('e_q [rad]')
            if np.isfinite(tm).any(): a2.plot(t, tm, '--', color='k', lw=0.8, label='τ_med')
            a2.axhline(tau_max, color='r', ls='--', lw=0.7); a2.axhline(-tau_max, color='r', ls='--', lw=0.7)
            a2.set_ylabel('τ [N·m]')
            for a in (a0, a1, a2): a.grid(alpha=0.3)
            a0.legend(fontsize=7, loc='upper right', ncol=2); a1.legend(fontsize=7, loc='upper right')
            a2.legend(fontsize=7, loc='upper right')
            if i == 0:
                a0.set_title('posición (—deseada, --real)'); a1.set_title('error = deseada − real')
                a2.set_title('par medido (torque feedback)')
        for a in axs[-1]: a.set_xlabel('t [s]')
        fig.tight_layout(rect=(0, 0, 1, 0.97)); _guardar(fig, cfg, carpeta, f'spot_joint_{arch}.png'); figs.append(fig)
    return figs


def figs_velocidad(cfg, log, carpeta):
    plt = _plt(); t = np.array(log['t']); figs = []
    for j, (name, arch) in enumerate(zip(NOMBRES_J, ARCH_J)):
        fig, axs = plt.subplots(len(PATAS), 2, figsize=(13, 10), sharex=True, num=f'Velocidad: {name}', squeeze=False)
        fig.suptitle(f'Velocidad articular estimada: {name}', fontsize=13)
        for i, p in enumerate(PATAS):
            c, k = COLORES[p], CLAVE[p]
            qd_d, qd_r = _arr(log, p, 'qd_des')[:, j], _arr(log, p, 'qd_real')[:, j]
            e = qd_d - qd_r; a0, a1 = axs[i]
            a0.plot(t, qd_d, '-', color=c, alpha=0.5, label='deseada'); a0.plot(t, qd_r, '--', color=c, label='estimada')
            a0.set_ylabel(f'{k}\nq̇ [rad/s]')
            a1.plot(t, e, color=c, lw=0.8, label=f"rms={np.sqrt(np.mean(e**2)):.3f}  max={np.max(np.abs(e)):.3f}")
            a1.axhline(0, color='k', lw=0.5); a1.set_ylabel('e_q̇ [rad/s]')
            for a in (a0, a1): a.grid(alpha=0.3)
            a0.legend(fontsize=7, loc='upper right'); a1.legend(fontsize=7, loc='upper right')
            if i == 0:
                a0.set_title('velocidad (—deseada, --estimada)'); a1.set_title('error = deseada − estimada')
        for a in axs[-1]: a.set_xlabel('t [s]')
        fig.tight_layout(rect=(0, 0, 1, 0.97)); _guardar(fig, cfg, carpeta, f'spot_velocidad_{arch}.png'); figs.append(fig)
    return figs


def figs_hist(cfg, log, carpeta, bins=60):
    plt = _plt(); figs = []
    datos = {'q': {p: np.degrees(_arr(log, p, 'q_des') - _arr(log, p, 'q_real')) for p in PATAS},
             'tau': {p: _arr(log, p, 'tau_med') for p in PATAS}}
    for j, (name, arch) in enumerate(zip(NOMBRES_J, ARCH_J)):
        fig, axs = plt.subplots(2, len(PATAS), figsize=(16, 7), num=f'Histograma: {name}', squeeze=False)
        fig.suptitle(f'Distribución — {name}', fontsize=13)
        for i, p in enumerate(PATAS):
            for r, (tipo, unidad, etq) in enumerate([('q', '°', 'error de posición'), ('tau', 'N·m', 'par medido')]):
                e = datos[tipo][p][:, j]; e = e[np.isfinite(e)]; ax = axs[r, i]
                if e.size == 0: continue
                ax.hist(e, bins=bins, color=COLORES[p], alpha=0.65, edgecolor='none')
                mu, rms = e.mean(), np.sqrt(np.mean(e**2))
                ax.axvline(mu, color='k', lw=1.2); ax.axvline(mu - rms, color='k', ls=':'); ax.axvline(mu + rms, color='k', ls=':')
                ax.set_title(f'{CLAVE[p]}  media={mu:+.2f}{unidad}  rms={rms:.2f}{unidad}', fontsize=9)
                ax.set_xlabel(f'{etq} [{unidad}]'); ax.grid(alpha=0.3)
                if i == 0: ax.set_ylabel('muestras')
        fig.tight_layout(rect=(0, 0, 1, 0.95)); _guardar(fig, cfg, carpeta, f'spot_hist_{arch}.png'); figs.append(fig)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), num='Resumen por joint')
    for ax, (tipo, unidad, tit) in zip(axs, [('q', '°', 'error de posición'), ('tau', 'N·m', 'par medido')]):
        w = 0.8 / len(PATAS)
        for i, p in enumerate(PATAS):
            ds = [datos[tipo][p][:, j][np.isfinite(datos[tipo][p][:, j])] for j in range(3)]
            if any(d.size == 0 for d in ds): continue
            pos = np.arange(3) + (i - (len(PATAS) - 1) / 2) * w
            bp = ax.boxplot(ds, positions=pos, widths=w * 0.9, patch_artist=True, showfliers=False)
            for b in bp['boxes']: b.set(facecolor=COLORES[p], alpha=0.6)
            for md in bp['medians']: md.set(color='k')
            ax.plot([], [], color=COLORES[p], lw=6, alpha=0.6, label=CLAVE[p])
        ax.set_xticks(range(3)); ax.set_xticklabels(NOMBRES_J); ax.axhline(0, color='k', lw=0.5)
        ax.set_ylabel(f'[{unidad}]'); ax.set_title(tit); ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=8)
    fig.tight_layout(); _guardar(fig, cfg, carpeta, 'spot_hist_resumen.png'); figs.append(fig)
    return figs


def figs_ruta(cfg, log, nav, pts, carpeta):
    plt = _plt(); t = np.array(log['t']); com = np.array(log['com_ref']); psi = np.array(log['psi'])
    nv = cfg.nav; T_ap = cfg.gait.duty * cfg.gait.cycle_time
    fig, ax = plt.subplots(figsize=(8, 7), num='Ruta XY')
    for p in PATAS:
        pr = _arr(log, p, 'pie_ref'); ax.plot(pr[:, 0], pr[:, 1], color=COLORES[p], lw=0.6, alpha=0.5)
    pp = np.vstack([[0.0, 0.0], pts]); ax.plot(pp[:, 0], pp[:, 1], color='0.45', ls='--', lw=1.5, label='línea entre puntos')
    ax.plot(com[:, 0], com[:, 1], 'b-', lw=1.4, alpha=0.8, label='CoG real'); ax.plot(0, 0, 'go', ms=8, label='inicio')
    ax.plot(pts[:, 0], pts[:, 1], 'rx', ms=12, mew=2, label='destino' if len(pts) == 1 else 'puntos')
    for j, q in enumerate(pts):
        r = nv.tolerance if (j == len(pts) - 1 or nv.stop_at_points) else nv.pass_radius
        ax.add_patch(plt.Circle(q, r, fill=False, color='r', ls=':'))
        if len(pts) > 1: ax.annotate(str(j + 1), q, textcoords='offset points', xytext=(7, 7), color='r', fontsize=11)
    paso = max(1, int(5.0 / (t[1] - t[0])))
    for k in range(0, len(t), paso):
        ax.annotate('', xy=(com[k, 0] + 0.06 * math.cos(psi[k]), com[k, 1] + 0.06 * math.sin(psi[k])),
                    xytext=(com[k, 0], com[k, 1]), arrowprops=dict(arrowstyle='->', color='b', lw=1))
    e_fin = float(np.hypot(*(com[-1, :2] - pts[-1])))
    ax.set_title(f"{'Recorrido de puntos' if len(pts) > 1 else 'Ir a punto'}: error final = {e_fin*100:.1f} cm")
    ax.set_xlabel('x (adelante) [m]'); ax.set_ylabel('y (izquierda) [m]'); ax.axis('equal'); ax.grid(alpha=0.3)
    ax.legend(fontsize=8); fig.tight_layout(); _guardar(fig, cfg, carpeta, 'spot_ruta_xy.png')
    fig2, axs = plt.subplots(4, 1, figsize=(11, 10), sharex=True, num='Ruta: series')
    axs[0].plot(t, np.degrees(psi), label='ψ real'); axs[0].plot(t, np.degrees(log['psi_des']), '--', label='ψ al objetivo')
    axs[0].set_ylabel('rumbo [°]'); axs[0].legend(fontsize=8)
    axs[1].plot(t, log['dist']); axs[1].axhline(nv.tolerance, color='r', ls=':'); axs[1].set_ylabel('dist. al punto actual [m]')
    axs[2].plot(t, np.array(log['idx']) + 1, drawstyle='steps-post'); axs[2].set_ylabel('punto actual')
    axs[3].plot(t, np.array(log['S']) / T_ap, label='v [m/s]'); axs[3].plot(t, np.degrees(log['omega']) / 10.0, label='ω [°/s]/10')
    axs[3].set_ylabel('consigna'); axs[3].set_xlabel('t [s]'); axs[3].legend(fontsize=8)
    for a in axs: a.grid(alpha=0.3)
    fig2.tight_layout(); _guardar(fig2, cfg, carpeta, 'spot_ruta_series.png')
    return [fig, fig2]


def graficar_todo(cfg, log, nav, pts, carpeta, tau_max, L_ref, vivo):
    plt = _plt(); want = cfg.plots.figures; hechas = []
    pose = np.any(np.abs(np.array(log['com_ref'])) > 0) or log['modo'] != 'straight'
    if '3d' in want and pose: hechas.append(fig_3d(cfg, log, pts, carpeta, L_ref, vivo))
    if 'control' in want: hechas.append(fig_control(cfg, log, pts, carpeta, tau_max))
    if 'cycle' in want:
        f = fig_cycle(cfg, log, carpeta); hechas += [f] if f else []
    if 'joints' in want: hechas += figs_joints(cfg, log, carpeta, tau_max)
    if 'velocity' in want: hechas += figs_velocidad(cfg, log, carpeta)
    if 'hist' in want: hechas += figs_hist(cfg, log, carpeta)
    if 'route' in want and pts is not None: hechas += figs_ruta(cfg, log, nav, pts, carpeta)
    if cfg.plots.save: print(f"[GRAFICAS] {len(hechas)} figura(s) guardadas en {carpeta}")
    if cfg.plots.show_at_end:
        plt.ioff(); plt.show()
    else:
        plt.close('all')
