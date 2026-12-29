"""Detector de cuerpo entero para uno o dos jugadores (YOLO11-pose).

Uso rapido:   python detector_cuerpo.py
Teclas:       Q o ESC salir | R reiniciar jugadores | E espejo si/no

Desde otro programa:
    detector = DetectorCuerpo(max_jugadores=2)
    for jugador in detector.procesar(frame, tiempo_en_segundos):
        jugador.id, jugador.puntos["muneca_izq"].xy, jugador.cabeza.giro
"""
from __future__ import annotations

import argparse
import math
import threading
import time
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
MODELO = AQUI.parent / "P4" / "yolo11n-pose.pt"

# Orden de los 17 puntos COCO que devuelve YOLO. Izquierda y derecha son
# siempre las del jugador, no las de la pantalla.
NOMBRES = (
    "nariz", "ojo_izq", "ojo_der", "oreja_izq", "oreja_der",
    "hombro_izq", "hombro_der", "codo_izq", "codo_der",
    "muneca_izq", "muneca_der", "cadera_izq", "cadera_der",
    "rodilla_izq", "rodilla_der", "pie_izq", "pie_der",
)
HUESOS = (
    ("hombro_izq", "hombro_der"), ("cadera_izq", "cadera_der"),
    ("hombro_izq", "cadera_izq"), ("hombro_der", "cadera_der"),
    ("hombro_izq", "codo_izq"), ("codo_izq", "muneca_izq"),
    ("hombro_der", "codo_der"), ("codo_der", "muneca_der"),
    ("cadera_izq", "rodilla_izq"), ("rodilla_izq", "pie_izq"),
    ("cadera_der", "rodilla_der"), ("rodilla_der", "pie_der"),
)
COLORES = {1: (255, 160, 40), 2: (60, 90, 255)}  # BGR


@dataclass
class Punto:
    x: float
    y: float
    confianza: float
    visible: bool

    @property
    def xy(self):
        return (int(round(self.x)), int(round(self.y)))


@dataclass
class Cabeza:
    """giro: grados, 0 = de frente, positivo = hacia SU izquierda, 180 = de espaldas.
    inclinacion: grados, positivo = cabeza ladeada hacia SU hombro izquierdo.
    Ambos valen None cuando la cara no se ve lo suficiente."""
    giro: float | None = None
    inclinacion: float | None = None

    @property
    def direccion(self):
        if self.giro is None:
            return "desconocida"
        if abs(self.giro) > 120:
            return "espaldas"
        if self.giro > 20:
            return "izquierda"
        if self.giro < -20:
            return "derecha"
        return "frente"


@dataclass
class Jugador:
    id: int
    caja: tuple[float, float, float, float]  # x1, y1, x2, y2
    puntos: dict[str, Punto]
    cabeza: Cabeza


# --------------------------------------------------------------- geometria

def estimar_cabeza(xy, visible, dudoso=None):
    """Orientacion de la cabeza a partir de nariz, ojos y orejas.

    xy: (17, 2) en la imagen SIN espejo. Modelo simple de cabeza, tomando como
    unidad la distancia del centro a cada oreja: nariz a 1.4 por delante y ojos
    separados 0.84 entre si. dudoso: puntos poco fiables pero aprovechables; se
    usan para el ojo lejano, que casi no se ve cuando la cabeza esta de lado.
    """
    dudoso = visible if dudoso is None else dudoso
    nariz, ojo_i, ojo_d, oreja_i, oreja_d = range(5)
    if not visible[nariz]:
        if visible[oreja_i] and visible[oreja_d] and not (visible[ojo_i] or visible[ojo_d]):
            return Cabeza(180.0, None)
        return Cabeza()

    # Eje horizontal de la cabeza: del lado derecho del jugador al izquierdo.
    inclinacion = None
    for izq, der in ((oreja_i, oreja_d), (ojo_i, ojo_d)):
        if visible[izq] and visible[der]:
            dx, dy = xy[izq] - xy[der]
            if dx > 0:
                angulo = math.degrees(math.atan2(dy, dx))
                if abs(angulo) < 60:
                    inclinacion = angulo
                    break
    a = math.radians(inclinacion or 0.0)
    pos = xy[:5] @ np.array([math.cos(a), math.sin(a)])

    if visible[oreja_i] and visible[oreja_d]:
        mitad = (pos[oreja_i] - pos[oreja_d]) / 2
        avance = pos[nariz] - (pos[oreja_i] + pos[oreja_d]) / 2
        giro = math.degrees(math.atan2(avance / 1.4, max(mitad, 0.0)))
    elif visible[oreja_i] or visible[oreja_d]:
        # Solo se ve una oreja: la cabeza gira hacia el lado contrario.
        signo = 1 if visible[oreja_d] else -1
        oreja = oreja_d if signo == 1 else oreja_i
        largo = signo * (pos[nariz] - pos[oreja])
        if largo <= 1e-6:
            return Cabeza()
        ojos = pos[ojo_i] - pos[ojo_d] if dudoso[ojo_i] and dudoso[ojo_d] else 0.0
        proporcion = max(ojos, 0.0) / largo
        giro = 90.0 if proporcion < 1e-3 else math.degrees(
            math.atan(max(0.84 / proporcion - 1, 0.0) / 1.4))
        giro *= signo
    else:
        return Cabeza(None, inclinacion)
    return Cabeza(giro, inclinacion)


class FiltroOneEuro:
    """Quita el temblor en reposo sin meter retraso en movimientos rapidos."""

    def __init__(self, corte_min=1.5, beta=5.0):
        self.corte_min, self.beta = corte_min, beta
        self.x = self.t = None
        self.v = 0.0

    @staticmethod
    def _alfa(corte, dt):
        r = 2 * math.pi * corte * dt
        return r / (r + 1)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        if self.t is None or t - self.t > 0.3:  # nuevo o perdido un rato
            self.x, self.v, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.v = self.v + self._alfa(1.0, dt) * ((x - self.x) / dt - self.v)
        corte = self.corte_min + self.beta * float(np.linalg.norm(self.v))
        self.x = self.x + self._alfa(corte, dt) * (x - self.x)
        self.t = t
        return self.x


# ------------------------------------------------------------- seguimiento

@dataclass
class _Plaza:
    """Sitio de un jugador. Se le guarda un momento si deja de verse."""
    id: int
    centro: np.ndarray | None = None
    velocidad: np.ndarray = field(default_factory=lambda: np.zeros(2))
    tam: float = 0.0
    visto: float = 0.0
    filtros: dict = field(default_factory=dict)

    def predecir(self, t):
        return self.centro + self.velocidad * min(t - self.visto, 0.3)

    def actualizar(self, centro, tam, t):
        if self.centro is not None:
            dt = max(t - self.visto, 1e-3)
            self.velocidad = 0.5 * self.velocidad + 0.5 * (centro - self.centro) / dt
        self.centro, self.tam, self.visto = centro, tam, t


class SeguidorJugadores:
    """Decide que persona detectada es el jugador 1 y cual el 2."""

    def __init__(self, max_jugadores=2, espera=1.5, tam_min=0.2):
        self.max_jugadores, self.espera, self.tam_min = max_jugadores, espera, tam_min
        self.reiniciar()

    def reiniciar(self):
        self.plazas = [_Plaza(i + 1) for i in range(self.max_jugadores)]

    def asignar(self, centros, tams, t, alto, espejo=False):
        """Devuelve [(plaza, indice_de_deteccion)]."""
        for i, p in enumerate(self.plazas):
            if p.centro is not None and t - p.visto > self.espera:
                self.plazas[i] = _Plaza(p.id)

        activas = [p for p in self.plazas if p.centro is not None]
        mejor, mejor_clave = [], (0, 0.0)
        opciones = list(range(len(centros))) + [None] * len(activas)
        for combinacion in set(permutations(opciones, len(activas))):
            pares, coste = [], 0.0
            for p, j in zip(activas, combinacion):
                if j is None:
                    continue
                d = np.linalg.norm(centros[j] - p.predecir(t)) / max(p.tam, 1.0)
                if d > 0.6:
                    break
                pares.append((p, j))
                coste += d
            else:
                # Primero, cuantos mas jugadores mejor; despues, menos distancia.
                if (-len(pares), coste) < mejor_clave:
                    mejor, mejor_clave = pares, (-len(pares), coste)

        usados = {j for _, j in mejor}
        libres = [p for p in self.plazas if p.centro is None]
        # Entran los mas grandes (los mas cercanos), no la gente del fondo.
        nuevos = sorted((j for j in range(len(centros))
                         if j not in usados and tams[j] >= self.tam_min * alto),
                        key=lambda j: -tams[j])[:len(libres)]
        # Si entran a la vez, el 1 es el que esta a la izquierda en pantalla.
        nuevos.sort(key=lambda j: centros[j][0], reverse=espejo)
        pares = mejor + list(zip(libres, nuevos))
        for p, j in pares:
            p.actualizar(centros[j], tams[j], t)
        return sorted(pares, key=lambda par: par[0].id)


# ---------------------------------------------------------------- detector

class DetectorCuerpo:
    def __init__(self, modelo=MODELO, max_jugadores=2, imgsz=480,
                 conf_persona=0.4, conf_punto=0.5, espejo=True):
        if max_jugadores not in (1, 2):
            raise ValueError("max_jugadores debe ser 1 o 2")
        if not Path(modelo).exists():
            raise FileNotFoundError(f"No encuentro el modelo: {modelo}")
        from ultralytics import YOLO
        self.yolo = YOLO(str(modelo))
        self.imgsz, self.conf_persona, self.conf_punto = imgsz, conf_persona, conf_punto
        self.espejo = espejo
        self.seguidor = SeguidorJugadores(max_jugadores)

    def reiniciar(self):
        self.seguidor.reiniciar()

    def procesar(self, frame, t=None):
        """Analiza un frame ORIGINAL (sin voltear) y devuelve de 0 a 2 Jugador.

        Con espejo=True las coordenadas ya corresponden a cv2.flip(frame, 1).
        No hay que voltear antes: YOLO confundiria la izquierda y la derecha.
        """
        t = time.perf_counter() if t is None else t
        alto, ancho = frame.shape[:2]
        r = self.yolo.predict(frame, imgsz=self.imgsz, conf=self.conf_persona,
                              classes=[0], verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            cajas, kps = np.zeros((0, 4)), np.zeros((0, 17, 3))
        else:
            cajas = r.boxes.xyxy.cpu().numpy().astype(float)
            kps = r.keypoints.data.cpu().numpy().astype(float)

        centros, tams = [], []
        for caja, kp in zip(cajas, kps):
            torso = kp[[5, 6, 11, 12]]
            torso = torso[torso[:, 2] >= self.conf_punto]
            centros.append(torso[:, :2].mean(axis=0) if len(torso) >= 2
                           else np.array([(caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2]))
            tams.append(max(caja[2] - caja[0], caja[3] - caja[1]))

        pares = self.seguidor.asignar(centros, tams, t, alto, self.espejo)
        return [self._crear_jugador(p, cajas[j], kps[j], t, ancho, alto) for p, j in pares]

    def _crear_jugador(self, plaza, caja, kp, t, ancho, alto):
        xy, conf = kp[:, :2].copy(), kp[:, 2]
        visible = conf >= self.conf_punto
        dudoso = conf >= min(0.2, self.conf_punto)
        for i in np.flatnonzero(dudoso):
            filtro = plaza.filtros.setdefault(i, FiltroOneEuro())
            xy[i] = filtro(xy[i] / alto, t) * alto

        cabeza = estimar_cabeza(xy, visible, dudoso)
        if self.espejo:
            xy[:, 0] = ancho - 1 - xy[:, 0]
            caja = np.array([ancho - 1 - caja[2], caja[1], ancho - 1 - caja[0], caja[3]])

        puntos = {n: Punto(float(xy[i, 0]), float(xy[i, 1]), float(conf[i]), bool(visible[i]))
                  for i, n in enumerate(NOMBRES)}
        # Orejas y ojos marcan el centro de la cabeza mejor que la nariz sola.
        puntos["cabeza"] = (self._medio(puntos, ("oreja_izq", "oreja_der"), 2)
                            or self._medio(puntos, NOMBRES[:5], 1)
                            or Punto(puntos["nariz"].x, puntos["nariz"].y, 0.0, False))
        puntos["ingle"] = (self._medio(puntos, ("cadera_izq", "cadera_der"), 2)
                           or Punto((puntos["cadera_izq"].x + puntos["cadera_der"].x) / 2,
                                    (puntos["cadera_izq"].y + puntos["cadera_der"].y) / 2,
                                    0.0, False))
        return Jugador(plaza.id, tuple(float(v) for v in caja), puntos, cabeza)

    @staticmethod
    def _medio(puntos, nombres, minimo):
        ps = [puntos[n] for n in nombres if puntos[n].visible]
        if len(ps) < minimo:
            return None
        return Punto(sum(p.x for p in ps) / len(ps), sum(p.y for p in ps) / len(ps),
                     min(p.confianza for p in ps), True)


# ------------------------------------------------------------------ dibujo

PUNTOS_DIBUJO = ("cabeza", "codo_izq", "codo_der", "muneca_izq", "muneca_der", "ingle",
                 "rodilla_izq", "rodilla_der", "pie_izq", "pie_der")


def dibujar(imagen, jugadores, etiquetas=True):
    """Dibuja esqueletos sobre la imagen (ya volteada si se usa espejo)."""
    e = max(imagen.shape[0] / 720, 0.5)
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    for j in jugadores:
        color = COLORES[j.id]
        for a, b in HUESOS:
            pa, pb = j.puntos[a], j.puntos[b]
            if pa.visible and pb.visible:
                cv2.line(imagen, pa.xy, pb.xy, color, max(1, int(4 * e)), cv2.LINE_AA)
        for nombre in PUNTOS_DIBUJO:
            p = j.puntos[nombre]
            if not p.visible:
                continue
            cv2.circle(imagen, p.xy, int(8 * e), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(imagen, p.xy, int(5 * e), color, -1, cv2.LINE_AA)
            if etiquetas:
                pos = (p.xy[0] + int(10 * e), p.xy[1] - int(6 * e))
                cv2.putText(imagen, nombre, pos, fuente, 0.45 * e, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(imagen, nombre, pos, fuente, 0.45 * e, (255, 255, 255), 1, cv2.LINE_AA)
        cabeza, nariz = j.puntos["cabeza"], j.puntos["nariz"]
        if cabeza.visible and nariz.visible:
            fin = (int(3 * nariz.x - 2 * cabeza.x), int(3 * nariz.y - 2 * cabeza.y))
            cv2.arrowedLine(imagen, cabeza.xy, fin, (0, 255, 255), max(1, int(3 * e)),
                            cv2.LINE_AA, tipLength=0.3)
        texto = f"JUGADOR {j.id} - mira: {j.cabeza.direccion}"
        if j.cabeza.giro is not None:
            texto += f" ({j.cabeza.giro:+.0f})"
        x, y = max(int(j.caja[0]), 5), max(int(j.caja[1]) - int(10 * e), int(24 * e))
        cv2.putText(imagen, texto, (x, y), fuente, 0.65 * e, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(imagen, texto, (x, y), fuente, 0.65 * e, color, 2, cv2.LINE_AA)
    return imagen


# ---------------------------------------------------------------- programa

class Camara:
    """Lee la camara en un hilo para trabajar siempre con el ultimo frame."""

    def __init__(self, indice, ancho=1280, alto=720):
        self.cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(indice)
        if not self.cap.isOpened():
            raise RuntimeError(f"No puedo abrir la camara {indice}. Prueba con --fuente 1 "
                               "y cierra otros programas que la usen.")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
        self.nuevo = threading.Condition()
        self.frame, self.t, self.activa = None, 0.0, True
        self.hilo = threading.Thread(target=self._leer, daemon=True)
        self.hilo.start()

    def _leer(self):
        while self.activa:
            ok, frame = self.cap.read()
            with self.nuevo:
                if ok:
                    self.frame, self.t = frame, time.perf_counter()
                else:
                    self.activa = False
                self.nuevo.notify()

    def leer(self):
        with self.nuevo:
            self.nuevo.wait_for(lambda: self.frame is not None or not self.activa, timeout=5)
            frame, self.frame = self.frame, None
            return frame, self.t

    def cerrar(self):
        self.activa = False
        self.hilo.join(timeout=2)
        self.cap.release()


class Archivo:
    """Video o imagen, para probar sin camara."""

    def __init__(self, ruta):
        self.cap = cv2.VideoCapture(str(ruta))
        if not self.cap.isOpened():
            raise RuntimeError(f"No puedo abrir {ruta}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.n = 0

    def leer(self):
        ok, frame = self.cap.read()
        self.n += 1
        return (frame if ok else None), self.n / self.fps

    def cerrar(self):
        self.cap.release()


def main():
    ap = argparse.ArgumentParser(description="Detector de cuerpo entero para 1 o 2 jugadores")
    ap.add_argument("--fuente", default="0", help="numero de camara, video o imagen")
    ap.add_argument("--jugadores", type=int, choices=(1, 2), default=2)
    ap.add_argument("--imgsz", type=int, default=480,
                    help="tamano de analisis: 640 mas preciso, 416 mas rapido")
    ap.add_argument("--sin-espejo", action="store_true")
    ap.add_argument("--sin-ventana", action="store_true")
    ap.add_argument("--guardar", help="ruta .mp4 donde guardar el resultado")
    ap.add_argument("--max-frames", type=int, help="parar tras N frames")
    args = ap.parse_args()

    detector = DetectorCuerpo(max_jugadores=args.jugadores, imgsz=args.imgsz,
                              espejo=not args.sin_espejo)
    fuente = Camara(int(args.fuente)) if args.fuente.isdigit() else Archivo(args.fuente)
    ventana, video, fps, n = "Detector de cuerpo", None, 0.0, 0
    try:
        while args.max_frames is None or n < args.max_frames:
            inicio = time.perf_counter()
            frame, t = fuente.leer()
            if frame is None:
                break
            jugadores = detector.procesar(frame, t)
            vista = cv2.flip(frame, 1) if detector.espejo else frame.copy()
            dibujar(vista, jugadores)
            n += 1
            if args.guardar:
                if video is None:
                    video = cv2.VideoWriter(args.guardar, cv2.VideoWriter_fourcc(*"mp4v"),
                                            getattr(fuente, "fps", 15.0), vista.shape[1::-1])
                    if not video.isOpened():
                        raise RuntimeError(f"No puedo escribir {args.guardar}")
                video.write(vista)
            actual = 1 / max(time.perf_counter() - inicio, 1e-6)
            fps = actual if n <= 2 else 0.9 * fps + 0.1 * actual  # el primero es lento
            if not args.sin_ventana:
                cv2.putText(vista, f"{fps:.0f} FPS | Q salir  R reiniciar  E espejo",
                            (10, vista.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(ventana, vista)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (27, ord("q"), ord("Q")):
                    break
                if tecla in (ord("r"), ord("R")):
                    detector.reiniciar()
                if tecla in (ord("e"), ord("E")):
                    detector.espejo = not detector.espejo
                if cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        fuente.cerrar()
        if video is not None:
            video.release()
        if not args.sin_ventana:
            cv2.destroyAllWindows()
    print(f"{n} frames procesados, {fps:.1f} FPS")


if __name__ == "__main__":
    main()
