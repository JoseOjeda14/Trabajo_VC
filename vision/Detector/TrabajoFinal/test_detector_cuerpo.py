"""Pruebas de la logica (sin camara ni modelo):  python test_detector_cuerpo.py"""
import math
import unittest

import numpy as np

from detector_cuerpo import FiltroOneEuro, SeguidorJugadores, estimar_cabeza


def cabeza_sintetica(giro, inclinacion=0.0):
    """Proyecta una cabeza 3D girada. +x imagen = izquierda del jugador."""
    g, a = math.radians(giro), math.radians(inclinacion)
    # (lateral, adelante, abajo): nariz, ojos izq/der, orejas izq/der
    modelo = [(0, 1.4, 0.2), (.42, 1.1, -.2), (-.42, 1.1, -.2), (1, 0, 0), (-1, 0, 0)]
    xy = np.zeros((17, 2))
    for i, (l, f, y) in enumerate(modelo):
        x = l * math.cos(g) + f * math.sin(g)
        xy[i] = (300 + 40 * (x * math.cos(a) - y * math.sin(a)),
                 200 + 40 * (x * math.sin(a) + y * math.cos(a)))
    return xy


class Cabezas(unittest.TestCase):
    def test_giro_con_dos_orejas(self):
        for giro in (-60, -30, 0, 30, 60):
            c = estimar_cabeza(cabeza_sintetica(giro), [True] * 17)
            self.assertAlmostEqual(c.giro, giro, delta=1)

    def test_giro_con_una_oreja(self):
        for giro in (50, 70, -50, -70):
            visible = [True] * 17
            visible[3 if giro > 0 else 4] = False  # la oreja del lado al que gira
            c = estimar_cabeza(cabeza_sintetica(giro), visible)
            self.assertAlmostEqual(c.giro, giro, delta=1)
            self.assertEqual(c.direccion, "izquierda" if giro > 0 else "derecha")

    def test_ojo_lejano_dudoso_no_salta_a_90(self):
        visible, dudoso = [True] * 17, [True] * 17
        visible[3] = dudoso[3] = visible[1] = False
        c = estimar_cabeza(cabeza_sintetica(60), visible, dudoso)
        self.assertAlmostEqual(c.giro, 60, delta=1)

    def test_inclinacion(self):
        c = estimar_cabeza(cabeza_sintetica(20, 15), [True] * 17)
        self.assertAlmostEqual(c.inclinacion, 15, delta=1)
        self.assertAlmostEqual(c.giro, 20, delta=1)

    def test_espaldas_y_sin_cara(self):
        v = [False] * 17
        self.assertEqual(estimar_cabeza(np.zeros((17, 2)), v).direccion, "desconocida")
        v[3] = v[4] = True
        self.assertEqual(estimar_cabeza(np.zeros((17, 2)), v).direccion, "espaldas")


class Seguimiento(unittest.TestCase):
    def asignar(self, s, xs, t, tams=None, **kw):
        centros = [np.array([x, 300.0]) for x in xs]
        pares = s.asignar(centros, tams or [400.0] * len(xs), t, 720, **kw)
        return {p.id: xs[j] for p, j in pares}

    def test_orden_inicial_en_pantalla(self):
        self.assertEqual(self.asignar(SeguidorJugadores(), [900, 200], 0), {1: 200, 2: 900})
        self.assertEqual(self.asignar(SeguidorJugadores(), [900, 200], 0, espejo=True),
                         {1: 900, 2: 200})

    def test_ids_estables_al_cruzarse(self):
        s = SeguidorJugadores()
        for i in range(31):
            a, b = 200 + 20 * i, 800 - 20 * i
            orden = [a, b] if i % 2 else [b, a]  # YOLO no garantiza el orden
            r = self.asignar(s, orden, i / 15)
        self.assertEqual(r, {1: 800, 2: 200})

    def test_perdida_breve_y_larga(self):
        s = SeguidorJugadores()
        self.asignar(s, [200, 900], 0)
        self.assertEqual(self.asignar(s, [900], 0.5), {2: 900})
        self.assertEqual(self.asignar(s, [210, 900], 1.0), {1: 210, 2: 900})
        self.asignar(s, [900], 2.0)
        self.assertEqual(self.asignar(s, [500, 900], 3.0), {1: 500, 2: 900})

    def test_ignora_publico(self):
        r = self.asignar(SeguidorJugadores(), [100, 500, 900, 1100], 0, [300, 500, 600, 90])
        self.assertEqual(r, {1: 500, 2: 900})
        r = self.asignar(SeguidorJugadores(1), [100, 500], 0, [300, 500])
        self.assertEqual(r, {1: 500})
        self.assertEqual(self.asignar(SeguidorJugadores(), [100], 0, [90]), {})
        self.assertEqual(self.asignar(SeguidorJugadores(), [], 0), {})


class Filtro(unittest.TestCase):
    def test_reduce_temblor_y_sigue_movimiento(self):
        ruido = np.random.default_rng(0).normal(0, 0.003, 200)
        f = FiltroOneEuro()
        salida = [float(f([r], i / 15)[0]) for i, r in enumerate(ruido)]
        self.assertLess(np.std(salida), 0.75 * np.std(ruido))
        f = FiltroOneEuro()
        for i in range(30):
            y = float(f([i / 15], i / 15)[0])  # 1 alto de imagen por segundo
        self.assertLess(29 / 15 - y, 0.04)


if __name__ == "__main__":
    unittest.main()
