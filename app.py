"""
Face Locker - control de acceso por reconocimiento facial.
Todo se muestra dentro de la ventana de Tkinter, sin cv2.imshow.
"""

import os
import pickle
import sys
import time
import tkinter as tk
from collections import deque
from tkinter import messagebox

try:
    import cv2
except ImportError:
    sys.exit('Falta OpenCV. Instálalo con: pip install opencv-contrib-python')

try:
    from PIL import Image, ImageTk
except ImportError:
    sys.exit('Falta Pillow. Instálalo con: pip install Pillow')

# Rutas ancladas a la carpeta del script, para que funcionen sin
# importar desde dónde se ejecute python app.py
CARPETA_BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELO = os.path.join(CARPETA_BASE, 'datos', 'modelo_lbph.yml')
RUTA_ETIQUETAS = os.path.join(CARPETA_BASE, 'datos', 'etiquetas.pkl')

UMBRAL = 90  # si la distancia supera esto, el rostro es desconocido (igual que en locker.ipynb)
TAMANO_ROSTRO = (100, 100)  # mismo tamaño usado al entrenar el modelo

FRAMES_CONSECUTIVOS = 10  # frames seguidos con el mismo resultado antes de decidir (no se decide de un frame)
FRAMES_VENTANA = 10       # tamaño de la ventana para el voto de consistencia del nombre
VOTOS_MINIMOS = 6         # de esos FRAMES_VENTANA, cuantos deben tener el mismo nombre para confiar
TIEMPO_MINIMO_ANALISIS = 1.5  # segundos minimos analizando antes de poder mostrar un resultado


class Reconocedor:
    """Carga el modelo LBPH entrenado y predice quien es un rostro."""

    def __init__(self):
        self.modelo = None
        self.mapa_nombres = {}
        self.disponible = False
        self._cargar()

    def _cargar(self):
        # Si no existe el modelo o las etiquetas, no hay nada que cargar
        if not os.path.exists(RUTA_MODELO) or not os.path.exists(RUTA_ETIQUETAS):
            return
        self.modelo = cv2.face.LBPHFaceRecognizer_create()
        self.modelo.read(RUTA_MODELO)
        with open(RUTA_ETIQUETAS, 'rb') as archivo:
            self.mapa_nombres = pickle.load(archivo)
        self.disponible = True

    def predecir(self, rostro_gris):
        """Devuelve (nombre, confianza, conocido) para un rostro en escala de grises."""
        etiqueta, confianza = self.modelo.predict(rostro_gris)
        conocido = confianza < UMBRAL
        nombre = self.mapa_nombres.get(etiqueta, 'desconocido') if conocido else 'desconocido'
        return nombre, confianza, conocido


class Camara:
    """Abre, captura y libera la webcam."""

    def __init__(self, indice=0):
        self.indice = indice
        self.captura = None

    def abrir(self):
        self.captura = cv2.VideoCapture(self.indice)
        return self.captura.isOpened()

    def leer_frame(self):
        if self.captura is None:
            return None
        ok, frame = self.captura.read()
        if not ok:
            return None
        frame = cv2.flip(frame, 1)
        return frame

    def cerrar(self):
        # Liberar siempre que se tenga una captura abierta
        if self.captura is not None:
            self.captura.release()
            self.captura = None


class FaceLocker:
    """Maneja la ventana principal y la navegación entre pantallas."""

    def __init__(self):
        self.ventana = tk.Tk()
        self.ventana.title('Face Locker')
        self.ventana.geometry('640x540')
        self.ventana.resizable(False, False)
        self.ventana.protocol('WM_DELETE_WINDOW', self.cerrar_app)

        self.reconocedor = Reconocedor()
        self.camara = Camara()
        self.detector_rostros = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        self.frame_actual = None
        self.actualizando_video = False
        self.nombre_detectado = ''

        self.mostrar_inicio()
        self.ventana.mainloop()

    # ---------- utilidades ----------

    def limpiar_pantalla(self):
        # Quita la pantalla anterior y detiene el video si seguía corriendo
        if self.frame_actual is not None:
            self.frame_actual.destroy()
        self.actualizando_video = False

    # ---------- pantalla: inicio ----------

    def mostrar_inicio(self):
        self.limpiar_pantalla()
        self.frame_actual = tk.Frame(self.ventana, bg='white')
        self.frame_actual.pack(fill='both', expand=True)

        tk.Label(
            self.frame_actual, text='Face Locker', bg='white',
            font=('Segoe UI', 28, 'bold'), fg='#222222'
        ).pack(pady=(90, 10))

        tk.Label(
            self.frame_actual, text='Control de acceso por reconocimiento facial',
            bg='white', font=('Segoe UI', 11), fg='#555555'
        ).pack(pady=(0, 40))

        tk.Button(
            self.frame_actual, text='Abrir cámara', font=('Segoe UI', 13, 'bold'),
            bg='#2e7d32', fg='white', activebackground='#1b5e20',
            padx=20, pady=10, command=self.abrir_camara
        ).pack()

    # ---------- pantalla: cámara ----------

    def abrir_camara(self):
        # Sin modelo entrenado no hay nada que reconocer
        if not self.reconocedor.disponible:
            messagebox.showwarning(
                'Modelo no encontrado',
                'No se encontró el modelo entrenado en datos/modelo_lbph.yml.\n'
                'Entrena el modelo antes de usar el reconocimiento.'
            )
            return

        if not self.camara.abrir():
            messagebox.showerror('Cámara', 'No se pudo abrir la cámara.')
            return

        self.limpiar_pantalla()
        self.frame_actual = tk.Frame(self.ventana, bg='black')
        self.frame_actual.pack(fill='both', expand=True)

        self.label_video = tk.Label(self.frame_actual, bg='black')
        self.label_video.pack(pady=10)

        self.label_estado = tk.Label(
            self.frame_actual, text='Analizando...', bg='black',
            fg='#FFD600', font=('Segoe UI', 12, 'bold')
        )
        self.label_estado.pack(pady=5)

        # Estado para no decidir con un solo frame: racha de frames consecutivos
        # iguales (problema 1) + historial de nombres para el voto de consistencia (problema 2)
        self.racha_resultado = None
        self.racha_contador = 0
        self.historial_nombres = deque(maxlen=FRAMES_VENTANA)
        self.inicio_analisis = time.monotonic()  # para exigir el tiempo minimo de analisis

        self.actualizando_video = True
        self.actualizar_video()

    def actualizar_video(self):
        # Se reprograma con after(30) mientras esta pantalla siga activa
        if not self.actualizando_video:
            return

        frame = self.camara.leer_frame()
        if frame is None:
            self.ventana.after(30, self.actualizar_video)
            return

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rostros = self.detector_rostros.detectMultiScale(gris, 1.2, 5, minSize=(80, 80))

        conocido = False
        nombre = ''
        for (x, y, w, h) in rostros:
            recorte_gris = gris[y:y + h, x:x + w]
            # El modelo se entrenó con rostros de TAMANO_ROSTRO, hay que igualar el tamaño
            rostro_gris = cv2.resize(recorte_gris, TAMANO_ROSTRO)
            nombre, confianza, conocido = self.reconocedor.predecir(rostro_gris)

            color = (0, 255, 0) if conocido else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            texto = nombre if conocido else 'Desconocido'
            cv2.putText(frame, texto, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            break  # solo procesamos el primer rostro detectado

        # Resultado de este frame: 'conocido', 'desconocido' (hay cara pero no coincide) o 'sin_rostro'
        if not len(rostros):
            resultado = 'sin_rostro'
        elif conocido:
            resultado = 'conocido'
        else:
            resultado = 'desconocido'

        # Problema 1: si el resultado cambia respecto al frame anterior, se resetea la racha
        if resultado == self.racha_resultado:
            self.racha_contador += 1
        else:
            self.racha_resultado = resultado
            self.racha_contador = 1

        # El historial de nombres se actualiza siempre, frame a frame (no se reinicia con la racha)
        self.historial_nombres.append(nombre if resultado == 'conocido' else None)

        # No se muestra ningun resultado antes del tiempo minimo de analisis, sin importar
        # lo que detecte la racha (mientras tanto siempre se ve "Analizando...")
        tiempo_transcurrido = time.monotonic() - self.inicio_analisis
        decidido = self.racha_contador >= FRAMES_CONSECUTIVOS and tiempo_transcurrido >= TIEMPO_MINIMO_ANALISIS

        if not decidido:
            self.label_estado.config(text='Analizando...', fg='#FFD600')
        elif resultado == 'conocido':
            # Problema 2: aunque el modelo diga que coincide, exigimos que ese mismo
            # nombre se repita en la mayoria de los ultimos frames antes de confiar
            votos = self.historial_nombres.count(nombre)
            if votos >= VOTOS_MINIMOS:
                self.label_estado.config(text=f'Acceso: {nombre}', fg='#00E676')
            else:
                self.label_estado.config(text='Rostro inconsistente', fg='#FF5252')
        else:
            self.label_estado.config(text='Rostro no reconocido', fg='#FF5252')

        # OpenCV trabaja en BGR, Tkinter/PIL necesitan RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imagen = Image.fromarray(frame_rgb)
        imagen_tk = ImageTk.PhotoImage(image=imagen)
        self.label_video.imgtk = imagen_tk  # referencia viva para que no la borre el garbage collector
        self.label_video.config(image=imagen_tk)

        if decidido:
            if resultado == 'conocido' and self.historial_nombres.count(nombre) >= VOTOS_MINIMOS:
                self.nombre_detectado = nombre
                self.ventana.after(400, self.mostrar_acceso_concedido)
            else:
                self.ventana.after(400, self.mostrar_acceso_denegado)
            return

        self.ventana.after(30, self.actualizar_video)

    # ---------- pantallas de resultado ----------

    def mostrar_acceso_concedido(self):
        self.camara.cerrar()
        self.limpiar_pantalla()
        self.frame_actual = tk.Frame(self.ventana, bg='#2e7d32')
        self.frame_actual.pack(fill='both', expand=True)

        tk.Label(
            self.frame_actual, text=f'Bienvenido, {self.nombre_detectado}',
            bg='#2e7d32', fg='white', font=('Segoe UI', 22, 'bold')
        ).pack(expand=True)

        tk.Button(
            self.frame_actual, text='Volver', font=('Segoe UI', 11, 'bold'),
            bg='white', fg='#2e7d32', padx=16, pady=8, command=self.mostrar_inicio
        ).pack(pady=40)

    def mostrar_acceso_denegado(self):
        self.camara.cerrar()
        self.limpiar_pantalla()
        self.frame_actual = tk.Frame(self.ventana, bg='#c62828')
        self.frame_actual.pack(fill='both', expand=True)

        tk.Label(
            self.frame_actual, text='Acceso Denegado',
            bg='#c62828', fg='white', font=('Segoe UI', 22, 'bold')
        ).pack(expand=True)

        tk.Button(
            self.frame_actual, text='Volver', font=('Segoe UI', 11, 'bold'),
            bg='white', fg='#c62828', padx=16, pady=8, command=self.mostrar_inicio
        ).pack(pady=40)

    # ---------- cierre ----------

    def cerrar_app(self):
        # Liberar la cámara antes de cerrar para no dejarla bloqueada
        self.camara.cerrar()
        self.ventana.destroy()


if __name__ == '__main__':
    FaceLocker()
