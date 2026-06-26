# 🔐 Face Locker

## 1. Descripción general
Face Locker es un sistema de control de acceso por reconocimiento facial. Solo permite el acceso a personas registradas mediante sus fotos. Si la persona es reconocida, se le da acceso; si no, se le deniega.

## 2. 🎯 Objetivo
Reemplazar una contraseña o llave por el rostro del usuario. Solo los 5 integrantes del grupo registrados en `imagenes/` pueden acceder al sistema.

## 3. 🛠️ Tecnologías

| Tecnología | Uso |
|---|---|
| Python | Lenguaje principal |
| Tkinter | Interfaz gráfica |
| OpenCV (opencv-contrib-python) | Cámara, Haar Cascade y reconocimiento LBPH |
| NumPy | Manejo de matrices de imágenes |
| Matplotlib | Mostrar fotos de referencia en el notebook |
| Pickle | Guardar y cargar etiquetas del modelo |

## 4. 🏗️ Arquitectura
- `locker.ipynb` — entrena el modelo LBPH con las fotos y guarda el modelo en `datos/`
- `app.py` — carga el modelo entrenado y corre la interfaz gráfica

## 5. 📁 Módulos
- `locker.ipynb` — entrenamiento y pruebas
- `app.py` — interfaz Tkinter con cámara en vivo

## 6. 🧩 Entidades principales
- `FaceLocker` — clase principal, maneja la ventana y navegación entre pantallas
- `Reconocedor` — carga el modelo LBPH y las etiquetas, hace la predicción
- `Camara` — abre y cierra la cámara, captura frames


## 7. ✅ Funcionalidades
- Pantalla de inicio con botón para abrir la cámara
- Cámara en vivo con detección Haar Cascade y reconocimiento LBPH
- Rectángulo verde + nombre si es conocido
- Rectángulo rojo + "Acceso Denegado" si no es conocido
- Pantalla de acceso concedido con el nombre del usuario
- Pantalla de acceso denegado
- Botón para volver al inicio desde cualquier pantalla
- Cámara se libera automáticamente al cerrar

## 8. 🔄 Gestión de estado
- `modelo_cargado` — si el modelo está listo antes de abrir la cámara
- `camara_activa` — controla el bucle de captura
- `frame_actual` — frame que se muestra, se actualiza cada 30ms con `after()`

## 9. 📏 Reglas de negocio
- No abrir la cámara si el modelo no está entrenado
- `UMBRAL = 100`: distancia menor = conocido, mayor o igual = desconocido
- Liberar la cámara al cerrar la ventana o volver al inicio
- El nombre se toma del archivo de foto sin extensión ni números al final

## 10. 🖥️ Pantallas

| # | Pantalla | Descripción |
|---|---|---|
| 1 | Inicio | Fondo blanco, título "Face Locker", botón "Abrir cámara" |
| 2 | Cámara | Feed en vivo con rectángulo verde/rojo y texto de resultado |
| 3 | Acceso concedido | Pantalla verde con "Bienvenido, {nombre}" y botón volver |
| 4 | Acceso denegado | Pantalla roja con "Acceso Denegado" y botón volver |

## 11. 🧭 Navegación
Inicio → Cámara → Acceso concedido → Inicio
Inicio → Cámara → Acceso denegado  → Inicio

## 12. 💾 Persistencia local
- `datos/modelo_lbph.yml` — modelo LBPH entrenado
- `datos/etiquetas.pkl` — diccionario {id: nombre}
- `imagenes/` — fotos de los integrantes, no se modifican desde la app

## 13. ✔️ Criterios de aceptación
- `python app.py` abre la ventana sin errores
- Si el modelo no existe, muestra advertencia y no abre la cámara
- Reconoce integrantes con rectángulo verde y nombre
- Rechaza desconocidos con rectángulo rojo
- Al cerrar, la cámara se libera sin errores

## 14. 🤖 Instrucciones para la IA
- Tkinter puro, sin librerías externas de UI
- Video con `Label` + `ImageTk` actualizando con `after(30)`
- Comentarios cortos en español, estilo natural
- Sin `cv2.imshow`, todo dentro de la ventana Tkinter
- Manejar cierre con `protocol("WM_DELETE_WINDOW")`

## 15. 🚀 Orden de implementación
1. Clase `Reconocedor`
2. Clase `Camara`
3. Pantalla de inicio
4. Pantalla de cámara con feed en vivo
5. Pantallas de resultado
6. Navegación entre pantallas
7. Manejo de cierre y liberación de cámara