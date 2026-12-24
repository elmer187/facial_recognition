from datetime import datetime
from flask import Flask, flash, render_template, request, redirect, url_for, session
import cv2
import base64
import numpy as np
from mtcnn.mtcnn import MTCNN

import sqlite3

app = Flask(__name__)
app.secret_key = "supersecretkey"
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 megabytes para las imagenes

#----------------------- Conexion con la BD -----------------------------
def get_db_connection():
    conn = sqlite3.connect('facial.db')
    conn.row_factory = sqlite3.Row
    return conn

#---------------------- Guardar imágenes como BLOB ----------------------
def image_to_blob(image):
    _, buffer = cv2.imencode('.jpg', image)
    return buffer.tobytes()

#---------------------- Leer BLOB desde la base de datos ----------------
def blob_to_image(blob):
    np_arr = np.frombuffer(blob, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

#------------------- Convertir Imagen a Base 64 -------------------------
def image_to_base64(img):
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')

# ---------------------- Decodificar la imagen --------------------------
def decode_image(image_data):
    encoded_data = image_data.split(',')[1]
    img_data = base64.b64decode(encoded_data)
    np_arr = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

# ------------------ Función de similitud usando ORB --------------------
def orb_sim(img1, img2):
    orb = cv2.ORB_create()
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    similar_regions = [i for i in matches if i.distance < 70]
    if len(matches) == 0:
        return 0
    return len(similar_regions) / len(matches)

# -------------------- Ruta de Login Facial -------------------------
@app.route('/login_face', methods=['POST'])
def login_face():
    if request.method == 'POST':
        image_data = request.form['image']
        frame = decode_image(image_data)
        #face_login = None

        # Detectar el rostro
        detector = MTCNN()
        results = detector.detect_faces(frame)
        if results:
            # odtener face de la imagen
            for result in results:
                x, y, width, height = result['box']  # Obtiene las coordenadas y tamaño del rostro
                x, y = abs(x), abs(y)  # Asegúrate de que las coordenadas sean positivas
                # Extrae el rostro de la imagen
                face_login = frame[y:y + height, x:x + width]
        else:
            flash('No se detectó ningún rostro. Intente de nuevo.')
            return render_template('login.html')

        user_id = request.form['user_id']
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
        conn.close()


        if user:
            saved_face = blob_to_image(user['face'])
            # Comparar rostros usando ORB
            saved_face_gray = cv2.cvtColor(saved_face, cv2.COLOR_BGR2GRAY)
            login_face_gray = cv2.cvtColor(face_login, cv2.COLOR_BGR2GRAY)
            similarity = orb_sim(saved_face_gray, login_face_gray)

            if similarity >= 0.95:
                # Obtener la fecha y hora actuales
                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                # Guardar usuario en la sesión
                session['user'] = {
                    'id': user['id'],
                    'name': user['username'],
                    'last_login': current_time
                }

                return redirect(url_for('dashboard'))
            else:
                flash('Rostro no coincide. Intente de nuevo.')
                return render_template('login.html')
        else:
            flash('Usuario no encontrado')
            return render_template('login.html')

# ------------------ Ruta de Registro Facial ----------------------
@app.route('/register_face', methods=['POST'])
def register_face():
    if request.method == 'POST':
        image_data = request.form['image']
        frame = decode_image(image_data)

        # Detectar el rostro
        detector = MTCNN()
        results = detector.detect_faces(frame)
        if results:

            user_id = request.form['user_id']
            user_name = request.form['user_name']

            # odtener face de la imagen
            for result in results:
                x, y, width, height = result['box']  # Obtiene las coordenadas y tamaño del rostro
                x, y = abs(x), abs(y)  # Asegúrate de que las coordenadas sean positivas
                # Extrae el rostro de la imagen
                face = frame[y:y + height, x:x + width]

                # Guarda el rostro como una nueva imagen
                face_blob = image_to_blob(face)

            # Guardar imagen de registro
            full_image_blob = image_to_blob(frame)
            conn = get_db_connection()
            try:
                conn.execute('''
                    INSERT INTO users (id, username, image, face, created_at)
                    VALUES (?, ?, ?, ?, ?)
                ''', (user_id, user_name, full_image_blob, face_blob, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
                conn.commit()
                flash('Registro exitoso')
            except sqlite3.IntegrityError:
                flash('Usuario ya registrado')
            finally:
                conn.close()

            return redirect(url_for('index'))
        else:
            flash('No se detectó ningún rostro. Intente de nuevo')
            return render_template('register.html')

# ------------------ Ruta del Dashboard --------------------
@app.route('/dashboard')
def dashboard():
    if 'user' in session:
        user_data = session['user']

        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE id = ?', (user_data['id'],)).fetchone()
        conn.close()

        img = blob_to_image(user['image'])
        img_base64 = image_to_base64(img)

        return render_template('dashboard.html', user_data=user_data, face_img=img_base64)
    else:
        return redirect(url_for('index'))

# ---------------- Ruta de Inicio --------------------
@app.route('/')
def index():
    return render_template('login.html')

# --------------- Ruta de Registro -------------------
@app.route('/register')
def register():
    return render_template('register.html')

#----------------- Ruta de Salida --------------------
@app.route('/logout')
def logout():
    session.pop('user', None)  # Elimina el usuario de la sesión
    return redirect(url_for('index'))  # Redirige al login después de cerrar sesión

if __name__ == '__main__':
    app.run(host="127.0.0.1", port=5000, debug=False)