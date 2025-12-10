import streamlit as st
import cv2
import numpy as np
import face_recognition
import os
import time
import pandas as pd

# ----------------- Streamlit Page Setup -----------------
st.set_page_config(page_title="Live Face Recognition & Attendance", layout="wide")
st.title("🎥 Live Webcam — Face Detection & Attendance System")

# ----------------- Paths for Known Encodings -----------------
ENCODINGS_PATH = "encodings.npy"
NAMES_PATH = "names.npy"

# ----------------- Ensure Base Directories Exist -----------------
os.makedirs("sessions", exist_ok=True)  # base folder for sessions

# ----------------- Load Known Faces -----------------
if os.path.exists(ENCODINGS_PATH) and os.path.exists(NAMES_PATH):
    known_face_encodings = list(np.load(ENCODINGS_PATH, allow_pickle=True))
    known_face_names = list(np.load(NAMES_PATH, allow_pickle=True))
else:
    known_face_encodings = []
    known_face_names = []

# ----------------- Session State Variables -----------------
if "camera_running" not in st.session_state:
    st.session_state.camera_running = False
if "cap" not in st.session_state:
    st.session_state.cap = None
if "attendance" not in st.session_state:
    st.session_state.attendance = set()
if "pending_name" not in st.session_state:
    st.session_state.pending_name = ""

# ----------------- UI Buttons -----------------
col1, col2 = st.columns(2)
with col1:
    if st.button("🟢 Start Camera"):
        st.session_state.camera_running = True
        # Create new session folder & CSV
        session_time = time.strftime("%Y%m%d_%H%M%S")
        st.session_state.CAPTURE_DIR = os.path.join("sessions", f"captured_faces_{session_time}")
        os.makedirs(st.session_state.CAPTURE_DIR, exist_ok=True)
        st.session_state.ATTENDANCE_CSV = os.path.join("sessions", f"attendance_{session_time}.csv")
        st.session_state.attendance = set()  # reset attendance
with col2:
    if st.button("🔴 Stop Camera"):
        st.session_state.camera_running = False

frame_placeholder = st.empty()
status_placeholder = st.empty()

# ----------------- Sidebar Input -----------------
new_name_input = st.sidebar.text_input(
    "Enter name for new face:", value=st.session_state.pending_name, key="new_face"
)

# ----------------- Initialize Camera -----------------
if st.session_state.camera_running and st.session_state.cap is None:
    st.session_state.cap = cv2.VideoCapture(0)
    if not st.session_state.cap.isOpened():
        st.error("Cannot access camera")
        st.session_state.camera_running = False
        st.stop()

cap = st.session_state.cap

# ----------------- Real-Time Loop -----------------
while st.session_state.camera_running and cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        st.error("Failed to read frame")
        break

    # Resize for faster processing
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.25, fy=0.25)

    # Detect faces
    face_locations = face_recognition.face_locations(small_frame)
    face_encodings = face_recognition.face_encodings(small_frame, face_locations)

    face_names = []
    for i, face_encoding in enumerate(face_encodings):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"

        if known_face_encodings:
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]

        # Register unknown face if name entered
        if name == "Unknown" and new_name_input.strip():
            name_to_register = new_name_input.strip()

            # Save encoding and name
            known_face_encodings.append(face_encoding)
            known_face_names.append(name_to_register)
            np.save(ENCODINGS_PATH, known_face_encodings)
            np.save(NAMES_PATH, known_face_names)

            # Save face image in session folder
            top, right, bottom, left = face_locations[i]
            top *= 4; right *= 4; bottom *= 4; left *= 4
            face_img = frame[top:bottom, left:right]
            timestamp = int(time.time())
            filename = os.path.join(st.session_state.CAPTURE_DIR, f"{name_to_register}_{timestamp}.jpg")
            cv2.imwrite(filename, face_img)

            st.sidebar.success(f"Registered: {name_to_register}")
            st.session_state.pending_name = ""  # clear input
            new_name_input = ""  # reset text box
            name = name_to_register

        # Log attendance in this session
        if name != "Unknown" and name not in st.session_state.attendance:
            st.session_state.attendance.add(name)
            df = pd.DataFrame([[name, time.strftime("%Y-%m-%d %H:%M:%S")]], columns=["Name", "Time"])
            df.to_csv(st.session_state.ATTENDANCE_CSV, mode="a",
                      header=not os.path.exists(st.session_state.ATTENDANCE_CSV), index=False)

        face_names.append(name)

    # Draw rectangles and labels
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        top *= 4; right *= 4; bottom *= 4; left *= 4
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Display frame
    frame_placeholder.image(frame, channels="BGR", width=700)
    status_placeholder.info(f"Detected faces: {len(face_locations)}")

    time.sleep(0.03)

# ----------------- Release Camera -----------------
if not st.session_state.camera_running and st.session_state.cap:
    st.session_state.cap.release()
    st.session_state.cap = None
