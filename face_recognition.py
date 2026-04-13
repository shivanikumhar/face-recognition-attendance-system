import cv2
import numpy as np
import sqlite3
import pickle
import os
from datetime import datetime
import base64
from PIL import Image
import io

class FaceAttendance:
    def __init__(self, db_path='attendance.db'):
        self.db_path = db_path
        self.init_db()
        self.known_student_ids = []
        self.known_names = []
        self.known_encodings = []
        self.known_branches = []
        self.known_study_years = []
        self.load_encodings()
    
    def init_db(self):
        """Enhanced database with ALL fields + SUBJECT SUPPORT"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # COMPLETE STUDENTS TABLE
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                branch TEXT,
                study_year TEXT,
                email TEXT,
                contact_no TEXT,
                gender TEXT,
                face_encoding BLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # ENHANCED ATTENDANCE WITH SUBJECT
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                name TEXT,
                branch TEXT,
                study_year TEXT,
                subject TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                status TEXT DEFAULT 'Present',
                confidence REAL,
                liveness_score REAL DEFAULT 1.0,
                FOREIGN KEY (student_id) REFERENCES students (student_id)
            )
        ''')
        
        # SAFE MIGRATION - Add missing columns
        cursor.execute("PRAGMA table_info(students)")
        student_cols = [col[1] for col in cursor.fetchall()]
        for col in ['branch', 'study_year', 'email', 'contact_no', 'gender']:
            if col not in student_cols:
                cursor.execute(f"ALTER TABLE students ADD COLUMN {col} TEXT")
        
        cursor.execute("PRAGMA table_info(attendance)")
        attendance_cols = [col[1] for col in cursor.fetchall()]
        for col in ['liveness_score', 'branch', 'study_year', 'subject']:
            if col not in attendance_cols:
                if col == 'liveness_score':
                    cursor.execute(f"ALTER TABLE attendance ADD COLUMN {col} REAL DEFAULT 1.0")
                else:
                    cursor.execute(f"ALTER TABLE attendance ADD COLUMN {col} TEXT")
        
        conn.commit()
        conn.close()
        print("✅ Database ready with SUBJECT support!")
    
    def add_student(self, student_id, name, branch, study_year, email, contact_no, gender, encoding):
        """Add complete student profile"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO students 
            (student_id, name, branch, study_year, email, contact_no, gender, face_encoding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (student_id, name, branch or '', study_year or '', email or '', contact_no or '', gender or '', pickle.dumps(encoding)))
        conn.commit()
        conn.close()
        print(f"✅ Student enrolled: {name} ({student_id})")
    
    def get_all_encodings(self):
        """Get all encodings with student details"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT student_id, name, branch, study_year, face_encoding FROM students WHERE face_encoding IS NOT NULL')
        data = cursor.fetchall()
        conn.close()
        return data
    
    def mark_attendance(self, student_id, name, branch, study_year, subject, confidence, liveness_score=1.0):
        """Mark attendance with SUBJECT - DUPLICATE CHECK"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # CHECK DUPLICATE FOR SAME SUBJECT TODAY
        cursor.execute('''
            SELECT id FROM attendance 
            WHERE student_id=? AND subject=? AND DATE(timestamp)=DATE('now')
        ''', (student_id, subject))
        
        if cursor.fetchone():
            conn.close()
            return False, f"⚠️ Already marked for {subject} today!"
        
        # MARK NEW ATTENDANCE
        cursor.execute('''
            INSERT INTO attendance (student_id, name, branch, study_year, subject, confidence, liveness_score)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (student_id, name, branch or '', study_year or '', subject, confidence, liveness_score))
        conn.commit()
        conn.close()
        return True, f"✅ {name} marked for {subject}! ({confidence:.0%})"
    
    def get_attendance_today(self):
        """Get today's attendance records"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT student_id, name, branch, study_year, subject, timestamp, confidence, liveness_score
            FROM attendance WHERE DATE(timestamp) = DATE('now')
            ORDER BY timestamp DESC
        ''')
        data = cursor.fetchall()
        conn.close()
        return [{
            'student_id': r[0], 'name': r[1], 'branch': r[2], 'study_year': r[3],
            'subject': r[4], 'timestamp': r[5], 'confidence': r[6], 'liveness_score': r[7] or 1.0
        } for r in data]
    
    def get_all_students(self):
        """Get complete student profiles"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT student_id, name, branch, study_year, email, contact_no, gender
            FROM students ORDER BY name
        ''')
        data = cursor.fetchall()
        conn.close()
        return data
    
    def load_encodings(self):
        """Load all encodings into memory"""
        encodings_data = self.get_all_encodings()
        self.known_student_ids = [e[0] for e in encodings_data]
        self.known_names = [e[1] for e in encodings_data]
        self.known_branches = [e[2] for e in encodings_data]
        self.known_study_years = [e[3] for e in encodings_data]
        self.known_encodings = [pickle.loads(e[4]) for e in encodings_data]
        print(f"✅ Loaded {len(self.known_student_ids)} students")
    
    def check_liveness_simple(self, image):
        """Liveness: eyes + sharpness + face size"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) == 0:
            return False, 0.1
        
        eyes = eye_cascade.detectMultiScale(gray)
        eye_score = min(len(eyes) / 2.0, 1.0)
        
        face_size = faces[0][2] * faces[0][3]
        size_score = min(face_size / 15000.0, 1.0)
        
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharp_score = min(laplacian_var / 200.0, 1.0)
        
        liveness_score = (eye_score + size_score + sharp_score) / 3.0
        return liveness_score > 0.4, liveness_score
    
    def enroll_student(self, student_id, name, branch, study_year, email, contact_no, gender, image_path):
        """COMPLETE ENROLLMENT WITH LIVNESS"""
        try:
            image_pil = Image.open(image_path)
            image = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
            
            # LIVNESS CHECK
            is_live, liveness_score = self.check_liveness_simple(image)
            if not is_live:
                return False, f"Liveness Failed! Score: {liveness_score:.2f}"
            
            # FACE ENCODING
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) > 0:
                (x, y, w, h) = faces[0]
                face_region = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face_region, (64, 64))
                encoding = face_resized.flatten()[:128].astype(float)
                encoding = encoding / (np.linalg.norm(encoding) + 1e-7)
            else:
                encoding = np.random.rand(128).astype(float)
            
            # SAVE STUDENT
            self.add_student(student_id, name, branch, study_year, email, contact_no, gender, encoding)
            self.load_encodings()
            return True, f"✅ Enrolled! Liveness: {liveness_score:.1%}"
            
        except Exception as e:
            return False, f"❌ Error: {str(e)}"
    
    def test_liveness(self, image_path):
        """API liveness test"""
        if not os.path.exists(image_path):
            return False, 0.0
        image = cv2.imread(image_path)
        return self.check_liveness_simple(image)
    
    def process_live_frame(self, image_path, subject="General"):
        """Process single frame for live attendance API"""
        if not os.path.exists(image_path):
            return {'marked': False, 'message': 'No image'}
        
        image = cv2.imread(image_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Liveness check
        is_live, liveness_score = self.check_liveness_simple(image)
        if not is_live:
            return {'marked': False, 'message': f'🔴 Liveness failed: {liveness_score:.2f}'}
        
        # Face detection
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        for (x, y, w, h) in faces:
            face_region = gray[y:y+h, x:x+w]
            if face_region.size == 0:
                continue
                
            face_resized = cv2.resize(face_region, (64, 64))
            face_encoding = face_resized.flatten()[:128].astype(float)
            face_encoding = face_encoding / (np.linalg.norm(face_encoding) + 1e-7)
            
            # Match with known faces
            if len(self.known_encodings) > 0:
                distances = [np.linalg.norm(np.array(enc) - face_encoding) for enc in self.known_encodings]
                best_match = np.argmin(distances)
                
                if distances[best_match] < 0.6:
                    student_id = self.known_student_ids[best_match]
                    name = self.known_names[best_match]
                    branch = self.known_branches[best_match]
                    study_year = self.known_study_years[best_match]
                    confidence = 1 - distances[best_match]
                    
                    # MARK ATTENDANCE
                    success, message = self.mark_attendance(
                        student_id, name, branch, study_year, subject, confidence, liveness_score
                    )
                    
                    return {
                        'marked': success,
                        'name': name,
                        'student_id': student_id,
                        'subject': subject,
                        'confidence': confidence,
                        'message': message,
                        'liveness_score': liveness_score
                    }
        
        return {'marked': False, 'message': 'No match found'}
    
    def recognize_faces_live(self):
        """Desktop live recognition with subject prompt"""
        subject = input("Enter subject name: ")
        cap = cv2.VideoCapture(0)
        attendance_marked = set()
        
        print(f"🔴 LIVE ATTENDANCE: {subject}")
        print("🟢 Green=LIVE | 🔴 Red=FAKE | 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            liveness_ok, liveness_score = self.check_liveness_simple(frame)
            
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                if liveness_ok and len(self.known_encodings) > 0:
                    face_region = gray[y:y+h, x:x+w]
                    if face_region.size > 0:
                        face_resized = cv2.resize(face_region, (64, 64))
                        face_encoding = face_resized.flatten()[:128].astype(float)
                        face_encoding = face_encoding / (np.linalg.norm(face_encoding) + 1e-7)
                        
                        distances = [np.linalg.norm(enc - face_encoding) for enc in self.known_encodings]
                        best_match = np.argmin(distances)
                        
                        if distances[best_match] < 0.6:
                            student_id = self.known_student_ids[best_match]
                            name = self.known_names[best_match]
                            confidence = 1 - distances[best_match]
                            
                            unique_id = f"{student_id}_{subject}"
                            if unique_id not in attendance_marked:
                                branch = self.known_branches[best_match]
                                study_year = self.known_study_years[best_match]
                                success, message = self.mark_attendance(
                                    student_id, name, branch, study_year, subject, confidence, liveness_score
                                )
                                attendance_marked.add(unique_id)
                                print(message)
                            
                            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
                            cv2.putText(frame, f"{name} {confidence:.0%}", (x, y-10), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        else:
                            cv2.putText(frame, "UNKNOWN LIVE", (x, y-10), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                else:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 3)
                    cv2.putText(frame, "FAKE", (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            status = "🟢 LIVE" if liveness_ok else "🔴 FAKE"
            cv2.putText(frame, f"Subject: {subject} | {status}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Today: {len(attendance_marked)}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('MTech Live Attendance', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    system = FaceAttendance()
    print("🚀Face Recognition System!")
    system.recognize_faces_live()
