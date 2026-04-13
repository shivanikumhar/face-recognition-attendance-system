from flask import Flask, render_template, request, jsonify, redirect, url_for
import os
import sqlite3
import base64
import numpy as np
import cv2
from datetime import datetime
from face_recognition import FaceAttendance  # Your face_recognition.py class

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize face recognition system
face_attendance = FaceAttendance('attendance.db')

@app.route('/')
def dashboard():
    """Main dashboard with stats and tables"""
    today_attendance = face_attendance.get_attendance_today()
    students = face_attendance.get_all_students()
    
    return render_template('dashboard.html',
                         today_attendance=today_attendance or [],
                         students=students or [],
                         today_count=len(today_attendance) if today_attendance else 0,
                         total_students=len(students) if students else 0)

@app.route('/enroll', methods=['GET', 'POST'])
def enroll():
    """Student enrollment with liveness detection"""
    if request.method == 'POST':
        student_id = request.form['student_id']
        name = request.form['name']
        branch = request.form['branch']
        study_year = request.form['study_year']
        email = request.form['email']
        contact_no = request.form['contact_no']
        gender = request.form['gender']
        image_data = request.form['image']
        
        # Decode and save image
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{student_id}.jpg")
        with open(image_path, 'wb') as f:
            f.write(base64.b64decode(image_data.split(',')[1]))
        
        # Enroll with liveness check
        success, message = face_attendance.enroll_student(
            student_id, name, branch, study_year, email, contact_no, gender, image_path
        )
        
        os.remove(image_path)  # Clean up temp file
        
        if success:
            return jsonify({'status': 'success', 'message': message})
        else:
            return jsonify({'status': 'error', 'message': message})
    
    return render_template('enroll.html')

@app.route('/live')
def live():
    """Live attendance page"""
    return render_template('live.html')

@app.route('/reports')
def reports():
    """FIXED - Shows ALL data properly"""
    conn = sqlite3.connect('attendance.db')
    cursor = conn.cursor()
    
    # Get COMPLETE attendance with column names
    cursor.execute('''
        SELECT 
            id, student_id, name, branch, study_year, subject, 
            timestamp, status, confidence, liveness_score
        FROM attendance 
        ORDER BY timestamp DESC LIMIT 100
    ''')
    attendance_data = cursor.fetchall()
    conn.close()
    
    # Safe stats
    today_str = datetime.now().strftime('%Y-%m-%d')
    today_count = sum(1 for r in attendance_data if r[6] and str(r[6]).startswith(today_str))
    total_records = len(attendance_data)
    subjects = {r[5] for r in attendance_data if r[5]}
    
    print(f"DEBUG: Found {total_records} records, {today_count} today, subjects: {subjects}")
    
    return render_template('reports.html', 
                         attendance=attendance_data,
                         today_count=today_count,
                         total_records=total_records,
                         subject_count=len(subjects))

@app.route('/api/test_liveness', methods=['POST'])
def test_liveness():
    """API for liveness testing during enrollment"""
    data = request.json
    image_data = data['image']
    
    # Save temp image
    image_path = 'temp_liveness.jpg'
    with open(image_path, 'wb') as f:
        f.write(base64.b64decode(image_data.split(',')[1]))
    
    success, score = face_attendance.test_liveness(image_path)
    os.remove(image_path)
    
    return jsonify({
        'liveness': success,
        'score': float(score)
    })

@app.route('/api/live_attendance', methods=['POST'])
def live_attendance_api():
    """Main live attendance API - SUBJECT SUPPORT"""
    data = request.json
    image_data = data['image']
    subject = data.get('subject', 'General')
    
    # Save temp image
    image_path = 'temp_live.jpg'
    with open(image_path, 'wb') as f:
        f.write(base64.b64decode(image_data.split(',')[1]))
    
    # Process recognition
    result = face_attendance.process_live_frame(image_path, subject)
    os.remove(image_path)
    
    return jsonify(result)

@app.route('/api/get_today_attendance')
def get_today_attendance():
    """API for real-time today's attendance count"""
    today_attendance = face_attendance.get_attendance_today()
    return jsonify({
        'count': len(today_attendance),
        'attendance': today_attendance[:10]
    })

@app.route('/api/students')
def get_students():
    """API for student list"""
    students = face_attendance.get_all_students()
    return jsonify([{
        'student_id': s[0],
        'name': s[1],
        'branch': s[2],
        'study_year': s[3]
    } for s in students])

if __name__ == '__main__':
    print("🚀 Face Recognition Attendance System")
    app.run(debug=True, host='0.0.0.0', port=5000)
