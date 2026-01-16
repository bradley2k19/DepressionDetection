""" Flask Backend for Depression Detection Web Application ====================================================== This serves the web interface and handles video upload and real-time predictions. """
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import base64
import numpy as np
from PIL import Image
import io
import os
from datetime import datetime
import json
import subprocess
import cv2
from pathlib import Path
import threading
import tempfile
import shutil

# Import our custom modules
from depression_model import DepressionPredictor
from openface_processor import OpenFaceProcessor  # Using your existing processor

# Get the correct paths relative to this file
BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = BASE_DIR / 'frontend' / 'templates'
STATIC_DIR = BASE_DIR / 'frontend' / 'static'

# Initialize Flask app
app = Flask(__name__, template_folder=str(TEMPLATE_DIR), static_folder=str(STATIC_DIR))
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
CORS(app)
socketio = SocketIO(
    app, 
    cors_allowed_origins="*", 
    async_mode='threading',
    ping_timeout=120,      # Increased
    ping_interval=25,
    max_http_buffer_size=10 * 1024 * 1024,  # 10MB buffer
    engineio_logger=False,
    logger=False
)

print(f"📁 Template folder: {TEMPLATE_DIR}")
print(f"📁 Static folder: {STATIC_DIR}")

# Paths
TEMP_DIR = Path('temp_openface')
UPLOADS_DIR = Path('uploads')
OPENFACE_EXE = r'C:\Users\Bimananto\Downloads\OpenFace_2.2.0_win_x64\OpenFace_2.2.0_win_x64\FeatureExtraction.exe'
OPENFACE_MODEL = 'model/main_clnf_general.txt'

# Create directories
TEMP_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(exist_ok=True)

# Initialize model and processor
print("🔄 Loading model and OpenFace...")
predictor = DepressionPredictor(
    model_path='best_depression_model.keras',
    scaler_path='feature_scaler.pkl'
)
openface = OpenFaceProcessor(
    openface_path=OPENFACE_EXE,
    temp_dir=str(TEMP_DIR)
)
print("✅ Model and OpenFace loaded successfully!")

# Store session data
session_data = {}
prediction_history = {}

@app.route('/')
def index():
    """Serve the main web page."""
    return render_template('index.html')

@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor.model is not None,
    })

@socketio.on('connect')
def handle_connect():
    """Handle new client connection."""
    client_id = request.sid
    session_data[client_id] = {
        'chunks': {},
        'total_chunks': 0
    }
    prediction_history[client_id] = []
    print(f"✅ Client connected: {client_id}")
    emit('response', {'data': 'Connected to server'}, broadcast=False)

@socketio.on('disconnect')
def handle_disconnect(auth=None):
    """Handle client disconnection."""
    client_id = request.sid
    
    # Cleanup temp files
    cleanup_session(client_id)
    
    if client_id in session_data:
        del session_data[client_id]
    if client_id in prediction_history:
        del prediction_history[client_id]
    
    print(f"👋 Client disconnected: {client_id}")

@socketio.on_error_default
def default_error_handler(e):
    print(f"❌ Socket.IO error: {str(e)}")
    import traceback
    traceback.print_exc()

@socketio.on('upload_chunk')
def handle_video_chunk(data):
    """Receive video chunks from frontend and store them temporarily."""
    client_id = request.sid
    
    try:
        chunk_id = data.get('chunk')
        chunk_data = data.get('data')
        total_chunks = data.get('total_chunks')
        
        print(f"\n📦 upload_chunk event received for client: {client_id}")
        print(f"   Chunk: {chunk_id}/{total_chunks - 1}")
        print(f"   Data size: {len(chunk_data) if chunk_data else 0} bytes")
        
        if client_id not in session_data:
            session_data[client_id] = {
                'chunks': {},
                'total_chunks': total_chunks  # Store expected total
            }
        
        # Store chunk
        if chunk_data:
            if isinstance(chunk_data, bytes):
                session_data[client_id]['chunks'][chunk_id] = chunk_data
            else:
                session_data[client_id]['chunks'][chunk_id] = bytes(chunk_data)
            
            print(f"   ✅ Stored chunk {chunk_id} ({len(session_data[client_id]['chunks'][chunk_id])} bytes)")
            print(f"   Total chunks stored: {len(session_data[client_id]['chunks'])}/{total_chunks}")
        
        # Update total chunks
        session_data[client_id]['total_chunks'] = total_chunks
        
        # Send acknowledgment
        socketio.emit('chunk_received', {
            'chunk': chunk_id,
            'total_chunks': total_chunks
        }, to=client_id)
        
        # ✨ NEW: Auto-start processing when all chunks received
        if len(session_data[client_id]['chunks']) == total_chunks:
            print(f"🎉 All {total_chunks} chunks received! Auto-starting processing...")
            socketio.emit('all_chunks_received', {'total_chunks': total_chunks}, to=client_id)
            
            # Start processing in background thread
            thread = threading.Thread(
                target=process_video,
                args=(client_id, total_chunks)
            )
            thread.daemon = True
            thread.start()
        
        return {'status': 'received', 'chunk': chunk_id}
        
    except Exception as e:
        print(f"❌ Error in upload_chunk handler: {str(e)}")
        import traceback
        traceback.print_exc()
        socketio.emit('error', {'message': f'Error receiving chunk: {str(e)}'}, to=client_id)
        return {'status': 'error', 'message': str(e)}
    
@socketio.on('process_video')
def handle_analyze(data):
    """Backup manual trigger - but usually not needed since auto-processing happens."""
    client_id = request.sid
    try:
        total_chunks = data.get('total_chunks')
        
        print(f"ℹ️ Manual process_video trigger received (client: {client_id})")
        
        if client_id not in session_data:
            print(f"⚠️ Client {client_id} not in session_data, ignoring manual trigger")
            return
        
        received = len(session_data[client_id]['chunks'])
        
        if received == total_chunks:
            print(f"✅ All {total_chunks} chunks available, processing...")
            # Start processing
            thread = threading.Thread(
                target=process_video,
                args=(client_id, total_chunks)
            )
            thread.daemon = True
            thread.start()
        else:
            print(f"⚠️ Only {received}/{total_chunks} chunks received, cannot process yet")
            socketio.emit('error', {
                'message': f'Incomplete upload: {received}/{total_chunks} chunks received. Please try again.',
                'error_type': 'incomplete_upload'
            }, to=client_id)
        
    except Exception as e:
        print(f"❌ Error in process_video: {str(e)}")
        import traceback
        traceback.print_exc()
        socketio.emit('error', {'message': f'Error starting analysis: {str(e)}'}, to=client_id)

def process_video(client_id, total_chunks):
    """Process video: reassemble chunks and analyze with OpenFace."""
    try:
        # Step 1: Check what chunks we have
        print(f"\n🎬 process_video called for client: {client_id}")
        print(f"   Expected total_chunks: {total_chunks}")
        print(f"   Session data keys: {session_data.keys()}")
        print(f"   Client in session_data: {client_id in session_data}")
        
        if client_id not in session_data:
            raise Exception(f"Client {client_id} not in session_data")
        
        print(f"   Chunks in session: {list(session_data[client_id]['chunks'].keys())}")
        print(f"   Total chunks stored: {len(session_data[client_id]['chunks'])}")
        
        # Step 2: Reassemble video from chunks
        print("🔗 Reassembling video from chunks...")
        video_data = bytearray()
        
        for i in range(total_chunks):
            if i not in session_data[client_id]['chunks']:
                print(f"⚠️ Chunk {i} missing!")
                continue
                
            chunk = session_data[client_id]['chunks'][i]
            print(f"   Processing chunk {i}: type={type(chunk)}, size={len(chunk) if isinstance(chunk, (bytes, str)) else 'unknown'}")
            
            if isinstance(chunk, bytes):
                video_data.extend(chunk)
                print(f"   ✓ Added {len(chunk)} bytes (from bytes)")
            elif isinstance(chunk, str):
                try:
                    chunk_bytes = bytes.fromhex(chunk)
                    video_data.extend(chunk_bytes)
                    print(f"   ✓ Added {len(chunk_bytes)} bytes (from hex string)")
                except Exception as e:
                    print(f"   ✗ Failed to convert hex string: {e}")
        
        # Step 3: Save video file
        video_path = TEMP_DIR / f"video_{client_id}.webm"
        with open(video_path, 'wb') as f:
            f.write(video_data)
        
        file_size = len(video_data)
        print(f"💾 Video saved: {video_path} ({file_size} bytes)")
        
        if file_size == 0:
            raise Exception("Video file is empty - no data received from chunks")
        
        # Rest of the processing...
        socketio.emit('processing_update', {'status': 'Extracting frames from video...'}, to=client_id)
        frames = extract_frames(str(video_path))
        
        if not frames:
            raise Exception("No frames could be extracted from the video")
        
        print(f"📹 Extracted {len(frames)} frames from video")
        
        # Step 4: Extract features using OpenFaceProcessor
        socketio.emit('processing_update', {'status': f'Analyzing {len(frames)} frames with OpenFace (this may take a minute)...'}, to=client_id)
        features = extract_features_from_frames(frames)
        
        if features is None or len(features) == 0:
            raise Exception("Feature extraction failed - no features returned")
        
        print(f"✅ Features extracted: shape {features.shape}")
        
        # Step 5: Make prediction
        socketio.emit('processing_update', {'status': 'Making prediction...'}, to=client_id)
        probability, explanation, feature_stats = predictor.predict(features)
        
        # Update history
        if client_id not in prediction_history:
            prediction_history[client_id] = []
        
        prediction_history[client_id].append({
            'probability': float(probability),
            'timestamp': datetime.now().isoformat()
        })
        
        # Keep only last 50 predictions
        if len(prediction_history[client_id]) > 50:
            prediction_history[client_id] = prediction_history[client_id][-50:]
        
        # Prepare result
        result = {
            'status': 'success',
            'probability': float(probability),
            'risk_level': 'HIGH' if probability >= 0.7 else 'MODERATE' if probability >= 0.5 else 'LOW',
            'explanation': explanation,
            'feature_stats': feature_stats,
            'total_frames': len(frames),
            'frames_analyzed': len(features),
            'history': prediction_history[client_id],
            'timestamp': datetime.now().isoformat(),
            'results': format_frame_results(features)
        }
        
        # Send result to client
        socketio.emit('analysis_complete', result, to=client_id)
        print(f"✅ Analysis complete: {probability*100:.2f}% confidence")
        
        # Cleanup
        cleanup_session(client_id)
        
    except Exception as e:
        print(f"❌ Error in process_video: {str(e)}")
        import traceback
        traceback.print_exc()
        socketio.emit('error', {
            'message': f'Processing error: {str(e)}',
            'error_type': 'processing'
        }, to=client_id)
        cleanup_session(client_id)

def extract_frames(video_path, max_frames=300):
    """Extract frames from video file with a reasonable limit."""
    try:
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            frame_count += 1
            
            # Limit to 300 frames (10 seconds at 30fps)
            if max_frames and frame_count >= max_frames:
                print(f"⚠️ Reached frame limit of {max_frames}")
                break
        
        cap.release()
        print(f"✅ Successfully extracted {len(frames)} frames")
        return frames
    except Exception as e:
        print(f"❌ Error extracting frames: {e}")
        return []

def extract_features_from_frames(frames):
    """Extract features from frames using OpenFaceProcessor with frame skipping."""
    try:
        # Skip frames to process faster (process every 3rd frame)
        FRAME_SKIP = 1
        sampled_frames = frames[::FRAME_SKIP]
        
        print(f"📹 Processing {len(sampled_frames)} frames (skipping every {FRAME_SKIP}th frame from {len(frames)} total)")
        
        # Convert RGB frames to BGR for OpenFaceProcessor
        bgr_frames = []
        for frame in sampled_frames:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            bgr_frames.append(frame_bgr)
        
        # Use the OpenFaceProcessor to extract features
        print(f"🔍 Running OpenFace on sampled video...")
        features = openface.extract_features(bgr_frames)
        
        if features is None:
            print("❌ OpenFaceProcessor returned None")
            return None
        
        print(f"✅ OpenFace analysis completed: {features.shape}")
        return features
        
    except Exception as e:
        print(f"❌ Error extracting features: {e}")
        import traceback
        traceback.print_exc()
        return None

def parse_openface_csv(csv_path):
    """Parse OpenFace CSV output and extract relevant features."""
    try:
        with open(csv_path, 'r') as f:
            lines = f.readlines()
        
        if len(lines) < 2:
            return []
        
        headers = lines[0].strip().split(',')
        features_list = []
        
        # Find relevant column indices
        success_idx = None
        au_indices = []
        
        for idx, header in enumerate(headers):
            header = header.strip()
            if 'confidence' in header.lower() or 'success' in header.lower():
                success_idx = idx
            if header.startswith('AU'):
                au_indices.append(idx)
        
        # Parse feature rows
        for line in lines[1:]:
            values = line.strip().split(',')
            if not values or not values[0]:
                continue
            
            try:
                # Extract success/confidence
                confidence = 1.0
                if success_idx is not None and success_idx < len(values):
                    confidence = float(values[success_idx])
                
                # Extract AU intensities
                aus = []
                for au_idx in au_indices:
                    if au_idx < len(values):
                        try:
                            au_val = float(values[au_idx])
                            aus.append(au_val)
                        except ValueError:
                            aus.append(0.0)
                
                if aus:
                    features_list.append(np.array(aus))
            except Exception as e:
                continue
        
        if features_list:
            return np.array(features_list)
        return None
    except Exception as e:
        print(f"❌ Error parsing CSV: {e}")
        return None

def format_frame_results(features):
    """Format frame-by-frame results for frontend display."""
    results = []
    
    if features is None or len(features) == 0:
        return results
    
    # AU features are first 24 columns, gaze 8, pose 6
    au_count = 24
    
    for frame_idx, frame_features in enumerate(features):
        frame_data = {
            'frame': frame_idx + 1,
            'action_units': {},
            'confidence': float(frame_features[0]) if len(frame_features) > 0 else 1.0
        }
        
        # Extract AU intensities (first 24 features)
        for au_idx in range(min(au_count, len(frame_features))):
            value = frame_features[au_idx]
            if value > 0.01:  # Only include AUs with meaningful intensity
                au_name = f"AU{au_idx + 1:02d}"
                frame_data['action_units'][au_name] = float(value)
        
        results.append(frame_data)
    
    return results

def cleanup_session(client_id):
    """Clean up temporary files for a session."""
    try:
        # Remove video files
        for pattern in ['video_*.webm', 'video_*.avi', 'temp_openface_*.avi']:
            for f in TEMP_DIR.glob(pattern):
                try:
                    if client_id in str(f) or f.stat().st_size < 1024 * 1024:  # Clean old temp files
                        os.remove(f)
                except:
                    pass
        
        # Remove output directories
        for d in TEMP_DIR.glob(f"openface_output_*"):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
        
        # Clear session chunks
        if client_id in session_data:
            session_data[client_id]['chunks'].clear()
        
        print(f"🧹 Cleaned up session: {client_id}")
    except Exception as e:
        print(f"⚠️ Cleanup warning: {str(e)}")

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🌐 DEPRESSION DETECTION WEB SERVER")
    print("="*70)
    print("\n📱 Access the application at:")
    print(" Local: http://localhost:5000")
    print(" Network: http://YOUR_IP:5000")
    print("\n⌨️ Press Ctrl+C to stop the server")
    print("="*70 + "\n")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)