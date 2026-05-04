"""Streamlit demo for biometric verification."""

import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import io
import tempfile
import os
from pathlib import Path
import librosa
import soundfile as sf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import our modules
from src.encoders.face_encoder import FaceEncoder
from src.encoders.voice_encoder import VoiceEncoder
from src.fusion.cross_modal_fusion import CrossModalFusion
from src.decoders.biometric_classifier import BiometricClassifier
from src.models.biometric_verification import BiometricVerificationModel
from src.eval.biometric_metrics import BiometricMetrics


# Page configuration
st.set_page_config(
    page_title="Cross-Modal Biometric Verification",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'device' not in st.session_state:
    st.session_state.device = "cpu"

@st.cache_resource
def load_model():
    """Load the biometric verification model."""
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize components
        face_encoder = FaceEncoder(
            name="facenet",
            pretrained=True,
            embedding_dim=512,
            device=device
        )
        
        voice_encoder = VoiceEncoder(
            name="wav2vec2",
            pretrained="facebook/wav2vec2-base",
            embedding_dim=768,
            device=device
        )
        
        fusion = CrossModalFusion(
            method="concat",
            face_dim=512,
            voice_dim=768,
            hidden_dim=256
        )
        
        classifier = BiometricClassifier(
            input_dim=256,
            hidden_dims=[512, 256, 128],
            dropout=0.3,
            num_classes=2
        )
        
        # Create model
        model = BiometricVerificationModel(
            face_encoder=face_encoder,
            voice_encoder=voice_encoder,
            fusion=fusion,
            classifier=classifier
        )
        
        model.eval()
        return model, device
        
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, "cpu"

def preprocess_image(uploaded_file):
    """Preprocess uploaded image."""
    try:
        image = Image.open(uploaded_file).convert('RGB')
        return image
    except Exception as e:
        st.error(f"Error processing image: {e}")
        return None

def preprocess_audio(uploaded_file):
    """Preprocess uploaded audio."""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
            
        # Load audio
        waveform, sample_rate = sf.read(tmp_path)
        
        # Clean up
        os.unlink(tmp_path)
        
        return waveform, sample_rate
        
    except Exception as e:
        st.error(f"Error processing audio: {e}")
        return None, None

def create_audio_visualization(waveform, sample_rate):
    """Create audio visualization."""
    # Create waveform plot
    time_axis = np.linspace(0, len(waveform) / sample_rate, len(waveform))
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time_axis,
        y=waveform,
        mode='lines',
        name='Waveform',
        line=dict(color='blue', width=1)
    ))
    
    fig.update_layout(
        title="Audio Waveform",
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        height=300
    )
    
    return fig

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🔐 Cross-Modal Biometric Verification</h1>', unsafe_allow_html=True)
    
    # Safety disclaimer
    st.markdown("""
    <div class="warning-box">
        <h4>⚠️ Important Disclaimer</h4>
        <p><strong>This is a research/educational demonstration only.</strong></p>
        <ul>
            <li>This system is NOT intended for production biometric verification</li>
            <li>Results should not be used for security or identification purposes</li>
            <li>Always obtain proper consent before processing biometric data</li>
            <li>This demo uses synthetic/toy data for demonstration purposes</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    if st.session_state.model is None:
        with st.spinner("Loading biometric verification model..."):
            model, device = load_model()
            if model is not None:
                st.session_state.model = model
                st.session_state.device = device
                st.success("Model loaded successfully!")
            else:
                st.error("Failed to load model. Please check the console for errors.")
                return
    
    # Sidebar
    st.sidebar.title("Configuration")
    
    # Model settings
    st.sidebar.subheader("Model Settings")
    fusion_method = st.sidebar.selectbox(
        "Fusion Method",
        ["concat", "attention", "cross_attention"],
        index=0
    )
    
    threshold = st.sidebar.slider(
        "Verification Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
        help="Threshold for determining match/no-match"
    )
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Verification", "📊 Analysis", "📈 Metrics", "ℹ️ About"])
    
    with tab1:
        st.header("Biometric Verification")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Face Image")
            face_file = st.file_uploader(
                "Upload face image",
                type=['jpg', 'jpeg', 'png'],
                help="Upload a clear face image for verification"
            )
            
            if face_file is not None:
                face_image = preprocess_image(face_file)
                if face_image is not None:
                    st.image(face_image, caption="Uploaded face image", use_column_width=True)
        
        with col2:
            st.subheader("Voice Audio")
            voice_file = st.file_uploader(
                "Upload voice audio",
                type=['wav', 'mp3', 'm4a'],
                help="Upload a voice recording for verification"
            )
            
            if voice_file is not None:
                waveform, sample_rate = preprocess_audio(voice_file)
                if waveform is not None:
                    # Display audio player
                    st.audio(voice_file, format='audio/wav')
                    
                    # Show waveform
                    fig = create_audio_visualization(waveform, sample_rate)
                    st.plotly_chart(fig, use_container_width=True)
        
        # Verification button
        if st.button("🔍 Verify Identity", type="primary"):
            if face_file is not None and voice_file is not None:
                with st.spinner("Processing biometric data..."):
                    try:
                        # Process face
                        face_image = preprocess_image(face_file)
                        face_tensor = torch.tensor(np.array(face_image)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                        face_tensor = torch.nn.functional.interpolate(face_tensor, size=(224, 224))
                        
                        # Process voice
                        waveform, sample_rate = preprocess_audio(voice_file)
                        voice_tensor = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0)
                        
                        # Run verification
                        model = st.session_state.model
                        match_prob, prediction = model.verify_identity(face_tensor, voice_tensor)
                        
                        match_prob = match_prob.item()
                        prediction = prediction.item()
                        
                        # Display results
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Match Probability", f"{match_prob:.3f}")
                        
                        with col2:
                            st.metric("Prediction", "Match" if prediction == 1 else "No Match")
                        
                        with col3:
                            st.metric("Confidence", f"{max(match_prob, 1-match_prob):.3f}")
                        
                        # Result visualization
                        if match_prob >= threshold:
                            st.markdown("""
                            <div class="success-box">
                                <h4>✅ Verification Result: MATCH</h4>
                                <p>The face and voice appear to belong to the same person.</p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div class="error-box">
                                <h4>❌ Verification Result: NO MATCH</h4>
                                <p>The face and voice appear to belong to different people.</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Confidence bar
                        fig = go.Figure(go.Indicator(
                            mode = "gauge+number+delta",
                            value = match_prob,
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            title = {'text': "Match Confidence"},
                            delta = {'reference': threshold},
                            gauge = {
                                'axis': {'range': [None, 1]},
                                'bar': {'color': "darkblue"},
                                'steps': [
                                    {'range': [0, threshold], 'color': "lightgray"},
                                    {'range': [threshold, 1], 'color': "lightgreen"}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': threshold
                                }
                            }
                        ))
                        
                        fig.update_layout(height=300)
                        st.plotly_chart(fig, use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"Error during verification: {e}")
            else:
                st.warning("Please upload both face image and voice audio files.")
    
    with tab2:
        st.header("Feature Analysis")
        
        if st.session_state.model is not None:
            st.subheader("Model Architecture")
            
            model_info = st.session_state.model.get_model_info()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Total Parameters", f"{model_info['total_params']:,}")
                st.metric("Trainable Parameters", f"{model_info['trainable_params']:,}")
            
            with col2:
                st.metric("Face Encoder", model_info['face_encoder']['name'])
                st.metric("Voice Encoder", model_info['voice_encoder']['name'])
            
            # Architecture visualization
            st.subheader("Model Components")
            
            components = {
                "Face Encoder": f"{model_info['face_encoder']['embedding_dim']}D embeddings",
                "Voice Encoder": f"{model_info['voice_encoder']['embedding_dim']}D embeddings",
                "Fusion": f"{model_info['fusion']['method']} fusion",
                "Classifier": f"{model_info['classifier']['num_classes']} classes"
            }
            
            for component, description in components.items():
                st.markdown(f"**{component}**: {description}")
    
    with tab3:
        st.header("Performance Metrics")
        
        st.subheader("Biometric Evaluation Metrics")
        
        # Create sample metrics for demonstration
        st.markdown("""
        <div class="metric-card">
            <h4>📊 Sample Performance Metrics</h4>
            <p><em>Note: These are example metrics for demonstration purposes</em></p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("EER", "0.023", "0.005")
        
        with col2:
            st.metric("minDCF", "0.015", "0.003")
        
        with col3:
            st.metric("ROC AUC", "0.987", "0.012")
        
        with col4:
            st.metric("Accuracy", "0.945", "0.025")
        
        # ROC Curve (sample)
        st.subheader("ROC Curve")
        
        # Generate sample ROC curve data
        fpr = np.linspace(0, 1, 100)
        tpr = 1 - np.exp(-5 * fpr)  # Sample curve
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr,
            y=tpr,
            mode='lines',
            name='ROC Curve',
            line=dict(color='blue', width=2)
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            name='Random',
            line=dict(color='red', dash='dash')
        ))
        
        fig.update_layout(
            title="Receiver Operating Characteristic (ROC) Curve",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.header("About This Demo")
        
        st.markdown("""
        ## Cross-Modal Biometric Verification
        
        This demonstration showcases a multi-modal biometric verification system that combines:
        
        - **Face Recognition**: Using FaceNet for facial feature extraction
        - **Voice Recognition**: Using Wav2Vec2 for voice feature extraction
        - **Cross-Modal Fusion**: Combining face and voice embeddings
        - **Biometric Classification**: Determining match/no-match
        
        ### Key Features
        
        - Modern deep learning architectures
        - Cross-modal fusion strategies
        - Comprehensive evaluation metrics
        - Interactive web interface
        
        ### Technical Details
        
        - **Face Encoder**: FaceNet (512D embeddings)
        - **Voice Encoder**: Wav2Vec2 (768D embeddings)
        - **Fusion Methods**: Concatenation, Attention, Cross-Attention
        - **Evaluation**: EER, minDCF, ROC AUC, Accuracy
        
        ### Safety & Ethics
        
        This system is designed for research and educational purposes only. 
        It includes appropriate disclaimers and safety considerations for 
        biometric data processing.
        
        ### Repository
        
        For more information, visit: [github.com/kryptologyst](https://github.com/kryptologyst)
        """)
        
        # Model information
        if st.session_state.model is not None:
            st.subheader("Model Information")
            model_info = st.session_state.model.get_model_info()
            
            st.json({
                "face_encoder": model_info['face_encoder'],
                "voice_encoder": model_info['voice_encoder'],
                "fusion": model_info['fusion'],
                "classifier": model_info['classifier']
            })

if __name__ == "__main__":
    main()
