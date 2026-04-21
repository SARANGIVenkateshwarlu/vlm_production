"""
Streamlit VLM Demo Application
Production-ready UI for Vision Language Model inference.
Features: Image upload, chat interface, batch processing, metrics display.
"""

import os
import io
import base64
import time
import logging
from datetime import datetime
from typing import Optional, List, Dict

import streamlit as st
import requests
from PIL import Image
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
API_ENDPOINT = os.getenv("API_ENDPOINT", "http://localhost:8000")
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
SUPPORTED_FORMATS = ["jpg", "jpeg", "png", "webp"]

# Page configuration
st.set_page_config(
    page_title="VLM Production",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
    }
    .stAlert {
        border-radius: 10px;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Helper Functions
# ============================================================

def check_api_health() -> bool:
    """Check if the vLLM API is reachable."""
    try:
        response = requests.get(f"{API_ENDPOINT}/health", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def send_inference_request(image: Image.Image, prompt: str, params: Dict) -> Optional[Dict]:
    """Send inference request to vLLM API."""
    try:
        # Convert image to bytes
        img_buffer = io.BytesIO()
        image.save(img_buffer, format="PNG")
        img_buffer.seek(0)
        
        files = {"image": ("image.png", img_buffer, "image/png")}
        data = {
            "prompt": prompt,
            "max_new_tokens": params.get("max_tokens", 100),
            "temperature": params.get("temperature", 1.0),
            "top_p": params.get("top_p", 0.9),
        }
        
        start_time = time.time()
        response = requests.post(
            f"{API_ENDPOINT}/predict",
            files=files,
            data=data,
            timeout=60,
        )
        latency = (time.time() - start_time) * 1000
        
        if response.status_code == 200:
            result = response.json()
            result["latency_ms"] = latency
            return result
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    
    except requests.exceptions.Timeout:
        st.error("Request timed out. Please try again.")
        return None
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None


def get_model_info() -> Optional[Dict]:
    """Get model information from API."""
    try:
        response = requests.get(f"{API_ENDPOINT}/model/info", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


# ============================================================
# Sidebar
# ============================================================

def render_sidebar():
    """Render sidebar with configuration and model info."""
    with st.sidebar:
        st.markdown("### 🧠 VLM Production")
        
        # API Status
        api_online = check_api_health()
        status_color = "🟢" if api_online else "🔴"
        st.markdown(f"**API Status:** {status_color} {'Online' if api_online else 'Offline'}")
        
        # Model Info
        model_info = get_model_info()
        if model_info:
            st.markdown("### Model Info")
            st.json(model_info)
        
        st.markdown("---")
        
        # Generation Parameters
        st.markdown("### ⚙️ Generation Parameters")
        
        max_tokens = st.slider("Max Tokens", 10, 500, 100, 10)
        temperature = st.slider("Temperature", 0.1, 2.0, 1.0, 0.1)
        top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
        
        params = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        
        st.markdown("---")
        
        # Prompt Templates
        st.markdown("### 📝 Quick Prompts")
        prompt_templates = {
            "Describe": "Describe this image in detail:",
            "Caption": "Write a caption for this image:",
            "Objects": "What objects can you see in this image?",
            "Analyze": "Analyze this image and describe what you observe:",
            "Question": "What is happening in this image?",
        }
        
        for name, template in prompt_templates.items():
            if st.button(name, use_container_width=True):
                st.session_state["prompt"] = template
        
        st.markdown("---")
        st.markdown("### 📊 Session Stats")
        
        if "inference_count" not in st.session_state:
            st.session_state.inference_count = 0
        if "total_latency" not in st.session_state:
            st.session_state.total_latency = 0
        
        st.metric("Inferences", st.session_state.inference_count)
        if st.session_state.inference_count > 0:
            avg_latency = st.session_state.total_latency / st.session_state.inference_count
            st.metric("Avg Latency", f"{avg_latency:.0f}ms")
        
        return params


# ============================================================
# Main Content
# ============================================================

def render_single_inference(params: Dict):
    """Render single image inference tab."""
    st.markdown("### 🖼️ Single Image Inference")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=SUPPORTED_FORMATS,
            help=f"Max file size: {MAX_FILE_SIZE // (1024*1024)}MB",
        )
        
        if uploaded_file is not None:
            # Validate file size
            file_size = len(uploaded_file.getvalue())
            if file_size > MAX_FILE_SIZE:
                st.error(f"File too large! Max size: {MAX_FILE_SIZE // (1024*1024)}MB")
                return
            
            # Display image
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, use_column_width=True)
            
            # Image info
            st.markdown(f"**Size:** {image.size[0]}x{image.size[1]} | **Mode:** {image.mode}")
    
    with col2:
        st.markdown("#### Prompt")
        
        # Get prompt from session state if set by template button
        default_prompt = st.session_state.get("prompt", "Describe this image:")
        prompt = st.text_area("Enter your prompt:", value=default_prompt, height=100)
        
        if uploaded_file is not None and st.button("🚀 Generate", type="primary", use_container_width=True):
            with st.spinner("Generating response..."):
                result = send_inference_request(image, prompt, params)
                
                if result:
                    st.session_state.inference_count += 1
                    st.session_state.total_latency += result.get("latency_ms", 0)
                    
                    st.markdown("#### 📝 Generated Text")
                    st.success(result["generated_text"])
                    
                    # Metrics
                    st.markdown("#### 📊 Inference Metrics")
                    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
                    with metrics_col1:
                        st.metric("Tokens", result.get("tokens_generated", 0))
                    with metrics_col2:
                        st.metric("Latency", f"{result.get('latency_ms', 0):.0f}ms")
                    with metrics_col3:
                        tokens_per_sec = result.get("tokens_generated", 0) / (result.get("latency_ms", 1) / 1000)
                        st.metric("Tokens/sec", f"{tokens_per_sec:.1f}")


def render_batch_inference(params: Dict):
    """Render batch inference tab."""
    st.markdown("### 📁 Batch Processing")
    
    uploaded_files = st.file_uploader(
        "Upload multiple images...",
        type=SUPPORTED_FORMATS,
        accept_multiple_files=True,
    )
    
    prompt = st.text_input("Prompt for all images:", "Describe this image:")
    
    if uploaded_files and st.button("🚀 Process Batch", type="primary"):
        progress_bar = st.progress(0)
        results = []
        
        for i, uploaded_file in enumerate(uploaded_files):
            progress_bar.progress((i + 1) / len(uploaded_files))
            
            image = Image.open(uploaded_file).convert("RGB")
            result = send_inference_request(image, prompt, params)
            
            if result:
                results.append({
                    "Image": uploaded_file.name,
                    "Generated Text": result["generated_text"],
                    "Tokens": result.get("tokens_generated", 0),
                    "Latency (ms)": result.get("latency_ms", 0),
                })
        
        progress_bar.empty()
        
        # Display results
        if results:
            df = pd.DataFrame(results)
            st.dataframe(df, use_container_width=True)
            
            # Download results
            csv = df.to_csv(index=False)
            st.download_button(
                "📥 Download Results",
                csv,
                "batch_results.csv",
                "text/csv",
            )
            
            # Latency chart
            fig = px.bar(df, x="Image", y="Latency (ms)", title="Inference Latency per Image")
            st.plotly_chart(fig, use_container_width=True)


def render_chat_interface(params: Dict):
    """Render chat-style interface."""
    st.markdown("### 💬 Chat with Images")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if "image" in message:
                st.image(message["image"], width=200)
            st.markdown(message["content"])
    
    # Image upload in chat
    uploaded_file = st.file_uploader("Upload an image:", type=SUPPORTED_FORMATS, key="chat_image")
    
    if prompt := st.chat_input("Ask about the image..."):
        image = None
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
        
        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
            "image": image if image else None,
        })
        
        with st.chat_message("user"):
            if image:
                st.image(image, width=200)
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            if image:
                with st.spinner("Thinking..."):
                    result = send_inference_request(image, prompt, params)
                    
                    if result:
                        response = result["generated_text"]
                        st.markdown(response)
                        
                        # Add assistant message
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response,
                        })
            else:
                st.warning("Please upload an image first!")


def render_metrics_dashboard():
    """Render metrics and monitoring dashboard."""
    st.markdown("### 📊 Performance Metrics")
    
    try:
        response = requests.get(f"{API_ENDPOINT}/metrics", timeout=5)
        if response.status_code == 200:
            metrics_text = response.text
            
            # Parse key metrics (simplified)
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Requests", st.session_state.get("inference_count", 0))
            with col2:
                avg_latency = 0
                if st.session_state.get("inference_count", 0) > 0:
                    avg_latency = st.session_state.get("total_latency", 0) / st.session_state["inference_count"]
                st.metric("Avg Latency", f"{avg_latency:.0f}ms")
            with col3:
                st.metric("API Status", "Online" if check_api_health() else "Offline")
            with col4:
                model_info = get_model_info()
                if model_info:
                    st.metric("Device", model_info.get("device", "Unknown").upper())
    except:
        st.warning("Metrics not available. API may be offline.")
    
    # Session history
    st.markdown("### 📜 Session History")
    if "history" not in st.session_state:
        st.session_state.history = []
    
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True)
    else:
        st.info("No inference history yet. Start generating!")


# ============================================================
# Main Application
# ============================================================

def main():
    """Main application entry point."""
    
    # Header
    st.markdown('<div class="main-header">🧠 Vision Language Model</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Production-ready VLM inference platform</div>', unsafe_allow_html=True)
    
    # Warning if API is offline
    if not check_api_health():
        st.warning("⚠️ vLLM API is currently offline. Some features may not work.")
    
    st.markdown("---")
    
    # Sidebar
    params = render_sidebar()
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🖼️ Single Inference",
        "📁 Batch Processing",
        "💬 Chat",
        "📊 Metrics",
    ])
    
    with tab1:
        render_single_inference(params)
    
    with tab2:
        render_batch_inference(params)
    
    with tab3:
        render_chat_interface(params)
    
    with tab4:
        render_metrics_dashboard()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "VLM Production Platform | Built with ❤️ using vLLM + Streamlit"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
