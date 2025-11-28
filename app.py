import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
from collections import deque
from processing import detect_cracks, load_crack_model, send_sms_alert, generate_synthetic_thermal_view

st.set_page_config(page_title="Tension Crack Monitoring", page_icon="⛏️", layout="wide")
st.title("⛏️ AI Tension Crack Monitoring")
st.info("Monitors cracks for propagation and coalescence with SMS alerts and debris detection.")

# --- Sidebar ---
with st.sidebar:
    uploaded_file = st.file_uploader("Upload slope video", type=["mp4","mov","avi"])
    show_thermal = st.checkbox("Show Synthetic Thermal View", value=False)
    HISTORY_SIZE = 30
    propagation_factor = st.slider("Propagation Factor ",1.05,2.0,1.1,0.05)
    coalescence_sensitivity = st.slider("Coalescence Sensitivity ",0.9,1.0,0.98,0.01)
    area_growth_threshold = st.slider("Crack Area Growth Threshold (%) per frame ",0.5,5.0,1.5,0.1)
    start_button = st.button("🚀 Start Analysis")

# --- Load model ---
if "model_loaded" not in st.session_state:
    with st.spinner("Loading AI model..."):
        st.session_state.net = load_crack_model()
        st.session_state.model_loaded = True

if "sms_log" not in st.session_state:
    st.session_state.sms_log = []

if "bg_subtractor" not in st.session_state:
    st.session_state.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=25, detectShadows=False)
    st.session_state.debris_count = 0

net = st.session_state.net

# --- Layout: Video | Metrics + SMS confirmation ---
col_video, col_info = st.columns([3,1])
with col_video:
    video_placeholder = st.empty()
    crack_length_placeholder = st.empty()
    alert_msg_placeholder = st.empty()  # Alert message below video
with col_info:
    crack_area_metric = st.metric("Total Crack Area (%)","0.00")
    crack_count_metric = st.metric("Crack Count","0")
    debris_count_metric = st.metric("Debris Count","0")
    sms_alert_placeholder = st.empty()  # SMS confirmation

# --- Video Processing ---
if start_button and uploaded_file:
    if net is None:
        st.error("AI model not loaded.")
    else:
        # Save uploaded file as temp
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        tfile.close()
        cap = cv2.VideoCapture(tfile.name)

        crack_length_history = deque(maxlen=HISTORY_SIZE)
        crack_count_history = deque(maxlen=HISTORY_SIZE)
        crack_area_history = deque(maxlen=HISTORY_SIZE)
        propagation_alert_sent = False
        coalescence_alert_sent = False

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.success("✅ Video processing complete.")
                    break

                # Resize for faster processing
                frame = cv2.resize(frame,(640,360))
                avg_len = np.mean(list(crack_length_history)) if crack_length_history else 0

                # Detect cracks
                overlay, mask, crack_percentage, crack_count, largest_crack_length = detect_cracks(frame, net, avg_len)

                # --- Update histories ---
                crack_length_history.append(largest_crack_length)
                crack_count_history.append(crack_count)
                crack_area_history.append(crack_percentage)

                # --- Update metrics ---
                crack_area_metric.metric("Total Crack Area (%)", f"{crack_percentage:.2f}")
                crack_count_metric.metric("Crack Count", f"{crack_count}")

                # Color-coded largest crack
                if largest_crack_length > avg_len*1.2 and avg_len>0:
                    color = "red"
                elif largest_crack_length > avg_len*0.8:
                    color = "orange"
                else:
                    color = "green"
                crack_length_placeholder.markdown(
                    f"<span style='color:{color}; font-weight:bold;'>Largest Crack: {largest_crack_length:.1f} px</span>",
                    unsafe_allow_html=True
                )

                # --- Debris detection ---
                fg_mask = st.session_state.bg_subtractor.apply(frame)
                fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
                contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    if cv2.contourArea(cnt) > 50:
                        x, y, w, h = cv2.boundingRect(cnt)
                        if y > frame.shape[0]//3:
                            st.session_state.debris_count += 1
                            cv2.rectangle(overlay, (x,y), (x+w, y+h), (255,0,0),2)
                debris_count_metric.metric("Debris Count", st.session_state.debris_count)

                # --- Display frame ---
                display_frame = generate_synthetic_thermal_view(frame, mask) if show_thermal else overlay
                video_placeholder.image(display_frame, channels="BGR", use_column_width=True)

                # --- Alerts ---
                alert_sent = False
                alert_text = ""
                precaution_msg = ""

                if len(crack_count_history) == HISTORY_SIZE:
                    avg_len_hist = np.mean(list(crack_length_history))
                    avg_count = np.mean(list(crack_count_history))
                    avg_area = np.mean(list(crack_area_history))

                    # Coalescence alert
                    is_coalescing = (crack_count < avg_count*coalescence_sensitivity) and (crack_percentage>avg_area) and (avg_count>1)
                    if is_coalescing and not coalescence_alert_sent:
                        alert_text = "🚨 FAILURE PLANE ALERT: Cracks are coalescing!"
                        precaution_msg = "Precaution: Area may fail due to merging cracks. Inspect slope immediately."
                        coalescence_alert_sent = True
                        alert_sent = True
                        msg = "URGENT: Cracks merging to form failure plane."

                    # Propagation alert
                    elif (largest_crack_length > avg_len_hist*propagation_factor) and (avg_len_hist>0) and not propagation_alert_sent:
                        alert_text = "⚠️ CRITICAL WARNING: Crack propagating!"
                        precaution_msg = "Precaution: Crack is growing rapidly. Avoid this section."
                        propagation_alert_sent = True
                        alert_sent = True
                        msg = "Rockfall Warning: Critical tension crack propagating."

                    # Area growth alert
                    elif len(crack_area_history) >= 5:
                        area_growth_rate = (crack_area_history[-1] - crack_area_history[-5]) / 5
                        if area_growth_rate > area_growth_threshold and not propagation_alert_sent and not coalescence_alert_sent:
                            alert_text = "⚠️ Rapid Crack Area Growth!"
                            precaution_msg = "Precaution: Crack area expanding quickly. Immediate inspection required."
                            propagation_alert_sent = True
                            alert_sent = True
                            msg = "Rockfall Warning: Rapid crack expansion detected."

                    if alert_sent:
                        # Show alert message below video
                        # Show alert message below video with separated lines and better contrast
                        alert_msg_placeholder.markdown(
                            f"""
                            <div style="
                                background-color: rgba(150,0,0,0.8);
                                color: white;
                                padding: 10px;
                                border-radius: 5px;
                                font-weight:bold;
                                margin-bottom:5px;">
                                {alert_text}
                            </div>
                            <div style="
                                background-color: rgba(150,0,0,0.6);
                                color: yellow;
                                padding: 8px;
                                border-radius: 5px;
                                font-weight:bold;">
                                {precaution_msg}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        # Show SMS confirmation in right column
                        sms_alert_placeholder.markdown("✅ Alert Sent via SMS", unsafe_allow_html=True)

                        # Send SMS
                        send_sms_alert(msg)

        finally:
            cap.release()
            time.sleep(0.1)
            try:
                os.unlink(tfile.name)
            except PermissionError:
                print(f"⚠️ Could not delete temp file: {tfile.name}")

elif start_button:
    st.warning("Please upload a video file first.")
