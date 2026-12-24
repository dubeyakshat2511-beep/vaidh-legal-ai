import streamlit as st
import streamlit.components.v1 as components

def inject_hologram_css():
    """Global dark glassmorphism + hologram styling for Streamlit."""
    st.markdown(
        """
        <style>
        /* Remove default white borders & add deep radial sci-fi background */
        .stApp {
            background: radial-gradient(circle at 20% 20%, rgba(14, 165, 233, 0.12), transparent 40%),
                        radial-gradient(circle at 80% 10%, rgba(139, 92, 246, 0.12), transparent 40%),
                        #060913;
            color: #e2e8f0;
        }
        header[data-testid="stHeader"] {
            background: transparent;
        }
        /* Sidebar glass effect */
        section[data-testid="stSidebar"] {
            background: rgba(10, 15, 30, 0.72);
            backdrop-filter: blur(14px);
            border-right: 1px solid rgba(56, 189, 248, 0.18);
        }
        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
            background: rgba(15, 23, 42, 0.55);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid rgba(56, 189, 248, 0.2);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            color: #94a3b8;
            font-weight: 500;
            padding: 8px 16px;
            transition: all 0.2s ease;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(14, 165, 233, 0.28), rgba(139, 92, 246, 0.28)) !important;
            color: #f8fafc !important;
            border: 1px solid rgba(56, 189, 248, 0.55) !important;
            box-shadow: 0 0 15px rgba(56, 189, 248, 0.22);
        }
        /* Metric & card glow */
        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 12px;
            padding: 12px 16px;
            box-shadow: inset 0 0 20px rgba(56, 189, 248, 0.04);
        }
        /* Remove ugly white iframe border around PyVis graph */
        iframe {
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
            border-radius: 16px !important;
            box-shadow: 0 0 28px rgba(14, 165, 233, 0.16) !important;
            background: #060913 !important;
        }
        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, #0284c7, #6d28d9);
            color: #ffffff;
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-radius: 10px;
            font-weight: 600;
            transition: transform 0.15s ease, box-shadow 0.2s ease;
        }
        .stButton > button:hover {
            box-shadow: 0 0 18px rgba(56, 189, 248, 0.45);
            transform: translateY(-1px);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_hologram_intro():
    """App khulte hi 1 baar full-screen holographic intro play karta hai."""
    if st.session_state.get("intro_played", False):
        return False

    intro_html = """
    <style>
      body { margin: 0; background: #060913; overflow: hidden; font-family: 'Segoe UI', sans-serif; }
      .holo-wrap {
        height: 460px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        background: radial-gradient(circle, rgba(14,165,233,0.16) 0%, #060913 68%);
        position: relative;
      }
      .ring {
        width: 170px; height: 170px;
        border-radius: 50%;
        border: 2px solid transparent;
        border-top-color: #38bdf8;
        border-bottom-color: #a78bfa;
        animation: spin 2.2s linear infinite;
        box-shadow: 0 0 35px rgba(56,189,248,0.35), inset 0 0 25px rgba(167,139,250,0.25);
        position: absolute;
      }
      .ring2 {
        width: 125px; height: 125px;
        border-radius: 50%;
        border: 2px dashed rgba(56,189,248,0.6);
        animation: spinRev 3.2s linear infinite;
        position: absolute;
      }
      .title {
        font-size: 46px;
        font-weight: 800;
        letter-spacing: 12px;
        color: #f8fafc;
        text-shadow: 0 0 20px rgba(56,189,248,0.85), 0 0 40px rgba(139,92,246,0.55);
        z-index: 2;
        animation: pulse 1.8s ease-in-out infinite;
      }
      .sub {
        margin-top: 120px;
        font-size: 13px;
        letter-spacing: 4px;
        color: #7dd3fc;
        text-transform: uppercase;
      }
      .bar-bg {
        width: 260px; height: 4px;
        background: rgba(148,163,184,0.2);
        border-radius: 4px;
        margin-top: 16px;
        overflow: hidden;
      }
      .bar-fill {
        height: 100%; width: 0%;
        background: linear-gradient(90deg, #38bdf8, #a78bfa);
        box-shadow: 0 0 12px #38bdf8;
        animation: load 2.4s ease-out forwards;
      }
      @keyframes spin { 100% { transform: rotate(360deg); } }
      @keyframes spinRev { 100% { transform: rotate(-360deg); } }
      @keyframes pulse { 0%, 100% { opacity: 0.9; } 50% { opacity: 1; } }
      @keyframes load { 0% { width: 0%; } 100% { width: 100%; } }
    </style>
    <div class="holo-wrap">
      <div class="ring"></div>
      <div class="ring2"></div>
      <div class="title">VAIDH</div>
      <div class="sub">Initializing Local Legal GraphRAG...</div>
      <div class="bar-bg"><div class="bar-fill"></div></div>
    </div>
    """
    components.html(intro_html, height=470)

    col1, col2, col3 = st.columns([1.5, 2, 1.5])
    with col2:
        if st.button("Enter Vaidh System →", use_container_width=True):
            st.session_state["intro_played"] = True
            st.rerun()
    return True